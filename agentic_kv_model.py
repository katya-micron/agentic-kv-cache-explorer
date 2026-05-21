# Copyright 2025-2026 Micron Technology, Inc. All Rights Reserved.
# AI-assisted code: Claude Opus 4.6
"""
Agentic KV Cache Read/Write Model

Computes per-session read and write token volumes for an orchestrator + N
sub-agent architecture, with optional context compaction.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SubAgentParams:
    """Configuration for a single sub-agent type."""
    context: int = 4000
    osl: int = 1000


@dataclass
class AgenticSessionParams:
    """All inputs needed to compute a single session's I/O."""
    system_len: int = 1500
    new_isl: int = 500
    osl: int = 4000
    turns: int = 10
    sub_agents: List[SubAgentParams] = field(default_factory=list)
    enable_compaction: bool = False
    L_max: int = 200_000
    compression_ratio: float = 10.0


@dataclass
class SessionResult:
    """Per-session read/write totals in tokens."""
    orch_reads: int = 0
    orch_writes: int = 0
    sub_reads: int = 0
    sub_writes: int = 0
    compaction_reads: int = 0
    compaction_writes: int = 0
    num_compactions: int = 0

    @property
    def total_reads(self) -> int:
        return self.orch_reads + self.sub_reads + self.compaction_reads

    @property
    def total_writes(self) -> int:
        return self.orch_writes + self.sub_writes + self.compaction_writes

    @property
    def orch_rw_ratio(self) -> float:
        if self.orch_writes == 0:
            return 0.0
        return self.orch_reads / self.orch_writes

    @property
    def sub_rw_ratio(self) -> float:
        if self.sub_writes == 0:
            return 0.0
        return self.sub_reads / self.sub_writes

    @property
    def compact_rw_ratio(self) -> float:
        if self.compaction_writes == 0:
            return 0.0
        return self.compaction_reads / self.compaction_writes


def compute_session(params: AgenticSessionParams) -> SessionResult:
    """Compute total reads and writes for one multi-turn session.

    Orchestrator context grows each turn by delta. Sub-agents are ephemeral
    and constant each turn. Compaction triggers when stored + delta > L_max.
    """
    N = len(params.sub_agents)
    sum_sub_osl = sum(sa.osl for sa in params.sub_agents)
    delta = params.new_isl + sum_sub_osl + params.osl

    sub_read_per_turn = sum(sa.context for sa in params.sub_agents)
    sub_write_per_turn = sum(sa.context + sa.osl for sa in params.sub_agents)

    stored = params.system_len
    orch_reads = 0
    orch_writes = 0
    compaction_reads = 0
    compaction_writes = 0
    num_compactions = 0

    for t in range(1, params.turns + 1):
        if params.enable_compaction and stored + delta > params.L_max:
            context_tokens = stored - params.system_len
            compressed = int(context_tokens / params.compression_ratio)
            compaction_reads += context_tokens
            compaction_writes += compressed
            num_compactions += 1
            stored = params.system_len + compressed

        orch_reads += stored
        orch_writes += delta
        stored += delta

    sub_reads = params.turns * sub_read_per_turn
    sub_writes = params.turns * sub_write_per_turn

    return SessionResult(
        orch_reads=orch_reads,
        orch_writes=orch_writes,
        sub_reads=sub_reads,
        sub_writes=sub_writes,
        compaction_reads=compaction_reads,
        compaction_writes=compaction_writes,
        num_compactions=num_compactions,
    )


@dataclass
class TurnSnapshot:
    """Per-turn cumulative R:W state."""
    turn: int
    cum_orch_reads: int
    cum_orch_writes: int
    cum_sub_reads: int
    cum_sub_writes: int
    stored: int
    is_compaction_turn: bool = False

    @property
    def orch_rw_ratio(self) -> float:
        if self.cum_orch_writes == 0:
            return 0.0
        return self.cum_orch_reads / self.cum_orch_writes

    @property
    def combined_rw_ratio(self) -> float:
        total_w = self.cum_orch_writes + self.cum_sub_writes
        if total_w == 0:
            return 0.0
        return (self.cum_orch_reads + self.cum_sub_reads) / total_w


@dataclass
class TurnIOProfile:
    """Instantaneous per-turn I/O sizes (not cumulative)."""
    turn: int
    orch_read: int = 0
    orch_write: int = 0
    sub_read: int = 0
    sub_write: int = 0
    compact_read: int = 0
    compact_write: int = 0
    is_compaction_turn: bool = False

    @property
    def total_read(self) -> int:
        return self.orch_read + self.sub_read + self.compact_read

    @property
    def total_write(self) -> int:
        return self.orch_write + self.sub_write + self.compact_write

    @property
    def rw_asymmetry(self) -> float:
        if self.total_write == 0:
            return 0.0
        return self.total_read / self.total_write


def compute_io_profile(params: AgenticSessionParams) -> List[TurnIOProfile]:
    """Compute instantaneous per-turn I/O for bandwidth/burstiness analysis."""
    N = len(params.sub_agents)
    sum_sub_osl = sum(sa.osl for sa in params.sub_agents)
    delta = params.new_isl + sum_sub_osl + params.osl

    sub_read_per_turn = sum(sa.context for sa in params.sub_agents)
    sub_write_per_turn = sum(sa.context + sa.osl for sa in params.sub_agents)

    stored = params.system_len
    profile = []

    for t in range(1, params.turns + 1):
        compact_read = 0
        compact_write = 0
        is_compact = False

        if params.enable_compaction and stored + delta > params.L_max:
            context_tokens = stored - params.system_len
            compressed = int(context_tokens / params.compression_ratio)
            compact_read = context_tokens
            compact_write = compressed
            stored = params.system_len + compressed
            is_compact = True

        orch_read = stored
        orch_write = delta
        stored += delta

        profile.append(TurnIOProfile(
            turn=t,
            orch_read=orch_read,
            orch_write=orch_write,
            sub_read=sub_read_per_turn,
            sub_write=sub_write_per_turn,
            compact_read=compact_read,
            compact_write=compact_write,
            is_compaction_turn=is_compact,
        ))

    return profile


def compute_session_per_turn(params: AgenticSessionParams) -> List[TurnSnapshot]:
    """Compute per-turn cumulative R:W snapshots for visualizing sawtooth."""
    N = len(params.sub_agents)
    sum_sub_osl = sum(sa.osl for sa in params.sub_agents)
    delta = params.new_isl + sum_sub_osl + params.osl

    sub_read_per_turn = sum(sa.context for sa in params.sub_agents)
    sub_write_per_turn = sum(sa.context + sa.osl for sa in params.sub_agents)

    stored = params.system_len
    cum_orch_reads = 0
    cum_orch_writes = 0
    snapshots = []

    for t in range(1, params.turns + 1):
        is_compact = False
        if params.enable_compaction and stored + delta > params.L_max:
            context_tokens = stored - params.system_len
            compressed = int(context_tokens / params.compression_ratio)
            cum_orch_reads += context_tokens
            cum_orch_writes += compressed
            stored = params.system_len + compressed
            is_compact = True

        cum_orch_reads += stored
        cum_orch_writes += delta
        stored += delta

        snapshots.append(TurnSnapshot(
            turn=t,
            cum_orch_reads=cum_orch_reads,
            cum_orch_writes=cum_orch_writes,
            cum_sub_reads=t * sub_read_per_turn,
            cum_sub_writes=t * sub_write_per_turn,
            stored=stored,
            is_compaction_turn=is_compact,
        ))

    return snapshots


@dataclass
class OslAutoScale:
    """Configuration for auto-scaling orchestrator OSL with sub-agent count."""
    base_response: int = 1000
    alpha: float = 0.25


def compute_sweep(
    base_params: AgenticSessionParams,
    turns_range: List[int],
    n_agents_range: List[int],
    default_sub: SubAgentParams = SubAgentParams(),
    osl_auto: OslAutoScale = None,
) -> dict:
    """Sweep over turns and number of sub-agents, returning ratio grids.

    If osl_auto is provided, orchestrator OSL is computed per-N as:
        osl = base_response + alpha * N * sub_context

    Returns dict with keys (all 2D lists [turns_idx][n_idx]):
        orch_rw_ratio: pure orchestrator R:W (excludes compaction)
        sub_rw_ratio: sub-agent R:W
        compact_rw_ratio: compaction R:W (reads/writes from compression)
        orch_io_share: pure orchestrator fraction of total I/O
        sub_io_share: sub-agent fraction of total I/O
        compact_io_share: compaction fraction of total I/O
    """
    orch_rw = []
    sub_rw = []
    compact_rw = []
    orch_share = []
    sub_share = []
    compact_share = []

    for turns in turns_range:
        row_orch_rw = []
        row_sub_rw = []
        row_compact_rw = []
        row_orch_share = []
        row_sub_share = []
        row_compact_share = []
        for n in n_agents_range:
            if osl_auto is not None:
                computed_osl = osl_auto.base_response + int(osl_auto.alpha * n * default_sub.context)
            else:
                computed_osl = base_params.osl
            p = AgenticSessionParams(
                system_len=base_params.system_len,
                new_isl=base_params.new_isl,
                osl=computed_osl,
                turns=turns,
                sub_agents=[default_sub] * n,
                enable_compaction=base_params.enable_compaction,
                L_max=base_params.L_max,
                compression_ratio=base_params.compression_ratio,
            )
            r = compute_session(p)

            # Pure orchestrator R:W (no compaction)
            pure_orch_rw = r.orch_reads / r.orch_writes if r.orch_writes > 0 else 0.0
            row_orch_rw.append(pure_orch_rw)
            row_sub_rw.append(r.sub_rw_ratio)

            # Compaction R:W
            if r.compaction_writes > 0:
                row_compact_rw.append(r.compaction_reads / r.compaction_writes)
            else:
                row_compact_rw.append(0.0)

            # 3-way I/O share
            total_io = r.total_reads + r.total_writes
            if total_io > 0:
                orch_io = r.orch_reads + r.orch_writes
                sub_io = r.sub_reads + r.sub_writes
                compact_io = r.compaction_reads + r.compaction_writes
                row_orch_share.append(orch_io / total_io)
                row_sub_share.append(sub_io / total_io)
                row_compact_share.append(compact_io / total_io)
            else:
                row_orch_share.append(1.0)
                row_sub_share.append(0.0)
                row_compact_share.append(0.0)

        orch_rw.append(row_orch_rw)
        sub_rw.append(row_sub_rw)
        compact_rw.append(row_compact_rw)
        orch_share.append(row_orch_share)
        sub_share.append(row_sub_share)
        compact_share.append(row_compact_share)

    return {
        "orch_rw_ratio": orch_rw,
        "sub_rw_ratio": sub_rw,
        "compact_rw_ratio": compact_rw,
        "orch_io_share": orch_share,
        "sub_io_share": sub_share,
        "compact_io_share": compact_share,
    }
