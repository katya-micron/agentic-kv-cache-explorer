# Copyright 2025-2026 Micron Technology, Inc. All Rights Reserved.
# AI-assisted code: Claude Opus 4.6
"""Unit tests for agentic_kv_model."""

import pytest
from agentic_kv_model import (
    AgenticSessionParams, SubAgentParams, SessionResult, OslAutoScale,
    compute_session, compute_session_per_turn, compute_sweep,
    compute_io_profile,
)


class TestComputeSessionNoSubAgents:
    """Orchestrator-only (no sub-agents)."""

    def test_single_turn_reads_system_prompt(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=1, sub_agents=[]
        )
        r = compute_session(p)
        assert r.orch_reads == 1500
        assert r.orch_writes == 4500  # new_isl + osl
        assert r.sub_reads == 0
        assert r.sub_writes == 0

    def test_two_turns_quadratic_reads(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=2, sub_agents=[]
        )
        r = compute_session(p)
        # Turn 1: read=1500, write=4500, stored=6000
        # Turn 2: read=6000, write=4500, stored=10500
        assert r.orch_reads == 1500 + 6000
        assert r.orch_writes == 4500 * 2

    def test_ten_turns_formula(self):
        S, new, osl, K = 1500, 500, 4000, 10
        delta = new + osl  # 4500
        p = AgenticSessionParams(
            system_len=S, new_isl=new, osl=osl, turns=K, sub_agents=[]
        )
        r = compute_session(p)
        # reads = sum(S + (t-1)*delta for t in 1..K) = K*S + delta*K*(K-1)/2
        expected_reads = K * S + delta * K * (K - 1) // 2
        assert r.orch_reads == expected_reads
        assert r.orch_writes == K * delta


class TestComputeSessionWithSubAgents:
    """Orchestrator + sub-agents."""

    def test_default_three_subagents_single_turn(self):
        subs = [SubAgentParams(context=4000, osl=1000)] * 3
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=1, sub_agents=subs
        )
        r = compute_session(p)
        # delta = 500 + 3*1000 + 4000 = 7500
        assert r.orch_writes == 7500
        # orch reads turn 1 = system_len = 1500
        assert r.orch_reads == 1500
        # sub reads = 1 * 3 * 4000 = 12000
        assert r.sub_reads == 12000
        # sub writes = 1 * 3 * (4000 + 1000) = 15000
        assert r.sub_writes == 15000

    def test_rw_ratio_subagents(self):
        subs = [SubAgentParams(context=4000, osl=1000)] * 3
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=10, sub_agents=subs
        )
        r = compute_session(p)
        # Sub R:W = context / (context + osl) = 4000/5000 = 0.8
        assert abs(r.sub_rw_ratio - 0.8) < 1e-9

    def test_heterogeneous_subagents(self):
        subs = [
            SubAgentParams(context=2000, osl=500),
            SubAgentParams(context=8000, osl=2000),
        ]
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=1, sub_agents=subs
        )
        r = compute_session(p)
        # delta = 500 + (500+2000) + 4000 = 7000
        assert r.orch_writes == 7000
        # sub reads = 2000 + 8000 = 10000
        assert r.sub_reads == 10000
        # sub writes = (2000+500) + (8000+2000) = 12500
        assert r.sub_writes == 12500


class TestCompaction:
    """Compaction triggering and correctness."""

    def test_no_compaction_when_disabled(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=100,
            sub_agents=[], enable_compaction=False, L_max=50000,
        )
        r = compute_session(p)
        assert r.num_compactions == 0
        assert r.compaction_reads == 0

    def test_compaction_triggers_at_lmax(self):
        # With delta=4500, after turn 10 stored=1500+10*4500=46500
        # Turn 11 would push to 51000 > 50000 => compaction
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=12,
            sub_agents=[], enable_compaction=True,
            L_max=50000, compression_ratio=10.0,
        )
        r = compute_session(p)
        assert r.num_compactions >= 1
        assert r.compaction_reads > 0
        assert r.compaction_writes > 0
        assert r.compaction_writes < r.compaction_reads

    def test_compaction_reduces_context(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=20,
            sub_agents=[], enable_compaction=True,
            L_max=50000, compression_ratio=10.0,
        )
        r_compact = compute_session(p)
        p_no = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=20,
            sub_agents=[], enable_compaction=False,
        )
        r_no = compute_session(p_no)
        # With compaction, reads should be lower (context gets compressed)
        assert r_compact.orch_reads < r_no.orch_reads


class TestSweep:
    """Sweep computation returns correct shapes."""

    def test_sweep_shape(self):
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        turns_range = [1, 5, 10]
        n_range = [0, 3, 10]
        result = compute_sweep(p, turns_range, n_range)
        assert len(result["orch_rw_ratio"]) == 3
        assert len(result["orch_rw_ratio"][0]) == 3
        assert len(result["sub_io_share"]) == 3

    def test_sweep_zero_subagents_sub_ratio_zero(self):
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        result = compute_sweep(p, [10], [0])
        assert result["sub_rw_ratio"][0][0] == 0.0
        assert result["sub_io_share"][0][0] == 0.0

    def test_sweep_shares_sum_to_one(self):
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000,
                                 enable_compaction=True, L_max=30000)
        result = compute_sweep(p, [5, 10, 50], [1, 3, 5])
        for i in range(3):
            for j in range(3):
                total = (result["orch_io_share"][i][j]
                         + result["sub_io_share"][i][j]
                         + result["compact_io_share"][i][j])
                assert abs(total - 1.0) < 1e-9

    def test_sweep_auto_scale_osl_differs_from_fixed(self):
        """With auto-scale at high N, orch ratio differs from fixed OSL."""
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        auto = OslAutoScale(base_response=1000, alpha=0.25)
        sub = SubAgentParams(context=4000, osl=1000)
        result_fixed = compute_sweep(p, [10], [3, 10], sub, osl_auto=None)
        result_auto = compute_sweep(p, [10], [3, 10], sub, osl_auto=auto)
        # At N=3: auto_osl = 1000 + 0.25*3*4000 = 4000 (same as fixed) -> same ratio
        assert abs(result_auto["orch_rw_ratio"][0][0] - result_fixed["orch_rw_ratio"][0][0]) < 1e-9
        # At N=10: auto_osl = 11000 vs fixed=4000 -> different ratio
        assert result_auto["orch_rw_ratio"][0][1] != result_fixed["orch_rw_ratio"][0][1]

    def test_sweep_auto_scale_n0_uses_base_only(self):
        """With N=0, auto-scale OSL should equal base_response."""
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        auto = OslAutoScale(base_response=1000, alpha=0.25)
        sub = SubAgentParams(context=4000, osl=1000)
        # N=0: osl = 1000 + 0.25*0*4000 = 1000
        # Compare with fixed osl=1000
        p_fixed = AgenticSessionParams(system_len=1500, new_isl=500, osl=1000, turns=10)
        r_fixed = compute_session(p_fixed)
        result_auto = compute_sweep(p, [10], [0], sub, osl_auto=auto)
        assert abs(result_auto["orch_rw_ratio"][0][0] - r_fixed.orch_rw_ratio) < 1e-9


class TestSessionResultProperties:
    """Verify computed properties."""

    def test_total_reads_writes(self):
        r = SessionResult(
            orch_reads=100, orch_writes=50,
            sub_reads=200, sub_writes=300,
            compaction_reads=10, compaction_writes=5,
        )
        assert r.total_reads == 310
        assert r.total_writes == 355

    def test_orch_rw_ratio_excludes_compaction(self):
        r = SessionResult(
            orch_reads=100, orch_writes=50,
            sub_reads=0, sub_writes=0,
            compaction_reads=20, compaction_writes=10,
        )
        # Pure orch: 100 / 50 = 2.0
        assert abs(r.orch_rw_ratio - 2.0) < 1e-9
        # Compaction separate: 20 / 10 = 2.0
        assert abs(r.compact_rw_ratio - 2.0) < 1e-9

    def test_compact_rw_ratio_zero_when_no_compaction(self):
        r = SessionResult(
            orch_reads=100, orch_writes=50,
            sub_reads=200, sub_writes=300,
            compaction_reads=0, compaction_writes=0,
        )
        assert r.compact_rw_ratio == 0.0


class TestPerTurnSnapshots:
    """Verify compute_session_per_turn returns correct sawtooth behavior."""

    def test_returns_one_snapshot_per_turn(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=10, sub_agents=[]
        )
        snaps = compute_session_per_turn(p)
        assert len(snaps) == 10
        assert snaps[0].turn == 1
        assert snaps[-1].turn == 10

    def test_monotonic_without_compaction(self):
        """Without compaction, orch R:W should be strictly increasing."""
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=20, sub_agents=[],
            enable_compaction=False,
        )
        snaps = compute_session_per_turn(p)
        ratios = [s.orch_rw_ratio for s in snaps]
        for i in range(len(ratios) - 1):
            assert ratios[i] < ratios[i + 1]

    def test_sawtooth_with_compaction(self):
        """With compaction, there should be at least one dip after a compaction turn."""
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=20, sub_agents=[],
            enable_compaction=True, L_max=50000, compression_ratio=10.0,
        )
        snaps = compute_session_per_turn(p)
        compact_indices = [i for i, s in enumerate(snaps) if s.is_compaction_turn]
        assert len(compact_indices) >= 1
        # After a compaction turn, the next turn should have a lower ratio
        for ci in compact_indices:
            if ci + 1 < len(snaps):
                assert snaps[ci + 1].orch_rw_ratio < snaps[ci].orch_rw_ratio, (
                    f"Expected dip after compaction at turn {snaps[ci].turn}"
                )

    def test_final_snapshot_matches_compute_session(self):
        """Last snapshot cumulative values should match compute_session totals."""
        subs = [SubAgentParams(context=4000, osl=1000)] * 3
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=10, sub_agents=subs,
        )
        snaps = compute_session_per_turn(p)
        result = compute_session(p)
        last = snaps[-1]
        assert last.cum_orch_reads == result.orch_reads
        assert last.cum_orch_writes == result.orch_writes
        assert last.cum_sub_reads == result.sub_reads
        assert last.cum_sub_writes == result.sub_writes


class TestIOProfile:
    """Verify compute_io_profile returns correct per-turn instantaneous I/O."""

    def test_returns_one_entry_per_turn(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=10, sub_agents=[]
        )
        profile = compute_io_profile(p)
        assert len(profile) == 10
        assert profile[0].turn == 1
        assert profile[-1].turn == 10

    def test_no_compaction_all_turns_zero_compact(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=5,
            sub_agents=[], enable_compaction=False,
        )
        profile = compute_io_profile(p)
        for tp in profile:
            assert tp.compact_read == 0
            assert tp.compact_write == 0
            assert tp.is_compaction_turn is False

    def test_orch_write_constant_without_compaction(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=5, sub_agents=[]
        )
        profile = compute_io_profile(p)
        for tp in profile:
            assert tp.orch_write == 4500  # new_isl + osl

    def test_orch_read_grows_linearly(self):
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=5, sub_agents=[]
        )
        profile = compute_io_profile(p)
        assert profile[0].orch_read == 1500
        assert profile[1].orch_read == 1500 + 4500
        assert profile[2].orch_read == 1500 + 2 * 4500

    def test_compaction_burst_asymmetry(self):
        """Compaction turns should have high R:W asymmetry (~compression_ratio)."""
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=20,
            sub_agents=[], enable_compaction=True,
            L_max=50000, compression_ratio=10.0,
        )
        profile = compute_io_profile(p)
        compact_turns = [tp for tp in profile if tp.is_compaction_turn]
        assert len(compact_turns) >= 1
        for ct in compact_turns:
            assert ct.compact_read > 0
            assert ct.compact_write > 0
            ratio = ct.compact_read / ct.compact_write
            assert abs(ratio - 10.0) < 0.1

    def test_totals_match_compute_session(self):
        """Sum of per-turn I/O should match compute_session totals."""
        subs = [SubAgentParams(context=4000, osl=1000)] * 3
        p = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, turns=10,
            sub_agents=subs, enable_compaction=True,
            L_max=50000, compression_ratio=10.0,
        )
        profile = compute_io_profile(p)
        result = compute_session(p)
        total_orch_reads = sum(tp.orch_read for tp in profile)
        total_orch_writes = sum(tp.orch_write for tp in profile)
        total_sub_reads = sum(tp.sub_read for tp in profile)
        total_sub_writes = sum(tp.sub_write for tp in profile)
        total_compact_reads = sum(tp.compact_read for tp in profile)
        total_compact_writes = sum(tp.compact_write for tp in profile)
        assert total_orch_reads == result.orch_reads
        assert total_orch_writes == result.orch_writes
        assert total_sub_reads == result.sub_reads
        assert total_sub_writes == result.sub_writes
        assert total_compact_reads == result.compaction_reads
        assert total_compact_writes == result.compaction_writes
