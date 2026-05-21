# Copyright 2025-2026 Micron Technology, Inc. All Rights Reserved.
# AI-assisted code: Claude Opus 4.6
"""Integration tests for the agentic KV app."""

import pytest
import importlib
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestModuleImports:
    """Verify all modules import cleanly."""

    def test_model_imports(self):
        import agentic_kv_model
        assert hasattr(agentic_kv_model, "compute_session")
        assert hasattr(agentic_kv_model, "compute_sweep")
        assert hasattr(agentic_kv_model, "AgenticSessionParams")
        assert hasattr(agentic_kv_model, "SubAgentParams")

    def test_model_default_params_valid(self):
        from agentic_kv_model import AgenticSessionParams, compute_session
        p = AgenticSessionParams()
        r = compute_session(p)
        assert r.orch_reads > 0
        assert r.orch_writes > 0


class TestSweepEndToEnd:
    """Verify sweep produces correct shapes and values."""

    def test_sweep_large_grid(self):
        from agentic_kv_model import (
            AgenticSessionParams, SubAgentParams, compute_sweep,
        )
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        turns_range = list(range(1, 101, 10))  # 10 values
        n_range = list(range(0, 51, 5))  # 11 values
        result = compute_sweep(p, turns_range, n_range)
        assert len(result["orch_rw_ratio"]) == 10
        assert len(result["orch_rw_ratio"][0]) == 11
        for key in ["orch_rw_ratio", "sub_rw_ratio", "orch_io_share", "sub_io_share"]:
            assert key in result

    def test_sweep_monotonic_orch_ratio_with_turns(self):
        """Orchestrator R:W ratio should increase with turns (quadratic reads)."""
        from agentic_kv_model import (
            AgenticSessionParams, SubAgentParams, compute_sweep,
        )
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        turns_range = [5, 10, 20, 50]
        n_range = [3]
        result = compute_sweep(p, turns_range, n_range)
        ratios = [row[0] for row in result["orch_rw_ratio"]]
        for i in range(len(ratios) - 1):
            assert ratios[i] < ratios[i + 1], (
                f"Orch R:W should increase with turns: {ratios}"
            )

    def test_sweep_sub_share_increases_with_n(self):
        """Sub-agent I/O share should increase as N grows."""
        from agentic_kv_model import (
            AgenticSessionParams, SubAgentParams, compute_sweep,
        )
        p = AgenticSessionParams(system_len=1500, new_isl=500, osl=4000)
        turns_range = [10]
        n_range = [1, 5, 10, 50]
        result = compute_sweep(p, turns_range, n_range)
        shares = result["sub_io_share"][0]
        for i in range(len(shares) - 1):
            assert shares[i] < shares[i + 1], (
                f"Sub share should increase with N: {shares}"
            )

    def test_sweep_compaction_reduces_orch_reads(self):
        """With compaction enabled at low L_max, orch reads should be lower."""
        from agentic_kv_model import (
            AgenticSessionParams, SubAgentParams, compute_sweep,
        )
        p_no = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000, enable_compaction=False,
        )
        p_yes = AgenticSessionParams(
            system_len=1500, new_isl=500, osl=4000,
            enable_compaction=True, L_max=30000, compression_ratio=10.0,
        )
        turns_range = [50]
        n_range = [3]
        r_no = compute_sweep(p_no, turns_range, n_range)
        r_yes = compute_sweep(p_yes, turns_range, n_range)
        # With compaction, orch R:W ratio should be lower (reads compressed)
        assert r_yes["orch_rw_ratio"][0][0] < r_no["orch_rw_ratio"][0][0]
