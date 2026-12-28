"""Offline unit & integration tests for Deep Discovery & Optimization gates."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from neurox_mcp.effort_presets import get_effort_preset
from neurox_mcp.models import (
    EffortLevel,
    FinalReportStatus,
    GroundingBundle,
    GroundingSource,
    LeanVerificationResult,
    PythonVerificationResult,
    SessionState,
    SourceType,
    VerifierStatus,
)
from neurox_mcp.reporting.compare_export import compare_sessions
from neurox_mcp.reporting.dossier_export import export_html_dossier
from neurox_mcp.server import create_server
from neurox_mcp.state_machine import NeuroxStateMachine, StateTransitionError
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import lean_verifier
from neurox_mcp.verifiers.lean_metrics import generate_lean_metrics_file
from neurox_mcp.verifiers.python_sandbox import run_python_verifier


def _bundle(count: int, prefix: str = "dd") -> GroundingBundle:
    return GroundingBundle(
        queries=[f"query one {prefix}", f"query two {prefix}"],
        sources=[
            GroundingSource(
                source_type=SourceType.OPENALEX,
                source_id=f"W{prefix}{i}",
                title=f"Study {i}",
                url=f"https://doi.org/10.1000/{prefix}.{i}",
            )
            for i in range(count)
        ],
    )


def _mock_transport() -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            q = request.url.params.get("search", "q")
            slug = abs(hash(q)) % 10000
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": f"https://openalex.org/W{slug}{i}",
                            "display_name": f"Deep Discovery Paper {i}",
                            "doi": f"https://doi.org/10.1000/dd.{slug}.{i}",
                            "publication_year": 2024,
                            "cited_by_count": 5 + i,
                        }
                        for i in range(6)
                    ]
                },
            )
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(_handler)


def test_effort_preset_deep_discovery_defaults() -> None:
    for lvl in (EffortLevel.LOW, EffortLevel.MEDIUM, EffortLevel.HIGH):
        p = get_effort_preset(lvl)
        assert (
            p.min_distinct_branches,
            p.min_fidelity_rung,
            p.adversarial_stress_required,
            p.min_pareto_points,
            p.convergence_tol_pct,
        ) == (1, 1, False, 0, 0.0)

    xh = get_effort_preset(EffortLevel.EXTRA_HIGH)
    assert (xh.min_distinct_branches, xh.min_fidelity_rung, xh.adversarial_stress_required, xh.min_pareto_points, xh.convergence_tol_pct) == (2, 2, True, 2, 1.0)

    mx = get_effort_preset(EffortLevel.MAX)
    assert (mx.min_distinct_branches, mx.min_fidelity_rung, mx.adversarial_stress_required, mx.min_pareto_points, mx.convergence_tol_pct) == (3, 2, True, 3, 0.5)

    ul = get_effort_preset(EffortLevel.ULTRA)
    assert (ul.min_distinct_branches, ul.min_fidelity_rung, ul.adversarial_stress_required, ul.min_pareto_points, ul.convergence_tol_pct) == (4, 3, True, 4, 0.5)


def test_fidelity_ladder_grid_and_cross_check_failures(tmp_path: Path) -> None:
    # Rung 2 failure: too few nodes and grid delta > 1.0%
    r2_fail = run_python_verifier(
        """
from neurox_check import declare_fidelity, emit_result
declare_fidelity(2, "1D FDM", discretization_nodes=10, grid_convergence_delta_pct=2.5)
emit_result(True, metrics={"val": 1.0})
""",
        session_id="nx_fid_r2",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert r2_fail.status == VerifierStatus.FAIL
    assert r2_fail.error_code == "GRID_CONVERGENCE_FAILED"
    assert any("GRID_CONVERGENCE_FAILED" in f for f in r2_fail.failures)

    # Rung 3 failure: cross-solver divergence > 5.0%
    r3_fail = run_python_verifier(
        """
from neurox_check import declare_fidelity, emit_result
declare_fidelity(3, "2D FEM", discretization_nodes=40, grid_convergence_delta_pct=0.4, cross_check_solver="CoolProp", cross_check_delta_pct=8.2)
emit_result(True, metrics={"val": 1.0})
""",
        session_id="nx_fid_r3",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert r3_fail.status == VerifierStatus.FAIL
    assert r3_fail.error_code == "CROSS_CHECK_DIVERGENCE"

    # Rung 3 pass + Lean metrics export (including adv_ worst-case metrics)
    r3_ok = run_python_verifier(
        """
from neurox_check import declare_fidelity, verify_adversarial, emit_result
declare_fidelity(3, "2D FEM", discretization_nodes=64, grid_convergence_delta_pct=0.25, cross_check_solver="CoolProp", cross_check_delta_pct=1.8)
verify_adversarial("adv_12345", True, {"wall_temp_K": 820.5}, "12% margin to creep limit")
emit_result(True, metrics={"mass_kg": 10.0})
""",
        session_id="nx_fid_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert r3_ok.status == VerifierStatus.PASS
    assert r3_ok.lean_metrics_path is not None
    lean_txt = Path(r3_ok.lean_metrics_path).read_text(encoding="utf-8")
    assert "def m_fidelity_rung_nat : Nat := 3000" in lean_txt
    assert "def m_grid_convergence_delta_pct_nat : Nat := 250" in lean_txt
    assert "def m_cross_check_delta_pct_nat : Nat := 1800" in lean_txt
    assert "def m_adv_wall_temp_K_nat : Nat := 820500" in lean_txt


def test_deep_discovery_full_gates_and_dossier(tmp_path: Path) -> None:
    db_path = tmp_path / "dd.db"
    traces_dir = tmp_path / "traces"
    with NeuroxDB(db_path=db_path, traces_dir=traces_dir) as db:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session(
            goal="Optimize nozzle liner mass and margin",
            domain="rocket propulsion",
            effort_level=EffortLevel.EXTRA_HIGH,  # min_branches=2, rung>=2, adv=True, pareto>=2, tol=1.0%
            quantitative_targets={"mass_kg_max": 20.0, "margin_pct_min": 5.0},
            physical_constraints=["Creep limit"],
            pareto_objective={"minimize": ["mass_kg"], "maximize": ["margin_pct"], "min_improvement_pct": 5.0},
        )
        assert sess.deep_discovery is True
        sm.record_grounding(sess.session_id, _bundle(15, "xh"))

        # rev_1 on branch_a at Rung 1 -> MIN_BRANCHES_NOT_MET (then FIDELITY_RUNG_REQUIRED)
        h1 = sm.submit_hypothesis(sess.session_id, "Branch A v1", "Shell liner", branch_id="branch_a")
        r1 = sm.record_python_result(
            sess.session_id,
            h1.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 16.0, "margin_pct": 8.0},
                architecture={"topology_name": "shell", "key_choices": {"channels": 60}},
                fidelity={"rung": 1, "method": "0D", "passed": True},
            ),
        )
        assert r1["error_code"] == "MIN_BRANCHES_NOT_MET"
        assert r1["can_finalize"] is False
        assert r1["state"] == SessionState.BASELINE_PASS.value

        # Duplicate clone under branch_b -> DUPLICATE_BRANCH_DESIGN!
        h2 = sm.submit_hypothesis(sess.session_id, "Fake clone", "Same params", branch_id="branch_b")
        r2 = sm.record_python_result(
            sess.session_id,
            h2.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 16.0, "margin_pct": 8.0},
                architecture={"topology_name": "shell", "key_choices": {"channels": 60}},
                fidelity={"rung": 1, "method": "0D", "passed": True},
            ),
        )
        assert r2["status"] == VerifierStatus.FAIL.value
        assert r2["error_code"] == "DUPLICATE_BRANCH_DESIGN"
        assert r2["state"] == SessionState.ITERATING.value

        # Distinct branch_b at Rung 1 -> FIDELITY_RUNG_REQUIRED!
        h3 = sm.submit_hypothesis(sess.session_id, "Branch B v1", "Milled channels", branch_id="branch_b")
        r3 = sm.record_python_result(
            sess.session_id,
            h3.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 14.0, "margin_pct": 10.0},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120}},
                fidelity={"rung": 1, "method": "1D", "passed": True},
            ),
        )
        assert r3["error_code"] == "FIDELITY_RUNG_REQUIRED"
        assert r3["can_finalize"] is False

        # Upgrade branch_b to Rung 2 WITH opt evals & MC count check passed, WITHOUT robustness -> ROBUSTNESS_REQUIRED_FOR_ADVERSARIAL!
        h4 = sm.submit_hypothesis(sess.session_id, "Branch B rung2", "Discretized", branch_id="branch_b")
        r4 = sm.record_python_result(
            sess.session_id,
            h4.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 13.0, "margin_pct": 11.0},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 40}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 40, "grid_convergence_delta_pct": 0.4, "passed": True},
                pareto_optimization=[
                    {"branch_id": "branch_a", "total_evaluations": 220, "feasible_count": 50, "delta_hv_pct": 0.4, "pareto_points": [{"metrics": {"mass_kg": 16.0, "margin_pct": 8.0}}]},
                    {"branch_id": "branch_b", "total_evaluations": 220, "feasible_count": 60, "delta_hv_pct": 0.3, "pareto_points": [{"metrics": {"mass_kg": 13.0, "margin_pct": 11.0}}]},
                ],
                robustness=[],
            ),
        )
        assert r4["error_code"] == "INSUFFICIENT_UQ_SAMPLES"
        # Supplying >= 250 samples without Tornado hits ROBUSTNESS_REQUIRED_FOR_ADVERSARIAL!
        p_tmp = sm._require_session(sess.session_id)
        p_tmp.deep_discovery_state["max_mc_samples"] = 250
        sm.db.update_session(p_tmp)
        r4b = sm.record_python_result(
            sess.session_id,
            h4.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 13.0, "margin_pct": 11.0},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 40}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 40, "grid_convergence_delta_pct": 0.4, "passed": True},
            ),
        )
        assert r4b["error_code"] == "ROBUSTNESS_REQUIRED_FOR_ADVERSARIAL"

        # Add robustness + Tornado -> server issues ADVERSARIAL_CHALLENGE_PENDING and transitions to ITERATING!
        h5 = sm.submit_hypothesis(sess.session_id, "Branch B robust", "LHS + Tornado", branch_id="branch_b")
        r5 = sm.record_python_result(
            sess.session_id,
            h5.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.8, "margin_pct": 11.2},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 60}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 60, "grid_convergence_delta_pct": 0.3, "passed": True},
                robustness=[{"name": "margin_pct", "nominal": 11.2, "p05": 9.8, "median": 11.2, "p95": 12.6, "p99": 12.9, "n_samples": 250, "pass_rate": 1.0, "target_min": 5.0, "passed": True}],
                tornado_sensitivities={"margin_pct": {"k_wall": {"low": 9.5, "high": 12.9, "swing": 3.4}, "q_flux": {"low": 10.1, "high": 12.3, "swing": 2.2}}},
                pareto_optimization=[
                    {"branch_id": "branch_a", "total_evaluations": 220, "feasible_count": 50, "delta_hv_pct": 0.4, "pareto_points": [{"metrics": {"mass_kg": 16.0, "margin_pct": 8.0}}]},
                    {"branch_id": "branch_b", "total_evaluations": 220, "feasible_count": 60, "delta_hv_pct": 0.3, "pareto_points": [{"metrics": {"mass_kg": 12.8, "margin_pct": 11.2}}]},
                ],
            ),
        )
        assert r5["error_code"] == "ADVERSARIAL_CHALLENGE_PENDING"
        assert r5["state"] == SessionState.ITERATING.value
        challenge = r5["adversarial_challenge"]
        assert challenge is not None and challenge["challenge_id"].startswith("adv_")
        assert sm.get_status(sess.session_id)["adversarial_challenge"]["challenge_id"] == challenge["challenge_id"]

        # Wrong challenge ID fails with ADVERSARIAL_CHALLENGE_FAILED!
        h6 = sm.submit_hypothesis(sess.session_id, "Bad adv ID", "Wrong ID", branch_id="branch_b")
        r6 = sm.record_python_result(
            sess.session_id,
            h6.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.8, "margin_pct": 11.2},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 60}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 60, "grid_convergence_delta_pct": 0.3, "passed": True},
                adversarial_checks=[{"challenge_id": "adv_WRONG", "passed": True, "worst_case_metrics": {"mass_kg": 12.8}, "margin_summary": "fake"}],
            ),
        )
        assert r6["status"] == VerifierStatus.FAIL.value
        assert r6["error_code"] == "ADVERSARIAL_CHALLENGE_FAILED"

        # Correct challenge ID violating target fails with ADVERSARIAL_CHALLENGE_FAILED!
        h7 = sm.submit_hypothesis(sess.session_id, "Violating adv", "Fails target", branch_id="branch_b")
        r7 = sm.record_python_result(
            sess.session_id,
            h7.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.8, "margin_pct": 11.2},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 60}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 60, "grid_convergence_delta_pct": 0.3, "passed": True},
                adversarial_checks=[{"challenge_id": challenge["challenge_id"], "passed": True, "worst_case_metrics": {"mass_kg": 25.0}, "margin_summary": "too heavy"}],
            ),
        )
        assert r7["status"] == VerifierStatus.FAIL.value
        assert r7["error_code"] == "ADVERSARIAL_CHALLENGE_FAILED"

        # Re-issue challenge cleanly after failure, then pass it AND converge via physical bound!
        h8 = sm.submit_hypothesis(sess.session_id, "Re-issue adv", "Retry robust", branch_id="branch_b")
        r8 = sm.record_python_result(
            sess.session_id,
            h8.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.75, "margin_pct": 11.25},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 60}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 60, "grid_convergence_delta_pct": 0.2, "passed": True},
                robustness=[{"name": "margin_pct", "nominal": 11.25, "p05": 9.9, "median": 11.25, "p95": 12.6, "pass_rate": 1.0, "target_min": 5.0, "passed": True}],
                tornado_sensitivities={"margin_pct": {"k_wall": {"low": 9.5, "high": 12.9, "swing": 3.4}}},
            ),
        )
        assert r8["error_code"] == "ADVERSARIAL_CHALLENGE_PENDING"
        ch2 = r8["adversarial_challenge"]

        # Pass adversarial challenge + convergence (12.8 -> 12.75 is 0.39% <= 1.0%!) -> VERIFIED_PARTIAL!
        h9 = sm.submit_hypothesis(sess.session_id, "Pass adv", "Survives corner", branch_id="branch_b")
        r9 = sm.record_python_result(
            sess.session_id,
            h9.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.74, "margin_pct": 11.26},
                architecture={"topology_name": "milled", "key_choices": {"channels": 120, "nodes": 60}},
                fidelity={"rung": 2, "method": "1D FDM", "discretization_nodes": 60, "grid_convergence_delta_pct": 0.2, "passed": True},
                adversarial_checks=[{"challenge_id": ch2["challenge_id"], "passed": True, "worst_case_metrics": {"mass_kg": 13.5, "margin_pct": 7.1}, "margin_summary": "survived +15% load"}],
            ),
        )
        assert r9["status"] == VerifierStatus.PASS.value
        assert r9["state"] == SessionState.VERIFIED_PARTIAL.value

        l9 = sm.record_lean_result(
            sess.session_id,
            h9.rev,
            LeanVerificationResult(status=VerifierStatus.PASS, passed=True, metrics_bound=True, theorem_count=2, code_sha256="lsha"),
        )
        assert l9["state"] == SessionState.OPTIMIZED_PASS.value
        final = sm.finalize_report(sess.session_id, "# Deep Discovery Verified")
        assert final.status == FinalReportStatus.VERIFIED
        dossier_html = Path(final.dossier_html_path).read_text(encoding="utf-8")
        assert "Deep Discovery &amp; Optimization Audit" in dossier_html
        assert "Branch Comparison Matrix" in dossier_html
        assert "Server Adversarial Challenge Verdict" in dossier_html
        assert "Pareto Frontier" in dossier_html
        assert "<svg " in dossier_html

        # Compare session with a lightweight Low session and check deep-discovery stats.
        low = sm.init_session("Low ref", "rocket", EffortLevel.LOW, deep_discovery=False)
        sm.record_grounding(low.session_id, _bundle(3, "low"))
        lh = sm.submit_hypothesis(low.session_id, "Low H1", "simple")
        sm.record_python_result(low.session_id, lh.rev, PythonVerificationResult(status=VerifierStatus.PASS, passed=True, metrics={"mass_kg": 18.0}))
        cmp_res = compare_sessions(db, low.session_id, sess.session_id, label_a="Low", label_b="Extra High")
        assert cmp_res["session_b"]["branches_explored"] == 2
        assert cmp_res["session_b"]["max_fidelity_rung"] == 2
        assert cmp_res["session_b"]["adversarial_passed"] is True
        assert cmp_res["session_b"]["pareto_points"] >= 2
        card_html = Path(cmp_res["comparison_html_path"]).read_text(encoding="utf-8")
        assert "Branches Explored" in card_html
        assert "Adversarial Challenge Passed" in card_html


def test_pareto_incomplete_convergence_not_reached_and_physical_bound(tmp_path: Path) -> None:
    with NeuroxDB(db_path=tmp_path / "conv.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        # Disable adversarial & branch count? No — test PARETO_FRONT_INCOMPLETE & CONVERGENCE_NOT_REACHED on Extra High
        sess = sm.init_session(
            "Convergence test",
            "thermo",
            EffortLevel.EXTRA_HIGH,
            quantitative_targets={"eff_min": 0.30},
            pareto_objective={"maximize": ["eff"]},
        )
        sm.record_grounding(sess.session_id, _bundle(15, "cv"))

        # Branch A with Rung 2 + robustness -> issue & pass adversarial -> hits MIN_BRANCHES_NOT_MET.
        h1 = sm.submit_hypothesis(sess.session_id, "A1", "cycle", branch_id="A")
        r1 = sm.record_python_result(
            sess.session_id,
            h1.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"eff": 0.35},
                architecture={"topology_name": "brayton"},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
                robustness=[{"name": "eff", "nominal": 0.35, "p05": 0.32, "median": 0.35, "p95": 0.38, "p99": 0.39, "n_samples": 250, "pass_rate": 1.0, "target_min": 0.30, "passed": True}],
                tornado_sensitivities={"eff": {"T_in": {"low": 0.32, "high": 0.38, "swing": 0.06}}},
                pareto_optimization=[{"branch_id": "A", "total_evaluations": 210, "feasible_count": 40, "delta_hv_pct": 5.0, "pareto_points": [{"metrics": {"eff": 0.35}}]}],
            ),
        )
        assert r1["error_code"] == "ADVERSARIAL_CHALLENGE_PENDING"
        ch = r1["adversarial_challenge"]
        h2 = sm.submit_hypothesis(sess.session_id, "A2", "adv", branch_id="A")
        r2 = sm.record_python_result(
            sess.session_id,
            h2.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"eff": 0.35},
                architecture={"topology_name": "brayton"},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
                adversarial_checks=[{"challenge_id": ch["challenge_id"], "passed": True, "worst_case_metrics": {"eff": 0.31}, "margin_summary": "ok"}],
            ),
        )
        assert r2["error_code"] == "MIN_BRANCHES_NOT_MET"

        # Branch B jumps efficiency from 0.35 -> 0.50 (single point on B, not converged yet!) -> CONVERGENCE_NOT_REACHED.
        h3 = sm.submit_hypothesis(sess.session_id, "B1", "recuperated", branch_id="B")
        r3 = sm.record_python_result(
            sess.session_id,
            h3.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"eff": 0.50},
                architecture={"topology_name": "recuperated_brayton"},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
                pareto_optimization=[{"branch_id": "B", "total_evaluations": 210, "feasible_count": 40, "delta_hv_pct": 4.0, "pareto_points": [{"metrics": {"eff": 0.50}}]}],
            ),
        )
        assert r3["error_code"] == "CONVERGENCE_NOT_REACHED"

        # Grounded physical bound unlocks convergence -> VERIFIED_PARTIAL!
        h4 = sm.submit_hypothesis(sess.session_id, "B2", "Carnot bound", branch_id="B")
        r4 = sm.record_python_result(
            sess.session_id,
            h4.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"eff": 0.52},
                architecture={"topology_name": "recuperated_brayton", "stages": 2},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
                physical_bounds=[{"metric": "eff", "bound_name": "Carnot", "bound_value": 0.60, "margin_pct": 13.3, "source_id": "NIST", "grounded": True}],
            ),
        )
        assert r4["state"] == SessionState.VERIFIED_PARTIAL.value

    # Verify declare_physical_bound rejects ungrounded source_id inside sandbox!
    ungrounded = run_python_verifier(
        """
from neurox_check import declare_physical_bound, emit_result
declare_physical_bound("eff", "FakeLimit", 0.9, 5.0, source_id="BOGUS_SRC_999")
emit_result(True, metrics={"eff": 0.5})
""",
        session_id="nx_pb_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        grounding_source_ids=["W1"],
    )
    assert ungrounded.status == VerifierStatus.FAIL
    assert any("UNGROUNDED_PARAMETER" in f for f in ungrounded.failures)


def test_pareto_front_incomplete_and_deep_discovery_false_compat(tmp_path: Path) -> None:
    # Legacy migration check on old sessions table lacking deep_discovery columns.
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            goal TEXT NOT NULL,
            domain TEXT NOT NULL,
            effort_level TEXT NOT NULL,
            state TEXT NOT NULL,
            quantitative_targets_json TEXT NOT NULL DEFAULT '{}',
            physical_constraints_json TEXT NOT NULL DEFAULT '[]',
            iteration_count INTEGER NOT NULL DEFAULT 0,
            current_hypothesis_rev TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            final_status TEXT,
            final_report_path TEXT
        )
        """
    )
    conn.commit()
    conn.close()

    with NeuroxDB(db_path=db_path, traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        # deep_discovery=False bypasses the 4 deep discovery gates on Ultra while still enforcing Lean!
        sess = sm.init_session("Legacy Ultra", "physics", EffortLevel.ULTRA, deep_discovery=False)
        assert sess.deep_discovery is False
        sm.record_grounding(sess.session_id, _bundle(30, "leg"))
        h1 = sm.submit_hypothesis(sess.session_id, "Single", "classic")
        r1 = sm.record_python_result(
            sess.session_id,
            h1.rev,
            PythonVerificationResult(status=VerifierStatus.PASS, passed=True, metrics={"x": 1.0}),
        )
        assert r1["state"] == SessionState.VERIFIED_PARTIAL.value
        l1 = sm.record_lean_result(
            sess.session_id,
            h1.rev,
            LeanVerificationResult(status=VerifierStatus.PASS, passed=True, metrics_bound=True, code_sha256="sha"),
        )
        assert l1["state"] == SessionState.VERIFIED_PASS.value

        # Also directly test PARETO_FRONT_INCOMPLETE gate when 2 branches share identical pareto_candidates count < min_pareto_points (Ultra=4).
        p_sess = sm.init_session("Pareto count check", "aero", EffortLevel.MAX)  # min_branches=3, min_pareto=3
        # Force a state with 3 branches, rung 2, adversarial passed, but only 2 pareto candidates.
        p_sess.deep_discovery_state["evaluated_branches"] = {
            f"b{i}": {"rev": f"rev_{i}", "fingerprint": f"fp{i}", "fidelity_rung": 2}
            for i in range(3)
        }
        p_sess.deep_discovery_state["branch_opt_evals"] = {f"b{i}": 500 for i in range(3)}
        p_sess.deep_discovery_state["branch_opt_seeds"] = {f"b{i}": 2 for i in range(3)}
        p_sess.deep_discovery_state["max_mc_samples"] = 500
        p_sess.deep_discovery_state["adversarial_status"] = "PASSED"
        p_sess.deep_discovery_state["pareto_candidates"] = [{"fingerprint": "fp0"}, {"fingerprint": "fp1"}]
        code, _msg, _det = sm._evaluate_deep_discovery_gates(p_sess, get_effort_preset(EffortLevel.MAX), "b0")
        assert code == "PARETO_FRONT_INCOMPLETE"
