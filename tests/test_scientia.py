"""Offline unit & integration tests for the additive Neurox Scientia extension."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from neurox_mcp.effort_presets import get_effort_preset, parse_effort_level
from neurox_mcp.models import (
    EffortLevel,
    GroundingBundle,
    GroundingSource,
    PythonVerificationResult,
    SourceType,
    VerifierStatus,
)
from neurox_mcp.reporting.dossier_export import export_html_dossier
from neurox_mcp.state_machine import NeuroxStateMachine
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import neurox_check
from neurox_mcp.verifiers.python_sandbox import run_python_verifier


def _bundle(count: int, prefix: str = "sci") -> GroundingBundle:
    return GroundingBundle(
        queries=[f"query one {prefix}", f"query two {prefix}"],
        sources=[
            GroundingSource(
                source_type=SourceType.OPENALEX,
                source_id=f"W{prefix}{i}",
                title=f"Scientia Source {i}",
                url=f"https://doi.org/10.1000/{prefix}.{i}",
            )
            for i in range(count)
        ],
    )


def test_discover_law_buckingham_pi_and_drag_scaling() -> None:
    neurox_check.reset_checks()
    rng = np.random.default_rng(123)
    n = 80
    rho = rng.uniform(0.5, 2.0, n)
    v = rng.uniform(5.0, 25.0, n)
    area = rng.uniform(0.2, 1.5, n)
    X = np.column_stack([rho, v, area])
    # Exact physical drag law: F = 0.5 * rho * v^2 * A * 0.8 = 0.4 * rho * v^2 * A
    y = 0.5 * rho * (v ** 2) * area * 0.8

    # Base dimensions [M, L, T]: rho=[1,-3,0], v=[0,1,-1], A=[0,2,0], F=[1,1,-2]
    dim_matrix = [
        [1, 0, 0],
        [-3, 1, 2],
        [0, -1, 0],
    ]
    res = neurox_check.discover_law(
        X,
        y,
        var_names=["rho", "v", "A"],
        dim_matrix=dim_matrix,
        target_dim=[1, 1, -2],
        holdout_frac=0.25,
        max_terms=4,
        seed=42,
    )
    assert res["event_type"] == "SCIENTIA_DISCOVERED_LAW"
    assert res["dimensionless"] is True
    assert res["holdout_r2"] > 0.99
    assert res["complexity"] == 1
    assert res["pareto_front"]
    assert res["coefficients"]["1"] == pytest.approx(0.4, rel=1e-6)

    # Also test nullspace Buckingham-Pi group discovery (Cd vs 1/Re = mu/(rho*v*L)).
    neurox_check.reset_checks()
    mu = rng.uniform(1e-4, 1e-2, n)
    length = rng.uniform(0.1, 1.0, n)
    X_pi = np.column_stack([rho, v, length, mu])
    cd = 0.5 + 24.0 * (mu / (rho * v * length))
    dim_pi = [
        [1, 0, 0, 1],
        [-3, 1, 1, -1],
        [0, -1, 0, -1],
    ]
    res_pi = neurox_check.discover_law(
        X_pi,
        cd,
        var_names=["rho", "v", "L", "mu"],
        dim_matrix=dim_pi,
        holdout_frac=0.2,
        max_terms=3,
        seed=7,
    )
    assert res_pi["holdout_r2"] > 0.99
    assert len(res_pi["pi_groups"]) == 1


def test_declare_novelty_gap_validation() -> None:
    neurox_check.reset_checks()
    ok = neurox_check.declare_novelty_gap(
        gap_type="contradiction",
        conflicting_sources=["W1001", "arXiv:2401.00001"],
        unexplored_regime="Supercritical methane film-boiling > 25 MPa",
        falsifiable_prediction="Heat transfer coefficient drops 18% below Dittus-Boelter above 25 MPa.",
        summary="Literature conflicts on pseudo-critical enhancement.",
    )
    assert ok["event_type"] == "SCIENTIA_NOVELTY_GAP"
    assert len(ok["conflicting_sources"]) == 2
    assert neurox_check._scientia_records[-1] == ok

    with pytest.raises(ValueError, match="gap_type"):
        neurox_check.declare_novelty_gap(
            gap_type="wild_guess",
            conflicting_sources=["W1", "W2"],
            unexplored_regime="High T",
            falsifiable_prediction="Something changes",
        )

    with pytest.raises(ValueError, match="at least 2"):
        neurox_check.declare_novelty_gap(
            gap_type="unexplored_regime",
            conflicting_sources=["W_ONLY_ONE"],
            unexplored_regime="High T",
            falsifiable_prediction="Something changes",
        )


def test_design_experiment_separates_competing_models() -> None:
    neurox_check.reset_checks()
    res = neurox_check.design_experiment(
        models={"linear": lambda x: x, "quadratic": lambda x: x ** 2},
        bounds={"x": (0.0, 1.0)},
        sigma=0.05,
        n_candidates=512,
        top_k=5,
        seed=42,
    )
    assert res["event_type"] == "SCIENTIA_OPTIMAL_EXPERIMENT"
    assert len(res["top_experiments"]) == 5
    best = res["best_experiment"]
    # Max |x - x^2| on [0, 1] occurs at x = 0.5 with diff = 0.25 -> SNR = 0.25 / (sqrt(2)*0.05) = 3.536
    assert best["x"]["x"] == pytest.approx(0.5, abs=0.02)
    assert best["max_pairwise_sigma"] == pytest.approx(0.25 / (np.sqrt(2.0) * 0.05), rel=0.05)
    assert best["eig"] > 0.5


def test_test_conjecture_refutes_false_and_proves_true_z3() -> None:
    neurox_check.reset_checks()
    false_res = neurox_check.test_conjecture(
        "false_quad",
        "x**2 >= x",
        bounds={"x": (0.0, 1.0)},
        n_samples=500,
        use_z3=True,
        seed=42,
    )
    assert false_res["event_type"] == "SCIENTIA_CONJECTURE"
    assert false_res["status"] == "REFUTED"
    assert false_res["counterexample"] is not None
    cx = false_res["counterexample"]["x"]
    assert 0.0 < cx < 1.0
    assert cx ** 2 < cx
    assert false_res["violation_magnitude"] > 0.0
    assert "theorem false_quad" in false_res["lean_skeleton"]

    true_res = neurox_check.test_conjecture(
        "am_gm_1d",
        "x**2 + 1 >= 2*x",
        bounds={"x": (-5.0, 5.0)},
        n_samples=1000,
        use_z3=True,
        seed=42,
    )
    assert true_res["status"] == "PROVED_Z3"
    assert true_res["proof_method"] == "z3"
    assert true_res["counterexample"] is None
    assert "theorem am_gm_1d" in true_res["lean_skeleton"]


def test_scientia_sandbox_and_preset_gates_and_ultra_unchanged(tmp_path: Path) -> None:
    # Verify sandbox executes all 4 re-exported helpers cleanly with zero neurox_mcp imports.
    code = """
import numpy as np
from neurox_check import (
    discover_law,
    declare_novelty_gap,
    design_experiment,
    test_conjecture,
    emit_result,
)

rng = np.random.default_rng(1)
x = rng.uniform(1.0, 5.0, 40)
y = 3.0 * x + 2.0
law = discover_law(x.reshape(-1, 1), y, ["x"], seed=1)
gap = declare_novelty_gap("mechanism_missing", ["W1", "W2"], "regime", "prediction")
exp = design_experiment({"m1": lambda d: d["x"], "m2": lambda d: d["x"]**2}, {"x": (0.0, 1.0)}, sigma=0.05, n_candidates=64, top_k=3)
conj = test_conjecture("sq_nonneg", "x**2 >= 0", {"x": (-2.0, 2.0)}, n_samples=100, use_z3=True)
emit_result(True, metrics={"r2": law["holdout_r2"], "best_eig": exp["best_eig"]})
"""
    sb = run_python_verifier(
        code,
        session_id="nx_sci_sb",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        export_colab_script=True,
    )
    assert sb.status == VerifierStatus.PASS, sb.failures or sb.stderr
    assert len(sb.scientia_records) == 4
    assert Path(sb.colab_script_path).is_file()

    # Preset alias & Ultra untouched verification.
    assert parse_effort_level("scientia") == EffortLevel.SCIENTIA
    p_ultra = get_effort_preset(EffortLevel.ULTRA)
    p_sci = get_effort_preset(EffortLevel.SCIENTIA)
    assert p_ultra.require_novelty_gap is False
    assert p_ultra.require_scientia_discovery is False
    assert p_sci.require_novelty_gap is True
    assert p_sci.require_scientia_discovery is True
    assert p_sci.min_opt_evals == p_ultra.min_opt_evals == 2000
    assert p_sci.min_mc_samples == p_ultra.min_mc_samples == 2500
    assert p_sci.min_opt_seeds == p_ultra.min_opt_seeds == 3
    assert p_sci.min_fidelity_rung == p_ultra.min_fidelity_rung == 3

    # Workflow file exists alongside untouched 7 original workflows.
    wf_dir = Path(__file__).resolve().parents[1] / ".agent" / "workflows"
    assert (wf_dir / "neurox-scientia.md").is_file()
    assert len(list(wf_dir.glob("neurox-*.md"))) == 8

    # Gate checks: Scientia enforces NOVELTY_GAP_REQUIRED -> SCIENTIA_DISCOVERY_REQUIRED -> passes!
    with NeuroxDB(db_path=tmp_path / "sci.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)

        def _seed_ultra_state(sess: Any) -> None:
            dd = sess.deep_discovery_state
            dd["evaluated_branches"] = {
                f"b{i}": {
                    "rev": f"rev_{i}",
                    "fingerprint": f"fp{i}",
                    "fidelity_rung": 3,
                    "fidelity": {
                        "rung": 3,
                        "method": "2D FEM",
                        "discretization_nodes": 48,
                        "grid_convergence_delta_pct": 0.2,
                        "cross_check_solver": "scikit-fem",
                        "cross_check_delta_pct": 1.1,
                        "cross_check_order": "P2",
                        "cross_check_dofs": 3000,
                        "cross_check_conservation_err_pct": 0.04,
                        "passed": True,
                    },
                }
                for i in range(4)
            }
            dd["branch_opt_evals"] = {f"b{i}": 2000 for i in range(4)}
            dd["branch_opt_seeds"] = {f"b{i}": 3 for i in range(4)}
            dd["max_mc_samples"] = 2500
            dd["adversarial_status"] = "PASSED"
            dd["pareto_candidates"] = [{"fingerprint": f"fp{i}"} for i in range(4)]
            dd["converged"] = True
            dd["convergence_reason"] = "HYPERVOLUME_CONVERGENCE"

        # Ultra passes all gates with ZERO Scientia records.
        ul = sm.init_session("Ultra unaffected", "physics", EffortLevel.ULTRA)
        _seed_ultra_state(ul)
        assert sm._evaluate_deep_discovery_gates(ul, p_ultra, "b0")[0] is None

        # Scientia blocks with NOVELTY_GAP_REQUIRED when no gap declared.
        sci = sm.init_session("Scientia test", "physics", EffortLevel.SCIENTIA)
        sm.record_grounding(sci.session_id, _bundle(30, "sci"))
        _seed_ultra_state(sci)
        code_1, _m1, _d1 = sm._evaluate_deep_discovery_gates(sci, p_sci, "b0")
        assert code_1 == "NOVELTY_GAP_REQUIRED"

        # Adding only novelty gap moves gate to SCIENTIA_DISCOVERY_REQUIRED.
        sci.deep_discovery_state["scientia_records"] = [
            {
                "event_type": "SCIENTIA_NOVELTY_GAP",
                "gap_type": "contradiction",
                "conflicting_sources": ["W1", "W2"],
                "unexplored_regime": "regime",
                "falsifiable_prediction": "pred",
            }
        ]
        code_2, _m2, _d2 = sm._evaluate_deep_discovery_gates(sci, p_sci, "b0")
        assert code_2 == "SCIENTIA_DISCOVERY_REQUIRED"

        # Adding discovery artifact unlocks gate cleanly.
        sci.deep_discovery_state["scientia_records"].extend(sb.scientia_records)
        db.update_session(sci)
        code_3, _m3, _d3 = sm._evaluate_deep_discovery_gates(sci, p_sci, "b0")
        assert code_3 is None

        # Verify get_status surfaces scientia_counts additively.
        st = sm.get_status(sci.session_id)
        assert st["scientia_counts"]["novelty_gaps"] >= 1
        assert st["scientia_counts"]["discovered_laws"] >= 1
        assert st["scientia_counts"]["optimal_experiments"] >= 1
        assert st["scientia_counts"]["conjectures"] >= 1

        # Verify HTML Dossier renders the Scientia Discovery Ledger when records exist.
        d_path = export_html_dossier(
            db,
            sci.session_id,
            summary_markdown="# Scientia Report",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        d_html = d_path.read_text(encoding="utf-8")
        assert "Scientia Discovery Ledger" in d_html
        assert "Novelty Gap Map" in d_html
        assert "Discovered Scaling Laws" in d_html
        assert "Symbolic Conjectures" in d_html
        assert "Top Optimal Lab Experiments" in d_html

        # Verify Ultra dossier without Scientia records omits the section.
        d_ul = export_html_dossier(
            db,
            ul.session_id,
            summary_markdown="# Ultra Report",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        assert "Scientia Discovery Ledger" not in d_ul.read_text(encoding="utf-8")
