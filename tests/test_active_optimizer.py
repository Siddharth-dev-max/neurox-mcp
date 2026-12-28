"""Offline tests for Neurox v1.0.0 Active Neuro-Symbolic Optimization Engine."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest

from neurox_mcp.effort_presets import get_effort_preset
from neurox_mcp.models import (
    ArtifactInfo,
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
from neurox_mcp.server import create_server
from neurox_mcp.state_machine import NeuroxStateMachine
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers.python_sandbox import run_python_verifier


async def _call_tool_json(
    server: Any,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    raw = await server.call_tool(tool_name, arguments)
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        blocks, structured = raw
        if isinstance(structured, dict) and structured:
            return structured
        raw = blocks
    assert raw, f"Empty tool response for {tool_name}"
    return json.loads(raw[0].text)


def _bundle(count: int, prefix: str = "ao") -> GroundingBundle:
    return GroundingBundle(
        queries=[f"query one {prefix}", f"query two {prefix}"],
        sources=[
            GroundingSource(
                source_type=SourceType.OPENALEX,
                source_id=f"W{prefix}{i}",
                title=f"Paper {prefix} #{i}",
                url=f"https://doi.org/10.1000/{prefix}.{i}",
            )
            for i in range(count)
        ],
    )


def test_preset_compute_and_uq_budgets() -> None:
    expected = {
        EffortLevel.LOW: (0, 30, 0, 1),
        EffortLevel.MEDIUM: (0, 60, 0, 1),
        EffortLevel.HIGH: (0, 120, 100, 1),
        EffortLevel.EXTRA_HIGH: (200, 180, 250, 1),
        EffortLevel.MAX: (500, 240, 500, 2),
        EffortLevel.ULTRA: (2000, 300, 2500, 3),
    }
    for lvl, (opt_evals, timeout_s, mc_n, seeds) in expected.items():
        p = get_effort_preset(lvl)
        assert (
            p.min_opt_evals,
            p.default_python_timeout_sec,
            p.min_mc_samples,
            p.min_opt_seeds,
        ) == (
            opt_evals,
            timeout_s,
            mc_n,
            seeds,
        )


def test_optimize_pareto_and_vectorized_uq_and_lean_exports(tmp_path: Path) -> None:
    code = """
import numpy as np
from neurox_check import optimize_pareto, check_robustness, emit_result

def eval_design(x):
    # Classic constrained bi-objective tradeoff: minimize mass vs maximize margin
    t = x["t"]
    mass = 10.0 + 8.0 * t
    margin = 4.0 + 12.0 * (t ** 0.7)
    return {"mass_kg": mass, "margin_pct": margin}

opt = optimize_pareto(
    eval_design,
    bounds={"t": (0.2, 2.0)},
    objectives={"mass_kg": "min", "margin_pct": "max"},
    constraints={"margin_pct": {"min": 6.0}},
    budget=250,
    n_weights=5,
    seed=7,
    branch_id="branch_a",
)

def batch_eval(p):
    return 10.0 * p["k"] - 2.0 * p["q"]

rob = check_robustness(
    "margin_uq",
    None,
    nominal_params={"k": 1.2, "q": 0.5},
    rel_uncertainties={"k": 0.08, "q": 0.10},
    target_min=8.0,
    n_samples=300,
    seed=42,
    batch_eval_fn=batch_eval,
)
emit_result(rob["passed"], metrics={"opt_evals_check": opt["total_evaluations"], "knee_mass": opt["knee_point"]["metrics"]["mass_kg"]})
"""
    res = run_python_verifier(
        code,
        session_id="nx_opt_test",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.PASS, res.failures or res.stderr
    assert len(res.pareto_optimization) == 1
    opt = res.pareto_optimization[0]
    assert opt["total_evaluations"] <= 250
    assert opt["feasible_count"] > 0
    assert len(opt["pareto_points"]) <= 25
    assert opt["knee_point"] is not None
    assert opt["hypervolume_final"] > 0.0
    assert isinstance(opt["delta_hv_pct"], (int, float))

    rob = res.robustness[0]
    assert rob["n_samples"] == 300
    assert rob["min"] <= rob["p05"] <= rob["p50"] <= rob["p95"] <= rob["max"]
    assert rob["p99"] >= rob["p95"]
    assert rob["spearman_rank_corr"]["k"] > 0.5
    assert rob["spearman_rank_corr"]["q"] < -0.1

    lean_txt = Path(res.lean_metrics_path).read_text(encoding="utf-8")
    assert "def m_opt_evals_nat : Nat :=" in lean_txt
    assert "def m_opt_delta_hv_pct_nat : Nat :=" in lean_txt
    assert "def m_mc_samples_nat : Nat := 300000" in lean_txt
    assert "def m_mc_p99_margin_uq_nat : Nat :=" in lean_txt


def test_global_optimization_required_uq_samples_and_global_pareto(tmp_path: Path) -> None:
    with NeuroxDB(db_path=tmp_path / "ao.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session(
            "Active optimization gate test",
            "aero",
            EffortLevel.EXTRA_HIGH,  # min_branches=2, rung>=2, opt_evals>=200, mc>=250
            quantitative_targets={"mass_kg_max": 30.0},
            pareto_objective={"minimize": ["mass_kg"], "maximize": ["margin_pct"]},
        )
        sm.record_grounding(sess.session_id, _bundle(15, "ao"))

        h1 = sm.submit_hypothesis(sess.session_id, "Branch A", "untuned", branch_id="A")
        r1 = sm.record_python_result(
            sess.session_id,
            h1.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 15.0, "margin_pct": 8.0},
                architecture={"topology_name": "a"},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
            ),
        )
        assert r1["error_code"] == "MIN_BRANCHES_NOT_MET"

        h2 = sm.submit_hypothesis(sess.session_id, "Branch B", "untuned", branch_id="B")
        r2 = sm.record_python_result(
            sess.session_id,
            h2.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 14.0, "margin_pct": 9.0},
                architecture={"topology_name": "b"},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
            ),
        )
        assert r2["error_code"] == "GLOBAL_OPTIMIZATION_REQUIRED"

        # Optimize both branches, but only 50 MC samples -> INSUFFICIENT_UQ_SAMPLES!
        h3 = sm.submit_hypothesis(sess.session_id, "Branch B opt", "de", branch_id="B")
        r3 = sm.record_python_result(
            sess.session_id,
            h3.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.0, "margin_pct": 11.0},
                architecture={"topology_name": "b", "opt": True},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 30, "grid_convergence_delta_pct": 0.2, "passed": True},
                pareto_optimization=[
                    {"branch_id": "A", "total_evaluations": 210, "feasible_count": 40, "delta_hv_pct": 0.4, "pareto_points": [{"metrics": {"mass_kg": 14.0, "margin_pct": 9.5}}]},
                    {"branch_id": "B", "total_evaluations": 220, "feasible_count": 50, "delta_hv_pct": 0.3, "pareto_points": [{"metrics": {"mass_kg": 12.0, "margin_pct": 11.0}}]},
                ],
                robustness=[{"name": "m", "n_samples": 50, "nominal": 11.0, "p05": 9.0, "p95": 13.0, "p99": 13.5, "pass_rate": 1.0, "passed": True}],
            ),
        )
        assert r3["error_code"] == "INSUFFICIENT_UQ_SAMPLES"
        # Global cross-architecture Pareto frontier merged and HV convergence satisfied!
        dd = db.get_session(sess.session_id).deep_discovery_state
        assert len(dd["global_pareto_frontier"]) >= 1
        assert dd["converged"] is True
        assert dd["convergence_reason"] == "HYPERVOLUME_CONVERGENCE"


async def test_neurox_save_module_sandbox_import_security_and_colab(tmp_path: Path) -> None:
    db = NeuroxDB(db_path=tmp_path / "mod.db", traces_dir=tmp_path / "traces")
    artifacts_dir = tmp_path / "artifacts"
    server = create_server(db=db, artifacts_dir=artifacts_dir)
    try:
        init_res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Test reusable session modules",
                "domain": "physics",
                "effort_level": "Low",
                "quantitative_targets": {},
                "physical_constraints": [],
            },
        )
        sid = init_res["session_id"]
        # Seed grounding directly (avoid HTTP).
        NeuroxStateMachine(db).record_grounding(sid, _bundle(3, "mod"))

        # Reject reserved name (stdlib / neurox_check / numpy).
        for bad_name in ("os", "math", "neurox_check", "numpy", "123bad"):
            err = await _call_tool_json(
                server,
                "neurox_save_module",
                {"session_id": sid, "module_name": bad_name, "python_code": "X = 1\n"},
            )
            assert err["ok"] is False

        # Reject AST security violation before writing anything.
        sec = await _call_tool_json(
            server,
            "neurox_save_module",
            {
                "session_id": sid,
                "module_name": "evil_helper",
                "python_code": "import subprocess\nsubprocess.run(['echo', 'bad'])\n",
            },
        )
        assert sec["ok"] is False
        assert sec["error_code"] == "SECURITY_VIOLATION"
        assert not (artifacts_dir / sid / "lib" / "evil_helper.py").exists()

        # Save valid reusable physics module WITHOUT consuming an iteration.
        saved = await _call_tool_json(
            server,
            "neurox_save_module",
            {
                "session_id": sid,
                "module_name": "liner_physics",
                "python_code": "def hoop_stress(p_mpa, r_mm, t_mm):\n    return p_mpa * r_mm / t_mm\n",
            },
        )
        assert saved["ok"] is True
        assert db.get_session(sid).iteration_count == 0
        assert "liner_physics" in saved["saved_modules"]

        hyp = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "Use saved module",
                "mechanism": "Imports liner_physics directly.",
                "assumptions": [],
                "governing_equations": ["sigma = p*r/t"],
            },
        )
        rev = hyp["hypothesis_rev"]

        # Verify default timeout_sec=None uses preset default AND Colab script inlines saved module!
        py_res = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": rev,
                "python_code": (
                    "from liner_physics import hoop_stress\n"
                    "from neurox_check import emit_result\n"
                    "emit_result(True, metrics={'sigma': hoop_stress(15.0, 50.0, 1.5)})\n"
                ),
                "export_colab_script": True,
            },
        )
        assert py_res["passed"] is True
        assert py_res["result"]["metrics"]["sigma"] == pytest.approx(500.0)
        colab_path = Path(py_res["result"]["colab_script_path"])
        assert colab_path.is_file()

        # Run exported Colab script completely standalone outside session lib dir.
        run_dir = tmp_path / "standalone_colab"
        run_dir.mkdir()
        proc = subprocess.run(
            [sys.executable, str(colab_path)],
            cwd=str(run_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "ASSERT_PASS" in proc.stdout
    finally:
        db.close()


def test_finalize_report_latency_under_5_seconds(tmp_path: Path) -> None:
    db = NeuroxDB(db_path=tmp_path / "fast.db", traces_dir=tmp_path / "traces")
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    try:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session(
            "Latency benchmark session",
            "rocket",
            EffortLevel.ULTRA,
            quantitative_targets={"mass_kg_max": 30.0},
            pareto_objective={"minimize": ["mass_kg"], "maximize": ["margin_pct"]},
            deep_discovery=False,
        )
        # 60 grounding sources
        sm.record_grounding(sess.session_id, _bundle(60, "lat"))

        # Generate 4 real PNG artifacts
        png_artifacts: list[ArtifactInfo] = []
        for idx in range(4):
            p = art_dir / f"fig_{idx}.png"
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot([0, 1, 2], [idx, idx + 1, idx + 2])
            fig.savefig(p, dpi=80)
            plt.close(fig)
            png_artifacts.append(
                ArtifactInfo(
                    kind="png",
                    filename=p.name,
                    path=str(p),
                    size_bytes=p.stat().st_size,
                    valid=True,
                )
            )

        # 10 revisions with big Pareto/stdout payloads
        for i in range(1, 11):
            h = sm.submit_hypothesis(sess.session_id, f"Rev {i}", f"Mech {i}", branch_id=f"b{(i % 3)}")
            sm.record_python_result(
                sess.session_id,
                h.rev,
                PythonVerificationResult(
                    status=VerifierStatus.PASS,
                    passed=True,
                    metrics={"mass_kg": 20.0 - i * 0.5, "margin_pct": 8.0 + i * 0.3},
                    robustness=[{"name": "margin", "n_samples": 1000, "nominal": 10.0, "p05": 8.0, "p50": 10.0, "p95": 12.0, "p99": 12.5, "pass_rate": 1.0, "passed": True}],
                    pareto_optimization=[{"branch_id": h.branch_id, "total_evaluations": 1000, "feasible_count": 200, "delta_hv_pct": 0.2, "pareto_points": [{"metrics": {"mass_kg": 15.0 + j * 0.1, "margin_pct": 10.0 - j * 0.05}} for j in range(25)]}],
                    stdout="x" * 20000,
                    artifacts=png_artifacts if i == 10 else [],
                ),
            )
            if i < 10:
                sm.record_lean_result(
                    sess.session_id,
                    h.rev,
                    LeanVerificationResult(status=VerifierStatus.FAIL, passed=False, error="retry"),
                )
        sm.record_lean_result(
            sess.session_id,
            "rev_10",
            LeanVerificationResult(status=VerifierStatus.PASS, passed=True, metrics_bound=True, theorem_count=3, code_sha256="lsha"),
        )
        t0 = time.perf_counter()
        final = sm.finalize_report(sess.session_id, "# Fast Dossier Benchmark")
        elapsed = time.perf_counter() - t0
        assert final.status == FinalReportStatus.VERIFIED
        assert elapsed < 5.0, f"finalize_report took {elapsed:.2f}s (must be < 5.0s)"
        assert Path(final.dossier_html_path).is_file()

        # Also confirm compare_sessions emits new active-optimizer metrics.
        cmp_res = compare_sessions(db, sess.session_id, sess.session_id, label_a="Run A", label_b="Run B")
        assert cmp_res["session_a"]["mc_samples"] == 1000
        assert cmp_res["session_a"]["total_opt_evals"] == 1000
        assert "Total Optimizer Evals" in Path(cmp_res["comparison_html_path"]).read_text(encoding="utf-8")
    finally:
        db.close()


def test_vectorized_multiseed_optimize_pareto_and_lean_exports(tmp_path: Path) -> None:
    code = """
import numpy as np
from neurox_check import declare_fidelity, optimize_pareto, emit_result

seen_shapes = []

def batch_eval(X):
    # X has shape (N, 2) corresponding to (t, w)
    seen_shapes.append(list(X.shape))
    t = X[:, 0]
    w = X[:, 1]
    mass = 8.0 + 6.0 * t + 3.0 * w
    margin = 5.0 + 10.0 * (t ** 0.7) + 4.0 * np.sqrt(w)
    return {"mass_kg": mass, "margin_pct": margin}

opt = optimize_pareto(
    None,
    bounds={"t": (0.2, 2.0), "w": (0.1, 1.5)},
    objectives={"mass_kg": "min", "margin_pct": "max"},
    constraints={"margin_pct": {"min": 8.0}},
    budget=300,
    n_weights=5,
    seed=11,
    branch_id="vec_branch",
    batch_eval_fn=batch_eval,
    n_seeds=3,
)

declare_fidelity(
    3,
    "2D FEM",
    discretization_nodes=64,
    grid_convergence_delta_pct=0.25,
    cross_check_solver="scikit-fem",
    cross_check_delta_pct=1.4,
    cross_check_order="P2_quadratic_FEM",
    cross_check_dofs=4200,
    cross_check_conservation_err_pct=0.042,
    cross_check_refinement_deltas_pct=[0.8, 0.25],
)

emit_result(
    True,
    metrics={
        "max_batch_n": max(s[0] for s in seen_shapes),
        "knee_mass": opt["knee_point"]["metrics"]["mass_kg"],
    },
)
"""
    res = run_python_verifier(
        code,
        session_id="nx_vec_ms",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.PASS, res.failures or res.stderr
    assert res.metrics["max_batch_n"] >= 6
    assert len(res.pareto_optimization) == 1
    opt = res.pareto_optimization[0]
    assert opt["vectorized"] is True
    assert opt["n_seeds"] == 3
    assert opt["total_evaluations"] <= 300
    assert opt["feasible_count"] > 0
    assert opt["hv_seed_mean"] > 0.0
    assert opt["hv_seed_std"] >= 0.0
    assert opt["hv_seed_cv_pct"] >= 0.0
    assert res.fidelity["cross_check_order"] == "P2_quadratic_FEM"
    assert res.fidelity["cross_check_dofs"] == 4200
    assert res.fidelity["cross_check_conservation_err_pct"] == pytest.approx(0.042)

    lean_txt = Path(res.lean_metrics_path).read_text(encoding="utf-8")
    assert "def m_opt_seeds_nat : Nat := 3000" in lean_txt
    assert "def m_opt_hv_seed_cv_pct_nat : Nat :=" in lean_txt
    assert "def m_cross_check_dofs_nat : Nat := 4200000" in lean_txt
    assert "def m_cross_check_conservation_err_pct_nat : Nat := 42" in lean_txt


def test_multi_seed_opt_required_and_conservation_closure_gate(tmp_path: Path) -> None:
    # Sandbox check: conservation error > 0.1% emits CROSS_CHECK_CONSERVATION_FAILED.
    bad_cons = run_python_verifier(
        """
from neurox_check import declare_fidelity, emit_result
declare_fidelity(
    3,
    "2D FEM",
    discretization_nodes=40,
    grid_convergence_delta_pct=0.3,
    cross_check_solver="RK45_adaptive_ODE",
    cross_check_delta_pct=1.2,
    cross_check_order="RK45",
    cross_check_dofs=500,
    cross_check_conservation_err_pct=0.25,
)
emit_result(True, metrics={"x": 1.0})
""",
        session_id="nx_bad_cons",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert bad_cons.status == VerifierStatus.FAIL
    assert bad_cons.error_code == "CROSS_CHECK_CONSERVATION_FAILED"

    with NeuroxDB(db_path=tmp_path / "ms_gate.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)

        # Max (min_branches=3, min_opt_evals=500, min_opt_seeds=2) enforces MULTI_SEED_OPT_REQUIRED.
        mx = sm.init_session(
            "Max multi-seed gate",
            "aero",
            EffortLevel.MAX,
            quantitative_targets={"mass_kg_max": 30.0},
            pareto_objective={"minimize": ["mass_kg"], "maximize": ["margin_pct"]},
        )
        sm.record_grounding(mx.session_id, _bundle(25, "mx"))
        for i, bid in enumerate(("b1", "b2", "b3")):
            h = sm.submit_hypothesis(mx.session_id, f"Branch {bid}", f"topo {bid}", branch_id=bid)
            r = sm.record_python_result(
                mx.session_id,
                h.rev,
                PythonVerificationResult(
                    status=VerifierStatus.PASS,
                    passed=True,
                    metrics={"mass_kg": 15.0 - i, "margin_pct": 8.0 + i},
                    architecture={"topology_name": bid},
                    fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 32, "grid_convergence_delta_pct": 0.2, "passed": True},
                    pareto_optimization=[
                        {
                            "branch_id": bid,
                            "total_evaluations": 550,
                            "feasible_count": 60,
                            "delta_hv_pct": 0.2,
                            "n_seeds": 1,
                            "hv_seed_cv_pct": 0.0,
                            "vectorized": True,
                            "pareto_points": [{"metrics": {"mass_kg": 15.0 - i, "margin_pct": 8.0 + i}}],
                        }
                    ],
                ),
            )
        assert r["error_code"] == "MULTI_SEED_OPT_REQUIRED"

        # Upgrade all 3 branches to n_seeds=2 -> passes MULTI_SEED_OPT_REQUIRED and moves to INSUFFICIENT_UQ_SAMPLES.
        h_s = sm.submit_hypothesis(mx.session_id, "Multi-seed pass", "2 seeds", branch_id="b3")
        r_s = sm.record_python_result(
            mx.session_id,
            h_s.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 12.5, "margin_pct": 10.5},
                architecture={"topology_name": "b3", "seeded": True},
                fidelity={"rung": 2, "method": "FDM", "discretization_nodes": 32, "grid_convergence_delta_pct": 0.2, "passed": True},
                pareto_optimization=[
                    {
                        "branch_id": bid,
                        "total_evaluations": 600,
                        "feasible_count": 80,
                        "delta_hv_pct": 0.2,
                        "n_seeds": 2,
                        "hv_seed_cv_pct": 0.45,
                        "vectorized": True,
                        "pareto_points": [{"metrics": {"mass_kg": 12.5, "margin_pct": 10.5}}],
                    }
                    for bid in ("b1", "b2", "b3")
                ],
            ),
        )
        assert r_s["error_code"] == "INSUFFICIENT_UQ_SAMPLES"
        assert r_s["deep_discovery_status"]["max_opt_seeds"] == 2
        assert r_s["deep_discovery_status"]["hv_seed_cv_pct"] == pytest.approx(0.45)

        # Ultra requires cross_check_conservation_err_pct <= 0.1% (missing or > 0.1% both fail).
        ul = sm.init_session(
            "Ultra conservation closure gate",
            "propulsion",
            EffortLevel.ULTRA,
            quantitative_targets={"mass_kg_max": 30.0},
            pareto_objective={"minimize": ["mass_kg"], "maximize": ["margin_pct"]},
        )
        sm.record_grounding(ul.session_id, _bundle(30, "ul"))
        for i, bid in enumerate(("u1", "u2", "u3", "u4")):
            hu = sm.submit_hypothesis(ul.session_id, f"U {bid}", f"arch {bid}", branch_id=bid)
            ru = sm.record_python_result(
                ul.session_id,
                hu.rev,
                PythonVerificationResult(
                    status=VerifierStatus.PASS,
                    passed=True,
                    metrics={"mass_kg": 18.0 - i, "margin_pct": 9.0 + i},
                    architecture={"topology_name": bid},
                    fidelity={
                        "rung": 3,
                        "method": "2D FEM",
                        "discretization_nodes": 48,
                        "grid_convergence_delta_pct": 0.3,
                        "cross_check_solver": "scikit-fem",
                        "cross_check_delta_pct": 1.2,
                        "cross_check_order": "P2_quadratic_FEM",
                        "cross_check_dofs": 3200,
                        "passed": True,
                    },
                ),
            )
        assert ru["error_code"] == "CROSS_CHECK_CONSERVATION_FAILED"

        # Direct call with > 0.1% conservation error is rejected hard.
        h_bad = sm.submit_hypothesis(ul.session_id, "Bad closure", "0.2%", branch_id="u4")
        r_bad = sm.record_python_result(
            ul.session_id,
            h_bad.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 14.0, "margin_pct": 12.0},
                architecture={"topology_name": "u4", "closure": "bad"},
                fidelity={
                    "rung": 3,
                    "method": "2D FEM",
                    "discretization_nodes": 48,
                    "grid_convergence_delta_pct": 0.3,
                    "cross_check_solver": "scikit-fem",
                    "cross_check_delta_pct": 1.2,
                    "cross_check_conservation_err_pct": 0.2,
                    "passed": True,
                },
            ),
        )
        assert r_bad["status"] == VerifierStatus.FAIL.value
        assert r_bad["error_code"] == "CROSS_CHECK_CONSERVATION_FAILED"

        # Valid 0.05% closure clears conservation gate and advances to GLOBAL_OPTIMIZATION_REQUIRED!
        h_ok = sm.submit_hypothesis(ul.session_id, "Good closure", "0.05%", branch_id="u4")
        r_ok = sm.record_python_result(
            ul.session_id,
            h_ok.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"mass_kg": 14.0, "margin_pct": 12.0},
                architecture={"topology_name": "u4", "closure": "good"},
                fidelity={
                    "rung": 3,
                    "method": "2D FEM",
                    "discretization_nodes": 48,
                    "grid_convergence_delta_pct": 0.3,
                    "cross_check_solver": "scikit-fem",
                    "cross_check_delta_pct": 1.2,
                    "cross_check_order": "P2_quadratic_FEM",
                    "cross_check_dofs": 3200,
                    "cross_check_conservation_err_pct": 0.05,
                    "passed": True,
                },
            ),
        )
        assert r_ok["error_code"] == "GLOBAL_OPTIMIZATION_REQUIRED"
        assert r_ok["deep_discovery_status"]["cross_check_conservation_err_pct"] == pytest.approx(0.05)

        # Render Dossier & Compare Card and verify new audit fields appear.
        from neurox_mcp.reporting.dossier_export import export_html_dossier

        dossier_path = export_html_dossier(
            db,
            ul.session_id,
            summary_markdown="# Ultra Audit",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        d_html = dossier_path.read_text(encoding="utf-8")
        assert "P2_quadratic_FEM" in d_html
        assert "3200" in d_html
        assert "0.05%" in d_html
        assert "HV Seed CV:" in d_html
        assert "Vectorized:" in d_html

        cmp_res = compare_sessions(db, mx.session_id, ul.session_id, label_a="Max", label_b="Ultra")
        assert cmp_res["session_a"]["opt_seeds"] == 2
        assert cmp_res["session_a"]["hv_seed_cv_pct"] == pytest.approx(0.45)
        assert cmp_res["session_b"]["cross_check_conservation_err_pct"] == pytest.approx(0.05)
        c_html = Path(cmp_res["comparison_html_path"]).read_text(encoding="utf-8")
        assert "Opt Seeds" in c_html
        assert "HV Seed CV (%)" in c_html
        assert "Rung-3 Conservation Err (%)" in c_html


def test_optimize_pareto_knee_selection_avoids_numpy_truth_value_error() -> None:
    """Regression test: >25 frontier points with NumPy arrays must not crash knee selection."""
    from neurox_mcp.verifiers import neurox_check

    neurox_check.reset_checks()

    def eval_concave(x: dict[str, float]) -> dict[str, float]:
        t = x["t"]
        s = x["s"]
        return {
            "f1": t + s,
            "f2": 2.0 - t**2 - s**2,
        }

    opt = neurox_check.optimize_pareto(
        eval_concave,
        bounds={"t": (0.0, 1.0), "s": (0.0, 1.0)},
        objectives={"f1": "min", "f2": "min"},
        budget=150,
        n_weights=7,
        seed=42,
    )

    assert opt["pareto_count"] > 25
    assert len(opt["pareto_points"]) <= 25
    assert opt["knee_point"] is not None
    assert opt["knee_point"] in opt["pareto_points"]


def test_optimize_pareto_unit_hypercube_badly_scaled_multiseed() -> None:
    """Badly scaled 8D problem spanning 7 orders of magnitude converges cleanly across seeds."""
    import numpy as np
    from neurox_mcp.verifiers import neurox_check

    neurox_check.reset_checks()

    bounds = {
        "t_film_m": (1e-5, 1e-4),
        "span_m": (1.0, 100.0),
        "d_pipe_m": (1e-3, 1e-2),
        "n_fins": (10.0, 200.0),
        "q_flux": (1e4, 1e6),
        "alpha": (0.1, 0.9),
        "beta": (2.0, 20.0),
        "gamma": (1e-2, 1e-1),
    }
    keys = list(bounds.keys())
    lo = np.array([bounds[k][0] for k in keys], dtype=float)
    hi = np.array([bounds[k][1] for k in keys], dtype=float)
    span = hi - lo

    def batch_eval(X: Any) -> dict[str, Any]:
        # Normalize internally to inspect true bi-objective tradeoff across all 8 scales.
        U = (np.asarray(X, dtype=float) - lo) / span
        # Tradeoff: minimize f1 (wants u near 0) vs minimize f2 (wants u near 1).
        f1 = np.sum(U ** 2, axis=1) + 0.1 * U[:, 0]
        f2 = np.sum((1.0 - U) ** 2, axis=1) + 0.1 * (1.0 - U[:, 1])
        return {"loss_a": f1, "loss_b": f2}

    opt = neurox_check.optimize_pareto(
        None,
        bounds=bounds,
        objectives={"loss_a": "min", "loss_b": "min"},
        budget=2400,
        n_weights=5,
        seed=7,
        batch_eval_fn=batch_eval,
        n_seeds=3,
    )

    assert opt["vectorized"] is True
    assert opt["n_seeds"] == 3
    assert opt["total_evaluations"] <= 2400
    assert opt["pareto_count"] >= 5
    assert opt["hv_seed_mean"] > 0.0
    assert opt["hv_seed_cv_pct"] < 15.0

    # All returned x coordinates stay in physical units strictly within bounds.
    for pt in list(opt["pareto_points"]) + ([opt["knee_point"]] if opt["knee_point"] else []):
        for k, (b_lo, b_hi) in bounds.items():
            val = pt["x"][k]
            assert b_lo <= val <= b_hi, f"{k}={val} out of [{b_lo}, {b_hi}]"

    # Confirm tiny-scale variable t_film_m genuinely explored across [1e-5, 1e-4] (not stuck at 1e-5).
    t_vals = [pt["x"]["t_film_m"] for pt in opt["pareto_points"]]
    assert max(t_vals) - min(t_vals) > 1e-5

    # Confirm server instructions include hardware realism and dual reporting rules.
    from neurox_mcp.server import _SERVER_INSTRUCTIONS

    assert "orderable MPN" in _SERVER_INSTRUCTIONS
    assert "boundary conservatism" in _SERVER_INSTRUCTIONS
    assert "system-integration" in _SERVER_INSTRUCTIONS
    assert "Unconstrained Nominal Pareto Optimum" in _SERVER_INSTRUCTIONS
    assert "cost of safety" in _SERVER_INSTRUCTIONS
