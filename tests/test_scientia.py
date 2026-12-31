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


def test_discover_law_gp_nested_nonlinear_auto_trigger() -> None:
    import time

    neurox_check.reset_checks()
    rng = np.random.default_rng(42)
    n = 120
    # Three-variable dimensional input reducing to two dimensionless groups:
    # Pi_1 = c / K_ref, Pi_2 = E_a / kT -> nested sigmoid/Arrhenius law!
    c = rng.uniform(0.3, 3.0, n)
    k_ref = rng.uniform(0.8, 1.2, n)
    pi1 = c / k_ref
    pi2 = rng.uniform(-2.0, 2.0, n)
    y = 2.5 * pi1 / (1.0 + 0.8 * np.exp(-1.5 * pi2))
    # [M, L, T]: c=[1,-3,0], K_ref=[1,-3,0], Pi_2=[0,0,0]
    dim_mat = [[1, 1, 0], [-3, -3, 0]]
    X = np.column_stack([c, k_ref, pi2])

    t0 = time.perf_counter()
    res = neurox_check.discover_law(
        X,
        y,
        var_names=["c", "K_ref", "Theta"],
        dim_matrix=dim_mat,
        holdout_frac=0.2,
        max_terms=4,
        seed=42,
        mode="auto",
        gp_generations=35,
        gp_pop_size=100,
        gp_max_depth=4,
        gp_r2_trigger=0.995,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"GP discovery took too long: {elapsed:.2f}s"
    assert res["event_type"] == "SCIENTIA_DISCOVERED_LAW"
    assert res["method_used"] == "gp"
    assert res["dimensionless"] is True
    assert res["holdout_r2"] >= 0.995
    assert any(p.get("method_used") == "gp" for p in res["pareto_front"])


def test_discover_pde_noisy_1d_burgers_weak_form() -> None:
    neurox_check.reset_checks()
    rng = np.random.default_rng(7)
    nx = 128
    L = 2.0 * np.pi
    x = np.linspace(0.0, L, nx, endpoint=False)
    k_wave = np.fft.rfftfreq(nx, d=L / (2.0 * np.pi * nx))
    nu = 0.05

    # Accurate pseudospectral RK4 integration of 1D viscous Burgers' equation:
    # u_t = -u * u_x + nu * u_xx
    def rhs(u_val: np.ndarray) -> np.ndarray:
        u_hat = np.fft.rfft(u_val)
        ux = np.fft.irfft(1j * k_wave * u_hat, n=nx)
        uxx = np.fft.irfft(-(k_wave ** 2) * u_hat, n=nx)
        return -u_val * ux + nu * uxx

    u0 = np.sin(x) + 0.5 * np.sin(2.0 * x)
    dt = 0.002
    n_steps = 400  # T = 0.8
    save_every = 10
    frames = [u0.copy()]
    times = [0.0]
    u_cur = u0.copy()
    for step in range(1, n_steps + 1):
        k1 = rhs(u_cur)
        k2 = rhs(u_cur + 0.5 * dt * k1)
        k3 = rhs(u_cur + 0.5 * dt * k2)
        k4 = rhs(u_cur + dt * k3)
        u_cur = u_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if step % save_every == 0:
            frames.append(u_cur.copy())
            times.append(step * dt)

    t = np.array(times, dtype=float)
    u_clean = np.vstack(frames)
    noise = rng.normal(0.0, 0.015 * float(np.std(u_clean)), size=u_clean.shape)
    u_noisy = u_clean + noise

    res = neurox_check.discover_pde(
        u_noisy,
        (t, x),
        var_name="u",
        method="weak",
        poly_order=2,
        max_deriv=3,
        holdout_frac=0.2,
        max_terms=4,
        n_test_funcs=64,
        seed=42,
    )
    assert res["event_type"] == "SCIENTIA_DISCOVERED_PDE"
    assert res["method_used"] == "weak"
    assert res["dimension"] == 1
    assert res["holdout_r2"] >= 0.98
    assert set(res["terms"]) == {"u*u_x", "u_xx"}, f"Unexpected terms: {res['terms']} ({res['formula']})"
    assert res["coefficients"]["u*u_x"] == pytest.approx(-1.0, abs=0.12)
    assert res["coefficients"]["u_xx"] == pytest.approx(0.05, abs=0.015)


def test_discover_pde_2d_diffusion_and_dossier_ledger(tmp_path: Path) -> None:
    neurox_check.reset_checks()
    rng = np.random.default_rng(19)
    nt, ny, nx = 24, 28, 28
    t = np.linspace(0.0, 0.8, nt)
    y = np.linspace(0.0, np.pi, ny)
    x = np.linspace(0.0, np.pi, nx)
    T, Y, X = np.meshgrid(t, y, x, indexing="ij")
    D = 0.08
    # Exact analytical solution to u_t = D * (u_xx + u_yy).
    u_clean = (
        np.exp(-D * (1.0 + 1.0) * T) * np.sin(X) * np.sin(Y)
        + 0.6 * np.exp(-D * (4.0 + 1.0) * T) * np.sin(2.0 * X) * np.sin(Y)
        + 0.4 * np.exp(-D * (1.0 + 4.0) * T) * np.sin(X) * np.sin(2.0 * Y)
    )
    u_noisy = u_clean + rng.normal(0.0, 0.01 * float(np.std(u_clean)), size=u_clean.shape)

    res = neurox_check.discover_pde(
        u_noisy,
        (t, y, x),
        var_name="u",
        method="weak",
        poly_order=2,
        max_deriv=2,
        holdout_frac=0.2,
        max_terms=4,
        n_test_funcs=64,
        seed=42,
    )
    assert res["event_type"] == "SCIENTIA_DISCOVERED_PDE"
    assert res["method_used"] == "weak"
    assert res["dimension"] == 2
    assert res["holdout_r2"] >= 0.98
    terms = set(res["terms"])
    if "laplacian(u)" in terms:
        assert res["coefficients"]["laplacian(u)"] == pytest.approx(D, abs=0.01)
    else:
        assert {"u_xx", "u_yy"} <= terms
        assert res["coefficients"]["u_xx"] == pytest.approx(D, abs=0.01)
        assert res["coefficients"]["u_yy"] == pytest.approx(D, abs=0.01)

    # Confirm HTML Dossier renders SCIENTIA_DISCOVERED_PDE and law method_used.
    with NeuroxDB(db_path=tmp_path / "pde_d.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session("Scientia PDE Dossier", "physics", EffortLevel.SCIENTIA)
        sess.deep_discovery_state["scientia_records"] = [
            {
                "event_type": "SCIENTIA_DISCOVERED_LAW",
                "method_used": "gp",
                "formula": "3*c/(0.5*K_ref + c)",
                "holdout_r2": 0.9999,
                "holdout_rmse": 0.002,
                "complexity": 5,
                "pi_groups": ["Pi_1 = c/K_ref"],
            },
            res,
        ]
        db.update_session(sess)
        st = sm.get_status(sess.session_id)
        assert st["scientia_counts"]["discovered_pdes"] == 1
        d_path = export_html_dossier(
            db,
            sess.session_id,
            summary_markdown="# Scientia PDE Report",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        d_html = d_path.read_text(encoding="utf-8")
        assert "Scientia Discovery Ledger" in d_html
        assert "Discovered PDEs" in d_html
        assert "Discovered Scaling Laws" in d_html
        assert "gp" in d_html
        assert "weak" in d_html
        assert "2D" in d_html


def test_adversarial_board_caps_evidence_and_veto() -> None:
    neurox_check.reset_checks()

    def _mk(role: str, verdict: str = "PASS", test: str = "mc_corner_p99", margin: float = 12.5) -> dict[str, Any]:
        return {
            "role": role,
            "kill_hypothesis": f"{role} tries to break the candidate design.",
            "executable_test": test,
            "margin": margin,
            "verdict": verdict,
        }

    # 0 members rejected
    with pytest.raises(ValueError, match="at least 1"):
        neurox_check.run_adversarial_board("battery_pack", [], {"mass_kg": 40.0})

    # 6 members rejected (max 5)
    with pytest.raises(ValueError, match="at most 5"):
        neurox_check.run_adversarial_board(
            "battery_pack",
            [_mk(f"Specialist {i}") for i in range(6)],
            {"mass_kg": 40.0},
        )

    # Duplicate / overlapping roles rejected (case, punctuation, and word order)
    with pytest.raises(ValueError, match="Duplicate"):
        neurox_check.run_adversarial_board(
            "battery_pack",
            [_mk("Thermal Engineer"), _mk("Engineer, thermal!")],
            {"mass_kg": 40.0},
        )

    # Executable evidence enforced: prose-only / missing test or non-finite margin rejected on PASS
    for bad_test in ("", "N/A", "looks good", "manual"):
        with pytest.raises(ValueError, match="executable_test"):
            neurox_check.run_adversarial_board(
                "battery_pack",
                [_mk("Electrochemist", test=bad_test)],
                {"mass_kg": 40.0},
            )
    for bad_margin in (None, float("nan"), float("inf"), True, "high"):
        with pytest.raises(ValueError, match="margin"):
            neurox_check.run_adversarial_board(
                "battery_pack",
                [_mk("Electrochemist", margin=bad_margin)],  # type: ignore[arg-type]
                {"mass_kg": 40.0},
            )

    # 1..5 valid members accepted; single VETO blocks consensus even when neurox_verified=True
    veto_res = neurox_check.run_adversarial_board(
        "solid_state_battery",
        [
            _mk("Electrochemist", "PASS", "dendrite_flux_corner", 1.8),
            _mk("Thermal Engineer", "PASS", "adiabatic_runaway_sim", 24.0),
            _mk("Manufacturing Auditor", "VETO", "yield_stackup_mc", -4.2),
        ],
        candidate_metrics={"energy_wh_kg": 380.0, "cost_usd_kwh": 145.0},
        baseline_metrics={"energy_wh_kg": 320.0, "cost_usd_kwh": 120.0},
        neurox_verified=True,
    )
    assert veto_res["event_type"] == "SCIENTIA_ADVERSARIAL_BOARD"
    assert veto_res["board_passed"] is False
    assert veto_res["consensus_passed"] is False
    assert veto_res["status"] == "BOARD_VETO"
    assert veto_res["veto_roles"] == ["Manufacturing Auditor"]
    assert veto_res["deltas_vs_baseline"]["energy_wh_kg"] == pytest.approx(60.0)
    assert any("ADVERSARIAL_BOARD_VETO" in f for f in neurox_check._failures)

    # 5/5 PASS + neurox_verified=False still blocks consensus
    neurox_check.reset_checks()
    five_roles = [
        "Electrochemist",
        "Thermal Engineer",
        "Structural Analyst",
        "Manufacturing Auditor",
        "Formal Verifier",
    ]
    nx_fail = neurox_check.run_adversarial_board(
        "solid_state_battery",
        [_mk(r, "PASS", f"stress_{i}", float(i + 1)) for i, r in enumerate(five_roles)],
        candidate_metrics={"energy_wh_kg": 380.0},
        neurox_verified=False,
    )
    assert nx_fail["board_passed"] is True
    assert nx_fail["consensus_passed"] is False
    assert nx_fail["status"] == "NEUROX_FAILED"

    # Full 5/5 PASS + neurox_verified=True -> CONSENSUS_PASS
    neurox_check.reset_checks()
    full_pass = neurox_check.run_adversarial_board(
        "solid_state_battery",
        [_mk(r, "PASS", f"stress_{i}", float(i + 5)) for i, r in enumerate(five_roles)],
        candidate_metrics={"energy_wh_kg": 390.0},
        baseline_metrics={"energy_wh_kg": 320.0},
        neurox_verified=True,
    )
    assert full_pass["status"] == "CONSENSUS_PASS"
    assert full_pass["consensus_passed"] is True
    assert full_pass["member_count"] == 5
    assert full_pass["pass_count"] == 5
    assert neurox_check._failures == []


def test_regression_lock_and_dossier_rendering(tmp_path: Path) -> None:
    neurox_check.reset_checks()

    locked = [
        {"name": "thermal_margin_C", "metric": "thermal_margin_C", "direction": "ge", "min_value": 10.0},
        {"name": "mass_kg", "metric": "mass_kg", "direction": "le"},
        {"name": "z3_safe", "metric": "z3_safe", "direction": "bool_true"},
        {"name": "lean_proved", "metric": "lean_proved", "direction": "bool_true"},
        {"name": "board_min_margin", "metric": "board_min_margin", "direction": "ge"},
    ]
    baseline = {
        "thermal_margin_C": 15.0,
        "mass_kg": 42.0,
        "z3_safe": True,
        "lean_proved": True,
        "board_min_margin": 3.5,
        "cost_usd": 1200.0,
    }
    # Valid Pareto improvement: lower mass & cost, equal/higher margins, bool invariants True
    improved = {
        "thermal_margin_C": 16.5,
        "mass_kg": 38.5,
        "z3_safe": True,
        "lean_proved": True,
        "board_min_margin": 4.0,
        "cost_usd": 1090.0,
    }
    acc = neurox_check.verify_regression_lock(
        locked,
        baseline,
        improved,
        primary_objectives={"mass_kg": "min", "cost_usd": "min"},
        lock_name="post_pass_refinement_1",
    )
    assert acc["event_type"] == "SCIENTIA_REGRESSION_LOCK"
    assert acc["accepted"] is True
    assert acc["status"] == "ACCEPTED"
    assert acc["regressed_invariants"] == []
    assert set(acc["improved_objectives"]) == {"mass_kg", "cost_usd"}

    # Regressed refinement: better mass, but regressed board_min_margin and lean_proved -> REJECTED
    regressed = {
        "thermal_margin_C": 15.0,
        "mass_kg": 34.0,
        "z3_safe": True,
        "lean_proved": False,
        "board_min_margin": 2.9,
        "cost_usd": 990.0,
    }
    rej = neurox_check.verify_regression_lock(
        locked,
        baseline,
        regressed,
        primary_objectives={"mass_kg": "min"},
        lock_name="post_pass_refinement_bad",
    )
    assert rej["accepted"] is False
    assert rej["status"] == "REGRESSION_REJECTED"
    assert set(rej["regressed_invariants"]) == {"lean_proved", "board_min_margin"}

    # Identical snapshot: no regression, no improvement -> NO_IMPROVEMENT_REJECTED
    flat = neurox_check.verify_regression_lock(
        locked,
        baseline,
        dict(baseline),
        primary_objectives={"mass_kg": "min"},
        lock_name="no_op_refinement",
    )
    assert flat["accepted"] is False
    assert flat["status"] == "NO_IMPROVEMENT_REJECTED"

    # Sandbox end-to-end check (verifies board veto fails closed + pass emits board & lock records)
    sb_code = """
import neurox_check

b = neurox_check.run_adversarial_board(
    "nozzle_cooling",
    [
        {
            "role": "Thermal Engineer",
            "kill_hypothesis": "Film boiling dryout at peak flux",
            "executable_test": "chf_axial_sweep_n200",
            "margin": 18.4,
            "verdict": "PASS",
            "unit": "%",
        },
        {
            "role": "Structural Analyst",
            "kill_hypothesis": "Combined hoop + thermal yield exceeded",
            "executable_test": "yield_corner_mc_2500",
            "margin": 1.32,
            "verdict": "PASS",
            "unit": "SF",
        },
    ],
    candidate_metrics={"mass_kg": 18.5, "thermal_margin_pct": 18.4},
    baseline_metrics={"mass_kg": 21.0, "thermal_margin_pct": 15.0},
    neurox_verified=True,
)
lk = neurox_check.verify_regression_lock(
    [{"name": "thermal_margin_pct", "direction": "ge"}, {"name": "mass_kg", "direction": "le"}],
    {"mass_kg": 21.0, "thermal_margin_pct": 15.0},
    {"mass_kg": 18.5, "thermal_margin_pct": 18.4},
    primary_objectives={"mass_kg": "min"},
)
neurox_check.emit_result(True, metrics={"board_pass": b["pass_count"], "lock_ok": 1 if lk["accepted"] else 0})
"""
    sb = run_python_verifier(
        sb_code,
        session_id="nx_sci_board",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        export_colab_script=True,
    )
    assert sb.status == VerifierStatus.PASS, sb.failures or sb.stderr
    assert any(r.get("event_type") == "SCIENTIA_ADVERSARIAL_BOARD" for r in sb.scientia_records)
    assert any(r.get("event_type") == "SCIENTIA_REGRESSION_LOCK" for r in sb.scientia_records)

    # Dossier HTML rendering includes Adversarial Review Board & Regression-Lock Optimization
    with NeuroxDB(db_path=tmp_path / "board_d.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session("Board Dossier", "propulsion", EffortLevel.SCIENTIA)
        sess.deep_discovery_state["scientia_records"] = sb.scientia_records
        db.update_session(sess)
        d_path = export_html_dossier(
            db,
            sess.session_id,
            summary_markdown="# Scientia Board Report",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        d_html = d_path.read_text(encoding="utf-8")
        assert "Scientia Discovery Ledger" in d_html
        assert "Adversarial Review Board &amp; Regression-Lock Optimization" in d_html
        assert "Thermal Engineer" in d_html
        assert "chf_axial_sweep_n200" in d_html
        assert "CONSENSUS_PASS" in d_html
        assert "ACCEPTED" in d_html

        # Existing non-Scientia dossier remains free of board/ledger section
        plain = sm.init_session("Plain Dossier", "propulsion", EffortLevel.LOW)
        p_path = export_html_dossier(
            db,
            plain.session_id,
            summary_markdown="# Plain",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        assert "Adversarial Review Board" not in p_path.read_text(encoding="utf-8")
