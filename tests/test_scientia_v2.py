"""Offline unit & integration tests for Neurox Scientia v2.0 de novo discovery engines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neurox_mcp.models import (
    EffortLevel,
    GroundingBundle,
    GroundingSource,
    PythonVerificationResult,
    SourceType,
    VerifierStatus,
)
from neurox_mcp.reporting.dossier_export import export_html_dossier
from neurox_mcp.server import create_server
from neurox_mcp.state_machine import NeuroxStateMachine
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import materials_discovery, neurox_check, topology_discovery
from neurox_mcp.verifiers.novelty_audit import run_novelty_audit
from neurox_mcp.verifiers.python_sandbox import _validate_ast_security, run_python_verifier


def _bundle(n: int = 30, prefix: str = "v2") -> GroundingBundle:
    return GroundingBundle(
        queries=[f"scientia v2 q1 {prefix}", f"scientia v2 q2 {prefix}"],
        sources=[
            GroundingSource(
                source_type=SourceType.OPENALEX,
                source_id=f"W{prefix}{i}",
                title=f"Scientia v2 Paper {i}",
                url=f"https://doi.org/10.1000/{prefix}.{i}",
            )
            for i in range(n)
        ],
    )


def test_materials_discovery_crystal_molecule_and_stability() -> None:
    neurox_check.reset_checks()

    crystals = materials_discovery.invent_crystal_candidates(
        "Li2S",
        substitutions={"S": ["Se", "O"], "Li": ["Na"]},
        dopants={"Na": 0.1},
        max_candidates=10,
        check_charge_neutral=True,
    )
    assert crystals["event_type"] == "SCIENTIA_V2_CRYSTAL_INVENTION"
    assert crystals["candidate_count"] >= 2
    assert all(c["charge_neutral"] for c in crystals["candidates"])
    formulas = {c["formula"] for c in crystals["candidates"]}
    assert "Li2Se" in formulas or "Na2S" in formulas

    stab = materials_discovery.evaluate_candidate_stability(
        crystals["candidates"][0],
        reference_phases=[{"formula": "Li2S", "energy_per_atom_ev": -0.2}],
    )
    assert stab["event_type"] == "SCIENTIA_V2_STABILITY_EVAL"
    assert stab["candidate_type"] == "crystal"
    assert isinstance(stab["e_hull_ev_atom"], float)
    assert stab["stability_class"] in {
        "THERMODYNAMICALLY_STABLE",
        "METASTABLE_SYNTHESIZABLE",
        "UNSTABLE",
    }

    mols = materials_discovery.invent_molecule_candidates("CCOC(=O)C", max_candidates=6)
    assert mols["event_type"] == "SCIENTIA_V2_MOLECULE_INVENTION"
    assert mols["candidate_count"] >= 1
    assert mols["backend"] == "rdkit"
    m_stab = materials_discovery.evaluate_candidate_stability(mols["candidates"][0])
    assert m_stab["valid"] is True
    assert 1.0 <= m_stab["sa_score"] <= 10.0


@pytest.mark.parametrize(
    "mode",
    ["thermal_conduction", "structural_compliance", "magnetic_flux"],
)
def test_topology_optimization_2d_beats_uniform_baseline(mode: str) -> None:
    neurox_check.reset_checks()
    res = topology_discovery.optimize_topology_2d(
        mode=mode,
        nx=14,
        ny=10,
        vol_frac=0.4,
        n_iter=12,
    )
    assert res["event_type"] == "SCIENTIA_V2_TOPOLOGY_OPT"
    assert res["mode"] == mode
    assert res["beats_baseline"] is True
    assert res["final_objective"] < res["baseline_objective"]
    assert res["improvement_pct"] > 0.0
    assert abs(res["final_volume_fraction"] - 0.4) < 0.05
    assert len(res["density_binary"]) == 10
    assert len(res["density_binary"][0]) == 14
    assert res["manufacturability"]["connected_components"] >= 1


def test_discover_law_v2_and_pde_v2_ood_generalization() -> None:
    neurox_check.reset_checks()
    rng = np.random.default_rng(7)
    n = 80
    rho = rng.uniform(0.5, 2.0, n)
    v = rng.uniform(2.0, 20.0, n)
    area = rng.uniform(0.2, 1.0, n)
    X = np.column_stack([rho, v, area])
    y = 0.4 * rho * (v ** 2) * area
    dim_matrix = [[1, 0, 0], [-3, 1, 2], [0, -1, 0]]

    law = neurox_check.discover_law_v2(
        X,
        y,
        ["rho", "v", "A"],
        dim_matrix=dim_matrix,
        target_dim=[1, 1, -2],
        ood_split_col=1,  # Extrapolate to highest velocities!
        ood_frac=0.25,
        min_ood_r2=0.95,
        max_ood_rel_err=0.05,
        seed=42,
    )
    assert law["event_type"] == "SCIENTIA_V2_LAW_DISCOVERY"
    assert law["generalization_passed"] is True
    assert law["status"] == "VERIFIED_LAW"
    assert law["ood_r2"] >= 0.99

    # 1D Diffusion PDE OOD late-time generalization test
    nt, nx = 40, 48
    t = np.linspace(0.0, 1.2, nt)
    x = np.linspace(0.0, np.pi, nx)
    T, Xg = np.meshgrid(t, x, indexing="ij")
    D = 0.1
    u = np.exp(-D * T) * np.sin(Xg) + 0.5 * np.exp(-4.0 * D * T) * np.sin(2.0 * Xg)

    pde = neurox_check.discover_pde_v2(
        u,
        (t, x),
        var_name="u",
        method="weak",
        poly_order=1,
        max_deriv=2,
        ood_time_frac=0.25,
        n_test_funcs=48,
        min_ood_r2=0.90,
        seed=42,
    )
    assert pde["event_type"] == "SCIENTIA_V2_PDE_DISCOVERY"
    assert pde["generalization_passed"] is True
    assert pde["status"] == "VERIFIED_PDE"
    assert pde["ood_r2"] >= 0.95


def test_two_phase_wild_idea_sandbox_and_negative_results(tmp_path: Path) -> None:
    with NeuroxDB(db_path=tmp_path / "tp.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session(
            "De novo solid electrolyte",
            "battery",
            EffortLevel.EXTRA_HIGH,
            deep_discovery=False,
            two_phase_discovery=True,
            target_novelty_tier=2,
        )
        assert sess.discovery_phase == "DIVERGENT_EXPLORATION"
        sm.record_grounding(sess.session_id, _bundle(15, "tp"))

        # 1. Baseline branch passes
        h1 = sm.submit_hypothesis(
            sess.session_id,
            "Conventional sulfide baseline",
            "Standard Li2S",
            branch_id="baseline_li2s",
            novelty_mechanism="baseline",
        )
        sm.record_python_result(
            sess.session_id,
            h1.rev,
            PythonVerificationResult(status=VerifierStatus.PASS, passed=True, metrics={"cond": 1.0}),
        )
        st1 = sm.get_status(sess.session_id)
        assert st1["discovery_phase"] == "DIVERGENT_EXPLORATION"

        # 2. Wild branch #1 fails -> logged as structured Negative Result
        h2 = sm.submit_hypothesis(
            sess.session_id,
            "Wild unstable halide",
            "Hypothetical super-doped halide",
            branch_id="wild_mat_1",
            novelty_mechanism="de_novo_material",
        )
        sm.record_python_result(
            sess.session_id,
            h2.rev,
            PythonVerificationResult(
                status=VerifierStatus.FAIL,
                passed=False,
                failures=["E_hull = 0.35 eV/atom exceeds stability threshold."],
                error_code="STABILITY_FAIL",
            ),
        )
        st2 = sm.get_status(sess.session_id)
        assert st2["discovery_phase"] == "DIVERGENT_EXPLORATION"
        assert st2["negative_results_count"] == 1

        # 3. Wild branch #2 evaluated -> advances automatically to ADVERSARIAL_SURVIVAL!
        h3 = sm.submit_hypothesis(
            sess.session_id,
            "Blank-slate thermal topology",
            "SIMP heat spreader",
            branch_id="wild_topo_2",
            novelty_mechanism="blank_slate_topology",
        )
        sm.record_python_result(
            sess.session_id,
            h3.rev,
            PythonVerificationResult(status=VerifierStatus.PASS, passed=True, metrics={"cond": 1.8}),
        )
        st3 = sm.get_status(sess.session_id)
        assert st3["discovery_phase"] == "ADVERSARIAL_SURVIVAL"
        assert set(st3["wild_branches"].keys()) == {"wild_mat_1", "wild_topo_2"}

        d_path = export_html_dossier(
            db,
            sess.session_id,
            summary_markdown="# Two-Phase Report",
            final_status="UNVERIFIED_GAPS",
            artifacts=[],
        )
        d_html = d_path.read_text(encoding="utf-8")
        assert "Negative Results Ledger" in d_html
        assert "wild_mat_1" in d_html


async def test_novelty_audit_tiers_and_finalize_honesty_flag(tmp_path: Path) -> None:
    # Tier 0: exact prior-art match found
    t0 = await run_novelty_audit(
        formula="LiCoO2",
        e_hull_ev_atom=0.0,
        offline_mock_hits={"materials_project": [{"formula": "LiCoO2", "id": "mp-22526"}]},
    )
    assert t0["novelty_tier"] == 0 and t0["novelty_label"] == "TIER_0_PARAM_OPT"

    # Tier 1: uncharacterized formula missing E_hull check
    t1 = await run_novelty_audit(
        formula="Li2Zr0.5Hf0.5SSe",
        e_hull_ev_atom=None,
        offline_mock_hits={"openalex": [{"title": "Related sulfide conductors"}]},
    )
    assert t1["novelty_tier"] == 1 and t1["novelty_label"] == "TIER_1_COMBINATION"

    # Tier 2: zero exact prior-art matches + stable E_hull
    t2 = await run_novelty_audit(
        formula="Li2Zr0.5Hf0.5SSe",
        e_hull_ev_atom=0.018,
        novelty_mechanism="de_novo_material",
        offline_mock_hits={"openalex": [{"title": "Background review of ionic conductors"}]},
    )
    assert t2["novelty_tier"] == 2 and t2["novelty_label"] == "TIER_2_DE_NOVO"

    # MCP tool + honesty flag on finalize_report when targeting Tier 2 but achieving Tier 0
    db = NeuroxDB(db_path=tmp_path / "nov.db", traces_dir=tmp_path / "traces")
    try:
        sm = NeuroxStateMachine(db)
        server = create_server(db=db, artifacts_dir=tmp_path / "artifacts")
        sess = sm.init_session(
            "Target Tier 2",
            "materials",
            EffortLevel.LOW,
            two_phase_discovery=False,
            target_novelty_tier=2,
        )
        sm.record_grounding(sess.session_id, _bundle(3, "nov"))
        h = sm.submit_hypothesis(sess.session_id, "Known LiCoO2", "baseline")
        sm.record_python_result(
            sess.session_id,
            h.rev,
            PythonVerificationResult(status=VerifierStatus.PASS, passed=True, metrics={"x": 1.0}),
        )
        await server.call_tool(
            "neurox_novelty_audit",
            {
                "session_id": sess.session_id,
                "formula": "LiCoO2",
                "offline_mock_hits": {"materials_project": [{"formula": "LiCoO2", "exact": True}]},
            },
        )
        fin = sm.finalize_report(sess.session_id, "# Final Report")
        assert any("NOVELTY_TIER_SHORTFALL" in fl for fl in fin.honesty_flags)
        assert "Novelty Honesty Notice" in fin.summary_markdown
    finally:
        db.close()


def test_scientia_v2_sandbox_execution_and_ast_safety(tmp_path: Path) -> None:
    viols, syn = _validate_ast_security("import pymatgen\nimport ase\nimport pysindy\n")
    assert syn is None and viols == []
    bad_viols, _ = _validate_ast_security("import os\n")
    assert any("os" in v for v in bad_viols)

    code = """
import neurox_check

cands = neurox_check.invent_crystal_candidates("Li2S", substitutions={"S": ["Se"]}, max_candidates=4)
st = neurox_check.evaluate_candidate_stability(cands["candidates"][0])
topo = neurox_check.optimize_topology_2d("thermal_conduction", nx=10, ny=8, vol_frac=0.4, n_iter=6)
neurox_check.emit_result(
    True,
    metrics={
        "n_crystals": cands["candidate_count"],
        "e_hull": st["e_hull_ev_atom"],
        "topo_imp_pct": topo["improvement_pct"],
    },
)
"""
    sb = run_python_verifier(
        code,
        session_id="nx_sci_v2",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        export_colab_script=True,
    )
    assert sb.status == VerifierStatus.PASS, sb.failures or sb.stderr
    assert sb.metrics["n_crystals"] >= 1
    assert sb.metrics["topo_imp_pct"] > 0.0
    assert Path(sb.colab_script_path).is_file()
    colab_txt = Path(sb.colab_script_path).read_text(encoding="utf-8")
    assert "_MAT_DISC_SOURCE" in colab_txt and "_TOPO_DISC_SOURCE" in colab_txt
