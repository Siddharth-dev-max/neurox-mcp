"""Offline regression tests for engineering guardrails exposed by run nx_b5af4393682f."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
from neurox_mcp.state_machine import (
    VALIDATION_SCOPE_LABEL,
    NeuroxStateMachine,
    StateTransitionError,
)
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import engineering_guardrails as eg
from neurox_mcp.verifiers import materials_discovery as md
from neurox_mcp.verifiers.python_sandbox import run_python_verifier


def _make_sm(tmp_path: Path) -> tuple[NeuroxDB, NeuroxStateMachine]:
    db = NeuroxDB(
        db_path=tmp_path / "sessions.db",
        traces_dir=tmp_path / "traces",
    )
    return db, NeuroxStateMachine(db)


def _ground_session(sm: NeuroxStateMachine, session_id: str, n_sources: int = 10) -> None:
    sources = [
        GroundingSource(
            source_type=SourceType.OPENALEX,
            source_id=f"https://openalex.org/W900{i}",
            title=f"Motor reference {i}",
            query="high-speed PM motor",
        )
        for i in range(n_sources)
    ]
    sm.record_grounding(
        session_id,
        GroundingBundle(queries=["high-speed PM motor", "ThMn12 magnet"], sources=sources),
    )


def _pass_lean() -> LeanVerificationResult:
    return LeanVerificationResult(
        status=VerifierStatus.PASS,
        passed=True,
        exit_code=0,
        metrics_bound=True,
        theorem_count=1,
        code_sha256="b" * 64,
        duration_ms=5,
    )


# ---------------------------------------------------------------------------
# 1. Stoichiometric & BOM mass-accounting guardrail
# ---------------------------------------------------------------------------


def test_stoichiometry_conflation_nx_b5af4393682f_fails() -> None:
    """0.684 kg Sm conflated as 0.684 kg Fe6Co6Sm must fail and flag corrected mass."""
    res = eg.check_bom_stoichiometry(
        [
            {
                "name": "rotor_magnets",
                "formula": "Fe6Co6Sm",
                "alloy_mass_kg": 0.684,
                "elemental_re_mass_kg": 0.684,
                "element": "Sm",
            },
            {"name": "motor_structure_and_gearbox", "alloy_mass_kg": 19.556},
        ],
        headline_metrics={"total_pm_mass_kg": 0.684, "elemental_Sm_mass_kg": 0.684},
        nominal_mass_limit_kg=25.0,
        adversarial_mass_factor=1.10,
    )
    assert res["passed"] is False
    assert "STOICHIOMETRY_MASS_CONFLATION" in res["error_codes"]
    assert "BOM_MASS_LIMIT_EXCEEDED" in res["error_codes"]
    assert "pymatgen" in res["backends"]
    # Sm wt fraction in Fe6Co6Sm is ~0.17921 -> ~3.817 kg alloy
    assert res["components"][0]["corrected_alloy_mass_kg"] == pytest.approx(3.8168, rel=0.01)
    assert res["adversarial_corrected_mass_kg"] > 25.0


def test_stoichiometry_valid_explicit_fields_passes() -> None:
    res = eg.check_bom_stoichiometry(
        [
            {
                "name": "rotor_magnets",
                "formula": "Fe6Co6Sm",
                "alloy_mass_kg": 3.816,
                "elemental_re_mass_kg": 0.684,
                "element": "Sm",
            },
            {"name": "stator_and_gearbox", "alloy_mass_kg": 16.424},
        ],
        headline_metrics={"total_pm_mass_kg": 3.816, "elemental_Sm_mass_kg": 0.684},
        nominal_mass_limit_kg=25.0,
        adversarial_mass_factor=1.10,
    )
    assert res["passed"] is True
    assert res["error_codes"] == []
    assert res["total_corrected_mass_kg"] == pytest.approx(20.24, abs=1e-3)
    assert res["adversarial_corrected_mass_kg"] == pytest.approx(22.264, abs=1e-3)


def test_stoichiometry_ambiguous_legacy_mass_kg_rejected() -> None:
    res = eg.check_bom_stoichiometry(
        [
            {
                "name": "rotor_magnets",
                "formula": "Fe6Co6Sm",
                "mass_kg": 3.816,
                "elemental_re_mass_kg": 0.684,
            }
        ]
    )
    assert res["passed"] is False
    assert "BOM_SCHEMA_AMBIGUOUS" in res["error_codes"]


# ---------------------------------------------------------------------------
# 2. Drivetrain loss-budget guardrail
# ---------------------------------------------------------------------------


def test_loss_budget_nx_b5af4393682f_incomplete_fails() -> None:
    """98.31% motor + 4.8:1 planetary gearbox without itemized gear/core/churning losses fails."""
    res = eg.check_loss_budget(
        eta_system_pct=98.31,
        stages=[{"name": "stator_copper_i2r", "loss_W": 14480.0}],
        has_gearbox=True,
        gearbox_ratio=4.8,
        output_power_W=842390.0,
    )
    assert res["passed"] is False
    assert res["error_code"] == "LOSS_BUDGET_INCOMPLETE"
    assert "core_eddy" in res["missing_categories"]
    assert "windage_churning" in res["missing_categories"]
    assert "gearbox_mesh_bearing" in res["missing_categories"]


def test_loss_budget_implied_loss_mismatch_fails() -> None:
    res = eg.check_loss_budget(
        eta_system_pct=98.31,
        stages=[
            {"name": "copper_i2r", "loss_W": 6000.0},
            {"name": "core_eddy", "loss_W": 3500.0},
            {"name": "windage_churning", "loss_W": 2500.0},
            {"name": "gearbox_mesh_bearing", "loss_W": 9000.0},
        ],
        has_gearbox=True,
        gearbox_ratio=4.8,
        output_power_W=842390.0,
    )
    assert res["passed"] is False
    assert "LOSS_BUDGET_VIOLATION" in res["error_codes"]


def test_loss_budget_complete_consistent_passes() -> None:
    res = eg.check_loss_budget(
        eta_system_pct=96.0,
        stages=[
            {"name": "copper_i2r", "eta_pct": 99.0, "loss_W": 8400.0},
            {"name": "core_eddy", "eta_pct": 99.1, "loss_W": 7560.0},
            {"name": "windage_churning", "eta_pct": 99.2, "loss_W": 6720.0},
            {"name": "gearbox_mesh_bearing", "eta_pct": 98.7, "loss_W": 10920.0},
        ],
        has_gearbox=True,
        gearbox_ratio=4.8,
        output_power_W=840000.0,
    )
    assert res["passed"] is True
    assert res["missing_categories"] == []


# ---------------------------------------------------------------------------
# 3. Subsystem mechanical envelope guardrail
# ---------------------------------------------------------------------------


def test_gearbox_envelope_nx_b5af4393682f_flags_unverified() -> None:
    """3.40 kg / 2,340 N*m gearbox (~688 N*m/kg) without gear stress calc triggers flag."""
    res = eg.check_subsystem_envelope(
        "planetary_gearbox_4.8",
        mass_kg=3.40,
        torque_Nm=2340.15,
        has_stress_calc=False,
    )
    assert res["passed"] is False
    assert res["error_code"] == "UNVERIFIED_SUBSYSTEM_ENVELOPE"
    assert "UNVERIFIED_SUBSYSTEM_ENVELOPE" in res["flags"]
    assert res["torque_density_Nm_per_kg"] == pytest.approx(688.279, abs=1e-2)


def test_gearbox_envelope_with_agma_passes() -> None:
    res = eg.check_subsystem_envelope(
        "planetary_gearbox_4.8",
        mass_kg=3.40,
        torque_Nm=2340.15,
        has_stress_calc=True,
        agma_bending_sf=2.60,
        agma_contact_sf=1.564,
    )
    assert res["passed"] is True
    assert res["stress_verified"] is True
    assert res["stress_standard"] == "AGMA"


# ---------------------------------------------------------------------------
# 4. Material manufacturability TRL metadata & gate
# ---------------------------------------------------------------------------


def test_material_trl_classification_and_discovery_metadata() -> None:
    fe6 = md.classify_material_trl("Fe6Co6Sm", record_audit=False)
    assert fe6["trl"] < 7
    assert fe6["manufacturability_tier"] == "LAB_SCALE_TRL1_3"
    assert fe6["shortfall"] is True
    fb_formulas = {fb["formula"] for fb in fe6["trl7_fallback"]}
    assert "Sm2Co17" in fb_formulas
    assert "Nd2Fe14B" in fb_formulas

    sm2 = md.classify_material_trl("Sm2Co17", record_audit=False)
    assert sm2["trl"] >= 7
    assert sm2["manufacturability_tier"] == "COMMERCIAL_TRL7_PLUS"
    assert sm2["shortfall"] is False

    stab = md.evaluate_candidate_stability("Fe6Co6Sm")
    assert stab["trl"] == 3
    assert stab["manufacturability_tier"] == "LAB_SCALE_TRL1_3"
    assert stab["commercial_availability_note"]

    crys = md.invent_crystal_candidates("LiCoO2", substitutions={"Co": ["Ni"]}, max_candidates=2)
    assert crys["candidates"]
    assert crys["candidates"][0]["trl"] == 1
    assert crys["candidates"][0]["manufacturability_tier"] == "DE_NOVO_UNSYNTHESIZED"


# ---------------------------------------------------------------------------
# 5. End-to-end sandbox + state machine + JSON/HTML scope honesty tests
# ---------------------------------------------------------------------------


def test_sandbox_executes_guardrails_and_blocks_conflation(tmp_path: Path) -> None:
    bad_code = """
import neurox_check
neurox_check.check_bom_stoichiometry(
    [{"name": "pm", "formula": "Fe6Co6Sm", "alloy_mass_kg": 0.684, "elemental_re_mass_kg": 0.684}],
    nominal_mass_limit_kg=25.0,
)
neurox_check.emit_result(True, {"total_pm_mass_kg": 0.684, "elemental_Sm_mass_kg": 0.684})
"""
    res = run_python_verifier(
        bad_code,
        session_id="nx_test_stoich",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path / "artifacts",
    )
    assert res.passed is False
    assert res.status == VerifierStatus.FAIL
    assert res.error_code == "STOICHIOMETRY_MASS_CONFLATION"
    assert res.bom_checks and res.bom_checks[0]["passed"] is False


def test_finalize_downgrades_low_trl_and_writes_honest_scope(tmp_path: Path) -> None:
    db, sm = _make_sm(tmp_path)
    try:
        sess = sm.init_session(
            goal="800 V EV propulsion motor with Fe6Co6Sm magnet",
            domain="electric_machines",
            effort_level=EffortLevel.HIGH,
            quantitative_targets={"peak_power_kW": {"min": 750.0}},
            physical_constraints=["Total mass <= 25 kg"],
            deep_discovery=False,
        )
        _ground_session(sm, sess.session_id)
        hyp = sm.submit_hypothesis(
            sess.session_id,
            title="Fe6Co6Sm IPM + planetary gearbox",
            mechanism="High-flux ThMn12 rotor magnet with 4.8:1 reduction",
        )
        py_res = PythonVerificationResult(
            status=VerifierStatus.PASS,
            passed=True,
            metrics={"peak_power_kW": 842.39, "total_pm_mass_kg": 3.816, "elemental_Sm_mass_kg": 0.684},
            bom_checks=[
                eg.check_bom_stoichiometry(
                    [
                        {
                            "name": "rotor_magnets",
                            "formula": "Fe6Co6Sm",
                            "alloy_mass_kg": 3.816,
                            "elemental_re_mass_kg": 0.684,
                            "element": "Sm",
                        },
                        {"name": "structure_and_gearbox", "alloy_mass_kg": 16.424},
                    ],
                    nominal_mass_limit_kg=25.0,
                )
            ],
            loss_budget_checks=[
                eg.check_loss_budget(
                    eta_system_pct=96.0,
                    stages=[
                        {"name": "copper_i2r", "eta_pct": 99.0, "loss_W": 8400.0},
                        {"name": "core_eddy", "eta_pct": 99.1, "loss_W": 7560.0},
                        {"name": "windage_churning", "eta_pct": 99.2, "loss_W": 6720.0},
                        {"name": "gearbox_mesh_bearing", "eta_pct": 98.7, "loss_W": 10920.0},
                    ],
                    has_gearbox=True,
                    output_power_W=840000.0,
                )
            ],
            envelope_checks=[
                eg.check_subsystem_envelope(
                    "planetary_gearbox_4.8",
                    mass_kg=3.40,
                    torque_Nm=2340.15,
                    has_stress_calc=True,
                    agma_bending_sf=2.60,
                    agma_contact_sf=1.564,
                )
            ],
            material_trl_records=[md.classify_material_trl("Fe6Co6Sm", record_audit=False)],
            code_sha256="a" * 64,
            duration_ms=10,
        )
        rec_out = sm.record_python_result(sess.session_id, hyp.rev, py_res)
        assert rec_out["passed"] is True
        assert rec_out["manufacturability_trl_shortfall"] is True

        sm.record_lean_result(sess.session_id, hyp.rev, _pass_lean())
        status_pre = sm.get_status(sess.session_id)
        assert status_pre["manufacturability_trl_shortfall"] is True
        assert status_pre["certification_label"] == FinalReportStatus.CONCEPT_VERIFIED_LOW_TRL.value

        final = sm.finalize_report(sess.session_id, "EV motor analytical sizing summary.")
        assert final.status == FinalReportStatus.CONCEPT_VERIFIED_LOW_TRL
        assert final.certification_label == "CONCEPT_VERIFIED_LOW_TRL"
        assert final.validation_scope == VALIDATION_SCOPE_LABEL
        assert any("MANUFACTURABILITY_TRL_SHORTFALL" in f for f in final.honesty_flags)
        assert any(r["category"] == "REQUIRES_3D_FEA_CFD_OR_HARDWARE_TEST" for r in final.open_physical_risks)

        trace = json.loads(Path(final.trace_path).read_text(encoding="utf-8"))
        assert trace["certification_label"] == "CONCEPT_VERIFIED_LOW_TRL"
        assert trace["validation_scope"] == VALIDATION_SCOPE_LABEL
        assert trace["trl_fallback_comparison"]

        assert final.dossier_html_path is not None
        html_txt = Path(final.dossier_html_path).read_text(encoding="utf-8")
        assert "CONCEPT_VERIFIED_LOW_TRL" in html_txt
        assert "Neurox Concept Dossier (Low-TRL)" in html_txt
        assert VALIDATION_SCOPE_LABEL.replace("&", "&amp;") in html_txt
        assert "Validation Scope &amp; Open Physical Risks" in html_txt
        assert "Sm2Co17" in html_txt
        assert "Nd2Fe14B" in html_txt
    finally:
        db.close()


def test_min_trl_7_rejects_low_trl_winner(tmp_path: Path) -> None:
    db, sm = _make_sm(tmp_path)
    try:
        sess = sm.init_session(
            goal="Production EV traction motor",
            domain="electric_machines",
            effort_level=EffortLevel.HIGH,
            quantitative_targets={"peak_power_kW": {"min": 750.0}},
            physical_constraints=["Commercial TRL >= 7"],
            deep_discovery=False,
            min_trl=7,
        )
        _ground_session(sm, sess.session_id)
        hyp = sm.submit_hypothesis(sess.session_id, title="Fe6Co6Sm candidate", mechanism="ThMn12 PM")
        sm.record_python_result(
            sess.session_id,
            hyp.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"peak_power_kW": 800.0},
                material_trl_records=[md.classify_material_trl("Fe6Co6Sm", record_audit=False)],
                code_sha256="c" * 64,
                duration_ms=5,
            ),
        )
        sm.record_lean_result(sess.session_id, hyp.rev, _pass_lean())
        with pytest.raises(StateTransitionError) as exc_info:
            sm.finalize_report(sess.session_id, "Trying to certify TRL 3 magnet as TRL 7.")
        assert exc_info.value.error.error_code == "MANUFACTURABILITY_TRL_SHORTFALL"
        assert db.get_session(sess.session_id).state != SessionState.FINALIZED  # type: ignore[union-attr]
    finally:
        db.close()
