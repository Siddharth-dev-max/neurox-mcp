from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from neurox_mcp.models import (
    ArtifactInfo,
    EffortLevel,
    FinalReportStatus,
    GroundingBundle,
    GroundingSource,
    LeanDiagnostic,
    LeanVerificationResult,
    PhysicalConstant,
    PythonVerificationResult,
    SessionState,
    SourceType,
    VerifierStatus,
    VerifierType,
)
from neurox_mcp.state_machine import NeuroxStateMachine, StateTransitionError
from neurox_mcp.storage.db import NeuroxDB


def _make_sources(count: int, *, prefix: str = "paper") -> list[GroundingSource]:
    return [
        GroundingSource(
            source_type=SourceType.OPENALEX,
            source_id=f"{prefix}_{i}",
            title=f"Title {prefix} {i}",
            url=f"https://example.org/{prefix}/{i}",
            summary=f"Summary {i}",
            query=f"query {prefix}",
        )
        for i in range(count)
    ]


def _make_bundle(
    count: int,
    *,
    prefix: str = "paper",
    queries: list[str] | None = None,
    constants: list[PhysicalConstant] | None = None,
) -> GroundingBundle:
    return GroundingBundle(
        queries=queries or [f"MoS2 mobility {prefix}", f"sub-0.5V FET {prefix}"],
        material_formulas=["MoS2"],
        sources=_make_sources(count, prefix=prefix),
        constants=constants
        or [
            PhysicalConstant(
                name="Boltzmann constant",
                symbol="k_B",
                value=1.380649e-23,
                unit="J/K",
            )
        ],
    )


def _py_pass(artifacts: list[ArtifactInfo] | None = None) -> PythonVerificationResult:
    return PythonVerificationResult(
        status=VerifierStatus.PASS,
        passed=True,
        exit_code=0,
        metrics={"f_T_GHz": 124.5, "V_DD_V": 0.45},
        artifacts=artifacts or [],
        code_sha256="abc123py",
        duration_ms=42,
    )


def _py_fail(failures: list[str]) -> PythonVerificationResult:
    return PythonVerificationResult(
        status=VerifierStatus.FAIL,
        passed=False,
        exit_code=1,
        failures=failures,
        code_sha256="fail123py",
        duration_ms=19,
    )


def _lean_pass() -> LeanVerificationResult:
    return LeanVerificationResult(
        status=VerifierStatus.PASS,
        passed=True,
        exit_code=0,
        code_sha256="abc123lean",
        duration_ms=80,
    )


def _lean_not_installed() -> LeanVerificationResult:
    return LeanVerificationResult(
        status=VerifierStatus.LEAN_NOT_INSTALLED,
        passed=False,
        install_hint="Install elan via winget or curl.",
        code_sha256="nolean123",
    )


def _lean_cheat(tokens: list[str] | None = None) -> LeanVerificationResult:
    return LeanVerificationResult(
        status=VerifierStatus.CHEAT_DETECTED,
        passed=False,
        cheat_tokens=tokens or ["sorry"],
        diagnostics=[
            LeanDiagnostic(
                severity="error",
                line=4,
                column=3,
                message="Forbidden proof token 'sorry' detected.",
            )
        ],
        code_sha256="cheat123",
    )


@pytest.fixture()
def db_and_sm(tmp_path: Path):
    db_path = tmp_path / "sessions.db"
    traces_dir = tmp_path / "traces"
    db = NeuroxDB(db_path=db_path, traces_dir=traces_dir)
    sm = NeuroxStateMachine(db)
    try:
        yield db, sm, db_path, traces_dir
    finally:
        db.close()


def test_out_of_order_and_premature_finalize_rejections(db_and_sm) -> None:
    _db, sm, _db_path, _traces_dir = db_and_sm
    session = sm.init_session(
        goal="Evaluate MoS2 FET",
        domain="nanoelectronics",
        effort_level=EffortLevel.MEDIUM,
        quantitative_targets={"f_T_GHz": ">100"},
        physical_constraints=["V_DD <= 0.5 V"],
    )
    assert session.state == SessionState.INIT

    # Cannot submit hypothesis in INIT.
    with pytest.raises(StateTransitionError) as exc:
        sm.submit_hypothesis(
            session.session_id,
            title="H1",
            mechanism="ballistic MoS2",
            assumptions=["300 K"],
            governing_equations=["f_T = gm / (2*pi*Cgg)"],
        )
    assert exc.value.error.error_code == "GROUNDING_REQUIRED"
    assert exc.value.error.required_next_step == "neurox_ground_knowledge"

    # Cannot verify or finalize in INIT.
    with pytest.raises(StateTransitionError) as exc:
        sm.validate_can_verify(session.session_id, "rev_1", VerifierType.PYTHON)
    assert exc.value.error.error_code == "GROUNDING_REQUIRED"

    with pytest.raises(StateTransitionError) as exc:
        sm.finalize_report(session.session_id, "premature")
    assert exc.value.error.error_code == "FINALIZE_LOCKED"

    # Ground to MEDIUM minimum (6 sources).
    sm.record_grounding(session.session_id, _make_bundle(6))

    # Cannot verify or finalize in GROUNDED before hypothesis.
    with pytest.raises(StateTransitionError) as exc:
        sm.validate_can_verify(session.session_id, "rev_1", VerifierType.LEAN)
    assert exc.value.error.error_code == "HYPOTHESIS_REQUIRED"

    with pytest.raises(StateTransitionError) as exc:
        sm.finalize_report(session.session_id, "premature")
    assert exc.value.error.error_code == "FINALIZE_LOCKED"

    hyp = sm.submit_hypothesis(
        session.session_id,
        title="H1",
        mechanism="ballistic MoS2",
        assumptions=["300 K"],
        governing_equations=["f_T = gm / (2*pi*Cgg)"],
    )
    assert hyp.rev == "rev_1"

    # Cannot verify a stale/unknown revision.
    with pytest.raises(StateTransitionError) as exc:
        sm.record_python_result(session.session_id, "rev_99", _py_pass())
    assert exc.value.error.error_code == "STALE_OR_UNKNOWN_HYPOTHESIS"

    # Cannot finalize while HYPOTHESIZED (budget not exhausted).
    with pytest.raises(StateTransitionError) as exc:
        sm.finalize_report(session.session_id, "premature")
    assert exc.value.error.error_code == "FINALIZE_LOCKED"

    # Fail python -> ITERATING, still cannot finalize before exhausting budget.
    sm.record_python_result(session.session_id, "rev_1", _py_fail(["f_T < 100 GHz"]))
    with pytest.raises(StateTransitionError) as exc:
        sm.finalize_report(session.session_id, "premature")
    assert exc.value.error.error_code == "FINALIZE_LOCKED"
    assert exc.value.error.current_state == SessionState.ITERATING

    # Submit rev_2; verifying old rev_1 must be rejected.
    hyp2 = sm.submit_hypothesis(
        session.session_id,
        title="H2",
        mechanism="short-channel MoS2",
        assumptions=["300 K"],
        governing_equations=["f_T = v_sat / (2*pi*L)"],
    )
    assert hyp2.rev == "rev_2"
    with pytest.raises(StateTransitionError) as exc:
        sm.validate_can_verify(session.session_id, "rev_1", VerifierType.PYTHON)
    assert exc.value.error.error_code == "STALE_OR_UNKNOWN_HYPOTHESIS"


def test_query_count_validation_and_additive_grounding(db_and_sm) -> None:
    db, sm, _db_path, _traces_dir = db_and_sm
    session = sm.init_session(
        goal="GaN HEMT breakdown",
        domain="power electronics",
        effort_level="Medium",
    )

    # Fewer than 2 or more than 5 queries rejected.
    with pytest.raises(StateTransitionError) as exc:
        sm.record_grounding(session.session_id, _make_bundle(2, queries=["single"]))
    assert exc.value.error.error_code == "INVALID_QUERY_COUNT"

    with pytest.raises(StateTransitionError) as exc:
        sm.record_grounding(
            session.session_id,
            _make_bundle(2, queries=["q1", "q2", "q3", "q4", "q5", "q6"]),
        )
    assert exc.value.error.error_code == "INVALID_QUERY_COUNT"

    # First batch adds 3 sources (< 6 required) -> remains INIT and raises.
    with pytest.raises(StateTransitionError) as exc:
        sm.record_grounding(session.session_id, _make_bundle(3, prefix="batch1"))
    assert exc.value.error.error_code == "INSUFFICIENT_GROUNDING"
    assert exc.value.error.details["sources_found"] == 3
    assert exc.value.error.details["sources_required"] == 6
    assert db.get_session(session.session_id).state == SessionState.INIT

    # Re-sending identical duplicates keeps count at 3.
    with pytest.raises(StateTransitionError) as exc:
        sm.record_grounding(session.session_id, _make_bundle(3, prefix="batch1"))
    assert exc.value.error.details["sources_found"] == 3
    assert exc.value.error.details["new_sources_added"] == 0

    # Second batch adds 3 more unique sources -> total 6 -> GROUNDED.
    out = sm.record_grounding(session.session_id, _make_bundle(3, prefix="batch2"))
    assert out["state"] == SessionState.GROUNDED.value
    assert out["new_sources_added"] == 3
    assert out["sources_found"] == 6
    assert out["next_recommended_tool"] == "neurox_submit_hypothesis"


def test_low_and_medium_pass_with_python_only_and_tolerate_lean_missing(db_and_sm) -> None:
    _db, sm, _db_path, _traces_dir = db_and_sm

    for level, min_sources in ((EffortLevel.LOW, 3), (EffortLevel.MEDIUM, 6)):
        session = sm.init_session(
            goal=f"Test {level.value}",
            domain="semiconductors",
            effort_level=level,
        )
        sm.record_grounding(session.session_id, _make_bundle(min_sources, prefix=level.value))
        hyp = sm.submit_hypothesis(
            session.session_id,
            title="H1",
            mechanism="2D channel",
        )
        py_res = sm.record_python_result(session.session_id, hyp.rev, _py_pass())
        assert py_res["state"] == SessionState.VERIFIED_PASS.value
        assert py_res["can_finalize"] is True

        lean_res = sm.record_lean_result(
            session.session_id,
            hyp.rev,
            _lean_not_installed(),
        )
        assert lean_res["state"] == SessionState.VERIFIED_PASS.value

        report = sm.finalize_report(session.session_id, "# Verified")
        assert report.status == FinalReportStatus.VERIFIED
        assert report.state == SessionState.FINALIZED
        assert Path(report.trace_path).exists()


def test_medium_lean_cheat_rolls_back_to_iterating(db_and_sm) -> None:
    _db, sm, _db_path, _traces_dir = db_and_sm
    session = sm.init_session(
        goal="MoS2 proof check",
        domain="semiconductors",
        effort_level=EffortLevel.MEDIUM,
    )
    sm.record_grounding(session.session_id, _make_bundle(6))
    hyp = sm.submit_hypothesis(session.session_id, title="H1", mechanism="2D FET")

    py_res = sm.record_python_result(session.session_id, hyp.rev, _py_pass())
    assert py_res["state"] == SessionState.VERIFIED_PASS.value

    lean_res = sm.record_lean_result(session.session_id, hyp.rev, _lean_cheat(["sorry"]))
    assert lean_res["state"] == SessionState.ITERATING.value
    assert lean_res["can_finalize"] is False

    with pytest.raises(StateTransitionError) as exc:
        sm.finalize_report(session.session_id, "# Should fail")
    assert exc.value.error.error_code == "FINALIZE_LOCKED"


@pytest.mark.parametrize(
    "level,min_sources",
    [
        (EffortLevel.HIGH, 10),
        (EffortLevel.EXTRA_HIGH, 15),
        (EffortLevel.MAX, 25),
        (EffortLevel.ULTRA, 30),
    ],
)
def test_high_plus_require_lean_and_block_on_lean_not_installed(
    db_and_sm,
    level: EffortLevel,
    min_sources: int,
) -> None:
    _db, sm, _db_path, _traces_dir = db_and_sm
    session = sm.init_session(
        goal=f"Formal gate {level.value}",
        domain="physics",
        effort_level=level,
        deep_discovery=False,
    )
    sm.record_grounding(session.session_id, _make_bundle(min_sources, prefix=level.name))
    hyp = sm.submit_hypothesis(session.session_id, title="H1", mechanism="analytic model")

    # Python PASS alone stops at VERIFIED_PARTIAL.
    py_res = sm.record_python_result(session.session_id, hyp.rev, _py_pass())
    assert py_res["state"] == SessionState.VERIFIED_PARTIAL.value
    assert py_res["can_finalize"] is False

    # LEAN_NOT_INSTALLED stays VERIFIED_PARTIAL and blocks finalize_report.
    lean_missing = sm.record_lean_result(
        session.session_id,
        hyp.rev,
        _lean_not_installed(),
    )
    assert lean_missing["state"] == SessionState.VERIFIED_PARTIAL.value
    with pytest.raises(StateTransitionError) as exc:
        sm.finalize_report(session.session_id, "# Locked")
    assert exc.value.error.error_code == "FINALIZE_LOCKED"

    # Once Lean passes, state reaches VERIFIED_PASS and finalizes.
    lean_ok = sm.record_lean_result(session.session_id, hyp.rev, _lean_pass())
    assert lean_ok["state"] == SessionState.VERIFIED_PASS.value
    report = sm.finalize_report(session.session_id, "# Verified with Lean")
    assert report.status == FinalReportStatus.VERIFIED


def test_branch_cap_enforcement(db_and_sm) -> None:
    _db, sm, _db_path, _traces_dir = db_and_sm

    # Low allows only 1 branch.
    low = sm.init_session("Low branch test", "materials", EffortLevel.LOW)
    sm.record_grounding(low.session_id, _make_bundle(3, prefix="lowb"))
    h1 = sm.submit_hypothesis(low.session_id, "H1", "m1", branch_id="main")
    sm.record_python_result(low.session_id, h1.rev, _py_fail(["bound failed"]))
    with pytest.raises(StateTransitionError) as exc:
        sm.submit_hypothesis(low.session_id, "H2", "m2", branch_id="alt")
    assert exc.value.error.error_code == "BRANCH_LIMIT_EXCEEDED"
    # Reusing the existing branch is still allowed.
    h2 = sm.submit_hypothesis(low.session_id, "H2", "m2", branch_id="main")
    assert h2.rev == "rev_2"

    # High allows 2 branches, rejects 3rd.
    high = sm.init_session("High branch test", "materials", EffortLevel.HIGH)
    sm.record_grounding(high.session_id, _make_bundle(10, prefix="highb"))
    for idx, branch in enumerate(("branch_a", "branch_b"), start=1):
        h = sm.submit_hypothesis(high.session_id, f"H{idx}", f"m{idx}", branch_id=branch)
        sm.record_python_result(high.session_id, h.rev, _py_fail([f"fail {idx}"]))
    with pytest.raises(StateTransitionError) as exc:
        sm.submit_hypothesis(high.session_id, "H3", "m3", branch_id="branch_c")
    assert exc.value.error.error_code == "BRANCH_LIMIT_EXCEEDED"
    assert exc.value.error.details["max_branches"] == 2


def test_budget_exhaustion_unlocks_unverified_gaps_and_exports_trace(db_and_sm) -> None:
    _db, sm, _db_path, traces_dir = db_and_sm
    artifact = ArtifactInfo(
        kind="svg",
        filename="plot.svg",
        path=str(traces_dir / "plot.svg"),
        size_bytes=512,
        valid=True,
    )
    session = sm.init_session("Exhaust budget", "devices", EffortLevel.LOW)
    sm.record_grounding(session.session_id, _make_bundle(3, prefix="exh"))

    h1 = sm.submit_hypothesis(session.session_id, "H1", "m1")
    sm.record_python_result(session.session_id, h1.rev, _py_fail(["leakage too high"]))

    h2 = sm.submit_hypothesis(session.session_id, "H2", "m2")
    sm.record_python_result(
        session.session_id,
        h2.rev,
        PythonVerificationResult(
            status=VerifierStatus.FAIL,
            passed=False,
            exit_code=1,
            failures=["thermal limit exceeded: 420 K > 350 K"],
            artifacts=[artifact],
        ),
    )

    # Submitting rev_3 beyond max_iterations=2 is rejected.
    with pytest.raises(StateTransitionError) as exc:
        sm.submit_hypothesis(session.session_id, "H3", "m3")
    assert exc.value.error.error_code == "BUDGET_EXHAUSTED"

    status = sm.get_status(session.session_id)
    assert status["budget_exhausted"] is True
    assert status["remaining_iterations"] == 0
    assert status["can_finalize"] is True
    assert status["next_recommended_tool"] == "neurox_finalize_report"

    report = sm.finalize_report(session.session_id, "# Unverified Gaps Report")
    assert report.status == FinalReportStatus.UNVERIFIED_GAPS
    assert report.iterations_used == 2
    assert report.max_iterations == 2
    assert "thermal limit exceeded: 420 K > 350 K" in report.failing_checks
    assert len(report.artifacts) == 1

    trace_path = Path(report.trace_path)
    assert trace_path.exists()
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["session"]["state"] == SessionState.FINALIZED.value
    assert trace["session"]["final_status"] == FinalReportStatus.UNVERIFIED_GAPS.value
    assert trace["finalization"]["status"] == FinalReportStatus.UNVERIFIED_GAPS.value
    assert len(trace["hypotheses"]) == 2
    assert len(trace["verifier_runs"]) == 2
    assert any(ev["event_type"] == "SESSION_FINALIZED" for ev in trace["trace_events"])


def test_cross_instance_sqlite_resume_and_http_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "resume.db"
    traces_dir = tmp_path / "traces"

    with NeuroxDB(db_path=db_path, traces_dir=traces_dir) as db1:
        sm1 = NeuroxStateMachine(db1)
        session = sm1.init_session("Resume test", "optics", EffortLevel.HIGH)
        sm1.record_grounding(session.session_id, _make_bundle(10, prefix="res"))
        h1 = sm1.submit_hypothesis(session.session_id, "H1", "resonator")
        sm1.record_python_result(session.session_id, h1.rev, _py_pass())
        # Verify cache_set works with both positional and keyword args.
        db1.cache_set("k_pos", "openalex", "https://api.openalex.org/x", {"ok": 1}, 60)
        db1.cache_set(
            "k_kw",
            source="arxiv",
            request_url="https://export.arxiv.org/x",
            response_data=[{"id": "1"}],
            ttl_seconds=60,
        )
        db1.cache_set("k_exp", "pubchem", "https://pubchem/x", {"old": True}, 0)

    # Reopen from a brand new NeuroxDB + NeuroxStateMachine instance.
    with NeuroxDB(db_path=db_path, traces_dir=traces_dir) as db2:
        sm2 = NeuroxStateMachine(db2)
        status = sm2.get_status(session.session_id)
        assert status["session"]["state"] == SessionState.VERIFIED_PARTIAL.value
        assert status["grounding_count"] == 10
        assert status["current_hypothesis"]["rev"] == "rev_1"
        assert status["latest_verifier_runs"]["python"]["status"] == "PASS"
        assert len(status["cached_constants"]) == 1

        assert db2.cache_get("k_pos") == {"ok": 1}
        assert db2.cache_get("k_kw") == [{"id": "1"}]
        time.sleep(0.01)
        assert db2.cache_get("k_exp") is None

        # Complete Lean verification on resumed instance and finalize.
        sm2.record_lean_result(session.session_id, "rev_1", _lean_pass())
        report = sm2.finalize_report(session.session_id, "# Resumed & Verified")
        assert report.status == FinalReportStatus.VERIFIED
        assert Path(report.trace_path).exists()
