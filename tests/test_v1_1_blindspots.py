"""Unit and integration tests for Neurox v1.1 verification blind-spot upgrades."""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest

from neurox_mcp.models import (
    EffortLevel,
    FinalReportStatus,
    GroundingBundle,
    GroundingSource,
    PythonVerificationResult,
    SessionState,
    SourceType,
    VerifierStatus,
)
from neurox_mcp.server import create_server
from neurox_mcp.state_machine import NeuroxStateMachine, StateTransitionError
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import lean_verifier, neurox_check
from neurox_mcp.verifiers.lean_metrics import (
    generate_lean_metrics_file,
    lean_metrics_path_for,
)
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


def _mock_grounding_transport() -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openalex.org":
            q = request.url.params.get("search", "q")
            slug = abs(hash(q)) % 10000
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": f"https://openalex.org/W{slug}1",
                            "display_name": f"Methalox Study {q}",
                            "publication_year": 2024,
                            "cited_by_count": 12,
                            "abstract_inverted_index": {"Methane": [0], "cooling": [1]},
                        }
                    ]
                },
            )
        if host == "export.arxiv.org":
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom">'
                "<entry>"
                "<id>http://arxiv.org/abs/2402.12345v1</id>"
                "<title>Supercritical Methane EOS</title>"
                "<summary>Helmholtz EOS benchmark.</summary>"
                "<author><name>A. Test</name></author>"
                "</entry></feed>"
            )
            return httpx.Response(200, text=xml, headers={"content-type": "application/atom+xml"})
        if host == "pubchem.ncbi.nlm.nih.gov":
            return httpx.Response(
                200,
                json={
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 297,
                                "MolecularFormula": "CH4",
                                "MolecularWeight": 16.04,
                                "IUPACName": "methane",
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(_handler)


def test_lean_metrics_generation_unbound_rejection_and_real_lean_compile(
    tmp_path: Path,
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    code = """
from neurox_check import check_bound, emit_result
check_bound("t_min_mm", 0.85, min_val=0.5, max_val=2.0, unit="mm")
check_bound("t_max_mm", 1.45, min_val=0.5, max_val=2.0, unit="mm")
emit_result(
    True,
    metrics={
        "margin_delta": -0.25,
        "flag_bool": True,
        "nan_val": float("nan"),
        "nested": {"cp_kJ": 3.507},
    },
)
"""
    py_res = run_python_verifier(
        code,
        session_id="nx_lean_bind",
        hypothesis_rev="rev_1",
        artifacts_dir=artifacts_dir,
    )
    assert py_res.status == VerifierStatus.PASS
    assert py_res.passed is True
    assert py_res.lean_metrics_path is not None
    metrics_path = Path(py_res.lean_metrics_path)
    assert metrics_path.is_file()
    assert metrics_path == lean_metrics_path_for(
        "nx_lean_bind", "rev_1", artifacts_dir=artifacts_dir
    ).resolve()
    # Must be marked read-only (owner write bit cleared).
    assert (metrics_path.stat().st_mode & stat.S_IWRITE) == 0

    lean_text = metrics_path.read_text(encoding="utf-8")
    assert "namespace NeuroxMetrics" in lean_text
    assert f'def python_code_sha256 : String := "{py_res.code_sha256}"' in lean_text
    assert 'def hypothesis_rev : String := "rev_1"' in lean_text
    assert "def m_t_min_mm_x1000 : Int := 850" in lean_text
    assert "def m_t_min_mm_nat : Nat := 850" in lean_text
    assert "def m_t_max_mm_x1000 : Int := 1450" in lean_text
    assert "def m_t_max_mm_nat : Nat := 1450" in lean_text
    assert "def m_margin_delta_x1000 : Int := (-250 : Int)" in lean_text
    assert "m_margin_delta_nat" not in lean_text
    assert "def m_nested_cp_kJ_x1000 : Int := 3507" in lean_text
    assert "flag_bool" not in lean_text
    assert "nan_val" not in lean_text
    assert "NeuroxMetrics.m_t_min_mm_nat" in py_res.lean_metric_names
    assert "NeuroxMetrics.m_margin_delta_x1000" in py_res.lean_metric_names

    # Strict mode rejects unbound Lean proofs (including references only in comments/strings).
    avail = lean_verifier.check_lean_availability()
    if not avail["available"]:
        pytest.skip("Lean 4 not installed on PATH; skipping real Lean compile test.")

    unbound_code = """
-- NeuroxMetrics.m_t_min_mm_nat mentioned only in a comment
def note : String := "NeuroxMetrics.m_t_max_mm_nat inside string literal"
theorem trivial_unbound : 1 + 1 = 2 := rfl
"""
    unbound_res = lean_verifier.verify_lean(
        unbound_code,
        strict=True,
        session_id="nx_lean_bind",
        hypothesis_rev="rev_1",
        artifacts_dir=artifacts_dir,
    )
    assert unbound_res.status == VerifierStatus.FAIL
    assert unbound_res.passed is False
    assert unbound_res.error_code == "UNBOUND_LEAN_METRICS"
    assert unbound_res.metrics_bound is False
    assert unbound_res.error is not None
    assert "NeuroxMetrics.m_t_min_mm_nat" in unbound_res.error

    # Real Lean 4 compile PASS referencing auto-generated NeuroxMetrics constants.
    bound_code = """
theorem wall_window_nonempty :
    NeuroxMetrics.m_t_min_mm_nat ≤ NeuroxMetrics.m_t_max_mm_nat := by
  decide

theorem delta_negative :
    NeuroxMetrics.m_margin_delta_x1000 < 0 := by
  decide
"""
    bound_res = lean_verifier.verify_lean(
        bound_code,
        strict=True,
        session_id="nx_lean_bind",
        hypothesis_rev="rev_1",
        artifacts_dir=artifacts_dir,
    )
    assert bound_res.status == VerifierStatus.PASS, bound_res.error or bound_res.stderr
    assert bound_res.passed is True
    assert bound_res.metrics_bound is True

    # Deliberate Lean compile error referencing nonexistent NeuroxMetrics constant.
    bad_ref_res = lean_verifier.verify_lean(
        "theorem bad : NeuroxMetrics.m_does_not_exist = 0 := rfl\n",
        strict=True,
        session_id="nx_lean_bind",
        hypothesis_rev="rev_1",
        artifacts_dir=artifacts_dir,
    )
    assert bad_ref_res.status == VerifierStatus.FAIL
    assert bad_ref_res.passed is False
    assert bad_ref_res.metrics_bound is True
    assert bad_ref_res.diagnostics
    assert bad_ref_res.diagnostics[0].line == 1

    # Re-running the same rev with a failure removes stale NeuroxMetrics.lean.
    fail_res = run_python_verifier(
        "from neurox_check import emit_result\nemit_result(False, failures=['boom'])\n",
        session_id="nx_lean_bind",
        hypothesis_rev="rev_1",
        artifacts_dir=artifacts_dir,
    )
    assert fail_res.status == VerifierStatus.FAIL
    assert not metrics_path.exists()


def test_neurox_check_param_grounding_pass_and_fail(tmp_path: Path) -> None:
    # Grounded parameter PASS through sandbox with session source IDs.
    pass_code = """
from neurox_check import param, emit_result
k_cu = param("k_cu", 320.0, "W/(m*K)", source_id="NIST")
rho_ch4 = param("rho_ch4", 140.8, "kg/m**3", source_id="CID:297")
mob = param("mob", 50.0, "cm**2/(V*s)", source_id="W999")
arxiv_p = param("arxiv_p", 15.0, "MPa", source_id="2402.12345")
mat_p = param("mat_p", 400.0, "MPa", source_id="OFFLINE_MATERIALS")
emit_result(True, metrics={"k_cu": k_cu, "rho_ch4": rho_ch4, "mob": mob, "p": arxiv_p, "mat": mat_p})
"""
    pass_res = run_python_verifier(
        pass_code,
        session_id="nx_prov_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        grounding_source_ids=["https://openalex.org/W999", "W999", "2402.12345", "CID:297"],
    )
    assert pass_res.status == VerifierStatus.PASS
    assert len(pass_res.provenance) == 5
    assert all(entry["grounded"] is True for entry in pass_res.provenance)

    # Deliberate FAIL: ungrounded source_id.
    ungrounded_res = run_python_verifier(
        """
from neurox_check import param, emit_result
val = param("made_up_yield", 900.0, "MPa", source_id="FAKE_PAPER_999")
emit_result(True, metrics={"val": val})
""",
        session_id="nx_prov_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        grounding_source_ids=["W123"],
    )
    assert ungrounded_res.status == VerifierStatus.FAIL
    assert ungrounded_res.passed is False
    assert any("UNGROUNDED_PARAMETER" in f and "FAKE_PAPER_999" in f for f in ungrounded_res.failures)
    assert ungrounded_res.provenance[0]["grounded"] is False

    # Deliberate FAIL: missing source_id.
    missing_src_res = run_python_verifier(
        """
from neurox_check import param, emit_result
val = param("orphan_param", 42.0, "K")
emit_result(True, metrics={"val": val})
""",
        session_id="nx_prov_missing",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        grounding_source_ids=["W123"],
    )
    assert missing_src_res.status == VerifierStatus.FAIL
    assert any("UNGROUNDED_PARAMETER" in f and "orphan_param" in f for f in missing_src_res.failures)

    # Standalone (no NEUROX_GROUNDING_PATH): non-empty source_id warns cleanly without failing.
    neurox_check.reset_checks()
    old_env = os.environ.pop("NEUROX_GROUNDING_PATH", None)
    try:
        val = neurox_check.param("standalone", 12.0, "m", source_id="W_STANDALONE")
        assert val == 12.0
        assert neurox_check._failures == []
        assert neurox_check._provenance[0]["grounded"] is None
    finally:
        if old_env is not None:
            os.environ["NEUROX_GROUNDING_PATH"] = old_env


def test_coolprop_eos_check_and_missing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coolprop = pytest.importorskip("CoolProp.CoolProp")
    rho_ref = float(coolprop.PropsSI("D", "T", 300.0, "P", 18.0e6, "Methane"))
    cp_ref = float(coolprop.PropsSI("C", "T", 300.0, "P", 18.0e6, "Methane"))

    # PASS inside sandbox using accurate methane density & cp.
    ok_res = run_python_verifier(
        f"""
from neurox_check import verify_fluid_eos, emit_result
chk = verify_fluid_eos("Methane", 300.0, 18.0e6, {rho_ref * 1.01}, cp_model={cp_ref * 0.99}, rel_tol=0.05)
emit_result(bool(chk["passed"]), metrics={{"rho_rel_err": chk["rho_rel_err"]}})
""",
        session_id="nx_eos_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert ok_res.status == VerifierStatus.PASS
    assert len(ok_res.eos_checks) == 1
    assert ok_res.eos_checks[0]["available"] is True
    assert ok_res.eos_checks[0]["passed"] is True

    # Deliberate FAIL: inaccurate density (25% off) triggers EOS_MISMATCH.
    bad_res = run_python_verifier(
        f"""
from neurox_check import verify_fluid_eos, emit_result
verify_fluid_eos("Methane", 300.0, 18.0e6, {rho_ref * 1.25}, cp_model={cp_ref}, rel_tol=0.05)
emit_result(True, metrics={{"rho": {rho_ref * 1.25}}})
""",
        session_id="nx_eos_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert bad_res.status == VerifierStatus.FAIL
    assert any("EOS_MISMATCH" in f for f in bad_res.failures)
    assert bad_res.eos_checks[0]["passed"] is False

    # Graceful fallback when CoolProp is unavailable.
    real_import = builtins.__import__

    def _block_coolprop(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "CoolProp" or name.startswith("CoolProp."):
            raise ImportError("simulated missing CoolProp")
        return real_import(name, *args, **kwargs)

    neurox_check.reset_checks()
    monkeypatch.setattr(builtins, "__import__", _block_coolprop)
    fallback = neurox_check.verify_fluid_eos("Methane", 300.0, 18.0e6, 140.0)
    assert fallback["available"] is False
    assert fallback["passed"] is None
    assert "not installed" in fallback["warning"].lower()
    assert neurox_check._failures == []


def test_server_target_violation_overrides_fake_script_pass(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    targets = {
        "wall_temp_K": {"max": 850.0},
        "cycle_life_min": 1000.0,
        "SS_max_mV_dec": 65.0,
    }
    # Script deliberately lies and emits ASSERT_PASS with violating metrics.
    fake_pass_code = """
from neurox_check import emit_result
emit_result(
    True,
    metrics={
        "wall_temp_K": 960.0,
        "cycle_life": 500.0,
        "SS_mV_dec": 72.0,
    },
)
"""
    res = run_python_verifier(
        fake_pass_code,
        session_id="nx_tgt_override",
        hypothesis_rev="rev_1",
        artifacts_dir=artifacts_dir,
        quantitative_targets=targets,
    )
    assert res.status == VerifierStatus.FAIL
    assert res.passed is False
    assert res.error_code == "SERVER_TARGET_VIOLATION"
    assert len(res.failures) == 3
    assert any("wall_temp_K" in f and "SERVER_TARGET_VIOLATION" in f for f in res.failures)
    assert any("cycle_life" in f and "SERVER_TARGET_VIOLATION" in f for f in res.failures)
    assert any("SS_mV_dec" in f and "SERVER_TARGET_VIOLATION" in f for f in res.failures)
    # Must NOT generate NeuroxMetrics.lean when server target gate fails.
    assert res.lean_metrics_path is None
    assert not lean_metrics_path_for(
        "nx_tgt_override", "rev_1", artifacts_dir=artifacts_dir
    ).exists()

    # State machine defense-in-depth override when called directly.
    with NeuroxDB(db_path=tmp_path / "sm.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        sess = sm.init_session(
            "Target override SM test",
            "rocket",
            EffortLevel.LOW,
            quantitative_targets={"dP_pct_max": 25.0},
        )
        sm.record_grounding(
            sess.session_id,
            GroundingBundle(
                queries=["q1", "q2"],
                sources=[
                    GroundingSource(
                        source_type=SourceType.OPENALEX,
                        source_id=f"W{i}",
                        title=f"T{i}",
                    )
                    for i in range(3)
                ],
            ),
        )
        hyp = sm.submit_hypothesis(sess.session_id, "H1", "m1")
        out = sm.record_python_result(
            sess.session_id,
            hyp.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"dP_pct": 31.4},
            ),
        )
        assert out["status"] == VerifierStatus.FAIL.value
        assert out["passed"] is False
        assert out["error_code"] == "SERVER_TARGET_VIOLATION"
        assert out["state"] == SessionState.ITERATING.value


def test_conservation_and_monotonicity_helpers_pass_and_fail(tmp_path: Path) -> None:
    pass_code = """
from neurox_check import check_conservation, check_monotonicity, emit_result, ureg
c1 = check_conservation("mass_balance", 25.0 * ureg("kg/s"), 25.2 * ureg("kg/s"), rel_tol=0.02)
c2 = check_conservation("energy_balance", 1000.0, 1000000.0 / 1000.0, rel_tol=0.01)
m1 = check_monotonicity("temp_vs_flux", [30, 10, 20], [900.0, 500.0, 700.0], direction="strictly_increasing")
m2 = check_monotonicity("dp_vs_area", [1.0, 2.0, 3.0], [20.0, 12.0, 12.0], direction="decreasing")
emit_result(c1 and c2 and m1 and m2, metrics={"ok": 1.0})
"""
    ok_res = run_python_verifier(
        pass_code,
        session_id="nx_sanity_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert ok_res.status == VerifierStatus.PASS
    assert len(ok_res.conservation) == 2
    assert all(c["passed"] is True for c in ok_res.conservation)
    assert len(ok_res.monotonicity) == 2
    assert all(m["passed"] is True for m in ok_res.monotonicity)

    fail_code = """
from neurox_check import check_conservation, check_monotonicity, emit_result
check_conservation("mass_leak", 25.0, 20.0, rel_tol=0.02)
check_monotonicity("bad_trend", [1, 2, 3], [10.0, 15.0, 12.0], direction="increasing")
check_monotonicity("bad_plateau", [1, 2, 3], [10.0, 10.0, 12.0], direction="strictly_increasing")
emit_result(True, metrics={"ok": 0.0})
"""
    bad_res = run_python_verifier(
        fail_code,
        session_id="nx_sanity_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert bad_res.status == VerifierStatus.FAIL
    assert any("CONSERVATION_VIOLATION" in f and "mass_leak" in f for f in bad_res.failures)
    assert any("MONOTONICITY_VIOLATION" in f and "bad_trend" in f for f in bad_res.failures)
    assert any("MONOTONICITY_VIOLATION" in f and "bad_plateau" in f for f in bad_res.failures)


async def test_anomaly_review_required_and_sqlite_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    traces_dir = tmp_path / "traces"
    artifacts_dir = tmp_path / "artifacts"

    # First verify idempotent migration from a legacy v1.0 sessions table lacking anomaly_flags_json.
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

    db = NeuroxDB(db_path=db_path, traces_dir=traces_dir)
    server = create_server(
        db=db,
        transport=_mock_grounding_transport(),
        artifacts_dir=artifacts_dir,
        lean_workspace_dir=lean_verifier.default_workspace_dir(),
    )
    try:
        init_res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Check >10x anomaly review gate",
                "domain": "structural fatigue",
                "effort_level": "Low",
                "quantitative_targets": {"cycle_life_min": 1000.0},
                "physical_constraints": ["Low-cycle fatigue margin"],
            },
        )
        sid = init_res["session_id"]

        ground_res = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": ["methane regenerative cooling", "CuCrZr fatigue"],
                "material_formulas": ["CH4"],
            },
        )
        assert ground_res["ok"] is True

        sub_res = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "Elastic-range design",
                "mechanism": "Low strain range yields very high fatigue life.",
                "assumptions": ["No oxidation"],
                "governing_equations": ["Coffin-Manson"],
            },
        )
        rev = sub_res["hypothesis_rev"]

        # 135,420 cycles vs 1,000 target -> 135.42x anomaly flag.
        py_res = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": rev,
                "python_code": (
                    "from neurox_check import emit_result\n"
                    "emit_result(True, metrics={'cycle_life': 135420.0})\n"
                ),
            },
        )
        assert py_res["ok"] is True
        assert py_res["passed"] is True
        assert py_res["state"] == SessionState.VERIFIED_PASS.value
        assert len(py_res["anomaly_flags"]) == 1
        assert py_res["anomaly_flags"][0]["metric"] == "cycle_life"
        assert py_res["anomaly_flags"][0]["ratio"] == pytest.approx(135.42, rel=1e-3)

        # Finalizing without justification must be rejected with ANOMALY_REVIEW_REQUIRED.
        blocked = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {
                "session_id": sid,
                "summary_markdown": "# Attempt without justification",
            },
        )
        assert blocked["ok"] is False
        assert blocked["error_code"] == "ANOMALY_REVIEW_REQUIRED"
        assert "cycle_life" in blocked["details"]["unacknowledged_anomalies"]

        # Blank justification must still be rejected.
        blocked_blank = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {
                "session_id": sid,
                "summary_markdown": "# Attempt with blank justification",
                "anomaly_justifications": {"cycle_life": "   "},
            },
        )
        assert blocked_blank["ok"] is False
        assert blocked_blank["error_code"] == "ANOMALY_REVIEW_REQUIRED"

        # Justified finalize succeeds and persists justification into trace JSON.
        ok_final = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {
                "session_id": sid,
                "summary_markdown": "# Justified report",
                "anomaly_justifications": {
                    "cycle_life": "Peak plastic strain amplitude is small (0.08%), putting the liner near the endurance limit."
                },
            },
        )
        assert ok_final["ok"] is True
        assert ok_final["status"] == FinalReportStatus.VERIFIED.value
        assert "cycle_life" in ok_final["anomaly_justifications"]
        trace = json.loads(Path(ok_final["trace_path"]).read_text(encoding="utf-8"))
        assert "cycle_life" in trace["finalization"]["anomaly_justifications"]
    finally:
        db.close()


def test_generate_lean_metrics_collision_and_overwrite(tmp_path: Path) -> None:
    path1, names1 = generate_lean_metrics_file(
        {"a-b": 1.5, "a b": 2.5},
        session_id="nx_col",
        hypothesis_rev="rev_1",
        code_sha256="sha1",
        artifacts_dir=tmp_path,
    )
    assert path1.is_file()
    assert "NeuroxMetrics.m_a_b_x1000" in names1
    assert "NeuroxMetrics.m_a_b_2_x1000" in names1

    # Overwriting read-only NeuroxMetrics.lean on re-verification must succeed cleanly.
    path2, names2 = generate_lean_metrics_file(
        {"fresh": 3.0},
        session_id="nx_col",
        hypothesis_rev="rev_1",
        code_sha256="sha2",
        artifacts_dir=tmp_path,
    )
    assert path2 == path1
    assert "NeuroxMetrics.m_fresh_nat" in names2
    assert 'def python_code_sha256 : String := "sha2"' in path2.read_text(encoding="utf-8")
