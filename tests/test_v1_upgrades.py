"""Unit and integration tests for Neurox v1.0 multi-domain and benchmarking features."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from neurox_mcp.grounding import standards_db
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
from neurox_mcp.server import create_server
from neurox_mcp.state_machine import NeuroxStateMachine, StateTransitionError
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import lean_verifier, neurox_check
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


def _mock_transport() -> httpx.MockTransport:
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
                            "id": f"https://openalex.org/W{slug}{i}",
                            "display_name": f"Engineering Paper {q} #{i}",
                            "doi": f"https://doi.org/10.1000/test.{slug}.{i}",
                            "publication_year": 2024,
                            "cited_by_count": 10 + i,
                            "abstract_inverted_index": {"Heat": [0], "transfer": [1]},
                        }
                        for i in range(4)
                    ]
                },
            )
        if host == "export.arxiv.org":
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom">'
                "<entry>"
                "<id>http://arxiv.org/abs/2405.54321v1</id>"
                "<title>Pareto Optimization Benchmark</title>"
                "<summary>Multi-objective verification.</summary>"
                "<author><name>B. Engineer</name></author>"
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


def test_robustness_lhs_tornado_pass_and_fail(tmp_path: Path) -> None:
    pass_code = """
from neurox_check import check_robustness, emit_result

def model(p):
    return p["a"] * 10.0 + p["b"] * 0.5

res = check_robustness(
    "margin_score",
    model,
    nominal_params={"a": 10.0, "b": 4.0},
    rel_uncertainties={"a": 0.10, "b": 0.05},
    target_min=85.0,
    target_max=115.0,
    n_samples=24,
    seed=42,
)
emit_result(res["passed"], metrics={"margin_score": res["nominal"]})
"""
    ok_res = run_python_verifier(
        pass_code,
        session_id="nx_rob_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert ok_res.status == VerifierStatus.PASS
    assert len(ok_res.robustness) == 1
    rob = ok_res.robustness[0]
    assert rob["passed"] is True
    assert rob["p05"] >= 85.0
    assert rob["p95"] <= 115.0
    assert rob["pass_rate"] == 1.0
    tornado = ok_res.tornado_sensitivities["margin_score"]
    # 'a' dominates 'b' by a huge margin.
    assert tornado["a"]["swing"] > tornado["b"]["swing"]

    fail_code = """
from neurox_check import check_robustness, emit_result
res = check_robustness(
    "tight_margin",
    lambda p: p["a"] * 10.0,
    nominal_params={"a": 10.0},
    rel_uncertainties={"a": 0.25},
    target_min=95.0,
    n_samples=24,
    seed=42,
)
emit_result(True, metrics={"val": res["nominal"]})
"""
    bad_res = run_python_verifier(
        fail_code,
        session_id="nx_rob_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert bad_res.status == VerifierStatus.FAIL
    assert any("ROBUSTNESS_FAILURE" in f for f in bad_res.failures)
    assert bad_res.robustness[0]["passed"] is False


def test_pareto_baseline_to_optimized_pass_gate(tmp_path: Path) -> None:
    with NeuroxDB(db_path=tmp_path / "pareto.db", traces_dir=tmp_path / "traces") as db:
        sm = NeuroxStateMachine(db)
        session = sm.init_session(
            goal="Minimize core mass and maximize pinch margin",
            domain="thermal systems",
            effort_level=EffortLevel.HIGH,
            quantitative_targets={"core_mass_t_max": 20.0},
            physical_constraints=["Pinch >= 5 K"],
            pareto_objective={
                "minimize": ["core_mass_t"],
                "maximize": ["pinch_margin_K"],
                "min_improvement_pct": 10.0,
                "require_offdesign_min": 0,
            },
        )
        sm.record_grounding(
            session.session_id,
            GroundingBundle(
                queries=["q1", "q2", "q3"],
                sources=[
                    GroundingSource(
                        source_type=SourceType.OPENALEX,
                        source_id=f"W{i}",
                        title=f"Paper {i}",
                    )
                    for i in range(10)
                ],
            ),
        )

        # rev_1 passes -> BASELINE_PASS, finalize locked, next = submit_hypothesis.
        h1 = sm.submit_hypothesis(session.session_id, "Baseline", "Nominal HX")
        r1 = sm.record_python_result(
            session.session_id,
            h1.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"core_mass_t": 15.0, "pinch_margin_K": 6.0},
            ),
        )
        assert r1["state"] == SessionState.BASELINE_PASS.value
        assert r1["can_finalize"] is False
        assert r1["next_recommended_tool"] == "neurox_submit_hypothesis"

        with pytest.raises(StateTransitionError) as exc:
            sm.finalize_report(session.session_id, "# Premature baseline finalize")
        assert exc.value.error.error_code == "FINALIZE_LOCKED"

        # rev_2 improves only 5% (< 10%) -> stays BASELINE_PASS.
        h2 = sm.submit_hypothesis(session.session_id, "Tiny tweak", "Small fin tweak", branch_id="alt")
        r2 = sm.record_python_result(
            session.session_id,
            h2.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"core_mass_t": 14.25, "pinch_margin_K": 6.2},
            ),
        )
        assert r2["state"] == SessionState.BASELINE_PASS.value
        assert r2["can_finalize"] is False

        # rev_3 improves mass by 20% (>= 10%) -> VERIFIED_PARTIAL until Lean passes -> OPTIMIZED_PASS.
        h3 = sm.submit_hypothesis(session.session_id, "Optimized", "Microchannel HX", branch_id="alt")
        r3 = sm.record_python_result(
            session.session_id,
            h3.rev,
            PythonVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics={"core_mass_t": 12.0, "pinch_margin_K": 6.5},
            ),
        )
        assert r3["state"] == SessionState.VERIFIED_PARTIAL.value
        assert r3["can_finalize"] is False

        l3 = sm.record_lean_result(
            session.session_id,
            h3.rev,
            LeanVerificationResult(
                status=VerifierStatus.PASS,
                passed=True,
                metrics_bound=True,
                theorem_count=2,
                code_sha256="lean_sha_opt",
            ),
        )
        assert l3["state"] == SessionState.OPTIMIZED_PASS.value
        assert l3["can_finalize"] is True

        final = sm.finalize_report(session.session_id, "# Optimized HX")
        assert final.status == FinalReportStatus.VERIFIED
        assert final.dossier_html_path is not None
        assert Path(final.dossier_html_path).is_file()


async def test_standards_db_lookup_and_sandbox_get_material(tmp_path: Path) -> None:
    db = NeuroxDB(db_path=tmp_path / "std.db", traces_dir=tmp_path / "traces")
    server = create_server(db=db, artifacts_dir=tmp_path / "artifacts")
    try:
        listing = await _call_tool_json(server, "neurox_lookup_material", {"name": "list"})
        assert listing["ok"] is True
        assert len(listing["alloys"]) == 10
        assert len(listing["semiconductors"]) == 6

        grcop = await _call_tool_json(
            server, "neurox_lookup_material", {"name": "grcop-42", "T_K": 800.0}
        )
        assert grcop["ok"] is True
        assert grcop["material"]["name"] == "GRCop_42"
        assert 295.0 < grcop["interpolated"]["k_WmK"] < 308.0
        assert grcop["exceeds_T_max_reusable"] is False

        mos2 = await _call_tool_json(server, "neurox_lookup_material", {"name": "MoS2"})
        assert mos2["ok"] is True
        assert mos2["material"]["name"] == "MoS2_monolayer"
        assert mos2["material"]["Eg_eV"] == 1.85

        missing = await _call_tool_json(server, "neurox_lookup_material", {"name": "Unobtanium"})
        assert missing["ok"] is False
    finally:
        db.close()

    # Sandbox get_material auto-registers verified provenance under STD:* source_id.
    py_res = run_python_verifier(
        """
from neurox_check import get_material, emit_result
m = get_material("Inconel_718", T_K=800.0)
assert m["ok"] is True
s = get_material("SiC_4H")
assert s["ok"] is True
emit_result(True, metrics={"k_in718": m["k_WmK"], "Eg_sic": s["Eg_eV"]})
""",
        session_id="nx_std_prov",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        grounding_source_ids=[],
    )
    assert py_res.status == VerifierStatus.PASS
    prov_ids = {p["source_id"] for p in py_res.provenance}
    assert "STD:AMS_5662_IN718" in prov_ids
    assert "STD:IOFFE_NSM_SIC4H" in prov_ids
    assert all(p["grounded"] is True for p in py_res.provenance)
    assert "STD:ITER_MPH_CUCRZR" in standards_db.all_standard_source_ids()

    # Unknown material fails cleanly.
    bad_res = run_python_verifier(
        """
from neurox_check import get_material, emit_result
get_material("Vibranium")
emit_result(True)
""",
        session_id="nx_std_bad",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert bad_res.status == VerifierStatus.FAIL
    assert any("MATERIAL_NOT_FOUND" in f for f in bad_res.failures)


def test_multidomain_helpers_pass_fail_and_graceful_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pass_code = """
from neurox_check import (
    available_solvers,
    cantera_equilibrium,
    verify_molecule,
    verify_control_stability,
    verify_circuit_mna,
    verify_smt_feasible,
    verify_sequence,
    emit_result,
)

solvers = available_solvers()
mol = verify_molecule("CC(=O)OC1=CC=CC=C1C(=O)O", expected_mw=180.16, mw_tol=0.5)  # Aspirin
ctrl = verify_control_stability([1.0], [1.0, 2.0, 1.0], min_phase_margin_deg=30.0, min_gain_margin_db=6.0)
mna = verify_circuit_mna([[2.0, -1.0], [-1.0, 2.0]], [3.0, 0.0], expected_nodes={0: 2.0, 1: 1.0})
smt = verify_smt_feasible("wall_exists", "sat", {"t_mm": 1.1})
seq = verify_sequence("ATGCGCATGC", seq_type="DNA", expected_gc_pct=60.0, gc_tol=1.0)
ct_res = cantera_equilibrium("gri30.yaml", 2000.0, 101325.0, "CH4:1, O2:2, N2:7.52")

ok = all(x["passed"] is not False for x in (mol, ctrl, mna, smt, seq, ct_res))
emit_result(ok, metrics={"aspirin_mw": mol.get("mw", 0.0), "solver_count": sum(1 for v in solvers.values() if v)})
"""
    ok_res = run_python_verifier(
        pass_code,
        session_id="nx_multi_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        timeout_sec=45,
    )
    assert ok_res.status == VerifierStatus.PASS, ok_res.failures or ok_res.stderr
    assert len(ok_res.domain_checks) == 6
    assert ok_res.metrics["aspirin_mw"] == pytest.approx(180.16, abs=0.2)

    # Deliberate FAIL cases across all domain helpers.
    fail_code = """
from neurox_check import (
    verify_molecule,
    verify_control_stability,
    verify_circuit_mna,
    verify_smt_feasible,
    verify_sequence,
    emit_result,
)
verify_molecule("NOT_A_SMILES!!!")
verify_molecule("CCO", expected_mw=99.0, mw_tol=0.5)
verify_control_stability([100.0], [1.0, 3.0, 3.0, 1.0], min_phase_margin_deg=30.0, min_gain_margin_db=6.0)
verify_circuit_mna([[2.0, -1.0], [-1.0, 2.0]], [3.0, 0.0], expected_nodes={0: 9.0})
verify_smt_feasible("impossible", "unsat", expect="sat")
verify_sequence("ATGCXYZ", seq_type="DNA")
verify_sequence("ATATATAT", seq_type="DNA", expected_gc_pct=60.0, gc_tol=1.0)
emit_result(True)
"""
    bad_res = run_python_verifier(
        fail_code,
        session_id="nx_multi_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert bad_res.status == VerifierStatus.FAIL
    joined = "\n".join(bad_res.failures)
    for token in (
        "MOLECULE_INVALID",
        "MW_MISMATCH",
        "STABILITY_MARGIN_FAILURE",
        "CIRCUIT_MNA_FAILURE",
        "SMT_FAILURE",
        "SEQUENCE_INVALID",
        "SEQUENCE_GC_MISMATCH",
    ):
        assert token in joined, f"Missing {token} in {joined}"

    # Graceful ImportError fallback for optional libs (e.g. cantera).
    real_import = builtins.__import__

    def _block_opt(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cantera":
            raise ImportError("simulated missing cantera")
        return real_import(name, *args, **kwargs)

    neurox_check.reset_checks()
    monkeypatch.setattr(builtins, "__import__", _block_opt)
    fb = neurox_check.cantera_equilibrium("gri30.yaml", 2000.0, 101325.0, "CH4:1, O2:2")
    assert fb["available"] is False
    assert fb["passed"] is None
    assert neurox_check._failures == []


def test_offdesign_gate_pass_and_required_block(tmp_path: Path) -> None:
    # Missing required distinct off-design checks -> OFFDESIGN_CHECKS_REQUIRED.
    blocked_res = run_python_verifier(
        """
from neurox_check import check_offdesign, emit_result
check_offdesign("throttle_70pct", True, {"T_wall_K": 710.0})
emit_result(True, metrics={"T_wall_K": 710.0})
""",
        session_id="nx_off_block",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        require_offdesign_min=2,
    )
    assert blocked_res.status == VerifierStatus.FAIL
    assert blocked_res.error_code == "OFFDESIGN_CHECKS_REQUIRED"

    # Passing 2 distinct off-design cases unlocks PASS.
    ok_res = run_python_verifier(
        """
from neurox_check import check_offdesign, emit_result
check_offdesign("throttle_70pct", True, {"T_wall_K": 710.0})
check_offdesign("startup_transient", True, {"T_wall_K": 740.0})
emit_result(True, metrics={"T_wall_K": 740.0})
""",
        session_id="nx_off_ok",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        require_offdesign_min=2,
    )
    assert ok_res.status == VerifierStatus.PASS
    assert len(ok_res.offdesign_checks) == 2

    # Explicit failed off-design case triggers OFFDESIGN_FAILURE.
    fail_res = run_python_verifier(
        """
from neurox_check import check_offdesign, emit_result
check_offdesign("coolant_loss_1s", False, {"T_wall_K": 1250.0}, failure_reason="melts liner")
emit_result(True)
""",
        session_id="nx_off_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert fail_res.status == VerifierStatus.FAIL
    assert any("OFFDESIGN_FAILURE" in f and "coolant_loss_1s" in f for f in fail_res.failures)


async def test_portable_dossier_and_compare_sessions_benchmark(tmp_path: Path) -> None:
    db = NeuroxDB(db_path=tmp_path / "bench.db", traces_dir=tmp_path / "traces")
    artifacts_dir = tmp_path / "artifacts"
    server = create_server(
        db=db,
        transport=_mock_transport(),
        artifacts_dir=artifacts_dir,
        lean_workspace_dir=lean_verifier.default_workspace_dir(),
    )
    try:
        # Session A: Medium effort with PNG plot, robustness, off-design, and standards_db provenance.
        s1 = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Baseline copper liner evaluation",
                "domain": "rocket propulsion",
                "effort_level": "Medium",
                "quantitative_targets": {"mass_kg_max": 20.0},
                "physical_constraints": ["T_wall <= 900 K"],
            },
        )
        sid_a = s1["session_id"]
        await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid_a,
                "queries": ["methalox cooling", "CuCrZr liner"],
                "material_formulas": ["CH4"],
            },
        )
        await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid_a,
                "title": "CuCrZr baseline",
                "mechanism": "High conductivity baseline.",
                "assumptions": ["T=300 K"],
                "governing_equations": ["q = h*dT"],
            },
        )
        code_a = """
import matplotlib.pyplot as plt
from neurox_check import get_material, check_robustness, check_offdesign, emit_result

mat = get_material("CuCrZr", T_K=500.0)
rob = check_robustness(
    "wall_margin",
    lambda p: p["k"] / p["q"],
    {"k": mat["k_WmK"], "q": 30.0},
    {"k": 0.05, "q": 0.10},
    target_min=8.0,
    n_samples=16,
    seed=7,
)
check_offdesign("throttle_70", True, {"T_max_K": 680.0})
fig, ax = plt.subplots(figsize=(4, 2.5))
ax.plot([0, 1, 2], [300, 500, 680])
ax.set_title("CuCrZr Profile")
fig.savefig("profile_a.png", dpi=72)
plt.close(fig)
emit_result(rob["passed"], metrics={"mass_kg": 15.0, "T_max_K": 680.0})
"""
        py_a = await _call_tool_json(
            server,
            "neurox_verify_python",
            {"session_id": sid_a, "hypothesis_rev": "rev_1", "python_code": code_a},
        )
        assert py_a["passed"] is True
        fin_a = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {"session_id": sid_a, "summary_markdown": "# Baseline CuCrZr verified."},
        )
        assert fin_a["status"] == "VERIFIED"
        dossier_path = Path(fin_a["dossier_html_path"])
        assert dossier_path.is_file()
        html_text = dossier_path.read_text(encoding="utf-8")
        # Portable self-contained checks: no external CDN refs, base64 PNG, SVG Tornado, SHA-256, DOIs.
        assert "VERIFIED" in html_text
        assert "data:image/png;base64," in html_text
        assert "<svg " in html_text
        assert py_a["result"]["code_sha256"] in html_text
        assert "https://doi.org/" in html_text
        assert "STD:ITER_MPH_CUCRZR" in html_text
        assert "cdn." not in html_text.lower()
        assert "cdnjs" not in html_text.lower()

        # Session B: Optimized GRCop-42 session for side-by-side comparison.
        s2 = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Optimized GRCop-42 liner evaluation",
                "domain": "rocket propulsion",
                "effort_level": "Medium",
                "quantitative_targets": {"mass_kg_max": 20.0},
                "physical_constraints": ["T_wall <= 950 K"],
            },
        )
        sid_b = s2["session_id"]
        await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid_b,
                "queries": ["GRCop-42 nozzle", "methane cooling"],
                "material_formulas": ["CH4"],
            },
        )
        await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid_b,
                "title": "GRCop-42 optimized",
                "mechanism": "Higher creep temperature allowance.",
                "assumptions": ["T=300 K"],
                "governing_equations": ["q = h*dT"],
            },
        )
        await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid_b,
                "hypothesis_rev": "rev_1",
                "python_code": (
                    "from neurox_check import check_offdesign, emit_result\n"
                    "check_offdesign('throttle_70', True)\n"
                    "check_offdesign('hot_restart', True)\n"
                    "emit_result(True, metrics={'mass_kg': 12.0, 'T_max_K': 790.0})\n"
                ),
            },
        )
        await _call_tool_json(
            server,
            "neurox_finalize_report",
            {"session_id": sid_b, "summary_markdown": "# Optimized GRCop-42 verified."},
        )

        cmp_res = await _call_tool_json(
            server,
            "neurox_compare_sessions",
            {
                "session_id_a": sid_a,
                "session_id_b": sid_b,
                "label_a": "CuCrZr",
                "label_b": "GRCop-42",
            },
        )
        assert cmp_res["ok"] is True
        assert cmp_res["shared_metrics"]["mass_kg"]["delta"] == pytest.approx(-3.0)
        assert cmp_res["shared_metrics"]["mass_kg"]["pct_change"] == pytest.approx(-20.0)
        assert cmp_res["summary_deltas"]["offdesign_passed"]["delta"] == pytest.approx(1.0)
        card_path = Path(cmp_res["comparison_html_path"])
        assert card_path.is_file()
        card_html = card_path.read_text(encoding="utf-8")
        assert "CuCrZr" in card_html
        assert "GRCop-42" in card_html
        assert "-20.00%" in card_html
    finally:
        db.close()


async def test_slash_prompts_and_workspace_workflows(tmp_path: Path) -> None:
    db = NeuroxDB(db_path=tmp_path / "prompts.db", traces_dir=tmp_path / "traces")
    server = create_server(db=db, artifacts_dir=tmp_path / "artifacts")
    expected_prompts = {
        "neurox-low": "Low",
        "neurox-medium": "Medium",
        "neurox-high": "High",
        "neurox-extra-high": "Extra High",
        "neurox-max": "Max",
        "neurox-ultra": "Ultra",
    }
    try:
        prompts = await server.list_prompts()
        names = {p.name for p in prompts}
        assert names == set(expected_prompts.keys()) | {"neurox-compare"}

        for pname, effort_label in expected_prompts.items():
            res = await server.get_prompt(
                pname,
                {"problem": "Design a 100 kN throat", "pareto_focus": "minimize mass"},
            )
            assert res.messages
            text = res.messages[0].content.text
            assert f"effort_level='{effort_label}'" in text
            assert "Design a 100 kN throat" in text
            assert "minimize mass" in text
            assert "neurox_finalize_report" in text
            assert "standards_db" in text
            if effort_label in {"High", "Extra High", "Max", "Ultra"}:
                assert "check_robustness" in text
                assert "check_offdesign" in text
                assert "NeuroxMetrics.*" in text

        cmp_prompt = await server.get_prompt(
            "neurox-compare",
            {"session_id_a": "nx_aaa", "session_id_b": "nx_bbb"},
        )
        assert cmp_prompt.messages
        cmp_text = cmp_prompt.messages[0].content.text
        assert "neurox_compare_sessions" in cmp_text
        assert "nx_aaa" in cmp_text
        assert "nx_bbb" in cmp_text
    finally:
        db.close()

    workflows_dir = Path(__file__).resolve().parents[1] / ".agent" / "workflows"
    for fname in (*expected_prompts.keys(), "neurox-compare"):
        wf_path = workflows_dir / f"{fname}.md"
        assert wf_path.is_file(), f"Missing workflow file: {wf_path}"
        content = wf_path.read_text(encoding="utf-8")
        assert content.startswith("---\n") and "description:" in content


def test_pybamm_sandbox_ast_solve_and_fallback(tmp_path: Path) -> None:
    import builtins
    from unittest.mock import patch
    from neurox_mcp.verifiers.python_sandbox import _validate_ast_security, validate_module_name

    # AST security: pybamm passes cleanly while network/OS blocks stay intact
    violations, syntax_err = _validate_ast_security(
        "import pybamm\nfrom pybamm import lithium_ion\nsim = pybamm.Simulation(lithium_ion.SPM())\n"
    )
    assert syntax_err is None
    assert violations == []
    bad_viols, _ = _validate_ast_security("import pybamm\nimport subprocess\n")
    assert any("subprocess" in v for v in bad_viols)
    assert validate_module_name("pybamm") is not None

    # Sandbox execution: SPM + explicit SEI/lithium-plating options with OKane2022
    code = """
import neurox_check

solvers = neurox_check.available_solvers()
assert "pybamm" in solvers
avail = neurox_check.check_pybamm_available()
assert avail["available"] is True
run = neurox_check.run_pybamm_sanity(
    "SPM",
    t_eval=[0, 60],
    options={"SEI": "ec reaction limited", "lithium plating": "reversible"},
    parameter_set="OKane2022",
)
assert run["passed"] is True
assert run["v_min"] > 0.0 and run["v_max"] >= run["v_min"]
assert run["capacity_ah"] is not None and run["capacity_ah"] > 0.0
neurox_check.emit_result(
    True,
    metrics={
        "pybamm_v_min": run["v_min"],
        "pybamm_v_max": run["v_max"],
        "pybamm_cap_ah": run["capacity_ah"],
        "pybamm_pts": run["n_points"],
    },
)
"""
    sb = run_python_verifier(
        code,
        session_id="nx_pybamm",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        timeout_sec=90,
    )
    assert sb.status == VerifierStatus.PASS, sb.failures or sb.stderr
    assert sb.metrics["pybamm_pts"] > 0
    assert any(
        isinstance(dc, dict) and dc.get("solver") == "pybamm" and dc.get("model") == "SPM" and dc.get("passed") is True
        for dc in sb.domain_checks
    )

    # Graceful fallback when pybamm is unavailable
    neurox_check.reset_checks()
    real_import = builtins.__import__

    def _block_pybamm(name, *args, **kwargs):
        if name == "pybamm" or name.startswith("pybamm."):
            raise ImportError("mocked missing pybamm")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=_block_pybamm):
        av_missing = neurox_check.check_pybamm_available()
        run_missing = neurox_check.run_pybamm_sanity("DFN")
    assert av_missing["available"] is False and av_missing["passed"] is None
    assert run_missing["available"] is False and run_missing["passed"] is None
    assert "warning" in run_missing

