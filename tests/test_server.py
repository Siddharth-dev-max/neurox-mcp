"""Integration tests for neurox_mcp.server (FastMCP tools + real stdio handshake)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from neurox_mcp.models import FinalReportStatus, SessionState, VerifierStatus
from neurox_mcp.server import create_server
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers import lean_verifier

EXPECTED_TOOLS = {
    "neurox_init_session",
    "neurox_ground_knowledge",
    "neurox_save_module",
    "neurox_submit_hypothesis",
    "neurox_verify_python",
    "neurox_verify_lean",
    "neurox_get_status",
    "neurox_finalize_report",
    "neurox_lookup_material",
    "neurox_compare_sessions",
    "neurox_novelty_audit",
}

_ARXIV_XML_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.{idx:05d}v1</id>
    <title>MoS2 Subthreshold Swing Study {tag}</title>
    <summary>Analytical electrostatics and mobility modeling for monolayer MoS2 FETs ({tag}).</summary>
    <published>2024-01-10T00:00:00Z</published>
    <updated>2024-01-10T00:00:00Z</updated>
    <author><name>A. Researcher</name></author>
    <category term="cond-mat.mes-hall"/>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2401.{idx:05d}v1"/>
  </entry>
</feed>
"""


def _make_mock_transport(
    *,
    request_log: list[str] | None = None,
    fail_openalex: bool = False,
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request_log is not None:
            request_log.append(url)
        host = request.url.host

        if host == "api.openalex.org":
            if fail_openalex:
                return httpx.Response(500, json={"error": "simulated outage"})
            q = request.url.params.get("search", "q")
            slug = abs(hash(q)) % 100000
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": f"https://openalex.org/W{slug}1",
                            "display_name": f"Monolayer MoS2 Transistor Physics: {q}",
                            "doi": f"https://doi.org/10.1000/mos2.{slug}.1",
                            "publication_year": 2024,
                            "cited_by_count": 42,
                            "abstract_inverted_index": {
                                "Monolayer": [0],
                                "MoS2": [1],
                                "exhibits": [2],
                                "steep": [3],
                                "subthreshold": [4],
                                "swing.": [5],
                            },
                            "authorships": [{"author": {"display_name": "J. Doe"}}],
                            "primary_location": {
                                "landing_page_url": f"https://example.org/{slug}/1",
                                "source": {"display_name": "Nature Electronics"},
                            },
                            "open_access": {"is_oa": True},
                        },
                        {
                            "id": f"https://openalex.org/W{slug}2",
                            "display_name": f"High-k HfO2 Gate Electrostatics: {q}",
                            "doi": f"https://doi.org/10.1000/mos2.{slug}.2",
                            "publication_year": 2023,
                            "cited_by_count": 19,
                            "abstract_inverted_index": {
                                "HfO2": [0],
                                "reduces": [1],
                                "EOT": [2],
                                "below": [3],
                                "1": [4],
                                "nm.": [5],
                            },
                            "authorships": [],
                            "primary_location": {},
                            "open_access": {"is_oa": False},
                        },
                    ]
                },
            )

        if host == "export.arxiv.org":
            q = request.url.params.get("search_query", "q")
            idx = abs(hash(q)) % 89999 + 10000
            return httpx.Response(
                200,
                text=_ARXIV_XML_TEMPLATE.format(idx=idx, tag=q[:24]),
                headers={"content-type": "application/atom+xml"},
            )

        if host == "pubchem.ncbi.nlm.nih.gov":
            if "MoS2" in url or "HfO2" in url:
                cid = 14820 if "MoS2" in url else 62417
                formula = "MoS2" if "MoS2" in url else "HfO2"
                return httpx.Response(
                    200,
                    json={
                        "PropertyTable": {
                            "Properties": [
                                {
                                    "CID": cid,
                                    "MolecularFormula": formula,
                                    "MolecularWeight": 160.07 if formula == "MoS2" else 210.49,
                                    "IUPACName": f"mock {formula}",
                                }
                            ]
                        }
                    },
                )
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

        if host == "api.materialsproject.org":
            formula = request.url.params.get("formula", "MoS2")
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "material_id": f"mp-mock-{formula.lower()}",
                            "formula_pretty": formula,
                            "band_gap": 1.8 if formula == "MoS2" else 5.7,
                            "formation_energy_per_atom": -0.95,
                            "energy_above_hull": 0.0,
                            "is_metal": False,
                            "density": 5.06 if formula == "MoS2" else 9.68,
                            "symmetry": {"crystal_system": "Hexagonal"},
                        }
                    ]
                },
            )

        return httpx.Response(404, text=f"Unhandled mock URL: {url}")

    return httpx.MockTransport(_handler)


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
    first = raw[0]
    text = getattr(first, "text", None)
    assert isinstance(text, str), f"Unexpected content block from {tool_name}: {first!r}"
    return json.loads(text)


def _make_isolated_server(
    tmp_path: Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[Any, NeuroxDB, Path, Path]:
    db_path = tmp_path / "sessions.db"
    traces_dir = tmp_path / "traces"
    artifacts_dir = tmp_path / "artifacts"
    db = NeuroxDB(db_path=db_path, traces_dir=traces_dir)
    server = create_server(
        db=db,
        transport=transport,
        artifacts_dir=artifacts_dir,
        lean_workspace_dir=tmp_path / "lean_ws",
    )
    return server, db, traces_dir, artifacts_dir


async def test_lists_all_seven_exact_tool_names(tmp_path: Path) -> None:
    server, db, _, _ = _make_isolated_server(tmp_path)
    try:
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert names == EXPECTED_TOOLS
        assert len(tools) == 11
    finally:
        db.close()


def test_import_does_not_create_default_db(tmp_path: Path) -> None:
    db_path = tmp_path / "should_not_exist" / "sessions.db"
    env = os.environ.copy()
    env["NEUROX_DB_PATH"] = str(db_path)
    env["NEUROX_TRACES_DIR"] = str(tmp_path / "traces")
    env["NEUROX_ARTIFACTS_DIR"] = str(tmp_path / "artifacts")
    proc = subprocess.run(
        [sys.executable, "-c", "import neurox_mcp.server; print('imported')"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "imported" in proc.stdout
    assert not db_path.exists()
    assert not db_path.parent.exists()


async def test_medium_mos2_full_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.delenv("NEUROX_OPENALEX_EMAIL", raising=False)
    request_log: list[str] = []
    server, db, traces_dir, artifacts_dir = _make_isolated_server(
        tmp_path,
        transport=_make_mock_transport(request_log=request_log),
    )
    try:
        init_res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Design a monolayer MoS2 FET operating below 0.5 V at 300 K.",
                "domain": "semiconductor device physics",
                "effort_level": "Medium",
                "quantitative_targets": {"V_DD_max_V": 0.5, "SS_max_mV_dec": 65.0},
                "physical_constraints": [
                    "Boltzmann limit SS >= ln(10)*k_B*T/q at 300 K",
                    "HfO2 high-k gate dielectric",
                ],
            },
        )
        assert init_res["ok"] is True
        assert init_res["state"] == SessionState.INIT.value
        assert init_res["effort_level"] == "Medium"
        sid = init_res["session_id"]

        ground_res = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": [
                    "monolayer MoS2 electron mobility FET",
                    "subthreshold swing Boltzmann limit transistor",
                    "HfO2 high-k dielectric gate oxide",
                ],
                "material_formulas": ["MoS2", "HfO2"],
            },
        )
        assert ground_res["ok"] is True
        assert ground_res["state"] == SessionState.GROUNDED.value
        assert ground_res["sources_found"] >= 6
        assert ground_res["constants_count"] >= 3
        assert len(request_log) > 0
        assert len(ground_res["materials"]) == 2
        assert ground_res["connector_errors"] == {}

        # Submit rev_1 (fails Python due to excessive SS from thick oxide / traps)
        hyp1 = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "Thick HfO2 gate MoS2 FET baseline",
                "mechanism": "Top-gated monolayer MoS2 with 20 nm HfO2 and high interface trap density.",
                "assumptions": ["T = 300 K", "eps_r(HfO2) = 20", "t_ox = 20 nm"],
                "governing_equations": ["SS = ln(10) * (k_B * T / q) * (1 + C_it / C_ox)"],
            },
        )
        assert hyp1["ok"] is True
        assert hyp1["hypothesis_rev"] == "rev_1"
        assert hyp1["state"] == SessionState.HYPOTHESIZED.value

        failing_code = """
import math
from neurox_check import check_bound, check_dimensional_consistency, emit_result, ureg

v_t = (300 * ureg.kelvin * ureg.boltzmann_constant / ureg.elementary_charge).to("mV")
c_ox = (20.0 * ureg.vacuum_permittivity / (20 * ureg.nm)).to("F/m**2")
c_it = 0.015 * ureg("F/m**2")
ss = math.log(10) * v_t * (1.0 + (c_it / c_ox).to_base_units().magnitude)

ok_dim = check_dimensional_consistency("V / m", "N / C")
ok_ss = check_bound("SS_300K", ss, min_val=59.5, max_val=65.0, unit="mV")
emit_result(passed=ok_dim and ok_ss, metrics={"SS_mV_dec": ss.magnitude})
"""
        py1 = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_1",
                "python_code": failing_code,
            },
        )
        assert py1["ok"] is True
        assert py1["status"] == VerifierStatus.FAIL.value
        assert py1["passed"] is False
        assert py1["state"] == SessionState.ITERATING.value
        assert py1["next_recommended_tool"] == "neurox_submit_hypothesis"

        # Iterate with rev_2 (thin HfO2 gate dielectric + low C_it + SVG plot)
        hyp2 = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "Scaled 3 nm HfO2 gate MoS2 FET",
                "mechanism": "Scaled high-k HfO2 reduces EOT and brings SS close to the 60 mV/dec Boltzmann limit.",
                "assumptions": ["T = 300 K", "eps_r(HfO2) = 20", "t_ox = 3 nm", "C_it = 1e-3 F/m^2"],
                "governing_equations": ["SS = ln(10) * (k_B * T / q) * (1 + C_it / C_ox)"],
            },
        )
        assert hyp2["ok"] is True
        assert hyp2["hypothesis_rev"] == "rev_2"

        passing_code = """
import math
import numpy as np
import matplotlib.pyplot as plt
from neurox_check import check_bound, check_dimensional_consistency, emit_result, ureg

v_t = (300 * ureg.kelvin * ureg.boltzmann_constant / ureg.elementary_charge).to("mV")
c_ox = (20.0 * ureg.vacuum_permittivity / (3 * ureg.nm)).to("F/m**2")
c_it = 1.0e-3 * ureg("F/m**2")
ss = math.log(10) * v_t * (1.0 + (c_it / c_ox).to_base_units().magnitude)

vg = np.linspace(0.0, 0.5, 50)
id_rel = 10.0 ** ((vg * 1000.0 - 250.0) / ss.magnitude)

fig, ax = plt.subplots(figsize=(5, 3))
ax.semilogy(vg, id_rel)
ax.set_xlabel("V_GS (V)")
ax.set_ylabel("Relative I_D")
ax.set_title("MoS2/HfO2 Transfer Curve")
fig.savefig("mos2_id_vg.svg")
plt.close(fig)

ok_dim = check_dimensional_consistency("V / m", "N / C")
ok_vt = check_bound("V_T_300K", v_t, min_val=25.0, max_val=26.5, unit="mV")
ok_ss = check_bound("SS_300K", ss, min_val=59.5, max_val=65.0, unit="mV")
emit_result(passed=ok_dim and ok_vt and ok_ss, metrics={"SS_mV_dec": ss.magnitude})
"""
        py2 = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_2",
                "python_code": passing_code,
            },
        )
        assert py2["ok"] is True
        assert py2["status"] == VerifierStatus.PASS.value
        assert py2["passed"] is True
        assert py2["state"] == SessionState.VERIFIED_PASS.value
        artifacts = py2["result"]["artifacts"]
        svg_artifacts = [a for a in artifacts if a["kind"] == "svg" and a["valid"]]
        assert len(svg_artifacts) == 1
        svg_path = Path(svg_artifacts[0]["path"])
        assert svg_path.exists()
        assert artifacts_dir.resolve() in svg_path.resolve().parents

        final_res = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {
                "session_id": sid,
                "summary_markdown": "## MoS2 FET Verified\nScaled 3 nm HfO2 achieves sub-65 mV/dec swing.",
            },
        )
        assert final_res["ok"] is True
        assert final_res["status"] == FinalReportStatus.VERIFIED.value
        assert final_res["state"] == SessionState.FINALIZED.value
        assert final_res["iterations_used"] == 2
        trace_path = Path(final_res["trace_path"])
        assert trace_path.exists()
        assert traces_dir.resolve() in trace_path.resolve().parents
        trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
        assert len(trace_data["hypotheses"]) == 2
        assert len(trace_data["verifier_runs"]) == 2
        assert len(trace_data["grounding_sources"]) >= 6

        # Grounding after finalization must fail before issuing any HTTP requests.
        before_count = len(request_log)
        after_final_ground = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": ["MoS2 follow-up query one", "MoS2 follow-up query two"],
            },
        )
        assert after_final_ground["ok"] is False
        assert after_final_ground["error_code"] == "SESSION_FINALIZED"
        assert len(request_log) == before_count
    finally:
        db.close()


async def test_out_of_order_and_premature_finalize(tmp_path: Path) -> None:
    request_log: list[str] = []
    server, db, _, _ = _make_isolated_server(
        tmp_path,
        transport=_make_mock_transport(request_log=request_log),
    )
    try:
        missing = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": "nx_does_not_exist",
                "queries": ["query one", "query two"],
            },
        )
        assert missing["ok"] is False
        assert missing["error_code"] == "SESSION_NOT_FOUND"
        assert request_log == []

        init_res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Check state guards",
                "domain": "physics",
                "effort_level": "Medium",
                "quantitative_targets": {},
                "physical_constraints": [],
            },
        )
        sid = init_res["session_id"]

        # Query count bounds enforced before HTTP traffic
        for bad_queries in (["only one"], ["q1", "q2", "q3", "q4", "q5", "q6"]):
            bad_q_res = await _call_tool_json(
                server,
                "neurox_ground_knowledge",
                {"session_id": sid, "queries": bad_queries},
            )
            assert bad_q_res["ok"] is False
            assert bad_q_res["error_code"] == "INVALID_QUERY_COUNT"
        assert request_log == []

        # Out-of-order submit, verify, finalize in INIT
        sub_err = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "Too early",
                "mechanism": "No grounding yet.",
                "assumptions": [],
                "governing_equations": [],
            },
        )
        assert sub_err["ok"] is False
        assert sub_err["error_code"] == "GROUNDING_REQUIRED"

        py_err = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_1",
                "python_code": "from neurox_check import emit_result\nemit_result(True)",
            },
        )
        assert py_err["ok"] is False
        assert py_err["error_code"] == "GROUNDING_REQUIRED"

        fin_err = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {"session_id": sid, "summary_markdown": "Premature"},
        )
        assert fin_err["ok"] is False
        assert fin_err["error_code"] == "FINALIZE_LOCKED"

        # Ground and submit, then verify premature finalize is still locked
        gr = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": ["MoS2 mobility transistor", "HfO2 dielectric constant"],
            },
        )
        assert gr["ok"] is True

        sub = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "Unverified hypothesis",
                "mechanism": "Pending verification.",
                "assumptions": [],
                "governing_equations": [],
            },
        )
        assert sub["ok"] is True

        fin_err_2 = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {"session_id": sid, "summary_markdown": "Still premature"},
        )
        assert fin_err_2["ok"] is False
        assert fin_err_2["error_code"] == "FINALIZE_LOCKED"
    finally:
        db.close()


async def test_partial_connector_failure_still_grounds(tmp_path: Path) -> None:
    server, db, _, _ = _make_isolated_server(
        tmp_path,
        transport=_make_mock_transport(fail_openalex=True),
    )
    try:
        init_res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Resilient grounding check",
                "domain": "materials",
                "effort_level": "Low",
                "quantitative_targets": {},
                "physical_constraints": [],
            },
        )
        sid = init_res["session_id"]
        ground_res = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": ["MoS2 semiconductor", "HfO2 dielectric"],
                "material_formulas": ["MoS2"],
            },
        )
        assert ground_res["ok"] is True
        assert ground_res["state"] == SessionState.GROUNDED.value
        assert ground_res["sources_found"] >= 3
        assert any(k.startswith("openalex:") for k in ground_res["connector_errors"])
    finally:
        db.close()


async def test_lean_cheat_and_missing_lean_blocks_high_finalize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lean_verifier.shutil, "which", lambda _name: None)
    server, db, _, _ = _make_isolated_server(
        tmp_path,
        transport=_make_mock_transport(),
    )
    try:
        init_res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "High effort Lean gate test",
                "domain": "semiconductor device physics",
                "effort_level": "High",
                "quantitative_targets": {"SS_max_mV_dec": 65.0},
                "physical_constraints": ["Boltzmann limit"],
            },
        )
        sid = init_res["session_id"]

        ground_res = await _call_tool_json(
            server,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": [
                    "MoS2 mobility transistor",
                    "subthreshold swing Boltzmann limit",
                    "HfO2 gate dielectric",
                ],
                "material_formulas": ["MoS2", "HfO2"],
            },
        )
        assert ground_res["ok"] is True
        assert ground_res["sources_found"] >= 10

        sub1 = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "High-effort hypothesis rev1",
                "mechanism": "Test cheat detection and missing Lean gate.",
                "assumptions": ["T = 300 K"],
                "governing_equations": ["SS >= 59.5 mV/dec"],
            },
        )
        assert sub1["hypothesis_rev"] == "rev_1"

        py_ok = "from neurox_check import emit_result\nemit_result(True, {'ok': 1})\n"
        py1 = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_1",
                "python_code": py_ok,
            },
        )
        assert py1["ok"] is True
        assert py1["status"] == VerifierStatus.PASS.value
        assert py1["state"] == SessionState.VERIFIED_PARTIAL.value

        cheat_lean = await _call_tool_json(
            server,
            "neurox_verify_lean",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_1",
                "lean_code": "theorem ss_bound : 1 = 1 := by sorry\n",
            },
        )
        assert cheat_lean["ok"] is True
        assert cheat_lean["status"] == VerifierStatus.CHEAT_DETECTED.value
        assert "sorry" in cheat_lean["result"]["cheat_tokens"]
        assert cheat_lean["state"] == SessionState.ITERATING.value

        sub2 = await _call_tool_json(
            server,
            "neurox_submit_hypothesis",
            {
                "session_id": sid,
                "title": "High-effort hypothesis rev2",
                "mechanism": "Clean proof attempt when Lean is absent.",
                "assumptions": ["T = 300 K"],
                "governing_equations": ["1 + 1 = 2"],
            },
        )
        assert sub2["hypothesis_rev"] == "rev_2"

        py2 = await _call_tool_json(
            server,
            "neurox_verify_python",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_2",
                "python_code": py_ok,
            },
        )
        assert py2["state"] == SessionState.VERIFIED_PARTIAL.value

        missing_lean = await _call_tool_json(
            server,
            "neurox_verify_lean",
            {
                "session_id": sid,
                "hypothesis_rev": "rev_2",
                "lean_code": "theorem ok_proof : 1 + 1 = 2 := rfl\n",
            },
        )
        assert missing_lean["ok"] is True
        assert missing_lean["status"] == VerifierStatus.LEAN_NOT_INSTALLED.value
        assert missing_lean["result"]["install_hint"]
        assert missing_lean["state"] == SessionState.VERIFIED_PARTIAL.value
        assert missing_lean["can_finalize"] is False

        blocked_final = await _call_tool_json(
            server,
            "neurox_finalize_report",
            {"session_id": sid, "summary_markdown": "Should remain locked"},
        )
        assert blocked_final["ok"] is False
        assert blocked_final["error_code"] == "FINALIZE_LOCKED"
    finally:
        db.close()


async def test_get_status_returns_resumable_state(tmp_path: Path) -> None:
    server1, db1, traces_dir, artifacts_dir = _make_isolated_server(
        tmp_path,
        transport=_make_mock_transport(),
    )
    try:
        init_res = await _call_tool_json(
            server1,
            "neurox_init_session",
            {
                "goal": "Resumability check",
                "domain": "semiconductor",
                "effort_level": "Medium",
                "quantitative_targets": {"V_DD_max_V": 0.5},
                "physical_constraints": ["T = 300 K"],
            },
        )
        sid = init_res["session_id"]
        await _call_tool_json(
            server1,
            "neurox_ground_knowledge",
            {
                "session_id": sid,
                "queries": ["MoS2 transistor mobility", "Boltzmann thermal voltage"],
                "material_formulas": ["MoS2"],
            },
        )
    finally:
        db1.close()

    # Open a brand-new DB and server pointing to the same SQLite file.
    db2 = NeuroxDB(db_path=tmp_path / "sessions.db", traces_dir=traces_dir)
    server2 = create_server(db=db2, artifacts_dir=artifacts_dir)
    try:
        status = await _call_tool_json(
            server2,
            "neurox_get_status",
            {"session_id": sid},
        )
        assert status["ok"] is True
        assert status["session"]["session_id"] == sid
        assert status["session"]["state"] == SessionState.GROUNDED.value
        assert status["preset"]["level"] == "Medium"
        assert status["remaining_iterations"] == 4
        assert status["grounding_count"] >= 6
        assert len(status["cached_constants"]) >= 3
        assert status["next_recommended_tool"] == "neurox_submit_hypothesis"
    finally:
        db2.close()


async def test_invalid_effort_level_returns_invalid_input(tmp_path: Path) -> None:
    server, db, _, _ = _make_isolated_server(tmp_path)
    try:
        res = await _call_tool_json(
            server,
            "neurox_init_session",
            {
                "goal": "Bad effort level test",
                "domain": "physics",
                "effort_level": "Ludicrous",
                "quantitative_targets": {},
                "physical_constraints": [],
            },
        )
        assert res["ok"] is False
        assert res["error_code"] == "INVALID_INPUT"
        assert res["required_next_step"] == "neurox_init_session"
    finally:
        db.close()


async def test_stdio_subprocess_handshake(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["NEUROX_DB_PATH"] = str(tmp_path / "stdio_sessions.db")
    env["NEUROX_TRACES_DIR"] = str(tmp_path / "stdio_traces")
    env["NEUROX_ARTIFACTS_DIR"] = str(tmp_path / "stdio_artifacts")
    env["PYTHONUTF8"] = "1"

    params = StdioServerParameters(
        command="uv",
        args=["run", "--no-sync", "neurox-mcp"],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init_result = await session.initialize()
            assert init_result.serverInfo.name == "neurox-mcp"
            tools_result = await session.list_tools()
            tool_names = {t.name for t in tools_result.tools}
            assert tool_names == EXPECTED_TOOLS
            assert len(tools_result.tools) == 11
    assert not (tmp_path / "stdio_sessions.db").exists()


def _parse_mcp_call_result(call_result: Any, tool_name: str) -> dict[str, Any]:
    assert not getattr(call_result, "isError", False), (
        f"MCP tool {tool_name} returned error: {call_result!r}"
    )
    structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict) and structured:
        if (
            len(structured) == 1
            and "result" in structured
            and isinstance(structured["result"], dict)
        ):
            return structured["result"]
        return structured
    content = getattr(call_result, "content", None)
    assert content, f"Empty MCP tool response for {tool_name}"
    first = content[0]
    text = getattr(first, "text", None)
    assert isinstance(text, str), (
        f"Unexpected content block from {tool_name}: {first!r}"
    )
    return json.loads(text)


def _resolve_stdio_server_command(launch_mode: str) -> tuple[str, list[str]]:
    if launch_mode == "module":
        return sys.executable, ["-m", "neurox_mcp.server"]
    if launch_mode == "entrypoint":
        if sys.platform == "win32":
            candidate = Path(sys.executable).with_name("neurox-mcp.exe")
            if candidate.is_file():
                return str(candidate), []
            resolved = shutil.which("neurox-mcp")
            if resolved:
                return resolved, []
        else:
            resolved = shutil.which("neurox-mcp")
            if resolved:
                return resolved, []
            candidate = Path(sys.executable).with_name("neurox-mcp")
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate), []
        pytest.skip("neurox-mcp entrypoint not installed")
    raise ValueError(f"Unsupported launch_mode: {launch_mode!r}")


@pytest.mark.parametrize("launch_mode", ["module", "entrypoint"])
async def test_stdio_verify_python_no_deadlock(
    tmp_path: Path,
    launch_mode: str,
) -> None:
    command, args = _resolve_stdio_server_command(launch_mode)
    db_path = tmp_path / "stdio_sessions.db"
    env = os.environ.copy()
    env["NEUROX_DB_PATH"] = str(db_path)
    env["NEUROX_TRACES_DIR"] = str(tmp_path / "stdio_traces")
    env["NEUROX_ARTIFACTS_DIR"] = str(tmp_path / "stdio_artifacts")
    env["PYTHONUTF8"] = "1"

    params = StdioServerParameters(
        command=command,
        args=args,
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
    )

    verify_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from neurox_check import emit_result\n"
        "stem = Path(sys.executable).stem.lower()\n"
        "emit_result(stem.startswith('python'), metrics={'exe_stem': stem})\n"
    )

    async def _run_flow() -> None:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init_result = await session.initialize()
                assert init_result.serverInfo.name == "neurox-mcp"

                init_res = _parse_mcp_call_result(
                    await session.call_tool(
                        "neurox_init_session",
                        {
                            "goal": "Verify stdio Python sandbox execution without deadlock.",
                            "domain": "semiconductor device physics",
                            "effort_level": "Low",
                            "quantitative_targets": {"SS_max_mV_dec": 65.0},
                            "physical_constraints": ["T = 300 K"],
                        },
                    ),
                    "neurox_init_session",
                )
                assert init_res["ok"] is True
                sid = init_res["session_id"]

                ground_res = _parse_mcp_call_result(
                    await session.call_tool(
                        "neurox_ground_knowledge",
                        {
                            "session_id": sid,
                            "queries": [
                                "MoS2 mobility",
                                "HfO2 permittivity",
                                "SiO2 bandgap",
                            ],
                            "material_formulas": ["MoS2", "HfO2", "SiO2"],
                        },
                    ),
                    "neurox_ground_knowledge",
                )
                assert ground_res["ok"] is True
                assert ground_res["sources_found"] >= 3

                hyp_res = _parse_mcp_call_result(
                    await session.call_tool(
                        "neurox_submit_hypothesis",
                        {
                            "session_id": sid,
                            "title": "Stdio Python sandbox regression check",
                            "mechanism": "Sandbox resolves a Python interpreter and exits cleanly.",
                            "assumptions": ["T = 300 K"],
                            "governing_equations": ["exe_stem starts with python"],
                        },
                    ),
                    "neurox_submit_hypothesis",
                )
                assert hyp_res["ok"] is True
                rev = hyp_res["hypothesis_rev"]

                py_res = _parse_mcp_call_result(
                    await session.call_tool(
                        "neurox_verify_python",
                        {
                            "session_id": sid,
                            "hypothesis_rev": rev,
                            "python_code": verify_code,
                            "timeout_sec": 10,
                        },
                    ),
                    "neurox_verify_python",
                )
                assert py_res["ok"] is True
                assert py_res["status"] == VerifierStatus.PASS.value
                assert py_res["passed"] is True
                assert py_res["result"]["metrics"]["exe_stem"].startswith("python")

    await asyncio.wait_for(_run_flow(), timeout=45)
    assert db_path.exists()
