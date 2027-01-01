"""MCP stdio server exposing the Neurox neuro-symbolic discovery workflow."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

try:
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError:  # pragma: no cover - older mcp releases without DNS rebinding settings
    TransportSecuritySettings = None  # type: ignore[assignment,misc]

from neurox_mcp.connectors.arxiv_client import search_arxiv
from neurox_mcp.connectors.materials import lookup_materials
from neurox_mcp.connectors.nist_constants import constants_for_query
from neurox_mcp.connectors.openalex import search_openalex
from neurox_mcp.connectors.pubchem import lookup_pubchem
from neurox_mcp.effort_presets import get_effort_preset, parse_effort_level
from neurox_mcp.grounding.standards_db import lookup_material as _lookup_standard_material
from neurox_mcp.models import (
    EffortLevel,
    GroundingBundle,
    GroundingSource,
    MaterialRecord,
    SessionState,
    StateErrorResponse,
    VerifierType,
)
from neurox_mcp.reporting.compare_export import compare_sessions as _compare_sessions_impl
from neurox_mcp.state_machine import NeuroxStateMachine, StateTransitionError
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers.lean_verifier import verify_lean
from neurox_mcp.verifiers.novelty_audit import run_novelty_audit as _run_novelty_audit
from neurox_mcp.verifiers.novelty_audit import run_novelty_audit as _run_novelty_audit
from neurox_mcp.verifiers.python_sandbox import run_python_verifier

_SERVER_INSTRUCTIONS = (
    "Neurox enforces a stateful neuro-symbolic scientific discovery workflow. "
    "Always call tools in order: neurox_init_session -> neurox_ground_knowledge "
    "(2-5 queries) -> neurox_submit_hypothesis -> neurox_verify_python "
    "(and neurox_verify_lean when required by effort preset) -> neurox_finalize_report. "
    "Use neurox_get_status at any time to resume or inspect remaining iterations. "
    "Combine formal rigor with practical hardware and system-integration engineering: "
    "(1) Real part grounding — whenever commercial off-the-shelf components apply "
    "(semiconductors, drivers, heatsinks, pumps, capacitors, valves), ground representative "
    "models against at least one real vendor datasheet / orderable MPN alongside scientific "
    "literature. "
    "(2) Explicit boundary conservatism — never silently assume favorable boundary conditions "
    "(e.g., forced air when still air was not ruled out, or floating mounts without checking "
    "rigid-mount thermal-expansion stress); state baseline boundary assumptions explicitly and "
    "evaluate the conservative alternative. "
    "(3) System-integration checks — include practical packaging and integration trade-offs "
    "(module splitting, mounting/thermal expansion, auxiliary low-temperature loops, and "
    "internal component pressure-drop allocation) in the final synthesis. "
    "Dual reporting: whenever a certified design backs off the unconstrained Pareto front "
    "to satisfy P99 UQ and adversarial corners, the final summary MUST present both points "
    "side-by-side: (a) Unconstrained Nominal Pareto Optimum (apples-to-apples performance "
    "ceiling), and (b) UQ + Adversarial Certified Design Point (explicitly showing the "
    "'cost of safety' margin). "
    "Scientia extension: effort_level='Scientia' inherits all Ultra floors and additionally "
    "requires a grounded novelty gap (`neurox_check.declare_novelty_gap(...)` -> "
    "NOVELTY_GAP_REQUIRED) plus at least one scientific discovery artifact via "
    "`neurox_check.discover_law(..., mode='auto'|'stlsq'|'gp')`, "
    "`neurox_check.discover_pde(..., method='auto'|'weak'|'fd')`, "
    "`neurox_check.design_experiment(...)`, or "
    "`neurox_check.test_conjecture(...)` (SCIENTIA_DISCOVERY_REQUIRED), rendered in the "
    "HTML Dossier's Scientia Discovery Ledger."
)


def _clean_env(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def _invalid_input(
    message: str,
    *,
    required_next_step: str,
    session_id: str | None = None,
    current_state: SessionState | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return StateErrorResponse(
        error_code="INVALID_INPUT",
        message=message,
        session_id=session_id,
        current_state=current_state,
        required_next_step=required_next_step,
        details=details or {},
    ).model_dump(mode="json")


def create_server(
    *,
    db: NeuroxDB | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    artifacts_dir: Path | str | None = None,
    lean_workspace_dir: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    transport_security: Any | None = None,
) -> FastMCP:
    """Create a configured Neurox FastMCP server instance.

    Default SQLite storage is instantiated lazily on first tool call so importing
    this module never creates files under ``~/.neurox/``.
    """
    server_kwargs: dict[str, Any] = {
        "instructions": _SERVER_INSTRUCTIONS,
        "host": host,
        "port": port,
    }
    if transport_security is not None:
        server_kwargs["transport_security"] = transport_security
    server = FastMCP("neurox-mcp", **server_kwargs)

    _db: NeuroxDB | None = db
    _sm: NeuroxStateMachine | None = NeuroxStateMachine(db) if db is not None else None

    def _get_runtime() -> tuple[NeuroxDB, NeuroxStateMachine]:
        nonlocal _db, _sm
        if _db is None:
            _db = NeuroxDB()
        if _sm is None:
            _sm = NeuroxStateMachine(_db)
        return _db, _sm

    @server.tool(
        name="neurox_init_session",
        description=(
            "Initialize a new stateful Neurox scientific discovery session with an "
            "effort preset (Low, Medium, High, Extra High, Max, Ultra), quantitative "
            "targets, and physical constraints."
        ),
    )
    async def neurox_init_session(
        goal: str,
        domain: str,
        effort_level: str,
        quantitative_targets: dict[str, Any],
        physical_constraints: list[str],
        pareto_objective: dict[str, Any] | None = None,
        deep_discovery: bool | None = None,
        two_phase_discovery: bool | None = None,
        target_novelty_tier: int | None = None,
    ) -> dict[str, Any]:
        """Start a new discovery session and return its session_id, preset limits, and initial state."""
        try:
            level = parse_effort_level(effort_level)
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                required_next_step="neurox_init_session",
                details={"allowed_effort_levels": [e.value for e in EffortLevel]},
            )

        try:
            _, sm = _get_runtime()
            session = sm.init_session(
                goal=goal,
                domain=domain,
                effort_level=level,
                quantitative_targets=quantitative_targets,
                physical_constraints=physical_constraints,
                pareto_objective=pareto_objective,
                deep_discovery=deep_discovery,
                two_phase_discovery=two_phase_discovery,
                target_novelty_tier=target_novelty_tier,
            )
            preset = get_effort_preset(session.effort_level)
            return {
                "ok": True,
                "session_id": session.session_id,
                "state": session.state.value,
                "effort_level": session.effort_level.value,
                "session": session.model_dump(mode="json"),
                "preset": preset.model_dump(mode="json"),
                "next_recommended_tool": "neurox_ground_knowledge",
            }
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(str(exc), required_next_step="neurox_init_session")

    @server.tool(
        name="neurox_ground_knowledge",
        description=(
            "Ground the session against scientific literature and physical databases "
            "(OpenAlex, arXiv, PubChem, Materials Project with offline fallback, and "
            "NIST CODATA constants). Requires 2 to 5 non-empty queries per call."
        ),
    )
    async def neurox_ground_knowledge(
        session_id: str,
        queries: list[str],
        material_formulas: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch and persist deduplicated grounding evidence before unlocking hypothesis submission."""
        try:
            db_inst, sm = _get_runtime()
            session = db_inst.get_session(session_id)
            if session is None:
                return StateErrorResponse(
                    error_code="SESSION_NOT_FOUND",
                    message=f"No session found with session_id={session_id!r}.",
                    session_id=session_id,
                    required_next_step="neurox_init_session",
                ).model_dump(mode="json")

            if session.state == SessionState.FINALIZED:
                return StateErrorResponse(
                    error_code="SESSION_FINALIZED",
                    message=f"Session {session_id} is already finalized and cannot accept new grounding.",
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_init_session",
                ).model_dump(mode="json")

            if len(queries) < 2 or len(queries) > 5:
                return StateErrorResponse(
                    error_code="INVALID_QUERY_COUNT",
                    message=(
                        f"Grounding requires between 2 and 5 queries (received {len(queries)})."
                    ),
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_ground_knowledge",
                    details={
                        "query_count": len(queries),
                        "min_queries": 2,
                        "max_queries": 5,
                    },
                ).model_dump(mode="json")

            clean_queries = [str(q).strip() for q in queries]
            if any(not q for q in clean_queries):
                return _invalid_input(
                    "Grounding queries must all be non-empty strings.",
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_ground_knowledge",
                )

            clean_formulas: list[str] = []
            seen_formulas: set[str] = set()
            for raw_formula in material_formulas or []:
                f_clean = str(raw_formula).strip()
                if f_clean and f_clean.lower() not in seen_formulas:
                    seen_formulas.add(f_clean.lower())
                    clean_formulas.append(f_clean)

            preset = get_effort_preset(session.effort_level)
            limit = max(
                5,
                min(
                    10,
                    (preset.min_grounding_sources + len(clean_queries) - 1)
                    // len(clean_queries),
                ),
            )
            email = _clean_env("NEUROX_OPENALEX_EMAIL")
            api_key = _clean_env("MP_API_KEY")

            task_specs: list[tuple[str, str, Any]] = []
            pubchem_seen: set[str] = set()

            for q in clean_queries:
                task_specs.append(
                    (
                        "sources",
                        f"openalex:{q}",
                        search_openalex(
                            q,
                            limit=limit,
                            email=email,
                            db=db_inst,
                            transport=transport,
                        ),
                    )
                )
                task_specs.append(
                    (
                        "sources",
                        f"arxiv:{q}",
                        search_arxiv(
                            q,
                            limit=limit,
                            db=db_inst,
                            transport=transport,
                        ),
                    )
                )
                q_key = q.lower()
                if q_key not in pubchem_seen:
                    pubchem_seen.add(q_key)
                    task_specs.append(
                        (
                            "sources",
                            f"pubchem:{q}",
                            lookup_pubchem(q, db=db_inst, transport=transport),
                        )
                    )

            for formula in clean_formulas:
                f_key = formula.lower()
                if f_key not in pubchem_seen:
                    pubchem_seen.add(f_key)
                    task_specs.append(
                        (
                            "sources",
                            f"pubchem:{formula}",
                            lookup_pubchem(formula, db=db_inst, transport=transport),
                        )
                    )

            if clean_formulas:
                task_specs.append(
                    (
                        "materials",
                        "materials",
                        lookup_materials(
                            clean_formulas,
                            api_key=api_key,
                            db=db_inst,
                            transport=transport,
                        ),
                    )
                )

            gathered = await asyncio.gather(
                *(spec[2] for spec in task_specs),
                return_exceptions=True,
            )

            all_sources: list[GroundingSource] = []
            seen_source_keys: set[tuple[str, str]] = set()
            material_records: list[MaterialRecord] = []
            connector_errors: dict[str, str] = {}
            cached_hits = 0

            def _add_sources(items: list[GroundingSource]) -> None:
                for src in items:
                    key = (src.source_type.value, src.source_id)
                    if key not in seen_source_keys:
                        seen_source_keys.add(key)
                        all_sources.append(src)

            for (kind, label, _), outcome in zip(task_specs, gathered):
                if isinstance(outcome, BaseException):
                    connector_errors[label] = f"{type(outcome).__name__}: {outcome}"
                    continue
                if kind == "materials":
                    records, mat_sources, mat_hits = outcome
                    material_records.extend(records)
                    _add_sources(mat_sources)
                    cached_hits += int(mat_hits)
                else:
                    src_list, was_cached = outcome
                    _add_sources(src_list)
                    if was_cached:
                        cached_hits += 1

            try:
                constants = constants_for_query(clean_queries)
            except Exception as exc:
                constants = []
                connector_errors["nist_constants"] = f"{type(exc).__name__}: {exc}"

            bundle = GroundingBundle(
                queries=clean_queries,
                material_formulas=clean_formulas,
                sources=all_sources,
                constants=constants,
                connector_errors=connector_errors,
                cached_hits=cached_hits,
            )
            response = sm.record_grounding(session_id, bundle)
            response["sources"] = [s.model_dump(mode="json") for s in all_sources]
            response["constants"] = [c.model_dump(mode="json") for c in constants]
            response["materials"] = [m.model_dump(mode="json") for m in material_records]
            return response
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_ground_knowledge",
            )

    @server.tool(
        name="neurox_submit_hypothesis",
        description=(
            "Submit a new hypothesis revision (or branch revision within the effort "
            "preset branch cap) after grounding succeeds or while iterating after "
            "a failed verification."
        ),
    )
    async def neurox_submit_hypothesis(
        session_id: str,
        title: str,
        mechanism: str,
        assumptions: list[str],
        governing_equations: list[str],
        branch_id: str = "main",
        novelty_mechanism: str | None = None,
    ) -> dict[str, Any]:
        """Register a hypothesis revision and advance the session into HYPOTHESIZED."""
        try:
            db_inst, sm = _get_runtime()
            hypothesis = sm.submit_hypothesis(
                session_id=session_id,
                title=title,
                mechanism=mechanism,
                assumptions=assumptions,
                governing_equations=governing_equations,
                branch_id=branch_id,
                novelty_mechanism=novelty_mechanism,
            )
            session = db_inst.get_session(session_id)
            assert session is not None
            preset = get_effort_preset(session.effort_level)
            return {
                "ok": True,
                "session_id": session_id,
                "hypothesis_rev": hypothesis.rev,
                "branch_id": hypothesis.branch_id,
                "state": session.state.value,
                "hypothesis": hypothesis.model_dump(mode="json"),
                "remaining_iterations": max(
                    0, preset.max_iterations - session.iteration_count
                ),
                "lean_required": preset.lean_required,
                "next_recommended_tool": "neurox_verify_python",
            }
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_submit_hypothesis",
            )

    @server.tool(
        name="neurox_verify_python",
        description=(
            "Execute a Python physics/engineering verification script inside the "
            "AST-validated Neurox sandbox (with neurox_check helpers, Pint, SymPy, "
            "SciPy, NumPy, Matplotlib). Valid SVG/PNG figures saved to cwd are "
            "exported as artifacts. Set export_colab_script=True to generate a "
            "self-contained Colab T4 script."
        ),
    )
    async def neurox_verify_python(
        session_id: str,
        hypothesis_rev: str,
        python_code: str,
        timeout_sec: int | None = None,
        export_colab_script: bool = False,
    ) -> dict[str, Any]:
        """Validate session state, run sandboxed Python verification, and persist the result."""
        try:
            db_inst, sm = _get_runtime()
            sm.validate_can_verify(session_id, hypothesis_rev, VerifierType.PYTHON)
            session = db_inst.get_session(session_id)
            assert session is not None
            preset = get_effort_preset(session.effort_level)
            raw_timeout = (
                preset.default_python_timeout_sec if timeout_sec is None else int(timeout_sec)
            )
            effective_timeout = max(5, min(600, raw_timeout))
            grounding_source_ids = db_inst.list_grounding_source_ids(session_id)
            session_modules = db_inst.list_session_modules(session_id)
            req_offdesign = int((session.pareto_objective or {}).get("require_offdesign_min") or 0)
            result = await asyncio.to_thread(
                run_python_verifier,
                python_code,
                session_id=session_id,
                hypothesis_rev=hypothesis_rev,
                timeout_sec=effective_timeout,
                export_colab_script=export_colab_script,
                artifacts_dir=artifacts_dir,
                grounding_source_ids=grounding_source_ids,
                quantitative_targets=session.quantitative_targets,
                require_offdesign_min=req_offdesign,
                session_modules=session_modules,
            )
            return sm.record_python_result(session_id, hypothesis_rev, result)
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_verify_python",
            )

    @server.tool(
        name="neurox_verify_lean",
        description=(
            "Scan Lean 4 proof code for forbidden cheat tokens (sorry, admit, axiom) "
            "and verify it via local `lake env lean` when Lean 4 is installed. "
            "Gracefully returns LEAN_NOT_INSTALLED with setup instructions if absent."
        ),
    )
    async def neurox_verify_lean(
        session_id: str,
        hypothesis_rev: str,
        lean_code: str,
        timeout_sec: int = 60,
    ) -> dict[str, Any]:
        """Validate session state, run Lean 4 anti-cheat and proof checking, and persist the result."""
        try:
            db_inst, sm = _get_runtime()
            sm.validate_can_verify(session_id, hypothesis_rev, VerifierType.LEAN)
            session = db_inst.get_session(session_id)
            assert session is not None
            preset = get_effort_preset(session.effort_level)
            result = await asyncio.to_thread(
                verify_lean,
                lean_code,
                timeout_sec=timeout_sec,
                workspace_dir=lean_workspace_dir,
                strict=preset.lean_strict,
                session_id=session_id,
                hypothesis_rev=hypothesis_rev,
                artifacts_dir=artifacts_dir,
            )
            return sm.record_lean_result(session_id, hypothesis_rev, result)
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_verify_lean",
            )

    @server.tool(
        name="neurox_get_status",
        description=(
            "Return the complete resumable state of a Neurox session including "
            "effort preset limits, remaining iterations, grounding count, cached "
            "NIST constants, active hypothesis, latest verifier runs, and the "
            "next recommended tool."
        ),
    )
    async def neurox_get_status(session_id: str) -> dict[str, Any]:
        """Fetch current persistent state and errors for resuming a session."""
        try:
            _, sm = _get_runtime()
            return sm.get_status(session_id)
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_get_status",
            )

    @server.tool(
        name="neurox_finalize_report",
        description=(
            "Finalize the session and export the complete JSON audit trace to disk. "
            "Succeeds with VERIFIED when all required verifiers pass, or "
            "UNVERIFIED_GAPS only after the iteration budget is exhausted. "
            "Premature finalization is rejected."
        ),
    )
    async def neurox_finalize_report(
        session_id: str,
        summary_markdown: str,
        anomaly_justifications: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Lock the session, export its trace JSON file, and return the finalized report record."""
        try:
            _, sm = _get_runtime()
            return sm.finalize_report(
                session_id,
                summary_markdown,
                anomaly_justifications=anomaly_justifications,
            ).model_dump(mode="json")
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_finalize_report",
            )

    @server.tool(
        name="neurox_save_module",
        description=(
            "Validate and persist a reusable Python physics/material helper module "
            "under <artifacts_dir>/<session_id>/lib/<module_name>.py so subsequent "
            "neurox_verify_python revisions can import it directly without consuming "
            "an iteration. Rejects reserved names and AST security violations."
        ),
    )
    async def neurox_save_module(
        session_id: str,
        module_name: str,
        python_code: str,
    ) -> dict[str, Any]:
        """Save an AST-validated reusable module for the active session."""
        try:
            _, sm = _get_runtime()
            return sm.save_module(
                session_id,
                module_name,
                python_code,
                artifacts_dir=artifacts_dir,
            )
        except StateTransitionError as exc:
            return exc.error.model_dump(mode="json")
        except ValueError as exc:
            return _invalid_input(
                str(exc),
                session_id=session_id,
                required_next_step="neurox_save_module",
            )

    @server.tool(
        name="neurox_lookup_material",
        description=(
            "Read-only lookup in the curated offline standards database (10 structural/aerospace "
            "alloys with temperature-indexed curves + 6 semiconductor/electronic materials). "
            "Pass name='list' to list all available materials by category."
        ),
    )
    async def neurox_lookup_material(
        name: str,
        T_K: float | None = None,
    ) -> dict[str, Any]:
        """Return material standards data and optional temperature-interpolated properties."""
        return _lookup_standard_material(name, T_K=T_K)

    @server.tool(
        name="neurox_compare_sessions",
        description=(
            "Read-only benchmarking tool comparing two Neurox sessions from SQLite. "
            "Aligns shared numeric metrics, iterations, grounding counts, Lean proof "
            "binding, robustness pass rates, and off-design counts, and exports a "
            "self-contained HTML Benchmark Card."
        ),
    )
    async def neurox_compare_sessions(
        session_id_a: str,
        session_id_b: str,
        label_a: str = "Session A",
        label_b: str = "Session B",
    ) -> dict[str, Any]:
        """Compare two sessions side-by-side and export a portable HTML Benchmark Card."""
        try:
            db_inst, _ = _get_runtime()
            return _compare_sessions_impl(
                db_inst,
                session_id_a,
                session_id_b,
                label_a=label_a,
                label_b=label_b,
            )
        except KeyError as exc:
            return StateErrorResponse(
                error_code="SESSION_NOT_FOUND",
                message=str(exc),
                required_next_step="neurox_init_session",
            ).model_dump(mode="json")

    @server.tool(
        name="neurox_novelty_audit",
        description=(
            "Audit a proposed crystal formula, SMILES string, 2D topology signature, "
            "or governing physical law against OpenAlex, arXiv, Materials Project, and "
            "PubChem to assign a strict Novelty Tier (Tier 0 param opt, Tier 1 novel "
            "combination, Tier 2 uncharacterized de novo discovery). Supports deterministic "
            "offline_mock_hits for offline tests."
        ),
    )
    async def neurox_novelty_audit(
        session_id: str | None = None,
        formula: str | None = None,
        smiles: str | None = None,
        topology_signature: str | None = None,
        law_expression: str | None = None,
        queries: list[str] | None = None,
        e_hull_ev_atom: float | None = None,
        novelty_mechanism: str | None = None,
        offline_mock_hits: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Run prior-art novelty check and optionally attach the tier result to a session."""
        db_inst, sm = _get_runtime()
        res = await _run_novelty_audit(
            formula=formula,
            smiles=smiles,
            topology_signature=topology_signature,
            law_expression=law_expression,
            queries=queries,
            e_hull_ev_atom=e_hull_ev_atom,
            novelty_mechanism=novelty_mechanism,
            offline_mock_hits=offline_mock_hits,
            db=db_inst if offline_mock_hits is None else None,
            transport=transport,
            email=_clean_env("NEUROX_OPENALEX_EMAIL"),
            mp_api_key=_clean_env("MP_API_KEY"),
        )
        if session_id:
            try:
                res["session_attachment"] = sm.record_novelty_audit(session_id, res)
                res["session_id"] = session_id
            except StateTransitionError as exc:
                return exc.error.model_dump(mode="json")
        return res

    @server.tool(
        name="neurox_novelty_audit",
        description=(
            "Audit a proposed crystal formula, SMILES string, 2D topology signature, "
            "or governing physical law against OpenAlex, arXiv, Materials Project, and "
            "PubChem to assign a strict Novelty Tier (Tier 0 param opt, Tier 1 novel "
            "combination, Tier 2 uncharacterized de novo discovery). Supports deterministic "
            "offline_mock_hits for offline tests."
        ),
    )
    async def neurox_novelty_audit(
        session_id: str | None = None,
        formula: str | None = None,
        smiles: str | None = None,
        topology_signature: str | None = None,
        law_expression: str | None = None,
        queries: list[str] | None = None,
        e_hull_ev_atom: float | None = None,
        novelty_mechanism: str | None = None,
        offline_mock_hits: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Run prior-art novelty check and optionally attach the tier result to a session."""
        db_inst, sm = _get_runtime()
        res = await _run_novelty_audit(
            formula=formula,
            smiles=smiles,
            topology_signature=topology_signature,
            law_expression=law_expression,
            queries=queries,
            e_hull_ev_atom=e_hull_ev_atom,
            novelty_mechanism=novelty_mechanism,
            offline_mock_hits=offline_mock_hits,
            db=db_inst if offline_mock_hits is None else None,
            transport=transport,
            email=_clean_env("NEUROX_OPENALEX_EMAIL"),
            mp_api_key=_clean_env("MP_API_KEY"),
        )
        if session_id:
            try:
                res["session_attachment"] = sm.record_novelty_audit(session_id, res)
                res["session_id"] = session_id
            except StateTransitionError as exc:
                return exc.error.model_dump(mode="json")
        return res

    def _build_effort_prompt(
        effort_level: EffortLevel,
        problem: str,
        pareto_focus: str = "",
    ) -> str:
        preset = get_effort_preset(effort_level)
        high_plus = effort_level in {
            EffortLevel.HIGH,
            EffortLevel.EXTRA_HIGH,
            EffortLevel.MAX,
            EffortLevel.ULTRA,
        }
        focus_clean = pareto_focus.strip()
        lines = [
            f"Run a verified Neurox v1.0 engineering workflow at effort_level='{effort_level.value}' "
            f"(max_iterations={preset.max_iterations}, min_grounding_sources={preset.min_grounding_sources}, "
            f"lean_required={preset.lean_required}, lean_strict={preset.lean_strict}, "
            f"max_branches={preset.max_branches if preset.max_branches is not None else 'unrestricted'}).",
            "",
            f"Problem: {problem.strip() or '<describe engineering problem>'}",
        ]
        if focus_clean:
            lines.append(f"Pareto Focus: {focus_clean}")
        lines.extend(
            [
                "",
                "Execute strictly in order:",
                f"1. Call `neurox_init_session` with `effort_level='{effort_level.value}'`, explicit `quantitative_targets`, `physical_constraints`"
                + (
                    ", and `pareto_objective` targeting the requested Pareto focus (set `min_improvement_pct` and `require_offdesign_min >= 2`)."
                    if high_plus
                    else "."
                ),
                f"2. Call `neurox_ground_knowledge` with 2-5 focused queries until at least {preset.min_grounding_sources} unique grounding sources are persisted, and call `neurox_lookup_material` for relevant curated alloys/semiconductors from `standards_db`.",
                "3. Call `neurox_submit_hypothesis` with explicit assumptions, mechanism, and governing equations.",
                "4. Call `neurox_verify_python` using `neurox_check` helpers: Pint units, `check_dimensional_consistency`, `param(..., source_id=...)` / `get_material(...)`, `check_conservation`, `check_monotonicity`, and relevant domain solvers (`verify_fluid_eos`, `cantera_equilibrium`, `verify_molecule`, `verify_control_stability`, `verify_circuit_mna`, `verify_smt_feasible`, `verify_sequence`). Save publication-grade SVG/PNG plots to cwd."
                + (
                    " Include `check_robustness` (LHS P05/P95 + Tornado sensitivities) and at least 2 `check_offdesign` fault/off-design cases. After reaching `BASELINE_PASS`, submit at least one improved optimization branch to unlock `OPTIMIZED_PASS`."
                    if high_plus
                    else ""
                )
                + (
                    f" Active Optimization & Deep Discovery gates: "
                    f"(1) save reusable physics/material helpers (including fast vectorized `batch_eval_fn(X)` evaluators) with `neurox_save_module`, "
                    f"(2) explore >= {preset.min_distinct_branches} distinct branches via `declare_architecture(...)` and globally optimize each with `neurox_check.optimize_pareto(..., budget>={preset.min_opt_evals}, n_seeds={preset.min_opt_seeds}, batch_eval_fn=...)` (no untuned guesses; feeds `global_pareto_frontier` and HV seed CV repeatability"
                    + ("; recommend `budget>=5000` with vectorized `batch_eval_fn`" if effort_level == EffortLevel.ULTRA else "")
                    + "), "
                    f"(3) run vectorized high-sample `check_robustness(..., n_samples>={preset.min_mc_samples}, batch_eval_fn=...)` (P05/P50/P95/P99 + Spearman + Tornado), "
                    f"(4) escalate to Rung >= {preset.min_fidelity_rung} via `declare_fidelity(...)`"
                    + (
                        " with a domain-appropriate high-order / explicit-geometry independent cross-check (e.g., quadratic P2 `scikit-fem` with explicit discrete geometry, adaptive ODE, SPICE transient, full Cantera mechanism, or exact Z3 SMT), reporting `cross_check_order`, `cross_check_dofs`, and verified `cross_check_conservation_err_pct <= 0.1`"
                        if preset.min_fidelity_rung >= 3
                        else ""
                    )
                    + " and survive the server-issued `ADVERSARIAL_CHALLENGE_PENDING` corner via `verify_adversarial(challenge_id, ...)`, and "
                    f"(5) populate >= {preset.min_pareto_points} Pareto points and prove convergence (`delta_hv_pct <= {preset.convergence_tol_pct}%`, plateau, or grounded `declare_physical_bound(...)`)."
                    if preset.min_distinct_branches > 1
                    else ""
                )
                + (" Set `export_colab_script=True` for exhaustive sweeps." if preset.colab_handoff else ""),
                (
                    "5. Call `neurox_verify_lean` to prove the governing feasibility/scaling bounds with zero `sorry`/`admit`/`axiom`, referencing generated `NeuroxMetrics.*` constants"
                    + (" (strict mode requires `NeuroxMetrics.*` binding and zero warnings)." if preset.lean_strict else ".")
                    if preset.lean_required
                    else "5. Optionally call `neurox_verify_lean` for formal checks (recommended on Medium)."
                ),
                "6. Call `neurox_finalize_report` (providing `anomaly_justifications` if any >10x anomaly flags trigger) to emit the verified audit trace and portable HTML Engineering Dossier (`dossier_html_path`).",
            ]
        )
        return "\n".join(lines)

    for _prompt_name, _level, _desc in (
        ("neurox-low", EffortLevel.LOW, "Run Neurox v1.0 verification at Low effort (fast sanity & bounds check)."),
        ("neurox-medium", EffortLevel.MEDIUM, "Run Neurox v1.0 verification at Medium effort (units, SymPy, bounds, plots)."),
        ("neurox-high", EffortLevel.HIGH, "Run Neurox v1.0 verification at High effort (SciPy, robustness, off-design, Pareto, Lean 4)."),
        ("neurox-extra-high", EffortLevel.EXTRA_HIGH, "Run Neurox v1.0 verification at Extra High effort (sensitivity sweeps, Pareto, Lean 4)."),
        ("neurox-max", EffortLevel.MAX, "Run Neurox v1.0 verification at Max effort (strict NeuroxMetrics Lean 4, material audit, Pareto)."),
        ("neurox-ultra", EffortLevel.ULTRA, "Run Neurox v1.0 verification at Ultra effort (exhaustive multi-branch Pareto, Colab handoff, strict Lean 4)."),
    ):
        def _make_effort_prompt_fn(lvl: EffortLevel):
            def _prompt_fn(problem: str, pareto_focus: str = "") -> str:
                return _build_effort_prompt(lvl, problem, pareto_focus)
            return _prompt_fn

        server.prompt(name=_prompt_name, description=_desc)(
            _make_effort_prompt_fn(_level)
        )

    @server.prompt(
        name="neurox-compare",
        description="Benchmark two Neurox sessions side-by-side and generate an HTML Benchmark Card.",
    )
    def neurox_compare_prompt(session_id_a: str, session_id_b: str) -> str:
        """Expand into a direct neurox_compare_sessions benchmark audit instruction."""
        return (
            f"Run a side-by-side Neurox v1.0 benchmark audit comparing session "
            f"`{session_id_a}` (Session A) vs `{session_id_b}` (Session B):\n"
            f"1. Call `neurox_compare_sessions(session_id_a='{session_id_a}', "
            f"session_id_b='{session_id_b}')`.\n"
            "2. Summarize aligned shared numeric metric deltas (`B - A` and `% change`), "
            "iterations used, grounding source counts, Lean `metrics_bound` & `theorem_count`, "
            "robustness pass rates, and off-design check counts.\n"
            "3. Report the exported HTML Benchmark Card path (`comparison_html_path`) "
            "and state which design dominates under the active constraints."
        )

    return server


mcp = create_server()


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neurox-mcp",
        description="Neurox neuro-symbolic scientific discovery & engineering MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport to run (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for streamable-http transport (default: 8000).",
    )
    parser.add_argument(
        "--allow-tunnel",
        action="store_true",
        help=(
            "Disable FastMCP DNS-rebinding Host/Origin rejection for temporary "
            "tunnel endpoints such as *.trycloudflare.com."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the Neurox MCP server over stdio (default) or streamable-http transport."""
    args = _build_cli_parser().parse_args(argv)
    if args.transport == "streamable-http":
        transport_security: Any | None = None
        if args.allow_tunnel and TransportSecuritySettings is not None:
            # mcp.server.transport_security only matches exact hosts or `host:*`,
            # not subdomain wildcards like `*.trycloudflare.com`.
            transport_security = TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            )
            print(
                "WARNING: --allow-tunnel disables DNS-rebinding Host/Origin checks "
                "for this temporary tunnel session.",
                file=sys.stderr,
                flush=True,
            )
        server = create_server(
            host=args.host,
            port=args.port,
            transport_security=transport_security,
        )
        server.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
