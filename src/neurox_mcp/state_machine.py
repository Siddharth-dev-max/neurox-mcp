from __future__ import annotations

import math
from typing import Any, NoReturn
from uuid import uuid4

from neurox_mcp.deep_discovery import (
    build_adversarial_challenge,
    check_numerical_convergence,
    compute_architecture_fingerprint,
    compute_pareto_frontier,
    default_deep_discovery_state,
    infer_pareto_objectives,
    merge_global_pareto_frontier,
    validate_adversarial_response,
)
from neurox_mcp.effort_presets import get_effort_preset, parse_effort_level
from neurox_mcp.verifiers.python_sandbox import save_session_module_file
from neurox_mcp.models import (
    ArtifactInfo,
    EffortLevel,
    EffortPreset,
    FinalizeReportResult,
    FinalReportStatus,
    GroundingBundle,
    HypothesisRecord,
    LeanVerificationResult,
    PythonVerificationResult,
    SessionRecord,
    SessionState,
    StateErrorResponse,
    VerifierStatus,
    VerifierType,
)
from neurox_mcp.reporting.dossier_export import export_html_dossier
from neurox_mcp.storage.db import NeuroxDB
from neurox_mcp.verifiers.engineering_guardrails import (
    audit_metrics_stoichiometry_hint,
)
from neurox_mcp.verifiers.lean_metrics import (
    evaluate_quantitative_targets,
    flatten_numeric_metrics,
)

VALIDATION_SCOPE_LABEL = (
    "Analytical Model & Inequality Proof (Surrogate/Lumped-Parameter)"
)

_VERIFY_ALLOWED_STATES = {
    SessionState.HYPOTHESIZED,
    SessionState.VERIFIED_PARTIAL,
    SessionState.BASELINE_PASS,
    SessionState.OPTIMIZED_PASS,
    SessionState.VERIFIED_PASS,
    SessionState.ITERATING,
}
_SUBMIT_ALLOWED_STATES = {
    SessionState.GROUNDED,
    SessionState.ITERATING,
    SessionState.BASELINE_PASS,
}
_SAVE_MODULE_ALLOWED_STATES = {
    SessionState.GROUNDED,
    SessionState.HYPOTHESIZED,
    SessionState.ITERATING,
    SessionState.BASELINE_PASS,
    SessionState.VERIFIED_PARTIAL,
}
_BUDGET_FINALIZE_STATES = {
    SessionState.HYPOTHESIZED,
    SessionState.VERIFIED_PARTIAL,
    SessionState.BASELINE_PASS,
    SessionState.ITERATING,
}
_FINALIZABLE_VERIFIED_STATES = {
    SessionState.VERIFIED_PASS,
    SessionState.OPTIMIZED_PASS,
}
_PARETO_EFFORT_LEVELS = {
    EffortLevel.HIGH,
    EffortLevel.EXTRA_HIGH,
    EffortLevel.MAX,
    EffortLevel.ULTRA,
    EffortLevel.SCIENTIA,
}
_LEAN_HARD_FAILURE_STATUSES = {
    VerifierStatus.FAIL,
    VerifierStatus.TIMEOUT,
    VerifierStatus.ERROR,
    VerifierStatus.SECURITY_VIOLATION,
    VerifierStatus.CHEAT_DETECTED,
}
_PYTHON_NON_FAILURE_STATUSES = {
    VerifierStatus.PENDING,
    VerifierStatus.PASS,
}


class StateTransitionError(Exception):
    """Structured state-machine guard error returned cleanly over MCP."""

    def __init__(self, error: StateErrorResponse) -> None:
        self.error = error
        super().__init__(error.message)


def _raise_state_error(
    error_code: str,
    message: str,
    *,
    required_next_step: str,
    session_id: str | None = None,
    current_state: SessionState | None = None,
    details: dict[str, Any] | None = None,
) -> NoReturn:
    raise StateTransitionError(
        StateErrorResponse(
            error_code=error_code,
            message=message,
            session_id=session_id,
            current_state=current_state,
            required_next_step=required_next_step,
            details=details or {},
        )
    )


def _effective_status(
    result: PythonVerificationResult | LeanVerificationResult,
) -> VerifierStatus:
    if result.status == VerifierStatus.PASS and not result.passed:
        return VerifierStatus.FAIL
    return result.status


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = item.strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


class NeuroxStateMachine:
    """Server-enforced neuro-symbolic discovery workflow backed by NeuroxDB."""

    def __init__(self, db: NeuroxDB) -> None:
        self.db = db

    def _require_session(self, session_id: str) -> SessionRecord:
        session = self.db.get_session(session_id)
        if session is None:
            _raise_state_error(
                "SESSION_NOT_FOUND",
                f"No session found with session_id={session_id!r}.",
                session_id=session_id,
                required_next_step="neurox_init_session",
            )
        return session

    def _pareto_applies(self, session: SessionRecord, preset: EffortPreset) -> bool:
        return bool(session.pareto_objective) and preset.level in _PARETO_EFFORT_LEVELS

    @staticmethod
    def _evaluate_pareto_improvement(
        baseline_metrics: dict[str, Any],
        new_metrics: dict[str, Any],
        pareto_objective: dict[str, Any],
    ) -> tuple[bool, dict[str, float]]:
        base_map = dict(flatten_numeric_metrics(baseline_metrics))
        new_map = dict(flatten_numeric_metrics(new_metrics))
        min_pct = float(pareto_objective.get("min_improvement_pct", 10.0))
        improvements: dict[str, float] = {}
        improved = False

        for key in pareto_objective.get("minimize") or []:
            k = str(key)
            if k in base_map and k in new_map:
                b, n = base_map[k], new_map[k]
                pct = ((b - n) / max(abs(b), 1e-12)) * 100.0
                improvements[k] = round(pct, 3)
                if pct >= min_pct:
                    improved = True
        for key in pareto_objective.get("maximize") or []:
            k = str(key)
            if k in base_map and k in new_map:
                b, n = base_map[k], new_map[k]
                pct = ((n - b) / max(abs(b), 1e-12)) * 100.0
                improvements[k] = round(pct, 3)
                if pct >= min_pct:
                    improved = True
        return improved, improvements

    def _next_recommended_tool(
        self,
        session: SessionRecord,
        preset: EffortPreset,
        hypothesis: HypothesisRecord | None,
    ) -> str:
        budget_exhausted = session.iteration_count >= preset.max_iterations
        if session.state == SessionState.INIT:
            return "neurox_ground_knowledge"
        if session.state == SessionState.GROUNDED:
            return "neurox_submit_hypothesis"
        if session.state in _FINALIZABLE_VERIFIED_STATES:
            return "neurox_finalize_report"
        if session.state == SessionState.BASELINE_PASS:
            return "neurox_submit_hypothesis"
        if session.state == SessionState.FINALIZED:
            return "none"
        if budget_exhausted and session.state in _BUDGET_FINALIZE_STATES and hypothesis:
            return "neurox_finalize_report"
        if session.state == SessionState.ITERATING:
            return "neurox_submit_hypothesis"
        if session.state == SessionState.HYPOTHESIZED:
            if hypothesis is not None and hypothesis.python_status == VerifierStatus.PASS:
                return "neurox_verify_lean"
            return "neurox_verify_python"
        if session.state == SessionState.VERIFIED_PARTIAL:
            if hypothesis is not None and hypothesis.python_status == VerifierStatus.PASS:
                return "neurox_verify_lean"
            return "neurox_verify_python"
        return "neurox_get_status"

    @staticmethod
    def _extract_python_failures(result_dict: dict[str, Any], status: str) -> list[str]:
        items: list[str] = []
        for failure in result_dict.get("failures") or []:
            items.append(str(failure))
        if result_dict.get("error"):
            items.append(str(result_dict["error"]))
        if not items and status not in {VerifierStatus.PENDING.value, VerifierStatus.PASS.value}:
            items.append(f"Python verifier returned status {status}.")
        return _dedupe_preserve_order(items)

    @staticmethod
    def _extract_lean_failures(result_dict: dict[str, Any], status: str) -> list[str]:
        items: list[str] = []
        for token in result_dict.get("cheat_tokens") or []:
            items.append(f"Cheat token detected: {token}")
        for diag in result_dict.get("diagnostics") or []:
            if isinstance(diag, dict) and diag.get("severity") in {"error", "warning"}:
                line = diag.get("line")
                msg = str(diag.get("message") or "").strip()
                if msg:
                    prefix = f"line {line}: " if line is not None else ""
                    items.append(f"{prefix}{msg}")
        if result_dict.get("error"):
            items.append(str(result_dict["error"]))
        if result_dict.get("install_hint") and status == VerifierStatus.LEAN_NOT_INSTALLED.value:
            items.append(str(result_dict["install_hint"]))
        if not items and status not in {VerifierStatus.PENDING.value, VerifierStatus.PASS.value}:
            items.append(f"Lean verifier returned status {status}.")
        return _dedupe_preserve_order(items)

    def _collect_failing_checks(
        self,
        session_id: str,
        hypothesis: HypothesisRecord | None,
        preset: EffortPreset,
    ) -> list[str]:
        checks: list[str] = []
        if hypothesis is None:
            checks.append("hypothesis: MISSING (no hypothesis submitted)")
            return checks

        if hypothesis.python_status != VerifierStatus.PASS:
            checks.append(f"python: {hypothesis.python_status.value}")
            py_run = self.db.get_latest_verifier_run(
                session_id,
                hypothesis.rev,
                VerifierType.PYTHON,
            )
            if py_run is not None:
                checks.extend(
                    self._extract_python_failures(py_run["result"], py_run["status"])
                )

        include_lean = preset.lean_required or hypothesis.lean_status != VerifierStatus.PENDING
        if include_lean and hypothesis.lean_status != VerifierStatus.PASS:
            if (
                hypothesis.lean_status == VerifierStatus.PENDING
                and preset.lean_required
            ):
                checks.append(
                    f"lean: PENDING (required for effort level '{preset.level.value}')"
                )
            elif (
                hypothesis.lean_status == VerifierStatus.LEAN_NOT_INSTALLED
                and not preset.lean_required
            ):
                pass
            else:
                checks.append(f"lean: {hypothesis.lean_status.value}")
                lean_run = self.db.get_latest_verifier_run(
                    session_id,
                    hypothesis.rev,
                    VerifierType.LEAN,
                )
                if lean_run is not None:
                    checks.extend(
                        self._extract_lean_failures(
                            lean_run["result"],
                            lean_run["status"],
                        )
                    )
        return _dedupe_preserve_order(checks)

    def record_novelty_audit(
        self,
        session_id: str,
        audit_record: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist a neurox_novelty_audit result and track highest achieved novelty tier."""
        session = self._require_session(session_id)
        if session.state == SessionState.FINALIZED:
            _raise_state_error(
                "SESSION_FINALIZED",
                f"Session {session_id} is finalized and cannot accept new novelty audits.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_init_session",
            )
        ds = dict(session.deep_discovery_state or {})
        recs = list(ds.get("novelty_audit_records") or [])
        recs.append(audit_record)
        ds["novelty_audit_records"] = recs
        tier = audit_record.get("novelty_tier")
        if isinstance(tier, int):
            prev = ds.get("achieved_novelty_tier")
            ds["achieved_novelty_tier"] = tier if prev is None else max(int(prev), tier)
        session.deep_discovery_state = ds
        self.db.update_session(session)
        self.db.log_trace_event(
            session_id,
            "NOVELTY_AUDIT_RECORDED",
            from_state=session.state,
            to_state=session.state,
            hypothesis_rev=session.current_hypothesis_rev,
            payload={
                "novelty_tier": tier,
                "novelty_label": audit_record.get("novelty_label"),
                "exact_hits": audit_record.get("exact_hits"),
            },
        )
        return {
            "total_audits": len(recs),
            "achieved_novelty_tier": ds.get("achieved_novelty_tier"),
        }

    def save_module(
        self,
        session_id: str,
        module_name: str,
        python_code: str,
        *,
        artifacts_dir: Any | None = None,
    ) -> dict[str, Any]:
        """Validate, save, and register a reusable Python module for a session."""
        session = self._require_session(session_id)
        if session.state == SessionState.FINALIZED:
            _raise_state_error(
                "SESSION_FINALIZED",
                f"Session {session_id} is finalized and cannot accept new modules.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_init_session",
            )
        if session.state not in _SAVE_MODULE_ALLOWED_STATES:
            _raise_state_error(
                "GROUNDING_REQUIRED",
                f"Cannot save a session module while state is {session.state.value}.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_ground_knowledge",
            )
        existing_names = {
            m["module_name"] for m in self.db.list_session_modules(session_id)
        }
        ok, info = save_session_module_file(
            session_id=session_id,
            module_name=module_name,
            python_code=python_code,
            artifacts_dir=artifacts_dir,
            allowed_imports=existing_names,
        )
        if not ok:
            _raise_state_error(
                str(info.get("error_code") or "INVALID_INPUT"),
                str(info.get("message") or "Failed to save session module."),
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_save_module",
                details={"failures": info.get("failures") or []},
            )
        saved = self.db.save_session_module(
            session_id,
            str(info["module_name"]),
            str(info["path"]),
            str(info["sha256"]),
        )
        self.db.log_trace_event(
            session_id,
            "MODULE_SAVED",
            from_state=session.state,
            to_state=session.state,
            hypothesis_rev=session.current_hypothesis_rev,
            payload={
                "module_name": saved["module_name"],
                "sha256": saved["sha256"],
                "size_bytes": info.get("size_bytes"),
            },
        )
        return {
            "ok": True,
            "session_id": session_id,
            "state": session.state.value,
            "module": saved,
            "saved_modules": [m["module_name"] for m in self.db.list_session_modules(session_id)],
        }

    def _can_finalize(
        self,
        session: SessionRecord,
        preset: EffortPreset,
        hypothesis: HypothesisRecord | None,
    ) -> bool:
        if session.state in _FINALIZABLE_VERIFIED_STATES:
            return True
        if (
            session.iteration_count >= preset.max_iterations
            and session.state in _BUDGET_FINALIZE_STATES
            and hypothesis is not None
        ):
            return True
        return False

    def init_session(
        self,
        goal: str,
        domain: str,
        effort_level: EffortLevel | str,
        quantitative_targets: dict[str, Any] | None = None,
        physical_constraints: list[str] | None = None,
        pareto_objective: dict[str, Any] | None = None,
        deep_discovery: bool | None = None,
        *,
        session_id: str | None = None,
        two_phase_discovery: bool | None = None,
        target_novelty_tier: int | None = None,
        min_trl: int | None = None,
    ) -> SessionRecord:
        goal_clean = goal.strip()
        domain_clean = domain.strip()
        if not goal_clean:
            _raise_state_error(
                "INVALID_INPUT",
                "Session goal must be a non-empty string.",
                required_next_step="neurox_init_session",
            )
        if not domain_clean:
            _raise_state_error(
                "INVALID_INPUT",
                "Session domain must be a non-empty string.",
                required_next_step="neurox_init_session",
            )
        try:
            level = parse_effort_level(effort_level)
        except ValueError as exc:
            _raise_state_error(
                "INVALID_EFFORT_LEVEL",
                str(exc),
                required_next_step="neurox_init_session",
                details={"allowed_effort_levels": [e.value for e in EffortLevel]},
            )

        preset = get_effort_preset(level)
        preset_has_dd = (
            preset.min_distinct_branches > 1
            or preset.min_fidelity_rung > 1
            or preset.adversarial_stress_required
            or preset.min_pareto_points > 0
        )
        dd_enabled = preset_has_dd if deep_discovery is None else bool(deep_discovery)
        two_phase_on = bool(two_phase_discovery) if two_phase_discovery is not None else False
        eff_target_tier = int(target_novelty_tier) if target_novelty_tier is not None else (2 if two_phase_on else 0)
        eff_min_trl: int | None = None
        if min_trl is not None:
            try:
                eff_min_trl = int(min_trl)
            except (TypeError, ValueError):
                _raise_state_error(
                    "INVALID_INPUT",
                    f"min_trl must be an integer between 1 and 9 (got {min_trl!r}).",
                    required_next_step="neurox_init_session",
                )
            if not (1 <= eff_min_trl <= 9):
                _raise_state_error(
                    "INVALID_INPUT",
                    f"min_trl must be between 1 and 9 (got {eff_min_trl}).",
                    required_next_step="neurox_init_session",
                )
        dd_state = default_deep_discovery_state() if dd_enabled else {}
        if eff_min_trl is not None:
            dd_state["min_trl"] = eff_min_trl
        if two_phase_on or eff_target_tier > 0:
            dd_state["two_phase_discovery"] = two_phase_on
            dd_state["discovery_phase"] = "DIVERGENT_EXPLORATION" if two_phase_on else "STANDARD"
            dd_state["target_novelty_tier"] = eff_target_tier
            dd_state["achieved_novelty_tier"] = None
            dd_state["wild_branches"] = {}
            dd_state["baseline_branches"] = []
            dd_state["branch_novelty_map"] = {}
            dd_state["negative_results"] = []
            dd_state["novelty_audit_records"] = []
        sid = session_id or f"nx_{uuid4().hex[:12]}"
        record = SessionRecord(
            session_id=sid,
            goal=goal_clean,
            domain=domain_clean,
            effort_level=level,
            state=SessionState.INIT,
            quantitative_targets=dict(quantitative_targets or {}),
            physical_constraints=list(physical_constraints or []),
            pareto_objective=dict(pareto_objective) if pareto_objective is not None else None,
            deep_discovery=dd_enabled,
            deep_discovery_state=dd_state,
            two_phase_discovery=two_phase_on,
            discovery_phase="DIVERGENT_EXPLORATION" if two_phase_on else "STANDARD",
            target_novelty_tier=eff_target_tier,
            min_trl=eff_min_trl,
        )
        created = self.db.create_session(record)
        self.db.log_trace_event(
            created.session_id,
            "SESSION_INITIALIZED",
            to_state=SessionState.INIT,
            payload={
                "goal": created.goal,
                "domain": created.domain,
                "effort_level": level.value,
                "max_iterations": preset.max_iterations,
                "min_grounding_sources": preset.min_grounding_sources,
                "lean_required": preset.lean_required,
                "max_branches": preset.max_branches,
            },
        )
        return created

    def record_grounding(
        self,
        session_id: str,
        bundle: GroundingBundle,
    ) -> dict[str, Any]:
        session = self._require_session(session_id)
        if session.state == SessionState.FINALIZED:
            _raise_state_error(
                "SESSION_FINALIZED",
                f"Session {session_id} is already finalized and cannot accept new grounding.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_init_session",
            )

        query_count = len(bundle.queries)
        if query_count < 2 or query_count > 5:
            _raise_state_error(
                "INVALID_QUERY_COUNT",
                f"Grounding requires between 2 and 5 queries (received {query_count}).",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_ground_knowledge",
                details={
                    "query_count": query_count,
                    "min_queries": 2,
                    "max_queries": 5,
                },
            )
        if any(not str(q).strip() for q in bundle.queries):
            _raise_state_error(
                "INVALID_INPUT",
                "Grounding queries must all be non-empty strings.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_ground_knowledge",
            )

        preset = get_effort_preset(session.effort_level)
        new_sources = self.db.save_grounding_sources(session_id, bundle.sources)
        saved_constants = self.db.save_constants(session_id, bundle.constants)
        total_sources = self.db.count_grounding_sources(session_id)
        total_constants = len(self.db.get_constants(session_id))

        self.db.log_trace_event(
            session_id,
            "GROUNDING_RECORDED",
            from_state=session.state,
            to_state=session.state,
            hypothesis_rev=session.current_hypothesis_rev,
            payload={
                "queries": bundle.queries,
                "material_formulas": bundle.material_formulas,
                "new_sources_added": new_sources,
                "total_sources": total_sources,
                "sources_required": preset.min_grounding_sources,
                "constants_saved": saved_constants,
                "cached_hits": bundle.cached_hits,
                "connector_errors": bundle.connector_errors,
            },
        )

        if session.state == SessionState.INIT:
            if total_sources < preset.min_grounding_sources:
                _raise_state_error(
                    "INSUFFICIENT_GROUNDING",
                    (
                        f"Collected {total_sources} unique grounding source(s), but "
                        f"effort level '{preset.level.value}' requires at least "
                        f"{preset.min_grounding_sources}. Call neurox_ground_knowledge "
                        f"again with additional queries to accumulate the remaining "
                        f"{preset.min_grounding_sources - total_sources} source(s)."
                    ),
                    session_id=session_id,
                    current_state=SessionState.INIT,
                    required_next_step="neurox_ground_knowledge",
                    details={
                        "sources_found": total_sources,
                        "sources_required": preset.min_grounding_sources,
                        "new_sources_added": new_sources,
                        "remaining_needed": preset.min_grounding_sources - total_sources,
                        "constants_count": total_constants,
                        "cached_hits": bundle.cached_hits,
                        "connector_errors": bundle.connector_errors,
                    },
                )
            prev_state = session.state
            session.state = SessionState.GROUNDED
            session = self.db.update_session(session)
            self.db.log_trace_event(
                session_id,
                "STATE_TRANSITION",
                from_state=prev_state,
                to_state=SessionState.GROUNDED,
                payload={
                    "sources_found": total_sources,
                    "sources_required": preset.min_grounding_sources,
                },
            )

        current_hyp = (
            self.db.get_hypothesis(session_id, session.current_hypothesis_rev)
            if session.current_hypothesis_rev
            else None
        )
        return {
            "ok": True,
            "session_id": session_id,
            "state": session.state.value,
            "effort_level": preset.level.value,
            "queries": list(bundle.queries),
            "new_sources_added": new_sources,
            "sources_found": total_sources,
            "sources_required": preset.min_grounding_sources,
            "constants_saved": saved_constants,
            "constants_count": total_constants,
            "cached_hits": bundle.cached_hits,
            "connector_errors": dict(bundle.connector_errors),
            "next_recommended_tool": self._next_recommended_tool(
                session, preset, current_hyp
            ),
        }

    def submit_hypothesis(
        self,
        session_id: str,
        title: str,
        mechanism: str,
        assumptions: list[str] | None = None,
        governing_equations: list[str] | None = None,
        branch_id: str = "main",
        novelty_mechanism: str | None = None,
    ) -> HypothesisRecord:
        session = self._require_session(session_id)
        preset = get_effort_preset(session.effort_level)

        tp_phase_a = (
            bool((session.deep_discovery_state or {}).get("two_phase_discovery"))
            and str((session.deep_discovery_state or {}).get("discovery_phase") or "") == "DIVERGENT_EXPLORATION"
        )
        allowed_submit = (
            _SUBMIT_ALLOWED_STATES | {SessionState.VERIFIED_PARTIAL}
            if tp_phase_a
            else _SUBMIT_ALLOWED_STATES
        )
        if session.state not in allowed_submit:
            if session.state == SessionState.INIT:
                _raise_state_error(
                    "GROUNDING_REQUIRED",
                    "Cannot submit a hypothesis before meeting minimum grounding requirements.",
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_ground_knowledge",
                    details={
                        "sources_found": self.db.count_grounding_sources(session_id),
                        "sources_required": preset.min_grounding_sources,
                    },
                )
            if session.state == SessionState.FINALIZED:
                _raise_state_error(
                    "SESSION_FINALIZED",
                    f"Session {session_id} is already finalized.",
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_init_session",
                )
            current_hyp = (
                self.db.get_hypothesis(session_id, session.current_hypothesis_rev)
                if session.current_hypothesis_rev
                else None
            )
            _raise_state_error(
                "HYPOTHESIS_ACTIVE",
                (
                    f"Cannot submit a new hypothesis while state is {session.state.value} "
                    f"(active revision: {session.current_hypothesis_rev}). "
                    f"Verify or finalize the active hypothesis first."
                ),
                session_id=session_id,
                current_state=session.state,
                required_next_step=self._next_recommended_tool(
                    session, preset, current_hyp
                ),
                details={"current_hypothesis_rev": session.current_hypothesis_rev},
            )

        if session.iteration_count >= preset.max_iterations:
            _raise_state_error(
                "BUDGET_EXHAUSTED",
                (
                    f"Iteration budget exhausted ({session.iteration_count}/"
                    f"{preset.max_iterations}) for effort level '{preset.level.value}'. "
                    f"Call neurox_finalize_report to emit an UNVERIFIED_GAPS report."
                ),
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_finalize_report",
                details={
                    "iterations_used": session.iteration_count,
                    "max_iterations": preset.max_iterations,
                },
            )

        title_clean = title.strip()
        mechanism_clean = mechanism.strip()
        if not title_clean or not mechanism_clean:
            _raise_state_error(
                "INVALID_INPUT",
                "Hypothesis title and mechanism must be non-empty strings.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_submit_hypothesis",
            )

        normalized_branch = (branch_id or "main").strip() or "main"
        existing = self.db.list_hypotheses(session_id)
        distinct_branches = {h.branch_id for h in existing}
        if (
            preset.max_branches is not None
            and normalized_branch not in distinct_branches
            and len(distinct_branches) >= preset.max_branches
        ):
            _raise_state_error(
                "BRANCH_LIMIT_EXCEEDED",
                (
                    f"Branch '{normalized_branch}' exceeds max_branches="
                    f"{preset.max_branches} for effort level '{preset.level.value}'. "
                    f"Existing branches: {sorted(distinct_branches)}."
                ),
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_submit_hypothesis",
                details={
                    "branch_id": normalized_branch,
                    "existing_branches": sorted(distinct_branches),
                    "max_branches": preset.max_branches,
                },
            )

        valid_novelty_mechs = {
            "de_novo_material",
            "blank_slate_topology",
            "symbolic_law",
            "cross_domain_physics",
            "baseline",
        }
        norm_nov_mech = str(novelty_mechanism).strip().lower() if novelty_mechanism else None
        if norm_nov_mech is not None and norm_nov_mech not in valid_novelty_mechs:
            _raise_state_error(
                "INVALID_INPUT",
                (
                    f"Invalid novelty_mechanism {novelty_mechanism!r}. Expected one of: "
                    + ", ".join(sorted(valid_novelty_mechs))
                ),
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_submit_hypothesis",
            )
        curr_phase = str((session.deep_discovery_state or {}).get("discovery_phase") or "STANDARD")
        if norm_nov_mech:
            ds = dict(session.deep_discovery_state or {})
            bmap = dict(ds.get("branch_novelty_map") or {})
            bmap[normalized_branch] = norm_nov_mech
            ds["branch_novelty_map"] = bmap
            session.deep_discovery_state = ds
            session = self.db.update_session(session)

        rev = f"rev_{session.iteration_count + 1}"
        hypothesis = HypothesisRecord(
            session_id=session_id,
            rev=rev,
            branch_id=normalized_branch,
            title=title_clean,
            mechanism=mechanism_clean,
            assumptions=list(assumptions or []),
            governing_equations=list(governing_equations or []),
            python_status=VerifierStatus.PENDING,
            lean_status=VerifierStatus.PENDING,
            novelty_mechanism=norm_nov_mech,
            discovery_phase=curr_phase,
        )
        saved = self.db.save_hypothesis(hypothesis)

        prev_state = session.state
        session.iteration_count += 1
        session.current_hypothesis_rev = rev
        session.state = SessionState.HYPOTHESIZED
        session = self.db.update_session(session)

        self.db.log_trace_event(
            session_id,
            "HYPOTHESIS_SUBMITTED",
            from_state=prev_state,
            to_state=SessionState.HYPOTHESIZED,
            hypothesis_rev=rev,
            payload={
                "branch_id": normalized_branch,
                "title": title_clean,
                "iteration_count": session.iteration_count,
                "max_iterations": preset.max_iterations,
            },
        )
        return saved

    def validate_can_verify(
        self,
        session_id: str,
        hypothesis_rev: str,
        verifier_type: VerifierType,
    ) -> HypothesisRecord:
        session = self._require_session(session_id)
        if session.state not in _VERIFY_ALLOWED_STATES:
            if session.state == SessionState.INIT:
                _raise_state_error(
                    "GROUNDING_REQUIRED",
                    f"Cannot run {verifier_type.value} verification before grounding.",
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_ground_knowledge",
                )
            if session.state == SessionState.GROUNDED:
                _raise_state_error(
                    "HYPOTHESIS_REQUIRED",
                    f"Cannot run {verifier_type.value} verification before submitting a hypothesis.",
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_submit_hypothesis",
                )
            _raise_state_error(
                "SESSION_FINALIZED",
                f"Session {session_id} is finalized and cannot run further verifications.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_init_session",
            )

        if hypothesis_rev != session.current_hypothesis_rev:
            _raise_state_error(
                "STALE_OR_UNKNOWN_HYPOTHESIS",
                (
                    f"Hypothesis revision {hypothesis_rev!r} does not match the active "
                    f"revision {session.current_hypothesis_rev!r}."
                ),
                session_id=session_id,
                current_state=session.state,
                required_next_step=(
                    "neurox_verify_python"
                    if verifier_type == VerifierType.PYTHON
                    else "neurox_verify_lean"
                ),
                details={
                    "requested_rev": hypothesis_rev,
                    "current_hypothesis_rev": session.current_hypothesis_rev,
                    "verifier_type": verifier_type.value,
                },
            )

        hypothesis = self.db.get_hypothesis(session_id, hypothesis_rev)
        if hypothesis is None:
            _raise_state_error(
                "HYPOTHESIS_NOT_FOUND",
                f"Hypothesis {hypothesis_rev!r} was not found for session {session_id}.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_submit_hypothesis",
            )
        return hypothesis

    def log_iteration(
        self,
        session_id: str,
        hypothesis_rev: str,
        reason: str,
        failures: list[str],
    ) -> None:
        session = self._require_session(session_id)
        prev_state = session.state
        if session.state != SessionState.ITERATING:
            session.state = SessionState.ITERATING
            self.db.update_session(session)
        self.db.log_trace_event(
            session_id,
            "ITERATION_LOGGED",
            from_state=prev_state,
            to_state=SessionState.ITERATING,
            hypothesis_rev=hypothesis_rev,
            payload={
                "reason": reason,
                "failures": list(failures),
            },
        )

    @staticmethod
    def _evaluate_deep_discovery_gates(
        session: SessionRecord,
        preset: EffortPreset,
        branch_id: str,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        """Evaluate Deep Discovery gates; returns ``(error_code, message, details)``."""
        if not session.deep_discovery:
            return None, None, {}
        dd = session.deep_discovery_state or default_deep_discovery_state()
        branches = dd.get("evaluated_branches") or {}
        if preset.min_distinct_branches > 1 and len(branches) < preset.min_distinct_branches:
            rem = preset.min_distinct_branches - len(branches)
            return (
                "MIN_BRANCHES_NOT_MET",
                (
                    f"Deep Discovery requires at least {preset.min_distinct_branches} distinct "
                    f"evaluated branches (currently {len(branches)}; {rem} remaining)."
                ),
                {
                    "branches_evaluated": sorted(branches.keys()),
                    "min_distinct_branches": preset.min_distinct_branches,
                    "remaining_branches": rem,
                },
            )

        branch_entry = branches.get(branch_id) or {}
        branch_rung = int(branch_entry.get("fidelity_rung") or 0)
        if preset.min_fidelity_rung > 1 and branch_rung < preset.min_fidelity_rung:
            return (
                "FIDELITY_RUNG_REQUIRED",
                (
                    f"Deep Discovery requires physics fidelity rung >= {preset.min_fidelity_rung} "
                    f"on the winning branch '{branch_id}' (currently rung {branch_rung})."
                ),
                {
                    "branch_id": branch_id,
                    "current_rung": branch_rung,
                    "min_fidelity_rung": preset.min_fidelity_rung,
                },
            )

        if preset.min_fidelity_rung >= 3:
            branch_fid = branch_entry.get("fidelity") or {}
            cons_err = branch_fid.get("cross_check_conservation_err_pct")
            cons_bad = cons_err is None
            cons_val: float | None = None
            if not cons_bad:
                try:
                    cons_val = float(cons_err)
                except (TypeError, ValueError):
                    cons_bad = True
                else:
                    if not math.isfinite(cons_val) or cons_val < 0.0 or cons_val > 0.1:
                        cons_bad = True
            if cons_bad:
                return (
                    "CROSS_CHECK_CONSERVATION_FAILED",
                    (
                        f"Rung-3 Deep Discovery on branch '{branch_id}' requires "
                        f"0 <= cross_check_conservation_err_pct <= 0.1% "
                        f"(got {cons_err!r})."
                    ),
                    {
                        "branch_id": branch_id,
                        "cross_check_conservation_err_pct": cons_err,
                        "max_allowed_pct": 0.1,
                    },
                )

        if preset.min_opt_evals > 0:
            opt_evals_map = dd.get("branch_opt_evals") or {}
            under_opt = [
                b for b in sorted(branches.keys())
                if int(opt_evals_map.get(b) or 0) < preset.min_opt_evals
            ]
            if under_opt:
                return (
                    "GLOBAL_OPTIMIZATION_REQUIRED",
                    (
                        f"Active Optimization requires neurox_check.optimize_pareto() with "
                        f"total_evaluations >= {preset.min_opt_evals} on each explored branch "
                        f"(missing/under-evaluated: {', '.join(under_opt)})."
                    ),
                    {
                        "min_opt_evals": preset.min_opt_evals,
                        "branch_opt_evals": opt_evals_map,
                        "under_optimized_branches": under_opt,
                    },
                )

        if preset.min_opt_seeds > 1:
            opt_seeds_map = dd.get("branch_opt_seeds") or {}
            under_seeded = [
                b for b in sorted(branches.keys())
                if int(opt_seeds_map.get(b) or 0) < preset.min_opt_seeds
            ]
            if under_seeded:
                return (
                    "MULTI_SEED_OPT_REQUIRED",
                    (
                        f"Active Optimization requires neurox_check.optimize_pareto(..., "
                        f"n_seeds>={preset.min_opt_seeds}) on each explored branch "
                        f"(under-seeded: {', '.join(under_seeded)})."
                    ),
                    {
                        "min_opt_seeds": preset.min_opt_seeds,
                        "branch_opt_seeds": opt_seeds_map,
                        "under_seeded_branches": under_seeded,
                    },
                )

        if preset.min_mc_samples > 0:
            max_mc = int(dd.get("max_mc_samples") or 0)
            if max_mc < preset.min_mc_samples:
                return (
                    "INSUFFICIENT_UQ_SAMPLES",
                    (
                        f"Deep Discovery requires check_robustness() with n_samples >= "
                        f"{preset.min_mc_samples} (currently {max_mc})."
                    ),
                    {
                        "min_mc_samples": preset.min_mc_samples,
                        "max_mc_samples": max_mc,
                    },
                )

        if preset.adversarial_stress_required:
            adv_status = str(dd.get("adversarial_status") or "NONE")
            if adv_status == "PENDING":
                return (
                    "ADVERSARIAL_CHALLENGE_PENDING",
                    "Server-generated adversarial corner challenge is pending verification.",
                    {"adversarial_challenge": dd.get("adversarial_challenge")},
                )
            if adv_status == "FAILED":
                return (
                    "ADVERSARIAL_CHALLENGE_FAILED",
                    "Adversarial corner challenge failed; redesign and re-verify.",
                    {"adversarial_challenge": dd.get("adversarial_challenge")},
                )
            if adv_status != "PASSED":
                return (
                    "ROBUSTNESS_REQUIRED_FOR_ADVERSARIAL",
                    (
                        "Deep Discovery requires check_robustness() (with Tornado sensitivities) "
                        "on a passing Rung 2+ revision to issue the server adversarial challenge."
                    ),
                    {"adversarial_status": adv_status},
                )

        pareto_cands = dd.get("pareto_candidates") or []
        if preset.min_pareto_points > 0 and len(pareto_cands) < preset.min_pareto_points:
            return (
                "PARETO_FRONT_INCOMPLETE",
                (
                    f"Deep Discovery requires at least {preset.min_pareto_points} distinct "
                    f"verified candidate points on the Pareto frontier (currently {len(pareto_cands)})."
                ),
                {
                    "pareto_points": len(pareto_cands),
                    "min_pareto_points": preset.min_pareto_points,
                },
            )

        if preset.convergence_tol_pct > 0.0 and not bool(dd.get("converged")):
            return (
                "CONVERGENCE_NOT_REACHED",
                (
                    f"Winning branch '{branch_id}' has not demonstrated convergence "
                    f"(marginal improvement <= {preset.convergence_tol_pct}% between consecutive "
                    f"revisions, or grounded neurox_check.declare_physical_bound(...))."
                ),
                {
                    "convergence_tol_pct": preset.convergence_tol_pct,
                    "convergence_details": dd.get("convergence_details") or {},
                },
            )

        if preset.require_novelty_gap or preset.require_scientia_discovery:
            sci_records = [
                r for r in (dd.get("scientia_records") or []) if isinstance(r, dict)
            ]
            has_gap = any(r.get("event_type") == "SCIENTIA_NOVELTY_GAP" for r in sci_records)
            has_discovery = any(
                r.get("event_type")
                in {
                    "SCIENTIA_DISCOVERED_LAW",
                    "SCIENTIA_DISCOVERED_PDE",
                    "SCIENTIA_OPTIMAL_EXPERIMENT",
                    "SCIENTIA_CONJECTURE",
                }
                for r in sci_records
            )
            if preset.require_novelty_gap and not has_gap:
                return (
                    "NOVELTY_GAP_REQUIRED",
                    (
                        "Scientia effort preset requires at least one grounded novelty gap "
                        "logged via neurox_check.declare_novelty_gap(...)."
                    ),
                    {"scientia_records_count": len(sci_records)},
                )
            if preset.require_scientia_discovery and not has_discovery:
                return (
                    "SCIENTIA_DISCOVERY_REQUIRED",
                    (
                        "Scientia effort preset requires at least one discovery artifact "
                        "(discover_law, design_experiment, or test_conjecture) before finalization."
                    ),
                    {"scientia_records_count": len(sci_records)},
                )

        return None, None, {}

    def _recompute_state_after_verification(
        self,
        session: SessionRecord,
        hypothesis: HypothesisRecord,
        preset: EffortPreset,
        *,
        trigger_verifier: VerifierType,
        trigger_status: VerifierStatus,
        trigger_failures: list[str],
        deep_discovery_gate_code: str | None = None,
    ) -> SessionRecord:
        py_status = hypothesis.python_status
        lean_status = hypothesis.lean_status

        py_failed = py_status not in _PYTHON_NON_FAILURE_STATUSES
        lean_failed = lean_status in _LEAN_HARD_FAILURE_STATUSES

        if py_failed or lean_failed:
            reasons: list[str] = []
            failures: list[str] = []
            if trigger_verifier == VerifierType.PYTHON and py_failed:
                reasons.append(f"python verification returned {py_status.value}")
                failures.extend(trigger_failures)
            elif py_failed:
                reasons.append(f"python status is {py_status.value}")
                py_run = self.db.get_latest_verifier_run(
                    session.session_id,
                    hypothesis.rev,
                    VerifierType.PYTHON,
                )
                if py_run is not None:
                    failures.extend(
                        self._extract_python_failures(py_run["result"], py_run["status"])
                    )
            if trigger_verifier == VerifierType.LEAN and lean_failed:
                reasons.append(f"lean verification returned {lean_status.value}")
                failures.extend(trigger_failures)
            elif lean_failed:
                reasons.append(f"lean status is {lean_status.value}")
                lean_run = self.db.get_latest_verifier_run(
                    session.session_id,
                    hypothesis.rev,
                    VerifierType.LEAN,
                )
                if lean_run is not None:
                    failures.extend(
                        self._extract_lean_failures(
                            lean_run["result"],
                            lean_run["status"],
                        )
                    )
            self.log_iteration(
                session.session_id,
                hypothesis.rev,
                "; ".join(reasons) or f"{trigger_verifier.value} returned {trigger_status.value}",
                _dedupe_preserve_order(failures),
            )
            refreshed = self.db.get_session(session.session_id)
            assert refreshed is not None
            return refreshed

        if py_status == VerifierStatus.PASS:
            if session.deep_discovery:
                gate_code = deep_discovery_gate_code
                if gate_code is None:
                    gate_code, _msg, _det = self._evaluate_deep_discovery_gates(
                        session, preset, hypothesis.branch_id
                    )
                if gate_code == "ADVERSARIAL_CHALLENGE_PENDING":
                    target_state = SessionState.ITERATING
                elif gate_code is not None:
                    target_state = SessionState.BASELINE_PASS
                elif self._pareto_applies(session, preset):
                    if preset.lean_required:
                        target_state = (
                            SessionState.OPTIMIZED_PASS
                            if lean_status == VerifierStatus.PASS
                            else SessionState.VERIFIED_PARTIAL
                        )
                    else:
                        target_state = SessionState.OPTIMIZED_PASS
                elif preset.lean_required:
                    target_state = (
                        SessionState.VERIFIED_PASS
                        if lean_status == VerifierStatus.PASS
                        else SessionState.VERIFIED_PARTIAL
                    )
                else:
                    target_state = SessionState.VERIFIED_PASS
            elif self._pareto_applies(session, preset):
                latest_py_run = self.db.get_latest_verifier_run(
                    session.session_id,
                    hypothesis.rev,
                    VerifierType.PYTHON,
                )
                latest_py_metrics = (
                    (latest_py_run or {}).get("result", {}).get("metrics") or {}
                )
                if session.baseline_rev is None:
                    session.baseline_rev = hypothesis.rev
                    session.baseline_metrics = dict(latest_py_metrics)
                    session = self.db.update_session(session)
                    target_state = SessionState.BASELINE_PASS
                elif hypothesis.rev == session.baseline_rev:
                    target_state = SessionState.BASELINE_PASS
                else:
                    improved, _improvements = self._evaluate_pareto_improvement(
                        session.baseline_metrics,
                        latest_py_metrics,
                        session.pareto_objective or {},
                    )
                    if improved:
                        if preset.lean_required:
                            target_state = (
                                SessionState.OPTIMIZED_PASS
                                if lean_status == VerifierStatus.PASS
                                else SessionState.VERIFIED_PARTIAL
                            )
                        else:
                            target_state = SessionState.OPTIMIZED_PASS
                    else:
                        target_state = SessionState.BASELINE_PASS
            elif preset.lean_required:
                target_state = (
                    SessionState.VERIFIED_PASS
                    if lean_status == VerifierStatus.PASS
                    else SessionState.VERIFIED_PARTIAL
                )
            else:
                target_state = SessionState.VERIFIED_PASS
        elif lean_status == VerifierStatus.PASS:
            target_state = SessionState.VERIFIED_PARTIAL
        else:
            target_state = SessionState.HYPOTHESIZED

        if target_state != session.state:
            prev_state = session.state
            session.state = target_state
            session = self.db.update_session(session)
            self.db.log_trace_event(
                session.session_id,
                "STATE_TRANSITION",
                from_state=prev_state,
                to_state=target_state,
                hypothesis_rev=hypothesis.rev,
                payload={
                    "trigger_verifier": trigger_verifier.value,
                    "trigger_status": trigger_status.value,
                    "python_status": py_status.value,
                    "lean_status": lean_status.value,
                    "lean_required": preset.lean_required,
                },
            )
        return session

    def record_python_result(
        self,
        session_id: str,
        hypothesis_rev: str,
        result: PythonVerificationResult,
    ) -> dict[str, Any]:
        self.validate_can_verify(session_id, hypothesis_rev, VerifierType.PYTHON)
        session = self._require_session(session_id)
        preset = get_effort_preset(session.effort_level)

        # Defense-in-depth: also enforce quantitative_targets if called directly.
        target_violations, computed_anomalies = evaluate_quantitative_targets(
            result.metrics,
            session.quantitative_targets,
        )
        effective_result = result.model_copy(deep=True)
        if computed_anomalies:
            seen_anoms = {
                (str(a.get("metric", "")), str(a.get("target_key", "")))
                for a in effective_result.anomaly_flags
            }
            for anom in computed_anomalies:
                pair = (str(anom.get("metric", "")), str(anom.get("target_key", "")))
                if pair not in seen_anoms:
                    seen_anoms.add(pair)
                    effective_result.anomaly_flags.append(anom)
        if target_violations:
            merged_failures = _dedupe_preserve_order(
                list(effective_result.failures) + target_violations
            )
            effective_result.status = VerifierStatus.FAIL
            effective_result.passed = False
            effective_result.error_code = "SERVER_TARGET_VIOLATION"
            effective_result.failures = merged_failures
            effective_result.error = target_violations[0]
            effective_result.lean_metrics_path = None
            effective_result.lean_metric_names = []

        # Defense-in-depth: also enforce require_offdesign_min on direct calls.
        req_offdesign = int((session.pareto_objective or {}).get("require_offdesign_min") or 0)
        if req_offdesign > 0 and effective_result.passed:
            passed_cases = {
                str(entry.get("case_name") or "").strip()
                for entry in effective_result.offdesign_checks
                if isinstance(entry, dict)
                and entry.get("passed") is True
                and str(entry.get("case_name") or "").strip()
            }
            if len(passed_cases) < req_offdesign:
                off_msg = (
                    f"OFFDESIGN_CHECKS_REQUIRED: passed {len(passed_cases)} distinct "
                    f"off-design/fault case(s), but require_offdesign_min={req_offdesign}."
                )
                effective_result.status = VerifierStatus.FAIL
                effective_result.passed = False
                effective_result.error_code = "OFFDESIGN_CHECKS_REQUIRED"
                effective_result.failures = _dedupe_preserve_order(
                    list(effective_result.failures) + [off_msg]
                )
                effective_result.error = off_msg
                effective_result.lean_metrics_path = None
                effective_result.lean_metric_names = []

        # Defense-in-depth: validate declared Rung-3 conservation closure <= 0.1%.
        if effective_result.passed and isinstance(effective_result.fidelity, dict):
            raw_cons = effective_result.fidelity.get("cross_check_conservation_err_pct")
            if raw_cons is not None:
                try:
                    cons_f = float(raw_cons)
                except (TypeError, ValueError):
                    cons_f = float("inf")
                if not math.isfinite(cons_f) or cons_f < 0.0 or cons_f > 0.1:
                    cons_msg = (
                        "CROSS_CHECK_CONSERVATION_FAILED: cross-check requires "
                        f"0 <= cross_check_conservation_err_pct <= 0.1 (got {raw_cons!r})."
                    )
                    effective_result.status = VerifierStatus.FAIL
                    effective_result.passed = False
                    effective_result.error_code = "CROSS_CHECK_CONSERVATION_FAILED"
                    effective_result.failures = _dedupe_preserve_order(
                        list(effective_result.failures) + [cons_msg]
                    )
                    effective_result.error = cons_msg
                    effective_result.lean_metrics_path = None
                    effective_result.lean_metric_names = []

        # Defense-in-depth: stoichiometry, drivetrain loss budget, and subsystem envelope guardrails.
        eng_failures: list[str] = []
        eng_code: str | None = None
        for hint in audit_metrics_stoichiometry_hint(effective_result.metrics):
            eng_failures.append(hint)
            if eng_code is None:
                eng_code = "STOICHIOMETRY_MASS_CONFLATION"
        for b_chk in effective_result.bom_checks:
            if isinstance(b_chk, dict) and b_chk.get("passed") is False:
                b_fails = [str(x) for x in (b_chk.get("failures") or []) if str(x).strip()]
                eng_failures.extend(b_fails or ["STOICHIOMETRY_MISMATCH: BOM stoichiometry check failed."])
                if eng_code is None:
                    eng_code = str(b_chk.get("error_code") or "STOICHIOMETRY_MISMATCH")
        for l_chk in effective_result.loss_budget_checks:
            if isinstance(l_chk, dict) and l_chk.get("passed") is False:
                l_fails = [str(x) for x in (l_chk.get("failures") or []) if str(x).strip()]
                eng_failures.extend(l_fails or ["LOSS_BUDGET_VIOLATION: Drivetrain loss budget failed."])
                if eng_code is None:
                    eng_code = str(l_chk.get("error_code") or "LOSS_BUDGET_VIOLATION")
        for e_chk in effective_result.envelope_checks:
            if isinstance(e_chk, dict) and e_chk.get("passed") is False:
                e_fails = [str(x) for x in (e_chk.get("failures") or []) if str(x).strip()]
                eng_failures.extend(e_fails or ["UNVERIFIED_SUBSYSTEM_ENVELOPE: Subsystem envelope check failed."])
                if eng_code is None:
                    eng_code = str(e_chk.get("error_code") or "UNVERIFIED_SUBSYSTEM_ENVELOPE")
        if eng_failures and effective_result.passed:
            effective_result.status = VerifierStatus.FAIL
            effective_result.passed = False
            effective_result.error_code = eng_code or "ENGINEERING_GUARDRAIL_FAILED"
            effective_result.failures = _dedupe_preserve_order(
                list(effective_result.failures) + eng_failures
            )
            effective_result.error = eng_failures[0]
            effective_result.lean_metrics_path = None
            effective_result.lean_metric_names = []
        elif eng_code and effective_result.error_code is None:
            effective_result.error_code = eng_code

        eff_status = _effective_status(effective_result)
        current_hyp = self.db.get_hypothesis(session_id, hypothesis_rev)
        assert current_hyp is not None

        dd_gate_code: str | None = None
        dd_gate_msg: str | None = None
        dd_gate_details: dict[str, Any] = {}
        issued_challenge: dict[str, Any] | None = None

        if session.deep_discovery and eff_status == VerifierStatus.PASS:
            dd = session.deep_discovery_state or default_deep_discovery_state()
            dd.setdefault("evaluated_branches", {})
            dd.setdefault("branch_fingerprints", {})
            dd.setdefault("branch_history", {})
            dd.setdefault("pareto_candidates", [])
            dd.setdefault("pareto_frontier", [])
            dd.setdefault("physical_bounds", [])

            branch_id = current_hyp.branch_id
            fp = compute_architecture_fingerprint(
                effective_result.architecture,
                effective_result.provenance,
                effective_result.metrics,
            )

            # Upgrade 2: reject duplicate-parameter clones on a different branch_id.
            existing_owner = dd["branch_fingerprints"].get(fp)
            if (
                preset.min_distinct_branches > 1
                and branch_id not in dd["evaluated_branches"]
                and existing_owner is not None
                and existing_owner != branch_id
            ):
                dup_msg = (
                    f"DUPLICATE_BRANCH_DESIGN: branch '{branch_id}' has the exact same "
                    f"architecture/parameter fingerprint ({fp}) as existing branch '{existing_owner}'."
                )
                effective_result.status = VerifierStatus.FAIL
                effective_result.passed = False
                effective_result.error_code = "DUPLICATE_BRANCH_DESIGN"
                effective_result.failures = _dedupe_preserve_order(
                    list(effective_result.failures) + [dup_msg]
                )
                effective_result.error = dup_msg
                effective_result.lean_metrics_path = None
                effective_result.lean_metric_names = []
                eff_status = VerifierStatus.FAIL
            else:
                # Upgrade 4: check active adversarial challenge response if submitted.
                if (
                    preset.adversarial_stress_required
                    and dd.get("adversarial_status") in {"PENDING", "FAILED"}
                    and dd.get("adversarial_challenge") is not None
                    and effective_result.adversarial_checks
                ):
                    adv_outcome, adv_entry, adv_err = validate_adversarial_response(
                        dd.get("adversarial_challenge"),
                        effective_result.adversarial_checks,
                        session.quantitative_targets,
                    )
                    if adv_outcome == "PASSED":
                        dd["adversarial_status"] = "PASSED"
                        dd["adversarial_result"] = adv_entry
                    elif adv_outcome == "FAILED":
                        dd["adversarial_status"] = "FAILED"
                        effective_result.status = VerifierStatus.FAIL
                        effective_result.passed = False
                        effective_result.error_code = "ADVERSARIAL_CHALLENGE_FAILED"
                        msg = adv_err or "ADVERSARIAL_CHALLENGE_FAILED"
                        effective_result.failures = _dedupe_preserve_order(
                            list(effective_result.failures) + [msg]
                        )
                        effective_result.error = msg
                        effective_result.lean_metrics_path = None
                        effective_result.lean_metric_names = []
                        eff_status = VerifierStatus.FAIL

                if eff_status == VerifierStatus.PASS:
                    # Record branch + fidelity rung.
                    prev_entry = dd["evaluated_branches"].get(branch_id) or {}
                    prev_fp = prev_entry.get("fingerprint")
                    if prev_fp and dd["branch_fingerprints"].get(prev_fp) == branch_id:
                        del dd["branch_fingerprints"][prev_fp]

                    raw_rung = effective_result.fidelity.get("rung") if isinstance(effective_result.fidelity, dict) else 0
                    curr_rung = int(raw_rung) if isinstance(raw_rung, (int, float)) and effective_result.fidelity.get("passed", True) else 0
                    best_branch_rung = max(int(prev_entry.get("fidelity_rung") or 0), curr_rung)
                    dd["highest_fidelity_rung"] = max(int(dd.get("highest_fidelity_rung") or 0), best_branch_rung)

                    dd["evaluated_branches"][branch_id] = {
                        "rev": hypothesis_rev,
                        "fingerprint": fp,
                        "architecture": dict(effective_result.architecture or {}),
                        "metrics": dict(flatten_numeric_metrics(effective_result.metrics)),
                        "fidelity_rung": best_branch_rung,
                        "fidelity": dict(effective_result.fidelity or {}),
                    }
                    dd["branch_fingerprints"][fp] = branch_id

                    # Record Pareto candidate & recompute non-dominated frontier.
                    min_keys, max_keys = infer_pareto_objectives(
                        session.pareto_objective,
                        session.quantitative_targets,
                    )
                    existing_fps = {c.get("fingerprint") for c in dd["pareto_candidates"]}
                    if fp not in existing_fps:
                        dd["pareto_candidates"].append(
                            {
                                "rev": hypothesis_rev,
                                "branch_id": branch_id,
                                "fingerprint": fp,
                                "metrics": dict(flatten_numeric_metrics(effective_result.metrics)),
                            }
                        )
                    dd["pareto_frontier"] = compute_pareto_frontier(
                        dd["pareto_candidates"], min_keys, max_keys
                    )
                    dd.setdefault("global_pareto_frontier", [])
                    dd.setdefault("branch_opt_evals", {})
                    dd.setdefault("branch_opt_seeds", {})
                    dd.setdefault("branch_hv_seed_cv_pct", {})
                    dd.setdefault("scientia_records", [])
                    if effective_result.scientia_records:
                        for s_rec in effective_result.scientia_records:
                            if isinstance(s_rec, dict) and s_rec not in dd["scientia_records"]:
                                dd["scientia_records"].append(s_rec)

                    # Record Pareto optimization evals, seeds, HV repeatability & cross-architecture frontier.
                    opt_runs = effective_result.pareto_optimization or []
                    for opt_run in opt_runs:
                        if not isinstance(opt_run, dict):
                            continue
                        ob = str(opt_run.get("branch_id") or branch_id)
                        evals = int(opt_run.get("total_evaluations") or 0)
                        dd["branch_opt_evals"][ob] = max(int(dd["branch_opt_evals"].get(ob) or 0), evals)
                        seeds = int(opt_run.get("n_seeds") or 1)
                        dd["branch_opt_seeds"][ob] = max(int(dd["branch_opt_seeds"].get(ob) or 0), seeds)
                        raw_cv = opt_run.get("hv_seed_cv_pct")
                        if isinstance(raw_cv, (int, float)) and not isinstance(raw_cv, bool) and math.isfinite(float(raw_cv)):
                            dd["branch_hv_seed_cv_pct"][ob] = float(raw_cv)
                        if opt_run.get("feasible_count", 0) > 0 and isinstance(opt_run.get("delta_hv_pct"), (int, float)):
                            dhv = float(opt_run["delta_hv_pct"])
                            prev_dhv = dd.get("opt_delta_hv_pct")
                            dd["opt_delta_hv_pct"] = dhv if prev_dhv is None else min(float(prev_dhv), dhv)
                            if preset.convergence_tol_pct > 0.0 and dhv <= preset.convergence_tol_pct:
                                dd["converged"] = True
                                dd["convergence_reason"] = "HYPERVOLUME_CONVERGENCE"
                                dd["convergence_details"] = {
                                    "delta_hv_pct": dhv,
                                    "tol_pct": preset.convergence_tol_pct,
                                }
                    dd["total_opt_evals"] = sum(int(v) for v in dd["branch_opt_evals"].values())
                    dd["max_opt_seeds"] = max((int(v) for v in dd["branch_opt_seeds"].values()), default=0)
                    cv_vals = [float(v) for v in dd["branch_hv_seed_cv_pct"].values()]
                    dd["hv_seed_cv_pct"] = max(cv_vals) if cv_vals else None
                    dd["cross_check_conservation_err_pct"] = (
                        dd["evaluated_branches"][branch_id].get("fidelity") or {}
                    ).get("cross_check_conservation_err_pct")
                    if opt_runs:
                        dd["global_pareto_frontier"] = merge_global_pareto_frontier(
                            dd["global_pareto_frontier"],
                            opt_runs,
                            branch_id=branch_id,
                            rev=hypothesis_rev,
                            minimize_keys=min_keys,
                            maximize_keys=max_keys,
                        )

                    # Track highest MC sample count across robustness runs.
                    for rob_entry in effective_result.robustness or []:
                        if isinstance(rob_entry, dict) and isinstance(rob_entry.get("n_samples"), (int, float)):
                            dd["max_mc_samples"] = max(int(dd.get("max_mc_samples") or 0), int(rob_entry["n_samples"]))

                    # Record physical bounds & numerical convergence.
                    flat_curr = dict(flatten_numeric_metrics(effective_result.metrics))
                    b_hist: list[dict[str, float]] = list(dd["branch_history"].get(branch_id) or [])
                    is_adv_only_rerun = bool(effective_result.adversarial_checks) and bool(b_hist) and b_hist[-1] == flat_curr
                    if not is_adv_only_rerun:
                        b_hist.append(flat_curr)
                    dd["branch_history"][branch_id] = b_hist

                    grounded_bounds = [
                        pb
                        for pb in (effective_result.physical_bounds or [])
                        if isinstance(pb, dict) and pb.get("grounded") is not False and pb.get("source_id")
                    ]
                    if grounded_bounds:
                        dd["physical_bounds"].extend(grounded_bounds)
                        dd["converged"] = True
                        dd["convergence_reason"] = "PHYSICAL_BOUND"
                        dd["convergence_details"] = {"physical_bound": grounded_bounds[-1]}
                    elif preset.convergence_tol_pct > 0.0:
                        conv_ok, conv_det = check_numerical_convergence(
                            b_hist, min_keys, max_keys, preset.convergence_tol_pct
                        )
                        if conv_ok:
                            dd["converged"] = True
                            dd["convergence_reason"] = "NUMERICAL_PLATEAU"
                        dd["convergence_details"] = conv_det

                    # Upgrade 4: issue deterministic adversarial challenge once a passing Rung 2+ rev includes robustness + Tornado.
                    if (
                        preset.adversarial_stress_required
                        and dd.get("adversarial_status") in {"NONE", "FAILED"}
                        and curr_rung >= 2
                        and effective_result.robustness
                        and effective_result.tornado_sensitivities
                    ):
                        challenge = build_adversarial_challenge(
                            effective_result.robustness,
                            effective_result.tornado_sensitivities,
                            session.quantitative_targets,
                            session_id=session_id,
                            branch_id=branch_id,
                            hypothesis_rev=hypothesis_rev,
                        )
                        dd["adversarial_challenge"] = challenge
                        dd["adversarial_status"] = "PENDING"
                        issued_challenge = challenge

                    session.deep_discovery_state = dd
                    if issued_challenge is not None:
                        dd_gate_code = "ADVERSARIAL_CHALLENGE_PENDING"
                        dd_gate_msg = "Server-generated adversarial corner challenge issued."
                        dd_gate_details = {"adversarial_challenge": issued_challenge}
                    else:
                        dd_gate_code, dd_gate_msg, dd_gate_details = self._evaluate_deep_discovery_gates(
                            session, preset, branch_id
                        )

                    effective_result.adversarial_challenge = dd.get("adversarial_challenge")
                    sci_all = [r for r in (dd.get("scientia_records") or []) if isinstance(r, dict)]
                    effective_result.deep_discovery_status = {
                        "enabled": True,
                        "branches_evaluated": len(dd["evaluated_branches"]),
                        "min_distinct_branches": preset.min_distinct_branches,
                        "highest_fidelity_rung": dd["highest_fidelity_rung"],
                        "min_fidelity_rung": preset.min_fidelity_rung,
                        "adversarial_status": dd["adversarial_status"],
                        "pareto_points": len(dd["pareto_candidates"]),
                        "pareto_frontier_size": len(dd["pareto_frontier"]),
                        "global_pareto_count": len(dd.get("global_pareto_frontier") or []),
                        "total_opt_evals": int(dd.get("total_opt_evals") or 0),
                        "max_opt_seeds": int(dd.get("max_opt_seeds") or 0),
                        "min_opt_seeds": preset.min_opt_seeds,
                        "hv_seed_cv_pct": dd.get("hv_seed_cv_pct"),
                        "cross_check_conservation_err_pct": dd.get("cross_check_conservation_err_pct"),
                        "opt_delta_hv_pct": dd.get("opt_delta_hv_pct"),
                        "max_mc_samples": int(dd.get("max_mc_samples") or 0),
                        "min_mc_samples": preset.min_mc_samples,
                        "min_opt_evals": preset.min_opt_evals,
                        "min_pareto_points": preset.min_pareto_points,
                        "converged": bool(dd.get("converged")),
                        "convergence_reason": dd.get("convergence_reason"),
                        "scientia_summary": {
                            "novelty_gaps": sum(1 for r in sci_all if r.get("event_type") == "SCIENTIA_NOVELTY_GAP"),
                            "discovered_laws": sum(1 for r in sci_all if r.get("event_type") == "SCIENTIA_DISCOVERED_LAW"),
                            "discovered_pdes": sum(1 for r in sci_all if r.get("event_type") == "SCIENTIA_DISCOVERED_PDE"),
                            "optimal_experiments": sum(1 for r in sci_all if r.get("event_type") == "SCIENTIA_OPTIMAL_EXPERIMENT"),
                            "conjectures": sum(1 for r in sci_all if r.get("event_type") == "SCIENTIA_CONJECTURE"),
                            "total": len(sci_all),
                        },
                        "gate_code": dd_gate_code,
                        "gate_message": dd_gate_msg,
                    }
                    if dd_gate_code is not None and effective_result.error_code is None:
                        effective_result.error_code = dd_gate_code
            session.deep_discovery_state = dd

        if (
            effective_result.bom_checks
            or effective_result.loss_budget_checks
            or effective_result.envelope_checks
            or effective_result.material_trl_records
        ):
            eg_state = dict(session.deep_discovery_state or {})
            eg_state["engineering_guardrails"] = {
                "rev": hypothesis_rev,
                "bom_checks": [r for r in effective_result.bom_checks if isinstance(r, dict)],
                "loss_budget_checks": [r for r in effective_result.loss_budget_checks if isinstance(r, dict)],
                "envelope_checks": [r for r in effective_result.envelope_checks if isinstance(r, dict)],
                "material_trl_records": [r for r in effective_result.material_trl_records if isinstance(r, dict)],
            }
            session.deep_discovery_state = eg_state

        # Scientia: Two-Phase Wild-Idea Sandbox & Negative Result Ledger
        tp_state = dict(session.deep_discovery_state or {})
        tp_active = bool(tp_state.get("two_phase_discovery"))
        b_nov_map = dict(tp_state.get("branch_novelty_map") or {})
        b_nov = b_nov_map.get(current_hyp.branch_id)
        is_wild = b_nov in {
            "de_novo_material",
            "blank_slate_topology",
            "symbolic_law",
            "cross_domain_physics",
        }
        if effective_result.scientia_records:
            sci_list = list(tp_state.get("scientia_records") or [])
            for s_rec in effective_result.scientia_records:
                if isinstance(s_rec, dict) and s_rec not in sci_list:
                    sci_list.append(s_rec)
            tp_state["scientia_records"] = sci_list
        if eff_status != VerifierStatus.PASS and (is_wild or tp_active):
            neg_list = list(tp_state.get("negative_results") or [])
            neg_entry = {
                "branch_id": current_hyp.branch_id,
                "rev": hypothesis_rev,
                "title": current_hyp.title,
                "novelty_mechanism": b_nov,
                "phase": str(tp_state.get("discovery_phase") or "STANDARD"),
                "error_code": effective_result.error_code or eff_status.value,
                "reason": (effective_result.failures[0] if effective_result.failures else effective_result.error or eff_status.value),
                "metrics": dict(effective_result.metrics or {}),
            }
            if neg_entry not in neg_list:
                neg_list.append(neg_entry)
            tp_state["negative_results"] = neg_list
        if tp_active:
            wild_map = dict(tp_state.get("wild_branches") or {})
            base_list = list(tp_state.get("baseline_branches") or [])
            if is_wild:
                wild_map[current_hyp.branch_id] = b_nov
            elif current_hyp.branch_id not in base_list:
                base_list.append(current_hyp.branch_id)
            tp_state["wild_branches"] = wild_map
            tp_state["baseline_branches"] = base_list
            # Phase A -> Phase B transition once >= 2 wild branches + >= 1 baseline evaluated
            if (
                tp_state.get("discovery_phase") == "DIVERGENT_EXPLORATION"
                and len(wild_map) >= 2
                and len(base_list) >= 1
            ):
                tp_state["discovery_phase"] = "ADVERSARIAL_SURVIVAL"
                dd_gate_code = None if dd_gate_code == "ADVERSARIAL_CHALLENGE_PENDING" else dd_gate_code
                self.db.log_trace_event(
                    session_id,
                    "DISCOVERY_PHASE_ADVANCED",
                    from_state=session.state,
                    to_state=session.state,
                    hypothesis_rev=hypothesis_rev,
                    payload={
                        "from_phase": "DIVERGENT_EXPLORATION",
                        "to_phase": "ADVERSARIAL_SURVIVAL",
                        "wild_branches": sorted(wild_map.keys()),
                        "baseline_branches": base_list,
                    },
                )
            elif tp_state.get("discovery_phase") == "DIVERGENT_EXPLORATION":
                # Defer adversarial board veto blocking during Phase A divergent exploration
                if effective_result.error_code and "ADVERSARIAL" in effective_result.error_code:
                    dd_gate_code = None
        session.deep_discovery_state = tp_state

        self.db.record_verifier_run(
            session_id,
            hypothesis_rev,
            VerifierType.PYTHON,
            effective_result,
        )
        updated_hyp = self.db.update_hypothesis_verifier_status(
            session_id,
            hypothesis_rev,
            VerifierType.PYTHON,
            eff_status,
        )
        session.anomaly_flags = (
            list(effective_result.anomaly_flags)
            if eff_status == VerifierStatus.PASS
            else []
        )
        session = self.db.update_session(session)
        self.db.log_trace_event(
            session_id,
            "VERIFIER_RESULT_RECORDED",
            from_state=session.state,
            to_state=session.state,
            hypothesis_rev=hypothesis_rev,
            payload={
                "verifier_type": VerifierType.PYTHON.value,
                "status": eff_status.value,
                "passed": bool(effective_result.passed),
                "error_code": effective_result.error_code,
                "code_sha256": effective_result.code_sha256,
                "duration_ms": effective_result.duration_ms,
                "artifact_count": len(effective_result.artifacts),
                "anomaly_flag_count": len(effective_result.anomaly_flags),
                "lean_metrics_path": effective_result.lean_metrics_path,
                "deep_discovery_gate": dd_gate_code,
            },
        )
        trigger_failures = self._extract_python_failures(
            effective_result.model_dump(mode="json"),
            eff_status.value,
        )
        updated_session = self._recompute_state_after_verification(
            session,
            updated_hyp,
            preset,
            trigger_verifier=VerifierType.PYTHON,
            trigger_status=eff_status,
            trigger_failures=trigger_failures,
            deep_discovery_gate_code=dd_gate_code,
        )
        eg_trl_recs = [
            r for r in (effective_result.material_trl_records or [])
            if isinstance(r, dict)
        ]
        eg_min_trl = session.min_trl if session.min_trl is not None else (session.deep_discovery_state or {}).get("min_trl")
        eg_trl_threshold = max(7, int(eg_min_trl)) if eg_min_trl is not None else 7
        eg_trl_shortfalls = [
            r for r in eg_trl_recs
            if isinstance(r.get("trl"), (int, float)) and int(r["trl"]) < eg_trl_threshold
        ]
        eg_env_flags = [
            f"{e.get('subsystem_name') or 'subsystem'}: UNVERIFIED_SUBSYSTEM_ENVELOPE"
            for e in (effective_result.envelope_checks or [])
            if isinstance(e, dict) and e.get("passed") is False
        ]
        return {
            "ok": True,
            "session_id": session_id,
            "hypothesis_rev": hypothesis_rev,
            "verifier": VerifierType.PYTHON.value,
            "status": eff_status.value,
            "passed": eff_status == VerifierStatus.PASS,
            "error_code": effective_result.error_code,
            "lean_metrics_path": effective_result.lean_metrics_path,
            "lean_metric_names": list(effective_result.lean_metric_names),
            "anomaly_flags": list(effective_result.anomaly_flags),
            "manufacturability_trl_shortfall": bool(eg_trl_shortfalls),
            "low_trl_materials": eg_trl_shortfalls,
            "envelope_flags": eg_env_flags,
            "adversarial_challenge": effective_result.adversarial_challenge,
            "deep_discovery_status": effective_result.deep_discovery_status,
            "deep_discovery_details": dd_gate_details,
            "state": updated_session.state.value,
            "python_status": updated_hyp.python_status.value,
            "lean_status": updated_hyp.lean_status.value,
            "lean_required": preset.lean_required,
            "remaining_iterations": max(
                0, preset.max_iterations - updated_session.iteration_count
            ),
            "budget_exhausted": updated_session.iteration_count >= preset.max_iterations,
            "can_finalize": self._can_finalize(updated_session, preset, updated_hyp),
            "next_recommended_tool": self._next_recommended_tool(
                updated_session, preset, updated_hyp
            ),
            "result": effective_result.model_dump(mode="json"),
        }

    def record_lean_result(
        self,
        session_id: str,
        hypothesis_rev: str,
        result: LeanVerificationResult,
    ) -> dict[str, Any]:
        self.validate_can_verify(session_id, hypothesis_rev, VerifierType.LEAN)
        session = self._require_session(session_id)
        preset = get_effort_preset(session.effort_level)
        eff_status = _effective_status(result)

        self.db.record_verifier_run(
            session_id,
            hypothesis_rev,
            VerifierType.LEAN,
            result,
        )
        updated_hyp = self.db.update_hypothesis_verifier_status(
            session_id,
            hypothesis_rev,
            VerifierType.LEAN,
            eff_status,
        )
        self.db.log_trace_event(
            session_id,
            "VERIFIER_RESULT_RECORDED",
            from_state=session.state,
            to_state=session.state,
            hypothesis_rev=hypothesis_rev,
            payload={
                "verifier_type": VerifierType.LEAN.value,
                "status": eff_status.value,
                "passed": bool(result.passed),
                "cheat_tokens": list(result.cheat_tokens),
                "code_sha256": result.code_sha256,
                "duration_ms": result.duration_ms,
            },
        )
        trigger_failures = self._extract_lean_failures(
            result.model_dump(mode="json"),
            eff_status.value,
        )
        updated_session = self._recompute_state_after_verification(
            session,
            updated_hyp,
            preset,
            trigger_verifier=VerifierType.LEAN,
            trigger_status=eff_status,
            trigger_failures=trigger_failures,
        )
        return {
            "ok": True,
            "session_id": session_id,
            "hypothesis_rev": hypothesis_rev,
            "verifier": VerifierType.LEAN.value,
            "status": eff_status.value,
            "passed": eff_status == VerifierStatus.PASS,
            "error_code": result.error_code,
            "metrics_bound": result.metrics_bound,
            "state": updated_session.state.value,
            "python_status": updated_hyp.python_status.value,
            "lean_status": updated_hyp.lean_status.value,
            "lean_required": preset.lean_required,
            "remaining_iterations": max(
                0, preset.max_iterations - updated_session.iteration_count
            ),
            "budget_exhausted": updated_session.iteration_count >= preset.max_iterations,
            "can_finalize": self._can_finalize(updated_session, preset, updated_hyp),
            "next_recommended_tool": self._next_recommended_tool(
                updated_session, preset, updated_hyp
            ),
            "result": result.model_dump(mode="json"),
        }

    def get_status(self, session_id: str) -> dict[str, Any]:
        session = self._require_session(session_id)
        preset = get_effort_preset(session.effort_level)
        grounding_count = self.db.count_grounding_sources(session_id)
        constants = self.db.get_constants(session_id)
        hypotheses = self.db.list_hypotheses(session_id)
        current_hyp = (
            self.db.get_hypothesis(session_id, session.current_hypothesis_rev)
            if session.current_hypothesis_rev
            else None
        )

        latest_verifier_runs: dict[str, dict[str, Any] | None] = {
            "python": None,
            "lean": None,
        }
        if current_hyp is not None:
            latest_verifier_runs["python"] = self.db.get_latest_verifier_run(
                session_id,
                current_hyp.rev,
                VerifierType.PYTHON,
            )
            latest_verifier_runs["lean"] = self.db.get_latest_verifier_run(
                session_id,
                current_hyp.rev,
                VerifierType.LEAN,
            )

        last_errors: list[str] = []
        if session.state == SessionState.INIT and grounding_count < preset.min_grounding_sources:
            last_errors.append(
                f"Insufficient grounding: {grounding_count}/{preset.min_grounding_sources} source(s)."
            )
        elif current_hyp is not None and session.state not in _FINALIZABLE_VERIFIED_STATES:
            last_errors = self._collect_failing_checks(session_id, current_hyp, preset)

        remaining = max(0, preset.max_iterations - session.iteration_count)
        budget_exhausted = session.iteration_count >= preset.max_iterations

        sci_status_recs = [
            r
            for r in ((session.deep_discovery_state or {}).get("scientia_records") or [])
            if isinstance(r, dict)
        ]
        scientia_counts = {
            "novelty_gaps": sum(1 for r in sci_status_recs if r.get("event_type") == "SCIENTIA_NOVELTY_GAP"),
            "discovered_laws": sum(1 for r in sci_status_recs if r.get("event_type") == "SCIENTIA_DISCOVERED_LAW"),
            "discovered_pdes": sum(1 for r in sci_status_recs if r.get("event_type") == "SCIENTIA_DISCOVERED_PDE"),
            "optimal_experiments": sum(1 for r in sci_status_recs if r.get("event_type") == "SCIENTIA_OPTIMAL_EXPERIMENT"),
            "conjectures": sum(1 for r in sci_status_recs if r.get("event_type") == "SCIENTIA_CONJECTURE"),
            "total": len(sci_status_recs),
        }


        eg_meta = (session.deep_discovery_state or {}).get("engineering_guardrails") or {}
        eg_trl_list = [r for r in (eg_meta.get("material_trl_records") or []) if isinstance(r, dict)]
        if latest_verifier_runs["python"] is not None:
            run_trl = [
                r for r in (latest_verifier_runs["python"]["result"].get("material_trl_records") or [])
                if isinstance(r, dict)
            ]
            if run_trl:
                eg_trl_list = run_trl
        st_min_trl = session.min_trl if session.min_trl is not None else (session.deep_discovery_state or {}).get("min_trl")
        st_trl_threshold = max(7, int(st_min_trl)) if st_min_trl is not None else 7
        st_low_trl = [
            r for r in eg_trl_list
            if isinstance(r.get("trl"), (int, float)) and int(r["trl"]) < st_trl_threshold
        ]
        st_env_list = [
            e for e in (
                (latest_verifier_runs["python"]["result"].get("envelope_checks") if latest_verifier_runs["python"] else None)
                or eg_meta.get("envelope_checks")
                or []
            )
            if isinstance(e, dict)
        ]
        st_env_flags = [
            f"{e.get('subsystem_name') or 'subsystem'}: UNVERIFIED_SUBSYSTEM_ENVELOPE"
            for e in st_env_list
            if e.get("passed") is False
        ]
        cert_label = (
            session.final_status.value
            if session.final_status is not None
            else (
                FinalReportStatus.CONCEPT_VERIFIED_LOW_TRL.value
                if (session.state in _FINALIZABLE_VERIFIED_STATES and st_low_trl)
                else (
                    FinalReportStatus.VERIFIED.value
                    if session.state in _FINALIZABLE_VERIFIED_STATES
                    else None
                )
            )
        )
        return {
            "ok": True,
            "session": session.model_dump(mode="json"),
            "preset": preset.model_dump(mode="json"),
            "min_trl": st_min_trl,
            "manufacturability_trl_shortfall": bool(st_low_trl),
            "low_trl_materials": st_low_trl,
            "envelope_flags": st_env_flags,
            "certification_label": cert_label,
            "validation_scope": VALIDATION_SCOPE_LABEL,
            "remaining_iterations": remaining,
            "budget_exhausted": budget_exhausted,
            "grounding_count": grounding_count,
            "sources_required": preset.min_grounding_sources,
            "cached_constants": [c.model_dump(mode="json") for c in constants],
            "distinct_branches": sorted({h.branch_id for h in hypotheses}),
            "hypothesis_count": len(hypotheses),
            "current_hypothesis": (
                current_hyp.model_dump(mode="json") if current_hyp is not None else None
            ),
            "latest_verifier_runs": latest_verifier_runs,
            "adversarial_challenge": (
                session.deep_discovery_state.get("adversarial_challenge")
                if session.deep_discovery
                else None
            ),
            "deep_discovery_state": (
                session.deep_discovery_state if session.deep_discovery else None
            ),
            "scientia_counts": scientia_counts,
            "discovery_phase": str((session.deep_discovery_state or {}).get("discovery_phase") or "STANDARD"),
            "two_phase_discovery": bool((session.deep_discovery_state or {}).get("two_phase_discovery")),
            "target_novelty_tier": int((session.deep_discovery_state or {}).get("target_novelty_tier") or 0),
            "achieved_novelty_tier": (session.deep_discovery_state or {}).get("achieved_novelty_tier"),
            "wild_branches": dict((session.deep_discovery_state or {}).get("wild_branches") or {}),
            "baseline_branches": list((session.deep_discovery_state or {}).get("baseline_branches") or []),
            "negative_results_count": len((session.deep_discovery_state or {}).get("negative_results") or []),
            "novelty_audit_count": len((session.deep_discovery_state or {}).get("novelty_audit_records") or []),
            "last_errors": last_errors,
            "can_finalize": self._can_finalize(session, preset, current_hyp),
            "next_recommended_tool": self._next_recommended_tool(
                session, preset, current_hyp
            ),
        }

    def finalize_report(
        self,
        session_id: str,
        summary_markdown: str,
        anomaly_justifications: dict[str, str] | None = None,
    ) -> FinalizeReportResult:
        session = self._require_session(session_id)
        if session.state == SessionState.FINALIZED:
            _raise_state_error(
                "SESSION_ALREADY_FINALIZED",
                f"Session {session_id} has already been finalized.",
                session_id=session_id,
                current_state=session.state,
                required_next_step="neurox_init_session",
                details={
                    "final_status": (
                        session.final_status.value if session.final_status else None
                    ),
                    "final_report_path": session.final_report_path,
                },
            )

        preset = get_effort_preset(session.effort_level)
        current_hyp = (
            self.db.get_hypothesis(session_id, session.current_hypothesis_rev)
            if session.current_hypothesis_rev
            else None
        )
        budget_exhausted = session.iteration_count >= preset.max_iterations

        if session.state in _FINALIZABLE_VERIFIED_STATES:
            final_status = FinalReportStatus.VERIFIED
            failing_checks: list[str] = []
        elif (
            budget_exhausted
            and session.state in _BUDGET_FINALIZE_STATES
            and current_hyp is not None
        ):
            final_status = FinalReportStatus.UNVERIFIED_GAPS
            failing_checks = self._collect_failing_checks(
                session_id,
                current_hyp,
                preset,
            )
        else:
            missing_checks = (
                self._collect_failing_checks(session_id, current_hyp, preset)
                if current_hyp is not None
                else ["No hypothesis submitted yet."]
            )
            lock_code = "FINALIZE_LOCKED"
            lock_msg = (
                f"Cannot finalize session {session_id} in state {session.state.value} "
                f"with {session.iteration_count}/{preset.max_iterations} iteration(s) used. "
                f"Pass all required verifiers (or exhaust the iteration budget for an "
                f"UNVERIFIED_GAPS report) first."
            )
            lock_details: dict[str, Any] = {
                "iterations_used": session.iteration_count,
                "max_iterations": preset.max_iterations,
                "remaining_iterations": max(
                    0, preset.max_iterations - session.iteration_count
                ),
                "lean_required": preset.lean_required,
                "python_status": (
                    current_hyp.python_status.value if current_hyp else None
                ),
                "lean_status": (
                    current_hyp.lean_status.value if current_hyp else None
                ),
                "missing_checks": missing_checks,
            }
            if session.deep_discovery and current_hyp is not None:
                dd_code, dd_msg, dd_det = self._evaluate_deep_discovery_gates(
                    session, preset, current_hyp.branch_id
                )
                if dd_code is not None:
                    lock_code = dd_code
                    lock_msg = dd_msg or lock_msg
                    lock_details.update(dd_det)
            _raise_state_error(
                lock_code,
                lock_msg,
                session_id=session_id,
                current_state=session.state,
                required_next_step=self._next_recommended_tool(
                    session, preset, current_hyp
                ),
                details=lock_details,
            )

        clean_justifications = {
            str(k).strip(): str(v).strip()
            for k, v in (anomaly_justifications or {}).items()
            if str(k).strip() and str(v).strip()
        }
        latest_py = (
            self.db.get_latest_verifier_run(
                session_id,
                current_hyp.rev,
                VerifierType.PYTHON,
            )
            if current_hyp is not None
            else None
        )
        honesty_flags: list[str] = []
        bom_checks_final: list[dict[str, Any]] = []
        loss_checks_final: list[dict[str, Any]] = []
        env_checks_final: list[dict[str, Any]] = []
        trl_records_final: list[dict[str, Any]] = []
        trl_fallback_comparison: list[dict[str, Any]] = []

        eg_stored = (session.deep_discovery_state or {}).get("engineering_guardrails") or {}
        if latest_py is not None:
            py_payload = latest_py["result"] or {}
            bom_checks_final = [r for r in (py_payload.get("bom_checks") or []) if isinstance(r, dict)]
            loss_checks_final = [r for r in (py_payload.get("loss_budget_checks") or []) if isinstance(r, dict)]
            env_checks_final = [r for r in (py_payload.get("envelope_checks") or []) if isinstance(r, dict)]
            trl_records_final = [r for r in (py_payload.get("material_trl_records") or []) if isinstance(r, dict)]
        if not bom_checks_final:
            bom_checks_final = [r for r in (eg_stored.get("bom_checks") or []) if isinstance(r, dict)]
        if not loss_checks_final:
            loss_checks_final = [r for r in (eg_stored.get("loss_budget_checks") or []) if isinstance(r, dict)]
        if not env_checks_final:
            env_checks_final = [r for r in (eg_stored.get("envelope_checks") or []) if isinstance(r, dict)]
        if not trl_records_final:
            trl_records_final = [r for r in (eg_stored.get("material_trl_records") or []) if isinstance(r, dict)]

        if final_status == FinalReportStatus.VERIFIED:
            # Hard-block VERIFIED on stoichiometry, loss-budget, or unverified subsystem envelope failures.
            if latest_py is not None:
                stoich_hints = audit_metrics_stoichiometry_hint(latest_py["result"].get("metrics") or {})
                if stoich_hints:
                    _raise_state_error(
                        "STOICHIOMETRY_MASS_CONFLATION",
                        stoich_hints[0],
                        session_id=session_id,
                        current_state=session.state,
                        required_next_step="neurox_verify_python",
                        details={"failures": stoich_hints},
                    )
            for chk_list, default_code in (
                (bom_checks_final, "STOICHIOMETRY_MISMATCH"),
                (loss_checks_final, "LOSS_BUDGET_VIOLATION"),
                (env_checks_final, "UNVERIFIED_SUBSYSTEM_ENVELOPE"),
            ):
                failed_entries = [c for c in chk_list if c.get("passed") is False]
                if failed_entries:
                    first = failed_entries[0]
                    code = str(first.get("error_code") or default_code)
                    fail_msgs = [str(x) for x in (first.get("failures") or []) if str(x).strip()]
                    _raise_state_error(
                        code,
                        fail_msgs[0] if fail_msgs else f"Cannot finalize VERIFIED: {code}.",
                        session_id=session_id,
                        current_state=session.state,
                        required_next_step="neurox_verify_python",
                        details={"failed_checks": failed_entries},
                    )

            req_offdesign = int((session.pareto_objective or {}).get("require_offdesign_min") or 0)
            if req_offdesign > 0 and latest_py is not None:
                passed_cases = {
                    str(entry.get("case_name") or "").strip()
                    for entry in (latest_py["result"].get("offdesign_checks") or [])
                    if isinstance(entry, dict)
                    and entry.get("passed") is True
                    and str(entry.get("case_name") or "").strip()
                }
                if len(passed_cases) < req_offdesign:
                    _raise_state_error(
                        "OFFDESIGN_CHECKS_REQUIRED",
                        (
                            f"Cannot finalize VERIFIED report: passed {len(passed_cases)} "
                            f"distinct off-design/fault case(s), require_offdesign_min={req_offdesign}."
                        ),
                        session_id=session_id,
                        current_state=session.state,
                        required_next_step="neurox_verify_python",
                        details={
                            "passed_offdesign_cases": sorted(passed_cases),
                            "require_offdesign_min": req_offdesign,
                        },
                    )
            active_flags = list(session.anomaly_flags)
            if not active_flags and latest_py is not None and latest_py.get("passed"):
                raw_flags = latest_py["result"].get("anomaly_flags") or []
                if isinstance(raw_flags, list):
                    active_flags = [f for f in raw_flags if isinstance(f, dict)]
            unacknowledged: list[str] = []
            for flag in active_flags:
                metric_name = str(flag.get("metric") or "").strip()
                target_key = str(flag.get("target_key") or "").strip()
                if not (
                    (metric_name and metric_name in clean_justifications)
                    or (target_key and target_key in clean_justifications)
                ):
                    unacknowledged.append(metric_name or target_key or "unknown_metric")
            if unacknowledged:
                unique_flagged = _dedupe_preserve_order(unacknowledged)
                _raise_state_error(
                    "ANOMALY_REVIEW_REQUIRED",
                    (
                        "Cannot finalize VERIFIED report because order-of-magnitude "
                        "anomaly flag(s) have not been justified: "
                        + ", ".join(unique_flagged)
                        + ". Pass anomaly_justifications={'<metric>': '<reason>'} "
                        "to neurox_finalize_report."
                    ),
                    session_id=session_id,
                    current_state=session.state,
                    required_next_step="neurox_finalize_report",
                    details={
                        "unacknowledged_anomalies": unique_flagged,
                        "anomaly_flags": active_flags,
                    },
                )

            # Material Manufacturability & TRL Gate
            eff_min_trl = (
                session.min_trl
                if session.min_trl is not None
                else (session.deep_discovery_state or {}).get("min_trl")
            )
            low_trl_recs = [
                r for r in trl_records_final
                if isinstance(r.get("trl"), (int, float)) and int(r["trl"]) < 7
            ]
            if eff_min_trl is not None and int(eff_min_trl) >= 7:
                violating_trl = [
                    r for r in trl_records_final
                    if isinstance(r.get("trl"), (int, float)) and int(r["trl"]) < int(eff_min_trl)
                ]
                if violating_trl:
                    mat_list = ", ".join(
                        f"{r.get('material')} (TRL {r.get('trl')})"
                        for r in violating_trl
                    )
                    _raise_state_error(
                        "MANUFACTURABILITY_TRL_SHORTFALL",
                        (
                            f"Cannot finalize VERIFIED report with min_trl={eff_min_trl}: "
                            f"candidate relies on low-TRL material(s): {mat_list}."
                        ),
                        session_id=session_id,
                        current_state=session.state,
                        required_next_step="neurox_verify_python",
                        details={
                            "min_trl": int(eff_min_trl),
                            "low_trl_materials": violating_trl,
                        },
                    )
            if low_trl_recs:
                final_status = FinalReportStatus.CONCEPT_VERIFIED_LOW_TRL
                seen_fb: set[str] = set()
                for lr in low_trl_recs:
                    for fb in (lr.get("trl7_fallback") or []):
                        if isinstance(fb, dict):
                            fk = str(fb.get("formula") or fb.get("name") or "")
                            if fk and fk not in seen_fb:
                                seen_fb.add(fk)
                                trl_fallback_comparison.append(fb)
                mat_desc = ", ".join(
                    f"{r.get('material')} (TRL {r.get('trl')}, {r.get('manufacturability_tier')})"
                    for r in low_trl_recs
                )
                fb_desc = ", ".join(
                    f"{fb.get('formula')} (TRL {fb.get('trl')})"
                    for fb in trl_fallback_comparison
                ) or "REQUIRED — supply commercial TRL>=7 fallback (e.g. Sm2Co17 or heavy-RE-free Nd2Fe14B)"
                honesty_flags.append(
                    f"MANUFACTURABILITY_TRL_SHORTFALL: winning candidate relies on low-TRL material(s) "
                    f"[{mat_desc}]; downgraded from VERIFIED to CONCEPT_VERIFIED_LOW_TRL. "
                    f"TRL>=7 fallback(s): {fb_desc}."
                )

        artifacts: list[ArtifactInfo] = []
        if latest_py is not None:
            for raw_artifact in latest_py["result"].get("artifacts") or []:
                artifacts.append(ArtifactInfo.model_validate(raw_artifact))

        ds_final = session.deep_discovery_state or {}
        tgt_tier = int(ds_final.get("target_novelty_tier") or 0)
        ach_tier = ds_final.get("achieved_novelty_tier")
        if tgt_tier >= 2 and (ach_tier is None or int(ach_tier) < 2):
            honesty_flags.append(
                f"NOVELTY_TIER_SHORTFALL: session targeted Tier {tgt_tier} de novo discovery "
                f"but achieved Tier {ach_tier if ach_tier is not None else 'unassessed'}."
            )
            summary_markdown = (
                summary_markdown.rstrip()
                + f"\n\n> **Novelty Honesty Notice:** {honesty_flags[-1]}\n"
            )
        for h_flag in honesty_flags:
            if h_flag.startswith("MANUFACTURABILITY_TRL_SHORTFALL"):
                summary_markdown = (
                    summary_markdown.rstrip()
                    + f"\n\n> **Manufacturability / TRL Notice:** {h_flag}\n"
                )

        # Build honest Validation Scope & Open Physical Risks ledger
        latest_lean = (
            self.db.get_latest_verifier_run(
                session_id,
                current_hyp.rev,
                VerifierType.LEAN,
            )
            if current_hyp is not None
            else None
        )
        proved_items: list[str] = []
        if latest_py is not None and latest_py.get("passed"):
            proved_items.append("Lumped-parameter / analytical Python assertions & target bounds")
        if latest_lean is not None and latest_lean.get("passed"):
            proved_items.append(
                f"Lean 4 algebraic inequality proof ({VALIDATION_SCOPE_LABEL})"
            )
        if bom_checks_final and all(c.get("passed") for c in bom_checks_final):
            proved_items.append("Stoichiometric BOM mass balance (pymatgen Composition / IUPAC)")
        if loss_checks_final and all(c.get("passed") for c in loss_checks_final):
            proved_items.append("Itemized multi-stage drivetrain loss budget consistency")
        if env_checks_final and all(c.get("passed") for c in env_checks_final):
            proved_items.append("Subsystem mechanical torque-density / stress envelope check")

        open_physical_risks: list[dict[str, Any]] = [
            {
                "category": "PROVED_ALGEBRAICALLY",
                "status": "PROVED" if proved_items else "PENDING",
                "items": proved_items or ["No passing analytical/formal checks recorded."],
            },
            {
                "category": "REQUIRES_3D_FEA_CFD_OR_HARDWARE_TEST",
                "status": "OPEN",
                "items": [
                    "3D electromagnetic / structural FEA (local saturation, eddy currents, end-effects, stress concentrations).",
                    "3D conjugate heat transfer / CFD (hotspot distribution, multiphase / oil-churning calibration).",
                    "Hardware prototype validation (manufacturing tolerances, thermal cycling, fatigue, NVH, safety faults).",
                ],
            },
        ]
        for env_c in env_checks_final:
            if env_c.get("passed") is False:
                open_physical_risks.append(
                    {
                        "category": "UNVERIFIED_SUBSYSTEM_ENVELOPE",
                        "status": "OPEN_HIGH",
                        "items": [
                            f"{env_c.get('subsystem_name')}: {env_c.get('torque_density_Nm_per_kg')} N*m/kg without verified AGMA/ISO 6336 stress calc."
                        ],
                    }
                )
        for lr in trl_records_final:
            if isinstance(lr.get("trl"), (int, float)) and int(lr["trl"]) < 7:
                open_physical_risks.append(
                    {
                        "category": "MANUFACTURABILITY_TRL_SHORTFALL",
                        "status": "OPEN_HIGH",
                        "items": [
                            f"{lr.get('material')} is TRL {lr.get('trl')} ({lr.get('manufacturability_tier')}): "
                            f"{lr.get('commercial_availability_note')}"
                        ],
                    }
                )

        trace_path = self.db.trace_path_for(session_id)
        prev_state = session.state
        session.state = SessionState.FINALIZED
        session.final_status = final_status
        session.final_report_path = str(trace_path)
        self.db.update_session(session)

        self.db.log_trace_event(
            session_id,
            "SESSION_FINALIZED",
            from_state=prev_state,
            to_state=SessionState.FINALIZED,
            hypothesis_rev=current_hyp.rev if current_hyp else None,
            payload={
                "final_status": final_status.value,
                "certification_label": final_status.value,
                "validation_scope": VALIDATION_SCOPE_LABEL,
                "iterations_used": session.iteration_count,
                "max_iterations": preset.max_iterations,
                "failing_checks": failing_checks,
                "anomaly_justifications": clean_justifications,
                "honesty_flags": honesty_flags,
                "trace_path": str(trace_path),
            },
        )

        dossier_html_path: str | None = None
        if final_status in {
            FinalReportStatus.VERIFIED,
            FinalReportStatus.CONCEPT_VERIFIED_LOW_TRL,
        }:
            dossier_path = export_html_dossier(
                self.db,
                session_id,
                summary_markdown=summary_markdown,
                final_status=final_status.value,
                artifacts=artifacts,
                failing_checks=failing_checks,
                anomaly_justifications=clean_justifications,
                validation_scope=VALIDATION_SCOPE_LABEL,
                open_physical_risks=open_physical_risks,
                honesty_flags=honesty_flags,
                trl_fallback_comparison=trl_fallback_comparison,
            )
            dossier_html_path = str(dossier_path)

        exported_path = self.db.export_session_trace(
            session_id,
            summary_markdown=summary_markdown,
            extra={
                "status": final_status.value,
                "certification_label": final_status.value,
                "validation_scope": VALIDATION_SCOPE_LABEL,
                "open_physical_risks": open_physical_risks,
                "bom_checks": bom_checks_final,
                "loss_budget_checks": loss_checks_final,
                "envelope_checks": env_checks_final,
                "material_trl_records": trl_records_final,
                "trl_fallback_comparison": trl_fallback_comparison,
                "failing_checks": failing_checks,
                "anomaly_justifications": clean_justifications,
                "honesty_flags": honesty_flags,
                "dossier_html_path": dossier_html_path,
                "artifacts": [a.model_dump(mode="json") for a in artifacts],
            },
        )

        return FinalizeReportResult(
            ok=True,
            session_id=session_id,
            status=final_status,
            state=SessionState.FINALIZED,
            hypothesis_rev=current_hyp.rev if current_hyp else None,
            iterations_used=session.iteration_count,
            max_iterations=preset.max_iterations,
            summary_markdown=summary_markdown,
            failing_checks=failing_checks,
            anomaly_justifications=clean_justifications,
            honesty_flags=honesty_flags,
            certification_label=final_status.value,
            validation_scope=VALIDATION_SCOPE_LABEL,
            open_physical_risks=open_physical_risks,
            trace_path=str(exported_path),
            dossier_html_path=dossier_html_path,
            artifacts=artifacts,
        )
