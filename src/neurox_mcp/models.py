from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EffortLevel(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    EXTRA_HIGH = "Extra High"
    MAX = "Max"
    ULTRA = "Ultra"
    SCIENTIA = "Scientia"


class SessionState(StrEnum):
    INIT = "INIT"
    GROUNDED = "GROUNDED"
    HYPOTHESIZED = "HYPOTHESIZED"
    VERIFIED_PARTIAL = "VERIFIED_PARTIAL"
    BASELINE_PASS = "BASELINE_PASS"
    OPTIMIZED_PASS = "OPTIMIZED_PASS"
    VERIFIED_PASS = "VERIFIED_PASS"
    ITERATING = "ITERATING"
    FINALIZED = "FINALIZED"


class VerifierType(StrEnum):
    PYTHON = "python"
    LEAN = "lean"


class VerifierStatus(StrEnum):
    PENDING = "PENDING"
    PASS = "PASS"
    FAIL = "FAIL"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"
    CHEAT_DETECTED = "CHEAT_DETECTED"
    LEAN_NOT_INSTALLED = "LEAN_NOT_INSTALLED"


class FinalReportStatus(StrEnum):
    VERIFIED = "VERIFIED"
    CONCEPT_VERIFIED_LOW_TRL = "CONCEPT_VERIFIED_LOW_TRL"
    UNVERIFIED_GAPS = "UNVERIFIED_GAPS"


class SourceType(StrEnum):
    OPENALEX = "openalex"
    ARXIV = "arxiv"
    PUBCHEM = "pubchem"
    MATERIALS_PROJECT = "materials_project"
    MATERIALS_FALLBACK = "materials_fallback"


class EffortPreset(BaseModel):
    level: EffortLevel
    max_iterations: int
    min_grounding_sources: int
    python_level: str
    lean_required: bool
    lean_recommended: bool
    lean_strict: bool
    max_branches: int | None = None  # None = unrestricted (Ultra)
    colab_handoff: bool = False
    unlimited_label: bool = False
    min_distinct_branches: int = 1
    min_fidelity_rung: int = 1
    adversarial_stress_required: bool = False
    min_pareto_points: int = 0
    convergence_tol_pct: float = 0.0
    min_opt_evals: int = 0
    min_opt_seeds: int = 1
    default_python_timeout_sec: int = 30
    min_mc_samples: int = 0
    require_novelty_gap: bool = False
    require_scientia_discovery: bool = False


class PhysicalConstant(BaseModel):
    name: str
    symbol: str
    value: float
    unit: str
    uncertainty: float = 0.0
    source: str = "NIST CODATA / scipy.constants"


class MaterialRecord(BaseModel):
    formula: str
    name: str
    source: SourceType
    material_id: str | None = None
    band_gap_ev: float | None = None
    electron_mobility_cm2_vs: float | None = None
    hole_mobility_cm2_vs: float | None = None
    saturation_velocity_cm_s: float | None = None
    breakdown_field_mv_cm: float | None = None
    relative_permittivity: float | None = None
    thermal_conductivity_w_mk: float | None = None
    density_g_cm3: float | None = None
    effective_mass_e: float | None = None
    formation_energy_ev_atom: float | None = None
    energy_above_hull_ev_atom: float | None = None
    is_metal: bool | None = None
    crystal_system: str | None = None
    notes: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class GroundingSource(BaseModel):
    source_type: SourceType
    source_id: str
    title: str
    url: str | None = None
    summary: str = ""
    query: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class GroundingBundle(BaseModel):
    queries: list[str]
    material_formulas: list[str] = Field(default_factory=list)
    sources: list[GroundingSource] = Field(default_factory=list)
    constants: list[PhysicalConstant] = Field(default_factory=list)
    connector_errors: dict[str, str] = Field(default_factory=dict)
    cached_hits: int = 0


class ArtifactInfo(BaseModel):
    kind: str  # "svg" | "png" | "colab_script"
    filename: str
    path: str
    size_bytes: int
    valid: bool
    width: int | None = None
    height: int | None = None
    error: str | None = None


class HypothesisRecord(BaseModel):
    session_id: str
    rev: str  # "rev_1", "rev_2", ...
    branch_id: str = "main"
    title: str
    mechanism: str
    assumptions: list[str] = Field(default_factory=list)
    governing_equations: list[str] = Field(default_factory=list)
    python_status: VerifierStatus = VerifierStatus.PENDING
    lean_status: VerifierStatus = VerifierStatus.PENDING
    novelty_mechanism: str | None = None
    discovery_phase: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class PythonVerificationResult(BaseModel):
    status: VerifierStatus
    passed: bool
    exit_code: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    provenance: list[dict[str, Any]] = Field(default_factory=list)
    conservation: list[dict[str, Any]] = Field(default_factory=list)
    monotonicity: list[dict[str, Any]] = Field(default_factory=list)
    eos_checks: list[dict[str, Any]] = Field(default_factory=list)
    robustness: list[dict[str, Any]] = Field(default_factory=list)
    tornado_sensitivities: dict[str, Any] = Field(default_factory=dict)
    offdesign_checks: list[dict[str, Any]] = Field(default_factory=list)
    domain_checks: list[dict[str, Any]] = Field(default_factory=list)
    architecture: dict[str, Any] = Field(default_factory=dict)
    fidelity: dict[str, Any] = Field(default_factory=dict)
    adversarial_checks: list[dict[str, Any]] = Field(default_factory=list)
    physical_bounds: list[dict[str, Any]] = Field(default_factory=list)
    pareto_optimization: list[dict[str, Any]] = Field(default_factory=list)
    scientia_records: list[dict[str, Any]] = Field(default_factory=list)
    bom_checks: list[dict[str, Any]] = Field(default_factory=list)
    loss_budget_checks: list[dict[str, Any]] = Field(default_factory=list)
    envelope_checks: list[dict[str, Any]] = Field(default_factory=list)
    material_trl_records: list[dict[str, Any]] = Field(default_factory=list)
    adversarial_challenge: dict[str, Any] | None = None
    deep_discovery_status: dict[str, Any] = Field(default_factory=dict)
    anomaly_flags: list[dict[str, Any]] = Field(default_factory=list)
    lean_metrics_path: str | None = None
    lean_metric_names: list[str] = Field(default_factory=list)
    error_code: str | None = None
    stdout: str = ""
    stderr: str = ""
    artifacts: list[ArtifactInfo] = Field(default_factory=list)
    colab_script_path: str | None = None
    code_sha256: str = ""
    duration_ms: int = 0
    error: str | None = None


class LeanDiagnostic(BaseModel):
    severity: str  # "error" | "warning" | "info"
    line: int | None = None
    column: int | None = None
    message: str


class LeanVerificationResult(BaseModel):
    status: VerifierStatus
    passed: bool
    exit_code: int | None = None
    error_code: str | None = None
    metrics_bound: bool | None = None
    theorem_count: int | None = None
    cheat_tokens: list[str] = Field(default_factory=list)
    diagnostics: list[LeanDiagnostic] = Field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    install_hint: str | None = None
    code_sha256: str = ""
    duration_ms: int = 0
    error: str | None = None


class SessionRecord(BaseModel):
    session_id: str
    goal: str
    domain: str
    effort_level: EffortLevel
    state: SessionState = SessionState.INIT
    quantitative_targets: dict[str, Any] = Field(default_factory=dict)
    physical_constraints: list[str] = Field(default_factory=list)
    pareto_objective: dict[str, Any] | None = None
    deep_discovery: bool = False
    deep_discovery_state: dict[str, Any] = Field(default_factory=dict)
    baseline_rev: str | None = None
    baseline_metrics: dict[str, Any] = Field(default_factory=dict)
    anomaly_flags: list[dict[str, Any]] = Field(default_factory=list)
    iteration_count: int = 0
    current_hypothesis_rev: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    final_status: FinalReportStatus | None = None
    final_report_path: str | None = None
    two_phase_discovery: bool = False
    discovery_phase: str = "STANDARD"
    target_novelty_tier: int = 0
    achieved_novelty_tier: int | None = None
    novelty_audit_records: list[dict[str, Any]] = Field(default_factory=list)
    negative_results: list[dict[str, Any]] = Field(default_factory=list)
    min_trl: int | None = None


class StateErrorResponse(BaseModel):
    ok: bool = False
    error_code: str
    message: str
    session_id: str | None = None
    current_state: SessionState | None = None
    required_next_step: str
    details: dict[str, Any] = Field(default_factory=dict)


class FinalizeReportResult(BaseModel):
    ok: bool = True
    session_id: str
    status: FinalReportStatus
    state: SessionState = SessionState.FINALIZED
    hypothesis_rev: str | None = None
    iterations_used: int
    max_iterations: int
    summary_markdown: str
    failing_checks: list[str] = Field(default_factory=list)
    anomaly_justifications: dict[str, str] = Field(default_factory=dict)
    honesty_flags: list[str] = Field(default_factory=list)
    certification_label: str | None = None
    validation_scope: str | None = None
    open_physical_risks: list[dict[str, Any]] = Field(default_factory=list)
    trace_path: str
    dossier_html_path: str | None = None
    artifacts: list[ArtifactInfo] = Field(default_factory=list)
