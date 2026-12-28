from __future__ import annotations

from neurox_mcp.models import EffortLevel, EffortPreset

EFFORT_PRESETS: dict[EffortLevel, EffortPreset] = {
    EffortLevel.LOW: EffortPreset(
        level=EffortLevel.LOW,
        max_iterations=2,
        min_grounding_sources=3,
        python_level="units_basic",
        lean_required=False,
        lean_recommended=False,
        lean_strict=False,
        max_branches=1,
        colab_handoff=False,
        unlimited_label=False,
        min_opt_evals=0,
        default_python_timeout_sec=30,
        min_mc_samples=0,
    ),
    EffortLevel.MEDIUM: EffortPreset(
        level=EffortLevel.MEDIUM,
        max_iterations=4,
        min_grounding_sources=6,
        python_level="units_sympy_bounds",
        lean_required=False,
        lean_recommended=True,
        lean_strict=False,
        max_branches=1,
        colab_handoff=False,
        unlimited_label=False,
        min_opt_evals=0,
        default_python_timeout_sec=60,
        min_mc_samples=0,
    ),
    EffortLevel.HIGH: EffortPreset(
        level=EffortLevel.HIGH,
        max_iterations=8,
        min_grounding_sources=10,
        python_level="full_scipy",
        lean_required=True,
        lean_recommended=True,
        lean_strict=False,
        max_branches=2,
        colab_handoff=False,
        unlimited_label=False,
        min_opt_evals=0,
        default_python_timeout_sec=120,
        min_mc_samples=100,
    ),
    EffortLevel.EXTRA_HIGH: EffortPreset(
        level=EffortLevel.EXTRA_HIGH,
        max_iterations=15,
        min_grounding_sources=15,
        python_level="full_sensitivity_sweep",
        lean_required=True,
        lean_recommended=True,
        lean_strict=False,
        max_branches=3,
        colab_handoff=False,
        unlimited_label=False,
        min_distinct_branches=2,
        min_fidelity_rung=2,
        adversarial_stress_required=True,
        min_pareto_points=2,
        convergence_tol_pct=1.0,
        min_opt_evals=200,
        min_opt_seeds=1,
        default_python_timeout_sec=180,
        min_mc_samples=250,
    ),
    EffortLevel.MAX: EffortPreset(
        level=EffortLevel.MAX,
        max_iterations=30,
        min_grounding_sources=25,
        python_level="full_sweep_material_audit",
        lean_required=True,
        lean_recommended=True,
        lean_strict=True,
        max_branches=5,
        colab_handoff=False,
        unlimited_label=False,
        min_distinct_branches=3,
        min_fidelity_rung=2,
        adversarial_stress_required=True,
        min_pareto_points=3,
        convergence_tol_pct=0.5,
        min_opt_evals=500,
        min_opt_seeds=2,
        default_python_timeout_sec=240,
        min_mc_samples=500,
    ),
    EffortLevel.ULTRA: EffortPreset(
        level=EffortLevel.ULTRA,
        max_iterations=100,
        min_grounding_sources=30,
        python_level="exhaustive_sweep_colab",
        lean_required=True,
        lean_recommended=True,
        lean_strict=True,
        max_branches=None,
        colab_handoff=True,
        unlimited_label=True,
        min_distinct_branches=4,
        min_fidelity_rung=3,
        adversarial_stress_required=True,
        min_pareto_points=4,
        convergence_tol_pct=0.5,
        min_opt_evals=2000,
        min_opt_seeds=3,
        default_python_timeout_sec=300,
        min_mc_samples=2500,
    ),
}

_ALIASES: dict[str, EffortLevel] = {
    "low": EffortLevel.LOW,
    "medium": EffortLevel.MEDIUM,
    "med": EffortLevel.MEDIUM,
    "high": EffortLevel.HIGH,
    "extra high": EffortLevel.EXTRA_HIGH,
    "extra_high": EffortLevel.EXTRA_HIGH,
    "extra-high": EffortLevel.EXTRA_HIGH,
    "extrahigh": EffortLevel.EXTRA_HIGH,
    "xhigh": EffortLevel.EXTRA_HIGH,
    "max": EffortLevel.MAX,
    "ultra": EffortLevel.ULTRA,
}


def parse_effort_level(value: EffortLevel | str) -> EffortLevel:
    if isinstance(value, EffortLevel):
        return value
    key = value.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(
        f"Invalid effort_level {value!r}. Expected one of: "
        + ", ".join(level.value for level in EffortLevel)
    )


def get_effort_preset(value: EffortLevel | str) -> EffortPreset:
    return EFFORT_PRESETS[parse_effort_level(value)]
