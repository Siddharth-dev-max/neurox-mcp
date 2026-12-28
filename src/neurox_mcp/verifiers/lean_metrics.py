"""Deterministic Python -> Lean metric binding and server-side target checks."""

from __future__ import annotations

import math
import os
import re
import stat
from pathlib import Path
from typing import Any

from neurox_mcp.verifiers.visual_export import _safe_segment, resolve_artifacts_dir

LEAN_METRICS_FILENAME = "NeuroxMetrics.lean"

_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_CHECK_BOUND_KEYS: frozenset[str] = frozenset(
    {"value", "unit", "passed", "min", "max", "error"}
)
_DEF_IDENT_RE = re.compile(r"^\s*def\s+(m_[A-Za-z0-9_]+)\s*:", re.MULTILINE)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sanitize_ident(raw: str) -> str:
    cleaned = _NON_IDENT_RE.sub("_", raw.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    if not cleaned:
        cleaned = "metric"
    if cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    return cleaned


def _normalize_key(raw: str) -> str:
    return _MULTI_UNDERSCORE_RE.sub("_", _NON_IDENT_RE.sub("_", raw.strip().lower())).strip("_")


def _escape_lean_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def lean_metrics_path_for(
    session_id: str,
    hypothesis_rev: str,
    artifacts_dir: Path | str | None = None,
) -> Path:
    """Return the revision-scoped path for ``NeuroxMetrics.lean``."""
    root = resolve_artifacts_dir(artifacts_dir)
    return (
        root
        / _safe_segment(session_id, "session")
        / _safe_segment(hypothesis_rev, "rev")
        / LEAN_METRICS_FILENAME
    )


def flatten_numeric_metrics(metrics: dict[str, Any] | None) -> list[tuple[str, float]]:
    """Flatten nested metric dicts into ``(key, float_value)`` leaves.

    Unwraps ``neurox_check.check_bound`` wrapper dicts (containing ``value`` and
    subset of ``{value, unit, passed, min, max, error}``) so bound metrics bind
    directly under their metric name rather than ``<name>_value``.
    """
    out: list[tuple[str, float]] = []
    if not isinstance(metrics, dict):
        return out

    def _walk(prefix: str, obj: Any) -> None:
        if _is_finite_number(obj):
            out.append((prefix, float(obj)))
            return
        if not isinstance(obj, dict):
            return
        if "value" in obj and set(obj.keys()) <= _CHECK_BOUND_KEYS:
            inner = obj.get("value")
            if _is_finite_number(inner):
                out.append((prefix, float(inner)))
            return
        for key in sorted(obj.keys(), key=str):
            k_str = str(key).strip()
            if not k_str:
                continue
            child_key = f"{prefix}_{k_str}" if prefix else k_str
            _walk(child_key, obj[key])

    _walk("", metrics)
    return out


def generate_lean_metrics_file(
    metrics: dict[str, Any],
    *,
    session_id: str,
    hypothesis_rev: str,
    code_sha256: str,
    artifacts_dir: Path | str | None = None,
    fidelity: dict[str, Any] | None = None,
    adversarial_checks: list[dict[str, Any]] | None = None,
    pareto_optimization: list[dict[str, Any]] | None = None,
    robustness: list[dict[str, Any]] | None = None,
) -> tuple[Path, list[str]]:
    """Generate a read-only ``NeuroxMetrics.lean`` from verified Python metrics."""
    out_path = lean_metrics_path_for(session_id, hypothesis_rev, artifacts_dir=artifacts_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    leaves = list(flatten_numeric_metrics(metrics))
    existing_keys = {k for k, _ in leaves}

    # Export physics fidelity ladder metrics when declared.
    if isinstance(fidelity, dict) and fidelity:
        for f_key in (
            "rung",
            "grid_convergence_delta_pct",
            "cross_check_delta_pct",
            "cross_check_dofs",
            "cross_check_conservation_err_pct",
        ):
            val = fidelity.get(f_key)
            if _is_finite_number(val):
                out_key = "fidelity_rung" if f_key == "rung" else f_key
                if out_key not in existing_keys:
                    leaves.append((out_key, float(val)))
                    existing_keys.add(out_key)

    # Export adversarial worst-case corner metrics prefixed with adv_.
    if isinstance(adversarial_checks, list):
        for entry in adversarial_checks:
            if not isinstance(entry, dict):
                continue
            wc = entry.get("worst_case_metrics")
            if not isinstance(wc, dict):
                continue
            for wk, wv in flatten_numeric_metrics(wc):
                adv_key = f"adv_{wk}" if not wk.startswith("adv_") else wk
                if adv_key not in existing_keys:
                    leaves.append((adv_key, float(wv)))
                    existing_keys.add(adv_key)

    # Export global Pareto optimizer metrics (opt_evals, opt_seeds, opt_delta_hv_pct, opt_hv_seed_cv_pct).
    if isinstance(pareto_optimization, list) and pareto_optimization:
        total_opt = sum(
            float(e.get("total_evaluations") or 0.0)
            for e in pareto_optimization
            if isinstance(e, dict)
        )
        if "opt_evals" not in existing_keys:
            leaves.append(("opt_evals", total_opt))
            existing_keys.add("opt_evals")
        seed_counts = [
            float(e["n_seeds"])
            for e in pareto_optimization
            if isinstance(e, dict) and _is_finite_number(e.get("n_seeds"))
        ]
        if seed_counts and "opt_seeds" not in existing_keys:
            leaves.append(("opt_seeds", max(seed_counts)))
            existing_keys.add("opt_seeds")
        hv_cvs = [
            float(e["hv_seed_cv_pct"])
            for e in pareto_optimization
            if isinstance(e, dict) and _is_finite_number(e.get("hv_seed_cv_pct"))
        ]
        if hv_cvs and "opt_hv_seed_cv_pct" not in existing_keys:
            leaves.append(("opt_hv_seed_cv_pct", max(hv_cvs)))
            existing_keys.add("opt_hv_seed_cv_pct")
        hv_deltas = [
            float(e["delta_hv_pct"])
            for e in pareto_optimization
            if isinstance(e, dict) and _is_finite_number(e.get("delta_hv_pct"))
        ]
        if hv_deltas and "opt_delta_hv_pct" not in existing_keys:
            leaves.append(("opt_delta_hv_pct", min(hv_deltas)))
            existing_keys.add("opt_delta_hv_pct")

    # Export Monte Carlo UQ sample count & P99 values.
    if isinstance(robustness, list) and robustness:
        sample_counts = [
            float(e["n_samples"])
            for e in robustness
            if isinstance(e, dict) and _is_finite_number(e.get("n_samples"))
        ]
        if sample_counts and "mc_samples" not in existing_keys:
            leaves.append(("mc_samples", max(sample_counts)))
            existing_keys.add("mc_samples")
        for idx, e in enumerate(robustness):
            if not isinstance(e, dict) or not _is_finite_number(e.get("p99")):
                continue
            rname = _sanitize_ident(str(e.get("name") or f"r{idx}"))
            p99_key = f"mc_p99_{rname}"
            if p99_key not in existing_keys:
                leaves.append((p99_key, float(e["p99"])))
                existing_keys.add(p99_key)

    used_stems: dict[str, int] = {}
    metric_names: list[str] = []

    lines: list[str] = [
        "-- Auto-generated read-only metrics binding from verified Python run.",
        "-- Do not edit manually.",
        "namespace NeuroxMetrics",
        "",
        f'def python_code_sha256 : String := "{_escape_lean_string(code_sha256)}"',
        f'def hypothesis_rev : String := "{_escape_lean_string(hypothesis_rev)}"',
        "",
    ]

    for raw_key, value in leaves:
        base = _sanitize_ident(raw_key)
        count = used_stems.get(base, 0) + 1
        used_stems[base] = count
        stem = base if count == 1 else f"{base}_{count}"

        scaled = int(round(value * 1000.0))
        int_name = f"m_{stem}_x1000"
        if scaled < 0:
            lines.append(f"def {int_name} : Int := ({scaled} : Int)")
        else:
            lines.append(f"def {int_name} : Int := {scaled}")
        metric_names.append(f"NeuroxMetrics.{int_name}")

        if value >= 0.0:
            nat_val = abs(scaled)
            nat_name = f"m_{stem}_nat"
            lines.append(f"def {nat_name} : Nat := {nat_val}")
            metric_names.append(f"NeuroxMetrics.{nat_name}")

    lines.append("")
    lines.append("end NeuroxMetrics")
    lines.append("")

    if out_path.exists():
        os.chmod(out_path, stat.S_IWRITE | stat.S_IREAD)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(out_path, stat.S_IREAD)
    return out_path.resolve(), metric_names


def remove_lean_metrics_file(
    session_id: str,
    hypothesis_rev: str,
    *,
    artifacts_dir: Path | str | None = None,
) -> None:
    """Remove any existing ``NeuroxMetrics.lean`` for a revision (clearing read-only)."""
    path = lean_metrics_path_for(session_id, hypothesis_rev, artifacts_dir=artifacts_dir)
    if path.exists():
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        path.unlink(missing_ok=True)


def load_lean_metrics_block(
    session_id: str,
    hypothesis_rev: str,
    *,
    artifacts_dir: Path | str | None = None,
) -> tuple[str | None, Path | None, list[str]]:
    """Load an existing ``NeuroxMetrics.lean`` block and its exported metric names."""
    path = lean_metrics_path_for(session_id, hypothesis_rev, artifacts_dir=artifacts_dir)
    if not path.is_file():
        return None, None, []
    content = path.read_text(encoding="utf-8")
    names = [f"NeuroxMetrics.{m.group(1)}" for m in _DEF_IDENT_RE.finditer(content)]
    return content, path.resolve(), names


def _parse_numeric_target_spec(target_key: str, target_val: Any) -> tuple[str, float | None, float | None] | None:
    """Parse a target entry into ``(normalized_base_key, min_val, max_val)``."""
    norm_key = _normalize_key(target_key)
    if not norm_key:
        return None

    if isinstance(target_val, dict):
        min_raw = target_val.get("min")
        max_raw = target_val.get("max")
        min_val = float(min_raw) if _is_finite_number(min_raw) else None
        max_val = float(max_raw) if _is_finite_number(max_raw) else None
        if min_val is None and max_val is None:
            return None
        return norm_key, min_val, max_val

    if not _is_finite_number(target_val):
        return None
    num = float(target_val)
    tokens = norm_key.split("_")
    if len(tokens) >= 2 and tokens[-1] == "min":
        return "_".join(tokens[:-1]), num, None
    if len(tokens) >= 2 and tokens[-1] == "max":
        return "_".join(tokens[:-1]), None, num
    if "min" in tokens:
        idx = len(tokens) - 1 - tokens[::-1].index("min")
        base_tokens = tokens[:idx] + tokens[idx + 1 :]
        if base_tokens:
            return "_".join(base_tokens), num, None
    if "max" in tokens:
        idx = len(tokens) - 1 - tokens[::-1].index("max")
        base_tokens = tokens[:idx] + tokens[idx + 1 :]
        if base_tokens:
            return "_".join(base_tokens), None, num
    return None


def evaluate_quantitative_targets(
    metrics: dict[str, Any] | None,
    quantitative_targets: dict[str, Any] | None,
    *,
    anomaly_multiplier: float = 10.0,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Cross-check emitted numeric metrics against ``session.quantitative_targets``.

    Returns ``(target_violations, anomaly_flags)``.
    """
    if not quantitative_targets or not metrics:
        return [], []

    leaves = flatten_numeric_metrics(metrics)
    by_norm_key: dict[str, list[tuple[str, float]]] = {}
    for raw_key, value in leaves:
        norm = _normalize_key(raw_key)
        if norm:
            by_norm_key.setdefault(norm, []).append((raw_key, value))

    violations: list[str] = []
    anomaly_flags: list[dict[str, Any]] = []
    flagged_pairs: set[tuple[str, str]] = set()

    for target_key, target_val in quantitative_targets.items():
        parsed = _parse_numeric_target_spec(str(target_key), target_val)
        if parsed is None:
            continue
        base_key, min_val, max_val = parsed
        matches = by_norm_key.get(base_key, [])
        for metric_name, metric_val in matches:
            if min_val is not None and metric_val < min_val:
                violations.append(
                    f"SERVER_TARGET_VIOLATION: {metric_name} = {metric_val} "
                    f"< target '{target_key}' min {min_val}"
                )
            if max_val is not None and metric_val > max_val:
                violations.append(
                    f"SERVER_TARGET_VIOLATION: {metric_name} = {metric_val} "
                    f"> target '{target_key}' max {max_val}"
                )
            if (
                min_val is not None
                and min_val > 0.0
                and metric_val > anomaly_multiplier * min_val
            ):
                pair = (metric_name, str(target_key))
                if pair not in flagged_pairs:
                    flagged_pairs.add(pair)
                    ratio = metric_val / min_val
                    anomaly_flags.append(
                        {
                            "code": "ORDER_OF_MAGNITUDE_ANOMALY",
                            "metric": metric_name,
                            "target_key": str(target_key),
                            "value": metric_val,
                            "target_min": min_val,
                            "ratio": round(ratio, 3),
                            "message": (
                                f"Metric '{metric_name}' = {metric_val} exceeds target "
                                f"'{target_key}' min {min_val} by {ratio:.2f}x "
                                f"(>{anomaly_multiplier:g}x)."
                            ),
                        }
                    )

    return violations, anomaly_flags
