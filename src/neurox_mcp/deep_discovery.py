"""Pure helpers for Neurox v1.0.0 Deep Discovery & Optimization gates."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from neurox_mcp.verifiers.lean_metrics import (
    _parse_numeric_target_spec,
    evaluate_quantitative_targets,
    flatten_numeric_metrics,
)


def default_deep_discovery_state() -> dict[str, Any]:
    return {
        "evaluated_branches": {},
        "branch_fingerprints": {},
        "branch_history": {},
        "highest_fidelity_rung": 0,
        "adversarial_challenge": None,
        "adversarial_status": "NONE",
        "adversarial_result": None,
        "pareto_candidates": [],
        "pareto_frontier": [],
        "global_pareto_frontier": [],
        "branch_opt_evals": {},
        "total_opt_evals": 0,
        "branch_opt_seeds": {},
        "max_opt_seeds": 0,
        "branch_hv_seed_cv_pct": {},
        "hv_seed_cv_pct": None,
        "opt_delta_hv_pct": None,
        "max_mc_samples": 0,
        "cross_check_conservation_err_pct": None,
        "converged": False,
        "convergence_reason": None,
        "convergence_details": {},
        "physical_bounds": [],
        "scientia_records": [],
    }


def _round_sig(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        v = float(value)
        if not math.isfinite(v):
            return str(v)
        return float(f"{v:.6g}")
    if isinstance(value, dict):
        return {str(k): _round_sig(value[k]) for k in sorted(value.keys(), key=str)}
    if isinstance(value, (list, tuple)):
        return [_round_sig(x) for x in value]
    return str(value)


def compute_architecture_fingerprint(
    architecture: dict[str, Any] | None,
    provenance: list[dict[str, Any]] | None,
    metrics: dict[str, Any] | None,
) -> str:
    """Compute a deterministic normalized SHA-256 fingerprint for a branch design."""
    arch_clean = _round_sig(architecture or {}) if isinstance(architecture, dict) else {}
    prov_items: list[dict[str, Any]] = []
    for entry in provenance or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        prov_items.append(
            {
                "name": name,
                "value": _round_sig(entry.get("value")),
                "source_id": str(entry.get("source_id") or ""),
            }
        )
    prov_items.sort(key=lambda item: (item["name"], str(item["value"]), item["source_id"]))

    if arch_clean or prov_items:
        canonical = {"architecture": arch_clean, "provenance": prov_items}
    else:
        flat = sorted(
            ((k, _round_sig(v)) for k, v in flatten_numeric_metrics(metrics)),
            key=lambda pair: pair[0],
        )
        canonical = {"metrics_fallback": flat}

    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_adversarial_challenge(
    robustness: list[dict[str, Any]] | None,
    tornado_sensitivities: dict[str, Any] | None,
    quantitative_targets: dict[str, Any] | None,
    *,
    session_id: str,
    branch_id: str,
    hypothesis_rev: str,
) -> dict[str, Any]:
    """Generate a deterministic worst-case corner challenge from Tornado rankings."""
    # Map target direction per robustness output name when available.
    rob_meta: dict[str, dict[str, Any]] = {}
    for entry in robustness or []:
        if isinstance(entry, dict) and entry.get("name"):
            rob_meta[str(entry["name"])] = entry

    ranked: list[tuple[float, str, str, float, float, str]] = []
    for rob_name, t_map in (tornado_sensitivities or {}).items():
        if not isinstance(t_map, dict):
            continue
        meta = rob_meta.get(str(rob_name), {})
        t_min = meta.get("target_min")
        t_max = meta.get("target_max")
        for param_name, stats in t_map.items():
            if not isinstance(stats, dict):
                continue
            low_v = stats.get("low")
            high_v = stats.get("high")
            swing = stats.get("swing")
            if not (isinstance(low_v, (int, float)) and isinstance(high_v, (int, float))):
                continue
            swing_f = float(swing) if isinstance(swing, (int, float)) else abs(float(high_v) - float(low_v))
            if t_min is not None and t_max is None:
                direction = "low" if float(low_v) <= float(high_v) else "high"
            elif t_max is not None and t_min is None:
                direction = "high" if float(high_v) >= float(low_v) else "low"
            else:
                direction = "low" if float(low_v) <= float(high_v) else "high"
            ranked.append((swing_f, str(param_name), str(rob_name), float(low_v), float(high_v), direction))

    ranked.sort(key=lambda item: item[0], reverse=True)
    seen_params: set[str] = set()
    perturbations: list[dict[str, Any]] = []
    for swing_f, param_name, rob_name, low_v, high_v, direction in ranked:
        if param_name in seen_params:
            continue
        seen_params.add(param_name)
        pct = -10.0 if direction == "low" else 10.0
        perturbations.append(
            {
                "param": param_name,
                "source_metric": rob_name,
                "tornado_swing": round(swing_f, 6),
                "unfavorable_side": direction,
                "perturbation_pct": pct,
                "perturbation_rule": "±2σ or ±10% simultaneous worst-case shift",
            }
        )
        if len(perturbations) >= 3:
            break

    seed_material = json.dumps(
        {
            "session_id": session_id,
            "branch_id": branch_id,
            "rev": hypothesis_rev,
            "perturbations": perturbations,
            "targets": _round_sig(quantitative_targets or {}),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:10]
    challenge_id = f"adv_{digest}"

    return {
        "challenge_id": challenge_id,
        "issued_from_rev": hypothesis_rev,
        "branch_id": branch_id,
        "perturbations": perturbations,
        "worst_case_load_multiplier": 1.15,
        "instructions": (
            f"Re-verify branch '{branch_id}' with all listed parameters simultaneously "
            f"perturbed in their unfavorable directions (±2σ / ±10%) and a 1.15x load/"
            f"throttle multiplier, then call neurox_check.verify_adversarial("
            f"challenge_id='{challenge_id}', passed=..., worst_case_metrics={{...}}, "
            f"margin_summary='...')."
        ),
    }


def validate_adversarial_response(
    challenge: dict[str, Any] | None,
    adversarial_checks: list[dict[str, Any]] | None,
    quantitative_targets: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Validate script adversarial checks against the active server challenge."""
    if not challenge or not adversarial_checks:
        return "MISSING", None, None
    expected_id = str(challenge.get("challenge_id") or "").strip()
    matching = [
        entry
        for entry in adversarial_checks
        if isinstance(entry, dict) and str(entry.get("challenge_id") or "").strip() == expected_id
    ]
    if not matching:
        got_ids = [
            str(entry.get("challenge_id") or "")
            for entry in adversarial_checks
            if isinstance(entry, dict)
        ]
        return (
            "FAILED",
            None,
            f"ADVERSARIAL_CHALLENGE_FAILED: expected challenge_id='{expected_id}', got {got_ids}.",
        )

    latest = matching[-1]
    if latest.get("passed") is not True:
        return (
            "FAILED",
            latest,
            f"ADVERSARIAL_CHALLENGE_FAILED: '{expected_id}' reported failure: {latest.get('margin_summary') or 'failed'}.",
        )

    wc_metrics = latest.get("worst_case_metrics")
    if isinstance(wc_metrics, dict) and quantitative_targets:
        violations, _ = evaluate_quantitative_targets(wc_metrics, quantitative_targets)
        if violations:
            return (
                "FAILED",
                latest,
                f"ADVERSARIAL_CHALLENGE_FAILED: worst-case metrics violated hard targets: {'; '.join(violations)}",
            )

    return "PASSED", latest, None


def infer_pareto_objectives(
    pareto_objective: dict[str, Any] | None,
    quantitative_targets: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Return ``(minimize_keys, maximize_keys)`` from pareto_objective or targets."""
    if pareto_objective:
        mins = [str(k) for k in (pareto_objective.get("minimize") or []) if str(k).strip()]
        maxs = [str(k) for k in (pareto_objective.get("maximize") or []) if str(k).strip()]
        if mins or maxs:
            return mins, maxs

    mins = []
    maxs = []
    for target_key, target_val in (quantitative_targets or {}).items():
        parsed = _parse_numeric_target_spec(str(target_key), target_val)
        if parsed is None:
            continue
        base_key, min_val, max_val = parsed
        if max_val is not None and min_val is None and base_key not in mins:
            mins.append(base_key)
        elif min_val is not None and max_val is None and base_key not in maxs:
            maxs.append(base_key)
    return mins, maxs


def _dominates(
    cand_a: dict[str, Any],
    cand_b: dict[str, Any],
    minimize_keys: list[str],
    maximize_keys: list[str],
) -> bool:
    ma = dict(flatten_numeric_metrics(cand_a.get("metrics")))
    mb = dict(flatten_numeric_metrics(cand_b.get("metrics")))
    # Case-insensitive fallback lookup.
    ma_lo = {k.lower(): v for k, v in ma.items()}
    mb_lo = {k.lower(): v for k, v in mb.items()}
    compared = 0
    strictly_better = False
    for k in minimize_keys:
        va = ma.get(k, ma_lo.get(k.lower()))
        vb = mb.get(k, mb_lo.get(k.lower()))
        if va is None or vb is None:
            continue
        compared += 1
        if va > vb + 1e-12:
            return False
        if va < vb - 1e-12:
            strictly_better = True
    for k in maximize_keys:
        va = ma.get(k, ma_lo.get(k.lower()))
        vb = mb.get(k, mb_lo.get(k.lower()))
        if va is None or vb is None:
            continue
        compared += 1
        if va < vb - 1e-12:
            return False
        if va > vb + 1e-12:
            strictly_better = True
    return compared > 0 and strictly_better


def compute_pareto_frontier(
    candidates: list[dict[str, Any]],
    minimize_keys: list[str],
    maximize_keys: list[str],
) -> list[dict[str, Any]]:
    """Compute non-dominated Pareto frontier entries from verified candidates."""
    if not candidates:
        return []
    if not minimize_keys and not maximize_keys:
        return list(candidates)
    frontier: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        dominated = any(
            j != idx and _dominates(other, cand, minimize_keys, maximize_keys)
            for j, other in enumerate(candidates)
        )
        if not dominated:
            frontier.append(cand)
    return frontier


def merge_global_pareto_frontier(
    existing_frontier: list[dict[str, Any]],
    opt_runs: list[dict[str, Any]],
    *,
    branch_id: str,
    rev: str,
    minimize_keys: list[str],
    maximize_keys: list[str],
    max_points: int = 50,
) -> list[dict[str, Any]]:
    """Merge branch Pareto optimization points into a capped global non-dominated frontier."""
    pool: list[dict[str, Any]] = [
        dict(pt) for pt in (existing_frontier or []) if isinstance(pt, dict)
    ]
    seen_sigs: set[str] = {
        json.dumps(_round_sig(pt.get("metrics") or {}), sort_keys=True)
        for pt in pool
    }
    for run in opt_runs or []:
        if not isinstance(run, dict):
            continue
        r_branch = str(run.get("branch_id") or branch_id)
        pts = list(run.get("pareto_points") or [])
        if isinstance(run.get("knee_point"), dict):
            pts.append(run["knee_point"])
        for pt in pts:
            if not isinstance(pt, dict) or not isinstance(pt.get("metrics"), dict):
                continue
            sig = json.dumps(_round_sig(pt["metrics"]), sort_keys=True)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            pool.append(
                {
                    "branch_id": str(pt.get("branch_id") or r_branch),
                    "rev": rev,
                    "fingerprint": hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12],
                    "metrics": dict(pt["metrics"]),
                    "x": dict(pt.get("x") or {}),
                }
            )
    merged = compute_pareto_frontier(pool, minimize_keys, maximize_keys)
    if len(merged) > max_points:
        step = max(1, len(merged) // max_points)
        merged = merged[::step][:max_points]
    return merged


def check_numerical_convergence(
    history_metrics: list[dict[str, float]],
    minimize_keys: list[str],
    maximize_keys: list[str],
    tol_pct: float,
) -> tuple[bool, dict[str, Any]]:
    """Return True if the last two passing revisions on a branch moved <= tol_pct."""
    if len(history_metrics) < 2:
        return False, {"reason": "need at least 2 passing revisions on the winning branch"}
    prev = history_metrics[-2]
    curr = history_metrics[-1]

    tracked = [k for k in (minimize_keys + maximize_keys) if k in prev and k in curr]
    if not tracked:
        # Case-insensitive match fallback.
        prev_lo = {k.lower(): (k, v) for k, v in prev.items()}
        curr_lo = {k.lower(): (k, v) for k, v in curr.items()}
        for k in minimize_keys + maximize_keys:
            if k.lower() in prev_lo and k.lower() in curr_lo:
                tracked.append(k.lower())
        if tracked:
            deltas = {
                k: abs(curr_lo[k][1] - prev_lo[k][1]) / max(abs(prev_lo[k][1]), 1e-12) * 100.0
                for k in tracked
            }
            max_delta = max(deltas.values())
            return max_delta <= tol_pct, {
                "max_delta_pct": round(max_delta, 4),
                "tol_pct": tol_pct,
                "metric_deltas_pct": {k: round(v, 4) for k, v in deltas.items()},
            }
        shared = sorted(set(prev.keys()) & set(curr.keys()))
        if not shared:
            return False, {"reason": "no shared metrics between consecutive revisions"}
        tracked = shared

    deltas = {
        k: abs(curr[k] - prev[k]) / max(abs(prev[k]), 1e-12) * 100.0
        for k in tracked
    }
    max_delta = max(deltas.values())
    return max_delta <= tol_pct, {
        "max_delta_pct": round(max_delta, 4),
        "tol_pct": tol_pct,
        "metric_deltas_pct": {k: round(v, 4) for k, v in deltas.items()},
    }
