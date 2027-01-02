"""Standalone scientific assertion helper copied into the Neurox Python sandbox.

Zero ``neurox_mcp`` imports are allowed in this module so it executes cleanly
inside isolated temporary directories and exported Colab scripts.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
from typing import Any, Callable

import pint

ureg = pint.UnitRegistry()

NEUROX_RESULT_PREFIX = "NEUROX_RESULT:"

_metrics: dict[str, Any] = {}
_failures: list[str] = []
_provenance: list[dict[str, Any]] = []
_conservation: list[dict[str, Any]] = []
_monotonicity: list[dict[str, Any]] = []
_eos_checks: list[dict[str, Any]] = []
_robustness: list[dict[str, Any]] = []
_tornado_sensitivities: dict[str, dict[str, dict[str, float]]] = {}
_offdesign_checks: list[dict[str, Any]] = []
_domain_checks: list[dict[str, Any]] = []
_architecture: dict[str, Any] = {}
_fidelity: dict[str, Any] = {}
_adversarial_checks: list[dict[str, Any]] = []
_physical_bounds: list[dict[str, Any]] = []
_pareto_optimizations: list[dict[str, Any]] = []
_scientia_records: list[dict[str, Any]] = []
_bom_checks: list[dict[str, Any]] = []
_loss_budget_checks: list[dict[str, Any]] = []
_envelope_checks: list[dict[str, Any]] = []
_material_trl_records: list[dict[str, Any]] = []


def reset_checks() -> None:
    """Clear accumulated metrics, provenance, sanity checks, and failure messages."""
    _metrics.clear()
    _failures.clear()
    _provenance.clear()
    _conservation.clear()
    _monotonicity.clear()
    _eos_checks.clear()
    _robustness.clear()
    _tornado_sensitivities.clear()
    _offdesign_checks.clear()
    _domain_checks.clear()
    _architecture.clear()
    _fidelity.clear()
    _adversarial_checks.clear()
    _physical_bounds.clear()
    _pareto_optimizations.clear()
    _scientia_records.clear()
    _bom_checks.clear()
    _loss_budget_checks.clear()
    _envelope_checks.clear()
    _material_trl_records.clear()


def declare_architecture(
    topology_name: str,
    key_choices: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Declare branch architecture metadata used for duplicate-clone detection."""
    clean_name = str(topology_name or "").strip() or "unspecified"
    entry: dict[str, Any] = {
        "topology_name": clean_name,
        "key_choices": _sanitize_for_json(key_choices or {}),
    }
    _architecture.clear()
    _architecture.update(entry)
    print(f"[PASS] Architecture declared: {clean_name}")
    return entry


def declare_fidelity(
    rung: int,
    method: str,
    discretization_nodes: int | None = None,
    grid_convergence_delta_pct: float | None = None,
    cross_check_solver: str | None = None,
    cross_check_delta_pct: float | None = None,
    cross_check_order: str | None = None,
    cross_check_dofs: int | None = None,
    cross_check_conservation_err_pct: float | None = None,
    cross_check_refinement_deltas_pct: list[float] | None = None,
) -> dict[str, Any]:
    """Declare physics fidelity rung (1..3) and validate convergence thresholds."""
    try:
        rung_int = int(rung)
    except Exception:
        rung_int = -1
    clean_method = str(method or "").strip()
    errs: list[str] = []

    if rung_int not in (1, 2, 3):
        errs.append(f"FIDELITY_INVALID: rung must be 1, 2, or 3 (got {rung!r}).")

    nodes_int: int | None = None
    grid_pct: float | None = None
    cross_solver_clean = str(cross_check_solver or "").strip() or None
    cross_pct: float | None = None
    cross_order_clean = str(cross_check_order or "").strip() or None
    cross_dofs_int: int | None = None
    cross_cons_pct: float | None = None
    cross_ref_deltas: list[float] | None = None

    if discretization_nodes is not None:
        try:
            nodes_int = int(discretization_nodes)
        except Exception:
            errs.append(f"GRID_CONVERGENCE_FAILED: invalid discretization_nodes={discretization_nodes!r}.")
    if grid_convergence_delta_pct is not None:
        try:
            grid_pct = float(grid_convergence_delta_pct)
        except Exception:
            errs.append(
                f"GRID_CONVERGENCE_FAILED: invalid grid_convergence_delta_pct={grid_convergence_delta_pct!r}."
            )
    if cross_check_delta_pct is not None:
        try:
            cross_pct = float(cross_check_delta_pct)
        except Exception:
            errs.append(
                f"CROSS_CHECK_DIVERGENCE: invalid cross_check_delta_pct={cross_check_delta_pct!r}."
            )
    if cross_check_dofs is not None:
        try:
            cross_dofs_int = int(cross_check_dofs)
            if cross_dofs_int < 0:
                errs.append(
                    f"CROSS_CHECK_DIVERGENCE: cross_check_dofs must be >= 0 (got {cross_dofs_int})."
                )
        except Exception:
            errs.append(
                f"CROSS_CHECK_DIVERGENCE: invalid cross_check_dofs={cross_check_dofs!r}."
            )
    if cross_check_conservation_err_pct is not None:
        try:
            cross_cons_pct = float(cross_check_conservation_err_pct)
        except Exception:
            errs.append(
                "CROSS_CHECK_CONSERVATION_FAILED: invalid "
                f"cross_check_conservation_err_pct={cross_check_conservation_err_pct!r}."
            )
        else:
            if not math.isfinite(cross_cons_pct) or cross_cons_pct < 0.0 or cross_cons_pct > 0.1:
                errs.append(
                    "CROSS_CHECK_CONSERVATION_FAILED: cross-check requires "
                    f"0 <= cross_check_conservation_err_pct <= 0.1 (got {cross_cons_pct})."
                )
    if cross_check_refinement_deltas_pct is not None:
        try:
            cross_ref_deltas = [float(x) for x in cross_check_refinement_deltas_pct]
        except Exception:
            errs.append(
                "CROSS_CHECK_DIVERGENCE: invalid cross_check_refinement_deltas_pct="
                f"{cross_check_refinement_deltas_pct!r}."
            )

    if rung_int >= 2:
        if nodes_int is None or nodes_int < 20:
            errs.append(
                f"GRID_CONVERGENCE_FAILED: rung {rung_int} requires discretization_nodes >= 20 "
                f"(got {nodes_int})."
            )
        if grid_pct is None or not math.isfinite(grid_pct) or grid_pct < 0.0 or grid_pct > 1.0:
            errs.append(
                f"GRID_CONVERGENCE_FAILED: rung {rung_int} requires 0 <= grid_convergence_delta_pct <= 1.0 "
                f"(got {grid_pct})."
            )

    if rung_int >= 3:
        if not cross_solver_clean:
            errs.append(
                "CROSS_CHECK_DIVERGENCE: rung 3 requires a non-empty cross_check_solver name."
            )
        if cross_pct is None or not math.isfinite(cross_pct) or cross_pct < 0.0 or cross_pct > 5.0:
            errs.append(
                f"CROSS_CHECK_DIVERGENCE: rung 3 requires 0 <= cross_check_delta_pct <= 5.0 "
                f"(got {cross_pct})."
            )

    passed = len(errs) == 0
    rec: dict[str, Any] = {
        "rung": rung_int,
        "method": clean_method,
        "discretization_nodes": nodes_int,
        "grid_convergence_delta_pct": grid_pct,
        "cross_check_solver": cross_solver_clean,
        "cross_check_delta_pct": cross_pct,
        "cross_check_order": cross_order_clean,
        "cross_check_dofs": cross_dofs_int,
        "cross_check_conservation_err_pct": cross_cons_pct,
        "cross_check_refinement_deltas_pct": cross_ref_deltas,
        "passed": passed,
        "errors": errs,
    }
    _fidelity.clear()
    _fidelity.update(rec)
    if passed:
        print(f"[PASS] Fidelity rung {rung_int}: {clean_method}")
    else:
        _failures.extend(errs)
        for msg in errs:
            print(f"[FAIL] {msg}")
    return rec


def verify_adversarial(
    challenge_id: str,
    passed: bool,
    worst_case_metrics: dict[str, float],
    margin_summary: str,
) -> dict[str, Any]:
    """Record verification of a server-issued adversarial corner challenge."""
    clean_id = str(challenge_id or "").strip()
    is_pass = bool(passed) and bool(clean_id)
    summary_clean = str(margin_summary or "").strip()
    rec: dict[str, Any] = {
        "challenge_id": clean_id,
        "passed": is_pass,
        "worst_case_metrics": _sanitize_for_json(worst_case_metrics or {}),
        "margin_summary": summary_clean,
    }
    _adversarial_checks.append(rec)
    if is_pass:
        print(f"[PASS] Adversarial challenge '{clean_id}': {summary_clean}")
    else:
        msg = (
            f"ADVERSARIAL_CHALLENGE_FAILED: '{clean_id}': "
            f"{summary_clean or 'worst-case corner failed'}"
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return rec


def declare_physical_bound(
    metric: str,
    bound_name: str,
    bound_value: float,
    margin_pct: float,
    source_id: str,
) -> dict[str, Any]:
    """Declare a grounded physical ceiling justifying optimization convergence."""
    clean_source = str(source_id or "").strip()
    clean_metric = str(metric or "").strip()
    clean_bound = str(bound_name or "").strip()
    try:
        b_val = float(bound_value)
        m_pct = float(margin_pct)
    except Exception as exc:
        msg = f"UNGROUNDED_PARAMETER: physical bound '{clean_bound}' has invalid numeric values ({exc})."
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return {"metric": clean_metric, "bound_name": clean_bound, "grounded": False, "error": msg}

    if not clean_source:
        msg = f"UNGROUNDED_PARAMETER: physical bound '{clean_bound}' is missing a source_id."
        rec = {
            "metric": clean_metric,
            "bound_name": clean_bound,
            "bound_value": b_val,
            "margin_pct": m_pct,
            "source_id": None,
            "grounded": False,
            "error": msg,
        }
        _physical_bounds.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    allowed, load_error = _load_grounding_source_ids()
    if load_error is not None:
        msg = f"UNGROUNDED_PARAMETER: physical bound '{clean_bound}' ({clean_source}): {load_error}"
        rec = {
            "metric": clean_metric,
            "bound_name": clean_bound,
            "bound_value": b_val,
            "margin_pct": m_pct,
            "source_id": clean_source,
            "grounded": False,
            "error": load_error,
        }
        _physical_bounds.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    if allowed is not None and clean_source not in allowed:
        msg = (
            f"UNGROUNDED_PARAMETER: physical bound '{clean_bound}' cites source_id "
            f"'{clean_source}', which is not in the session's grounded cache."
        )
        rec = {
            "metric": clean_metric,
            "bound_name": clean_bound,
            "bound_value": b_val,
            "margin_pct": m_pct,
            "source_id": clean_source,
            "grounded": False,
            "error": "source_id not in session grounding cache",
        }
        _physical_bounds.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    grounded_flag: bool | None = True if allowed is not None else None
    rec = {
        "metric": clean_metric,
        "bound_name": clean_bound,
        "bound_value": b_val,
        "margin_pct": m_pct,
        "source_id": clean_source,
        "grounded": grounded_flag,
    }
    _physical_bounds.append(rec)
    print(
        f"[PASS] Physical bound '{clean_bound}' on {clean_metric}: "
        f"{b_val} (margin={m_pct:.2f}%, source_id={clean_source!r})"
    )
    return rec


def _norm_material_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())


def get_material(name: str, T_K: float | None = None) -> dict[str, Any]:
    """Load/interpolate a curated material from ``NEUROX_STANDARDS_PATH`` and record provenance."""
    std_path = os.environ.get("NEUROX_STANDARDS_PATH", "").strip()
    if not std_path:
        msg = f"UNGROUNDED_PARAMETER: get_material('{name}'): NEUROX_STANDARDS_PATH is not set."
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return {"ok": False, "error": msg}

    try:
        with open(std_path, "r", encoding="utf-8") as fh:
            db = json.load(fh)
    except Exception as exc:
        msg = f"UNGROUNDED_PARAMETER: get_material('{name}'): failed to read standards DB ({exc})."
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return {"ok": False, "error": msg}

    alloys = db.get("alloys") or {}
    semis = db.get("semiconductors") or {}
    all_recs = {**alloys, **semis}
    alias_map = db.get("alias_map") or {}
    key = alias_map.get(_norm_material_name(name))
    if key is None or key not in all_recs:
        msg = f"MATERIAL_NOT_FOUND: '{name}' is not in standards_db."
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return {"ok": False, "error": msg}

    rec = dict(all_recs[key])
    out: dict[str, Any] = dict(rec)
    out["ok"] = True
    source_id = str(rec.get("source_id") or "")

    if T_K is not None and "curve" in rec:
        t_val = float(T_K)
        pts = sorted(rec["curve"], key=lambda row: float(row["T_K"]))
        t_min, t_max = float(pts[0]["T_K"]), float(pts[-1]["T_K"])
        t_clamped = max(t_min, min(t_max, t_val))
        interp: dict[str, float] = dict(pts[0])
        for idx in range(len(pts) - 1):
            lo, hi = pts[idx], pts[idx + 1]
            t0, t1 = float(lo["T_K"]), float(hi["T_K"])
            if t0 <= t_clamped <= t1:
                frac = (t_clamped - t0) / max(t1 - t0, 1e-12)
                interp = {"T_K": float(t_clamped)}
                for col in lo:
                    if col != "T_K":
                        interp[col] = round(
                            float(lo[col]) + frac * (float(hi[col]) - float(lo[col])), 6
                        )
                break
        out.update(interp)
        out["requested_T_K"] = t_val
        out["out_of_range"] = bool(t_val < t_min or t_val > t_max)
        out["exceeds_T_max_reusable"] = bool(t_val > float(rec["T_max_reusable_K"]))

    _provenance.append(
        {
            "name": f"material:{key}",
            "value": float(T_K) if T_K is not None else 300.0,
            "unit": "K",
            "source_id": source_id,
            "standard_ref": rec.get("standard_ref"),
            "grounded": True,
        }
    )
    print(f"[PASS] material {key} loaded (source_id={source_id!r})")
    return out


def _rankdata(arr: Any) -> Any:
    import numpy as np

    try:
        from scipy.stats import rankdata

        return rankdata(arr)
    except ImportError:
        order = np.argsort(arr)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(arr) + 1, dtype=float)
        return ranks


def _spearman_corr(x: Any, y: Any) -> float:
    import numpy as np

    rx = _rankdata(np.asarray(x, dtype=float))
    ry = _rankdata(np.asarray(y, dtype=float))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-18:
        return 0.0
    return float(np.clip(np.sum(rx * ry) / denom, -1.0, 1.0))


def check_robustness(
    name: str,
    eval_fn: Callable[[dict[str, float]], float] | None,
    nominal_params: dict[str, float],
    rel_uncertainties: dict[str, float],
    target_min: float | None = None,
    target_max: float | None = None,
    n_samples: int = 24,
    seed: int = 42,
    batch_eval_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic Latin-Hypercube sampling + Spearman rank corr + OAT Tornado."""
    import numpy as np

    n = max(4, int(n_samples))
    rng = np.random.default_rng(int(seed))
    nom_dict = {str(k): float(v) for k, v in nominal_params.items()}
    keys = list(nom_dict.keys())

    # Build stratified LHS grid in [-1, 1] for each uncertain parameter.
    lhs_cols: dict[str, np.ndarray] = {}
    sample_matrix: dict[str, np.ndarray] = {}
    for k in keys:
        u = abs(float(rel_uncertainties.get(k, 0.0)))
        if u <= 0.0:
            lhs_cols[k] = np.zeros(n, dtype=float)
            sample_matrix[k] = np.full(n, nom_dict[k], dtype=float)
            continue
        edges = np.linspace(-1.0, 1.0, n + 1)
        points = rng.uniform(edges[:-1], edges[1:])
        rng.shuffle(points)
        lhs_cols[k] = points * u
        sample_matrix[k] = nom_dict[k] * (1.0 + lhs_cols[k])

    try:
        if batch_eval_fn is not None:
            nom_vec = {k: np.array([nom_dict[k]], dtype=float) for k in keys}
            nominal_val = float(np.asarray(batch_eval_fn(nom_vec), dtype=float).ravel()[0])
            arr = np.asarray(batch_eval_fn(sample_matrix), dtype=float).ravel()
            if arr.shape[0] != n:
                raise ValueError(f"batch_eval_fn returned {arr.shape[0]} values, expected {n}.")
        else:
            if eval_fn is None:
                raise ValueError("Provide either eval_fn or batch_eval_fn.")
            nominal_val = float(eval_fn(dict(nom_dict)))
            samples = [
                float(eval_fn({k: float(sample_matrix[k][idx]) for k in keys}))
                for idx in range(n)
            ]
            arr = np.asarray(samples, dtype=float)
    except Exception as exc:
        msg = f"ROBUSTNESS_FAILURE: {name}: eval raised {type(exc).__name__}: {exc}"
        rec = {"name": name, "passed": False, "error": str(exc)}
        _robustness.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    finite_mask = np.isfinite(arr)
    if not np.all(finite_mask) or not math.isfinite(nominal_val):
        msg = f"ROBUSTNESS_FAILURE: {name}: non-finite output encountered."
        rec = {"name": name, "nominal": str(nominal_val), "passed": False, "error": msg}
        _robustness.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    min_val = float(np.min(arr))
    p05 = float(np.percentile(arr, 5))
    median = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_val = float(np.max(arr))

    ok_mask = np.ones(n, dtype=bool)
    if target_min is not None:
        ok_mask &= arr >= float(target_min)
    if target_max is not None:
        ok_mask &= arr <= float(target_max)
    pass_rate = float(np.mean(ok_mask))

    spearman: dict[str, float] = {}
    tornado: dict[str, dict[str, float]] = {}
    for k in keys:
        u = abs(float(rel_uncertainties.get(k, 0.0)))
        if u <= 0.0:
            continue
        spearman[k] = round(_spearman_corr(sample_matrix[k], arr), 4)
        low_p = dict(nom_dict)
        high_p = dict(nom_dict)
        low_p[k] = nom_dict[k] * (1.0 - u)
        high_p[k] = nom_dict[k] * (1.0 + u)
        if batch_eval_fn is not None:
            pair_mat = {
                pk: np.array([low_p[pk], high_p[pk]], dtype=float)
                for pk in keys
            }
            pair_out = np.asarray(batch_eval_fn(pair_mat), dtype=float).ravel()
            low_v, high_v = float(pair_out[0]), float(pair_out[1])
        else:
            assert eval_fn is not None
            low_v = float(eval_fn(low_p))
            high_v = float(eval_fn(high_p))
        tornado[k] = {
            "low": low_v,
            "high": high_v,
            "swing": abs(high_v - low_v),
        }

    violations: list[str] = []
    if target_min is not None and p05 < float(target_min):
        violations.append(f"p05={p05:.6g} < target_min={float(target_min):.6g}")
    if target_max is not None and p95 > float(target_max):
        violations.append(f"p95={p95:.6g} > target_max={float(target_max):.6g}")

    passed = len(violations) == 0
    rec = {
        "name": name,
        "nominal": nominal_val,
        "min": min_val,
        "p05": p05,
        "median": median,
        "p50": median,
        "p95": p95,
        "p99": p99,
        "max": max_val,
        "pass_rate": round(pass_rate, 4),
        "n_samples": n,
        "seed": int(seed),
        "target_min": float(target_min) if target_min is not None else None,
        "target_max": float(target_max) if target_max is not None else None,
        "spearman_rank_corr": spearman,
        "tornado": tornado,
        "passed": passed,
    }
    _robustness.append(rec)
    _tornado_sensitivities[name] = tornado
    if passed:
        print(
            f"[PASS] Robustness {name}: n={n}, nom={nominal_val:.4g}, p05={p05:.4g}, "
            f"p95={p95:.4g}, p99={p99:.4g}, pass_rate={pass_rate:.1%}"
        )
    else:
        msg = f"ROBUSTNESS_FAILURE: {name}: " + "; ".join(violations)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return rec


def _compute_hypervolume_min(pts_norm: Any, ref: Any) -> float:
    """Compute Hypervolume in minimization-aligned normalized coordinates."""
    import numpy as np

    arr = np.asarray(pts_norm, dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    dim = arr.shape[1]
    ref_arr = np.asarray(ref, dtype=float)
    valid = np.all(arr <= ref_arr, axis=1)
    arr = arr[valid]
    if arr.shape[0] == 0:
        return 0.0
    if dim == 1:
        return float(max(0.0, ref_arr[0] - float(np.min(arr[:, 0]))))
    if dim == 2:
        order = np.argsort(arr[:, 0])
        pts = arr[order]
        hv = 0.0
        best_y = float(ref_arr[1])
        for i in range(pts.shape[0]):
            x_i = float(pts[i, 0])
            y_i = float(pts[i, 1])
            if y_i < best_y:
                hv += (float(ref_arr[0]) - x_i) * (best_y - y_i)
                best_y = y_i
        return float(max(0.0, hv))
    # Fast exact-enough deterministic MC hypervolume for 3D+.
    rng = np.random.default_rng(1337)
    box_vol = float(np.prod(np.maximum(ref_arr, 1e-12)))
    mc_pts = rng.uniform(0.0, ref_arr, size=(2000, dim))
    dominated = np.zeros(mc_pts.shape[0], dtype=bool)
    for row in arr:
        dominated |= np.all(row <= mc_pts, axis=1)
        if np.all(dominated):
            break
    return float(box_vol * float(np.mean(dominated)))


def optimize_pareto(
    evaluate_fn: Callable[[Any], dict[str, float]] | None,
    bounds: dict[str, tuple[float, float]] | list[tuple[float, float]],
    objectives: dict[str, str],
    constraints: dict[str, dict[str, float]] | None = None,
    budget: int = 2000,
    n_weights: int = 5,
    seed: int = 42,
    branch_id: str | None = None,
    batch_eval_fn: Callable[[Any], dict[str, Any]] | None = None,
    n_seeds: int = 1,
) -> dict[str, Any]:
    """Run LHS + multi-weight DE/rand/1/bin (+ optional Nelder-Mead knee polish).

    Supports optional vectorized ``batch_eval_fn(X)`` accepting an ``(N, D)``
    NumPy matrix (in ``bounds`` order) and returning ``{metric: length-N array}``,
    plus independent multi-seed execution via ``n_seeds`` for Hypervolume CV
    repeatability reporting.
    """
    import numpy as np

    if evaluate_fn is None and batch_eval_fn is None:
        raise ValueError("Provide either evaluate_fn or batch_eval_fn.")

    is_dict_bounds = isinstance(bounds, dict)
    if is_dict_bounds:
        param_names = [str(k) for k in bounds.keys()]
        lo = np.array([float(bounds[k][0]) for k in bounds.keys()], dtype=float)
        hi = np.array([float(bounds[k][1]) for k in bounds.keys()], dtype=float)
    else:
        param_names = [f"x{i}" for i in range(len(bounds))]
        lo = np.array([float(b[0]) for b in bounds], dtype=float)
        hi = np.array([float(b[1]) for b in bounds], dtype=float)

    dim = len(param_names)
    if dim == 0 or np.any(hi <= lo):
        raise ValueError("bounds must be non-empty with high > low for every dimension.")
    raw_span = hi - lo
    safe_span = np.where(raw_span > 0.0, raw_span, 1.0)

    def _to_unit(x: Any) -> Any:
        arr = np.asarray(x, dtype=float)
        u = (arr - lo) / safe_span
        return np.where(raw_span > 0.0, np.clip(u, 0.0, 1.0), 0.0)

    def _from_unit(u: Any) -> Any:
        u_clip = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return np.clip(lo + u_clip * raw_span, lo, hi)

    obj_keys = [str(k) for k in objectives.keys()]
    if not obj_keys:
        raise ValueError("objectives must specify at least one metric.")
    obj_signs = np.array(
        [1.0 if str(objectives[k]).strip().lower().startswith("min") else -1.0 for k in obj_keys],
        dtype=float,
    )
    max_budget = max(20, int(budget))
    seeds_count = max(1, int(n_seeds))
    is_vectorized = batch_eval_fn is not None
    if max_budget >= 20 * seeds_count:
        base_b, rem_b = divmod(max_budget, seeds_count)
        seed_budgets = [base_b + (1 if k < rem_b else 0) for k in range(seeds_count)]
    else:
        per_b = max(12, max_budget // seeds_count)
        seed_budgets = [per_b for _ in range(seeds_count)]

    def _constraint_violation(metrics: dict[str, Any]) -> float:
        if not constraints:
            return 0.0
        viol = 0.0
        for cname, spec in constraints.items():
            if not isinstance(spec, dict):
                continue
            raw_v = metrics.get(cname)
            if raw_v is None or isinstance(raw_v, bool) or not math.isfinite(float(raw_v)):
                return 1e6
            fv = float(raw_v)
            if spec.get("min") is not None and fv < float(spec["min"]):
                scale = max(abs(float(spec["min"])), 1.0)
                viol += (float(spec["min"]) - fv) / scale
            if spec.get("max") is not None and fv > float(spec["max"]):
                scale = max(abs(float(spec["max"])), 1.0)
                viol += (fv - float(spec["max"])) / scale
        return float(viol)

    def _build_record(xc: Any, clean_metrics: dict[str, float]) -> dict[str, Any] | None:
        f_vec = []
        for ok in obj_keys:
            if ok not in clean_metrics:
                return None
            f_vec.append(clean_metrics[ok])
        f_arr = np.asarray(f_vec, dtype=float)
        if not np.all(np.isfinite(f_arr)):
            return None
        viol = _constraint_violation(clean_metrics)
        return {
            "x": {param_names[i]: float(xc[i]) for i in range(dim)},
            "x_vec": xc,
            "u_vec": _to_unit(xc),
            "metrics": clean_metrics,
            "f_aligned": f_arr * obj_signs,
            "violation": viol,
            "feasible": viol <= 1e-12,
        }

    def _extract_frontier(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        feas = [r for r in recs if r["feasible"]]
        if not feas:
            return []
        f_mat = np.vstack([r["f_aligned"] for r in feas])
        n_f = f_mat.shape[0]
        is_dom = np.zeros(n_f, dtype=bool)
        for i in range(n_f):
            if is_dom[i]:
                continue
            fi = f_mat[i]
            better_or_eq = np.all(f_mat <= fi + 1e-12, axis=1)
            strictly = np.any(f_mat < fi - 1e-12, axis=1)
            dominators = better_or_eq & strictly
            dominators[i] = False
            if np.any(dominators):
                is_dom[i] = True
        return [feas[i] for i in range(n_f) if not is_dom[i]]

    def _hv_for_recs(recs: list[dict[str, Any]], norm_lo: Any, norm_span: Any) -> float:
        fr = _extract_frontier(recs)
        if not fr:
            return 0.0
        pts_norm = np.vstack([(r["f_aligned"] - norm_lo) / norm_span for r in fr])
        ref = np.full(len(obj_keys), 1.1, dtype=float)
        return _compute_hypervolume_min(pts_norm, ref)

    def _run_single_seed(seed_val: int, seed_budget: int) -> tuple[list[dict[str, Any]], int, float]:
        rng = np.random.default_rng(int(seed_val))
        eval_records: list[dict[str, Any]] = []
        hv_history: list[float] = []
        s_evals = 0

        def _eval_vec(x: Any) -> dict[str, Any] | None:
            nonlocal s_evals
            if s_evals >= seed_budget:
                return None
            xc = np.clip(np.asarray(x, dtype=float), lo, hi)
            if batch_eval_fn is not None:
                res_list = _eval_batch(xc.reshape(1, dim))
                return res_list[0] if res_list else None
            arg: Any = {param_names[i]: float(xc[i]) for i in range(dim)} if is_dict_bounds else xc.copy()
            s_evals += 1
            try:
                assert evaluate_fn is not None
                raw_metrics = evaluate_fn(arg)
            except Exception:
                return None
            if not isinstance(raw_metrics, dict):
                return None
            clean_metrics: dict[str, float] = {}
            for mk, mv in raw_metrics.items():
                if isinstance(mv, (int, float)) and not isinstance(mv, bool) and math.isfinite(float(mv)):
                    clean_metrics[str(mk)] = float(mv)
            rec = _build_record(xc, clean_metrics)
            if rec is not None:
                eval_records.append(rec)
            return rec

        def _eval_batch(x_mat: Any) -> list[dict[str, Any] | None]:
            nonlocal s_evals
            arr = np.asarray(x_mat, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            room = seed_budget - s_evals
            if room <= 0 or arr.shape[0] == 0:
                return []
            if arr.shape[0] > room:
                arr = arr[:room]
            arr = np.clip(arr, lo, hi)
            n_rows = int(arr.shape[0])
            if batch_eval_fn is None:
                return [_eval_vec(arr[i]) for i in range(n_rows)]
            s_evals += n_rows
            try:
                raw_dict = batch_eval_fn(arr)
            except Exception:
                return [None] * n_rows
            if not isinstance(raw_dict, dict):
                return [None] * n_rows
            col_arrays: dict[str, Any] = {}
            for mk, mv in raw_dict.items():
                try:
                    col = np.asarray(mv)
                except Exception:
                    continue
                if col.ndim == 1 and col.shape[0] == n_rows:
                    col_arrays[str(mk)] = col
            out: list[dict[str, Any] | None] = []
            for i in range(n_rows):
                clean_metrics: dict[str, float] = {}
                for mk, col in col_arrays.items():
                    val = col[i]
                    if isinstance(val, (bool, np.bool_)):
                        continue
                    try:
                        fv = float(val)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        clean_metrics[mk] = fv
                rec = _build_record(arr[i].copy(), clean_metrics)
                if rec is not None:
                    eval_records.append(rec)
                out.append(rec)
            return out

        def _eval_vec_unit(u: Any) -> dict[str, Any] | None:
            return _eval_vec(_from_unit(u))

        def _eval_batch_unit(u_mat: Any) -> list[dict[str, Any] | None]:
            arr = np.asarray(u_mat, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return _eval_batch(_from_unit(arr))

        # Phase 1: Latin-Hypercube initial exploration in unit hypercube [0, 1]^dim.
        n_lhs = min(seed_budget, max(12, min(seed_budget // 3, max(4 * dim, 20))))
        edges = np.linspace(0.0, 1.0, n_lhs + 1)
        lhs_u = np.zeros((n_lhs, dim), dtype=float)
        for d in range(dim):
            col = rng.uniform(edges[:-1], edges[1:])
            rng.shuffle(col)
            lhs_u[:, d] = col
        if batch_eval_fn is not None:
            _eval_batch_unit(lhs_u)
        else:
            for i in range(n_lhs):
                _eval_vec_unit(lhs_u[i])

        feas_init = [r for r in eval_records if r["feasible"]]
        pool = feas_init if feas_init else eval_records
        if pool:
            f_init = np.vstack([r["f_aligned"] for r in pool])
            s_lo = np.min(f_init, axis=0)
            s_hi = np.max(f_init, axis=0)
            s_span = np.maximum(s_hi - s_lo, 1e-9)
        else:
            s_lo = np.zeros(len(obj_keys), dtype=float)
            s_span = np.ones(len(obj_keys), dtype=float)
        hv_history.append(_hv_for_recs(eval_records, s_lo, s_span))

        # Phase 2: Multi-weight DE/rand/1/bin scalarizations in unit hypercube [0, 1]^dim.
        nw = max(1, int(n_weights))
        k_obj = len(obj_keys)
        if k_obj == 1:
            weights = [np.array([1.0], dtype=float)]
        elif k_obj == 2:
            weights = [np.array([w, 1.0 - w], dtype=float) for w in np.linspace(0.05, 0.95, nw)]
        else:
            raw_w = rng.dirichlet(np.ones(k_obj), size=nw)
            weights = [raw_w[i] for i in range(nw)]

        polish_reserve = min(max(0, seed_budget // 10), 40) if seed_budget >= 60 else 0
        de_budget = max(0, seed_budget - s_evals - polish_reserve)
        per_weight = de_budget // len(weights) if weights else 0

        def _scalar_score(rec: dict[str, Any], w_vec: Any) -> float:
            norm_f = (rec["f_aligned"] - s_lo) / s_span
            score = float(np.dot(w_vec, norm_f))
            if not rec["feasible"]:
                return 1e3 + rec["violation"] * 100.0 + score
            return score

        for w_vec in weights:
            if per_weight < 8 or s_evals >= seed_budget - polish_reserve:
                break
            pop_size = max(6, min(24, max(12, 3 * dim), per_weight // 3))
            seed_sorted = sorted(eval_records, key=lambda r: _scalar_score(r, w_vec))
            pop = [r for r in seed_sorted[:pop_size]]
            if len(pop) < pop_size and s_evals < seed_budget - polish_reserve:
                need = min(pop_size - len(pop), (seed_budget - polish_reserve) - s_evals)
                if need > 0:
                    fill_u = rng.uniform(0.0, 1.0, size=(need, dim))
                    for rv in _eval_batch_unit(fill_u):
                        if rv is not None:
                            pop.append(rv)
            if len(pop) < 4:
                continue
            pop_scores = [_scalar_score(r, w_vec) for r in pop]
            w_evals = 0
            while w_evals < per_weight and s_evals < seed_budget - polish_reserve:
                room = min(per_weight - w_evals, (seed_budget - polish_reserve) - s_evals)
                batch_n = min(len(pop), room)
                if batch_n <= 0:
                    break
                if batch_eval_fn is not None:
                    trials_u = np.empty((batch_n, dim), dtype=float)
                    for i in range(batch_n):
                        idxs = [j for j in range(len(pop)) if j != i]
                        a, b, c = rng.choice(idxs, size=3, replace=False)
                        mutant_u = np.clip(
                            pop[a]["u_vec"] + 0.6 * (pop[b]["u_vec"] - pop[c]["u_vec"]),
                            0.0,
                            1.0,
                        )
                        cross = rng.random(dim) < 0.8
                        cross[int(rng.integers(dim))] = True
                        trials_u[i] = np.where(cross, mutant_u, pop[i]["u_vec"])
                    res_batch = _eval_batch_unit(trials_u)
                    w_evals += batch_n
                    for i, trial in enumerate(res_batch):
                        if trial is None:
                            continue
                        t_score = _scalar_score(trial, w_vec)
                        if t_score <= pop_scores[i]:
                            pop[i] = trial
                            pop_scores[i] = t_score
                else:
                    for i in range(batch_n):
                        idxs = [j for j in range(len(pop)) if j != i]
                        a, b, c = rng.choice(idxs, size=3, replace=False)
                        mutant_u = np.clip(
                            pop[a]["u_vec"] + 0.6 * (pop[b]["u_vec"] - pop[c]["u_vec"]),
                            0.0,
                            1.0,
                        )
                        cross = rng.random(dim) < 0.8
                        cross[int(rng.integers(dim))] = True
                        trial_u = np.where(cross, mutant_u, pop[i]["u_vec"])
                        trial = _eval_vec_unit(trial_u)
                        w_evals += 1
                        if trial is None:
                            break
                        t_score = _scalar_score(trial, w_vec)
                        if t_score <= pop_scores[i]:
                            pop[i] = trial
                            pop_scores[i] = t_score
            hv_history.append(_hv_for_recs(eval_records, s_lo, s_span))

        # Phase 3: Optional Nelder-Mead local polish in unit hypercube [0, 1]^dim.
        all_feas_s = [r for r in eval_records if r["feasible"]]
        if all_feas_s:
            f_all_s = np.vstack([r["f_aligned"] for r in all_feas_s])
            p_lo = np.min(f_all_s, axis=0)
            p_hi = np.max(f_all_s, axis=0)
            p_span = np.maximum(p_hi - p_lo, 1e-9)
        else:
            p_lo, p_span = s_lo, s_span

        fr_pre = _extract_frontier(eval_records)
        knee_pre = None
        if fr_pre:
            fm = np.vstack([(r["f_aligned"] - p_lo) / p_span for r in fr_pre])
            knee_pre = fr_pre[int(np.argmin(np.linalg.norm(fm, axis=1)))]
        rem_polish = seed_budget - s_evals
        if knee_pre is not None and rem_polish >= 10:
            try:
                from scipy.optimize import minimize

                equal_w = np.full(k_obj, 1.0 / k_obj, dtype=float)
                polish_targets: list[tuple[dict[str, Any], Any]] = [(knee_pre, equal_w)]
                if k_obj == 2 and rem_polish >= 30:
                    ext0_pre = min(fr_pre, key=lambda r: float(r["f_aligned"][0]))
                    ext1_pre = min(fr_pre, key=lambda r: float(r["f_aligned"][1]))
                    for cand_rec, w_cand in (
                        (ext0_pre, np.array([1.0, 0.0], dtype=float)),
                        (ext1_pre, np.array([0.0, 1.0], dtype=float)),
                    ):
                        if not any(existing is cand_rec for existing, _ in polish_targets):
                            polish_targets.append((cand_rec, w_cand))

                n_targets = len(polish_targets)
                base_p, rem_p = divmod(rem_polish, n_targets)
                for t_idx, (t_rec, t_w) in enumerate(polish_targets):
                    t_budget = base_p + (1 if t_idx < rem_p else 0)
                    if t_budget < 2 or s_evals >= seed_budget:
                        break

                    def _nm_obj(uv: Any, _w: Any = t_w) -> float:
                        r = _eval_vec_unit(uv)
                        if r is None:
                            return 1e9
                        return _scalar_score(r, _w)

                    minimize(
                        _nm_obj,
                        t_rec["u_vec"].copy(),
                        method="Nelder-Mead",
                        options={"maxfev": t_budget, "xatol": 1e-4, "fatol": 1e-4},
                    )
            except Exception:
                pass

        hv_end_local = _hv_for_recs(eval_records, s_lo, s_span)
        hv_prev_local = hv_history[-1] if hv_history else 0.0
        s_delta_hv_pct = (
            abs(hv_end_local - hv_prev_local) / max(abs(hv_prev_local), 1e-12) * 100.0
            if hv_prev_local > 1e-12
            else (0.0 if hv_end_local <= 1e-12 else 100.0)
        )
        return eval_records, s_evals, float(s_delta_hv_pct)

    per_seed_records: list[list[dict[str, Any]]] = []
    seed_delta_hvs: list[float] = []
    total_evals = 0
    for k in range(seeds_count):
        s_recs, s_cnt, s_dhv = _run_single_seed(int(seed) + k, seed_budgets[k])
        per_seed_records.append(s_recs)
        seed_delta_hvs.append(s_dhv)
        total_evals += s_cnt

    all_records = [r for s_recs in per_seed_records for r in s_recs]
    all_feas = [r for r in all_records if r["feasible"]]
    frontier = _extract_frontier(all_records)
    if frontier:
        f_fr = np.vstack([r["f_aligned"] for r in frontier])
        norm_lo = np.min(f_fr, axis=0)
        norm_hi = np.max(f_fr, axis=0)
        norm_span = np.maximum(norm_hi - norm_lo, 1e-9)
    elif all_feas:
        f_all = np.vstack([r["f_aligned"] for r in all_feas])
        norm_lo = np.min(f_all, axis=0)
        norm_hi = np.max(f_all, axis=0)
        norm_span = np.maximum(norm_hi - norm_lo, 1e-9)
    else:
        norm_lo = np.zeros(len(obj_keys), dtype=float)
        norm_span = np.ones(len(obj_keys), dtype=float)

    # Evaluate every seed's HV under identical unified reference bounds.
    seed_hvs = [_hv_for_recs(s_recs, norm_lo, norm_span) for s_recs in per_seed_records]
    hv_seed_arr = np.asarray(seed_hvs, dtype=float)
    hv_seed_mean = float(np.mean(hv_seed_arr)) if hv_seed_arr.size else 0.0
    hv_seed_std = float(np.std(hv_seed_arr)) if hv_seed_arr.size > 1 else 0.0
    hv_seed_cv_pct = (
        (hv_seed_std / max(abs(hv_seed_mean), 1e-12)) * 100.0
        if hv_seed_arr.size > 1 and abs(hv_seed_mean) > 1e-12
        else 0.0
    )

    hv_final = _hv_for_recs(frontier, norm_lo, norm_span)
    delta_hv_pct = round(float(np.mean(seed_delta_hvs)) if seed_delta_hvs else 0.0, 4)

    knee = None
    if frontier:
        f_mat = np.vstack([(r["f_aligned"] - norm_lo) / norm_span for r in frontier])
        dists = np.linalg.norm(f_mat, axis=1)
        knee = frontier[int(np.argmin(dists))]

    # Cap pareto_points to top 25 representative non-dominated points (endpoints + knee).
    if len(frontier) > 25:
        frontier_sorted = sorted(frontier, key=lambda r: float(r["f_aligned"][0]))
        idxs = np.unique(np.linspace(0, len(frontier_sorted) - 1, 25, dtype=int)).tolist()
        selected = [frontier_sorted[i] for i in idxs]
        if knee is not None and not any(r is knee for r in selected):
            selected[-1] = knee
    else:
        selected = frontier

    def _serialize_pt(rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "x": _sanitize_for_json(rec["x"]),
            "metrics": _sanitize_for_json(rec["metrics"]),
            "branch_id": branch_id,
        }

    result: dict[str, Any] = {
        "branch_id": branch_id,
        "objectives": dict(objectives),
        "total_evaluations": int(total_evals),
        "feasible_count": len(all_feas),
        "pareto_count": len(frontier),
        "pareto_points": [_serialize_pt(r) for r in selected],
        "knee_point": _serialize_pt(knee) if knee is not None else None,
        "hypervolume_final": round(hv_final, 6),
        "delta_hv_pct": delta_hv_pct,
        "n_seeds": int(seeds_count),
        "hv_seed_mean": round(hv_seed_mean, 6),
        "hv_seed_std": round(hv_seed_std, 6),
        "hv_seed_cv_pct": round(hv_seed_cv_pct, 4),
        "vectorized": bool(is_vectorized),
    }
    _pareto_optimizations.append(result)
    print(
        f"[PASS] optimize_pareto (evals={total_evals}, seeds={seeds_count}, "
        f"vectorized={is_vectorized}, feasible={len(all_feas)}, pareto={len(frontier)}, "
        f"hv={hv_final:.4f}, cv={hv_seed_cv_pct:.2f}%, delta_hv={delta_hv_pct:.3f}%)"
    )
    return result


def check_offdesign(
    case_name: str,
    passed: bool,
    metrics: dict[str, Any] | None = None,
    failure_reason: str = "",
) -> bool:
    """Record an off-design or fault-stress verification case."""
    clean_name = str(case_name or "").strip() or "unnamed_case"
    is_pass = bool(passed)
    entry: dict[str, Any] = {
        "case_name": clean_name,
        "passed": is_pass,
        "metrics": _sanitize_for_json(metrics or {}),
        "failure_reason": str(failure_reason or "").strip(),
    }
    _offdesign_checks.append(entry)
    if is_pass:
        print(f"[PASS] Off-design '{clean_name}'")
    else:
        reason = entry["failure_reason"] or "off-design requirement failed"
        msg = f"OFFDESIGN_FAILURE: {clean_name}: {reason}"
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return is_pass


def available_solvers() -> dict[str, bool]:
    """Report availability of optional multi-domain scientific libraries."""
    modules = (
        "CoolProp",
        "cantera",
        "rdkit",
        "PySpice",
        "control",
        "skfem",
        "networkx",
        "z3",
        "cvxpy",
        "Bio",
        "astropy",
        "pybamm",
    )
    status: dict[str, bool] = {}
    for mod in modules:
        try:
            status[mod] = importlib.util.find_spec(mod) is not None
        except Exception:
            status[mod] = False
    return status


def check_pybamm_available() -> dict[str, Any]:
    """Check whether optional PyBaMM electrochemical solver is installed and record metadata."""
    try:
        import pybamm
    except ImportError:
        msg = "pybamm is not installed; install with `pip install -e \".[battery]\"`."
        rec: dict[str, Any] = {
            "solver": "pybamm",
            "name": "availability",
            "available": False,
            "version": None,
            "passed": None,
            "warning": msg,
        }
        _domain_checks.append(rec)
        print(f"[WARN] {msg}")
        return rec

    ver = str(getattr(pybamm, "__version__", "unknown"))
    rec = {
        "solver": "pybamm",
        "name": "availability",
        "available": True,
        "version": ver,
        "passed": True,
    }
    _domain_checks.append(rec)
    print(f"[PASS] PyBaMM available (version={ver})")
    return rec


def run_pybamm_sanity(
    model_name: str = "SPM",
    *,
    t_eval: list[float] | tuple[float, ...] | None = None,
    options: dict[str, Any] | None = None,
    parameter_set: str | None = None,
    c_rate: float | None = None,
) -> dict[str, Any]:
    """Run an optional PyBaMM SPM/SPMe/DFN electrochemical sanity solve and log metadata."""
    clean_model = str(model_name or "SPM").strip()
    model_key = clean_model.lower()
    if model_key not in {"spm", "spme", "dfn"}:
        msg = f"PYBAMM_FAILURE: unsupported model_name={model_name!r}; expected SPM, SPMe, or DFN."
        rec: dict[str, Any] = {
            "solver": "pybamm",
            "name": f"pybamm:{clean_model}",
            "available": available_solvers().get("pybamm", False),
            "passed": False,
            "error": msg,
        }
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    try:
        import numpy as np
        import pybamm
    except ImportError:
        msg = "pybamm is not installed; skipping electrochemical solve (`pip install -e \".[battery]\"`)."
        rec = {
            "solver": "pybamm",
            "name": f"pybamm:{clean_model}",
            "available": False,
            "version": None,
            "passed": None,
            "warning": msg,
        }
        _domain_checks.append(rec)
        print(f"[WARN] {msg}")
        return rec

    model_cls_map = {
        "spm": pybamm.lithium_ion.SPM,
        "spme": pybamm.lithium_ion.SPMe,
        "dfn": pybamm.lithium_ion.DFN,
    }
    canon_name = {"spm": "SPM", "spme": "SPMe", "dfn": "DFN"}[model_key]
    ver = str(getattr(pybamm, "__version__", "unknown"))
    eval_window = [float(x) for x in t_eval] if t_eval is not None else [0.0, 60.0]
    opts = dict(options) if options is not None else {}

    try:
        model = model_cls_map[model_key](options=opts) if opts else model_cls_map[model_key]()
        sim_kwargs: dict[str, Any] = {}
        if parameter_set:
            sim_kwargs["parameter_values"] = pybamm.ParameterValues(str(parameter_set))
        if c_rate is not None:
            sim_kwargs["C_rate"] = float(c_rate)
        sim = pybamm.Simulation(model, **sim_kwargs)
        sol = sim.solve(eval_window)
        voltage = np.asarray(sol["Voltage [V]"].data, dtype=float)
        if voltage.size == 0 or not bool(np.all(np.isfinite(voltage))):
            raise ValueError("Voltage curve is empty or contains non-finite values.")
        cap_val: float | None = None
        try:
            cap = np.asarray(sol["Discharge capacity [A.h]"].data, dtype=float)
            if cap.size > 0 and bool(np.all(np.isfinite(cap))):
                cap_val = float(np.max(cap))
        except Exception:
            cap_val = None

        rec = {
            "solver": "pybamm",
            "name": f"pybamm:{canon_name}",
            "available": True,
            "version": ver,
            "model": canon_name,
            "options": _sanitize_for_json(opts),
            "parameter_set": str(parameter_set) if parameter_set else "default",
            "c_rate": float(c_rate) if c_rate is not None else None,
            "t_eval": eval_window,
            "v_min": float(np.min(voltage)),
            "v_max": float(np.max(voltage)),
            "capacity_ah": cap_val,
            "n_points": int(voltage.size),
            "passed": True,
        }
        _domain_checks.append(rec)
        print(
            f"[PASS] PyBaMM {canon_name} (v{ver}): "
            f"V=[{rec['v_min']:.4f}, {rec['v_max']:.4f}] V, n={rec['n_points']}"
        )
        return rec
    except Exception as exc:
        msg = f"PYBAMM_FAILURE ({canon_name}): {exc}"
        rec = {
            "solver": "pybamm",
            "name": f"pybamm:{canon_name}",
            "available": True,
            "version": ver,
            "model": canon_name,
            "options": _sanitize_for_json(opts),
            "parameter_set": str(parameter_set) if parameter_set else "default",
            "passed": False,
            "error": msg,
        }
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec


def cantera_equilibrium(
    mechanism: str,
    T_K: float,
    P_Pa: float,
    composition: str,
) -> dict[str, Any]:
    """Compute isothermal-isobaric chemical equilibrium via Cantera (optional)."""
    try:
        import cantera as ct
    except ImportError:
        msg = "cantera is not installed; skipping equilibrium check."
        rec: dict[str, Any] = {
            "solver": "cantera",
            "name": f"eq:{mechanism}",
            "available": False,
            "passed": None,
            "warning": msg,
        }
        _domain_checks.append(rec)
        print(f"[WARN] {msg}")
        return rec

    try:
        gas = ct.Solution(mechanism)
        gas.TPX = float(T_K), float(P_Pa), composition
        gas.equilibrate("TP")
        mole_fracs = {
            sp: round(float(val), 6)
            for sp, val in sorted(
                zip(gas.species_names, gas.X),
                key=lambda item: float(item[1]),
                reverse=True,
            )[:10]
            if float(val) > 1e-8
        }
        rec = {
            "solver": "cantera",
            "name": f"eq:{mechanism}",
            "available": True,
            "passed": True,
            "T_K": float(gas.T),
            "P_Pa": float(gas.P),
            "rho_kgm3": float(gas.density),
            "cp_JkgK": float(gas.cp_mass),
            "h_Jkg": float(gas.enthalpy_mass),
            "gamma": float(gas.cp_mass / max(gas.cv_mass, 1e-12)),
            "mole_fractions": mole_fracs,
        }
        _domain_checks.append(rec)
        print(f"[PASS] Cantera equilibrium ({mechanism}): rho={gas.density:.4f} kg/m^3")
        return rec
    except Exception as exc:
        msg = f"CANTERA_FAILURE: {mechanism}: {exc}"
        rec = {
            "solver": "cantera",
            "name": f"eq:{mechanism}",
            "available": True,
            "passed": False,
            "error": str(exc),
        }
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec


def verify_molecule(
    smiles: str,
    expected_mw: float | None = None,
    mw_tol: float = 0.5,
) -> dict[str, Any]:
    """Validate a SMILES molecule and compute MW, LogP, TPSA, and Lipinski metrics."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    except ImportError:
        msg = "rdkit is not installed; skipping molecule verification."
        rec: dict[str, Any] = {
            "solver": "rdkit",
            "name": f"mol:{smiles}",
            "smiles": smiles,
            "available": False,
            "passed": None,
            "warning": msg,
        }
        _domain_checks.append(rec)
        print(f"[WARN] {msg}")
        return rec

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        msg = f"MOLECULE_INVALID: could not parse SMILES '{smiles}'."
        rec = {
            "solver": "rdkit",
            "name": f"mol:{smiles}",
            "smiles": smiles,
            "available": True,
            "passed": False,
            "error": msg,
        }
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    lipinski_violations = sum(
        (mw > 500.0, logp > 5.0, hbd > 5, hba > 10)
    )
    lipinski_pass = lipinski_violations <= 1
    passed = True
    error: str | None = None
    if expected_mw is not None and abs(mw - float(expected_mw)) > float(mw_tol):
        passed = False
        error = (
            f"MW_MISMATCH: SMILES '{smiles}' has MW={mw:.4f} vs expected "
            f"{float(expected_mw):.4f} (tol={float(mw_tol):.4f})"
        )
        _failures.append(error)
        print(f"[FAIL] {error}")
    else:
        print(f"[PASS] Molecule '{smiles}': MW={mw:.4f}, LogP={logp:.3f}, TPSA={tpsa:.2f}")

    rec = {
        "solver": "rdkit",
        "name": f"mol:{smiles}",
        "smiles": smiles,
        "available": True,
        "passed": passed,
        "mw": round(mw, 4),
        "logp": round(logp, 4),
        "tpsa": round(tpsa, 4),
        "hbd": hbd,
        "hba": hba,
        "lipinski_pass": lipinski_pass,
        "lipinski_violations": lipinski_violations,
    }
    if error:
        rec["error"] = error
    _domain_checks.append(rec)
    return rec


def verify_control_stability(
    num: list[float],
    den: list[float],
    min_phase_margin_deg: float = 30.0,
    min_gain_margin_db: float = 6.0,
) -> dict[str, Any]:
    """Compute open-loop Bode gain/phase stability margins via python-control or SciPy."""
    import numpy as np

    solver_name = "control"
    try:
        import control as ct

        tf = ct.TransferFunction(num, den)
        gm, pm, wcg, wcp = ct.margin(tf)
        gm_val = float(gm)
        pm_val = float(pm)
        wcg_val = float(wcg) if wcg is not None else float("nan")
        wcp_val = float(wcp) if wcp is not None else float("nan")
    except ImportError:
        solver_name = "scipy_fallback"
        w = np.logspace(-4, 6, 4000)
        s = 1j * w
        resp = np.polyval(num, s) / np.polyval(den, s)
        mag = np.abs(resp)
        phase_deg = np.unwrap(np.angle(resp)) * (180.0 / math.pi)
        gc_idx = np.where(np.diff(np.sign(mag - 1.0)) != 0)[0]
        if len(gc_idx) > 0:
            idx = int(gc_idx[0])
            wcp_val = float(w[idx])
            pm_val = float(180.0 + phase_deg[idx])
        else:
            wcp_val, pm_val = float("nan"), float("inf")
        pc_idx = np.where(np.diff(np.sign(phase_deg + 180.0)) != 0)[0]
        if len(pc_idx) > 0:
            idx = int(pc_idx[0])
            wcg_val = float(w[idx])
            gm_val = float(1.0 / max(mag[idx], 1e-18))
        else:
            wcg_val, gm_val = float("nan"), float("inf")

    if math.isfinite(gm_val) and gm_val > 0.0:
        gm_db = 20.0 * math.log10(gm_val)
    elif gm_val == float("inf"):
        gm_db = float("inf")
    else:
        gm_db = float("-inf")

    pm_ok = math.isfinite(pm_val) and pm_val >= float(min_phase_margin_deg) or pm_val == float("inf")
    gm_ok = (gm_db == float("inf")) or (math.isfinite(gm_db) and gm_db >= float(min_gain_margin_db))
    passed = bool(pm_ok and gm_ok)

    rec: dict[str, Any] = {
        "solver": solver_name,
        "name": "control_stability",
        "available": True,
        "passed": passed,
        "phase_margin_deg": pm_val if math.isfinite(pm_val) else str(pm_val),
        "gain_margin_db": gm_db if math.isfinite(gm_db) else str(gm_db),
        "w_gain_crossover": wcp_val if math.isfinite(wcp_val) else None,
        "w_phase_crossover": wcg_val if math.isfinite(wcg_val) else None,
        "min_phase_margin_deg": float(min_phase_margin_deg),
        "min_gain_margin_db": float(min_gain_margin_db),
    }
    _domain_checks.append(rec)
    if passed:
        print(f"[PASS] Stability margins ({solver_name}): PM={pm_val:.2f} deg, GM={gm_db:.2f} dB")
    else:
        msg = (
            f"STABILITY_MARGIN_FAILURE: PM={pm_val:.2f} deg (min {min_phase_margin_deg}), "
            f"GM={gm_db:.2f} dB (min {min_gain_margin_db})"
        )
        rec["error"] = msg
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return rec


def verify_circuit_mna(
    G_matrix: Any,
    rhs: Any,
    expected_nodes: dict[int, float] | None = None,
    rel_tol: float = 0.02,
) -> dict[str, Any]:
    """Solve a linear/AC Modified Nodal Analysis system ``G * v = rhs`` via NumPy."""
    import numpy as np

    pyspice_avail = available_solvers().get("PySpice", False)
    try:
        G = np.asarray(G_matrix)
        b = np.asarray(rhs)
        if np.iscomplexobj(G) or np.iscomplexobj(b):
            G = G.astype(complex)
            b = b.astype(complex)
        else:
            G = G.astype(float)
            b = b.astype(float)
        v = np.linalg.solve(G, b)
    except Exception as exc:
        msg = f"CIRCUIT_MNA_FAILURE: solve failed ({exc})"
        rec = {
            "solver": "numpy_mna",
            "name": "circuit_mna",
            "available": True,
            "pyspice_available": pyspice_avail,
            "passed": False,
            "error": msg,
        }
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    mismatches: list[str] = []
    if expected_nodes:
        for idx, exp_val in expected_nodes.items():
            actual = v[int(idx)]
            denom = max(abs(complex(exp_val)), 1e-12)
            rel_err = abs(complex(actual) - complex(exp_val)) / denom
            if not math.isfinite(rel_err) or rel_err > float(rel_tol):
                mismatches.append(
                    f"node {idx}: {actual} vs expected {exp_val} (rel_err={rel_err:.2%})"
                )

    passed = bool(np.all(np.isfinite(v)) and len(mismatches) == 0)
    node_list = [
        {"re": float(np.real(x)), "im": float(np.imag(x))}
        if np.iscomplexobj(v)
        else float(x)
        for x in v
    ]
    rec = {
        "solver": "numpy_mna",
        "name": "circuit_mna",
        "available": True,
        "pyspice_available": pyspice_avail,
        "passed": passed,
        "node_voltages": node_list,
        "rel_tol": float(rel_tol),
    }
    if mismatches:
        msg = "CIRCUIT_MNA_FAILURE: " + "; ".join(mismatches)
        rec["error"] = msg
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    else:
        print(f"[PASS] Circuit MNA solved ({len(v)} nodes)")
    _domain_checks.append(rec)
    return rec


def verify_smt_feasible(
    name: str,
    check_result: str,
    model_summary: dict[str, Any] | None = None,
    expect: str = "sat",
) -> dict[str, Any]:
    """Record an SMT solver feasibility result (e.g. Z3 ``sat``/``unsat``)."""
    res_str = str(check_result).strip().lower()
    exp_str = str(expect).strip().lower()
    passed = res_str == exp_str
    rec: dict[str, Any] = {
        "solver": "z3",
        "name": str(name),
        "available": available_solvers().get("z3", False),
        "result": res_str,
        "expected": exp_str,
        "model_summary": _sanitize_for_json(model_summary or {}),
        "passed": passed,
    }
    _domain_checks.append(rec)
    if passed:
        print(f"[PASS] SMT '{name}': {res_str}")
    else:
        msg = f"SMT_FAILURE: '{name}' returned '{res_str}', expected '{exp_str}'."
        rec["error"] = msg
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return rec


def verify_sequence(
    seq: str,
    seq_type: str = "DNA",
    expected_gc_pct: float | None = None,
    gc_tol: float = 1.0,
) -> dict[str, Any]:
    """Validate DNA/RNA/protein sequence alphabet, GC%, MW, and melting temperature."""
    clean_seq = str(seq or "").strip().upper()
    kind = str(seq_type or "DNA").strip().upper()
    alphabets = {
        "DNA": set("ATGCN"),
        "RNA": set("AUGCN"),
        "PROTEIN": set("ACDEFGHIKLMNPQRSTVWYBXZJUO*"),
    }
    if kind not in alphabets or not clean_seq:
        msg = f"SEQUENCE_INVALID: unsupported seq_type '{seq_type}' or empty sequence."
        rec = {"solver": "biopython", "name": f"seq:{kind}", "available": False, "passed": False, "error": msg}
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    invalid_chars = sorted(set(clean_seq) - alphabets[kind])
    if invalid_chars:
        msg = f"SEQUENCE_INVALID: {kind} contains invalid symbol(s): {''.join(invalid_chars)}"
        rec = {"solver": "biopython", "name": f"seq:{kind}", "available": True, "passed": False, "error": msg}
        _domain_checks.append(rec)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return rec

    solver_used = "biopython"
    gc_pct: float | None = None
    mw_da: float | None = None
    tm_c: float | None = None
    try:
        from Bio.Seq import Seq
        from Bio.SeqUtils import MeltingTemp as mt
        from Bio.SeqUtils import gc_fraction, molecular_weight

        bseq = Seq(clean_seq)
        if kind in {"DNA", "RNA"}:
            gc_pct = float(gc_fraction(bseq) * 100.0)
            mw_da = float(molecular_weight(bseq, seq_type=kind))
            tm_c = float(mt.Tm_Wallace(bseq))
        else:
            mw_da = float(molecular_weight(bseq, seq_type="protein"))
    except ImportError:
        solver_used = "python_fallback"
        if kind in {"DNA", "RNA"}:
            gc_count = clean_seq.count("G") + clean_seq.count("C")
            at_count = clean_seq.count("A") + clean_seq.count("T") + clean_seq.count("U")
            gc_pct = (gc_count / max(len(clean_seq), 1)) * 100.0
            mw_da = float(len(clean_seq) * (307.5 if kind == "DNA" else 321.5) + 18.0)
            tm_c = float(4 * gc_count + 2 * at_count)
        else:
            mw_da = float(len(clean_seq) * 110.0)

    passed = True
    error: str | None = None
    if expected_gc_pct is not None and gc_pct is not None:
        if abs(gc_pct - float(expected_gc_pct)) > float(gc_tol):
            passed = False
            error = (
                f"SEQUENCE_GC_MISMATCH: GC={gc_pct:.2f}% vs expected "
                f"{float(expected_gc_pct):.2f}% (tol={float(gc_tol):.2f}%)"
            )
            _failures.append(error)
            print(f"[FAIL] {error}")
    if passed:
        print(f"[PASS] Sequence ({kind}, {solver_used}): len={len(clean_seq)}, GC={gc_pct}")

    rec = {
        "solver": solver_used,
        "name": f"seq:{kind}",
        "seq_type": kind,
        "available": True,
        "passed": passed,
        "length": len(clean_seq),
        "gc_pct": round(gc_pct, 4) if gc_pct is not None else None,
        "mw_Da": round(mw_da, 2) if mw_da is not None else None,
        "tm_C": round(tm_c, 2) if tm_c is not None else None,
    }
    if error:
        rec["error"] = error
    _domain_checks.append(rec)
    return rec


def _load_grounding_source_ids() -> tuple[set[str] | None, str | None]:
    """Load allowed grounding IDs from ``NEUROX_GROUNDING_PATH`` if configured."""
    grounding_path = os.environ.get("NEUROX_GROUNDING_PATH", "").strip()
    if not grounding_path:
        return None, None
    try:
        with open(grounding_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:
        return None, f"Could not read NEUROX_GROUNDING_PATH ({grounding_path}): {exc}"

    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and isinstance(raw.get("source_ids"), list):
        items = raw["source_ids"]
    else:
        return None, f"Malformed NEUROX_GROUNDING_PATH payload in {grounding_path}."

    allowed = {str(item).strip() for item in items if str(item).strip()}
    return allowed, None


def param(
    name: str,
    value: float | Any,
    unit: str = "",
    source_id: str | None = None,
) -> float:
    """Record a parameter with grounding provenance verification against session cache."""
    clean_unit = unit.strip() if isinstance(unit, str) else ""
    try:
        numeric, resolved_unit = _to_float_in_unit(value, clean_unit or None)
    except Exception as exc:
        msg = f"UNGROUNDED_PARAMETER: {name}: invalid numeric value {value!r} ({exc})"
        _provenance.append(
            {
                "name": name,
                "value": None,
                "unit": clean_unit,
                "source_id": source_id,
                "grounded": False,
                "error": str(exc),
            }
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return float("nan")

    clean_source = source_id.strip() if isinstance(source_id, str) else ""
    if not clean_source:
        msg = f"UNGROUNDED_PARAMETER: parameter '{name}' is missing a required source_id."
        _provenance.append(
            {
                "name": name,
                "value": numeric,
                "unit": resolved_unit or clean_unit,
                "source_id": None,
                "grounded": False,
                "error": "missing source_id",
            }
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return numeric

    allowed, load_error = _load_grounding_source_ids()
    if load_error is not None:
        msg = f"UNGROUNDED_PARAMETER: parameter '{name}' ({clean_source}): {load_error}"
        _provenance.append(
            {
                "name": name,
                "value": numeric,
                "unit": resolved_unit or clean_unit,
                "source_id": clean_source,
                "grounded": False,
                "error": load_error,
            }
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return numeric

    if allowed is None:
        # Standalone execution (e.g. exported Colab script) without grounding JSON.
        _provenance.append(
            {
                "name": name,
                "value": numeric,
                "unit": resolved_unit or clean_unit,
                "source_id": clean_source,
                "grounded": None,
                "note": "NEUROX_GROUNDING_PATH not set; source_id not cross-checked",
            }
        )
        print(
            f"[WARN] param {name} = {numeric} {resolved_unit or clean_unit} "
            f"(source_id={clean_source!r}; NEUROX_GROUNDING_PATH not set)"
        )
        return numeric

    if clean_source not in allowed:
        msg = (
            f"UNGROUNDED_PARAMETER: parameter '{name}' cites source_id "
            f"'{clean_source}', which is not in the session's grounded cache."
        )
        _provenance.append(
            {
                "name": name,
                "value": numeric,
                "unit": resolved_unit or clean_unit,
                "source_id": clean_source,
                "grounded": False,
                "error": "source_id not in session grounding cache",
            }
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return numeric

    _provenance.append(
        {
            "name": name,
            "value": numeric,
            "unit": resolved_unit or clean_unit,
            "source_id": clean_source,
            "grounded": True,
        }
    )
    unit_suffix = f" {resolved_unit or clean_unit}" if (resolved_unit or clean_unit) else ""
    print(f"[PASS] param {name} = {numeric}{unit_suffix} (source_id={clean_source!r})")
    return numeric


def verify_fluid_eos(
    fluid: str,
    T_K: float,
    P_Pa: float,
    rho_model: float,
    cp_model: float | None = None,
    rel_tol: float = 0.05,
) -> dict[str, Any]:
    """Cross-check custom EOS density (and optional cp) against CoolProp Helmholtz EOS."""
    try:
        from CoolProp.CoolProp import PropsSI
    except ImportError:
        msg = (
            f"CoolProp is not installed; skipping reference EOS cross-check for "
            f"fluid '{fluid}'."
        )
        record: dict[str, Any] = {
            "fluid": fluid,
            "T_K": float(T_K),
            "P_Pa": float(P_Pa),
            "available": False,
            "passed": None,
            "warning": msg,
        }
        _eos_checks.append(record)
        print(f"[WARN] {msg}")
        return record

    t_val = float(T_K)
    p_val = float(P_Pa)
    rho_val = float(rho_model)
    tol = float(rel_tol)

    try:
        rho_ref = float(PropsSI("D", "T", t_val, "P", p_val, str(fluid)))
        cp_ref: float | None = None
        if cp_model is not None:
            cp_ref = float(PropsSI("C", "T", t_val, "P", p_val, str(fluid)))
    except Exception as exc:
        msg = (
            f"EOS_MISMATCH: CoolProp failed for '{fluid}' at T={t_val} K, "
            f"P={p_val} Pa: {exc}"
        )
        record = {
            "fluid": fluid,
            "T_K": t_val,
            "P_Pa": p_val,
            "available": True,
            "passed": False,
            "error": str(exc),
        }
        _eos_checks.append(record)
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return record

    rho_rel_err = (
        abs(rho_val - rho_ref) / max(abs(rho_ref), 1e-12)
        if math.isfinite(rho_val) and math.isfinite(rho_ref)
        else float("inf")
    )
    passed = math.isfinite(rho_rel_err) and rho_rel_err <= tol
    errors: list[str] = []
    if not passed:
        errors.append(
            f"rho_model={rho_val:.6g} vs CoolProp={rho_ref:.6g} "
            f"(rel_err={rho_rel_err:.2%} > tol={tol:.2%})"
        )

    cp_rel_err: float | None = None
    cp_val: float | None = None
    if cp_model is not None and cp_ref is not None:
        cp_val = float(cp_model)
        cp_rel_err = (
            abs(cp_val - cp_ref) / max(abs(cp_ref), 1e-12)
            if math.isfinite(cp_val) and math.isfinite(cp_ref)
            else float("inf")
        )
        if not (math.isfinite(cp_rel_err) and cp_rel_err <= tol):
            passed = False
            errors.append(
                f"cp_model={cp_val:.6g} vs CoolProp={cp_ref:.6g} "
                f"(rel_err={cp_rel_err:.2%} > tol={tol:.2%})"
            )

    record = {
        "fluid": fluid,
        "T_K": t_val,
        "P_Pa": p_val,
        "available": True,
        "passed": passed,
        "rel_tol": tol,
        "rho_model": rho_val,
        "rho_ref": rho_ref,
        "rho_rel_err": rho_rel_err,
    }
    if cp_val is not None and cp_ref is not None:
        record["cp_model"] = cp_val
        record["cp_ref"] = cp_ref
        record["cp_rel_err"] = cp_rel_err

    _eos_checks.append(record)
    if passed:
        extra = f", cp_err={cp_rel_err:.2%}" if cp_rel_err is not None else ""
        print(
            f"[PASS] EOS {fluid} (T={t_val} K, P={p_val} Pa): "
            f"rho_err={rho_rel_err:.2%}{extra}"
        )
    else:
        msg = (
            f"EOS_MISMATCH: {fluid} at T={t_val} K, P={p_val} Pa: "
            + "; ".join(errors)
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return record


def check_conservation(
    name: str,
    lhs: float | Any,
    rhs: float | Any,
    rel_tol: float = 0.02,
) -> bool:
    """Verify conservation balance ``lhs == rhs`` within relative tolerance ``rel_tol``."""
    try:
        if isinstance(lhs, pint.Quantity) and isinstance(rhs, pint.Quantity):
            lhs_num = float(lhs.magnitude)
            rhs_num = float(rhs.to(lhs.units).magnitude)
            unit = str(lhs.units)
        else:
            lhs_num, unit_l = _to_float_in_unit(lhs, None)
            rhs_num, unit_r = _to_float_in_unit(rhs, None)
            unit = unit_l or unit_r or ""
    except Exception as exc:
        msg = f"CONSERVATION_VIOLATION: {name}: failed to evaluate balance ({exc})"
        _conservation.append(
            {"name": name, "lhs": None, "rhs": None, "rel_tol": rel_tol, "passed": False, "error": str(exc)}
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    if not (math.isfinite(lhs_num) and math.isfinite(rhs_num)):
        msg = f"CONSERVATION_VIOLATION: {name}: non-finite values lhs={lhs_num}, rhs={rhs_num}"
        _conservation.append(
            {"name": name, "lhs": str(lhs_num), "rhs": str(rhs_num), "rel_tol": rel_tol, "passed": False}
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    denom = max(abs(lhs_num), abs(rhs_num), 1e-12)
    rel_err = abs(lhs_num - rhs_num) / denom
    passed = rel_err <= float(rel_tol)
    entry: dict[str, Any] = {
        "name": name,
        "lhs": lhs_num,
        "rhs": rhs_num,
        "rel_err": rel_err,
        "rel_tol": float(rel_tol),
        "passed": passed,
    }
    if unit:
        entry["unit"] = unit
    _conservation.append(entry)

    if passed:
        print(f"[PASS] Conservation {name}: rel_err={rel_err:.3%} <= {float(rel_tol):.3%}")
    else:
        msg = (
            f"CONSERVATION_VIOLATION: {name}: lhs={lhs_num:.6g} vs rhs={rhs_num:.6g} "
            f"(rel_err={rel_err:.3%} > tol={float(rel_tol):.3%})"
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return passed


def check_monotonicity(
    name: str,
    x_vals: Any,
    y_vals: Any,
    direction: str = "increasing",
) -> bool:
    """Verify monotonic trend of ``y_vals`` as ``x_vals`` increases."""
    valid_dirs = {"increasing", "decreasing", "strictly_increasing", "strictly_decreasing"}
    clean_dir = direction.strip().lower()
    if clean_dir not in valid_dirs:
        msg = (
            f"MONOTONICITY_VIOLATION: {name}: invalid direction {direction!r}; "
            f"expected one of {sorted(valid_dirs)}."
        )
        _monotonicity.append({"name": name, "direction": direction, "passed": False, "error": msg})
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    try:
        xs = [float(v) for v in x_vals]
        ys = [float(v) for v in y_vals]
    except Exception as exc:
        msg = f"MONOTONICITY_VIOLATION: {name}: could not convert arrays ({exc})"
        _monotonicity.append({"name": name, "direction": clean_dir, "passed": False, "error": str(exc)})
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    if len(xs) != len(ys) or len(xs) < 2:
        msg = (
            f"MONOTONICITY_VIOLATION: {name}: require equal-length arrays with >=2 points "
            f"(got {len(xs)} and {len(ys)})."
        )
        _monotonicity.append({"name": name, "direction": clean_dir, "passed": False, "error": msg})
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    if not all(math.isfinite(v) for v in xs) or not all(math.isfinite(v) for v in ys):
        msg = f"MONOTONICITY_VIOLATION: {name}: arrays contain non-finite values."
        _monotonicity.append({"name": name, "direction": clean_dir, "passed": False, "error": msg})
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    pairs = sorted(zip(xs, ys), key=lambda pair: pair[0])
    violations: list[dict[str, Any]] = []
    for idx in range(len(pairs) - 1):
        x0, y0 = pairs[idx]
        x1, y1 = pairs[idx + 1]
        ok_step = (
            (y1 >= y0)
            if clean_dir == "increasing"
            else (y1 <= y0)
            if clean_dir == "decreasing"
            else (y1 > y0)
            if clean_dir == "strictly_increasing"
            else (y1 < y0)
        )
        if not ok_step:
            violations.append(
                {"index": idx, "x0": x0, "y0": y0, "x1": x1, "y1": y1}
            )

    passed = len(violations) == 0
    _monotonicity.append(
        {
            "name": name,
            "direction": clean_dir,
            "n_points": len(pairs),
            "violations": violations,
            "passed": passed,
        }
    )
    if passed:
        print(f"[PASS] Monotonicity {name} ({clean_dir}, n={len(pairs)})")
    else:
        first = violations[0]
        msg = (
            f"MONOTONICITY_VIOLATION: {name} expected {clean_dir}, "
            f"violated at index {first['index']}: "
            f"({first['x0']}, {first['y0']}) -> ({first['x1']}, {first['y1']})"
        )
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return passed


def _to_float_in_unit(value: Any, target_unit: str | None) -> tuple[float, str | None]:
    if isinstance(value, bool):
        raise TypeError("Boolean values are not valid numeric quantities.")
    if isinstance(value, pint.Quantity):
        converted = value.to(target_unit) if target_unit is not None else value
        return float(converted.magnitude), str(converted.units)
    return float(value), target_unit


def check_bound(
    name: str,
    value: float | Any,
    min_val: float | None = None,
    max_val: float | None = None,
    unit: str | None = None,
) -> bool:
    """Check whether ``value`` lies within ``[min_val, max_val]``.

    When ``value`` is a ``pint.Quantity`` and ``unit`` is given, ``value`` is
    converted to ``unit`` before comparison. Records the check outcome in the
    module-level metrics and failures buffers for ``emit_result``.
    """
    try:
        numeric, resolved_unit = _to_float_in_unit(value, unit)
    except Exception as exc:
        msg = f"{name}: failed to convert/evaluate value {value!r}"
        if unit is not None:
            msg += f" in unit '{unit}'"
        msg += f" ({exc})"
        _metrics[name] = {"value": None, "unit": unit, "passed": False, "error": str(exc)}
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    unit_suffix = f" {resolved_unit}" if resolved_unit else ""

    if not math.isfinite(numeric):
        msg = f"{name} = {numeric}{unit_suffix} is not finite"
        _metrics[name] = {"value": str(numeric), "unit": resolved_unit, "passed": False}
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    bound_failures: list[str] = []
    min_num: float | None = None
    max_num: float | None = None

    if min_val is not None:
        try:
            min_num, _ = _to_float_in_unit(min_val, resolved_unit if isinstance(min_val, pint.Quantity) else None)
        except Exception as exc:
            bound_failures.append(f"{name}: invalid min_val {min_val!r} ({exc})")
        else:
            if numeric < min_num:
                bound_failures.append(
                    f"{name} = {numeric}{unit_suffix} < min {min_num}{unit_suffix}"
                )

    if max_val is not None:
        try:
            max_num, _ = _to_float_in_unit(max_val, resolved_unit if isinstance(max_val, pint.Quantity) else None)
        except Exception as exc:
            bound_failures.append(f"{name}: invalid max_val {max_val!r} ({exc})")
        else:
            if numeric > max_num:
                bound_failures.append(
                    f"{name} = {numeric}{unit_suffix} > max {max_num}{unit_suffix}"
                )

    passed = len(bound_failures) == 0
    entry: dict[str, Any] = {"value": numeric, "passed": passed}
    if resolved_unit is not None:
        entry["unit"] = resolved_unit
    if min_num is not None:
        entry["min"] = min_num
    if max_num is not None:
        entry["max"] = max_num
    _metrics[name] = entry

    if passed:
        print(f"[PASS] {name} = {numeric}{unit_suffix}")
    else:
        _failures.extend(bound_failures)
        for msg in bound_failures:
            print(f"[FAIL] {msg}")
    return passed


def _extract_dimensionality(expr: Any) -> Any:
    if isinstance(expr, pint.Quantity):
        return expr.dimensionality
    if isinstance(expr, pint.Unit):
        return expr.dimensionality
    if isinstance(expr, str):
        parsed = ureg.parse_expression(expr)
        if isinstance(parsed, pint.Quantity):
            return parsed.dimensionality
        if isinstance(parsed, pint.Unit):
            return parsed.dimensionality
        return ureg.dimensionless
    return ureg.dimensionless


def check_dimensional_consistency(lhs_expr: str, rhs_expr: str) -> bool:
    """Verify that two Pint unit expressions share identical dimensionality."""
    metric_key = f"dim:{lhs_expr} == {rhs_expr}"
    try:
        lhs_dim = _extract_dimensionality(lhs_expr)
        rhs_dim = _extract_dimensionality(rhs_expr)
    except Exception as exc:
        msg = f"Dimensional parse error for '{lhs_expr}' vs '{rhs_expr}': {exc}"
        _metrics[metric_key] = {"lhs": None, "rhs": None, "passed": False, "error": str(exc)}
        _failures.append(msg)
        print(f"[FAIL] {msg}")
        return False

    passed = bool(lhs_dim == rhs_dim)
    _metrics[metric_key] = {
        "lhs": str(lhs_dim),
        "rhs": str(rhs_dim),
        "passed": passed,
    }
    if passed:
        print(f"[PASS] Dimensional consistency: '{lhs_expr}' [{lhs_dim}] == '{rhs_expr}' [{rhs_dim}]")
    else:
        msg = f"Dimensional mismatch: '{lhs_expr}' [{lhs_dim}] != '{rhs_expr}' [{rhs_dim}]"
        _failures.append(msg)
        print(f"[FAIL] {msg}")
    return passed


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(item) for item in obj]
    if isinstance(obj, pint.Quantity):
        return {"value": _sanitize_for_json(float(obj.magnitude)), "unit": str(obj.units)}
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _sanitize_for_json(obj.item())
        except Exception:
            pass
    return str(obj)


def emit_result(
    passed: bool,
    metrics: dict[str, Any] | None = None,
    failures: list[str] | None = None,
) -> None:
    """Emit structured verification output parsed by ``python_sandbox.py``."""
    merged_metrics: dict[str, Any] = dict(_metrics)
    if metrics:
        merged_metrics.update(metrics)

    merged_failures: list[str] = list(_failures)
    if failures:
        for item in failures:
            if item not in merged_failures:
                merged_failures.append(item)

    effective_passed = bool(passed) and len(merged_failures) == 0
    status = "ASSERT_PASS" if effective_passed else "ASSERT_FAIL"
    payload = {
        "status": status,
        "passed": effective_passed,
        "metrics": _sanitize_for_json(merged_metrics),
        "failures": _sanitize_for_json(merged_failures),
        "provenance": _sanitize_for_json(_provenance),
        "conservation": _sanitize_for_json(_conservation),
        "monotonicity": _sanitize_for_json(_monotonicity),
        "eos_checks": _sanitize_for_json(_eos_checks),
        "robustness": _sanitize_for_json(_robustness),
        "tornado_sensitivities": _sanitize_for_json(_tornado_sensitivities),
        "offdesign_checks": _sanitize_for_json(_offdesign_checks),
        "domain_checks": _sanitize_for_json(_domain_checks),
        "architecture": _sanitize_for_json(_architecture),
        "fidelity": _sanitize_for_json(_fidelity),
        "adversarial_checks": _sanitize_for_json(_adversarial_checks),
        "physical_bounds": _sanitize_for_json(_physical_bounds),
        "pareto_optimization": _sanitize_for_json(_pareto_optimizations),
        "scientia_records": _sanitize_for_json(_scientia_records),
        "bom_checks": _sanitize_for_json(_bom_checks),
        "loss_budget_checks": _sanitize_for_json(_loss_budget_checks),
        "envelope_checks": _sanitize_for_json(_envelope_checks),
        "material_trl_records": _sanitize_for_json(_material_trl_records),
    }
    print(status)
    print(f"{NEUROX_RESULT_PREFIX}{json.dumps(payload)}")


# Additive Neurox Scientia re-exports (standalone sibling or package import).
try:
    import scientia as _scientia_mod  # type: ignore[import-not-found]
except ImportError:
    from neurox_mcp.verifiers import scientia as _scientia_mod  # type: ignore[no-redef]

_scientia_mod.set_audit_hook(_scientia_records.append, _failures.append)

discover_law = _scientia_mod.discover_law
discover_pde = _scientia_mod.discover_pde
declare_novelty_gap = _scientia_mod.declare_novelty_gap
design_experiment = _scientia_mod.design_experiment
test_conjecture = _scientia_mod.test_conjecture
run_adversarial_board = _scientia_mod.run_adversarial_board
verify_regression_lock = _scientia_mod.verify_regression_lock
discover_law_v2 = _scientia_mod.discover_law_v2
discover_pde_v2 = _scientia_mod.discover_pde_v2

# Additive Neurox Scientia de novo engines (standalone sibling or package import).
try:
    import materials_discovery as _mat_disc_mod  # type: ignore[import-not-found]
except ImportError:
    from neurox_mcp.verifiers import materials_discovery as _mat_disc_mod  # type: ignore[no-redef]

_mat_disc_mod.set_audit_hook(
    _scientia_records.append,
    _failures.append,
    _material_trl_records.append,
)
invent_crystal_candidates = _mat_disc_mod.invent_crystal_candidates
invent_molecule_candidates = _mat_disc_mod.invent_molecule_candidates
evaluate_candidate_stability = _mat_disc_mod.evaluate_candidate_stability
classify_material_trl = _mat_disc_mod.classify_material_trl

# Additive engineering guardrails (standalone sibling or package import).
try:
    import engineering_guardrails as _eng_guard_mod  # type: ignore[import-not-found]
except ImportError:
    from neurox_mcp.verifiers import engineering_guardrails as _eng_guard_mod  # type: ignore[no-redef]

_eng_guard_mod.set_audit_hooks(
    bom_record_fn=_bom_checks.append,
    loss_record_fn=_loss_budget_checks.append,
    envelope_record_fn=_envelope_checks.append,
    fail_fn=_failures.append,
)
check_bom_stoichiometry = _eng_guard_mod.check_bom_stoichiometry
check_loss_budget = _eng_guard_mod.check_loss_budget
check_subsystem_envelope = _eng_guard_mod.check_subsystem_envelope

try:
    import topology_discovery as _topo_disc_mod  # type: ignore[import-not-found]
except ImportError:
    from neurox_mcp.verifiers import topology_discovery as _topo_disc_mod  # type: ignore[no-redef]

_topo_disc_mod.set_audit_hook(_scientia_records.append)
optimize_topology_2d = _topo_disc_mod.optimize_topology_2d

