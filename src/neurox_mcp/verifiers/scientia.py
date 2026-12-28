"""Standalone scientific discovery helpers for Neurox Scientia.

Zero ``neurox_mcp`` imports are allowed in this module so it executes cleanly
inside isolated sandbox directories and self-contained Colab scripts.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Callable

import numpy as np
import sympy as sp

VALID_GAP_TYPES: frozenset[str] = frozenset(
    {"contradiction", "unexplored_regime", "mechanism_missing"}
)

_standalone_records: list[dict[str, Any]] = []
_audit_record_fn: Callable[[dict[str, Any]], None] | None = None
_audit_fail_fn: Callable[[str], None] | None = None


def set_audit_hook(
    record_fn: Callable[[dict[str, Any]], None] | None = None,
    fail_fn: Callable[[str], None] | None = None,
) -> None:
    """Bind optional audit-log and failure callbacks (used by ``neurox_check``)."""
    global _audit_record_fn, _audit_fail_fn
    _audit_record_fn = record_fn
    _audit_fail_fn = fail_fn


def _record(entry: dict[str, Any]) -> None:
    _standalone_records.append(entry)
    if _audit_record_fn is not None:
        _audit_record_fn(entry)


def _fail(msg: str) -> None:
    if _audit_fail_fn is not None:
        _audit_fail_fn(msg)


def _safe_ident(name: str, fallback: str = "var") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(name or "").strip()).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        return f"v_{cleaned}"
    return cleaned


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(item) for item in obj]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else str(fv)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _clean_rational_vec(vec: sp.Matrix) -> list[sp.Rational]:
    """Scale a rational nullspace vector to small coprime integers."""
    rats = [sp.nsimplify(v, rational=True) for v in vec]
    denoms = [int(sp.fraction(r)[1]) for r in rats]
    lcm_d = 1
    for d in denoms:
        lcm_d = int(sp.ilcm(lcm_d, abs(d))) if d != 0 else lcm_d
    ints = [int(r * lcm_d) for r in rats]
    gcd_n = 0
    for n in ints:
        gcd_n = math.gcd(gcd_n, abs(n))
    if gcd_n > 1:
        ints = [n // gcd_n for n in ints]
    # Prefer first non-zero exponent positive for readability.
    for n in ints:
        if n != 0:
            if n < 0:
                ints = [-v for v in ints]
            break
    return [sp.Rational(v) for v in ints]


def _format_monomial(var_names: list[str], exponents: list[Any], syms: dict[str, sp.Symbol]) -> sp.Expr:
    expr: sp.Expr = sp.Integer(1)
    for name, exp_val in zip(var_names, exponents):
        r_exp = sp.nsimplify(exp_val, rational=True)
        if r_exp != 0:
            expr = expr * (syms[name] ** r_exp)
    return expr


def _eval_monomial(X_mat: np.ndarray, exponents: list[float]) -> np.ndarray:
    out = np.ones(X_mat.shape[0], dtype=float)
    for j, exp_v in enumerate(exponents):
        if abs(exp_v) < 1e-12:
            continue
        col = X_mat[:, j]
        if abs(exp_v - round(exp_v)) < 1e-12:
            out = out * (col ** int(round(exp_v)))
        else:
            out = out * (np.abs(col) ** exp_v)
    return out


def _round_expr_coeffs(expr: sp.Expr, tol: float = 1e-10) -> sp.Expr:
    """Replace near-zero float atoms in a SymPy expression cleanly."""
    def _clean_num(val: sp.Expr) -> sp.Expr:
        fv = float(val)
        if abs(fv) < tol:
            return sp.Integer(0)
        if abs(fv - round(fv)) < 1e-9:
            return sp.Integer(int(round(fv)))
        return sp.Float(float(f"{fv:.6g}"))

    return expr.replace(lambda a: isinstance(a, sp.Float), _clean_num)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _lhs_unit(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, n_samples + 1)
    u = np.zeros((n_samples, dim), dtype=float)
    for d in range(dim):
        col = rng.uniform(edges[:-1], edges[1:])
        rng.shuffle(col)
        u[:, d] = col
    return u


def discover_law(
    X: Any,
    y: Any,
    var_names: list[str],
    dim_matrix: Any | None = None,
    target_dim: Any | None = None,
    holdout_frac: float = 0.2,
    max_terms: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Discover a parsimonious, optionally Buckingham-Pi dimensionless scaling law."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    names = [str(n).strip() for n in var_names]

    if X_arr.shape[0] != y_arr.shape[0]:
        msg = f"SCIENTIA_INVALID_INPUT: X rows ({X_arr.shape[0]}) != y len ({y_arr.shape[0]})."
        _fail(msg)
        raise ValueError(msg)
    if X_arr.shape[1] != len(names) or len(names) == 0:
        msg = f"SCIENTIA_INVALID_INPUT: X cols ({X_arr.shape[1]}) != len(var_names) ({len(names)})."
        _fail(msg)
        raise ValueError(msg)
    if y_arr.shape[0] < 8:
        msg = f"SCIENTIA_INVALID_INPUT: discover_law requires at least 8 samples (got {y_arr.shape[0]})."
        _fail(msg)
        raise ValueError(msg)
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
        msg = "SCIENTIA_INVALID_INPUT: X and y must contain only finite numeric values."
        _fail(msg)
        raise ValueError(msg)

    hf = float(np.clip(float(holdout_frac), 0.05, 0.5))
    k_max = max(1, int(max_terms))
    n_samples = int(y_arr.shape[0])
    n_hold = max(2, min(n_samples - 3, int(round(n_samples * hf))))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_samples)
    hold_idx = perm[:n_hold]
    train_idx = perm[n_hold:]

    syms: dict[str, sp.Symbol] = {nm: sp.Symbol(_safe_ident(nm, f"x{i}"), real=True) for i, nm in enumerate(names)}
    pi_groups_desc: list[str] = []
    target_scale_expr: sp.Expr = sp.Integer(1)
    target_scale_vals = np.ones(n_samples, dtype=float)
    base_features: list[tuple[str, np.ndarray, sp.Expr]] = []

    if dim_matrix is not None:
        D = sp.Matrix(dim_matrix)
        if D.cols != len(names):
            msg = f"SCIENTIA_INVALID_INPUT: dim_matrix cols ({D.cols}) != len(var_names) ({len(names)})."
            _fail(msg)
            raise ValueError(msg)
        null_vecs = D.nullspace()
        for p_idx, nv in enumerate(null_vecs):
            clean_exp = _clean_rational_vec(nv)
            exp_f = [float(e) for e in clean_exp]
            vals = _eval_monomial(X_arr, exp_f)
            if np.all(np.isfinite(vals)):
                pi_expr = _format_monomial(names, clean_exp, syms)
                pi_label = f"Pi_{p_idx + 1}"
                pi_groups_desc.append(f"{pi_label} = {sp.sstr(pi_expr)}")
                base_features.append((pi_label, vals, pi_expr))

        if target_dim is not None:
            t_vec = sp.Matrix([sp.nsimplify(v, rational=True) for v in target_dim])
            if t_vec.rows != D.rows:
                msg = f"SCIENTIA_INVALID_INPUT: target_dim len ({t_vec.rows}) != dim_matrix rows ({D.rows})."
                _fail(msg)
                raise ValueError(msg)
            try:
                part_sol, free_params = D.gauss_jordan_solve(t_vec)
                if free_params:
                    subs_zero = {fp: sp.Integer(0) for fp in free_params}
                    part_sol = part_sol.subs(subs_zero)
                p_exps = [sp.nsimplify(v, rational=True) for v in part_sol]
                scale_vals = _eval_monomial(X_arr, [float(e) for e in p_exps])
                if np.all(np.isfinite(scale_vals)) and np.all(np.abs(scale_vals) > 1e-18):
                    target_scale_vals = scale_vals
                    target_scale_expr = _format_monomial(names, p_exps, syms)
            except ValueError as exc:
                msg = f"SCIENTIA_DIMENSIONAL_INCONSISTENCY: target_dim not in span(dim_matrix): {exc}"
                _fail(msg)
                raise ValueError(msg) from exc
    else:
        for j, nm in enumerate(names):
            base_features.append((nm, X_arr[:, j], syms[nm]))

    y_fit = y_arr / target_scale_vals

    # Build compact candidate library: constant, linear, log-magnitude, products, squares.
    lib_names: list[str] = ["1"]
    lib_cols: list[np.ndarray] = [np.ones(n_samples, dtype=float)]
    lib_exprs: list[sp.Expr] = [sp.Integer(1)]
    max_lib = 35

    for fname, fvals, fexpr in base_features:
        if len(lib_cols) >= max_lib:
            break
        lib_names.append(fname)
        lib_cols.append(fvals)
        lib_exprs.append(fexpr)

    # Log-magnitude features (only when strictly positive magnitude and informative spread).
    for fname, fvals, fexpr in base_features:
        if len(lib_cols) >= max_lib:
            break
        abs_v = np.abs(fvals)
        if np.all(abs_v > 1e-12) and float(np.max(abs_v)) / float(np.min(abs_v)) > 1.2:
            log_v = np.log(abs_v)
            if np.all(np.isfinite(log_v)) and float(np.std(log_v)) > 1e-12:
                lib_names.append(f"log(|{fname}|)")
                lib_cols.append(log_v)
                lib_exprs.append(sp.log(sp.Abs(fexpr)))

    # Inverse terms (1/f_i) — essential for Reynolds/Knudsen/Stokes scaling laws.
    for fname, fvals, fexpr in base_features:
        if len(lib_cols) >= max_lib:
            break
        if np.all(np.abs(fvals) > 1e-12):
            inv_v = 1.0 / fvals
            if np.all(np.isfinite(inv_v)) and float(np.std(inv_v)) > 1e-12:
                lib_names.append(f"1/{fname}")
                lib_cols.append(inv_v)
                lib_exprs.append(fexpr ** -1)

    # Squares.
    for fname, fvals, fexpr in base_features:
        if len(lib_cols) >= max_lib:
            break
        sq_v = fvals ** 2
        if np.all(np.isfinite(sq_v)) and float(np.std(sq_v)) > 1e-12:
            lib_names.append(f"{fname}**2")
            lib_cols.append(sq_v)
            lib_exprs.append(fexpr ** 2)

    # Pairwise products.
    for i in range(len(base_features)):
        for j in range(i + 1, len(base_features)):
            if len(lib_cols) >= max_lib:
                break
            ni, vi, ei = base_features[i]
            nj, vj, ej = base_features[j]
            pv = vi * vj
            if np.all(np.isfinite(pv)) and float(np.std(pv)) > 1e-12:
                lib_names.append(f"{ni}*{nj}")
                lib_cols.append(pv)
                lib_exprs.append(ei * ej)

    Phi = np.column_stack(lib_cols)
    Phi_tr = Phi[train_idx]
    Phi_ho = Phi[hold_idx]
    y_tr_fit = y_fit[train_idx]
    y_tr_orig = y_arr[train_idx]
    y_ho_orig = y_arr[hold_idx]
    scale_tr = target_scale_vals[train_idx]
    scale_ho = target_scale_vals[hold_idx]

    col_norms = np.linalg.norm(Phi_tr, axis=0)
    col_norms = np.where(col_norms > 1e-15, col_norms, 1.0)
    Phi_tr_n = Phi_tr / col_norms

    candidate_subsets: set[tuple[int, ...]] = set()
    # Always consider constant-only model.
    candidate_subsets.add((0,))

    # 1. STLSQ across multiple sparsity thresholds on normalized design matrix.
    n_lib = Phi.shape[1]
    for thresh in (0.0, 1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.25):
        active = np.ones(n_lib, dtype=bool)
        for _ in range(10):
            idx_act = np.where(active)[0]
            if idx_act.size == 0:
                break
            coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, idx_act], y_tr_fit, rcond=None)
            max_c = float(np.max(np.abs(coef_n))) if coef_n.size else 0.0
            if max_c <= 1e-18:
                break
            keep = np.abs(coef_n) >= thresh * max_c
            if int(np.sum(keep)) == int(idx_act.size):
                break
            new_active = np.zeros(n_lib, dtype=bool)
            new_active[idx_act[keep]] = True
            active = new_active
        idx_act = np.where(active)[0]
        if idx_act.size == 0:
            continue
        coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, idx_act], y_tr_fit, rcond=None)
        if idx_act.size > k_max:
            top_order = np.argsort(np.abs(coef_n))[::-1][:k_max]
            idx_act = np.sort(idx_act[top_order])
        candidate_subsets.add(tuple(int(i) for i in idx_act))

    # 2. Greedy forward subset selection up to max_terms (robust across scales).
    selected_greedy: list[int] = []
    max_g = min(k_max, n_lib, max(1, len(train_idx) - 1))
    for _ in range(max_g):
        best_j: int | None = None
        best_rss = float("inf")
        for j in range(n_lib):
            if j in selected_greedy:
                continue
            trial = selected_greedy + [j]
            coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, trial], y_tr_fit, rcond=None)
            resid = y_tr_fit - Phi_tr_n[:, trial] @ coef_n
            rss = float(np.sum(resid ** 2))
            if rss < best_rss - 1e-18:
                best_rss = rss
                best_j = j
        if best_j is None:
            break
        selected_greedy.append(best_j)
        candidate_subsets.add(tuple(sorted(selected_greedy)))

    # Score every unique subset on train BIC and holdout R^2 / RMSE.
    evaluated: list[dict[str, Any]] = []
    n_tr = float(len(train_idx))
    for subset in sorted(candidate_subsets):
        idx_arr = np.array(subset, dtype=int)
        coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, idx_arr], y_tr_fit, rcond=None)
        coef = coef_n / col_norms[idx_arr]
        if not np.all(np.isfinite(coef)):
            continue
        pred_tr = (Phi_tr[:, idx_arr] @ coef) * scale_tr
        pred_ho = (Phi_ho[:, idx_arr] @ coef) * scale_ho
        train_mse = float(np.mean((y_tr_orig - pred_tr) ** 2))
        hold_mse = float(np.mean((y_ho_orig - pred_ho) ** 2))
        train_rmse = float(math.sqrt(max(train_mse, 0.0)))
        hold_rmse = float(math.sqrt(max(hold_mse, 0.0)))
        hold_r2 = _r2_score(y_ho_orig, pred_ho)
        complexity = len(subset)
        bic = float(n_tr * math.log(max(train_mse, 1e-18)) + complexity * math.log(max(n_tr, 2.0)))

        raw_expr: sp.Expr = sp.Integer(0)
        coeffs_map: dict[str, float] = {}
        for k_idx, c_val in zip(subset, coef):
            cf = float(c_val)
            coeffs_map[lib_names[k_idx]] = cf
            raw_expr = raw_expr + sp.Float(cf) * lib_exprs[k_idx]
        full_expr = _round_expr_coeffs(sp.expand(raw_expr * target_scale_expr))

        evaluated.append(
            {
                "subset": list(subset),
                "terms": [lib_names[k] for k in subset],
                "coefficients": coeffs_map,
                "formula": sp.sstr(full_expr),
                "complexity": complexity,
                "train_rmse": train_rmse,
                "holdout_rmse": hold_rmse,
                "holdout_r2": hold_r2,
                "bic": bic,
            }
        )

    if not evaluated:
        msg = "SCIENTIA_DISCOVERY_FAILED: no finite candidate laws could be fitted."
        _fail(msg)
        raise RuntimeError(msg)

    # Extract Pareto front of (complexity, holdout_rmse) — both minimized.
    pareto: list[dict[str, Any]] = []
    for i, a in enumerate(evaluated):
        dominated = any(
            j != i
            and b["complexity"] <= a["complexity"]
            and b["holdout_rmse"] <= a["holdout_rmse"] + 1e-12
            and (b["complexity"] < a["complexity"] or b["holdout_rmse"] < a["holdout_rmse"] - 1e-12)
            for j, b in enumerate(evaluated)
        )
        if not dominated:
            pareto.append(a)
    pareto.sort(key=lambda e: (e["complexity"], e["holdout_rmse"]))

    best = min(evaluated, key=lambda e: (e["bic"], e["complexity"], e["holdout_rmse"]))
    result: dict[str, Any] = _to_json_safe(
        {
            "event_type": "SCIENTIA_DISCOVERED_LAW",
            "formula": best["formula"],
            "terms": best["terms"],
            "coefficients": best["coefficients"],
            "complexity": best["complexity"],
            "train_rmse": best["train_rmse"],
            "holdout_rmse": best["holdout_rmse"],
            "holdout_r2": best["holdout_r2"],
            "bic": best["bic"],
            "pi_groups": pi_groups_desc,
            "target_scale": sp.sstr(target_scale_expr) if dim_matrix is not None and target_dim is not None else None,
            "dimensionless": bool(dim_matrix is not None),
            "n_samples": n_samples,
            "n_train": len(train_idx),
            "n_holdout": len(hold_idx),
            "pareto_front": [
                {
                    "formula": p["formula"],
                    "complexity": p["complexity"],
                    "holdout_rmse": p["holdout_rmse"],
                    "holdout_r2": p["holdout_r2"],
                    "bic": p["bic"],
                }
                for p in pareto
            ],
        }
    )
    _record(result)
    print(
        f"[PASS] Scientia discover_law: {result['formula']} "
        f"(holdout_R2={result['holdout_r2']:.5f}, terms={result['complexity']}, BIC={result['bic']:.2f})"
    )
    return result


def declare_novelty_gap(
    gap_type: str,
    conflicting_sources: list[str],
    unexplored_regime: str,
    falsifiable_prediction: str,
    summary: str = "",
) -> dict[str, Any]:
    """Validate and log a grounded scientific novelty gap."""
    clean_type = str(gap_type or "").strip().lower()
    if clean_type not in VALID_GAP_TYPES:
        msg = (
            f"SCIENTIA_INVALID_GAP: gap_type={gap_type!r} must be one of "
            f"{sorted(VALID_GAP_TYPES)}."
        )
        _fail(msg)
        raise ValueError(msg)

    if not isinstance(conflicting_sources, (list, tuple, set)):
        msg = "SCIENTIA_INVALID_GAP: conflicting_sources must be a list of >= 2 grounded source IDs."
        _fail(msg)
        raise ValueError(msg)
    sources = [str(s).strip() for s in conflicting_sources if str(s).strip()]
    unique_sources = list(dict.fromkeys(sources))
    if len(unique_sources) < 2:
        msg = (
            f"SCIENTIA_INVALID_GAP: conflicting_sources requires at least 2 distinct "
            f"non-empty source IDs/citations (got {len(unique_sources)})."
        )
        _fail(msg)
        raise ValueError(msg)

    clean_regime = str(unexplored_regime or "").strip()
    if not clean_regime:
        msg = "SCIENTIA_INVALID_GAP: unexplored_regime must be a non-empty string."
        _fail(msg)
        raise ValueError(msg)

    clean_pred = str(falsifiable_prediction or "").strip()
    if not clean_pred:
        msg = "SCIENTIA_INVALID_GAP: falsifiable_prediction must be a non-empty string."
        _fail(msg)
        raise ValueError(msg)

    entry: dict[str, Any] = {
        "event_type": "SCIENTIA_NOVELTY_GAP",
        "gap_type": clean_type,
        "conflicting_sources": unique_sources,
        "unexplored_regime": clean_regime,
        "falsifiable_prediction": clean_pred,
        "summary": str(summary or "").strip(),
    }
    _record(entry)
    print(f"[PASS] Scientia novelty gap declared ({clean_type}, {len(unique_sources)} sources)")
    return entry


def _call_model(fn: Callable[..., Any], x_dict: dict[str, float], x_vec: np.ndarray) -> float:
    def _coerce(val: Any) -> float:
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite model prediction: {val!r}")
        return fv

    try:
        return _coerce(fn(x_dict))
    except TypeError:
        return _coerce(fn(*[float(v) for v in x_vec]))


def design_experiment(
    models: dict[str, Callable[..., float]],
    bounds: dict[str, tuple[float, float]],
    sigma: float = 0.05,
    n_candidates: int = 512,
    top_k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Select top-k maximally discriminating experiments across competing models."""
    if not isinstance(models, dict) or len(models) < 2:
        msg = "SCIENTIA_INVALID_INPUT: design_experiment requires at least 2 competing models."
        _fail(msg)
        raise ValueError(msg)
    if not isinstance(bounds, dict) or len(bounds) == 0:
        msg = "SCIENTIA_INVALID_INPUT: bounds must be a non-empty dict."
        _fail(msg)
        raise ValueError(msg)
    sig = float(sigma)
    if not math.isfinite(sig) or sig <= 0.0:
        msg = f"SCIENTIA_INVALID_INPUT: sigma must be positive and finite (got {sigma!r})."
        _fail(msg)
        raise ValueError(msg)

    param_names = [str(k) for k in bounds.keys()]
    lo = np.array([float(bounds[k][0]) for k in param_names], dtype=float)
    hi = np.array([float(bounds[k][1]) for k in param_names], dtype=float)
    dim = len(param_names)
    span = hi - lo
    if np.any(span <= 0.0):
        msg = "SCIENTIA_INVALID_INPUT: all bounds must satisfy high > low."
        _fail(msg)
        raise ValueError(msg)

    model_names = [str(k) for k in models.keys()]
    n_cand = max(4, int(n_candidates))
    k_top = max(1, int(top_k))
    rng = np.random.default_rng(int(seed))

    def _from_unit(u: np.ndarray) -> np.ndarray:
        return np.clip(lo + np.clip(u, 0.0, 1.0) * span, lo, hi)

    def _score_unit(u: np.ndarray) -> dict[str, Any] | None:
        u_c = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        xv = _from_unit(u_c)
        xd = {param_names[j]: float(xv[j]) for j in range(dim)}
        preds: dict[str, float] = {}
        try:
            for mn in model_names:
                preds[mn] = _call_model(models[mn], xd, xv)
        except Exception:
            return None
        vals = np.array([preds[mn] for mn in model_names], dtype=float)
        var_m = float(np.var(vals))
        eig = float(0.5 * math.log(1.0 + var_m / (sig ** 2)))
        pair_sigmas: list[float] = []
        denom = math.sqrt(2.0) * sig
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                pair_sigmas.append(float(abs(vals[i] - vals[j]) / denom))
        return {
            "u_vec": u_c,
            "x": xd,
            "predictions": preds,
            "min_pairwise_sigma": min(pair_sigmas) if pair_sigmas else 0.0,
            "max_pairwise_sigma": max(pair_sigmas) if pair_sigmas else 0.0,
            "eig": eig,
        }

    candidates: list[dict[str, Any]] = []
    for u_row in _lhs_unit(n_cand, dim, rng):
        rec = _score_unit(u_row)
        if rec is not None:
            candidates.append(rec)

    if not candidates:
        msg = "SCIENTIA_EXPERIMENT_FAILED: no valid candidate evaluations succeeded."
        _fail(msg)
        raise RuntimeError(msg)

    best_lhs = max(candidates, key=lambda c: c["eig"])
    try:
        from scipy.optimize import minimize

        def _neg_eig(uv: Any) -> float:
            rec = _score_unit(uv)
            if rec is None:
                return 1e9
            candidates.append(rec)
            return -rec["eig"]

        minimize(
            _neg_eig,
            best_lhs["u_vec"].copy(),
            method="Nelder-Mead",
            options={"maxfev": max(40, 20 * dim), "xatol": 1e-4, "fatol": 1e-4},
        )
    except Exception:
        pass

    # Select top_k well-separated discriminating experiments in unit hypercube.
    ordered = sorted(candidates, key=lambda c: c["eig"], reverse=True)
    selected: list[dict[str, Any]] = []
    min_sep = 0.15 * math.sqrt(dim)
    for c in ordered:
        if len(selected) >= k_top:
            break
        if all(float(np.linalg.norm(c["u_vec"] - s["u_vec"])) >= min_sep for s in selected):
            selected.append(c)
    if len(selected) < k_top:
        for c in ordered:
            if len(selected) >= k_top:
                break
            if any(c is s for s in selected):
                continue
            if all(float(np.linalg.norm(c["u_vec"] - s["u_vec"])) >= 1e-3 for s in selected):
                selected.append(c)

    serialized = [
        {
            "rank": idx + 1,
            "x": s["x"],
            "predictions": s["predictions"],
            "min_pairwise_sigma": round(s["min_pairwise_sigma"], 4),
            "max_pairwise_sigma": round(s["max_pairwise_sigma"], 4),
            "eig": round(s["eig"], 6),
        }
        for idx, s in enumerate(selected)
    ]
    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_OPTIMAL_EXPERIMENT",
            "models": model_names,
            "sigma": sig,
            "n_candidates": n_cand,
            "top_experiments": serialized,
            "best_experiment": serialized[0] if serialized else None,
            "best_eig": serialized[0]["eig"] if serialized else 0.0,
            "best_max_sigma": serialized[0]["max_pairwise_sigma"] if serialized else 0.0,
        }
    )
    _record(result)
    print(
        f"[PASS] Scientia design_experiment: best_eig={result['best_eig']:.4f}, "
        f"max_sigma={result['best_max_sigma']:.2f} ({len(serialized)} designs)"
    )
    return result


def _sympy_to_z3(expr: sp.Expr, z3_mod: Any, sym_to_z3: dict[sp.Symbol, Any]) -> Any:
    """Translate polynomial/rational SymPy expressions into Z3 Real AST."""
    if isinstance(expr, sp.Symbol):
        if expr in sym_to_z3:
            return sym_to_z3[expr]
        raise TypeError(f"Unbound symbol {expr}")
    if isinstance(expr, sp.Integer):
        return z3_mod.RealVal(int(expr))
    if isinstance(expr, sp.Rational):
        return z3_mod.Q(int(expr.p), int(expr.q))
    if isinstance(expr, sp.Float):
        rat = sp.Rational(str(expr))
        return z3_mod.Q(int(rat.p), int(rat.q))
    if isinstance(expr, sp.Add):
        args = [_sympy_to_z3(a, z3_mod, sym_to_z3) for a in expr.args]
        acc = args[0]
        for a in args[1:]:
            acc = acc + a
        return acc
    if isinstance(expr, sp.Mul):
        args = [_sympy_to_z3(a, z3_mod, sym_to_z3) for a in expr.args]
        acc = args[0]
        for a in args[1:]:
            acc = acc * a
        return acc
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if isinstance(exp, sp.Integer):
            e_int = int(exp)
            b_z3 = _sympy_to_z3(base, z3_mod, sym_to_z3)
            if e_int == 0:
                return z3_mod.RealVal(1)
            if e_int > 0 and e_int <= 16:
                acc = b_z3
                for _ in range(e_int - 1):
                    acc = acc * b_z3
                return acc
            if e_int < 0 and e_int >= -16:
                pos_acc = b_z3
                for _ in range((-e_int) - 1):
                    pos_acc = pos_acc * b_z3
                return z3_mod.RealVal(1) / pos_acc
        raise TypeError(f"Unsupported power for Z3: {expr}")
    raise TypeError(f"Unsupported expression node for Z3: {type(expr).__name__}")


def _z3_val_to_float(val: Any) -> float | None:
    try:
        if hasattr(val, "as_fraction"):
            fr = val.as_fraction()
            return float(fr.numerator) / float(fr.denominator)
        if hasattr(val, "approx"):
            a = val.approx(12)
            fr = a.as_fraction()
            return float(fr.numerator) / float(fr.denominator)
        return float(str(val).replace("?", ""))
    except Exception:
        return None


def _build_lean_skeleton(name: str, param_names: list[str], bounds: dict[str, tuple[float, float]], expr_str: str) -> str:
    safe_thm = _safe_ident(name, "conjecture")
    decls = [f"({_safe_ident(k)} : Real)" for k in param_names]
    hyps = [
        f"(h_{_safe_ident(k)} : {bounds[k][0]} <= {_safe_ident(k)} ∧ {_safe_ident(k)} <= {bounds[k][1]})"
        for k in param_names
    ]
    lean_expr = expr_str.replace("**", "^").replace("==", "=")
    return (
        f"theorem {safe_thm} {' '.join(decls)} {' '.join(hyps)} : {lean_expr} := by\n"
        f"  -- Prove in neurox_verify_lean (e.g., nlinarith, linarith, or positivity)\n"
        f"  assumption"
    )


def test_conjecture(
    name: str,
    expr_str: str,
    bounds: dict[str, tuple[float, float]],
    n_samples: int = 2000,
    use_z3: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Falsify numerically (LHS + corners + Nelder-Mead) and optionally prove via Z3."""
    clean_name = str(name or "").strip() or "conjecture"
    clean_expr = str(expr_str or "").strip()
    if not bounds:
        msg = "SCIENTIA_INVALID_INPUT: bounds must be a non-empty dict."
        _fail(msg)
        raise ValueError(msg)

    param_names = [str(k) for k in bounds.keys()]
    lo = np.array([float(bounds[k][0]) for k in param_names], dtype=float)
    hi = np.array([float(bounds[k][1]) for k in param_names], dtype=float)
    span = hi - lo
    dim = len(param_names)
    if np.any(span < 0.0):
        msg = "SCIENTIA_INVALID_INPUT: all bounds must satisfy high >= low."
        _fail(msg)
        raise ValueError(msg)

    syms = [sp.Symbol(k, real=True) for k in param_names]
    sym_map = {k: s for k, s in zip(param_names, syms)}

    # Split relational operator before sympify so SymPy doesn't collapse true
    # identities like ``x**2 >= 0`` (for real x) into BooleanTrue.
    rel_op: str | None = None
    lhs_expr: sp.Expr | None = None
    rhs_expr: sp.Expr | None = None
    for op_tok in ("<=", ">=", "==", "<", ">"):
        if op_tok in clean_expr:
            parts = clean_expr.split(op_tok)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                lhs_expr = sp.sympify(parts[0].strip(), locals=sym_map)
                rhs_expr = sp.sympify(parts[1].strip(), locals=sym_map)
                rel_op = op_tok
                break
    if rel_op is None or lhs_expr is None or rhs_expr is None:
        parsed = sp.sympify(clean_expr, locals=sym_map)
        if isinstance(parsed, sp.LessThan):
            lhs_expr, rhs_expr, rel_op = parsed.lhs, parsed.rhs, "<="
        elif isinstance(parsed, sp.StrictLessThan):
            lhs_expr, rhs_expr, rel_op = parsed.lhs, parsed.rhs, "<"
        elif isinstance(parsed, sp.GreaterThan):
            lhs_expr, rhs_expr, rel_op = parsed.lhs, parsed.rhs, ">="
        elif isinstance(parsed, sp.StrictGreaterThan):
            lhs_expr, rhs_expr, rel_op = parsed.lhs, parsed.rhs, ">"
        elif isinstance(parsed, sp.Equality):
            lhs_expr, rhs_expr, rel_op = parsed.lhs, parsed.rhs, "=="
        else:
            msg = f"SCIENTIA_INVALID_CONJECTURE: '{clean_expr}' must be a relational inequality or equality."
            _fail(msg)
            raise ValueError(msg)

    diff_expr = lhs_expr - rhs_expr
    diff_fn = sp.lambdify(syms, diff_expr, modules="numpy")
    lean_skeleton = _build_lean_skeleton(clean_name, param_names, bounds, clean_expr)

    def _violation_arr(X_mat: np.ndarray) -> np.ndarray:
        cols = [X_mat[:, j] for j in range(dim)]
        with np.errstate(all="ignore"):
            raw = np.asarray(diff_fn(*cols), dtype=float)
        if raw.ndim == 0:
            raw = np.full(X_mat.shape[0], float(raw), dtype=float)
        if rel_op in ("<=", "<"):
            viol = raw
        elif rel_op in (">=", ">"):
            viol = -raw
        else:
            viol = np.abs(raw)
        return np.where(np.isfinite(viol), viol, -np.inf)

    def _is_violated(viol_val: float) -> bool:
        if not math.isfinite(viol_val):
            return False
        if rel_op in ("<", ">"):
            return viol_val > -1e-12
        return viol_val > 1e-9

    # Phase A: LHS + up to 64 corners + Nelder-Mead violation maximization in [0, 1]^d.
    rng = np.random.default_rng(int(seed))
    n_s = max(16, int(n_samples))
    u_lhs = _lhs_unit(n_s, dim, rng)
    if dim <= 6:
        u_corners = np.array(list(itertools.product((0.0, 1.0), repeat=dim)), dtype=float)
    else:
        u_corners = rng.integers(0, 2, size=(64, dim)).astype(float)
    u_all = np.vstack([u_lhs, u_corners])
    X_all = np.clip(lo + u_all * span, lo, hi)
    viols = _violation_arr(X_all)
    worst_idx = int(np.argmax(viols))
    worst_viol = float(viols[worst_idx])
    worst_x = X_all[worst_idx].copy()
    worst_u = u_all[worst_idx].copy()

    def _witness(xv: np.ndarray) -> dict[str, float]:
        return {param_names[j]: float(xv[j]) for j in range(dim)}

    if _is_violated(worst_viol):
        res = _to_json_safe(
            {
                "event_type": "SCIENTIA_CONJECTURE",
                "name": clean_name,
                "expr_str": clean_expr,
                "bounds": bounds,
                "status": "REFUTED",
                "proof_method": "numeric_lhs",
                "counterexample": _witness(worst_x),
                "violation_magnitude": worst_viol,
                "lean_skeleton": lean_skeleton,
            }
        )
        _record(res)
        print(f"[PASS] Scientia test_conjecture '{clean_name}': REFUTED (viol={worst_viol:.4g})")
        return res

    # Local Nelder-Mead maximization of violation from worst sampled point.
    try:
        from scipy.optimize import minimize

        def _neg_viol(uv: Any) -> float:
            uc = np.clip(np.asarray(uv, dtype=float), 0.0, 1.0)
            xv = np.clip(lo + uc * span, lo, hi).reshape(1, dim)
            vv = float(_violation_arr(xv)[0])
            return -vv if math.isfinite(vv) else 1e9

        nm = minimize(
            _neg_viol,
            worst_u.copy(),
            method="Nelder-Mead",
            options={"maxfev": max(80, 40 * dim), "xatol": 1e-5, "fatol": 1e-7},
        )
        cand_u = np.clip(nm.x, 0.0, 1.0)
        cand_x = np.clip(lo + cand_u * span, lo, hi)
        cand_viol = float(_violation_arr(cand_x.reshape(1, dim))[0])
        if cand_viol > worst_viol:
            worst_viol = cand_viol
            worst_x = cand_x
    except Exception:
        pass

    if _is_violated(worst_viol):
        res = _to_json_safe(
            {
                "event_type": "SCIENTIA_CONJECTURE",
                "name": clean_name,
                "expr_str": clean_expr,
                "bounds": bounds,
                "status": "REFUTED",
                "proof_method": "numeric_nelder_mead",
                "counterexample": _witness(worst_x),
                "violation_magnitude": worst_viol,
                "lean_skeleton": lean_skeleton,
            }
        )
        _record(res)
        print(f"[PASS] Scientia test_conjecture '{clean_name}': REFUTED (viol={worst_viol:.4g})")
        return res

    # Phase B: Optional Z3 symbolic proof / counterexample for polynomial/rational expressions.
    status = "UNREFUTED_NUMERIC"
    proof_method = "numeric_only"
    counterexample: dict[str, float] | None = None
    viol_mag: float | None = None
    if use_z3:
        try:
            import z3

            z3_vars = {s: z3.Real(k) for k, s in zip(param_names, syms)}
            lhs_z3 = _sympy_to_z3(lhs_expr, z3, z3_vars)
            rhs_z3 = _sympy_to_z3(rhs_expr, z3, z3_vars)

            solver = z3.Solver()
            solver.set("timeout", 5000)
            for k, s in zip(param_names, syms):
                b_lo, b_hi = bounds[k]
                r_lo = sp.Rational(str(float(b_lo)))
                r_hi = sp.Rational(str(float(b_hi)))
                solver.add(z3_vars[s] >= z3.Q(int(r_lo.p), int(r_lo.q)))
                solver.add(z3_vars[s] <= z3.Q(int(r_hi.p), int(r_hi.q)))

            if rel_op == "<=":
                solver.add(lhs_z3 > rhs_z3)
            elif rel_op == "<":
                solver.add(lhs_z3 >= rhs_z3)
            elif rel_op == ">=":
                solver.add(lhs_z3 < rhs_z3)
            elif rel_op == ">":
                solver.add(lhs_z3 <= rhs_z3)
            else:
                solver.add(lhs_z3 != rhs_z3)

            chk = solver.check()
            if chk == z3.unsat:
                status = "PROVED_Z3"
                proof_method = "z3"
            elif chk == z3.sat:
                model = solver.model()
                wit: dict[str, float] = {}
                for k, s in zip(param_names, syms):
                    mv = model.eval(z3_vars[s], model_completion=True)
                    fv = _z3_val_to_float(mv)
                    if fv is not None:
                        wit[k] = fv
                if len(wit) == dim:
                    wx = np.array([[wit[k] for k in param_names]], dtype=float)
                    viol_mag = float(_violation_arr(wx)[0])
                    counterexample = wit
                status = "REFUTED"
                proof_method = "z3"
            else:
                status = "UNREFUTED_NUMERIC"
                proof_method = "z3_unknown"
        except Exception:
            status = "UNREFUTED_NUMERIC"
            proof_method = "numeric_fallback"

    res = _to_json_safe(
        {
            "event_type": "SCIENTIA_CONJECTURE",
            "name": clean_name,
            "expr_str": clean_expr,
            "bounds": bounds,
            "status": status,
            "proof_method": proof_method,
            "counterexample": counterexample,
            "violation_magnitude": viol_mag,
            "max_numeric_violation": worst_viol,
            "lean_skeleton": lean_skeleton,
        }
    )
    _record(res)
    print(f"[PASS] Scientia test_conjecture '{clean_name}': {status} ({proof_method})")
    return res
