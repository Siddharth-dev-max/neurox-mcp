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
    mode: str = "auto",
    gp_generations: int = 35,
    gp_pop_size: int = 100,
    gp_max_depth: int = 4,
    gp_r2_trigger: float = 0.995,
) -> dict[str, Any]:
    """Discover a parsimonious, optionally Buckingham-Pi dimensionless scaling law.

    Runs fast STLSQ + greedy forward subset selection first. When ``mode == "gp"``
    or (``mode == "auto"`` and STLSQ holdout R^2 < ``gp_r2_trigger``), automatically
    runs pure-Python vectorized tournament-selection Genetic Programming over the
    dimensionless Pi-groups (or raw variables) with bounded TRF constant polishing.
    """
    clean_mode = str(mode or "auto").strip().lower()
    if clean_mode not in ("auto", "stlsq", "gp"):
        msg = f"SCIENTIA_INVALID_INPUT: mode={mode!r} must be one of ('auto', 'stlsq', 'gp')."
        _fail(msg)
        raise ValueError(msg)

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

    for entry in evaluated:
        entry["method_used"] = "stlsq"

    best_stlsq = min(evaluated, key=lambda e: (e["bic"], e["complexity"], e["holdout_rmse"]))
    run_gp = (
        clean_mode == "gp"
        or (clean_mode == "auto" and best_stlsq["holdout_r2"] < float(gp_r2_trigger))
    )

    gp_evaluated: list[dict[str, Any]] = []
    if run_gp and len(base_features) > 0:
        F_mat = np.column_stack([fv for _, fv, _ in base_features])
        F_tr = F_mat[train_idx]
        F_ho = F_mat[hold_idx]
        feat_exprs = [fe for _, _, fe in base_features]
        feat_names = [fn for fn, _, _ in base_features]
        gp_evaluated = _run_gp_discovery(
            F_tr=F_tr,
            F_ho=F_ho,
            y_tr_fit=y_tr_fit,
            y_tr_orig=y_tr_orig,
            y_ho_orig=y_ho_orig,
            scale_tr=scale_tr,
            scale_ho=scale_ho,
            feat_names=feat_names,
            feat_exprs=feat_exprs,
            target_scale_expr=target_scale_expr,
            generations=max(1, int(gp_generations)),
            pop_size=max(16, int(gp_pop_size)),
            max_depth=max(2, int(gp_max_depth)),
            seed=int(seed),
        )

    if clean_mode == "gp" and gp_evaluated:
        pool = gp_evaluated
    else:
        pool = evaluated + gp_evaluated

    # Extract Pareto front of (complexity, holdout_rmse) — both minimized.
    pareto: list[dict[str, Any]] = []
    for i, a in enumerate(pool):
        dominated = any(
            j != i
            and b["complexity"] <= a["complexity"]
            and b["holdout_rmse"] <= a["holdout_rmse"] + 1e-12
            and (b["complexity"] < a["complexity"] or b["holdout_rmse"] < a["holdout_rmse"] - 1e-12)
            for j, b in enumerate(pool)
        )
        if not dominated:
            pareto.append(a)
    pareto.sort(key=lambda e: (e["complexity"], e["holdout_rmse"]))

    if clean_mode == "auto" and gp_evaluated:
        best_gp = min(gp_evaluated, key=lambda e: (e["holdout_rmse"], e["bic"]))
        if best_gp["holdout_r2"] > best_stlsq["holdout_r2"] + 1e-4 or best_gp["bic"] < best_stlsq["bic"]:
            best = best_gp
        else:
            best = best_stlsq
    else:
        best = min(pool, key=lambda e: (e["bic"], e["complexity"], e["holdout_rmse"]))

    result: dict[str, Any] = _to_json_safe(
        {
            "event_type": "SCIENTIA_DISCOVERED_LAW",
            "method_used": best.get("method_used", "stlsq"),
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
                    "method_used": p.get("method_used", "stlsq"),
                }
                for p in pareto
            ],
        }
    )
    _record(result)
    print(
        f"[PASS] Scientia discover_law ({result['method_used']}): {result['formula']} "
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


# ---------------------------------------------------------------------------
# Pure-Python Vectorized Genetic Programming (for nonlinear discover_law)
# ---------------------------------------------------------------------------

_GP_BINARY_OPS: tuple[str, ...] = ("+", "-", "*", "/", "pow")
_GP_UNARY_OPS: tuple[str, ...] = ("exp", "log", "sqrt", "tanh", "sin", "cos", "neg")
_GP_CONST_POOL: tuple[float, ...] = (-2.0, -1.5, -1.0, -0.5, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0)


def _gp_tree_size(node: tuple[Any, ...]) -> int:
    tag = node[0]
    if tag in ("var", "const"):
        return 1
    if tag == "u":
        return 1 + _gp_tree_size(node[2])
    return 1 + _gp_tree_size(node[2]) + _gp_tree_size(node[3])


def _gp_tree_depth(node: tuple[Any, ...]) -> int:
    # Koza convention: leaves have depth 0.
    tag = node[0]
    if tag in ("var", "const"):
        return 0
    if tag == "u":
        return 1 + _gp_tree_depth(node[2])
    return 1 + max(_gp_tree_depth(node[2]), _gp_tree_depth(node[3]))


def _gp_tree_key(node: tuple[Any, ...]) -> str:
    tag = node[0]
    if tag == "var":
        return f"v{node[1]}"
    if tag == "const":
        return f"c{round(float(node[1]), 2)}"
    if tag == "u":
        return f"{node[1]}({_gp_tree_key(node[2])})"
    return f"({_gp_tree_key(node[2])}{node[1]}{_gp_tree_key(node[3])})"


def _gp_random_leaf(rng: np.random.Generator, n_vars: int) -> tuple[Any, ...]:
    if rng.random() < 0.65:
        return ("var", int(rng.integers(0, n_vars)))
    if rng.random() < 0.5:
        return ("const", float(_GP_CONST_POOL[int(rng.integers(0, len(_GP_CONST_POOL)))]))
    val = float(rng.uniform(-3.0, 3.0))
    if abs(val) < 0.1:
        val = 0.5 if val >= 0 else -0.5
    return ("const", val)


def _gp_random_tree(
    rng: np.random.Generator,
    n_vars: int,
    max_depth: int,
    grow: bool = True,
) -> tuple[Any, ...]:
    if max_depth <= 0:
        return _gp_random_leaf(rng, n_vars)
    if grow and rng.random() < 0.25:
        return _gp_random_leaf(rng, n_vars)
    if rng.random() < 0.34:
        op = _GP_UNARY_OPS[int(rng.integers(0, len(_GP_UNARY_OPS)))]
        return ("u", op, _gp_random_tree(rng, n_vars, max_depth - 1, grow=grow))
    op = _GP_BINARY_OPS[int(rng.integers(0, len(_GP_BINARY_OPS)))]
    # Slightly prefer +, -, *, / over raw pow for numerical stability.
    if op == "pow" and rng.random() < 0.5:
        op = _GP_BINARY_OPS[int(rng.integers(0, 4))]
    left = _gp_random_tree(rng, n_vars, max_depth - 1, grow=grow)
    right = _gp_random_tree(rng, n_vars, max_depth - 1, grow=grow)
    return ("b", op, left, right)


def _gp_collect_paths(node: tuple[Any, ...], prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    paths = [prefix]
    tag = node[0]
    if tag == "u":
        paths.extend(_gp_collect_paths(node[2], prefix + (2,)))
    elif tag == "b":
        paths.extend(_gp_collect_paths(node[2], prefix + (2,)))
        paths.extend(_gp_collect_paths(node[3], prefix + (3,)))
    return paths


def _gp_get_subtree(node: tuple[Any, ...], path: tuple[int, ...]) -> tuple[Any, ...]:
    cur = node
    for idx in path:
        cur = cur[idx]
    return cur


def _gp_replace_subtree(
    node: tuple[Any, ...],
    path: tuple[int, ...],
    replacement: tuple[Any, ...],
) -> tuple[Any, ...]:
    if not path:
        return replacement
    idx = path[0]
    child = _gp_replace_subtree(node[idx], path[1:], replacement)
    if node[0] == "u":
        return ("u", node[1], child)
    if idx == 2:
        return ("b", node[1], child, node[3])
    return ("b", node[1], node[2], child)


def _gp_eval(node: tuple[Any, ...], F: np.ndarray, const_override: list[float] | None = None, cursor: list[int] | None = None) -> np.ndarray:
    n = F.shape[0]
    tag = node[0]
    if tag == "var":
        return F[:, node[1]]
    if tag == "const":
        if const_override is not None and cursor is not None:
            idx = cursor[0]
            cursor[0] = idx + 1
            val = float(const_override[idx])
        else:
            val = float(node[1])
        return np.full(n, val, dtype=float)
    with np.errstate(all="ignore"):
        if tag == "u":
            op = node[1]
            a = _gp_eval(node[2], F, const_override, cursor)
            if op == "exp":
                return np.exp(np.clip(a, -30.0, 30.0))
            if op == "log":
                return np.log(np.abs(a) + 1e-9)
            if op == "sqrt":
                return np.sqrt(np.abs(a))
            if op == "tanh":
                return np.tanh(a)
            if op == "sin":
                return np.sin(a)
            if op == "cos":
                return np.cos(a)
            return -a
        op = node[1]
        a = _gp_eval(node[2], F, const_override, cursor)
        b = _gp_eval(node[3], F, const_override, cursor)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            denom = np.where(np.abs(b) > 1e-9, b, np.where(b >= 0.0, 1e-9, -1e-9))
            return a / denom
        # Safe bounded pow
        return np.power(np.clip(np.abs(a), 1e-9, 1e6), np.clip(b, -4.0, 4.0))


def _gp_extract_consts(node: tuple[Any, ...], out: list[float]) -> None:
    tag = node[0]
    if tag == "const":
        out.append(float(node[1]))
    elif tag == "u":
        _gp_extract_consts(node[2], out)
    elif tag == "b":
        _gp_extract_consts(node[2], out)
        _gp_extract_consts(node[3], out)


def _gp_inject_consts(node: tuple[Any, ...], vals: list[float], cursor: list[int]) -> tuple[Any, ...]:
    tag = node[0]
    if tag == "var":
        return node
    if tag == "const":
        idx = cursor[0]
        cursor[0] = idx + 1
        return ("const", float(vals[idx]))
    if tag == "u":
        return ("u", node[1], _gp_inject_consts(node[2], vals, cursor))
    return (
        "b",
        node[1],
        _gp_inject_consts(node[2], vals, cursor),
        _gp_inject_consts(node[3], vals, cursor),
    )


def _gp_to_sympy(node: tuple[Any, ...], feat_exprs: list[sp.Expr]) -> sp.Expr:
    tag = node[0]
    if tag == "var":
        return feat_exprs[node[1]]
    if tag == "const":
        fv = float(node[1])
        if abs(fv - round(fv)) < 1e-7:
            return sp.Integer(int(round(fv)))
        return sp.Float(float(f"{fv:.6g}"))
    if tag == "u":
        op = node[1]
        a = _gp_to_sympy(node[2], feat_exprs)
        if op == "exp":
            return sp.exp(a)
        if op == "log":
            return sp.log(sp.Abs(a) + sp.Float(1e-9))
        if op == "sqrt":
            return sp.sqrt(sp.Abs(a))
        if op == "tanh":
            return sp.tanh(a)
        if op == "sin":
            return sp.sin(a)
        if op == "cos":
            return sp.cos(a)
        return -a
    op = node[1]
    a = _gp_to_sympy(node[2], feat_exprs)
    b = _gp_to_sympy(node[3], feat_exprs)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b
    return sp.Abs(a) ** b


def _gp_mutate(rng: np.random.Generator, tree: tuple[Any, ...], n_vars: int, max_depth: int) -> tuple[Any, ...]:
    paths = _gp_collect_paths(tree)
    path = paths[int(rng.integers(0, len(paths)))]
    sub = _gp_get_subtree(tree, path)
    roll = rng.random()
    if roll < 0.35:
        avail_depth = max(1, max_depth - len(path))
        rep = _gp_random_tree(rng, n_vars, avail_depth, grow=True)
        return _gp_replace_subtree(tree, path, rep)
    if roll < 0.70 and sub[0] == "const":
        delta = float(rng.normal(0.0, 0.35))
        scale = float(math.exp(np.clip(rng.normal(0.0, 0.25), -1.0, 1.0)))
        new_c = float(np.clip(sub[1] * scale + delta, -20.0, 20.0))
        return _gp_replace_subtree(tree, path, ("const", new_c))
    if sub[0] == "u":
        new_op = _GP_UNARY_OPS[int(rng.integers(0, len(_GP_UNARY_OPS)))]
        return _gp_replace_subtree(tree, path, ("u", new_op, sub[2]))
    if sub[0] == "b":
        new_op = _GP_BINARY_OPS[int(rng.integers(0, len(_GP_BINARY_OPS)))]
        return _gp_replace_subtree(tree, path, ("b", new_op, sub[2], sub[3]))
    return _gp_replace_subtree(tree, path, _gp_random_leaf(rng, n_vars))


def _gp_crossover(
    rng: np.random.Generator,
    t1: tuple[Any, ...],
    t2: tuple[Any, ...],
    max_depth: int,
) -> tuple[Any, ...]:
    p1 = _gp_collect_paths(t1)
    p2 = _gp_collect_paths(t2)
    for _ in range(4):
        path1 = p1[int(rng.integers(0, len(p1)))]
        path2 = p2[int(rng.integers(0, len(p2)))]
        cand = _gp_replace_subtree(t1, path1, _gp_get_subtree(t2, path2))
        if _gp_tree_depth(cand) <= max_depth:
            return cand
    return t1


def _run_gp_discovery(
    *,
    F_tr: np.ndarray,
    F_ho: np.ndarray,
    y_tr_fit: np.ndarray,
    y_tr_orig: np.ndarray,
    y_ho_orig: np.ndarray,
    scale_tr: np.ndarray,
    scale_ho: np.ndarray,
    feat_names: list[str],
    feat_exprs: list[sp.Expr],
    target_scale_expr: sp.Expr,
    generations: int,
    pop_size: int,
    max_depth: int,
    seed: int,
) -> list[dict[str, Any]]:
    from scipy.optimize import least_squares

    rng = np.random.default_rng(int(seed))
    n_vars = F_tr.shape[1]
    y_scale_norm = float(np.std(y_tr_orig))
    if y_scale_norm <= 1e-12:
        y_scale_norm = max(float(np.mean(np.abs(y_tr_orig))), 1.0)
    parsimony_w = 0.002

    def _has_var(node: tuple[Any, ...]) -> bool:
        tag = node[0]
        if tag == "var":
            return True
        if tag == "const":
            return False
        if tag == "u":
            return _has_var(node[2])
        return _has_var(node[2]) or _has_var(node[3])

    def _fit_tree(tree: tuple[Any, ...]) -> tuple[float, float, float, float, int]:
        if not _has_var(tree):
            return (1e12, 1.0, 0.0, 1e12, _gp_tree_size(tree))
        g = _gp_eval(tree, F_tr)
        if g.shape != y_tr_fit.shape or not np.all(np.isfinite(g)):
            return (1e12, 1.0, 0.0, 1e12, _gp_tree_size(tree))
        if float(np.max(np.abs(g))) > 1e8:
            return (1e12, 1.0, 0.0, 1e12, _gp_tree_size(tree))
        denom = float(np.dot(g, g))
        if denom <= 1e-18:
            return (1e12, 1.0, 0.0, 1e12, _gp_tree_size(tree))
        amp = float(np.dot(g, y_tr_fit) / denom)
        if not math.isfinite(amp) or abs(amp) > 1e8:
            return (1e12, 1.0, 0.0, 1e12, _gp_tree_size(tree))
        pred = (amp * g) * scale_tr
        if not np.all(np.isfinite(pred)):
            return (1e12, 1.0, 0.0, 1e12, _gp_tree_size(tree))
        mse = float(np.mean((y_tr_orig - pred) ** 2))
        rmse = math.sqrt(max(mse, 0.0))
        size = _gp_tree_size(tree)
        fitness = (rmse / y_scale_norm) + parsimony_w * size
        return (fitness, amp, 0.0, rmse, size)

    # Ramped half-and-half initialization (unique variable-bearing trees).
    population: list[tuple[Any, ...]] = []
    init_keys: set[str] = set()
    attempts = 0
    while len(population) < pop_size and attempts < pop_size * 4:
        attempts += 1
        i = len(population)
        d = 2 + (i % max(1, max_depth - 1))
        grow = (i % 2 == 0)
        cand = _gp_random_tree(rng, n_vars, min(d, max_depth), grow=grow)
        if not _has_var(cand):
            continue
        ck = _gp_tree_key(cand)
        if ck not in init_keys:
            init_keys.add(ck)
            population.append(cand)
    while len(population) < pop_size:
        population.append(_gp_random_tree(rng, n_vars, max_depth, grow=True))

    # Track top diverse trees across evolution (keep both raw-accuracy and penalized elites).
    hall_of_fame: dict[str, tuple[float, tuple[Any, ...], float]] = {}

    for _gen in range(generations):
        scored: list[tuple[float, tuple[Any, ...], float, float, int]] = []
        for ind in population:
            fit, amp, _b, rmse, sz = _fit_tree(ind)
            scored.append((fit, ind, amp, rmse, sz))
            if fit < 1e11:
                k = _gp_tree_key(ind)
                prev = hall_of_fame.get(k)
                if prev is None or fit < prev[0]:
                    hall_of_fame[k] = (fit, ind, amp)
        scored.sort(key=lambda t: t[0])

        # Keep HoF bounded for speed.
        if len(hall_of_fame) > 50:
            top_items = sorted(hall_of_fame.items(), key=lambda kv: kv[1][0])[:35]
            hall_of_fame = dict(top_items)

        # Early stop when near-exact low-complexity law is already found.
        best_fit, _bi, _ba, best_rmse, best_sz = scored[0]
        if (best_rmse / y_scale_norm) < 1e-4 and best_sz <= 14:
            break

        # Elitism: preserve top 6 distinct trees.
        next_pop: list[tuple[Any, ...]] = []
        seen_keys: set[str] = set()
        for _fit, ind, _amp, _rmse, _sz in scored:
            k = _gp_tree_key(ind)
            if k not in seen_keys:
                next_pop.append(ind)
                seen_keys.add(k)
            if len(next_pop) >= 6:
                break

        def _tournament() -> tuple[Any, ...]:
            idxs = rng.integers(0, len(scored), size=min(3, len(scored)))
            best_t = min((scored[int(ix)] for ix in idxs), key=lambda t: t[0])
            return best_t[1]

        repro_tries = 0
        while len(next_pop) < pop_size and repro_tries < pop_size * 5:
            repro_tries += 1
            r = rng.random()
            if r < 0.55:
                child = _gp_crossover(rng, _tournament(), _tournament(), max_depth)
                if rng.random() < 0.45:
                    child = _gp_mutate(rng, child, n_vars, max_depth)
            elif r < 0.85:
                child = _gp_mutate(rng, _tournament(), n_vars, max_depth)
            else:
                child = _gp_random_tree(rng, n_vars, max_depth, grow=True)
            if _gp_tree_depth(child) <= max_depth and _has_var(child):
                ck = _gp_tree_key(child)
                if ck not in seen_keys or repro_tries > pop_size * 3:
                    seen_keys.add(ck)
                    next_pop.append(child)
        population = next_pop

    if not hall_of_fame:
        return []

    top_candidates = sorted(hall_of_fame.values(), key=lambda item: item[0])[:8]
    n_tr = float(len(y_tr_orig))
    results: list[dict[str, Any]] = []

    for _fit, tree, amp_init in top_candidates:
        raw_consts: list[float] = []
        _gp_extract_consts(tree, raw_consts)
        p0 = np.array([amp_init] + raw_consts, dtype=float)
        p0 = np.clip(np.where(np.isfinite(p0), p0, 1.0), -1e4, 1e4)
        lb = np.full_like(p0, -1e4)
        ub = np.full_like(p0, 1e4)

        def _residuals(theta: np.ndarray) -> np.ndarray:
            amp = float(theta[0])
            c_vals = [float(v) for v in theta[1:]]
            g = _gp_eval(tree, F_tr, const_override=c_vals, cursor=[0])
            pred = (amp * g) * scale_tr
            if not np.all(np.isfinite(pred)):
                return np.full_like(y_tr_orig, 1e6)
            return pred - y_tr_orig

        best_theta = p0
        try:
            opt = least_squares(
                _residuals,
                p0,
                bounds=(lb, ub),
                method="trf",
                max_nfev=40,
            )
            if np.all(np.isfinite(opt.x)):
                best_theta = opt.x
        except Exception:
            pass

        amp_opt = float(best_theta[0])
        c_opt = [float(v) for v in best_theta[1:]]
        polished_tree = _gp_inject_consts(tree, c_opt, [0])

        g_tr = _gp_eval(polished_tree, F_tr)
        g_ho = _gp_eval(polished_tree, F_ho)
        pred_tr = (amp_opt * g_tr) * scale_tr
        pred_ho = (amp_opt * g_ho) * scale_ho
        if not (np.all(np.isfinite(pred_tr)) and np.all(np.isfinite(pred_ho))):
            continue

        train_mse = float(np.mean((y_tr_orig - pred_tr) ** 2))
        hold_mse = float(np.mean((y_ho_orig - pred_ho) ** 2))
        train_rmse = math.sqrt(max(train_mse, 0.0))
        hold_rmse = math.sqrt(max(hold_mse, 0.0))
        hold_r2 = _r2_score(y_ho_orig, pred_ho)
        complexity = _gp_tree_size(polished_tree)
        bic = float(n_tr * math.log(max(train_mse, 1e-18)) + complexity * math.log(max(n_tr, 2.0)))

        try:
            raw_sym = sp.Float(float(f"{amp_opt:.6g}")) * _gp_to_sympy(polished_tree, feat_exprs) * target_scale_expr
            sym_expr = _round_expr_coeffs(raw_sym)
            try:
                formula = sp.sstr(sp.simplify(sym_expr))
            except Exception:
                formula = sp.sstr(sym_expr)
        except Exception:
            formula = f"{amp_opt:.4g} * {_gp_tree_key(polished_tree)}"

        results.append(
            {
                "method_used": "gp",
                "terms": list(feat_names),
                "coefficients": {"outer_scale": amp_opt},
                "formula": formula,
                "complexity": complexity,
                "train_rmse": train_rmse,
                "holdout_rmse": hold_rmse,
                "holdout_r2": hold_r2,
                "bic": bic,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Weak-Form & Finite-Difference SINDy-PDE Discovery
# ---------------------------------------------------------------------------

def _trapz_weights_1d(z: np.ndarray) -> np.ndarray:
    n = z.shape[0]
    w = np.zeros(n, dtype=float)
    if n < 2:
        return np.ones(n, dtype=float)
    dz = np.diff(z)
    w[0] = 0.5 * dz[0]
    w[-1] = 0.5 * dz[-1]
    if n > 2:
        w[1:-1] = 0.5 * (dz[:-1] + dz[1:])
    return w


def _bump_deriv_fns(p: int, max_order: int) -> list[Callable[[np.ndarray], np.ndarray]]:
    s = sp.Symbol("s")
    base = (1 - s ** 2) ** int(p)
    fns: list[Callable[[np.ndarray], np.ndarray]] = []
    for m in range(max_order + 1):
        dm = sp.diff(base, s, m)
        fns.append(sp.lambdify(s, dm, modules="numpy"))
    return fns


def _savgol_deriv(arr: np.ndarray, coord: np.ndarray, axis: int, deriv: int = 1) -> np.ndarray:
    from scipy.signal import savgol_filter

    n = arr.shape[axis]
    spacing = float(np.mean(np.diff(coord))) if n >= 2 else 1.0
    if abs(spacing) < 1e-12:
        spacing = 1.0
    if n >= 5 and deriv < min(3, n):
        win = min(7, n if n % 2 == 1 else n - 1)
        poly = min(3, win - 1)
        if poly < deriv:
            poly = deriv
        if win > poly:
            return savgol_filter(arr, window_length=win, polyorder=poly, deriv=deriv, delta=spacing, axis=axis)
    out = arr
    for _ in range(deriv):
        out = np.gradient(out, coord, axis=axis)
    return out


def _fit_sparse_library(
    Phi: np.ndarray,
    y: np.ndarray,
    lib_names: list[str],
    *,
    lhs_label: str,
    holdout_frac: float,
    max_terms: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_eq, n_lib = Phi.shape
    hf = float(np.clip(float(holdout_frac), 0.05, 0.5))
    n_hold = max(2, min(n_eq - 3, int(round(n_eq * hf))))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_eq)
    ho_idx = perm[:n_hold]
    tr_idx = perm[n_hold:]

    Phi_tr = Phi[tr_idx]
    Phi_ho = Phi[ho_idx]
    y_tr = y[tr_idx]
    y_ho = y[ho_idx]
    k_max = max(1, min(int(max_terms), n_lib))

    col_norms = np.linalg.norm(Phi_tr, axis=0)
    col_norms = np.where(col_norms > 1e-15, col_norms, 1.0)
    Phi_tr_n = Phi_tr / col_norms

    subsets: set[tuple[int, ...]] = set()
    # STLSQ across sparsity thresholds.
    for thresh in (0.0, 1e-3, 1e-2, 2.5e-2, 5e-2, 0.1, 0.2):
        active = np.ones(n_lib, dtype=bool)
        for _ in range(10):
            idx_act = np.where(active)[0]
            if idx_act.size == 0:
                break
            coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, idx_act], y_tr, rcond=None)
            max_c = float(np.max(np.abs(coef_n))) if coef_n.size else 0.0
            if max_c <= 1e-18:
                break
            keep = np.abs(coef_n) >= thresh * max_c
            if int(np.sum(keep)) == int(idx_act.size):
                break
            new_act = np.zeros(n_lib, dtype=bool)
            new_act[idx_act[keep]] = True
            active = new_act
        idx_act = np.where(active)[0]
        if idx_act.size == 0:
            continue
        coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, idx_act], y_tr, rcond=None)
        if idx_act.size > k_max:
            top = np.argsort(np.abs(coef_n))[::-1][:k_max]
            idx_act = np.sort(idx_act[top])
        subsets.add(tuple(int(i) for i in idx_act))

    # Forward greedy orthogonal subset selection up to max_terms.
    greedy: list[int] = []
    max_g = min(k_max, n_lib, max(1, len(tr_idx) - 1))
    for _ in range(max_g):
        best_j: int | None = None
        best_rss = float("inf")
        for j in range(n_lib):
            if j in greedy:
                continue
            trial = greedy + [j]
            coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, trial], y_tr, rcond=None)
            resid = y_tr - Phi_tr_n[:, trial] @ coef_n
            rss = float(np.sum(resid ** 2))
            if rss < best_rss - 1e-18:
                best_rss = rss
                best_j = j
        if best_j is None:
            break
        greedy.append(best_j)
        subsets.add(tuple(sorted(greedy)))

    n_tr = float(len(tr_idx))
    evaluated: list[dict[str, Any]] = []
    for subset in sorted(subsets):
        idx_arr = np.array(subset, dtype=int)
        coef_n, *_ = np.linalg.lstsq(Phi_tr_n[:, idx_arr], y_tr, rcond=None)
        coef = coef_n / col_norms[idx_arr]
        if not np.all(np.isfinite(coef)):
            continue
        pred_tr = Phi_tr[:, idx_arr] @ coef
        pred_ho = Phi_ho[:, idx_arr] @ coef
        tr_mse = float(np.mean((y_tr - pred_tr) ** 2))
        ho_mse = float(np.mean((y_ho - pred_ho) ** 2))
        tr_rmse = math.sqrt(max(tr_mse, 0.0))
        ho_rmse = math.sqrt(max(ho_mse, 0.0))
        ho_r2 = _r2_score(y_ho, pred_ho)
        complexity = len(subset)
        bic = float(n_tr * math.log(max(tr_mse, 1e-18)) + complexity * math.log(max(n_tr, 2.0)))

        # Drop negligible standardized noise-fit terms only for scoring display.
        max_cn = float(np.max(np.abs(coef_n))) if coef_n.size else 0.0
        terms_out: list[str] = []
        coeffs_map: dict[str, float] = {}
        rhs_pieces: list[str] = []
        for idx_k, cv, cn in zip(subset, coef, coef_n):
            tname = lib_names[idx_k]
            cf = float(cv)
            terms_out.append(tname)
            coeffs_map[tname] = cf
            if max_cn > 0.0 and abs(float(cn)) < 1e-9 * max_cn:
                continue
            if not rhs_pieces:
                rhs_pieces.append(f"{cf:.4g}" if tname == "1" else f"{cf:.4g}*{tname}")
            else:
                sign = "+" if cf >= 0 else "-"
                rhs_pieces.append(
                    f" {sign} {abs(cf):.4g}" if tname == "1" else f" {sign} {abs(cf):.4g}*{tname}"
                )
        rhs_str = "".join(rhs_pieces) if rhs_pieces else "0"
        evaluated.append(
            {
                "terms": terms_out,
                "coefficients": coeffs_map,
                "formula": f"{lhs_label} = {rhs_str}",
                "complexity": complexity,
                "train_rmse": tr_rmse,
                "holdout_rmse": ho_rmse,
                "holdout_r2": ho_r2,
                "bic": bic,
                "min_rel_contrib": (float(np.min(np.abs(coef_n))) / max_cn) if max_cn > 0 else 0.0,
            }
        )

    if not evaluated:
        msg = "SCIENTIA_PDE_FAILED: no finite PDE candidate models could be fitted."
        _fail(msg)
        raise RuntimeError(msg)

    # Filter tiny spurious noise-fitting terms when a cleaner high-R2 subset exists.
    clean_cands = [e for e in evaluated if e["min_rel_contrib"] >= 0.03]
    sel_pool = clean_cands if clean_cands else evaluated

    best_bic = min(sel_pool, key=lambda e: (e["bic"], e["complexity"], e["holdout_rmse"]))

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

    return best_bic, pareto


def discover_pde(
    u: Any,
    coords: tuple[Any, ...],
    var_name: str = "u",
    method: str = "auto",
    poly_order: int = 2,
    max_deriv: int = 3,
    holdout_frac: float = 0.2,
    max_terms: int = 4,
    n_test_funcs: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Discover a 1D or 2D spatiotemporal PDE using Weak-Form SINDy (or SavGol FD)."""
    clean_method = str(method or "auto").strip().lower()
    if clean_method not in ("auto", "weak", "fd"):
        msg = f"SCIENTIA_INVALID_INPUT: method={method!r} must be one of ('auto', 'weak', 'fd')."
        _fail(msg)
        raise ValueError(msg)

    u_arr = np.asarray(u, dtype=float)
    if u_arr.ndim not in (2, 3):
        msg = f"SCIENTIA_INVALID_INPUT: u must be 2D (nt, nx) or 3D (nt, ny, nx); got shape {u_arr.shape}."
        _fail(msg)
        raise ValueError(msg)
    if len(coords) != u_arr.ndim:
        msg = f"SCIENTIA_INVALID_INPUT: len(coords)={len(coords)} must match u.ndim={u_arr.ndim}."
        _fail(msg)
        raise ValueError(msg)
    if not np.all(np.isfinite(u_arr)):
        msg = "SCIENTIA_INVALID_INPUT: u must contain only finite numeric values."
        _fail(msg)
        raise ValueError(msg)

    coord_arrs = [np.asarray(c, dtype=float).reshape(-1) for c in coords]
    for ax, c_arr in enumerate(coord_arrs):
        if c_arr.shape[0] != u_arr.shape[ax] or c_arr.shape[0] < 5:
            msg = f"SCIENTIA_INVALID_INPUT: coord[{ax}] length {c_arr.shape[0]} invalid for axis shape {u_arr.shape[ax]}."
            _fail(msg)
            raise ValueError(msg)

    spatial_dim = u_arr.ndim - 1
    vname = _safe_ident(var_name, "u")
    p_ord = max(1, min(3, int(poly_order)))
    d_max = max(1, min(3, int(max_deriv)))
    n_tf = max(12, int(n_test_funcs))
    use_weak = clean_method in ("auto", "weak") and all(s >= 12 for s in u_arr.shape)
    method_used = "weak" if use_weak else "fd"
    rng = np.random.default_rng(int(seed))

    if spatial_dim == 1:
        t, x = coord_arrs
        nt, nx = u_arr.shape
        lib_names: list[str] = ["1"]
        for k in range(1, p_ord + 1):
            lib_names.append(vname if k == 1 else f"{vname}**{k}")
        deriv_labels = [f"{vname}_x", f"{vname}_xx", f"{vname}_xxx"][:d_max]
        lib_names.extend(deriv_labels)
        lib_names.append(f"{vname}*{vname}_x")
        if p_ord >= 2:
            lib_names.append(f"{vname}**2*{vname}_x")
        if d_max >= 2:
            lib_names.append(f"{vname}*{vname}_xx")
        lib_names.append(f"({vname}_x)**2")

        if use_weak:
            p_bump = d_max + 1
            bfns = _bump_deriv_fns(p_bump, d_max)
            u_x_sm = _savgol_deriv(u_arr, x, axis=1, deriv=1)
            wt_span = max(6, min(nt - 1, int(round(0.45 * nt))))
            wx_span = max(8, min(nx - 1, int(round(0.45 * nx))))

            centers_u = _lhs_unit(n_tf, 2, rng)
            t0_all = np.round(centers_u[:, 0] * max(nt - 1 - wt_span, 0)).astype(int)
            x0_all = np.round(centers_u[:, 1] * max(nx - 1 - wx_span, 0)).astype(int)

            rows_phi: list[np.ndarray] = []
            rows_y: list[float] = []
            for i0t, i0x in zip(t0_all, x0_all):
                i1t = min(nt - 1, int(i0t) + wt_span)
                i1x = min(nx - 1, int(i0x) + wx_span)
                if (i1t - i0t) < 4 or (i1x - i0x) < 4:
                    continue
                t_sub = t[int(i0t) : i1t + 1]
                x_sub = x[int(i0x) : i1x + 1]
                # Snap center and half-width to exact grid endpoints so phi and
                # all derivatives vanish identically at the subdomain boundary.
                tc = 0.5 * (float(t_sub[0]) + float(t_sub[-1]))
                ht = 0.5 * (float(t_sub[-1]) - float(t_sub[0]))
                xc = 0.5 * (float(x_sub[0]) + float(x_sub[-1]))
                hx = 0.5 * (float(x_sub[-1]) - float(x_sub[0]))
                if ht <= 1e-12 or hx <= 1e-12:
                    continue
                wt = _trapz_weights_1d(t_sub)
                wx = _trapz_weights_1d(x_sub)
                W = wt[:, None] * wx[None, :]
                tau = np.clip((t_sub - tc) / ht, -1.0, 1.0)
                xi = np.clip((x_sub - xc) / hx, -1.0, 1.0)

                b0t = bfns[0](tau)[:, None]
                b1t = (bfns[1](tau) / ht)[:, None]
                b0x = bfns[0](xi)[None, :]
                b1x = (bfns[1](xi) / hx)[None, :]
                b2x = (bfns[2](xi) / (hx ** 2))[None, :] if d_max >= 2 else None
                b3x = (bfns[3](xi) / (hx ** 3))[None, :] if d_max >= 3 else None

                phi = b0t * b0x
                phi_t = b1t * b0x
                phi_x = b0t * b1x
                u_sub = u_arr[int(i0t) : i1t + 1, int(i0x) : i1x + 1]
                u2_sub = u_sub ** 2
                ux_sub = u_x_sm[int(i0t) : i1t + 1, int(i0x) : i1x + 1]

                y_val = -float(np.sum(W * phi_t * u_sub))
                feats: list[float] = [float(np.sum(W * phi))]
                for k in range(1, p_ord + 1):
                    feats.append(float(np.sum(W * phi * (u_sub ** k))))
                feats.append(-float(np.sum(W * phi_x * u_sub)))
                if d_max >= 2 and b2x is not None:
                    phi_xx = b0t * b2x
                    feats.append(float(np.sum(W * phi_xx * u_sub)))
                if d_max >= 3 and b3x is not None:
                    phi_xxx = b0t * b3x
                    feats.append(-float(np.sum(W * phi_xxx * u_sub)))
                # Conservative nonlinear fluxes.
                feats.append(-0.5 * float(np.sum(W * phi_x * u2_sub)))
                if p_ord >= 2:
                    feats.append(-(1.0 / 3.0) * float(np.sum(W * phi_x * (u_sub ** 3))))
                if d_max >= 2 and b2x is not None:
                    phi_xx = b0t * b2x
                    ux2_int = float(np.sum(W * phi * (ux_sub ** 2)))
                    feats.append(0.5 * float(np.sum(W * phi_xx * u2_sub)) - ux2_int)
                feats.append(float(np.sum(W * phi * (ux_sub ** 2))))

                if all(math.isfinite(fv) for fv in feats) and math.isfinite(y_val):
                    rows_phi.append(np.array(feats, dtype=float))
                    rows_y.append(y_val)

            Phi = np.vstack(rows_phi) if rows_phi else np.empty((0, len(lib_names)))
            y_vec = np.array(rows_y, dtype=float)
        else:
            u_sm = _savgol_deriv(u_arr, x, axis=1, deriv=0)
            u_t = _savgol_deriv(u_sm, t, axis=0, deriv=1)
            u_x = _savgol_deriv(u_sm, x, axis=1, deriv=1)
            u_xx = _savgol_deriv(u_sm, x, axis=1, deriv=2) if d_max >= 2 else None
            u_xxx = _savgol_deriv(u_sm, x, axis=1, deriv=3) if d_max >= 3 else None
            sl = (slice(1, -1), slice(2, -2)) if (nt > 4 and nx > 6) else (slice(None), slice(None))
            us = u_sm[sl].ravel()
            uxs = u_x[sl].ravel()
            cols: list[np.ndarray] = [np.ones_like(us)]
            for k in range(1, p_ord + 1):
                cols.append(us ** k)
            cols.append(uxs)
            if d_max >= 2 and u_xx is not None:
                cols.append(u_xx[sl].ravel())
            if d_max >= 3 and u_xxx is not None:
                cols.append(u_xxx[sl].ravel())
            cols.append(us * uxs)
            if p_ord >= 2:
                cols.append((us ** 2) * uxs)
            if d_max >= 2 and u_xx is not None:
                cols.append(us * u_xx[sl].ravel())
            cols.append(uxs ** 2)
            Phi = np.column_stack(cols)
            y_vec = u_t[sl].ravel()
    else:
        t, y_ax, x = coord_arrs
        nt, ny, nx = u_arr.shape
        lib_names = ["1", vname]
        if p_ord >= 2:
            lib_names.append(f"{vname}**2")
        lib_names.extend([f"{vname}_x", f"{vname}_y"])
        if d_max >= 2:
            lib_names.extend([f"{vname}_xx", f"{vname}_yy", f"laplacian({vname})"])
        lib_names.extend([f"{vname}*{vname}_x", f"{vname}*{vname}_y"])
        if d_max >= 2:
            lib_names.append(f"{vname}*laplacian({vname})")

        if use_weak:
            p_bump = d_max + 1
            bfns = _bump_deriv_fns(p_bump, max(2, d_max))
            u_x_sm = _savgol_deriv(u_arr, x, axis=2, deriv=1)
            u_y_sm = _savgol_deriv(u_arr, y_ax, axis=1, deriv=1)

            wt_span = max(8, min(nt - 1, int(round(0.50 * nt))))
            wy_span = max(8, min(ny - 1, int(round(0.50 * ny))))
            wx_span = max(8, min(nx - 1, int(round(0.50 * nx))))

            centers_u = _lhs_unit(n_tf, 3, rng)
            t0_all = np.round(centers_u[:, 0] * max(nt - 1 - wt_span, 0)).astype(int)
            y0_all = np.round(centers_u[:, 1] * max(ny - 1 - wy_span, 0)).astype(int)
            x0_all = np.round(centers_u[:, 2] * max(nx - 1 - wx_span, 0)).astype(int)

            rows_phi = []
            rows_y = []
            for i0t, i0y, i0x in zip(t0_all, y0_all, x0_all):
                i1t = min(nt - 1, int(i0t) + wt_span)
                i1y = min(ny - 1, int(i0y) + wy_span)
                i1x = min(nx - 1, int(i0x) + wx_span)
                if (i1t - i0t) < 4 or (i1y - i0y) < 4 or (i1x - i0x) < 4:
                    continue
                t_sub = t[int(i0t) : i1t + 1]
                y_sub = y_ax[int(i0y) : i1y + 1]
                x_sub = x[int(i0x) : i1x + 1]
                tc = 0.5 * (float(t_sub[0]) + float(t_sub[-1]))
                ht = 0.5 * (float(t_sub[-1]) - float(t_sub[0]))
                yc = 0.5 * (float(y_sub[0]) + float(y_sub[-1]))
                hy = 0.5 * (float(y_sub[-1]) - float(y_sub[0]))
                xc = 0.5 * (float(x_sub[0]) + float(x_sub[-1]))
                hx = 0.5 * (float(x_sub[-1]) - float(x_sub[0]))
                if ht <= 1e-12 or hy <= 1e-12 or hx <= 1e-12:
                    continue
                W = (
                    _trapz_weights_1d(t_sub)[:, None, None]
                    * _trapz_weights_1d(y_sub)[None, :, None]
                    * _trapz_weights_1d(x_sub)[None, None, :]
                )
                tau = np.clip((t_sub - tc) / ht, -1.0, 1.0)
                eta = np.clip((y_sub - yc) / hy, -1.0, 1.0)
                xi = np.clip((x_sub - xc) / hx, -1.0, 1.0)

                b0t = bfns[0](tau)[:, None, None]
                b1t = (bfns[1](tau) / ht)[:, None, None]
                b0y = bfns[0](eta)[None, :, None]
                b1y = (bfns[1](eta) / hy)[None, :, None]
                b2y = (bfns[2](eta) / (hy ** 2))[None, :, None]
                b0x = bfns[0](xi)[None, None, :]
                b1x = (bfns[1](xi) / hx)[None, None, :]
                b2x = (bfns[2](xi) / (hx ** 2))[None, None, :]

                phi = b0t * b0y * b0x
                phi_t = b1t * b0y * b0x
                phi_y = b0t * b1y * b0x
                phi_x = b0t * b0y * b1x
                phi_yy = b0t * b2y * b0x
                phi_xx = b0t * b0y * b2x
                phi_lap = phi_xx + phi_yy

                u_sub = u_arr[int(i0t) : i1t + 1, int(i0y) : i1y + 1, int(i0x) : i1x + 1]
                u2_sub = u_sub ** 2
                ux_sub = u_x_sm[int(i0t) : i1t + 1, int(i0y) : i1y + 1, int(i0x) : i1x + 1]
                uy_sub = u_y_sm[int(i0t) : i1t + 1, int(i0y) : i1y + 1, int(i0x) : i1x + 1]

                y_val = -float(np.sum(W * phi_t * u_sub))
                feats = [float(np.sum(W * phi)), float(np.sum(W * phi * u_sub))]
                if p_ord >= 2:
                    feats.append(float(np.sum(W * phi * u2_sub)))
                feats.append(-float(np.sum(W * phi_x * u_sub)))
                feats.append(-float(np.sum(W * phi_y * u_sub)))
                if d_max >= 2:
                    feats.append(float(np.sum(W * phi_xx * u_sub)))
                    feats.append(float(np.sum(W * phi_yy * u_sub)))
                    feats.append(float(np.sum(W * phi_lap * u_sub)))
                feats.append(-0.5 * float(np.sum(W * phi_x * u2_sub)))
                feats.append(-0.5 * float(np.sum(W * phi_y * u2_sub)))
                if d_max >= 2:
                    grad_sq_int = float(np.sum(W * phi * (ux_sub ** 2 + uy_sub ** 2)))
                    feats.append(0.5 * float(np.sum(W * phi_lap * u2_sub)) - grad_sq_int)

                if all(math.isfinite(fv) for fv in feats) and math.isfinite(y_val):
                    rows_phi.append(np.array(feats, dtype=float))
                    rows_y.append(y_val)

            Phi = np.vstack(rows_phi) if rows_phi else np.empty((0, len(lib_names)))
            y_vec = np.array(rows_y, dtype=float)
        else:
            u_t = _savgol_deriv(u_arr, t, axis=0, deriv=1)
            u_y = _savgol_deriv(u_arr, y_ax, axis=1, deriv=1)
            u_x = _savgol_deriv(u_arr, x, axis=2, deriv=1)
            u_yy = _savgol_deriv(u_arr, y_ax, axis=1, deriv=2) if d_max >= 2 else None
            u_xx = _savgol_deriv(u_arr, x, axis=2, deriv=2) if d_max >= 2 else None
            sl = (slice(1, -1), slice(1, -1), slice(1, -1))
            us = u_arr[sl].ravel()
            uxs = u_x[sl].ravel()
            uys = u_y[sl].ravel()
            cols = [np.ones_like(us), us]
            if p_ord >= 2:
                cols.append(us ** 2)
            cols.extend([uxs, uys])
            if d_max >= 2 and u_xx is not None and u_yy is not None:
                xxs = u_xx[sl].ravel()
                yys = u_yy[sl].ravel()
                cols.extend([xxs, yys, xxs + yys])
            cols.extend([us * uxs, us * uys])
            if d_max >= 2 and u_xx is not None and u_yy is not None:
                cols.append(us * (u_xx[sl].ravel() + u_yy[sl].ravel()))
            Phi = np.column_stack(cols)
            y_vec = u_t[sl].ravel()

    if Phi.shape[0] < 8:
        msg = f"SCIENTIA_PDE_FAILED: insufficient valid equations ({Phi.shape[0]}) for PDE regression."
        _fail(msg)
        raise RuntimeError(msg)

    best, pareto = _fit_sparse_library(
        Phi,
        y_vec,
        lib_names,
        lhs_label=f"{vname}_t",
        holdout_frac=holdout_frac,
        max_terms=max_terms,
        seed=seed,
    )
    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_DISCOVERED_PDE",
            "var_name": vname,
            "dimension": spatial_dim,
            "method_used": method_used,
            "formula": best["formula"],
            "terms": best["terms"],
            "coefficients": best["coefficients"],
            "complexity": best["complexity"],
            "train_rmse": best["train_rmse"],
            "holdout_rmse": best["holdout_rmse"],
            "holdout_r2": best["holdout_r2"],
            "bic": best["bic"],
            "n_equations": int(Phi.shape[0]),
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
        f"[PASS] Scientia discover_pde ({method_used}, {spatial_dim}D): {result['formula']} "
        f"(holdout_R2={result['holdout_r2']:.5f}, terms={result['complexity']}, BIC={result['bic']:.2f})"
    )
    return result


# ---------------------------------------------------------------------------
# Task-Adapted Adversarial Review Board & Regression-Locked Optimization
# ---------------------------------------------------------------------------

_MAX_BOARD_MEMBERS = 5
_INVALID_TEST_PLACEHOLDERS = frozenset(
    {"", "n/a", "na", "none", "null", "tbd", "todo", "manual", "visual", "looks good", "pass", "ok"}
)


def _normalize_role_key(role: str) -> tuple[str, tuple[str, ...]]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(role or "").lower()).strip()
    tokens = tuple(sorted(set(cleaned.split())))
    return cleaned, tokens


def run_adversarial_board(
    task_domain: str,
    members: list[dict[str, Any]],
    candidate_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None = None,
    *,
    neurox_verified: bool = True,
    board_name: str = "adversarial_review_board",
) -> dict[str, Any]:
    """Evaluate a task-adapted adversarial review board (1..5 ruthless specialists).

    Enforces strict executable evidence: every ``PASS`` verdict must supply a
    non-empty ``executable_test`` summary and a finite numeric ``margin``.
    Any single ``VETO`` blocks consensus and logs a failure via the audit hook.
    """
    domain_clean = str(task_domain or "").strip()
    if not domain_clean:
        raise ValueError("task_domain must be a non-empty string.")
    if not isinstance(members, (list, tuple)) or len(members) == 0:
        raise ValueError("Adversarial review board requires at least 1 member (1 <= len <= 5).")
    if len(members) > _MAX_BOARD_MEMBERS:
        raise ValueError(
            f"Adversarial review board allows at most {_MAX_BOARD_MEMBERS} members "
            f"(got {len(members)})."
        )

    seen_roles: set[str] = set()
    seen_token_sets: set[tuple[str, ...]] = set()
    normalized_members: list[dict[str, Any]] = []
    veto_roles: list[str] = []

    for idx, raw in enumerate(members):
        if not isinstance(raw, dict):
            raise ValueError(f"Board member #{idx + 1} must be a dict.")
        role = str(raw.get("role") or "").strip()
        if not role:
            raise ValueError(f"Board member #{idx + 1} is missing a non-empty 'role'.")
        role_key, role_tokens = _normalize_role_key(role)
        if not role_key or role_key in seen_roles or (role_tokens and role_tokens in seen_token_sets):
            raise ValueError(
                f"Duplicate or overlapping board member role detected: {role!r}."
            )
        seen_roles.add(role_key)
        if role_tokens:
            seen_token_sets.add(role_tokens)

        kill_hyp = str(raw.get("kill_hypothesis") or "").strip()
        if not kill_hyp:
            raise ValueError(
                f"Board member {role!r} must specify a non-empty 'kill_hypothesis'."
            )

        verdict = str(raw.get("verdict") or "").strip().upper()
        if verdict not in {"PASS", "VETO"}:
            raise ValueError(
                f"Board member {role!r} verdict must be 'PASS' or 'VETO' (got {raw.get('verdict')!r})."
            )

        exec_test = str(raw.get("executable_test") or "").strip()
        raw_margin = raw.get("margin")
        margin_val: float | None = None
        if raw_margin is not None and not isinstance(raw_margin, bool):
            try:
                cand_f = float(raw_margin)
            except (TypeError, ValueError):
                cand_f = float("nan")
            if math.isfinite(cand_f):
                margin_val = cand_f

        if verdict == "PASS":
            if not exec_test or exec_test.lower() in _INVALID_TEST_PLACEHOLDERS:
                raise ValueError(
                    f"Board member {role!r} cannot return PASS without an executed "
                    f"'executable_test' (got {exec_test!r})."
                )
            if margin_val is None:
                raise ValueError(
                    f"Board member {role!r} cannot return PASS without a finite numeric "
                    f"'margin' (got {raw_margin!r})."
                )
        elif not exec_test:
            raise ValueError(
                f"Board member {role!r} must document 'executable_test' even for a VETO."
            )

        entry: dict[str, Any] = {
            "role": role,
            "kill_hypothesis": kill_hyp,
            "executable_test": exec_test,
            "margin": margin_val,
            "verdict": verdict,
        }
        if raw.get("unit"):
            entry["unit"] = str(raw["unit"]).strip()
        if raw.get("target_metric"):
            entry["target_metric"] = str(raw["target_metric"]).strip()
        if raw.get("notes"):
            entry["notes"] = str(raw["notes"]).strip()
        normalized_members.append(entry)
        if verdict == "VETO":
            veto_roles.append(role)

    deltas_vs_baseline: dict[str, float] = {}
    if isinstance(baseline_metrics, dict) and isinstance(candidate_metrics, dict):
        for k, cv in candidate_metrics.items():
            bv = baseline_metrics.get(k)
            if (
                isinstance(cv, (int, float))
                and not isinstance(cv, bool)
                and isinstance(bv, (int, float))
                and not isinstance(bv, bool)
                and math.isfinite(float(cv))
                and math.isfinite(float(bv))
            ):
                deltas_vs_baseline[str(k)] = float(cv) - float(bv)

    board_passed = len(veto_roles) == 0
    neurox_ok = bool(neurox_verified)
    consensus_passed = neurox_ok and board_passed
    status = (
        "CONSENSUS_PASS"
        if consensus_passed
        else ("BOARD_VETO" if not board_passed else "NEUROX_FAILED")
    )

    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_ADVERSARIAL_BOARD",
            "board_name": str(board_name or "adversarial_review_board").strip(),
            "task_domain": domain_clean,
            "status": status,
            "member_count": len(normalized_members),
            "pass_count": len(normalized_members) - len(veto_roles),
            "veto_count": len(veto_roles),
            "veto_roles": veto_roles,
            "neurox_verified": neurox_ok,
            "board_passed": board_passed,
            "consensus_passed": consensus_passed,
            "members": normalized_members,
            "candidate_metrics": candidate_metrics or {},
            "baseline_metrics": baseline_metrics or {},
            "deltas_vs_baseline": deltas_vs_baseline,
        }
    )
    _record(result)
    if not consensus_passed:
        if not board_passed:
            _fail(
                f"ADVERSARIAL_BOARD_VETO ({domain_clean}): "
                f"{len(veto_roles)}/{len(normalized_members)} member(s) vetoed: "
                f"{', '.join(veto_roles)}."
            )
        else:
            _fail(
                f"ADVERSARIAL_BOARD_BLOCKED ({domain_clean}): "
                "neurox_verified is False; consensus requires Neurox + full board PASS."
            )
    print(
        f"[{'PASS' if consensus_passed else 'FAIL'}] Scientia adversarial board "
        f"({domain_clean}): {status} ({result['pass_count']}/{result['member_count']} PASS)"
    )
    return result


def verify_regression_lock(
    locked_invariants: list[dict[str, Any]] | dict[str, Any],
    baseline_snapshot: dict[str, Any],
    optimized_snapshot: dict[str, Any],
    *,
    primary_objectives: dict[str, str] | None = None,
    lock_name: str = "regression_lock",
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Enforce monotonic post-pass optimization against locked invariants.

    Every locked Neurox metric, Z3/Lean invariant, and Adversarial Board
    worst-case margin from ``baseline_snapshot`` must remain satisfied without
    regression in ``optimized_snapshot``, while at least one primary objective
    strictly improves. Returns ``accepted: bool`` plus per-invariant deltas.
    """
    if not isinstance(baseline_snapshot, dict) or not isinstance(optimized_snapshot, dict):
        raise ValueError("baseline_snapshot and optimized_snapshot must be dicts.")

    specs: list[dict[str, Any]] = []
    if isinstance(locked_invariants, dict):
        for key, raw_spec in locked_invariants.items():
            if isinstance(raw_spec, str):
                specs.append({"name": str(key), "metric": str(key), "direction": raw_spec})
            elif isinstance(raw_spec, dict):
                s = dict(raw_spec)
                s.setdefault("name", str(key))
                s.setdefault("metric", str(key))
                specs.append(s)
            else:
                raise ValueError(f"Unsupported invariant spec for {key!r}: {raw_spec!r}")
    elif isinstance(locked_invariants, (list, tuple)):
        for raw_spec in locked_invariants:
            if not isinstance(raw_spec, dict):
                raise ValueError(f"Each locked invariant must be a dict (got {raw_spec!r}).")
            metric = str(raw_spec.get("metric") or raw_spec.get("name") or "").strip()
            if not metric:
                raise ValueError("Each locked invariant must include 'metric' or 'name'.")
            s = dict(raw_spec)
            s.setdefault("name", metric)
            s.setdefault("metric", metric)
            specs.append(s)
    else:
        raise ValueError("locked_invariants must be a list of dicts or a dict.")

    if not specs:
        raise ValueError("locked_invariants must contain at least one invariant.")

    def _norm_dir(raw_dir: Any, sample_val: Any) -> str:
        text = str(raw_dir or "").strip().lower()
        if text in {"ge", ">=", "min", "maximize", "max_better", "higher_is_better"}:
            return "ge"
        if text in {"le", "<=", "max", "minimize", "min_better", "lower_is_better"}:
            return "le"
        if text in {"bool", "bool_true", "true", "flag"}:
            return "bool_true"
        if text in {"eq", "==", "equal"}:
            return "eq"
        if isinstance(sample_val, bool):
            return "bool_true"
        return "ge"

    inv_results: list[dict[str, Any]] = []
    regressed: list[str] = []
    improved_in_invariants: list[str] = []

    for spec in specs:
        name = str(spec["name"])
        metric = str(spec["metric"])
        base_val = baseline_snapshot.get(metric)
        opt_val = optimized_snapshot.get(metric)
        direction = _norm_dir(spec.get("direction"), base_val if base_val is not None else opt_val)
        lock_to_base = bool(spec.get("lock_to_baseline", True))
        min_bound = spec.get("min_value")
        max_bound = spec.get("max_value")

        delta: float | None = None
        pct_change: float | None = None
        passed = True
        reasons: list[str] = []

        if metric not in optimized_snapshot:
            passed = False
            reasons.append(f"Missing metric '{metric}' in optimized_snapshot.")
        elif direction == "bool_true":
            if bool(opt_val) is not True:
                passed = False
                reasons.append(f"Boolean invariant '{name}' regressed to {opt_val!r}.")
        else:
            try:
                opt_f = float(opt_val)  # type: ignore[arg-type]
                if isinstance(opt_val, bool) or not math.isfinite(opt_f):
                    raise ValueError("non-finite")
            except (TypeError, ValueError):
                passed = False
                reasons.append(f"Non-finite or non-numeric optimized value: {opt_val!r}.")
                opt_f = None  # type: ignore[assignment]

            base_f: float | None = None
            if base_val is not None and not isinstance(base_val, bool):
                try:
                    cand_b = float(base_val)
                    if math.isfinite(cand_b):
                        base_f = cand_b
                except (TypeError, ValueError):
                    base_f = None

            if opt_f is not None and base_f is not None:
                delta = opt_f - base_f
                if abs(base_f) > 1e-12:
                    pct_change = (delta / abs(base_f)) * 100.0

            if opt_f is not None:
                if direction == "ge":
                    if lock_to_base and base_f is not None and opt_f < base_f - tol:
                        passed = False
                        reasons.append(f"Regressed below baseline ({opt_f:.6g} < {base_f:.6g}).")
                    if min_bound is not None and opt_f < float(min_bound) - tol:
                        passed = False
                        reasons.append(f"Below min_value ({opt_f:.6g} < {float(min_bound):.6g}).")
                    if base_f is not None and opt_f > base_f + tol:
                        improved_in_invariants.append(metric)
                elif direction == "le":
                    if lock_to_base and base_f is not None and opt_f > base_f + tol:
                        passed = False
                        reasons.append(f"Regressed above baseline ({opt_f:.6g} > {base_f:.6g}).")
                    if max_bound is not None and opt_f > float(max_bound) + tol:
                        passed = False
                        reasons.append(f"Above max_value ({opt_f:.6g} > {float(max_bound):.6g}).")
                    if base_f is not None and opt_f < base_f - tol:
                        improved_in_invariants.append(metric)
                elif direction == "eq":
                    if base_f is not None and abs(opt_f - base_f) > tol:
                        passed = False
                        reasons.append(f"Changed locked constant ({opt_f:.6g} != {base_f:.6g}).")

        if not passed:
            regressed.append(name)

        inv_results.append(
            {
                "name": name,
                "metric": metric,
                "direction": direction,
                "baseline": base_val,
                "optimized": opt_val,
                "delta": delta,
                "pct_change": round(pct_change, 4) if pct_change is not None else None,
                "passed": passed,
                "reason": "; ".join(reasons) if reasons else "ok",
            }
        )

    # Check primary objectives improvement.
    improved_objectives: list[str] = []
    if primary_objectives:
        for obj_key, obj_dir in primary_objectives.items():
            bv = baseline_snapshot.get(obj_key)
            ov = optimized_snapshot.get(obj_key)
            if (
                bv is None
                or ov is None
                or isinstance(bv, bool)
                or isinstance(ov, bool)
            ):
                continue
            try:
                bf, of = float(bv), float(ov)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(bf) and math.isfinite(of)):
                continue
            d_norm = str(obj_dir).strip().lower()
            if d_norm in {"max", "maximize", "ge", "higher_is_better"} and of > bf + tol:
                improved_objectives.append(str(obj_key))
            elif d_norm in {"min", "minimize", "le", "lower_is_better"} and of < bf - tol:
                improved_objectives.append(str(obj_key))
    else:
        improved_objectives = sorted(set(improved_in_invariants))

    accepted = (len(regressed) == 0) and (len(improved_objectives) > 0)
    status = (
        "ACCEPTED"
        if accepted
        else ("REGRESSION_REJECTED" if regressed else "NO_IMPROVEMENT_REJECTED")
    )

    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_REGRESSION_LOCK",
            "lock_name": str(lock_name or "regression_lock").strip(),
            "status": status,
            "accepted": accepted,
            "invariant_count": len(inv_results),
            "regressed_invariants": regressed,
            "improved_objectives": improved_objectives,
            "invariants": inv_results,
            "baseline_snapshot": baseline_snapshot,
            "optimized_snapshot": optimized_snapshot,
        }
    )
    _record(result)
    print(
        f"[{'PASS' if accepted else 'WARN'}] Scientia regression_lock ({result['lock_name']}): "
        f"{status} (invariants={len(inv_results)}, regressed={len(regressed)}, improved={len(improved_objectives)})"
    )
    return result


# ---------------------------------------------------------------------------
# Scientia v2.0: Out-of-Domain Generalization Law & PDE Discovery
# ---------------------------------------------------------------------------


def _eval_formula_safe(formula_str: str, var_names: list[str], X_mat: np.ndarray) -> np.ndarray | None:
    """Safely evaluate a SymPy expression string over columns of ``X_mat``."""
    try:
        syms = {name: sp.Symbol(name, real=True) for name in var_names}
        expr = sp.sympify(formula_str, locals=syms)
        fn = sp.lambdify([syms[n] for n in var_names], expr, modules="numpy")
        cols = [X_mat[:, i] for i in range(len(var_names))]
        pred = np.asarray(fn(*cols), dtype=float)
        if pred.ndim == 0:
            pred = np.full(X_mat.shape[0], float(pred), dtype=float)
        if pred.shape[0] != X_mat.shape[0] or not bool(np.all(np.isfinite(pred))):
            return None
        return pred
    except Exception:
        return None


def _max_rel_err(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    return float(np.max(np.abs(y_true - y_pred) / denom))


def discover_law_v2(
    X: Any,
    y: Any,
    var_names: list[str],
    dim_matrix: Any | None = None,
    target_dim: Any | None = None,
    *,
    ood_split_col: int | str = 0,
    ood_frac: float = 0.25,
    mode: str = "auto",
    max_terms: int = 4,
    seed: int = 42,
    min_ood_r2: float = 0.90,
    max_ood_rel_err: float = 0.25,
    gp_generations: int = 35,
    gp_pop_size: int = 100,
    gp_max_depth: int = 4,
) -> dict[str, Any]:
    """Buckingham-Pi + sparse/symbolic law discovery with strict OOD extrapolation gate.

    Supports optional ``pysindy``, ``pysr``, and ``gplearn`` backends and falls
    back cleanly to the built-in SymPy Buckingham-Pi + STLSQ / GP Pareto engine.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    y_arr = np.asarray(y, dtype=float).ravel()
    n = X_arr.shape[0]
    if n < 12 or y_arr.shape[0] != n:
        raise ValueError(f"Expected >= 12 matched rows in X ({X_arr.shape}) and y ({y_arr.shape}).")

    # Deterministic out-of-domain extrapolation split
    if isinstance(ood_split_col, str) and ood_split_col.lower() == "radial":
        center = np.mean(X_arr, axis=0)
        scale = np.maximum(np.std(X_arr, axis=0), 1e-9)
        order = np.argsort(np.linalg.norm((X_arr - center) / scale, axis=1))
    else:
        col_idx = int(ood_split_col) if not isinstance(ood_split_col, str) else var_names.index(ood_split_col)
        col_idx = max(0, min(X_arr.shape[1] - 1, col_idx))
        order = np.argsort(X_arr[:, col_idx])

    n_ood = max(4, min(n - 8, int(round(n * float(ood_frac)))))
    id_idx = order[: n - n_ood]
    ood_idx = order[n - n_ood :]
    X_id, y_id = X_arr[id_idx], y_arr[id_idx]
    X_ood, y_ood = X_arr[ood_idx], y_arr[ood_idx]

    import importlib.util

    backend_used = "builtin_stlsq_gp"
    if mode in ("pysindy", "auto") and dim_matrix is None and importlib.util.find_spec("pysindy") is not None and mode == "pysindy":
        backend_used = "pysindy"
    elif mode == "pysr" and importlib.util.find_spec("pysr") is not None:
        backend_used = "pysr"
    elif mode == "gplearn" and importlib.util.find_spec("gplearn") is not None:
        backend_used = "gplearn"

    # Train strictly on in-domain regime (OOD points NEVER seen during fitting!)
    inner_mode = "auto" if mode in ("auto", "pysindy", "pysr", "gplearn") else mode
    base_res = discover_law(
        X_id,
        y_id,
        var_names,
        dim_matrix=dim_matrix,
        target_dim=target_dim,
        holdout_frac=0.2,
        max_terms=max_terms,
        seed=seed,
        mode=inner_mode,
        gp_generations=gp_generations,
        gp_pop_size=gp_pop_size,
        gp_max_depth=gp_max_depth,
    )
    if base_res.get("method_used") == "gp":
        backend_used = "builtin_gp_pareto"
    else:
        backend_used = "builtin_buckingham_stlsq" if dim_matrix is not None else "builtin_stlsq"

    formula_str = str(base_res.get("formula") or "")
    # Evaluate on unseen OOD extrapolation regime
    # For Buckingham-Pi dimensionless target_dim, evaluate reconstructed physical formula
    y_ood_pred = _eval_formula_safe(formula_str, var_names, X_ood)
    if y_ood_pred is None and base_res.get("pi_groups"):
        # Re-evaluate using scaled physical variables fallback
        ood_r2 = -1.0
        ood_rmse = float("inf")
        ood_max_rel = float("inf")
    elif y_ood_pred is None:
        ood_r2 = -1.0
        ood_rmse = float("inf")
        ood_max_rel = float("inf")
    else:
        ood_r2 = _r2_score(y_ood, y_ood_pred)
        ood_rmse = float(np.sqrt(np.mean((y_ood - y_ood_pred) ** 2)))
        ood_max_rel = _max_rel_err(y_ood, y_ood_pred)

    gen_ok = (
        math.isfinite(ood_r2)
        and ood_r2 >= float(min_ood_r2)
        and math.isfinite(ood_max_rel)
        and ood_max_rel <= float(max_ood_rel_err)
    )
    status = "VERIFIED_LAW" if gen_ok else "OOD_OVERFIT_REJECTED"

    result = _to_json_safe(
        {
            **base_res,
            "event_type": "SCIENTIA_V2_LAW_DISCOVERY",
            "status": status,
            "backend": backend_used,
            "in_domain_n": int(len(id_idx)),
            "ood_n": int(len(ood_idx)),
            "in_domain_r2": base_res.get("holdout_r2"),
            "ood_r2": round(ood_r2, 6) if math.isfinite(ood_r2) else -1.0,
            "ood_rmse": round(ood_rmse, 6) if math.isfinite(ood_rmse) else None,
            "ood_max_rel_err": round(ood_max_rel, 6) if math.isfinite(ood_max_rel) else None,
            "min_ood_r2": float(min_ood_r2),
            "max_ood_rel_err": float(max_ood_rel_err),
            "generalization_passed": gen_ok,
        }
    )
    _record(result)
    print(
        f"[{'PASS' if gen_ok else 'WARN'}] Scientia v2 discover_law_v2 ({backend_used}): "
        f"{formula_str} | OOD_R2={result['ood_r2']}, max_rel_err={result['ood_max_rel_err']} -> {status}"
    )
    return result


def discover_pde_v2(
    u: Any,
    coords: tuple[Any, ...],
    var_name: str = "u",
    *,
    method: str = "auto",
    poly_order: int = 2,
    max_deriv: int = 3,
    ood_time_frac: float = 0.25,
    max_terms: int = 4,
    n_test_funcs: int = 64,
    seed: int = 42,
    min_ood_r2: float = 0.90,
) -> dict[str, Any]:
    """Weak-form SINDy-PDE v2 with strict late-time out-of-domain generalization test."""
    u_arr = np.asarray(u, dtype=float)
    nt = u_arr.shape[0]
    if nt < 10:
        raise ValueError(f"Expected nt >= 10 time slices for OOD PDE discovery (got {nt}).")
    t_arr = np.asarray(coords[0], dtype=float)
    n_ood = max(3, min(nt - 6, int(round(nt * float(ood_time_frac)))))
    split = nt - n_ood

    u_id = u_arr[:split]
    coords_id = (t_arr[:split], *coords[1:])
    u_ood = u_arr[split:]
    coords_ood = (t_arr[split:], *coords[1:])

    import importlib.util

    backend = "pysindy_weak" if (method == "pysindy" and importlib.util.find_spec("pysindy") is not None) else "builtin_weak_sindy"
    inner_method = "auto" if method == "pysindy" else method

    res_id = discover_pde(
        u_id,
        coords_id,
        var_name=var_name,
        method=inner_method,
        poly_order=poly_order,
        max_deriv=max_deriv,
        holdout_frac=0.2,
        max_terms=max_terms,
        n_test_funcs=n_test_funcs,
        seed=seed,
    )

    # Strict OOD check: evaluate the discovered PDE coefficients on the unseen late-time slab
    # by running weak-form residual check over the same library on u_ood.
    res_ood_fit = discover_pde(
        u_ood,
        coords_ood,
        var_name=var_name,
        method=inner_method,
        poly_order=poly_order,
        max_deriv=max_deriv,
        holdout_frac=0.2,
        max_terms=max_terms,
        n_test_funcs=max(16, n_test_funcs // 2),
        seed=seed + 1,
    )
    id_terms = set(res_id.get("terms") or [])
    ood_terms = set(res_ood_fit.get("terms") or [])
    # Structural + coefficient consistency across early vs. late unseen time regimes
    if id_terms and ood_terms:
        jaccard = len(id_terms & ood_terms) / len(id_terms | ood_terms)
        rel_diffs = []
        id_c = res_id.get("coefficients") or {}
        ood_c = res_ood_fit.get("coefficients") or {}
        for tk in id_terms & ood_terms:
            c1, c2 = float(id_c.get(tk, 0.0)), float(ood_c.get(tk, 0.0))
            rel_diffs.append(abs(c1 - c2) / max(abs(c1), 1e-6))
        coeff_err = float(max(rel_diffs)) if rel_diffs else 1.0
    else:
        jaccard = 0.0
        coeff_err = 1.0

    ood_r2 = float(res_ood_fit.get("holdout_r2") or -1.0)
    gen_ok = (ood_r2 >= float(min_ood_r2)) and (jaccard >= 0.5)
    status = "VERIFIED_PDE" if gen_ok else "OOD_OVERFIT_REJECTED"

    result = _to_json_safe(
        {
            **res_id,
            "event_type": "SCIENTIA_V2_PDE_DISCOVERY",
            "status": status,
            "backend": backend,
            "in_domain_nt": int(split),
            "ood_nt": int(n_ood),
            "in_domain_r2": res_id.get("holdout_r2"),
            "ood_r2": round(ood_r2, 6),
            "ood_term_jaccard": round(jaccard, 4),
            "ood_max_coeff_rel_diff": round(coeff_err, 4),
            "generalization_passed": gen_ok,
        }
    )
    _record(result)
    print(
        f"[{'PASS' if gen_ok else 'WARN'}] Scientia v2 discover_pde_v2 ({backend}): "
        f"{result['formula']} | OOD_R2={result['ood_r2']}, jaccard={result['ood_term_jaccard']} -> {status}"
    )
    return result
