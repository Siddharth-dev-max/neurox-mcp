"""Side-by-side session benchmarking comparison and HTML Benchmark Card exporter."""

from __future__ import annotations

import html
import os
import threading
from pathlib import Path
from typing import Any

from neurox_mcp.models import VerifierType, utc_now_iso
from neurox_mcp.verifiers.lean_metrics import flatten_numeric_metrics
from neurox_mcp.verifiers.visual_export import _safe_segment

_CARD_CSS = """
body { margin: 0; padding: 28px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f172a; color: #e2e8f0; }
.wrap { max-width: 1080px; margin: 0 auto; }
h1 { margin: 0 0 6px 0; font-size: 1.5rem; }
h2 { color: #38bdf8; font-size: 1.1rem; border-bottom: 1px solid #334155; padding-bottom: 6px; margin-top: 26px; }
.sub { color: #94a3b8; font-size: 0.88rem; margin-bottom: 18px; }
.card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 18px; }
table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }
th { color: #94a3b8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; background: #162032; }
code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem; }
.pos { color: #6ee7b7; }
.neg { color: #fca5a5; }
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "—" if val is None else str(val).lower()
    if isinstance(val, (int, float)):
        v = float(val)
        if abs(v) >= 1e5 or (0 < abs(v) < 1e-3):
            return f"{v:.4g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return _esc(val)


def _summarize_session(db: Any, session_id: str) -> dict[str, Any]:
    session = db.get_session(session_id)
    if session is None:
        raise KeyError(f"Session not found: {session_id}")
    rev = session.current_hypothesis_rev
    py_run = db.get_latest_verifier_run(session_id, rev, VerifierType.PYTHON) if rev else None
    lean_run = db.get_latest_verifier_run(session_id, rev, VerifierType.LEAN) if rev else None
    py_res = py_run["result"] if py_run else {}
    lean_res = lean_run["result"] if lean_run else {}

    metrics = dict(flatten_numeric_metrics(py_res.get("metrics")))
    rob_entries = [r for r in (py_res.get("robustness") or []) if isinstance(r, dict)]
    pass_rates = [float(r["pass_rate"]) for r in rob_entries if isinstance(r.get("pass_rate"), (int, float))]
    off_entries = [o for o in (py_res.get("offdesign_checks") or []) if isinstance(o, dict)]
    off_passed = sum(1 for o in off_entries if o.get("passed") is True)
    dd = session.deep_discovery_state if getattr(session, "deep_discovery", False) else {}
    dd_branches = len(dd.get("evaluated_branches") or {}) if dd else len({h.branch_id for h in db.list_hypotheses(session_id)})
    dd_max_rung = int(dd.get("highest_fidelity_rung") or (py_res.get("fidelity") or {}).get("rung") or 0)
    dd_adv_passed = (dd.get("adversarial_status") == "PASSED") if dd else None
    dd_pareto_pts = len(dd.get("pareto_candidates") or []) if dd else 0
    dd_opt_evals = int(dd.get("total_opt_evals") or sum(int(e.get("total_evaluations") or 0) for e in (py_res.get("pareto_optimization") or []) if isinstance(e, dict)))
    opt_runs = [e for e in (py_res.get("pareto_optimization") or []) if isinstance(e, dict)]
    dd_opt_seeds = int(
        dd.get("max_opt_seeds")
        or max((int(e.get("n_seeds") or 1) for e in opt_runs), default=0)
    )
    run_cvs = [
        float(e["hv_seed_cv_pct"])
        for e in opt_runs
        if isinstance(e.get("hv_seed_cv_pct"), (int, float)) and not isinstance(e.get("hv_seed_cv_pct"), bool)
    ]
    raw_dd_cv = dd.get("hv_seed_cv_pct")
    dd_hv_cv = (
        float(raw_dd_cv)
        if isinstance(raw_dd_cv, (int, float)) and not isinstance(raw_dd_cv, bool)
        else (max(run_cvs) if run_cvs else None)
    )
    dd_cons_err = (py_res.get("fidelity") or {}).get("cross_check_conservation_err_pct")
    if dd_cons_err is None and dd:
        dd_cons_err = dd.get("cross_check_conservation_err_pct")
    dd_mc_samples = int(dd.get("max_mc_samples") or max((int(r.get("n_samples") or 0) for r in rob_entries), default=0))
    dd_global_pareto = len(dd.get("global_pareto_frontier") or []) if dd else 0

    return {
        "session_id": session_id,
        "goal": session.goal,
        "domain": session.domain,
        "effort_level": session.effort_level.value,
        "state": session.state.value,
        "final_status": session.final_status.value if session.final_status else None,
        "winning_rev": rev,
        "iterations_used": session.iteration_count,
        "grounding_count": db.count_grounding_sources(session_id),
        "python_status": py_res.get("status"),
        "lean_status": lean_res.get("status"),
        "metrics_bound": lean_res.get("metrics_bound"),
        "robustness_pass_rate": round(min(pass_rates), 4) if pass_rates else None,
        "robustness_checks_count": len(rob_entries),
        "offdesign_passed": off_passed,
        "offdesign_total": len(off_entries),
        "branches_explored": dd_branches,
        "max_fidelity_rung": dd_max_rung,
        "adversarial_passed": dd_adv_passed,
        "pareto_points": dd_pareto_pts,
        "total_opt_evals": dd_opt_evals,
        "opt_seeds": dd_opt_seeds,
        "hv_seed_cv_pct": round(dd_hv_cv, 4) if dd_hv_cv is not None else None,
        "cross_check_conservation_err_pct": (
            round(float(dd_cons_err), 6) if isinstance(dd_cons_err, (int, float)) and not isinstance(dd_cons_err, bool) else None
        ),
        "mc_samples": dd_mc_samples,
        "global_pareto_count": dd_global_pareto,
        "metrics": metrics,
    }


def _delta_entry(a: float | int | None, b: float | int | None) -> dict[str, Any]:
    if a is None or b is None:
        return {"a": a, "b": b, "delta": None, "pct_change": None}
    fa = float(a)
    fb = float(b)
    delta = fb - fa
    pct = round((delta / abs(fa)) * 100.0, 3) if abs(fa) > 1e-12 else None
    return {"a": fa, "b": fb, "delta": round(delta, 6), "pct_change": pct}


def compare_sessions(
    db: Any,
    session_id_a: str,
    session_id_b: str,
    *,
    label_a: str = "Session A",
    label_b: str = "Session B",
) -> dict[str, Any]:
    """Compare two sessions from SQLite and export a portable HTML Benchmark Card."""
    summary_a = _summarize_session(db, session_id_a)
    summary_b = _summarize_session(db, session_id_b)

    shared_keys = sorted(set(summary_a["metrics"].keys()) & set(summary_b["metrics"].keys()))
    metric_deltas: dict[str, dict[str, Any]] = {
        key: _delta_entry(summary_a["metrics"][key], summary_b["metrics"][key])
        for key in shared_keys
    }

    summary_deltas = {
        "iterations_used": _delta_entry(summary_a["iterations_used"], summary_b["iterations_used"]),
        "grounding_count": _delta_entry(summary_a["grounding_count"], summary_b["grounding_count"]),
        "robustness_pass_rate": _delta_entry(
            summary_a["robustness_pass_rate"], summary_b["robustness_pass_rate"]
        ),
        "offdesign_passed": _delta_entry(summary_a["offdesign_passed"], summary_b["offdesign_passed"]),
        "branches_explored": _delta_entry(summary_a["branches_explored"], summary_b["branches_explored"]),
        "max_fidelity_rung": _delta_entry(summary_a["max_fidelity_rung"], summary_b["max_fidelity_rung"]),
        "pareto_points": _delta_entry(summary_a["pareto_points"], summary_b["pareto_points"]),
        "total_opt_evals": _delta_entry(summary_a["total_opt_evals"], summary_b["total_opt_evals"]),
        "opt_seeds": _delta_entry(summary_a["opt_seeds"], summary_b["opt_seeds"]),
        "hv_seed_cv_pct": _delta_entry(summary_a["hv_seed_cv_pct"], summary_b["hv_seed_cv_pct"]),
        "cross_check_conservation_err_pct": _delta_entry(
            summary_a["cross_check_conservation_err_pct"],
            summary_b["cross_check_conservation_err_pct"],
        ),
        "mc_samples": _delta_entry(summary_a["mc_samples"], summary_b["mc_samples"]),
        "global_pareto_count": _delta_entry(summary_a["global_pareto_count"], summary_b["global_pareto_count"]),
    }

    overview_rows = []
    for title, key in (
        ("Effort Preset", "effort_level"),
        ("State", "state"),
        ("Final Status", "final_status"),
        ("Winning Rev", "winning_rev"),
        ("Iterations Used", "iterations_used"),
        ("Grounding Sources", "grounding_count"),
        ("Python Status", "python_status"),
        ("Lean Status", "lean_status"),
        ("Lean metrics_bound", "metrics_bound"),
        ("Robustness Min Pass Rate", "robustness_pass_rate"),
        ("MC Samples", "mc_samples"),
        ("Off-Design Passed", "offdesign_passed"),
        ("Off-Design Total", "offdesign_total"),
        ("Branches Explored", "branches_explored"),
        ("Max Fidelity Rung", "max_fidelity_rung"),
        ("Adversarial Challenge Passed", "adversarial_passed"),
        ("Pareto Points", "pareto_points"),
        ("Total Optimizer Evals", "total_opt_evals"),
        ("Opt Seeds", "opt_seeds"),
        ("HV Seed CV (%)", "hv_seed_cv_pct"),
        ("Rung-3 Conservation Err (%)", "cross_check_conservation_err_pct"),
        ("Global Pareto Count", "global_pareto_count"),
    ):
        d_info = summary_deltas.get(key)
        delta_txt = _fmt(d_info["delta"]) if d_info else "—"
        pct_txt = f"{d_info['pct_change']:+.2f}%" if (d_info and d_info["pct_change"] is not None) else "—"
        overview_rows.append(
            f"<tr><td>{_esc(title)}</td><td><code>{_fmt(summary_a[key])}</code></td>"
            f"<td><code>{_fmt(summary_b[key])}</code></td><td><code>{delta_txt}</code></td>"
            f"<td><code>{pct_txt}</code></td></tr>"
        )

    metric_rows = []
    for key in shared_keys:
        entry = metric_deltas[key]
        d_val = entry["delta"]
        cls = "pos" if (d_val is not None and d_val > 0) else "neg" if (d_val is not None and d_val < 0) else ""
        pct_txt = f"{entry['pct_change']:+.2f}%" if entry["pct_change"] is not None else "—"
        metric_rows.append(
            f"<tr><td><code>{_esc(key)}</code></td><td><code>{_fmt(entry['a'])}</code></td>"
            f"<td><code>{_fmt(entry['b'])}</code></td><td class='{cls}'><code>{_fmt(d_val)}</code></td>"
            f"<td class='{cls}'><code>{pct_txt}</code></td></tr>"
        )
    metrics_table = (
        "<table><thead><tr><th>Metric</th>"
        f"<th>{_esc(label_a)}</th><th>{_esc(label_b)}</th><th>Delta (B - A)</th><th>% Change</th></tr></thead>"
        "<tbody>" + "".join(metric_rows) + "</tbody></table>"
        if metric_rows
        else "<p style='color:#94a3b8;font-style:italic'>No shared numeric metrics found between these sessions.</p>"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Neurox Benchmark Card — {_esc(label_a)} vs {_esc(label_b)}</title>
<style>{_CARD_CSS}</style>
</head>
<body>
<div class="wrap">
  <h1>Neurox Session Benchmark Card</h1>
  <div class="sub">{_esc(label_a)} (<code>{_esc(session_id_a)}</code>) vs {_esc(label_b)} (<code>{_esc(session_id_b)}</code>) — exported {_esc(utc_now_iso())}</div>

  <h2>Session &amp; Verification Overview</h2>
  <div class="card">
    <table>
      <thead><tr><th>Dimension</th><th>{_esc(label_a)}</th><th>{_esc(label_b)}</th><th>Delta (B - A)</th><th>% Change</th></tr></thead>
      <tbody>{''.join(overview_rows)}</tbody>
    </table>
  </div>

  <h2>Shared Numeric Metrics</h2>
  <div class="card">{metrics_table}</div>
</div>
</body>
</html>
"""

    db.traces_dir.mkdir(parents=True, exist_ok=True)
    safe_a = _safe_segment(session_id_a, "a")
    safe_b = _safe_segment(session_id_b, "b")
    out_path = db.traces_dir / f"compare_{safe_a}_vs_{safe_b}.html"
    tmp_path = out_path.with_suffix(f".html.{threading.get_ident()}.tmp")
    tmp_path.write_text(doc, encoding="utf-8")
    os.replace(tmp_path, out_path)

    return {
        "ok": True,
        "label_a": label_a,
        "label_b": label_b,
        "session_a": summary_a,
        "session_b": summary_b,
        "summary_deltas": summary_deltas,
        "shared_metrics": metric_deltas,
        "comparison_html_path": str(out_path.resolve()),
    }
