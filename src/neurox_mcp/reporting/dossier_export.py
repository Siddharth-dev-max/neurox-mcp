"""Auto-generated self-contained portable HTML engineering dossier exporter."""

from __future__ import annotations

import base64
import html
import importlib.util
import os
import re
import threading
from pathlib import Path
from typing import Any

from neurox_mcp.deep_discovery import infer_pareto_objectives
from neurox_mcp.models import ArtifactInfo, VerifierType, utc_now_iso
from neurox_mcp.verifiers.lean_metrics import evaluate_quantitative_targets, flatten_numeric_metrics
from neurox_mcp.verifiers.visual_export import _safe_segment

_INSTALLED_SOLVERS_CACHE: list[str] | None = None

_CSS = """
:root {
  --bg: #0f172a;
  --surface: #1e293b;
  --surface-alt: #162032;
  --border: #334155;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --ok: #10b981;
  --warn: #f59e0b;
  --fail: #ef4444;
  --accent: #38bdf8;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 28px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.5;
}
.container { max-width: 1120px; margin: 0 auto; }
header.cert {
  background: linear-gradient(135deg, #172554 0%, #1e293b 65%);
  border: 1px solid #3b82f6; border-radius: 14px; padding: 24px 28px; margin-bottom: 24px;
}
.cert-top { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
h1 { margin: 0 0 8px 0; font-size: 1.55rem; }
h2 { margin: 28px 0 12px 0; font-size: 1.15rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 6px; }
.badge {
  display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.78rem;
  font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
}
.badge-ok { background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid var(--ok); }
.badge-warn { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid var(--warn); }
.badge-fail { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid var(--fail); }
.badge-info { background: rgba(56,189,248,0.15); color: #7dd3fc; border: 1px solid var(--accent); }
.meta-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px; margin-top: 14px; font-size: 0.85rem;
}
.meta-item { background: rgba(15,23,42,0.55); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; }
.meta-label { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; }
.meta-val { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; word-break: break-all; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; background: var(--surface-alt); }
tr:last-child td { border-bottom: none; }
code, .mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem; }
.plot-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
.plot-box { background: #ffffff; border-radius: 10px; padding: 10px; color: #0f172a; }
.plot-box img { width: 100%; height: auto; display: block; border-radius: 6px; }
.plot-caption { font-size: 0.78rem; color: #475569; margin-top: 6px; font-family: ui-monospace, monospace; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
pre.summary { white-space: pre-wrap; font-family: inherit; margin: 0; font-size: 0.9rem; }
.empty { color: var(--muted); font-style: italic; font-size: 0.86rem; }
footer { margin-top: 28px; color: var(--muted); font-size: 0.78rem; text-align: center; }
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_num(val: Any) -> str:
    if isinstance(val, bool) or val is None:
        return "—"
    if isinstance(val, (int, float)):
        v = float(val)
        if abs(v) >= 1e5 or (0 < abs(v) < 1e-3):
            return f"{v:.4g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return _esc(val)


def _render_tornado_svg(tornado: dict[str, dict[str, Any]], nominal: float | None = None) -> str:
    """Render an inline SVG horizontal Tornado sensitivity chart."""
    items: list[tuple[str, float, float, float]] = []
    for param, entry in tornado.items():
        if not isinstance(entry, dict):
            continue
        low = entry.get("low")
        high = entry.get("high")
        swing = entry.get("swing")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            s_val = float(swing) if isinstance(swing, (int, float)) else abs(float(high) - float(low))
            items.append((str(param), float(low), float(high), s_val))
    if not items:
        return '<p class="empty">No Tornado sensitivity data recorded.</p>'

    items.sort(key=lambda t: t[3], reverse=True)
    all_vals = [x for _, lo, hi, _ in items for x in (lo, hi)]
    if isinstance(nominal, (int, float)):
        all_vals.append(float(nominal))
    center = float(nominal) if isinstance(nominal, (int, float)) else sum(all_vals) / len(all_vals)
    vmin = min(all_vals)
    vmax = max(all_vals)
    span = max(vmax - vmin, 1e-9)
    pad = span * 0.08
    x_min = vmin - pad
    x_max = vmax + pad

    width = 760
    label_w = 190
    chart_w = width - label_w - 40
    row_h = 30
    top_pad = 30
    height = top_pad + len(items) * row_h + 36

    def _x(v: float) -> float:
        return label_w + ((v - x_min) / max(x_max - x_min, 1e-9)) * chart_w

    cx = _x(center)
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;background:#0f172a;border-radius:8px;border:1px solid #334155;">',
        f'<line x1="{cx:.1f}" y1="{top_pad - 8}" x2="{cx:.1f}" y2="{height - 28}" stroke="#e2e8f0" stroke-width="1.5" stroke-dasharray="4 3"/>',
        f'<text x="{cx:.1f}" y="18" fill="#cbd5e1" font-size="11" text-anchor="middle" font-family="ui-monospace,monospace">nominal: {_fmt_num(center)}</text>',
    ]
    for i, (pname, lo, hi, swing) in enumerate(items):
        y = top_pad + i * row_h
        x_lo = _x(min(lo, center))
        x_hi = _x(max(lo, center))
        x2_lo = _x(min(hi, center))
        x2_hi = _x(max(hi, center))
        svg_lines.append(
            f'<text x="{label_w - 10}" y="{y + 15}" fill="#e2e8f0" font-size="11" '
            f'text-anchor="end" font-family="ui-monospace,monospace">{_esc(pname[:26])}</text>'
        )
        svg_lines.append(
            f'<rect x="{x_lo:.1f}" y="{y + 4}" width="{max(x_hi - x_lo, 2.0):.1f}" height="16" fill="#38bdf8" rx="3"/>'
        )
        svg_lines.append(
            f'<rect x="{x2_lo:.1f}" y="{y + 4}" width="{max(x2_hi - x2_lo, 2.0):.1f}" height="16" fill="#f59e0b" rx="3"/>'
        )
        svg_lines.append(
            f'<text x="{label_w + chart_w + 6}" y="{y + 15}" fill="#94a3b8" font-size="10" '
            f'font-family="ui-monospace,monospace">Δ{_fmt_num(swing)}</text>'
        )
    svg_lines.append(
        f'<text x="{label_w}" y="{height - 8}" fill="#94a3b8" font-size="10" font-family="ui-monospace,monospace">{_fmt_num(x_min)}</text>'
    )
    svg_lines.append(
        f'<text x="{label_w + chart_w}" y="{height - 8}" fill="#94a3b8" font-size="10" text-anchor="end" font-family="ui-monospace,monospace">{_fmt_num(x_max)}</text>'
    )
    svg_lines.append("</svg>")
    return "\n".join(svg_lines)


def _render_pareto_scatter_svg(
    candidates: list[dict[str, Any]],
    frontier: list[dict[str, Any]],
    obj_x: str,
    obj_y: str,
) -> str:
    """Render an inline SVG 2D Pareto scatter plot highlighting non-dominated points."""
    pts: list[tuple[float, float, str, bool]] = []
    frontier_fps = {c.get("fingerprint") for c in frontier if isinstance(c, dict)}
    for c in candidates:
        if not isinstance(c, dict):
            continue
        m = c.get("metrics") or {}
        vx = m.get(obj_x)
        vy = m.get(obj_y)
        if isinstance(vx, (int, float)) and isinstance(vy, (int, float)):
            is_front = c.get("fingerprint") in frontier_fps
            label = str(c.get("branch_id") or c.get("rev") or "")
            pts.append((float(vx), float(vy), label, is_front))
    if len(pts) < 2:
        return ""

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx = max(xmax - xmin, 1e-9)
    dy = max(ymax - ymin, 1e-9)
    xmin -= dx * 0.12
    xmax += dx * 0.12
    ymin -= dy * 0.12
    ymax += dy * 0.12

    w, h = 540, 290
    pad_l, pad_r, pad_t, pad_b = 64, 26, 28, 44

    def _px(v: float) -> float:
        return pad_l + ((v - xmin) / max(xmax - xmin, 1e-9)) * (w - pad_l - pad_r)

    def _py(v: float) -> float:
        return (h - pad_b) - ((v - ymin) / max(ymax - ymin, 1e-9)) * (h - pad_t - pad_b)

    front_pts = sorted((p for p in pts if p[3]), key=lambda p: p[0])
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="100%" style="max-width:{w}px;background:#0f172a;border-radius:8px;border:1px solid #334155;">',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#475569" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#475569" stroke-width="1"/>',
        f'<text x="{(pad_l + w - pad_r)/2:.1f}" y="{h - 10}" fill="#cbd5e1" font-size="11" text-anchor="middle" font-family="ui-monospace,monospace">{_esc(obj_x)}</text>',
        f'<text x="16" y="{(pad_t + h - pad_b)/2:.1f}" fill="#cbd5e1" font-size="11" text-anchor="middle" transform="rotate(-90 16 {(pad_t + h - pad_b)/2:.1f})" font-family="ui-monospace,monospace">{_esc(obj_y)}</text>',
    ]
    if len(front_pts) >= 2:
        poly = " ".join(f"{_px(px):.1f},{_py(py):.1f}" for px, py, _, _ in front_pts)
        svg.append(f'<polyline points="{poly}" fill="none" stroke="#10b981" stroke-width="2" stroke-dasharray="4 3"/>')
    for vx, vy, label, is_front in pts:
        cx, cy = _px(vx), _py(vy)
        color = "#10b981" if is_front else "#64748b"
        r = 6 if is_front else 4.5
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>')
        svg.append(f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" fill="#e2e8f0" font-size="9.5" font-family="ui-monospace,monospace">{_esc(label)}</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def _render_scientia_section(session: Any, py_res: dict[str, Any] | None = None) -> str:
    dd = session.deep_discovery_state or {}
    records: list[dict[str, Any]] = [
        r for r in (dd.get("scientia_records") or []) if isinstance(r, dict)
    ]
    for r in ((py_res or {}).get("scientia_records") or []):
        if isinstance(r, dict) and r not in records:
            records.append(r)
    neg_results = [r for r in (dd.get("negative_results") or []) if isinstance(r, dict)]
    nov_audits = [r for r in (dd.get("novelty_audit_records") or []) if isinstance(r, dict)]
    if not records and not neg_results and not nov_audits:
        return ""

    gaps = [r for r in records if r.get("event_type") == "SCIENTIA_NOVELTY_GAP"]
    laws = [r for r in records if r.get("event_type") == "SCIENTIA_DISCOVERED_LAW"]
    pdes = [r for r in records if r.get("event_type") == "SCIENTIA_DISCOVERED_PDE"]
    conjs = [r for r in records if r.get("event_type") == "SCIENTIA_CONJECTURE"]
    exps = [r for r in records if r.get("event_type") == "SCIENTIA_OPTIMAL_EXPERIMENT"]
    boards = [r for r in records if r.get("event_type") == "SCIENTIA_ADVERSARIAL_BOARD"]
    locks = [r for r in records if r.get("event_type") == "SCIENTIA_REGRESSION_LOCK"]

    parts: list[str] = []
    if gaps:
        g_rows = "".join(
            f"<tr><td><span class='badge badge-info'>{_esc(g.get('gap_type'))}</span></td>"
            f"<td><code>{_esc(', '.join(g.get('conflicting_sources') or []))}</code></td>"
            f"<td>{_esc(g.get('unexplored_regime'))}</td>"
            f"<td>{_esc(g.get('falsifiable_prediction'))}</td></tr>"
            for g in gaps
        )
        parts.append(
            "<h3>Novelty Gap Map</h3>"
            "<table><thead><tr><th>Type</th><th>Conflicting Sources</th>"
            "<th>Unexplored Regime</th><th>Falsifiable Prediction</th></tr></thead>"
            f"<tbody>{g_rows}</tbody></table>"
        )
    if laws:
        l_rows = "".join(
            f"<tr><td><code>{_esc(lw.get('formula'))}</code></td>"
            f"<td><span class='badge badge-info'>{_esc(lw.get('method_used') or 'stlsq')}</span></td>"
            f"<td>{_fmt_num(lw.get('holdout_r2'))}</td>"
            f"<td>{_fmt_num(lw.get('holdout_rmse'))}</td>"
            f"<td>{_esc(lw.get('complexity'))}</td>"
            f"<td><code>{_esc(', '.join(lw.get('pi_groups') or []) or '—')}</code></td></tr>"
            for lw in laws
        )
        parts.append(
            "<h3>Discovered Scaling Laws</h3>"
            "<table><thead><tr><th>Formula</th><th>Method</th><th>Holdout R²</th><th>Holdout RMSE</th>"
            "<th>Complexity</th><th>Pi Groups</th></tr></thead>"
            f"<tbody>{l_rows}</tbody></table>"
        )
    if pdes:
        p_rows = "".join(
            f"<tr><td><code>{_esc(pd.get('formula'))}</code></td>"
            f"<td>{_esc(pd.get('dimension'))}D</td>"
            f"<td><span class='badge badge-info'>{_esc(pd.get('method_used') or 'weak')}</span></td>"
            f"<td>{_fmt_num(pd.get('holdout_r2'))}</td>"
            f"<td>{_fmt_num(pd.get('holdout_rmse'))}</td>"
            f"<td>{_esc(pd.get('complexity'))}</td></tr>"
            for pd in pdes
        )
        parts.append(
            "<h3>Discovered PDEs</h3>"
            "<table><thead><tr><th>Equation</th><th>Dim</th><th>Method</th>"
            "<th>Holdout R²</th><th>Holdout RMSE</th><th>Complexity</th></tr></thead>"
            f"<tbody>{p_rows}</tbody></table>"
        )
    if conjs:
        c_rows = []
        for c in conjs:
            st_val = str(c.get("status") or "UNKNOWN")
            badge_cls = "badge-ok" if st_val == "PROVED_Z3" else "badge-fail" if st_val == "REFUTED" else "badge-warn"
            detail = c.get("counterexample") if st_val == "REFUTED" else c.get("proof_method")
            c_rows.append(
                f"<tr><td><code>{_esc(c.get('name'))}</code></td>"
                f"<td><code>{_esc(c.get('expr_str'))}</code></td>"
                f"<td><span class='badge {badge_cls}'>{_esc(st_val)}</span></td>"
                f"<td><code>{_esc(detail or '—')}</code></td></tr>"
            )
        parts.append(
            "<h3>Symbolic Conjectures</h3>"
            "<table><thead><tr><th>Name</th><th>Expression</th><th>Status</th>"
            "<th>Counterexample / Proof</th></tr></thead>"
            f"<tbody>{''.join(c_rows)}</tbody></table>"
        )
    if exps:
        e_rows = []
        for ex in exps:
            for item in (ex.get("top_experiments") or [])[:5]:
                if not isinstance(item, dict):
                    continue
                e_rows.append(
                    f"<tr><td>#{_esc(item.get('rank'))}</td>"
                    f"<td><code>{_esc(item.get('x'))}</code></td>"
                    f"<td><code>{_esc(item.get('predictions'))}</code></td>"
                    f"<td>{_fmt_num(item.get('min_pairwise_sigma'))}σ / {_fmt_num(item.get('max_pairwise_sigma'))}σ</td>"
                    f"<td>{_fmt_num(item.get('eig'))}</td></tr>"
                )
        if e_rows:
            parts.append(
                "<h3>Top Optimal Lab Experiments</h3>"
                "<table><thead><tr><th>Rank</th><th>Settings</th><th>Predicted Outputs</th>"
                "<th>Min / Max σ</th><th>EIG</th></tr></thead>"
                f"<tbody>{''.join(e_rows)}</tbody></table>"
            )
    if boards or locks:
        b_blocks: list[str] = []
        for b in boards:
            st_val = str(b.get("status") or "UNKNOWN")
            badge_cls = "badge-ok" if b.get("consensus_passed") else "badge-fail"
            m_rows = []
            for m in b.get("members") or []:
                if not isinstance(m, dict):
                    continue
                mv = str(m.get("verdict") or "VETO").upper()
                v_cls = "badge-ok" if mv == "PASS" else "badge-fail"
                m_unit = f" {m.get('unit')}" if m.get("unit") else ""
                m_rows.append(
                    f"<tr><td><strong>{_esc(m.get('role'))}</strong></td>"
                    f"<td>{_esc(m.get('kill_hypothesis'))}</td>"
                    f"<td><code>{_esc(m.get('executable_test'))}</code></td>"
                    f"<td><code>{_fmt_num(m.get('margin'))}{_esc(m_unit)}</code></td>"
                    f"<td><span class='badge {v_cls}'>{_esc(mv)}</span></td></tr>"
                )
            b_blocks.append(
                f"<p><strong>Task Domain:</strong> <code>{_esc(b.get('task_domain'))}</code> "
                f"<span class='badge {badge_cls}'>{_esc(st_val)}</span> "
                f"| <strong>Board:</strong> {int(b.get('pass_count') or 0)}/{int(b.get('member_count') or 0)} PASS "
                f"| <strong>Neurox Verified:</strong> <code>{_esc(bool(b.get('neurox_verified')))}</code></p>"
                "<table><thead><tr><th>Specialist Role</th><th>Kill Hypothesis</th>"
                "<th>Executable Test</th><th>Worst-Case Margin</th><th>Verdict</th></tr></thead>"
                f"<tbody>{''.join(m_rows)}</tbody></table>"
            )
        for lk in locks:
            lk_st = str(lk.get("status") or "UNKNOWN")
            lk_cls = "badge-ok" if lk.get("accepted") else "badge-fail"
            l_rows = []
            for inv in lk.get("invariants") or []:
                if not isinstance(inv, dict):
                    continue
                i_cls = "badge-ok" if inv.get("passed") else "badge-fail"
                pct = f"{float(inv['pct_change']):+.2f}%" if isinstance(inv.get("pct_change"), (int, float)) else "—"
                l_rows.append(
                    f"<tr><td><code>{_esc(inv.get('name'))}</code></td>"
                    f"<td><code>{_esc(inv.get('direction'))}</code></td>"
                    f"<td>{_fmt_num(inv.get('baseline'))}</td>"
                    f"<td>{_fmt_num(inv.get('optimized'))}</td>"
                    f"<td>{_fmt_num(inv.get('delta'))} ({_esc(pct)})</td>"
                    f"<td><span class='badge {i_cls}'>{'PASS' if inv.get('passed') else 'FAIL'}</span></td></tr>"
                )
            b_blocks.append(
                f"<p style='margin-top:14px;'><strong>Regression Lock:</strong> <code>{_esc(lk.get('lock_name'))}</code> "
                f"<span class='badge {lk_cls}'>{_esc(lk_st)}</span> "
                f"| <strong>Improved:</strong> <code>{_esc(', '.join(lk.get('improved_objectives') or []) or 'none')}</code> "
                f"| <strong>Regressed:</strong> <code>{_esc(', '.join(lk.get('regressed_invariants') or []) or 'none')}</code></p>"
                "<table><thead><tr><th>Locked Invariant</th><th>Dir</th><th>Pre-Opt</th>"
                "<th>Post-Opt</th><th>Delta</th><th>Status</th></tr></thead>"
                f"<tbody>{''.join(l_rows)}</tbody></table>"
            )
        parts.append(
            "<h3>Adversarial Review Board &amp; Regression-Lock Optimization</h3>"
            + "".join(b_blocks)
        )
    if nov_audits:
        n_rows = "".join(
            f"<tr><td><span class='badge badge-info'>Tier {_esc(na.get('novelty_tier'))}</span></td>"
            f"<td><code>{_esc(na.get('novelty_label'))}</code></td>"
            f"<td>{_esc(na.get('exact_hits'))} / {_esc(na.get('related_hits'))}</td>"
            f"<td>{_esc(na.get('rationale'))}</td></tr>"
            for na in nov_audits
        )
        parts.append(
            "<h3>Novelty Tier &amp; Prior-Art Audit</h3>"
            "<table><thead><tr><th>Tier</th><th>Label</th><th>Exact / Related</th>"
            "<th>Rationale</th></tr></thead>"
            f"<tbody>{n_rows}</tbody></table>"
        )
    if neg_results:
        nr_rows = "".join(
            f"<tr><td><code>{_esc(nr.get('branch_id'))}</code></td>"
            f"<td><code>{_esc(nr.get('novelty_mechanism') or '—')}</code></td>"
            f"<td><code>{_esc(nr.get('phase'))}</code></td>"
            f"<td><code>{_esc(nr.get('error_code'))}</code></td>"
            f"<td>{_esc(nr.get('reason'))}</td></tr>"
            for nr in neg_results
        )
        parts.append(
            "<h3>Negative Results Ledger (Refuted Wild Branches)</h3>"
            "<table><thead><tr><th>Branch</th><th>Novelty Mechanism</th><th>Phase</th>"
            "<th>Error Code</th><th>Reason</th></tr></thead>"
            f"<tbody>{nr_rows}</tbody></table>"
        )

    return (
        "<h2>Scientia Discovery Ledger</h2>"
        f"<div class='card'>{''.join(parts)}</div>"
    )


def _render_deep_discovery_section(session: Any, py_res: dict[str, Any] | None = None) -> str:
    dd = session.deep_discovery_state if getattr(session, "deep_discovery", False) else {}
    if not dd:
        return ""

    branches = dd.get("evaluated_branches") or {}
    b_rows = []
    for bid, entry in sorted(branches.items()):
        if not isinstance(entry, dict):
            continue
        arch = entry.get("architecture") or {}
        topo = arch.get("topology_name") or "—"
        rung = entry.get("fidelity_rung") or 0
        fid = entry.get("fidelity") or {}
        grid_d = fid.get("grid_convergence_delta_pct")
        cross_d = fid.get("cross_check_delta_pct")
        cross_order = fid.get("cross_check_order") or "—"
        cross_dofs = fid.get("cross_check_dofs")
        cross_cons = fid.get("cross_check_conservation_err_pct")
        b_rows.append(
            f"<tr><td><code>{_esc(bid)}</code></td><td><code>{_esc(entry.get('rev'))}</code></td>"
            f"<td>{_esc(topo)}</td><td><code>{_esc(entry.get('fingerprint'))}</code></td>"
            f"<td>Rung {rung}</td><td>{_fmt_num(grid_d)}%</td><td>{_fmt_num(cross_d)}%</td>"
            f"<td>{_esc(cross_order)}</td><td>{_fmt_num(cross_dofs)}</td>"
            f"<td>{f'{_fmt_num(cross_cons)}%' if cross_cons is not None else '—'}</td></tr>"
        )
    branch_tbl = (
        "<h3>Branch Comparison Matrix &amp; Rung-3 Cross-Check</h3>"
        "<table><thead><tr><th>Branch</th><th>Rev</th><th>Topology</th><th>Fingerprint</th>"
        "<th>Fidelity</th><th>Grid Δ</th><th>Cross-Check Δ</th><th>Order</th><th>DOFs</th>"
        "<th>Cons. Err</th></tr></thead><tbody>"
        + "".join(b_rows)
        + "</tbody></table>"
        if b_rows
        else '<p class="empty">No evaluated branches recorded.</p>'
    )

    adv_status = str(dd.get("adversarial_status") or "NONE")
    adv_badge = "badge-ok" if adv_status == "PASSED" else "badge-fail" if adv_status == "FAILED" else "badge-warn"
    adv_ch = dd.get("adversarial_challenge") or {}
    adv_res = dd.get("adversarial_result") or {}
    adv_html = (
        f"<h3>Server Adversarial Challenge Verdict</h3>"
        f"<p><span class='badge {adv_badge}'>{_esc(adv_status)}</span> "
        f"<code>{_esc(adv_ch.get('challenge_id') or '—')}</code> "
        f"Load multiplier: <code>{_esc(adv_ch.get('worst_case_load_multiplier') or '—')}x</code></p>"
    )
    if adv_res:
        adv_html += (
            f"<p><strong>Margin summary:</strong> {_esc(adv_res.get('margin_summary') or '—')}</p>"
            f"<p><strong>Worst-case metrics:</strong> <code>{_esc(adv_res.get('worst_case_metrics') or {})}</code></p>"
        )

    cands = dd.get("pareto_candidates") or []
    frontier = dd.get("pareto_frontier") or []
    front_fps = {c.get("fingerprint") for c in frontier if isinstance(c, dict)}
    p_rows = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        is_f = c.get("fingerprint") in front_fps
        role = '<span class="badge badge-ok">PARETO</span>' if is_f else '<span class="badge badge-info">DOMINATED</span>'
        m_prev = ", ".join(f"{mk}={_fmt_num(mv)}" for mk, mv in list((c.get("metrics") or {}).items())[:5])
        p_rows.append(
            f"<tr><td><code>{_esc(c.get('branch_id'))}</code></td><td><code>{_esc(c.get('rev'))}</code></td>"
            f"<td>{role}</td><td><code>{_esc(m_prev or '—')}</code></td></tr>"
        )
    min_k, max_k = infer_pareto_objectives(session.pareto_objective, session.quantitative_targets)
    objs = list(dict.fromkeys(min_k + max_k))
    scatter = _render_pareto_scatter_svg(cands, frontier, objs[0], objs[1]) if len(objs) >= 2 else ""
    opt_runs_py = [e for e in ((py_res or {}).get("pareto_optimization") or []) if isinstance(e, dict)]
    opt_seeds_disp = int(
        dd.get("max_opt_seeds")
        or max((int(e.get("n_seeds") or 1) for e in opt_runs_py), default=0)
    )
    opt_cv_disp = dd.get("hv_seed_cv_pct")
    if opt_cv_disp is None:
        run_cvs = [
            float(e["hv_seed_cv_pct"])
            for e in opt_runs_py
            if isinstance(e.get("hv_seed_cv_pct"), (int, float))
        ]
        opt_cv_disp = max(run_cvs) if run_cvs else None
    opt_vec_disp = "yes" if any(e.get("vectorized") for e in opt_runs_py) else "no"
    pareto_html = (
        f"<h3>Pareto Frontier ({len(frontier)} non-dominated / {len(cands)} verified points)</h3>"
        f"<p><strong>Convergence:</strong> <code>{_esc(dd.get('convergence_reason') or ('CONVERGED' if dd.get('converged') else 'PENDING'))}</code>"
        f" | <strong>Opt evals:</strong> <code>{int(dd.get('total_opt_evals') or 0)}</code>"
        f" | <strong>Seeds:</strong> <code>{opt_seeds_disp}</code>"
        f" | <strong>HV Seed CV:</strong> <code>{f'{_fmt_num(opt_cv_disp)}%' if opt_cv_disp is not None else '—'}</code>"
        f" | <strong>Vectorized:</strong> <code>{opt_vec_disp}</code>"
        f" | <strong>ΔHV:</strong> <code>{_fmt_num(dd.get('opt_delta_hv_pct'))}%</code>"
        f" | <strong>Global Pareto pts:</strong> <code>{len(dd.get('global_pareto_frontier') or [])}</code></p>"
        + (
            "<table><thead><tr><th>Branch</th><th>Rev</th><th>Status</th><th>Metrics</th></tr></thead><tbody>"
            + "".join(p_rows)
            + "</tbody></table>"
            if p_rows
            else '<p class="empty">No Pareto candidates recorded.</p>'
        )
        + (f"<div style='margin-top:12px;'>{scatter}</div>" if scatter else "")
    )
    global_front = dd.get("global_pareto_frontier") or []
    global_html = ""
    if global_front:
        gf_rows = []
        for g in global_front[:25]:
            if not isinstance(g, dict):
                continue
            gm = ", ".join(f"{mk}={_fmt_num(mv)}" for mk, mv in list((g.get("metrics") or {}).items())[:5])
            gf_rows.append(
                f"<tr><td><code>{_esc(g.get('branch_id'))}</code></td><td><code>{_esc(g.get('rev'))}</code></td>"
                f"<td><code>{_esc(gm)}</code></td></tr>"
            )
        global_html = (
            f"<h3>Global Cross-Architecture Pareto Frontier ({len(global_front)} points)</h3>"
            "<table><thead><tr><th>Branch</th><th>Rev</th><th>Objective Metrics</th></tr></thead><tbody>"
            + "".join(gf_rows)
            + "</tbody></table>"
        )
    return (
        "<h2>Deep Discovery &amp; Optimization Audit</h2>"
        f"<div class='card'>{branch_tbl}{adv_html}{pareto_html}{global_html}</div>"
    )


def _embed_artifact_html(art: ArtifactInfo) -> str | None:
    p = Path(art.path)
    if not art.valid or not p.is_file():
        return None
    if art.kind == "png":
        mime = "image/png"
    elif art.kind == "svg":
        mime = "image/svg+xml"
    else:
        return None
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    except OSError:
        return None
    return (
        f'<div class="plot-box">'
        f'<img src="data:{mime};base64,{b64}" alt="{_esc(art.filename)}"/>'
        f'<div class="plot-caption">{_esc(art.filename)} ({art.size_bytes:,} bytes)</div>'
        f'</div>'
    )


def _source_link(src: Any) -> str:
    url = src.url or ""
    if not url and src.source_type.value == "openalex":
        short = src.source_id.rsplit("/", 1)[-1]
        if re.match(r"^W\d+$", short):
            url = f"https://openalex.org/{short}"
    elif not url and src.source_type.value == "arxiv":
        url = f"https://arxiv.org/abs/{src.source_id}"
    elif not url and src.source_type.value == "pubchem":
        cid = src.source_id.replace("CID:", "").strip()
        if cid.isdigit():
            url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
    title = _esc(src.title or src.source_id)
    if url.startswith(("https://", "http://")):
        return f'<a href="{_esc(url)}" target="_blank" rel="noopener">{title}</a>'
    return title


def _detect_active_solvers(py_result: dict[str, Any]) -> list[str]:
    global _INSTALLED_SOLVERS_CACHE
    solvers_seen: set[str] = set()
    for entry in py_result.get("domain_checks") or []:
        if isinstance(entry, dict) and entry.get("solver"):
            solvers_seen.add(str(entry["solver"]))
    for entry in py_result.get("eos_checks") or []:
        if isinstance(entry, dict) and entry.get("available"):
            solvers_seen.add("CoolProp")
    if _INSTALLED_SOLVERS_CACHE is None:
        detected: list[str] = []
        for mod, label in (
            ("CoolProp", "CoolProp"),
            ("cantera", "cantera"),
            ("rdkit", "rdkit"),
            ("PySpice", "PySpice"),
            ("control", "control"),
            ("skfem", "scikit-fem"),
            ("networkx", "networkx"),
            ("z3", "z3-solver"),
            ("cvxpy", "cvxpy"),
            ("Bio", "biopython"),
            ("astropy", "astropy"),
            ("pybamm", "pybamm"),
        ):
            try:
                if importlib.util.find_spec(mod) is not None:
                    detected.append(label)
            except Exception:
                pass
        _INSTALLED_SOLVERS_CACHE = detected
    solvers_seen.update(_INSTALLED_SOLVERS_CACHE)
    return sorted(solvers_seen)


def _render_engineering_guardrails_section(
    session: Any,
    py_res: dict[str, Any] | None = None,
    *,
    validation_scope: str | None = None,
    open_physical_risks: list[dict[str, Any]] | None = None,
    honesty_flags: list[str] | None = None,
    trl_fallback_comparison: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Return ``(scope_and_risks_html, engineering_guardrails_html)``."""
    scope_txt = (
        validation_scope
        or "Analytical Model & Inequality Proof (Surrogate/Lumped-Parameter)"
    )
    risks = list(open_physical_risks or [])
    if not risks:
        risks = [
            {
                "category": "PROVED_ALGEBRAICALLY",
                "status": "PROVED",
                "items": ["Lumped-parameter / analytical model & inequality bounds (not 3D FEA/CFD)."],
            },
            {
                "category": "REQUIRES_3D_FEA_CFD_OR_HARDWARE_TEST",
                "status": "OPEN",
                "items": [
                    "3D EM/structural FEA, 3D conjugate CFD, and hardware prototype testing remain outside this proof scope."
                ],
            },
        ]
    risk_rows = []
    for rk in risks:
        if not isinstance(rk, dict):
            continue
        st_u = str(rk.get("status") or "OPEN").upper()
        cls = "badge-ok" if st_u == "PROVED" else "badge-fail" if "HIGH" in st_u else "badge-warn"
        items_html = "<br/>".join(_esc(x) for x in (rk.get("items") or []))
        risk_rows.append(
            f"<tr><td><code>{_esc(rk.get('category'))}</code></td>"
            f"<td><span class='badge {cls}'>{_esc(st_u)}</span></td>"
            f"<td>{items_html}</td></tr>"
        )
    flag_banner = ""
    if honesty_flags:
        flag_li = "".join(f"<li>{_esc(f)}</li>" for f in honesty_flags)
        flag_banner = (
            "<div style='margin-top:12px;padding:10px 14px;border-left:4px solid var(--warn);"
            "background:rgba(245,158,11,0.12);border-radius:6px;'>"
            f"<strong>Honesty &amp; Manufacturability Flags:</strong><ul style='margin:6px 0 0 18px;'>{flag_li}</ul></div>"
        )
    scope_html = (
        "<h2>Validation Scope &amp; Open Physical Risks</h2>"
        "<div class='card'>"
        f"<p><span class='badge badge-info'>Scope: {_esc(scope_txt)}</span></p>"
        "<p style='color:#cbd5e1;font-size:0.86rem;'>Lean 4 / Z3 proofs certify consistency of the "
        "submitted analytical/surrogate equations and inequality bounds only — they do <strong>not</strong> "
        "constitute 3D EM FEA, CFD, or hardware-ready certification.</p>"
        "<table><thead><tr><th>Category</th><th>Status</th><th>Items</th></tr></thead>"
        f"<tbody>{''.join(risk_rows)}</tbody></table>{flag_banner}</div>"
    )

    eg_stored = (getattr(session, "deep_discovery_state", None) or {}).get("engineering_guardrails") or {}
    bom_list = [r for r in ((py_res or {}).get("bom_checks") or eg_stored.get("bom_checks") or []) if isinstance(r, dict)]
    loss_list = [r for r in ((py_res or {}).get("loss_budget_checks") or eg_stored.get("loss_budget_checks") or []) if isinstance(r, dict)]
    env_list = [r for r in ((py_res or {}).get("envelope_checks") or eg_stored.get("envelope_checks") or []) if isinstance(r, dict)]
    trl_list = [r for r in ((py_res or {}).get("material_trl_records") or eg_stored.get("material_trl_records") or []) if isinstance(r, dict)]
    fb_list = [r for r in (trl_fallback_comparison or []) if isinstance(r, dict)]
    if not fb_list:
        seen_fb: set[str] = set()
        for tr in trl_list:
            for fb in (tr.get("trl7_fallback") or []):
                if isinstance(fb, dict):
                    fk = str(fb.get("formula") or fb.get("name") or "")
                    if fk and fk not in seen_fb:
                        seen_fb.add(fk)
                        fb_list.append(fb)

    parts: list[str] = []
    if bom_list:
        b_rows = []
        for bc in bom_list:
            st = '<span class="badge badge-ok">PASS</span>' if bc.get("passed") else '<span class="badge badge-fail">FAIL</span>'
            b_rows.append(
                f"<tr><td>{st}</td><td><code>{_fmt_num(bc.get('total_declared_mass_kg'))} kg</code></td>"
                f"<td><code>{_fmt_num(bc.get('total_corrected_mass_kg'))} kg</code></td>"
                f"<td><code>{_fmt_num(bc.get('adversarial_corrected_mass_kg'))} kg</code></td>"
                f"<td><code>{_esc(', '.join(bc.get('backends') or []) or '—')}</code></td></tr>"
            )
        parts.append(
            "<h3>BOM Stoichiometry &amp; Mass-Accounting Audit</h3>"
            "<table><thead><tr><th>Status</th><th>Declared Mass</th><th>Corrected Mass</th>"
            "<th>Adversarial Mass</th><th>Backend</th></tr></thead>"
            f"<tbody>{''.join(b_rows)}</tbody></table>"
        )
    if loss_list:
        l_rows = []
        for lc in loss_list:
            st = '<span class="badge badge-ok">PASS</span>' if lc.get("passed") else '<span class="badge badge-fail">FAIL</span>'
            l_rows.append(
                f"<tr><td>{st}</td><td><code>{_fmt_num(lc.get('eta_system_pct'))}%</code></td>"
                f"<td><code>{_fmt_num(lc.get('eta_product_pct'))}%</code></td>"
                f"<td><code>{_fmt_num(lc.get('sum_loss_W'))} W</code></td>"
                f"<td><code>{_esc(', '.join(lc.get('missing_categories') or []) or 'none')}</code></td></tr>"
            )
        parts.append(
            "<h3>Drivetrain Loss-Budget Verification</h3>"
            "<table><thead><tr><th>Status</th><th>η System</th><th>η Product</th>"
            "<th>Itemized Loss Sum</th><th>Missing Stages</th></tr></thead>"
            f"<tbody>{''.join(l_rows)}</tbody></table>"
        )
    if env_list:
        e_rows = []
        for ec in env_list:
            st = '<span class="badge badge-ok">PASS</span>' if ec.get("passed") else '<span class="badge badge-fail">UNVERIFIED_SUBSYSTEM_ENVELOPE</span>'
            e_rows.append(
                f"<tr><td><code>{_esc(ec.get('subsystem_name'))}</code></td><td>{st}</td>"
                f"<td><code>{_fmt_num(ec.get('torque_density_Nm_per_kg'))} N·m/kg</code></td>"
                f"<td><code>{_esc(ec.get('stress_standard') or 'none')}</code></td>"
                f"<td><code>{_fmt_num(ec.get('bending_sf'))} / {_fmt_num(ec.get('contact_sf'))}</code></td></tr>"
            )
        parts.append(
            "<h3>Subsystem Mechanical Envelope</h3>"
            "<table><thead><tr><th>Subsystem</th><th>Status</th><th>Torque Density</th>"
            "<th>Standard</th><th>Bending / Contact SF</th></tr></thead>"
            f"<tbody>{''.join(e_rows)}</tbody></table>"
        )
    if trl_list:
        t_rows = []
        for tr in trl_list:
            trl_v = int(tr.get("trl") or 0)
            st = (
                f'<span class="badge badge-ok">TRL {trl_v}</span>'
                if trl_v >= 7
                else f'<span class="badge badge-warn">TRL {trl_v} (SHORTFALL)</span>'
            )
            t_rows.append(
                f"<tr><td><code>{_esc(tr.get('material'))}</code></td><td>{st}</td>"
                f"<td><code>{_esc(tr.get('manufacturability_tier'))}</code></td>"
                f"<td>{_esc(tr.get('commercial_availability_note'))}</td></tr>"
            )
        fb_html = ""
        if fb_list:
            fb_rows = "".join(
                f"<tr><td><code>{_esc(fb.get('formula') or fb.get('name'))}</code></td>"
                f"<td><span class='badge badge-ok'>TRL {_esc(fb.get('trl'))}</span></td>"
                f"<td><code>{_esc(fb.get('manufacturability_tier') or 'COMMERCIAL_TRL7_PLUS')}</code></td>"
                f"<td>{_esc(fb.get('note') or '')}</td></tr>"
                for fb in fb_list
            )
            fb_html = (
                "<h4>Side-by-Side Commercial TRL ≥ 7 Fallback Comparison</h4>"
                "<table><thead><tr><th>Fallback Material</th><th>TRL</th><th>Tier</th><th>Notes</th></tr></thead>"
                f"<tbody>{fb_rows}</tbody></table>"
            )
        parts.append(
            "<h3>Material Manufacturability &amp; TRL Gate</h3>"
            "<table><thead><tr><th>Material</th><th>TRL</th><th>Tier</th><th>Availability</th></tr></thead>"
            f"<tbody>{''.join(t_rows)}</tbody></table>{fb_html}"
        )

    guardrails_html = (
        "<h2>Engineering Guardrails &amp; Manufacturability Audit</h2>"
        f"<div class='card'>{''.join(parts)}</div>"
        if parts
        else ""
    )
    return scope_html, guardrails_html


def export_html_dossier(
    db: Any,
    session_id: str,
    *,
    summary_markdown: str,
    final_status: str,
    artifacts: list[ArtifactInfo],
    failing_checks: list[str] | None = None,
    anomaly_justifications: dict[str, str] | None = None,
    validation_scope: str | None = None,
    open_physical_risks: list[dict[str, Any]] | None = None,
    honesty_flags: list[str] | None = None,
    trl_fallback_comparison: list[dict[str, Any]] | None = None,
) -> Path:
    """Export a self-contained portable HTML engineering dossier into ``db.traces_dir``."""
    session = db.get_session(session_id)
    if session is None:
        raise KeyError(f"Session not found: {session_id}")
    hypotheses = db.list_hypotheses(session_id)
    sources = db.get_grounding_sources(session_id)
    saved_modules = db.list_session_modules(session_id) if hasattr(db, "list_session_modules") else []
    latest_py_by_rev = db.get_latest_python_runs_by_rev(session_id) if hasattr(db, "get_latest_python_runs_by_rev") else {}
    current_rev = session.current_hypothesis_rev
    current_hyp = next((h for h in hypotheses if h.rev == current_rev), None)

    latest_py_run = (
        latest_py_by_rev.get(current_rev)
        if current_rev and current_rev in latest_py_by_rev
        else db.get_latest_verifier_run(session_id, current_rev, VerifierType.PYTHON)
        if current_rev
        else None
    )
    latest_lean_run = (
        db.get_latest_verifier_run(session_id, current_rev, VerifierType.LEAN)
        if current_rev
        else None
    )
    py_res = latest_py_run["result"] if latest_py_run else {}
    lean_res = latest_lean_run["result"] if latest_lean_run else {}

    py_sha = str(py_res.get("code_sha256") or "—")
    lean_sha = str(lean_res.get("code_sha256") or "—")
    metrics_bound = lean_res.get("metrics_bound")
    active_solvers = _detect_active_solvers(py_res)

    scope_label = (
        validation_scope
        or "Analytical Model & Inequality Proof (Surrogate/Lumped-Parameter)"
    )
    badge_cls = "badge-ok" if final_status == "VERIFIED" else "badge-warn"
    bound_badge = (
        '<span class="badge badge-ok">metrics_bound: true</span>'
        if metrics_bound is True
        else '<span class="badge badge-warn">metrics_bound: false</span>'
        if metrics_bound is False
        else '<span class="badge badge-info">metrics_bound: n/a</span>'
    )
    scope_badge = f'<span class="badge badge-info">{_esc(scope_label)}</span>'

    # Metrics & target compliance table
    metrics_dict = py_res.get("metrics") or {}
    flat_metrics = flatten_numeric_metrics(metrics_dict)
    violations, _anoms = evaluate_quantitative_targets(metrics_dict, session.quantitative_targets)
    metrics_rows = []
    for k, v in flat_metrics:
        violated = any(f" {k} =" in viol for viol in violations)
        st = '<span class="badge badge-fail">VIOLATED</span>' if violated else '<span class="badge badge-ok">OK</span>'
        metrics_rows.append(f"<tr><td><code>{_esc(k)}</code></td><td><code>{_fmt_num(v)}</code></td><td>{st}</td></tr>")
    metrics_html = (
        "<table><thead><tr><th>Metric</th><th>Value</th><th>Target Status</th></tr></thead><tbody>"
        + "".join(metrics_rows)
        + "</tbody></table>"
        if metrics_rows
        else '<p class="empty">No numeric metrics recorded.</p>'
    )

    # Multi-branch / Pareto comparison table
    base_metrics = flatten_numeric_metrics(session.baseline_metrics) if session.baseline_metrics else []
    base_map = dict(base_metrics)
    win_map = dict(flat_metrics)
    pareto_rows = []
    for h in hypotheses:
        py_r = latest_py_by_rev.get(h.rev) if latest_py_by_rev else db.get_latest_verifier_run(session_id, h.rev, VerifierType.PYTHON)
        hm = dict(flatten_numeric_metrics((py_r or {}).get("result", {}).get("metrics")))
        role = (
            "BASELINE_PASS"
            if session.baseline_rev and h.rev == session.baseline_rev
            else "WINNING"
            if h.rev == current_rev
            else "BRANCH"
        )
        m_preview = ", ".join(f"{mk}={_fmt_num(mv)}" for mk, mv in list(hm.items())[:5])
        pareto_rows.append(
            f"<tr><td><code>{_esc(h.rev)}</code></td><td><code>{_esc(h.branch_id)}</code></td>"
            f"<td>{_esc(h.title)}</td><td><span class='badge badge-info'>{_esc(role)}</span></td>"
            f"<td><code>{_esc(h.python_status.value)}</code> / <code>{_esc(h.lean_status.value)}</code></td>"
            f"<td><code>{_esc(m_preview or '—')}</code></td></tr>"
        )
    delta_html = ""
    if base_map and session.baseline_rev and session.baseline_rev != current_rev:
        d_rows = []
        for k in sorted(set(base_map) & set(win_map)):
            b_val = base_map[k]
            w_val = win_map[k]
            diff = w_val - b_val
            pct = f"{(diff / abs(b_val)) * 100.0:+.2f}%" if abs(b_val) > 1e-12 else "—"
            d_rows.append(
                f"<tr><td><code>{_esc(k)}</code></td><td>{_fmt_num(b_val)}</td>"
                f"<td>{_fmt_num(w_val)}</td><td>{_fmt_num(diff)}</td><td>{_esc(pct)}</td></tr>"
            )
        if d_rows:
            delta_html = (
                "<h3>Baseline → Optimized Deltas</h3>"
                "<table><thead><tr><th>Metric</th><th>Baseline</th><th>Optimized</th><th>Delta</th><th>% Change</th></tr></thead>"
                "<tbody>" + "".join(d_rows) + "</tbody></table>"
            )
    branches_html = (
        "<table><thead><tr><th>Rev</th><th>Branch</th><th>Title</th><th>Role</th><th>Py / Lean</th><th>Key Metrics</th></tr></thead><tbody>"
        + "".join(pareto_rows)
        + "</tbody></table>"
        + delta_html
        if pareto_rows
        else '<p class="empty">No hypotheses recorded.</p>'
    )

    # Robustness & Tornado SVG
    robustness_list = py_res.get("robustness") or []
    tornado_map = py_res.get("tornado_sensitivities") or {}
    rob_blocks = []
    for entry in robustness_list:
        if not isinstance(entry, dict):
            continue
        rname = str(entry.get("name") or "robustness")
        st_badge = (
            '<span class="badge badge-ok">PASS</span>'
            if entry.get("passed")
            else '<span class="badge badge-fail">FAIL</span>'
        )
        t_data = entry.get("tornado") or tornado_map.get(rname) or {}
        rob_blocks.append(
            f"<div class='card'><h3>{_esc(rname)} {st_badge}</h3>"
            f"<table><thead><tr><th>Samples</th><th>Nominal</th><th>P05</th><th>P50</th><th>P95</th><th>P99</th><th>Pass Rate</th></tr></thead>"
            f"<tbody><tr><td>{_esc(entry.get('n_samples') or '—')}</td><td>{_fmt_num(entry.get('nominal'))}</td><td>{_fmt_num(entry.get('p05'))}</td>"
            f"<td>{_fmt_num(entry.get('median'))}</td><td>{_fmt_num(entry.get('p95'))}</td><td>{_fmt_num(entry.get('p99'))}</td>"
            f"<td>{_fmt_num((entry.get('pass_rate') or 0) * 100)}%</td></tr></tbody></table>"
            f"<div style='margin-top:12px;'>{_render_tornado_svg(t_data, entry.get('nominal'))}</div></div>"
        )
    robustness_html = (
        "".join(rob_blocks)
        if rob_blocks
        else '<p class="empty">No Monte Carlo robustness checks recorded on the winning revision.</p>'
    )

    # Off-design checks
    offdesign = py_res.get("offdesign_checks") or []
    off_rows = []
    for entry in offdesign:
        if not isinstance(entry, dict):
            continue
        st = '<span class="badge badge-ok">PASS</span>' if entry.get("passed") else '<span class="badge badge-fail">FAIL</span>'
        off_rows.append(
            f"<tr><td><code>{_esc(entry.get('case_name'))}</code></td><td>{st}</td>"
            f"<td>{_esc(entry.get('failure_reason') or '—')}</td>"
            f"<td><code>{_esc(entry.get('metrics') or {})}</code></td></tr>"
        )
    offdesign_html = (
        "<table><thead><tr><th>Case</th><th>Status</th><th>Reason</th><th>Metrics</th></tr></thead><tbody>"
        + "".join(off_rows)
        + "</tbody></table>"
        if off_rows
        else '<p class="empty">No off-design / fault checks recorded.</p>'
    )

    # Domain solver checks
    domain_checks = list(py_res.get("domain_checks") or []) + list(py_res.get("eos_checks") or [])
    dom_rows = []
    for entry in domain_checks:
        if not isinstance(entry, dict):
            continue
        solver_name = entry.get("solver") or ("CoolProp" if "fluid" in entry else "domain")
        label = entry.get("name") or entry.get("fluid") or entry.get("smiles") or entry.get("seq_type") or "check"
        p_val = entry.get("passed")
        st = (
            '<span class="badge badge-ok">PASS</span>'
            if p_val is True
            else '<span class="badge badge-fail">FAIL</span>'
            if p_val is False
            else '<span class="badge badge-warn">WARN</span>'
        )
        detail = {k: v for k, v in entry.items() if k not in {"solver", "name", "passed"}}
        dom_rows.append(
            f"<tr><td><code>{_esc(solver_name)}</code></td><td><code>{_esc(label)}</code></td>"
            f"<td>{st}</td><td><code>{_esc(detail)}</code></td></tr>"
        )
    domain_html = (
        "<table><thead><tr><th>Solver</th><th>Check</th><th>Status</th><th>Details</th></tr></thead><tbody>"
        + "".join(dom_rows)
        + "</tbody></table>"
        if dom_rows
        else '<p class="empty">No domain solver checks recorded.</p>'
    )

    # Embedded plots
    embedded = [b for b in (_embed_artifact_html(a) for a in artifacts) if b is not None]
    plots_html = (
        f"<div class='plot-grid'>{''.join(embedded)}</div>"
        if embedded
        else '<p class="empty">No PNG/SVG plot artifacts exported for this revision.</p>'
    )

    # Lean 4 summary
    lean_status_val = str(lean_res.get("status") or "PENDING")
    lean_badge = "badge-ok" if lean_status_val == "PASS" else "badge-warn"
    lean_html = (
        f"<p><span class='badge {lean_badge}'>{_esc(lean_status_val)}</span> {bound_badge} {scope_badge}</p>"
        f"<p><strong>Verification Scope:</strong> {_esc(scope_label)}</p>"
        f"<p><strong>Lean SHA-256:</strong> <code>{_esc(lean_sha)}</code></p>"
        f"<p><strong>Diagnostics:</strong> {len(lean_res.get('diagnostics') or [])} | "
        f"<strong>Cheat tokens:</strong> {_esc(', '.join(lean_res.get('cheat_tokens') or []) or 'none')}</p>"
    )

    # Bibliography (grounded sources + standards_db provenance)
    bib_items = [
        f"<li><span class='badge badge-info'>{_esc(s.source_type.value)}</span> "
        f"{_source_link(s)} <span class='mono' style='color:#94a3b8'>[{_esc(s.source_id)}]</span></li>"
        for s in sources
    ]
    seen_prov = set()
    for p_entry in py_res.get("provenance") or []:
        if isinstance(p_entry, dict) and p_entry.get("grounded") and p_entry.get("source_id"):
            sid = str(p_entry["source_id"])
            if sid.startswith("STD:") and sid not in seen_prov:
                seen_prov.add(sid)
                bib_items.append(
                    f"<li><span class='badge badge-ok'>standards_db</span> "
                    f"<strong>{_esc(p_entry.get('name'))}</strong> "
                    f"<span class='mono' style='color:#94a3b8'>[{_esc(sid)}]</span></li>"
                )
    bib_html = (
        f"<ol>{''.join(bib_items)}</ol>"
        if bib_items
        else '<p class="empty">No grounded bibliography entries recorded.</p>'
    )

    modules_html = ""
    if saved_modules:
        mod_rows = "".join(
            f"<tr><td><code>{_esc(m.get('module_name'))}</code></td>"
            f"<td class='mono'>{_esc(m.get('sha256'))}</td>"
            f"<td>{_esc(m.get('created_at'))}</td></tr>"
            for m in saved_modules
        )
        modules_html = (
            "<h2>Saved Session Modules</h2><div class='card'>"
            "<table><thead><tr><th>Module</th><th>SHA-256</th><th>Saved (UTC)</th></tr></thead><tbody>"
            f"{mod_rows}</tbody></table></div>"
        )

    just_html = ""
    if anomaly_justifications:
        j_rows = "".join(
            f"<tr><td><code>{_esc(k)}</code></td><td>{_esc(v)}</td></tr>"
            for k, v in anomaly_justifications.items()
        )
        just_html = (
            "<h2>Anomaly Justifications</h2><div class='card'>"
            "<table><thead><tr><th>Metric</th><th>Justification</th></tr></thead><tbody>"
            f"{j_rows}</tbody></table></div>"
        )

    scope_html, eng_guardrails_html = _render_engineering_guardrails_section(
        session,
        py_res,
        validation_scope=scope_label,
        open_physical_risks=open_physical_risks,
        honesty_flags=honesty_flags,
        trl_fallback_comparison=trl_fallback_comparison,
    )
    doc_heading = (
        "Neurox Concept Dossier (Low-TRL)"
        if final_status == "CONCEPT_VERIFIED_LOW_TRL"
        else "Neurox Verified Engineering Dossier"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Neurox Engineering Dossier — {_esc(session_id)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="container">
  <header class="cert">
    <div class="cert-top">
      <div>
        <h1>{doc_heading}</h1>
        <div style="color:#cbd5e1;font-size:0.95rem;">{_esc(session.goal)}</div>
      </div>
      <div>
        <span class="badge {badge_cls}">{_esc(final_status)}</span>
        {bound_badge}
        {scope_badge}
      </div>
    </div>
    <div class="meta-grid">
      <div class="meta-item"><div class="meta-label">Session ID</div><div class="meta-val">{_esc(session_id)}</div></div>
      <div class="meta-item"><div class="meta-label">Effort Preset</div><div class="meta-val">{_esc(session.effort_level.value)}</div></div>
      <div class="meta-item"><div class="meta-label">Timestamp (UTC)</div><div class="meta-val">{_esc(utc_now_iso())}</div></div>
      <div class="meta-item"><div class="meta-label">Winning Revision</div><div class="meta-val">{_esc(current_rev or '—')}</div></div>
      <div class="meta-item"><div class="meta-label">Python SHA-256</div><div class="meta-val">{_esc(py_sha)}</div></div>
      <div class="meta-item"><div class="meta-label">Lean SHA-256</div><div class="meta-val">{_esc(lean_sha)}</div></div>
      <div class="meta-item" style="grid-column:1 / -1;"><div class="meta-label">Active Domain Solvers</div><div class="meta-val">{_esc(', '.join(active_solvers) or 'core')}</div></div>
    </div>
  </header>

  <h2>Executive Summary</h2>
  <div class="card"><pre class="summary">{_esc(summary_markdown)}</pre></div>

  <h2>Verified Metrics &amp; Target Compliance</h2>
  <div class="card">{metrics_html}</div>

  <h2>Multi-Branch / Pareto Comparison</h2>
  <div class="card">{branches_html}</div>

  {_render_deep_discovery_section(session, py_res)}

  {_render_scientia_section(session, py_res)}

  <h2>Robustness &amp; Tornado Sensitivity</h2>
  {robustness_html}

  <h2>Off-Design &amp; Fault Stress Checks</h2>
  <div class="card">{offdesign_html}</div>

  <h2>Domain Solver Verification Checks</h2>
  <div class="card">{domain_html}</div>

  <h2>Embedded Figures</h2>
  <div class="card">{plots_html}</div>

  <h2>Strict Lean 4 Proof Summary</h2>
  <div class="card">{lean_html}</div>

  {scope_html}

  {eng_guardrails_html}

  {modules_html}

  {just_html}

  <h2>Grounded Bibliography</h2>
  <div class="card">{bib_html}</div>

  <footer>Generated offline by Neurox MCP v1.0.0 — zero external CDNs, fully portable single-file dossier.</footer>
</div>
</body>
</html>
"""

    db.traces_dir.mkdir(parents=True, exist_ok=True)
    safe_id = _safe_segment(session_id, "session")
    out_path = db.traces_dir / f"{safe_id}_dossier.html"
    tmp_path = out_path.with_suffix(f".html.{threading.get_ident()}.tmp")
    tmp_path.write_text(doc, encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path.resolve()
