---
description: Run a Neurox v1.0 verification session at High effort (SciPy, robustness, off-design, Pareto, Lean 4).
---

1. Call `neurox_init_session` with `effort_level="High"`, explicit `quantitative_targets`, `physical_constraints`, and `pareto_objective` (`minimize`/`maximize`, `min_improvement_pct`, `require_offdesign_min >= 2`; `timeout_sec` defaults to 120s).
2. Call `neurox_ground_knowledge` with 2–5 queries until at least 10 unique grounding sources are persisted, and call `neurox_lookup_material` for relevant `standards_db` alloys/semiconductors.
3. Call `neurox_submit_hypothesis` for the baseline candidate.
4. Call `neurox_verify_python` using `neurox_check` (Pint, SciPy, `param()` / `get_material()`, `check_conservation`, `check_monotonicity`, domain solvers including optional `pybamm` via `check_pybamm_available()` / `run_pybamm_sanity()` for battery/electrochemistry tasks, `check_robustness(..., n_samples>=100)` LHS + Tornado, at least 2 `check_offdesign` cases, and SVG/PNG plots).
5. After reaching `BASELINE_PASS`, submit at least one optimization branch improving a Pareto objective by `>= min_improvement_pct` to reach `OPTIMIZED_PASS` (after Lean passes).
6. Call `neurox_verify_lean` to formally prove governing bounds referencing `NeuroxMetrics.*` constants with zero `sorry`/`admit`/`axiom`.
7. Call `neurox_finalize_report` (with `anomaly_justifications` if flagged) and share the portable HTML Engineering Dossier (`dossier_html_path`).
