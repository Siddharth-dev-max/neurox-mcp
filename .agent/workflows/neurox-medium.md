---
description: Run a Neurox v1.0 verification session at Medium effort (units, SymPy, bounds, plots).
---

1. Call `neurox_init_session` with `effort_level="Medium"`, explicit `quantitative_targets`, and `physical_constraints` for the user's problem.
2. Call `neurox_ground_knowledge` with 2–5 queries (at least 6 unique grounding sources) and call `neurox_lookup_material` for relevant curated `standards_db` materials.
3. Call `neurox_submit_hypothesis` with explicit assumptions, mechanism, and governing equations.
4. Call `neurox_verify_python` using `neurox_check` (Pint units, SymPy, `check_dimensional_consistency`, `param()` / `get_material()` provenance, `check_conservation`, `check_monotonicity`, domain solvers, and SVG/PNG plots).
5. Optionally call `neurox_verify_lean` for formal proof checks referencing `NeuroxMetrics.*` constants.
6. Call `neurox_finalize_report` (with `anomaly_justifications` if flagged) and link the exported trace and portable HTML Engineering Dossier (`dossier_html_path`).
