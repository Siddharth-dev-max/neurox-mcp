---
description: Run a Neurox v1.0 verification session at Low effort (fast sanity and unit/bound check).
---

1. Call `neurox_init_session` with `effort_level="Low"`, explicit `quantitative_targets`, and `physical_constraints` for the user's problem.
2. Call `neurox_ground_knowledge` with 2–5 queries (at least 3 unique grounding sources) and call `neurox_lookup_material` if using curated `standards_db` alloys or semiconductors.
3. Call `neurox_submit_hypothesis` with clear assumptions, mechanism, and governing equations.
4. Call `neurox_verify_python` using `neurox_check` (Pint units, `check_dimensional_consistency`, `param(..., source_id=...)` / `get_material(...)`, `check_bound`, and any relevant domain verifier).
5. Call `neurox_finalize_report` (with `anomaly_justifications` if any >10x flags trigger) and link the exported JSON trace and portable HTML Engineering Dossier (`dossier_html_path`).
