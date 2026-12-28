---
description: Benchmark two Neurox sessions side-by-side and generate a portable HTML Benchmark Card.
---

1. Call `neurox_compare_sessions(session_id_a, session_id_b)` with the two session IDs provided by the user (passing descriptive `label_a` and `label_b` if known).
2. Summarize aligned shared numeric metric deltas (`B - A` and `% change`), iterations used, grounding source counts, Lean proof status (`metrics_bound`, `theorem_count`), robustness pass rates (`mc_samples`), off-design check counts, and Deep Discovery / optimizer / Rung-3 stats (`branches_explored`, `max_fidelity_rung`, `adversarial_passed`, `pareto_points`, `total_opt_evals`, `opt_seeds`, `hv_seed_cv_pct`, `cross_check_conservation_err_pct`, `global_pareto_count`).
3. Link the exported HTML Benchmark Card (`comparison_html_path`) and state which design dominates under the stated engineering constraints.
