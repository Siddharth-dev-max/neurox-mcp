---
description: Run a Neurox v1.0 active optimization session at Max effort (reusable modules, multi-seed vectorized DE Pareto, 500+ UQ, strict Lean 4).
---

1. Call `neurox_init_session` with `effort_level="Max"`, explicit `quantitative_targets`, `physical_constraints`, and `pareto_objective` (`require_offdesign_min >= 2`; Deep Discovery gates default ON, `timeout_sec` defaults to 240s).
2. Call `neurox_ground_knowledge` with 2–5 queries (>= 25 unique grounding sources) and audit materials via `neurox_lookup_material`.
3. **Reusable Physics Modules:** Save shared physics/material models and fast vectorized `batch_eval_fn(X)` evaluators via `neurox_save_module(session_id, module_name, python_code)` (zero iteration cost) and `import <module_name>` across branches.
4. **Global Optimization & Multi-Architecture:** Submit >= **3 distinct branches** (up to 5) via `declare_architecture(...)`, running `neurox_check.optimize_pareto(..., budget>=500, n_seeds=2, batch_eval_fn=...)` on each branch to merge into `global_pareto_frontier` and report Hypervolume seed CV repeatability.
5. **High-Sample UQ & Fidelity Ladder:** Run vectorized `check_robustness(..., n_samples>=500, batch_eval_fn=...)` (P05/P50/P95/P99 + Spearman + Tornado), `>= 2` `check_offdesign` cases, and `declare_fidelity(rung=2, method=..., discretization_nodes>=20, grid_convergence_delta_pct<=1.0)`.
6. **Adversarial Survival:** Survive the server-issued `ADVERSARIAL_CHALLENGE_PENDING` corner via `verify_adversarial(challenge_id, passed, worst_case_metrics, margin_summary)`.
7. **Convergence & Strict Lean 4:** Prove `delta_hv_pct <= 0.5%` (or plateau / grounded `declare_physical_bound(...)`), then certify under `lean_strict=True` binding `NeuroxMetrics.*` (`m_opt_evals_*`, `m_opt_seeds_*`, `m_opt_hv_seed_cv_pct_*`, `m_mc_*`, `m_fidelity_rung_*`, `m_adv_*`).
8. Call `neurox_finalize_report` (with `anomaly_justifications` if flagged) and share `dossier_html_path`.
