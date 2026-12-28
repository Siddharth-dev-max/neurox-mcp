---
description: Run a Neurox v1.0 active optimization session at Extra High effort (reusable modules, DE Pareto, high-sample UQ, Rung 2+, Lean 4).
---

1. Call `neurox_init_session` with `effort_level="Extra High"`, explicit `quantitative_targets`, `physical_constraints`, and `pareto_objective` (`require_offdesign_min >= 2`; Deep Discovery gates default ON, `timeout_sec` defaults to 180s).
2. Call `neurox_ground_knowledge` with 2–5 queries (>= 15 unique grounding sources) and `neurox_lookup_material` for `standards_db` references.
3. **Reusable Physics Modules:** Save shared material/physics functions and optional vectorized `batch_eval_fn(X)` evaluators once via `neurox_save_module(session_id, module_name, python_code)` (zero iteration cost) and `import <module_name>` in subsequent revisions.
4. **Global Optimization & Multi-Architecture:** Submit >= **2 genuinely distinct branches** (`declare_architecture(...)`), running `neurox_check.optimize_pareto(..., budget>=200, n_seeds=1, batch_eval_fn=...)` on each branch to map the `global_pareto_frontier` (avoid `GLOBAL_OPTIMIZATION_REQUIRED` and `DUPLICATE_BRANCH_DESIGN`).
5. **High-Sample UQ & Fidelity Ladder:** Run vectorized `check_robustness(..., n_samples>=250, batch_eval_fn=...)` (P05/P50/P95/P99 + Spearman + Tornado), `>= 2` `check_offdesign` cases, and `declare_fidelity(rung=2, method=..., discretization_nodes>=20, grid_convergence_delta_pct<=1.0)`.
6. **Adversarial Survival:** Re-run the winning branch against the server-issued `ADVERSARIAL_CHALLENGE_PENDING` corner test via `verify_adversarial(challenge_id, passed, worst_case_metrics, margin_summary)`.
7. **Convergence & Lean 4:** Reach `delta_hv_pct <= 1.0%` (or plateau / grounded `declare_physical_bound(...)`), then certify in `neurox_verify_lean` binding `NeuroxMetrics.*` (including `m_opt_*`, `m_mc_*`, `m_fidelity_rung_*`, and `m_adv_*`).
8. Call `neurox_finalize_report` (fast `< 5s` dossier export) and share `dossier_html_path`.
