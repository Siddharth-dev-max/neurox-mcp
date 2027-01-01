---
description: Run a Neurox Scientia v2.0 de novo discovery session (two-phase Wild-Idea Sandbox, de novo materials/molecules, 2D SIMP topology, OOD law/PDE discovery, prior-art Tier 0/1/2 novelty audit, max-5 Adversarial Review Board, and Regression-Locked Optimization).
---

1. Call `neurox_init_session` with `effort_level="Scientia"`, `two_phase_discovery=True`, `target_novelty_tier=2`, explicit `quantitative_targets`, `physical_constraints`, and `pareto_objective` (`require_offdesign_min >= 2`; inherits all Ultra floors).
2. Call `neurox_ground_knowledge` with 2–5 queries (>= 30 unique grounding sources) and audit relevant materials via `neurox_lookup_material`.
3. **Novelty Gap Declaration (Required):** Call `neurox_check.declare_novelty_gap(gap_type, conflicting_sources, unexplored_regime, falsifiable_prediction, summary=...)`.
4. **Phase A — `DIVERGENT_EXPLORATION` (De Novo Invention):**
   - Submit at least **1 conventional baseline branch** (`novelty_mechanism="baseline"`) and at least **2 out-of-distribution ("wild") branches** tagged with `novelty_mechanism` in `{"de_novo_material", "blank_slate_topology", "symbolic_law", "cross_domain_physics"}`.
   - Use the de novo engines inside `neurox_verify_python`:
     - `neurox_check.invent_crystal_candidates(base_formula, substitutions=..., dopants=...)`
     - `neurox_check.invent_molecule_candidates(seed_smiles, mutations=...)`
     - `neurox_check.evaluate_candidate_stability(candidate, reference_phases=...)` (CHGNet/MACE-MP-0 or Born-Mayer + $E_{\text{hull}}$ / RDKit SAScore)
     - `neurox_check.optimize_topology_2d(mode="thermal_conduction"|"structural_compliance"|"magnetic_flux", nx=..., ny=..., vol_frac=...)`
     - `neurox_check.discover_law_v2(X, y, var_names, dim_matrix=..., min_ood_r2=0.90)` / `neurox_check.discover_pde_v2(u, coords, min_ood_r2=0.90)` (strict out-of-domain extrapolation holdout)
   - Adversarial board vetoes are deferred during Phase A; every refuted wild branch is automatically logged as a structured **Negative Result** (never deleted).
5. **Phase B — `ADVERSARIAL_SURVIVAL`:** Unlocks automatically once >= 2 wild branches + >= 1 baseline have been evaluated.
   - Run full Ultra verification (reusable modules, >= 4 branches, `optimize_pareto(n_seeds=3, budget>=2000)`, `check_robustness(n_samples>=2500)`, >= 2 `check_offdesign` cases, Rung-3 `declare_fidelity` with conservation <= 0.1%, optional PyBaMM `DFN`/`SPM`/`SPMe` for battery tasks, and strict Lean 4 binding `NeuroxMetrics.*`).
   - Execute `neurox_check.run_adversarial_board(task_domain, members, candidate_metrics, ...)` (1–5 non-overlapping ruthless specialists; every `PASS` requires executable test + finite margin; any `VETO` blocks consensus).
   - Run bounded post-pass refinement locked by `neurox_check.verify_regression_lock(...)`.
6. **Prior-Art & Novelty-Tier Audit (Required for Tier 2 claims):** Call `neurox_novelty_audit(session_id=..., formula=..., smiles=..., topology_signature=..., law_expression=..., e_hull_ev_atom=...)` to assign strict **Tier 0 / Tier 1 / Tier 2**. If a session targets Tier 2 but finishes at Tier 0/1, `neurox_finalize_report` automatically attaches an explicit `NOVELTY_TIER_SHORTFALL` honesty notice.
7. Call `neurox_finalize_report` and share the portable HTML Dossier featuring the **Scientia Discovery Ledger**, **Adversarial Review Board**, **Novelty Tier Audit**, and **Negative Results Ledger**.
