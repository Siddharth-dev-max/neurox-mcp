# Neurox MCP (`neurox-mcp`)

**Version 1.0.0** — A model-agnostic, server-enforced neuro-symbolic scientific discovery and engineering verification MCP server.

`neurox-mcp` connects to any MCP-capable LLM client and enforces a grounded, auditable, quantitative engineering workflow instead of trusting free-form calculations. Every session moves through a persistent SQLite state machine combining live scientific literature and materials grounding, an AST-validated Python physics sandbox with optional multi-domain solvers, deterministic Python → Lean 4 formal proof binding (`NeuroxMetrics.lean`), portable offline HTML Engineering Dossiers, and side-by-side session benchmarking.

---

## Overview & Architecture

```mermaid
stateDiagram-v2
    [*] --> INIT: neurox_init_session
    INIT --> GROUNDED: neurox_ground_knowledge<br/>(>= min_grounding_sources)
    GROUNDED --> HYPOTHESIZED: neurox_submit_hypothesis
    HYPOTHESIZED --> ITERATING: verifier fail / cheat /<br/>target, off-design, duplicate branch,<br/>or ADVERSARIAL_CHALLENGE_PENDING
    ITERATING --> HYPOTHESIZED: neurox_submit_hypothesis<br/>(within iteration & branch caps)
    HYPOTHESIZED --> VERIFIED_PARTIAL: python PASS<br/>(Lean required & pending, all gates met)
    HYPOTHESIZED --> BASELINE_PASS: Deep Discovery or Pareto<br/>gate pending
    BASELINE_PASS --> HYPOTHESIZED: submit new branch / refinement
    BASELINE_PASS --> VERIFIED_PARTIAL: all gates met<br/>(Lean required & pending)
    VERIFIED_PARTIAL --> VERIFIED_PASS: Lean PASS (standard)
    VERIFIED_PARTIAL --> OPTIMIZED_PASS: Lean PASS (Pareto)
    HYPOTHESIZED --> VERIFIED_PASS: python PASS (Low / Medium)
    VERIFIED_PASS --> FINALIZED: neurox_finalize_report<br/>(VERIFIED + HTML Dossier)
    OPTIMIZED_PASS --> FINALIZED: neurox_finalize_report<br/>(VERIFIED + HTML Dossier)
    BASELINE_PASS --> FINALIZED: budget exhausted<br/>(UNVERIFIED_GAPS)
    ITERATING --> FINALIZED: budget exhausted<br/>(UNVERIFIED_GAPS)
    FINALIZED --> [*]
```

Every invalid or gated transition — out-of-order tool calls, stale revisions, query counts outside `[2, 5]`, exceeded branch caps, `SERVER_TARGET_VIOLATION`, `OFFDESIGN_CHECKS_REQUIRED`, `ANOMALY_REVIEW_REQUIRED`, `UNBOUND_LEAN_METRICS`, `DUPLICATE_BRANCH_DESIGN`, `MIN_BRANCHES_NOT_MET`, `FIDELITY_RUNG_REQUIRED`, `GRID_CONVERGENCE_FAILED`, `CROSS_CHECK_DIVERGENCE`, `CROSS_CHECK_CONSERVATION_FAILED`, `GLOBAL_OPTIMIZATION_REQUIRED`, `MULTI_SEED_OPT_REQUIRED`, `INSUFFICIENT_UQ_SAMPLES`, `ROBUSTNESS_REQUIRED_FOR_ADVERSARIAL`, `ADVERSARIAL_CHALLENGE_PENDING`, `ADVERSARIAL_CHALLENGE_FAILED`, `PARETO_FRONT_INCOMPLETE`, `CONVERGENCE_NOT_REACHED`, or premature finalization — returns a structured `{ "ok": false, "error_code": "...", "required_next_step": "..." }` payload without crashing the MCP transport.

---

## Key Capabilities

- **Live Grounding + Offline Engineering Standards DB**
  - Concurrent literature and data connectors: **OpenAlex**, **arXiv** (safe XML DTD/ENTITY rejection), **PubChem** (name + formula fallback), **Materials Project v2 API** (18 offline fallback records when `MP_API_KEY` is unset), and **16 NIST CODATA constants** via `scipy.constants` (plus `V_T_300K`), cached for 7 days in SQLite WAL storage.
  - Curated offline **`standards_db`** (`v1.0.0`, 16 materials total) exposed via `neurox_lookup_material` and sandbox `get_material()`:
    - **10 structural / aerospace / energy alloys** (temperature-indexed property curves): `316L_SS`, `Al_6061_T6`, `CuCrZr`, `GRCop_42`, `GRCop_84`, `Haynes_282`, `Inconel_617`, `Inconel_718`, `SiC_CVD`, `Ti_6Al_4V`.
    - **6 semiconductor / electronic materials**: `Cu_interconnect`, `GaN`, `HfO2`, `MoS2_monolayer`, `Si`, `SiC_4H`.
  - Parameter provenance enforcement via `neurox_check.param(name, value, unit, source_id)` checked against read-only `NEUROX_GROUNDING_PATH` (automatically whitelisting session OpenAlex/arXiv/PubChem IDs, all `standards_db` `STD:*` IDs, `"NIST"`, and `"OFFLINE_MATERIALS"`).
- **AST-Validated Python Sandbox + Optional Multi-Domain Solvers**
  - Core scientific stack always included: **`Pint`**, **`SymPy`**, **`SciPy`**, **`NumPy`**, **`Matplotlib`**.
  - Blocks unsafe/network imports (`os`, `subprocess`, `socket`, `httpx`, `requests`, `urllib`, `pickle`, `ctypes`, `importlib`, etc.) and calls (`__import__`, `eval`, `exec`). Every script runs in an isolated temporary directory with `stdin=subprocess.DEVNULL` and must call `neurox_check.emit_result(...)`.
  - Optional `[science]` extras (all prebuilt wheels, gracefully optional at runtime with clean warnings if absent): **`CoolProp`**, **`cantera`**, **`rdkit`**, **`PySpice`** (plus built-in pure-NumPy MNA circuit solver), **`control`** (`python-control` with SciPy Bode fallback), **`scikit-fem`**, **`networkx`**, **`z3-solver`**, **`cvxpy`**, **`biopython`** (with pure-Python sequence fallback), and **`astropy`**.
  - Optional `[battery]` extra: **`pybamm>=24.1`** (`check_pybamm_available()` and `run_pybamm_sanity("SPM"|"SPMe"|"DFN", options=..., parameter_set=...)` with explicit SEI/lithium-plating options and session-ledger metadata).
  - **Neurox Scientia De Novo Discovery (`[scientia]` extra, `v1.0.0-scientia`):** `pymatgen`, `ase`, `rdkit`, `scikit-fem`, `pysindy`, `pybamm`, `z3-solver` — powering:
    1. **De Novo Materials & Molecules** (`invent_crystal_candidates`, `invent_molecule_candidates`, `evaluate_candidate_stability` — optional `CHGNet` / `MACE-MP-0` relaxation with Born-Mayer + Pauling + $E_{\text{hull}}$ offline fallback).
    2. **Blank-Slate 2D SIMP Topology Optimizer** (`optimize_topology_2d` — `thermal_conduction`, `structural_compliance`, `magnetic_flux` via `scikit-fem` / SciPy sparse Q4 FEM).
    3. **Symbolic Law & PDE Discovery v2** (`discover_law_v2`, `discover_pde_v2` — Buckingham-$\Pi$ + optional `PySINDy`/`PySR`/`gplearn` with strict out-of-domain extrapolation holdout rejection).
    4. **Two-Phase Wild-Idea Sandbox** (`two_phase_discovery=True`: `DIVERGENT_EXPLORATION` requiring >= 2 wild branches + >= 1 baseline → `ADVERSARIAL_SURVIVAL` with Negative Results Ledger).
    5. **Automated Prior-Art & Novelty-Tier Audit** (`neurox_novelty_audit` MCP tool — Tier 0 param opt / Tier 1 novel combination / Tier 2 de novo discovery + honesty flag on `neurox_finalize_report`).
    6. **Engineering & Manufacturability Guardrails** (`engineering_guardrails.py` + `materials_discovery.py`):
       - **Stoichiometry & BOM mass accounting** (`check_bom_stoichiometry`, `audit_metrics_stoichiometry_hint`): validates `elemental_mass_kg ≈ alloy_mass_kg * wt_fraction` via `pymatgen.core.Composition` (±2%, IUPAC fallback), rejects conflated `mass_kg` / elemental-for-alloy errors (`STOICHIOMETRY_MASS_CONFLATION`), and re-evaluates nominal/adversarial mass limits against corrected totals.
       - **Multi-stage drivetrain loss budget & subsystem envelope** (`check_loss_budget`, `check_subsystem_envelope`): enforces itemized non-zero `copper_i2r`, `core_eddy`, `windage_churning`, and `gearbox_mesh_bearing` stages at `eta >= 95%` (`LOSS_BUDGET_INCOMPLETE` / `LOSS_BUDGET_VIOLATION`) and flags `> 400 N·m/kg` gearboxes without AGMA/ISO 6336 bending & contact safety factors as `UNVERIFIED_SUBSYSTEM_ENVELOPE`.
       - **Material manufacturability / TRL gate** (`classify_material_trl`, `min_trl` in `neurox_init_session`): flags `< TRL 7` winners with `MANUFACTURABILITY_TRL_SHORTFALL`, downgrades `VERIFIED` → `CONCEPT_VERIFIED_LOW_TRL` (or rejects when `min_trl >= 7`), and emits side-by-side commercial `TRL >= 7` fallbacks (e.g., `Sm2Co17` / heavy-RE-free `Nd2Fe14B`).
       - **Formal verification scope honesty**: JSON traces and HTML dossiers explicitly label Lean 4 / Z3 badges as *"Analytical Model & Inequality Proof (Surrogate/Lumped-Parameter)"* alongside a **Validation Scope & Open Physical Risks** ledger separating algebraically proved checks from items still requiring 3D FEA/CFD/prototype test.
  - Optional heavy MLIP / Julia symbolic regression installs (not required for CPU/offline runs): `pip install chgnet` (or `mace-torch`) for neural-network crystal relaxation, and `pip install pysr` (requires Julia runtime) for external symbolic regression.
- **Rigorous Quantitative & Robustness Gates**
  - **Server-side target enforcement:** cross-checks emitted metrics against `session.quantitative_targets` (`{"min": x, "max": y}` dicts and `_min` / `_max` numeric keys) and overrides spoofed `ASSERT_PASS` results with `SERVER_TARGET_VIOLATION`.
  - **Physics sanity checks:** `check_dimensional_consistency()`, `check_conservation()` (`CONSERVATION_VIOLATION`), and `check_monotonicity()` (`MONOTONICITY_VIOLATION`).
  - **Uncertainty & sensitivity:** `check_robustness()` runs deterministic Latin-Hypercube Monte Carlo sampling (optional vectorized `batch_eval_fn`; emits `P05`, `P50`, `P95`, `P99`, `pass_rate`, and Spearman rank correlations) plus one-at-a-time **Tornado sensitivities** (`ROBUSTNESS_FAILURE`).
  - **Vectorized multi-seed global Pareto optimization:** `optimize_pareto()` runs LHS + multi-weight DE/rand/1/bin + optional Nelder-Mead knee polish, supports vectorized `batch_eval_fn(X)` and multi-seed repeatability (`n_seeds`, `hv_seed_mean`, `hv_seed_std`, `hv_seed_cv_pct`), and enforces `GLOBAL_OPTIMIZATION_REQUIRED` / `MULTI_SEED_OPT_REQUIRED`. Passing `pareto_objective` on `High`+ sessions requires reaching `BASELINE_PASS` first, then submitting a branch that improves a listed objective by `>= min_improvement_pct` to unlock `OPTIMIZED_PASS`.
  - **Rung-3 cross-check & conservation closure:** `declare_fidelity()` supports optional `cross_check_order`, `cross_check_dofs`, `cross_check_conservation_err_pct`, and `cross_check_refinement_deltas_pct`. Any declared `cross_check_conservation_err_pct > 0.1%` raises `CROSS_CHECK_CONSERVATION_FAILED` (mandatory on `Ultra` Rung 3).
  - **Off-design fault checks:** `check_offdesign()` (`OFFDESIGN_FAILURE`) paired with `require_offdesign_min` (`OFFDESIGN_CHECKS_REQUIRED`).
  - **Anomaly review:** metrics exceeding a positive `min` target by `> 10x` raise `ORDER_OF_MAGNITUDE_ANOMALY` and require explicit `anomaly_justifications` before `neurox_finalize_report` unlocks `VERIFIED`.
- **Deterministic Python → Lean 4 Auto-Binding**
  - Every passing Python run generates a read-only `NeuroxMetrics.lean` file containing scaled integer (`_x1000 : Int`) and natural (`_nat : Nat`) constants stamped with `python_code_sha256` and `hypothesis_rev`, including optimizer/UQ/fidelity/adversarial bindings (`m_opt_evals_*`, `m_opt_seeds_*`, `m_opt_delta_hv_pct_*`, `m_opt_hv_seed_cv_pct_*`, `m_mc_samples_*`, `m_mc_p99_*`, `m_fidelity_rung_*`, `m_grid_convergence_delta_pct_*`, `m_cross_check_delta_pct_*`, `m_cross_check_dofs_*`, `m_cross_check_conservation_err_pct_*`, and `m_adv_*`).
  - `neurox_verify_lean` strips comments/strings to block `sorry`, `admit`, and `axiom`, prepends `NeuroxMetrics.lean`, adjusts diagnostic line numbers (including Lean 4.37+ category suffixes like `error(lean.unknownIdentifier):`), counts `theorem` declarations, and compiles via `lake env lean` in `lean_workspace/` (pinned to `leanprover/lean4:v4.37.1`). Under `lean_strict=True` (`Max`/`Ultra`), proofs must bind at least one `NeuroxMetrics.*` identifier (`UNBOUND_LEAN_METRICS`) and produce zero warnings.
- **Portable Outputs & Benchmarking**
  - **HTML Engineering Dossier** (`<session_id>_dossier.html`): single-file offline report with zero external CDNs containing verification badges, Python & Lean SHA-256 hashes, `metrics_bound` status, active solvers, target compliance, Pareto branch deltas, a **Deep Discovery & Optimization Audit** section (Branch Comparison Matrix & Rung-3 Cross-Check Order/DOFs/Conservation Closure, Multi-Seed Hypervolume Repeatability, Server Adversarial Challenge Verdict, Pareto Frontier table + inline SVG 2D scatter plot), inline SVG Tornado chart, off-design & domain solver tables, base64-embedded PNG/SVG figures, Lean 4 summary, saved session modules, and clickable bibliography links.
  - **Session Benchmarking** (`neurox_compare_sessions`): compares two SQLite sessions side-by-side (shared metric `B - A` and `% change`, iterations, grounding counts, Lean binding, robustness pass rates, off-design counts, `branches_explored`, `max_fidelity_rung`, `adversarial_passed`, `pareto_points`, `total_opt_evals`, `opt_seeds`, `hv_seed_cv_pct`, `cross_check_conservation_err_pct`, `mc_samples`, and `global_pareto_count`) and exports `compare_<id_a>_vs_<id_b>.html`.
  - **Colab T4 Handoff:** `export_colab_script=True` (enabled by default in `Ultra` guidance) writes a self-contained `colab_<rev>.py` with embedded `neurox_check.py` and any saved session modules (`neurox_save_module`).

---

## Detailed Setup Guide (Windows, macOS & Linux)

### One-Command Quick Install (Recommended)

Run the bundled installer from the repository root. It automatically installs `uv` if missing, builds a clean machine-native `.venv` from `uv.lock` with the full `[science]` solver stack, verifies the package, installs all `/neurox-*` slash-command skills globally into `~/.gemini/config/skills/<name>/SKILL.md` (so they work in **every** Antigravity project, not just this folder), and prints your ready-to-paste MCP client JSON config with your exact local path filled in:

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```
*(Optional flags: `-CoreOnly` for the lightweight core stack without optional `[science]` solvers; `-WithDev` to include `pytest`; `-SkipGlobalSkills` to skip installing global `/neurox-*` skills.)*

**macOS / Linux:**
```bash
chmod +x install.sh && ./install.sh
```
*(Optional flags: `--core-only` for the lightweight core stack; `--with-dev` to include `pytest`; `--skip-global-skills` to skip installing global `/neurox-*` skills.)*

### Prerequisites

- **Python 3.11+**
- **`uv`** (recommended: [docs.astral.sh/uv](https://docs.astral.sh/uv/)) — or standard `python -m venv` + `pip`
- **Optional — Lean 4 via `elan`** (required only for `High`, `Extra High`, `Max`, and `Ultra` effort presets; pinned to `leanprover/lean4:v4.37.1`):
  - **Windows (PowerShell):**
    ```powershell
    Invoke-WebRequest -Uri https://raw.githubusercontent.com/leanprover/elan/master/elan-init.ps1 -OutFile elan-init.ps1
    .\elan-init.ps1
    ```
  - **macOS / Linux:**
    ```bash
    curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh
    ```
  Restart your terminal afterward and confirm `lean --version` and `lake --version` resolve on `PATH`.

### Install with `uv` (Recommended)

From the repository root:

```bash
# Core server + dev test suite (Pint, SymPy, SciPy, NumPy, Matplotlib, pytest)
uv sync --extra dev

# Full multi-domain stack (adds CoolProp, cantera, rdkit, PySpice, control,
# scikit-fem, networkx, z3-solver, cvxpy, biopython, astropy)
uv sync --extra science --extra dev

# Optional PyBaMM electrochemical / battery modeling stack
uv sync --extra science --extra battery --extra dev
```

*(Note: `uv` installs prebuilt binary wheels by default when available; pass `--only-binary=:all:` to `uv pip install` if you want to strictly forbid source builds.)*

### Fallback Install with `venv` + `pip`

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -e ".[science,dev]"
```

**macOS / Linux:**
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install --only-binary=:all: -e ".[science,dev]"
```

*(Replace `.[science,dev]` with `.[dev]` for the lightweight core install without the optional multi-domain solvers.)*

### Optional `.env` Configuration

Every external API used by Neurox is free and works without keys. Copy `.env.example` to `.env` (or pass values in your MCP client's `env` block) to customize behavior:

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `NEUROX_OPENALEX_EMAIL` | Optional | unset | Enables OpenAlex polite-pool `mailto=` and polite `User-Agent`. |
| `MP_API_KEY` | Optional | unset | Materials Project v2 API key. Without it, `materials.py` falls back to 18 offline reference records (`Si`, `Ge`, `GaN`, `SiC`, `GaAs`, `InP`, `AlN`, `MoS2`, `WS2`, `WSe2`, `Graphene`, `hBN`, `Cu`, `Al`, `Au`, `TiN`, `SiO2`, `HfO2`). |
| `NEUROX_DB_PATH` | Optional | `~/.neurox/sessions.db` | Override SQLite database path (accepts `:memory:`). |
| `NEUROX_TRACES_DIR` | Optional | `~/.neurox/traces` | Override JSON audit trace, HTML Dossier, and Benchmark Card directory. |
| `NEUROX_ARTIFACTS_DIR` | Optional | `~/.neurox/artifacts` | Override validated SVG/PNG plot, `NeuroxMetrics.lean`, and Colab script directory. |

### Verify Installation

Run the full offline deterministic test suite (no external network calls):

```bash
# Windows / macOS / Linux
uv run pytest -v -m "not live"
```

*(If an IDE currently holds a lock on `.venv\Scripts\neurox-mcp.exe` on Windows, run `uv run --no-sync pytest -v -m "not live"` or `.\.venv\Scripts\python.exe -m pytest -v -m "not live"`.)*

Optional live API smoke tests (OpenAlex, arXiv, PubChem):

```bash
uv run pytest -v -m live tests/test_connectors.py
```

---

## Connecting to MCP Clients

Use the executable path matching your OS:
- **Windows:** `C:/path/to/neurox-mcp/.venv/Scripts/neurox-mcp.exe` (forward slashes in JSON)
- **macOS / Linux:** `/path/to/neurox-mcp/.venv/bin/neurox-mcp`

*(All examples below use `stdio`, the default transport. Importing `neurox_mcp.server` never creates `~/.neurox/sessions.db`; SQLite initializes lazily on the first tool call. All server logs go to `stderr`.)*

### Google Antigravity Desktop

Add to your Antigravity MCP config (`mcp_config.json`):

```json
{
  "mcpServers": {
    "neurox-mcp": {
      "command": "C:/path/to/neurox-mcp/.venv/Scripts/neurox-mcp.exe",
      "args": [],
      "env": {
        "NEUROX_OPENALEX_EMAIL": "your-email@example.com",
        "MP_API_KEY": "",
        "NEUROX_DB_PATH": "C:/Users/<YourUser>/.neurox/sessions.db",
        "NEUROX_TRACES_DIR": "C:/Users/<YourUser>/.neurox/traces",
        "NEUROX_ARTIFACTS_DIR": "C:/Users/<YourUser>/.neurox/artifacts"
      }
    }
  }
}
```

### Claude Desktop

Add to `claude_desktop_config.json` (`%APPDATA%\Claude\` on Windows, `~/Library/Application Support/Claude/` on macOS):

```json
{
  "mcpServers": {
    "neurox-mcp": {
      "command": "C:/path/to/neurox-mcp/.venv/Scripts/neurox-mcp.exe",
      "args": [],
      "env": {
        "NEUROX_OPENALEX_EMAIL": "your-email@example.com"
      }
    }
  }
}
```

### Cursor

Add to `~/.cursor/mcp.json` (or `.cursor/mcp.json` in a workspace):

```json
{
  "mcpServers": {
    "neurox-mcp": {
      "command": "C:/path/to/neurox-mcp/.venv/Scripts/neurox-mcp.exe",
      "args": [],
      "env": {
        "NEUROX_OPENALEX_EMAIL": "your-email@example.com"
      }
    }
  }
}
```

### Gemini CLI

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "neurox-mcp": {
      "command": "C:/path/to/neurox-mcp/.venv/Scripts/neurox-mcp.exe",
      "args": [],
      "env": {
        "NEUROX_OPENALEX_EMAIL": "your-email@example.com"
      }
    }
  }
}
```

### Remote `streamable-http` Transport

`neurox-mcp` supports FastMCP `streamable-http` serving `/mcp` (CLI defaults: `--transport stdio`, `--host 127.0.0.1`, `--port 8000`):

```bash
neurox-mcp --transport streamable-http --host 127.0.0.1 --port 8123 --allow-tunnel
```

> **Security reminder:** `--allow-tunnel` disables FastMCP DNS-rebinding `Host`/`Origin` rejection so temporary tunnel domains (such as `*.trycloudflare.com`) are accepted. Only enable `--allow-tunnel` for short-lived, authenticated or isolated testing sessions, and stop the server and tunnel immediately when finished.

---

## How to Use Neurox

### One-Command Slash Usage (Works in Any Project)

Neurox registers **7 native FastMCP `@server.prompt()` commands** (available in any MCP client supporting prompts) plus **8 Antigravity workflow definitions** in `.agent/workflows/` (including `/neurox-scientia` in the Scientia Edition). Running `install.ps1` / `install.sh` automatically copies them into Antigravity's global skills directory (`~/.gemini/config/skills/<name>/SKILL.md` on macOS/Linux, `%USERPROFILE%\.gemini\config\skills\<name>\SKILL.md` on Windows) so `/neurox-*` autocompletes in **every** workspace, not just the Neurox folder:

| Command | Arguments | Purpose |
| --- | --- | --- |
| `/neurox-low` | `problem`, optional `pareto_focus` | Fast sanity check, units, bounds, basic provenance. |
| `/neurox-medium` | `problem`, optional `pareto_focus` | Units, SymPy, bounds, sanity checks, SVG/PNG plots (Lean optional). |
| `/neurox-high` | `problem`, optional `pareto_focus` | SciPy, LHS robustness, off-design checks, Pareto gate, Lean 4 proof. |
| `/neurox-extra-high` | `problem`, optional `pareto_focus` | Deep Discovery (≥2 branches, Rung ≥2, ≥200 eval Pareto, ≥250 UQ, adversarial corner, ≥2 Pareto pts, ≤1.0% conv.), Lean 4. |
| `/neurox-max` | `problem`, optional `pareto_focus` | Deep Discovery (≥3 branches, Rung ≥2, 2-seed ≥500 eval Pareto, ≥500 UQ, adversarial corner, ≥3 Pareto pts, ≤0.5% conv.), strict `NeuroxMetrics` Lean 4. |
| `/neurox-ultra` | `problem`, optional `pareto_focus` | Deep Discovery (≥4 branches, Rung 3 ≤0.1% closure, 3-seed ≥2000 eval Pareto, ≥2500 UQ, adversarial corner, ≥4 Pareto pts, ≤0.5% conv.), Colab T4 handoff, strict `NeuroxMetrics` Lean 4. |
| `/neurox-scientia` | `problem`, optional `pareto_focus` | **Scientia Edition:** All `Ultra` gates + `declare_novelty_gap` + `discover_law` (Buckingham-Pi STLSQ + GP), `discover_pde` (Weak-Form SINDy-PDE), `design_experiment`, `test_conjecture`, and **Scientia Discovery Ledger**. |
| `/neurox-compare` | `session_id_a`, `session_id_b` | Side-by-side benchmark audit (metrics, Lean, optimizer, UQ, fidelity, conservation) and HTML Benchmark Card export. |

### Effort Presets Table

Values taken directly from `src/neurox_mcp/effort_presets.py`:

| Effort Level | Max Iters | Default Timeout (s) | Min Grounding | Lean Req / Strict | Max Branches | Min Distinct Branches | Min Fidelity Rung | Min Opt Evals | Min Opt Seeds | Min MC Samples | Adversarial Stress | Min Pareto Pts | Conv. Tol % | Colab |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `Low` | 2 | 30 | 3 | No / No | 1 | 1 | 1 | 0 | 1 | 0 | No | 0 | — | No |
| `Medium` | 4 | 60 | 6 | No (rec.) / No | 1 | 1 | 1 | 0 | 1 | 0 | No | 0 | — | No |
| `High` | 8 | 120 | 10 | Yes / No | 2 | 1 | 1 | 0 | 1 | 100 | No | 0 | — | No |
| `Extra High` | 15 | 180 | 15 | Yes / No | 3 | 2 | 2 | 200 | 1 | 250 | Yes | 2 | 1.0% | No |
| `Max` | 30 | 240 | 25 | Yes / Yes | 5 | 3 | 2 | 500 | 2 | 500 | Yes | 3 | 0.5% | No |
| `Ultra` | 100 | 300 | 30 | Yes / Yes | Unrestricted | 4 | 3 | 2000 | 3 | 2500 | Yes | 4 | 0.5% | Yes |
| `Scientia` | 100 | 300 | 30 | Yes / Yes | Unrestricted | 4 | 3 | 2000 | 3 | 2500 | Yes | 4 | 0.5% | Yes *(+ Novelty Gap & Discovery)* |

### MCP Tools Reference (10 Registered Tools)

| Tool | Parameters | Purpose |
| --- | --- | --- |
| `neurox_init_session` | `goal`, `domain`, `effort_level`, `quantitative_targets`, `physical_constraints`, `pareto_objective=None`, `deep_discovery=None` | Create a persistent session, preset limits, optional Pareto/off-design gates, and Deep Discovery override (`None` follows preset defaults; `False` disables the 4 Deep Discovery gates for lightweight runs). |
| `neurox_ground_knowledge` | `session_id`, `queries` (2–5), `material_formulas=None` | Query OpenAlex, arXiv, PubChem, Materials Project v2 (+ offline fallback), and NIST CODATA. |
| `neurox_save_module` | `session_id`, `module_name`, `python_code` | Validate (AST security + reserved-name check) and persist a reusable session Python module under `<artifacts_dir>/<session_id>/lib/` without consuming an iteration. |
| `neurox_lookup_material` | `name` (or `"list"`), `T_K=None` | Read-only lookup and temperature interpolation in the 16-material `standards_db`. |
| `neurox_submit_hypothesis` | `session_id`, `title`, `mechanism`, `assumptions`, `governing_equations`, `branch_id="main"` | Register `rev_1`, `rev_2`, … within iteration and branch limits (allowed in `GROUNDED`, `ITERATING`, `BASELINE_PASS`). |
| `neurox_verify_python` | `session_id`, `hypothesis_rev`, `python_code`, `timeout_sec=None`, `export_colab_script=False` | AST-validated sandbox run (`timeout_sec=None` uses `preset.default_python_timeout_sec`) with `neurox_check` (vectorized multi-seed `optimize_pareto`, high-sample `check_robustness`, Rung-3 conservation closure `<= 0.1%`, saved session module imports), target/off-design/anomaly enforcement, plot export, and `NeuroxMetrics.lean` generation. |
| `neurox_verify_lean` | `session_id`, `hypothesis_rev`, `lean_code`, `timeout_sec=60` | Anti-cheat scan, auto-prepended `NeuroxMetrics.lean` binding, `theorem_count`, and `lake env lean` check. |
| `neurox_get_status` | `session_id` | Return full resumable SQLite state, remaining iterations, active hypothesis, verifier runs, anomaly flags, and next tool. |
| `neurox_finalize_report` | `session_id`, `summary_markdown`, `anomaly_justifications=None` | Enforce anomaly justifications, lock session, write JSON audit trace, and export the portable HTML Engineering Dossier. |
| `neurox_compare_sessions` | `session_id_a`, `session_id_b`, `label_a="Session A"`, `label_b="Session B"` | Read-only side-by-side metric/verification diff and HTML Benchmark Card export. |

### Concrete Usage Examples

**(a) Quick `/neurox-ultra` design prompt:**
```text
/neurox-ultra Design a regeneratively cooled 100 kN / 15 MPa methalox nozzle throat comparing 4 distinct architecture/alloy branches (e.g., CuCrZr milled, GRCop-42 milled, GRCop-84 ribbed, and SiC_CVD hybrid). Achieve Rung 3 fidelity (grid delta <= 1%, cross-solver delta <= 5% via CoolProp), pass Monte Carlo robustness and >= 2 off-design throttle/transient checks, survive the server adversarial corner challenge, map >= 4 Pareto points to <= 0.5% convergence (or a grounded physical bound), and prove the thickness window with strict NeuroxMetrics Lean 4.
```

**(b) Benchmarking two completed runs:**
```text
/neurox-compare nx_a1b2c3d4e5f6 nx_9f8e7d6c5b4a
```

**(c) Where output files are saved (default `~/.neurox/`):**
- `~/.neurox/sessions.db` — SQLite WAL database holding all sessions, grounding sources, constants, hypotheses, verifier runs, trace events, and HTTP cache.
- `~/.neurox/traces/<session_id>.json` — complete machine-readable audit trace.
- `~/.neurox/traces/<session_id>_dossier.html` — self-contained portable HTML Engineering Dossier.
- `~/.neurox/traces/compare_<id_a>_vs_<id_b>.html` — side-by-side HTML Benchmark Card.
- `~/.neurox/artifacts/<session_id>/<rev>/` — validated `.svg` / `.png` plots and read-only `NeuroxMetrics.lean`.
- `~/.neurox/artifacts/<session_id>/colab_<rev>.py` — self-contained Colab T4 script (when `export_colab_script=True`).

---

## Repository Layout

```text
.agent/workflows/              # Antigravity slash workflow definitions (8 files incl. neurox-scientia.md)
install.ps1 / install.sh       # One-command Windows / Linux & macOS installers (+ global Antigravity skills)
src/neurox_mcp/
├── __init__.py                # __version__ = "1.0.0"
├── server.py                  # FastMCP v1 server, CLI flags, 10 tools, 7 prompts
├── models.py                  # Pydantic models & SessionState/VerifierStatus enums
├── effort_presets.py          # Low -> Ultra presets & aliases
├── state_machine.py           # Enforced transitions, Pareto & Deep Discovery gates, anomaly review
├── deep_discovery.py          # Fingerprinting, adversarial challenge gen, Pareto frontier, convergence
├── storage/db.py              # SQLite WAL DB, idempotent migrations, trace export, cache
├── connectors/                # openalex.py, arxiv_client.py, pubchem.py, materials.py, nist_constants.py
├── grounding/standards_db.py  # 10 alloys (T-indexed) + 6 semiconductors (v1.0.0)
├── reporting/                 # dossier_export.py, compare_export.py
└── verifiers/                 # neurox_check.py, scientia.py, lean_metrics.py, python_sandbox.py, visual_export.py, lean_verifier.py
lean_workspace/                # Pinned leanprover/lean4:v4.37.1 workspace (lakefile.lean, lake-manifest.json, lean-toolchain)
tests/                         # Offline deterministic suites + @pytest.mark.live connector tests
```

---

## Troubleshooting & Limitations

- **Reloading MCP after updates (Windows file lock):** If an IDE is running `neurox-mcp.exe`, `uv run` cannot overwrite it after package metadata changes. Restart/reload the MCP server connection in your client (or use `uv run --no-sync pytest ...` while the server is active).
- **Lean 4 not found (`LEAN_NOT_INSTALLED`):** Confirm `elan`'s `bin` directory (`~/.elan/bin`) is on `PATH` and visible to your MCP client process. Restart the client after installing `elan`.
- **Optional solvers missing:** If you installed only the core dependencies (`uv sync`), optional helpers in `neurox_check.py` emit clean warnings instead of crashing (`control` and `verify_sequence` use SciPy / pure-Python fallbacks; `verify_circuit_mna` runs on NumPy even without an `ngspice` DLL for `PySpice`). Install the full stack anytime with `uv sync --extra science`.
- **Scope & engineering limitations:** `neurox-mcp` targets rapid, auditable **1D/2D analytical, thermodynamic/EOS, circuit, control, molecular, sequence, SMT/convex, and lightweight FEM** verification during design exploration. It is **not** a substitute for full 3D commercial CFD, coupled nonlinear FEA, flight qualification testing, or stamped code certification.

---

## License

Copyright 2026 `Siddharth-dev-max`. Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms.
