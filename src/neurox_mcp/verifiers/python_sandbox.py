"""Isolated Python physics verifier sandbox with AST security checks."""

from __future__ import annotations

import ast
import hashlib
import json
import keyword
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from neurox_mcp.grounding.standards_db import all_standard_source_ids, export_standards_json
from neurox_mcp.models import ArtifactInfo, PythonVerificationResult, VerifierStatus
from neurox_mcp.verifiers.lean_metrics import (
    evaluate_quantitative_targets,
    generate_lean_metrics_file,
    remove_lean_metrics_file,
)
from neurox_mcp.verifiers.visual_export import (
    _safe_segment,
    collect_and_export_artifacts,
    resolve_artifacts_dir,
)

RESULT_PREFIX = "NEUROX_RESULT:"

BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "requests",
        "httpx",
        "urllib",
        "http",
        "ftplib",
        "shutil",
        "ctypes",
        "multiprocessing",
        "pty",
        "webbrowser",
        "pickle",
        "os",
        "importlib",
    }
)

BLOCKED_CALLS: frozenset[str] = frozenset({"__import__", "eval", "exec"})

_WINDOWS_ENV_KEYS = ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "PATHEXT", "PATH")

_NEUROX_CHECK_PATH = Path(__file__).with_name("neurox_check.py")
_SCIENTIA_PATH = Path(__file__).with_name("scientia.py")
_MATERIALS_DISC_PATH = Path(__file__).with_name("materials_discovery.py")
_TOPOLOGY_DISC_PATH = Path(__file__).with_name("topology_discovery.py")
_ENG_GUARD_PATH = Path(__file__).with_name("engineering_guardrails.py")
_MODULE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,40}$")
_RESERVED_MODULE_NAMES: frozenset[str] = frozenset(
    {
        "neurox_check",
        "scientia",
        "builtins",
        "__builtins__",
        "numpy",
        "scipy",
        "sympy",
        "pint",
        "matplotlib",
        "coolprop",
        "cantera",
        "rdkit",
        "pyspice",
        "control",
        "skfem",
        "networkx",
        "z3",
        "cvxpy",
        "bio",
        "astropy",
        "pybamm",
        "pybammsolvers",
        "casadi",
        "pymatgen",
        "ase",
        "chgnet",
        "mace",
        "pysindy",
        "pysr",
        "gplearn",
    }
) | frozenset(getattr(sys, "stdlib_module_names", ()))

# Explicitly permitted optional scientific solver packages (read-only math/physics;
# none weaken BLOCKED_MODULES or BLOCKED_CALLS).
ALLOWED_SOLVER_MODULES: frozenset[str] = frozenset(
    {
        "pybamm",
        "pybammsolvers",
        "casadi",
        "anytree",
        "pymatgen",
        "ase",
        "chgnet",
        "mace",
        "pysindy",
        "pysr",
        "gplearn",
        "rdkit",
        "skfem",
    }
)


def session_lib_dir(session_id: str, artifacts_dir: Path | str | None = None) -> Path:
    """Return ``<artifacts_dir>/<safe_session>/lib`` for reusable session modules."""
    root = resolve_artifacts_dir(artifacts_dir)
    return root / _safe_segment(session_id, "session") / "lib"


def validate_module_name(module_name: str) -> str | None:
    """Return an error string if ``module_name`` is invalid or reserved."""
    clean = str(module_name or "").strip()
    if not _MODULE_NAME_RE.match(clean):
        return (
            f"Invalid module_name {module_name!r}: must match "
            r"^[a-zA-Z_][a-zA-Z0-9_]{0,40}$."
        )
    if keyword.iskeyword(clean) or clean.lower() in {n.lower() for n in _RESERVED_MODULE_NAMES}:
        return f"Reserved module_name {module_name!r} is not allowed."
    return None


def save_session_module_file(
    *,
    session_id: str,
    module_name: str,
    python_code: str,
    artifacts_dir: Path | str | None = None,
    allowed_imports: set[str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Validate and persist a reusable module under ``<artifacts_dir>/<session>/lib``."""
    name_err = validate_module_name(module_name)
    if name_err is not None:
        return False, {"error_code": "INVALID_INPUT", "message": name_err}

    violations, syntax_error = _validate_ast_security(
        python_code, allowed_imports=allowed_imports
    )
    if syntax_error is not None:
        return False, {"error_code": "SYNTAX_ERROR", "message": syntax_error}
    if violations:
        return False, {
            "error_code": "SECURITY_VIOLATION",
            "message": "Module rejected by sandbox AST security validator.",
            "failures": violations,
        }

    lib_dir = session_lib_dir(session_id, artifacts_dir=artifacts_dir)
    lib_dir.mkdir(parents=True, exist_ok=True)
    out_path = (lib_dir / f"{module_name}.py").resolve()
    out_path.write_text(python_code, encoding="utf-8")
    digest = hashlib.sha256(python_code.encode("utf-8")).hexdigest()
    return True, {
        "module_name": module_name,
        "path": str(out_path),
        "sha256": digest,
        "size_bytes": out_path.stat().st_size,
    }


def _is_usable_python(path: Path) -> bool:
    """Return True if ``path`` is an existing (and on POSIX, executable) file."""
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def resolve_python_executable() -> str:
    """Resolve a usable Python interpreter even when hosted by a console script."""
    current = Path(sys.executable)
    if current.stem.lower().startswith("python") and _is_usable_python(current):
        return str(current)

    prefix = Path(sys.prefix)
    if os.name == "nt":
        candidates = (prefix / "Scripts" / "python.exe", prefix / "python.exe")
    else:
        candidates = (prefix / "bin" / "python", prefix / "bin" / "python3")
    for candidate in candidates:
        if _is_usable_python(candidate):
            return str(candidate)

    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            return found

    raise FileNotFoundError(
        f"Could not locate a usable Python interpreter "
        f"(sys.executable='{sys.executable}', sys.prefix='{sys.prefix}')."
    )


def _validate_ast_security(
    python_code: str,
    allowed_imports: set[str] | None = None,
) -> tuple[list[str], str | None]:
    """Parse ``python_code`` and return ``(security_violations, syntax_error)``."""
    try:
        tree = ast.parse(python_code)
    except SyntaxError as exc:
        line = f" (line {exc.lineno})" if exc.lineno is not None else ""
        return [], f"SyntaxError{line}: {exc.msg}"

    allowed = {item.strip() for item in (allowed_imports or set()) if item.strip()}
    violations: list[str] = []

    def _is_module_allowed(full_name: str) -> bool:
        root_name = full_name.split(".", 1)[0]
        return full_name in allowed or root_name in allowed

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_name = alias.name.split(".", 1)[0]
                if root_name in BLOCKED_MODULES and not _is_module_allowed(alias.name):
                    violations.append(
                        f"Line {node.lineno}: blocked import '{alias.name}'."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_name = node.module.split(".", 1)[0]
                if root_name in BLOCKED_MODULES and not _is_module_allowed(node.module):
                    violations.append(
                        f"Line {node.lineno}: blocked import from '{node.module}'."
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name in BLOCKED_CALLS and func_name not in allowed:
                    violations.append(
                        f"Line {node.lineno}: blocked call '{func_name}()'."
                    )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in BLOCKED_CALLS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"builtins", "__builtins__"}
                and node.func.attr not in allowed
            ):
                violations.append(
                    f"Line {node.lineno}: blocked call '{node.func.value.id}.{node.func.attr}()'."
                )

    return violations, None


def _build_sandbox_env(
    temp_dir: Path,
    mpl_config_dir: Path,
    grounding_path: Path | None = None,
    standards_path: Path | None = None,
    lib_dir: Path | None = None,
) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _WINDOWS_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(mpl_config_dir)
    py_paths = [str(temp_dir)]
    if lib_dir is not None and lib_dir.is_dir():
        py_paths.append(str(lib_dir))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    if grounding_path is not None:
        env["NEUROX_GROUNDING_PATH"] = str(grounding_path)
    if standards_path is not None:
        env["NEUROX_STANDARDS_PATH"] = str(standards_path)
    return env


def _coerce_output(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _extract_result_payload(stdout: str) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Return ``(found, payload_dict, parse_error)`` from the last NEUROX_RESULT line."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith(RESULT_PREFIX):
            raw_json = stripped[len(RESULT_PREFIX) :].strip()
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                return True, None, f"Malformed NEUROX_RESULT JSON: {exc}"
            if not isinstance(parsed, dict):
                return True, None, "NEUROX_RESULT payload must be a JSON object."
            return True, parsed, None
    return False, None, None


def _export_colab_handoff(
    python_code: str,
    *,
    session_id: str,
    hypothesis_rev: str,
    artifacts_dir: Path | str | None,
    session_modules: list[dict[str, Any]] | None = None,
) -> ArtifactInfo:
    root = resolve_artifacts_dir(artifacts_dir)
    session_dir = root / _safe_segment(session_id, "session")
    session_dir.mkdir(parents=True, exist_ok=True)
    safe_rev = _safe_segment(hypothesis_rev, "rev")
    out_path = session_dir / f"colab_{safe_rev}.py"

    neurox_check_source = _NEUROX_CHECK_PATH.read_text(encoding="utf-8")
    scientia_source = _SCIENTIA_PATH.read_text(encoding="utf-8")
    mat_disc_source = _MATERIALS_DISC_PATH.read_text(encoding="utf-8")
    topo_disc_source = _TOPOLOGY_DISC_PATH.read_text(encoding="utf-8")
    eng_guard_source = _ENG_GUARD_PATH.read_text(encoding="utf-8")
    inlined_modules_blocks: list[str] = []
    for mod_rec in session_modules or []:
        m_name = str(mod_rec.get("module_name") or "").strip()
        m_path = Path(str(mod_rec.get("path") or ""))
        if not m_name or not m_path.is_file():
            continue
        m_src = m_path.read_text(encoding="utf-8")
        inlined_modules_blocks.append(
            f'if "{m_name}" not in _sys.modules:\n'
            f'    _mod_{m_name} = _types.ModuleType("{m_name}")\n'
            f"    exec({m_src!r}, _mod_{m_name}.__dict__)\n"
            f'    _sys.modules["{m_name}"] = _mod_{m_name}\n'
        )
    modules_section = ("\n" + "\n".join(inlined_modules_blocks) + "\n") if inlined_modules_blocks else "\n"
    colab_content = (
        f'"""Self-contained Neurox Colab T4 verification script.\n'
        f"Session: {session_id}\n"
        f"Hypothesis Revision: {hypothesis_rev}\n"
        f"\n"
        f"In a Google Colab cell, install dependencies first:\n"
        f"    !pip install -q pint sympy scipy numpy matplotlib\n"
        f'"""\n\n'
        f"import sys as _sys\n"
        f"import types as _types\n\n"
        f"_SCIENTIA_SOURCE = {scientia_source!r}\n\n"
        f'if "scientia" not in _sys.modules:\n'
        f'    _sci_mod = _types.ModuleType("scientia")\n'
        f"    exec(_SCIENTIA_SOURCE, _sci_mod.__dict__)\n"
        f'    _sys.modules["scientia"] = _sci_mod\n\n'
        f"_MAT_DISC_SOURCE = {mat_disc_source!r}\n\n"
        f'if "materials_discovery" not in _sys.modules:\n'
        f'    _md_mod = _types.ModuleType("materials_discovery")\n'
        f"    exec(_MAT_DISC_SOURCE, _md_mod.__dict__)\n"
        f'    _sys.modules["materials_discovery"] = _md_mod\n\n'
        f"_TOPO_DISC_SOURCE = {topo_disc_source!r}\n\n"
        f'if "topology_discovery" not in _sys.modules:\n'
        f'    _td_mod = _types.ModuleType("topology_discovery")\n'
        f"    exec(_TOPO_DISC_SOURCE, _td_mod.__dict__)\n"
        f'    _sys.modules["topology_discovery"] = _td_mod\n\n'
        f"_ENG_GUARD_SOURCE = {eng_guard_source!r}\n\n"
        f'if "engineering_guardrails" not in _sys.modules:\n'
        f'    _eg_mod = _types.ModuleType("engineering_guardrails")\n'
        f"    exec(_ENG_GUARD_SOURCE, _eg_mod.__dict__)\n"
        f'    _sys.modules["engineering_guardrails"] = _eg_mod\n\n'
        f"_NEUROX_CHECK_SOURCE = {neurox_check_source!r}\n\n"
        f'if "neurox_check" not in _sys.modules:\n'
        f'    _nc_mod = _types.ModuleType("neurox_check")\n'
        f"    exec(_NEUROX_CHECK_SOURCE, _nc_mod.__dict__)\n"
        f'    _sys.modules["neurox_check"] = _nc_mod\n'
        f"{modules_section}"
        f"# --- Begin submitted Neurox verification script ---\n"
        f"{python_code.rstrip()}\n"
    )
    out_path.write_text(colab_content, encoding="utf-8")
    size_bytes = out_path.stat().st_size
    return ArtifactInfo(
        kind="colab_script",
        filename=out_path.name,
        path=str(out_path.resolve()),
        size_bytes=size_bytes,
        valid=True,
    )


def _extract_summary_list(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    raw = payload.get(key)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _extract_summary_dict(payload: dict[str, Any], key: str) -> dict[str, Any]:
    raw = payload.get(key)
    return raw if isinstance(raw, dict) else {}


def run_python_verifier(
    python_code: str,
    *,
    session_id: str,
    hypothesis_rev: str,
    timeout_sec: int = 30,
    export_colab_script: bool = False,
    artifacts_dir: Path | str | None = None,
    allowed_imports: set[str] | None = None,
    grounding_source_ids: list[str] | None = None,
    quantitative_targets: dict[str, Any] | None = None,
    require_offdesign_min: int = 0,
    session_modules: list[dict[str, Any]] | None = None,
) -> PythonVerificationResult:
    """Validate and execute a Python verification script inside a temporary sandbox."""
    start = time.perf_counter()
    code_sha256 = hashlib.sha256(python_code.encode("utf-8")).hexdigest()

    def _elapsed_ms() -> int:
        return int(round((time.perf_counter() - start) * 1000))

    effective_allowed = set(allowed_imports or set())
    for mod_rec in session_modules or []:
        m_name = str(mod_rec.get("module_name") or "").strip()
        if m_name:
            effective_allowed.add(m_name)

    violations, syntax_error = _validate_ast_security(
        python_code, allowed_imports=effective_allowed
    )
    if syntax_error is not None:
        return PythonVerificationResult(
            status=VerifierStatus.ERROR,
            passed=False,
            failures=[syntax_error],
            error=syntax_error,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
        )
    if violations:
        return PythonVerificationResult(
            status=VerifierStatus.SECURITY_VIOLATION,
            passed=False,
            failures=violations,
            error="Script rejected by sandbox AST security validator.",
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
        )

    colab_artifact: ArtifactInfo | None = None
    colab_script_path: str | None = None
    if export_colab_script:
        colab_artifact = _export_colab_handoff(
            python_code,
            session_id=session_id,
            hypothesis_rev=hypothesis_rev,
            artifacts_dir=artifacts_dir,
            session_modules=session_modules,
        )
        colab_script_path = colab_artifact.path

    artifacts: list[ArtifactInfo] = []
    grounding_path: Path | None = None
    standards_path: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="neurox_py_") as tmp:
            temp_dir = Path(tmp)
            shutil.copy2(_SCIENTIA_PATH, temp_dir / "scientia.py")
            shutil.copy2(_MATERIALS_DISC_PATH, temp_dir / "materials_discovery.py")
            shutil.copy2(_TOPOLOGY_DISC_PATH, temp_dir / "topology_discovery.py")
            shutil.copy2(_ENG_GUARD_PATH, temp_dir / "engineering_guardrails.py")
            shutil.copy2(_NEUROX_CHECK_PATH, temp_dir / "neurox_check.py")
            script_path = temp_dir / "script.py"
            script_path.write_text(python_code, encoding="utf-8")

            standards_path = temp_dir / "standards_db.json"
            export_standards_json(standards_path)
            os.chmod(standards_path, stat.S_IREAD)

            if grounding_source_ids is not None:
                grounding_path = temp_dir / "grounding_sources.json"
                normalized_ids = sorted(
                    {str(item).strip() for item in grounding_source_ids if str(item).strip()}
                    | set(all_standard_source_ids())
                    | {"NIST", "OFFLINE_MATERIALS"}
                )
                grounding_path.write_text(
                    json.dumps({"source_ids": normalized_ids}, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.chmod(grounding_path, stat.S_IREAD)

            mpl_config_dir = temp_dir / ".mplconfig"
            mpl_config_dir.mkdir(exist_ok=True)
            lib_dir = session_lib_dir(session_id, artifacts_dir=artifacts_dir)
            env = _build_sandbox_env(
                temp_dir,
                mpl_config_dir,
                grounding_path=grounding_path,
                standards_path=standards_path,
                lib_dir=lib_dir if lib_dir.is_dir() else None,
            )

            try:
                proc = subprocess.run(
                    [resolve_python_executable(), str(script_path)],
                    cwd=str(temp_dir),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                if colab_artifact is not None:
                    artifacts.append(colab_artifact)
                return PythonVerificationResult(
                    status=VerifierStatus.TIMEOUT,
                    passed=False,
                    stdout=_coerce_output(exc.stdout),
                    stderr=_coerce_output(exc.stderr),
                    failures=[f"Python verification timed out after {timeout_sec}s."],
                    artifacts=artifacts,
                    colab_script_path=colab_script_path,
                    code_sha256=code_sha256,
                    duration_ms=_elapsed_ms(),
                    error=f"Execution timed out after {timeout_sec}s.",
                )
            finally:
                for ro_path in (grounding_path, standards_path):
                    if ro_path is not None and ro_path.exists():
                        try:
                            os.chmod(ro_path, stat.S_IWRITE | stat.S_IREAD)
                        except OSError:
                            pass

            artifacts = collect_and_export_artifacts(
                temp_dir,
                session_id=session_id,
                hypothesis_rev=hypothesis_rev,
                artifacts_dir=artifacts_dir,
            )
    except Exception as exc:
        if colab_artifact is not None:
            artifacts.append(colab_artifact)
        return PythonVerificationResult(
            status=VerifierStatus.ERROR,
            passed=False,
            failures=[f"Sandbox execution error: {exc}"],
            artifacts=artifacts,
            colab_script_path=colab_script_path,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=str(exc),
        )

    if colab_artifact is not None:
        artifacts.append(colab_artifact)

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    found, payload, parse_error = _extract_result_payload(stdout)

    if parse_error is not None:
        return PythonVerificationResult(
            status=VerifierStatus.ERROR,
            passed=False,
            exit_code=proc.returncode,
            failures=[parse_error],
            stdout=stdout,
            stderr=stderr,
            artifacts=artifacts,
            colab_script_path=colab_script_path,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=parse_error,
        )

    if proc.returncode != 0:
        if found and payload is not None and payload.get("status") == "ASSERT_FAIL":
            metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
            failures = (
                [str(item) for item in payload.get("failures", [])]
                if isinstance(payload.get("failures"), list)
                else []
            )
            if not failures:
                failures.append(f"Assertion failed with exit code {proc.returncode}.")
            try:
                remove_lean_metrics_file(
                    session_id,
                    hypothesis_rev,
                    artifacts_dir=artifacts_dir,
                )
            except OSError:
                pass
            return PythonVerificationResult(
                status=VerifierStatus.FAIL,
                passed=False,
                exit_code=proc.returncode,
                metrics=metrics,
                failures=failures,
                provenance=_extract_summary_list(payload, "provenance"),
                conservation=_extract_summary_list(payload, "conservation"),
                monotonicity=_extract_summary_list(payload, "monotonicity"),
                eos_checks=_extract_summary_list(payload, "eos_checks"),
                robustness=_extract_summary_list(payload, "robustness"),
                tornado_sensitivities=_extract_summary_dict(payload, "tornado_sensitivities"),
                offdesign_checks=_extract_summary_list(payload, "offdesign_checks"),
                domain_checks=_extract_summary_list(payload, "domain_checks"),
                architecture=_extract_summary_dict(payload, "architecture"),
                fidelity=_extract_summary_dict(payload, "fidelity"),
                adversarial_checks=_extract_summary_list(payload, "adversarial_checks"),
                physical_bounds=_extract_summary_list(payload, "physical_bounds"),
                pareto_optimization=_extract_summary_list(payload, "pareto_optimization"),
                scientia_records=_extract_summary_list(payload, "scientia_records"),
                bom_checks=_extract_summary_list(payload, "bom_checks"),
                loss_budget_checks=_extract_summary_list(payload, "loss_budget_checks"),
                envelope_checks=_extract_summary_list(payload, "envelope_checks"),
                material_trl_records=_extract_summary_list(payload, "material_trl_records"),
                stdout=stdout,
                stderr=stderr,
                artifacts=artifacts,
                colab_script_path=colab_script_path,
                code_sha256=code_sha256,
                duration_ms=_elapsed_ms(),
                error=f"Script failed assertions (exit code {proc.returncode}).",
            )

        error_line = (
            stderr.strip().splitlines()[-1]
            if stderr.strip()
            else f"Process exited with non-zero status {proc.returncode}."
        )
        return PythonVerificationResult(
            status=VerifierStatus.ERROR,
            passed=False,
            exit_code=proc.returncode,
            failures=[error_line],
            stdout=stdout,
            stderr=stderr,
            artifacts=artifacts,
            colab_script_path=colab_script_path,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=error_line,
        )

    if not found or payload is None:
        msg = (
            "Script exited 0 without emitting a NEUROX_RESULT line. "
            "Call neurox_check.emit_result(passed, metrics, failures)."
        )
        return PythonVerificationResult(
            status=VerifierStatus.FAIL,
            passed=False,
            exit_code=proc.returncode,
            failures=[msg],
            stdout=stdout,
            stderr=stderr,
            artifacts=artifacts,
            colab_script_path=colab_script_path,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=msg,
        )

    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    failures = (
        [str(item) for item in payload.get("failures", [])]
        if isinstance(payload.get("failures"), list)
        else []
    )
    provenance = _extract_summary_list(payload, "provenance")
    conservation = _extract_summary_list(payload, "conservation")
    monotonicity = _extract_summary_list(payload, "monotonicity")
    eos_checks = _extract_summary_list(payload, "eos_checks")
    robustness = _extract_summary_list(payload, "robustness")
    tornado_sensitivities = _extract_summary_dict(payload, "tornado_sensitivities")
    offdesign_checks = _extract_summary_list(payload, "offdesign_checks")
    domain_checks = _extract_summary_list(payload, "domain_checks")
    architecture = _extract_summary_dict(payload, "architecture")
    fidelity = _extract_summary_dict(payload, "fidelity")
    adversarial_checks = _extract_summary_list(payload, "adversarial_checks")
    physical_bounds = _extract_summary_list(payload, "physical_bounds")
    pareto_optimization = _extract_summary_list(payload, "pareto_optimization")
    scientia_records = _extract_summary_list(payload, "scientia_records")
    bom_checks = _extract_summary_list(payload, "bom_checks")
    loss_budget_checks = _extract_summary_list(payload, "loss_budget_checks")
    envelope_checks = _extract_summary_list(payload, "envelope_checks")
    material_trl_records = _extract_summary_list(payload, "material_trl_records")
    reported_status = payload.get("status")
    reported_passed = bool(payload.get("passed"))

    target_violations, anomaly_flags = evaluate_quantitative_targets(
        metrics,
        quantitative_targets,
    )
    error_code: str | None = None
    if target_violations:
        failures.extend(target_violations)
        error_code = "SERVER_TARGET_VIOLATION"

    # Enforce off-design minimum count when configured via pareto_objective.
    if require_offdesign_min > 0:
        passed_cases = {
            str(entry.get("case_name") or "").strip()
            for entry in offdesign_checks
            if entry.get("passed") is True and str(entry.get("case_name") or "").strip()
        }
        if len(passed_cases) < require_offdesign_min:
            failures.append(
                f"OFFDESIGN_CHECKS_REQUIRED: passed {len(passed_cases)} distinct "
                f"off-design/fault case(s), but require_offdesign_min={require_offdesign_min}."
            )
            if error_code is None:
                error_code = "OFFDESIGN_CHECKS_REQUIRED"

    if error_code is None:
        for failure_msg in failures:
            for code_tag in (
                "STOICHIOMETRY_MASS_CONFLATION",
                "STOICHIOMETRY_MISMATCH",
                "BOM_SCHEMA_AMBIGUOUS",
                "BOM_MASS_LIMIT_EXCEEDED",
                "LOSS_BUDGET_INCOMPLETE",
                "LOSS_BUDGET_VIOLATION",
                "UNVERIFIED_SUBSYSTEM_ENVELOPE",
                "GRID_CONVERGENCE_FAILED",
                "CROSS_CHECK_CONSERVATION_FAILED",
                "CROSS_CHECK_DIVERGENCE",
                "ADVERSARIAL_CHALLENGE_FAILED",
            ):
                if code_tag in failure_msg:
                    error_code = code_tag
                    break
            if error_code is not None:
                break

    if (
        reported_status == "ASSERT_PASS"
        and reported_passed
        and len(failures) == 0
    ):
        lean_metrics_path_str: str | None = None
        lean_metric_names: list[str] = []
        try:
            metrics_path, lean_metric_names = generate_lean_metrics_file(
                metrics,
                session_id=session_id,
                hypothesis_rev=hypothesis_rev,
                code_sha256=code_sha256,
                artifacts_dir=artifacts_dir,
                fidelity=fidelity,
                adversarial_checks=adversarial_checks,
                pareto_optimization=pareto_optimization,
                robustness=robustness,
            )
            lean_metrics_path_str = str(metrics_path)
        except OSError:
            lean_metrics_path_str = None
            lean_metric_names = []

        return PythonVerificationResult(
            status=VerifierStatus.PASS,
            passed=True,
            exit_code=proc.returncode,
            metrics=metrics,
            failures=[],
            provenance=provenance,
            conservation=conservation,
            monotonicity=monotonicity,
            eos_checks=eos_checks,
            robustness=robustness,
            tornado_sensitivities=tornado_sensitivities,
            offdesign_checks=offdesign_checks,
            domain_checks=domain_checks,
            architecture=architecture,
            fidelity=fidelity,
            adversarial_checks=adversarial_checks,
            physical_bounds=physical_bounds,
            pareto_optimization=pareto_optimization,
            scientia_records=scientia_records,
            bom_checks=bom_checks,
            loss_budget_checks=loss_budget_checks,
            envelope_checks=envelope_checks,
            material_trl_records=material_trl_records,
            anomaly_flags=anomaly_flags,
            lean_metrics_path=lean_metrics_path_str,
            lean_metric_names=lean_metric_names,
            stdout=stdout,
            stderr=stderr,
            artifacts=artifacts,
            colab_script_path=colab_script_path,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
        )

    try:
        remove_lean_metrics_file(
            session_id,
            hypothesis_rev,
            artifacts_dir=artifacts_dir,
        )
    except OSError:
        pass

    if not failures:
        failures.append("Verification script emitted ASSERT_FAIL.")
    return PythonVerificationResult(
        status=VerifierStatus.FAIL,
        passed=False,
        exit_code=proc.returncode,
        metrics=metrics,
        failures=failures,
        provenance=provenance,
        conservation=conservation,
        monotonicity=monotonicity,
        eos_checks=eos_checks,
        robustness=robustness,
        tornado_sensitivities=tornado_sensitivities,
        offdesign_checks=offdesign_checks,
        domain_checks=domain_checks,
        architecture=architecture,
        fidelity=fidelity,
        adversarial_checks=adversarial_checks,
        physical_bounds=physical_bounds,
        scientia_records=scientia_records,
        bom_checks=bom_checks,
        loss_budget_checks=loss_budget_checks,
        envelope_checks=envelope_checks,
        material_trl_records=material_trl_records,
        anomaly_flags=anomaly_flags,
        error_code=error_code,
        stdout=stdout,
        stderr=stderr,
        artifacts=artifacts,
        colab_script_path=colab_script_path,
        code_sha256=code_sha256,
        duration_ms=_elapsed_ms(),
        error=failures[0],
    )
