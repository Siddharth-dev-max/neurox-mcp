"""Local Lean 4 formal verifier with anti-cheat scanning and graceful degradation."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from neurox_mcp.models import LeanDiagnostic, LeanVerificationResult, VerifierStatus
from neurox_mcp.verifiers.lean_metrics import load_lean_metrics_block

_CHEAT_TOKEN_RE = re.compile(r"\b(?:sorry|admit|axiom)\b")
_THEOREM_RE = re.compile(r"\btheorem\b")
_METRICS_REF_RE = re.compile(r"\bNeuroxMetrics\.[A-Za-z_][A-Za-z0-9_']*")
_DIAGNOSTIC_RE = re.compile(
    r"^.+?:(\d+):(\d+):\s*(error|warning|info)(?:\([^)]*\))?:\s*(.*)$"
)
_USES_SORRY_RE = re.compile(r"declaration\s+uses\s+['\"]?sorry['\"]?", re.IGNORECASE)

LEAN_INSTALL_HINT = (
    "Lean 4 (elan / lean / lake) is not installed on PATH. Install via elan:\n"
    "Windows (PowerShell):\n"
    "  Invoke-WebRequest -Uri https://raw.githubusercontent.com/leanprover/elan/master/elan-init.ps1 "
    "-OutFile elan-init.ps1; .\\elan-init.ps1\n"
    "POSIX (Linux / macOS):\n"
    "  curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh"
)


def default_workspace_dir() -> Path:
    """Return the repository's ``lean_workspace`` directory."""
    return Path(__file__).resolve().parents[3] / "lean_workspace"


def _strip_lean_comments_and_strings(lean_code: str) -> str:
    """Strip Lean line comments, nested block comments, and string/char literals."""
    out: list[str] = []
    n = len(lean_code)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = lean_code[i]
        nxt = lean_code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                out.append(" ")
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
            elif ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue

        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        # Handle simple Lean char literals ('x' or '\n') without misreading identifier primes (x').
        if ch == "'" and i + 2 < n:
            if nxt == "\\" and i + 3 < n and lean_code[i + 3] == "'":
                out.append(" ")
                i += 4
                continue
            if nxt != "'" and nxt != "\\" and lean_code[i + 2] == "'":
                out.append(" ")
                i += 3
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def scan_lean_cheats(lean_code: str) -> list[str]:
    """Return forbidden cheat tokens (``sorry``, ``admit``, ``axiom``) outside comments/strings."""
    cleaned = _strip_lean_comments_and_strings(lean_code)
    seen: set[str] = set()
    found: list[str] = []
    for match in _CHEAT_TOKEN_RE.finditer(cleaned):
        token = match.group(0)
        if token not in seen:
            seen.add(token)
            found.append(token)
    return found


def check_lean_availability(workspace_dir: Path | str | None = None) -> dict[str, Any]:
    """Check whether ``lean`` and ``lake`` binaries and ``lean_workspace`` are available."""
    lean_path = shutil.which("lean")
    lake_path = shutil.which("lake")
    ws = Path(workspace_dir) if workspace_dir is not None else default_workspace_dir()
    available = bool(lean_path and lake_path)
    return {
        "available": available,
        "lean_path": lean_path,
        "lake_path": lake_path,
        "workspace_dir": str(ws),
        "workspace_exists": ws.is_dir(),
        "install_hint": None if available else LEAN_INSTALL_HINT,
    }


def _references_neurox_metrics(lean_code: str) -> bool:
    """Return True if user Lean code references at least one ``NeuroxMetrics.*`` identifier."""
    cleaned = _strip_lean_comments_and_strings(lean_code)
    return _METRICS_REF_RE.search(cleaned) is not None


def _count_theorems(lean_code: str) -> int:
    cleaned = _strip_lean_comments_and_strings(lean_code)
    return len(_THEOREM_RE.findall(cleaned))


def _parse_diagnostics(
    output: str,
    *,
    line_offset: int = 0,
) -> list[LeanDiagnostic]:
    diagnostics: list[LeanDiagnostic] = []
    for line in output.splitlines():
        match = _DIAGNOSTIC_RE.match(line.strip())
        if not match:
            continue
        raw_line = int(match.group(1))
        adjusted_line = (
            raw_line - line_offset if line_offset > 0 and raw_line > line_offset else raw_line
        )
        diagnostics.append(
            LeanDiagnostic(
                severity=match.group(3),
                line=adjusted_line,
                column=int(match.group(2)),
                message=match.group(4).strip(),
            )
        )
    return diagnostics


def _coerce_output(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def verify_lean(
    lean_code: str,
    *,
    timeout_sec: int = 60,
    workspace_dir: Path | str | None = None,
    strict: bool = False,
    session_id: str | None = None,
    hypothesis_rev: str | None = None,
    artifacts_dir: Path | str | None = None,
) -> LeanVerificationResult:
    """Scan Lean 4 code for cheats and verify it via ``lake env lean`` when available."""
    start = time.perf_counter()
    code_sha256 = hashlib.sha256(lean_code.encode("utf-8")).hexdigest()
    theorem_count = _count_theorems(lean_code)

    def _elapsed_ms() -> int:
        return int(round((time.perf_counter() - start) * 1000))

    # Always scan for cheats BEFORE checking whether Lean is installed.
    cheat_tokens = scan_lean_cheats(lean_code)
    if cheat_tokens:
        return LeanVerificationResult(
            status=VerifierStatus.CHEAT_DETECTED,
            passed=False,
            cheat_tokens=cheat_tokens,
            error=f"Forbidden Lean cheat tokens detected: {', '.join(cheat_tokens)}.",
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
        )

    availability = check_lean_availability(workspace_dir)
    if not availability["available"]:
        return LeanVerificationResult(
            status=VerifierStatus.LEAN_NOT_INSTALLED,
            passed=False,
            install_hint=LEAN_INSTALL_HINT,
            error="Lean 4 toolchain ('lean' and/or 'lake') is not installed on PATH.",
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
        )

    metrics_block: str | None = None
    metrics_names: list[str] = []
    metrics_bound: bool | None = None
    source_to_compile = lean_code
    prepended_lines = 0

    if session_id and hypothesis_rev:
        metrics_block, _metrics_path, metrics_names = load_lean_metrics_block(
            session_id,
            hypothesis_rev,
            artifacts_dir=artifacts_dir,
        )
        if metrics_block is not None:
            metrics_bound = _references_neurox_metrics(lean_code)
            if strict and not metrics_bound:
                preview = ", ".join(metrics_names[:12]) if metrics_names else "(no numeric metrics)"
                if len(metrics_names) > 12:
                    preview += f", ... (+{len(metrics_names) - 12} more)"
                return LeanVerificationResult(
                    status=VerifierStatus.FAIL,
                    passed=False,
                    error_code="UNBOUND_LEAN_METRICS",
                    metrics_bound=False,
                    error=(
                        "UNBOUND_LEAN_METRICS: strict mode requires referencing at least one "
                        "NeuroxMetrics.* identifier generated from the verified Python run. "
                        f"Available constants: {preview}"
                    ),
                    code_sha256=code_sha256,
                    duration_ms=_elapsed_ms(),
                )
            prefix = metrics_block.rstrip() + "\n\n"
            prepended_lines = prefix.count("\n")
            source_to_compile = prefix + lean_code

    ws = Path(availability["workspace_dir"])
    tmp_dir = ws / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"{uuid.uuid4().hex}.lean"
    lake_cmd = str(availability["lake_path"])

    try:
        tmp_file.write_text(source_to_compile, encoding="utf-8")
        try:
            proc = subprocess.run(
                [lake_cmd, "env", "lean", str(tmp_file)],
                cwd=str(ws),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = _coerce_output(exc.stdout)
            stderr = _coerce_output(exc.stderr)
            diagnostics = _parse_diagnostics(
                f"{stdout}\n{stderr}", line_offset=prepended_lines
            )
            return LeanVerificationResult(
                status=VerifierStatus.TIMEOUT,
                passed=False,
                metrics_bound=metrics_bound,
                diagnostics=diagnostics,
                stdout=stdout,
                stderr=stderr,
                code_sha256=code_sha256,
                duration_ms=_elapsed_ms(),
                error=f"Lean verification timed out after {timeout_sec}s.",
            )
    except OSError as exc:
        return LeanVerificationResult(
            status=VerifierStatus.ERROR,
            passed=False,
            metrics_bound=metrics_bound,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=f"Failed to run Lean verifier: {exc}",
        )
    finally:
        tmp_file.unlink(missing_ok=True)

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    combined = f"{stdout}\n{stderr}"
    diagnostics = _parse_diagnostics(combined, line_offset=prepended_lines)

    if _USES_SORRY_RE.search(combined) or any(
        _USES_SORRY_RE.search(diag.message) for diag in diagnostics
    ):
        return LeanVerificationResult(
            status=VerifierStatus.CHEAT_DETECTED,
            passed=False,
            exit_code=proc.returncode,
            metrics_bound=metrics_bound,
            cheat_tokens=["sorry"],
            diagnostics=diagnostics,
            stdout=stdout,
            stderr=stderr,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error="Lean reported warning: declaration uses 'sorry'.",
        )

    if proc.returncode != 0:
        first_error = next(
            (diag.message for diag in diagnostics if diag.severity == "error"),
            f"Lean exited with status {proc.returncode}.",
        )
        return LeanVerificationResult(
            status=VerifierStatus.FAIL,
            passed=False,
            exit_code=proc.returncode,
            metrics_bound=metrics_bound,
            diagnostics=diagnostics,
            stdout=stdout,
            stderr=stderr,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=first_error,
        )

    if strict and any(diag.severity == "warning" for diag in diagnostics):
        first_warning = next(
            diag.message for diag in diagnostics if diag.severity == "warning"
        )
        return LeanVerificationResult(
            status=VerifierStatus.FAIL,
            passed=False,
            exit_code=proc.returncode,
            metrics_bound=metrics_bound,
            diagnostics=diagnostics,
            stdout=stdout,
            stderr=stderr,
            code_sha256=code_sha256,
            duration_ms=_elapsed_ms(),
            error=f"Strict mode rejected Lean warning: {first_warning}",
        )

    return LeanVerificationResult(
        status=VerifierStatus.PASS,
        passed=True,
        exit_code=proc.returncode,
        metrics_bound=metrics_bound,
        theorem_count=theorem_count,
        diagnostics=diagnostics,
        stdout=stdout,
        stderr=stderr,
        code_sha256=code_sha256,
        duration_ms=_elapsed_ms(),
    )
