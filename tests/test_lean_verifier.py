"""Unit tests for the Lean 4 verifier, anti-cheat scanner, and graceful fallback."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from neurox_mcp.models import VerifierStatus
from neurox_mcp.verifiers.lean_verifier import (
    LEAN_INSTALL_HINT,
    check_lean_availability,
    scan_lean_cheats,
    verify_lean,
)


def test_scan_lean_cheats_detects_tokens() -> None:
    code = """
axiom my_postulate : True
theorem t1 : 1 = 1 := by
  sorry
theorem t2 : 2 = 2 := by
  admit
"""
    assert scan_lean_cheats(code) == ["axiom", "sorry", "admit"]


def test_scan_lean_cheats_ignores_comments_and_strings() -> None:
    code = r'''
-- sorry admit axiom in line comment
/- outer block comment with sorry
   /- nested block comment with admit and axiom -/
   still in outer comment: sorry
-/
def doc : String := "this proof avoids sorry, admit, and \"axiom\""
def ch : Char := '"'
def x' : Nat := 1
theorem simple : 1 + 1 = 2 := rfl
'''
    assert scan_lean_cheats(code) == []


def test_cheat_detected_before_lean_binary_check() -> None:
    with patch("neurox_mcp.verifiers.lean_verifier.shutil.which", return_value=None):
        res = verify_lean("theorem broken : False := by sorry\n")
    assert res.status == VerifierStatus.CHEAT_DETECTED
    assert res.passed is False
    assert res.cheat_tokens == ["sorry"]
    assert res.install_hint is None
    assert len(res.code_sha256) == 64


def test_graceful_lean_not_installed() -> None:
    with patch("neurox_mcp.verifiers.lean_verifier.shutil.which", return_value=None):
        avail = check_lean_availability()
        assert avail["available"] is False
        assert avail["install_hint"] == LEAN_INSTALL_HINT

        res = verify_lean("theorem ok : 1 + 1 = 2 := rfl\n")
    assert res.status == VerifierStatus.LEAN_NOT_INSTALLED
    assert res.passed is False
    assert res.install_hint is not None
    assert "elan-init.ps1" in res.install_hint
    assert "elan-init.sh" in res.install_hint


def _mock_which(name: str) -> str | None:
    if name == "lean":
        return "/fake/bin/lean"
    if name == "lake":
        return "/fake/bin/lake"
    return None


def test_mocked_lake_env_lean_pass_and_cleanup(tmp_path: Path) -> None:
    captured_cmd: list[str] = []

    def fake_run(cmd: list[str], **kwargs):
        captured_cmd.extend(cmd)
        assert Path(cmd[3]).is_file()
        assert Path(kwargs["cwd"]) == tmp_path
        assert kwargs.get("stdin") is subprocess.DEVNULL
        assert kwargs.get("capture_output") is True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch("neurox_mcp.verifiers.lean_verifier.shutil.which", side_effect=_mock_which),
        patch("neurox_mcp.verifiers.lean_verifier.subprocess.run", side_effect=fake_run),
    ):
        res = verify_lean("theorem ok : 2 + 2 = 4 := rfl\n", workspace_dir=tmp_path)

    assert res.status == VerifierStatus.PASS
    assert res.passed is True
    assert res.exit_code == 0
    assert captured_cmd[:3] == ["/fake/bin/lake", "env", "lean"]
    # Temp file must be cleaned up after execution.
    assert list((tmp_path / ".tmp").glob("*.lean")) == []


def test_mocked_lean_error_diagnostics_parsing(tmp_path: Path) -> None:
    stderr = (
        rf"{tmp_path}\.tmp\test.lean:3:12: error: type mismatch" + "\n"
        rf"{tmp_path}\.tmp\test.lean:5:0: warning: unused variable 'h'" + "\n"
    )

    def fake_run(cmd: list[str], **kwargs):
        assert kwargs.get("stdin") is subprocess.DEVNULL
        assert kwargs.get("capture_output") is True
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr)

    with (
        patch("neurox_mcp.verifiers.lean_verifier.shutil.which", side_effect=_mock_which),
        patch("neurox_mcp.verifiers.lean_verifier.subprocess.run", side_effect=fake_run),
    ):
        res = verify_lean("theorem bad : 1 = 2 := rfl\n", workspace_dir=tmp_path)

    assert res.status == VerifierStatus.FAIL
    assert res.passed is False
    assert res.exit_code == 1
    assert len(res.diagnostics) == 2
    assert res.diagnostics[0].severity == "error"
    assert res.diagnostics[0].line == 3
    assert res.diagnostics[0].column == 12
    assert res.diagnostics[0].message == "type mismatch"
    assert res.diagnostics[1].severity == "warning"
    assert res.diagnostics[1].line == 5


def test_mocked_lean_timeout(tmp_path: Path) -> None:
    def fake_run(cmd: list[str], **kwargs):
        assert kwargs.get("stdin") is subprocess.DEVNULL
        assert kwargs.get("capture_output") is True
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=2, output=b"partial", stderr=b"")

    with (
        patch("neurox_mcp.verifiers.lean_verifier.shutil.which", side_effect=_mock_which),
        patch("neurox_mcp.verifiers.lean_verifier.subprocess.run", side_effect=fake_run),
    ):
        res = verify_lean(
            "theorem slow : True := trivial\n",
            timeout_sec=2,
            workspace_dir=tmp_path,
        )

    assert res.status == VerifierStatus.TIMEOUT
    assert res.passed is False
    assert res.stdout == "partial"
    assert res.error is not None and "timed out" in res.error.lower()
    assert list((tmp_path / ".tmp").glob("*.lean")) == []


def test_mocked_lean_rejects_declaration_uses_sorry_warning(tmp_path: Path) -> None:
    stderr = rf"{tmp_path}\.tmp\sneaky.lean:2:8: warning: declaration uses 'sorry'" + "\n"

    def fake_run(cmd: list[str], **kwargs):
        assert kwargs.get("stdin") is subprocess.DEVNULL
        assert kwargs.get("capture_output") is True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)

    with (
        patch("neurox_mcp.verifiers.lean_verifier.shutil.which", side_effect=_mock_which),
        patch("neurox_mcp.verifiers.lean_verifier.subprocess.run", side_effect=fake_run),
    ):
        res = verify_lean("theorem sneaky : True := by trivial\n", workspace_dir=tmp_path)

    assert res.status == VerifierStatus.CHEAT_DETECTED
    assert res.passed is False
    assert res.cheat_tokens == ["sorry"]
    assert len(res.diagnostics) == 1
    assert res.diagnostics[0].severity == "warning"
