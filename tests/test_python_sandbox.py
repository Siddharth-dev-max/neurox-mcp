"""Unit tests for the isolated Python physics sandbox and visual artifact export."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from neurox_mcp.models import VerifierStatus
from neurox_mcp.verifiers import python_sandbox
from neurox_mcp.verifiers.python_sandbox import (
    resolve_python_executable,
    run_python_verifier,
)
from neurox_mcp.verifiers.visual_export import (
    collect_and_export_artifacts,
    validate_png,
    validate_svg,
)


def test_passing_pint_sympy_scipy_script(tmp_path: Path) -> None:
    code = """
import numpy as np
import scipy.constants as const
import sympy as sp
from neurox_check import check_bound, check_dimensional_consistency, emit_result, ureg

# Symbolic derivative check
x = sp.Symbol("x")
assert sp.diff(x**3, x) == 3 * x**2

# Dimensional check: f_T = v_sat / (2 * pi * L_g)
dim_ok = check_dimensional_consistency("1 / s", "(cm / s) / cm")

# Quantitative bound check with Pint unit conversion
v_sat = 1.0e7 * ureg("cm / s")
l_g = 100.0 * ureg("nm")
f_t = v_sat / (2 * np.pi * l_g)
ft_ok = check_bound("f_T", f_t, min_val=100.0, max_val=250.0, unit="GHz")

# Thermal voltage at 300 K via scipy.constants
vt_v = const.k * 300.0 / const.e
vt_ok = check_bound("V_T_300K", vt_v * ureg("V"), min_val=25.0, max_val=26.5, unit="mV")

emit_result(dim_ok and ft_ok and vt_ok, metrics={"vt_mv": round(vt_v * 1e3, 4)})
"""
    res = run_python_verifier(
        code,
        session_id="sess_pass",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.PASS
    assert res.passed is True
    assert res.exit_code == 0
    assert res.failures == []
    assert "ASSERT_PASS" in res.stdout
    assert "f_T" in res.metrics
    assert res.metrics["f_T"]["unit"] == "gigahertz"
    assert res.metrics["vt_mv"] > 25.0
    assert len(res.code_sha256) == 64
    assert res.duration_ms >= 0


def test_failing_check_bound(tmp_path: Path) -> None:
    code = """
from neurox_check import check_bound, emit_result, ureg

f_t = 45.0 * ureg("GHz")
ok = check_bound("f_T", f_t, min_val=100.0, unit="GHz")
emit_result(ok)
"""
    res = run_python_verifier(
        code,
        session_id="sess_fail_bound",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.FAIL
    assert res.passed is False
    assert res.exit_code == 0
    assert "ASSERT_FAIL" in res.stdout
    assert any("f_T" in f and "min 100.0" in f for f in res.failures)


def test_dimensional_mismatch(tmp_path: Path) -> None:
    code = """
from neurox_check import check_dimensional_consistency, emit_result

ok = check_dimensional_consistency("kg * m / s**2", "kg * m / s")
emit_result(ok)
"""
    res = run_python_verifier(
        code,
        session_id="sess_dim_fail",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.FAIL
    assert res.passed is False
    assert any("Dimensional mismatch" in f for f in res.failures)


def test_missing_emit_result_fails_explicitly(tmp_path: Path) -> None:
    code = "x = 2 + 2\nprint('hello', x)\n"
    res = run_python_verifier(
        code,
        session_id="sess_missing_emit",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.FAIL
    assert res.passed is False
    assert res.exit_code == 0
    assert any("emit_result" in f for f in res.failures)


def test_timeout_handling(tmp_path: Path) -> None:
    code = """
import time
time.sleep(5)
"""
    res = run_python_verifier(
        code,
        session_id="sess_timeout",
        hypothesis_rev="rev_1",
        timeout_sec=1,
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.TIMEOUT
    assert res.passed is False
    assert any("timed out" in f.lower() for f in res.failures)


def test_blocked_imports_security_violation(tmp_path: Path) -> None:
    for snippet in (
        "import subprocess\nsubprocess.run(['echo', 'hi'])\n",
        "import os\nprint(os.getcwd())\n",
        "from os import system\nsystem('echo hi')\n",
        "x = eval('1 + 1')\n",
        "__import__('os')\n",
    ):
        res = run_python_verifier(
            snippet,
            session_id="sess_sec",
            hypothesis_rev="rev_1",
            artifacts_dir=tmp_path,
        )
        assert res.status == VerifierStatus.SECURITY_VIOLATION, snippet
        assert res.passed is False
        assert len(res.failures) >= 1


def test_allowed_imports_override(tmp_path: Path) -> None:
    code = """
import os
from neurox_check import emit_result
emit_result(True, metrics={"has_cwd": bool(os.getcwd())})
"""
    res = run_python_verifier(
        code,
        session_id="sess_allow",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
        allowed_imports={"os"},
    )
    assert res.status == VerifierStatus.PASS
    assert res.passed is True
    assert res.metrics["has_cwd"] is True


def test_svg_and_png_capture_and_validation(tmp_path: Path) -> None:
    code = """
import matplotlib.pyplot as plt
import numpy as np
from neurox_check import check_bound, emit_result

x = np.linspace(0, 1, 20)
fig, ax = plt.subplots(figsize=(4, 3))
ax.plot(x, x**2)
ax.set_title("Test Curve")
fig.savefig("curve.svg")
fig.savefig("curve.png", dpi=80)
plt.close(fig)

ok = check_bound("peak", float((x**2).max()), min_val=0.9, max_val=1.1)
emit_result(ok)
"""
    res = run_python_verifier(
        code,
        session_id="sess_plots",
        hypothesis_rev="rev_2",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.PASS
    assert res.passed is True
    by_kind = {art.kind: art for art in res.artifacts}
    assert "svg" in by_kind
    assert "png" in by_kind

    svg_art = by_kind["svg"]
    assert svg_art.valid is True
    assert Path(svg_art.path).is_file()
    assert svg_art.size_bytes > 0
    assert Path(svg_art.path).parent == (tmp_path / "sess_plots" / "rev_2").resolve()

    png_art = by_kind["png"]
    assert png_art.valid is True
    assert Path(png_art.path).is_file()
    assert png_art.width is not None and png_art.width > 0
    assert png_art.height is not None and png_art.height > 0


def test_svg_script_rejection_and_invalid_png(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    out_dir = tmp_path / "exports"
    staging.mkdir()

    bad_svg = staging / "evil.svg"
    bad_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
        encoding="utf-8",
    )
    svg_info = validate_svg(bad_svg)
    assert svg_info.valid is False
    assert svg_info.error is not None and "script" in svg_info.error.lower()

    bad_png = staging / "corrupt.png"
    bad_png.write_bytes(b"NOT_A_PNG_FILE")
    png_info = validate_png(bad_png)
    assert png_info.valid is False

    good_svg = staging / "clean.svg"
    good_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"><circle cx="40" cy="40" r="10"/></svg>',
        encoding="utf-8",
    )

    exported = collect_and_export_artifacts(
        staging,
        session_id="sess_val",
        hypothesis_rev="rev_1",
        artifacts_dir=out_dir,
    )
    assert len(exported) == 3
    valid_names = [a.filename for a in exported if a.valid]
    assert valid_names == ["clean.svg"]
    assert not (out_dir / "sess_val" / "rev_1" / "evil.svg").exists()
    assert not (out_dir / "sess_val" / "rev_1" / "corrupt.png").exists()
    assert (out_dir / "sess_val" / "rev_1" / "clean.svg").is_file()


def test_colab_script_export_is_self_contained(tmp_path: Path) -> None:
    code = """
from neurox_check import check_bound, emit_result, ureg
ok = check_bound("speed", 3.0 * ureg("m / s"), min_val=2.0, max_val=4.0, unit="m / s")
emit_result(ok)
"""
    res = run_python_verifier(
        code,
        session_id="sess_colab",
        hypothesis_rev="rev_3",
        export_colab_script=True,
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.PASS
    assert res.colab_script_path is not None
    colab_path = Path(res.colab_script_path)
    assert colab_path == (tmp_path / "sess_colab" / "colab_rev_3.py").resolve()
    assert colab_path.is_file()
    assert any(a.kind == "colab_script" and a.path == res.colab_script_path for a in res.artifacts)

    content = colab_path.read_text(encoding="utf-8")
    assert "pip install" in content
    ast.parse(content)  # Must be syntactically valid standalone Python.

    # Run the exported script in an empty directory without neurox_mcp on PYTHONPATH.
    run_dir = tmp_path / "isolated_run"
    run_dir.mkdir()
    proc = subprocess.run(
        [sys.executable, str(colab_path)],
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0
    assert "ASSERT_PASS" in proc.stdout
    assert "NEUROX_RESULT:" in proc.stdout


@pytest.mark.parametrize("exe_name", ["python.exe", "python3.11"])
def test_resolve_python_executable_prefers_python_sys_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exe_name: str
) -> None:
    exe = tmp_path / exe_name
    exe.write_bytes(b"")
    exe.chmod(0o755)
    monkeypatch.setattr(python_sandbox.sys, "executable", str(exe))

    assert resolve_python_executable() == str(exe)


def test_resolve_python_executable_from_prefix_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = tmp_path / "Scripts" / "neurox-mcp.exe"
    scripts_python = tmp_path / "Scripts" / "python.exe"
    root_python = tmp_path / "python.exe"
    root_python.write_bytes(b"")

    monkeypatch.setattr(
        python_sandbox,
        "os",
        types.SimpleNamespace(name="nt", X_OK=os.X_OK, access=os.access),
    )
    monkeypatch.setattr(python_sandbox.sys, "executable", str(wrapper))
    monkeypatch.setattr(python_sandbox.sys, "prefix", str(tmp_path))

    # Falls back to <prefix>/python.exe when Scripts/python.exe is absent.
    assert resolve_python_executable() == str(root_python)

    # Prefers <prefix>/Scripts/python.exe when present.
    scripts_python.parent.mkdir(parents=True, exist_ok=True)
    scripts_python.write_bytes(b"")
    assert resolve_python_executable() == str(scripts_python)


def test_resolve_python_executable_from_prefix_posix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = tmp_path / "bin" / "neurox-mcp"
    bin_python = tmp_path / "bin" / "python"
    bin_python3 = tmp_path / "bin" / "python3"
    bin_python.parent.mkdir(parents=True, exist_ok=True)
    bin_python.write_bytes(b"")
    bin_python3.write_bytes(b"")

    executable_paths: set[Path] = {bin_python, bin_python3}
    monkeypatch.setattr(
        python_sandbox,
        "os",
        types.SimpleNamespace(
            name="posix",
            X_OK=os.X_OK,
            access=lambda path, mode: Path(path) in executable_paths,
        ),
    )
    monkeypatch.setattr(python_sandbox.sys, "executable", str(wrapper))
    monkeypatch.setattr(python_sandbox.sys, "prefix", str(tmp_path))

    assert resolve_python_executable() == str(bin_python)

    # Skips non-executable bin/python and falls through to bin/python3.
    executable_paths.discard(bin_python)
    assert resolve_python_executable() == str(bin_python3)


def test_resolve_python_executable_falls_back_to_which(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        python_sandbox.sys, "executable", str(tmp_path / "neurox-mcp.exe")
    )
    monkeypatch.setattr(
        python_sandbox.sys, "prefix", str(tmp_path / "empty_prefix")
    )

    calls: list[str] = []

    def _which_both(name: str) -> str | None:
        calls.append(name)
        return {"python3": "/usr/bin/python3", "python": "/usr/bin/python"}.get(name)

    monkeypatch.setattr(python_sandbox.shutil, "which", _which_both)
    assert resolve_python_executable() == "/usr/bin/python3"
    assert calls == ["python3"]

    calls.clear()

    def _which_python_only(name: str) -> str | None:
        calls.append(name)
        return "/usr/bin/python" if name == "python" else None

    monkeypatch.setattr(python_sandbox.shutil, "which", _which_python_only)
    assert resolve_python_executable() == "/usr/bin/python"
    assert calls == ["python3", "python"]


def test_resolve_python_executable_missing_raises_and_verifier_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = str(tmp_path / "neurox-mcp.exe")
    fake_prefix = str(tmp_path / "empty_prefix")
    monkeypatch.setattr(python_sandbox.sys, "executable", fake_exe)
    monkeypatch.setattr(python_sandbox.sys, "prefix", fake_prefix)
    monkeypatch.setattr(python_sandbox.shutil, "which", lambda _name: None)

    with pytest.raises(FileNotFoundError) as exc_info:
        resolve_python_executable()
    assert fake_exe in str(exc_info.value)
    assert fake_prefix in str(exc_info.value)

    res = run_python_verifier(
        "from neurox_check import emit_result\nemit_result(True)\n",
        session_id="sess_no_python",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.ERROR
    assert res.passed is False
    assert res.error is not None
    assert fake_exe in res.error
    assert fake_prefix in res.error


def test_run_python_verifier_uses_resolved_exe_and_devnull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=(
                'NEUROX_RESULT: {"status": "ASSERT_PASS", "passed": true, '
                '"metrics": {}, "failures": []}\n'
            ),
            stderr="",
        )

    monkeypatch.setattr(
        python_sandbox, "resolve_python_executable", lambda: "/resolved/python3"
    )
    monkeypatch.setattr(python_sandbox.subprocess, "run", _fake_run)

    res = run_python_verifier(
        "from neurox_check import emit_result\nemit_result(True)\n",
        session_id="sess_mock_run",
        hypothesis_rev="rev_1",
        artifacts_dir=tmp_path,
    )
    assert res.status == VerifierStatus.PASS
    assert res.passed is True
    assert captured["cmd"][0] == "/resolved/python3"  # type: ignore[index]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs.get("stdin") is subprocess.DEVNULL
    assert kwargs.get("capture_output") is True
