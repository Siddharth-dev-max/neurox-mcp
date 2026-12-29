#!/usr/bin/env bash
set -euo pipefail

# One-command installer for Neurox MCP (v1.0.0) on Linux & macOS.

CORE_ONLY=0
WITH_DEV=0
SKIP_VERIFY=0
SKIP_GLOBAL_SKILLS=0

for arg in "$@"; do
  case "$arg" in
    --core-only)          CORE_ONLY=1 ;;
    --with-dev)           WITH_DEV=1 ;;
    --skip-verify)        SKIP_VERIFY=1 ;;
    --skip-global-skills) SKIP_GLOBAL_SKILLS=1 ;;
    -h|--help)
      cat <<'USAGE'
Usage: ./install.sh [--core-only] [--with-dev] [--skip-verify] [--skip-global-skills]

Options:
  --core-only           Install only the lightweight core stack (skip optional [science] solvers)
  --with-dev            Also install pytest / pytest-asyncio dev dependencies
  --skip-verify         Skip the post-install Python import check
  --skip-global-skills  Skip installing /neurox-* skills into ~/.gemini/config/skills/
USAGE
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)" >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

echo ""
echo "=== Neurox MCP v1.0.0 Installer (Linux / macOS) ==="

# 1. Ensure uv is installed
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] 'uv' not found. Installing Astral uv..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "Error: Neither curl nor wget is installed. Please install uv from https://docs.astral.sh/uv/" >&2
    exit 1
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv was installed, but is not on PATH yet. Restart your shell and re-run ./install.sh." >&2
    exit 1
  fi
else
  echo "[1/4] Found uv: $(command -v uv)"
fi

# 2. Build local .venv from uv.lock
SYNC_ARGS=(sync)
if [ "$CORE_ONLY" -eq 0 ]; then
  SYNC_ARGS+=(--extra science)
fi
if [ "$WITH_DEV" -eq 1 ]; then
  SYNC_ARGS+=(--extra dev)
fi

echo "[2/4] Creating local .venv via: uv ${SYNC_ARGS[*]}"
uv "${SYNC_ARGS[@]}"

VENV_PYTHON="$REPO_ROOT/.venv/bin/python"
VENV_EXE="$REPO_ROOT/.venv/bin/neurox-mcp"
if [ ! -x "$VENV_EXE" ]; then
  echo "Error: Expected executable not found at $VENV_EXE" >&2
  exit 1
fi

# 3. Quick verification & Lean 4 check
if [ "$SKIP_VERIFY" -eq 0 ]; then
  echo "[3/4] Verifying neurox-mcp installation..."
  VER="$("$VENV_PYTHON" -c "import neurox_mcp; print(neurox_mcp.__version__)")"
  echo "      neurox-mcp v${VER} installed cleanly."
else
  echo "[3/4] Skipped import verification (--skip-verify)."
fi

export PATH="$HOME/.elan/bin:$PATH"
if ! command -v lean >/dev/null 2>&1; then
  echo ""
  echo "Optional: Lean 4 (elan) was not detected on PATH."
  echo "  Low and Medium presets work immediately. For High / Extra High / Max / Ultra / Scientia formal proofs, install elan:"
  echo "  curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh"
else
  echo "      Lean 4 detected: $(command -v lean)"
fi

# 4. Install /neurox-* slash-command skills globally for Antigravity
WORKFLOW_DIR="$REPO_ROOT/.agent/workflows"
if [ "$SKIP_GLOBAL_SKILLS" -eq 0 ] && [ -d "$WORKFLOW_DIR" ]; then
  SKILLS_DIR="$HOME/.gemini/config/skills"
  echo "[4/4] Installing /neurox-* slash commands globally into $SKILLS_DIR ..."
  "$VENV_PYTHON" - "$WORKFLOW_DIR" "$SKILLS_DIR" <<'PYEOF'
import pathlib, re, sys

wf_dir = pathlib.Path(sys.argv[1])
skills_root = pathlib.Path(sys.argv[2])
skills_root.mkdir(parents=True, exist_ok=True)
count = 0
for wf in sorted(wf_dir.glob("neurox-*.md")):
    raw = wf.read_text(encoding="utf-8").replace("\r\n", "\n")
    desc = f"Run {wf.stem} workflow."
    body = raw
    m = re.match(r"^---\n(.*?)\n---\n+(.*)$", raw, re.DOTALL)
    if m:
        fm, body = m.group(1), m.group(2).strip()
        dm = re.search(r"^description:\s*(.+)$", fm, re.MULTILINE)
        if dm:
            desc = dm.group(1).strip().strip('"').strip("'")
    name = wf.stem
    title = " ".join(w.capitalize() for w in name.split("-"))
    out_dir = skills_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_desc = desc.replace('"', '\\"')
    skill_md = f'---\nname: {name}\ndescription: "{safe_desc}"\n---\n\n# {title}\n\n{body.rstrip()}\n'
    (out_dir / "SKILL.md").write_text(skill_md, encoding="utf-8", newline="\n")
    count += 1
print(f"      Installed {count} global slash-command skill(s) in {skills_root}")
PYEOF
elif [ "$SKIP_GLOBAL_SKILLS" -eq 1 ]; then
  echo "[4/4] Skipped global slash-command skills (--skip-global-skills)."
else
  echo "[4/4] No .agent/workflows directory found; skipping global skills."
fi

# 5. Print ready-to-paste MCP client JSON
echo ""
echo "=== Ready-to-Paste MCP Client Config ==="
echo "Paste into Antigravity (mcp_config.json), Claude Desktop (claude_desktop_config.json), Cursor (~/.cursor/mcp.json), or Gemini CLI (~/.gemini/settings.json):"
echo ""
cat <<JSONEOF
{
  "mcpServers": {
    "neurox-mcp": {
      "command": "${VENV_EXE}",
      "args": [],
      "env": {
        "NEUROX_OPENALEX_EMAIL": "your-email@example.com"
      }
    }
  }
}
JSONEOF
echo ""
echo "Done! Restart/reload your MCP client to activate neurox-mcp and global /neurox-* slash commands."
