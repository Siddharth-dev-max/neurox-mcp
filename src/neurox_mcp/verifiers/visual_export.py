"""Validation and export helpers for visual plot artifacts (SVG and PNG)."""

from __future__ import annotations

import os
import re
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

from neurox_mcp.models import ArtifactInfo

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_SCRIPT_TAG_RE = re.compile(r"<\s*(?:[A-Za-z0-9_.-]+:)?script\b", re.IGNORECASE)
_ENTITY_DECL_RE = re.compile(r"<!\s*ENTITY\b", re.IGNORECASE)
_PX_DIM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*$", re.IGNORECASE)
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_svg_dimension(raw: str | None) -> int | None:
    if not raw:
        return None
    match = _PX_DIM_RE.match(raw)
    if not match:
        return None
    return int(round(float(match.group(1))))


def _safe_segment(value: str, fallback: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip()).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def resolve_artifacts_dir(artifacts_dir: Path | str | None = None) -> Path:
    """Resolve artifact export root from argument, env var, or default home dir."""
    if artifacts_dir is not None:
        return Path(artifacts_dir)
    env_dir = os.environ.get("NEUROX_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".neurox" / "artifacts"


def validate_svg(path: Path) -> ArtifactInfo:
    """Validate that ``path`` is a non-empty, well-formed SVG with no ``<script>`` tags."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ArtifactInfo(
            kind="svg",
            filename=path.name,
            path=str(path),
            size_bytes=0,
            valid=False,
            error=f"Failed to read SVG file: {exc}",
        )

    size_bytes = len(data)
    if size_bytes == 0:
        return ArtifactInfo(
            kind="svg",
            filename=path.name,
            path=str(path),
            size_bytes=0,
            valid=False,
            error="SVG file is empty.",
        )

    text = data.decode("utf-8", errors="replace")
    if _ENTITY_DECL_RE.search(text):
        return ArtifactInfo(
            kind="svg",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error="SVG contains forbidden DTD ENTITY declaration.",
        )

    if _SCRIPT_TAG_RE.search(text):
        return ArtifactInfo(
            kind="svg",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error="SVG contains forbidden <script> tag.",
        )

    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        return ArtifactInfo(
            kind="svg",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error=f"Malformed SVG XML: {exc}",
        )

    if _localname(root.tag).lower() != "svg":
        return ArtifactInfo(
            kind="svg",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error=f"Invalid SVG root element: '{root.tag}'.",
        )

    for elem in root.iter():
        if _localname(elem.tag).lower() == "script":
            return ArtifactInfo(
                kind="svg",
                filename=path.name,
                path=str(path),
                size_bytes=size_bytes,
                valid=False,
                error="SVG contains forbidden <script> element.",
            )

    return ArtifactInfo(
        kind="svg",
        filename=path.name,
        path=str(path),
        size_bytes=size_bytes,
        valid=True,
        width=_parse_svg_dimension(root.attrib.get("width")),
        height=_parse_svg_dimension(root.attrib.get("height")),
    )


def validate_png(path: Path) -> ArtifactInfo:
    """Validate that ``path`` is a non-empty PNG with valid magic bytes and IHDR size."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ArtifactInfo(
            kind="png",
            filename=path.name,
            path=str(path),
            size_bytes=0,
            valid=False,
            error=f"Failed to read PNG file: {exc}",
        )

    size_bytes = len(data)
    if size_bytes == 0:
        return ArtifactInfo(
            kind="png",
            filename=path.name,
            path=str(path),
            size_bytes=0,
            valid=False,
            error="PNG file is empty.",
        )

    if size_bytes < 24 or not data.startswith(PNG_MAGIC):
        return ArtifactInfo(
            kind="png",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error="Invalid PNG magic header or truncated file.",
        )

    ihdr_len = struct.unpack(">I", data[8:12])[0]
    chunk_type = data[12:16]
    if chunk_type != b"IHDR" or ihdr_len != 13:
        return ArtifactInfo(
            kind="png",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error=f"Invalid PNG IHDR chunk (type={chunk_type!r}, length={ihdr_len}).",
        )

    width, height = struct.unpack(">II", data[16:24])
    if width <= 0 or height <= 0:
        return ArtifactInfo(
            kind="png",
            filename=path.name,
            path=str(path),
            size_bytes=size_bytes,
            valid=False,
            error=f"Invalid PNG dimensions: {width}x{height}.",
        )

    return ArtifactInfo(
        kind="png",
        filename=path.name,
        path=str(path),
        size_bytes=size_bytes,
        valid=True,
        width=width,
        height=height,
    )


def _unique_dest_path(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    idx = 2
    while True:
        alt = dest_dir / f"{stem}_{idx}{suffix}"
        if not alt.exists():
            return alt
        idx += 1


def collect_and_export_artifacts(
    temp_dir: Path,
    *,
    session_id: str,
    hypothesis_rev: str,
    artifacts_dir: Path | str | None = None,
) -> list[ArtifactInfo]:
    """Validate `.svg`/`.png` plots in ``temp_dir`` and export valid files."""
    if not temp_dir.is_dir():
        return []

    root = resolve_artifacts_dir(artifacts_dir)
    dest_dir = root / _safe_segment(session_id, "session") / _safe_segment(hypothesis_rev, "rev")

    results: list[ArtifactInfo] = []
    skipped_dirs = {".mplconfig", "__pycache__"}

    candidates = sorted(
        path
        for path in temp_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".svg", ".png"}
        and not any(part in skipped_dirs for part in path.relative_to(temp_dir).parts)
    )

    for candidate in candidates:
        suffix = candidate.suffix.lower()
        info = validate_svg(candidate) if suffix == ".svg" else validate_png(candidate)
        if not info.valid:
            results.append(info)
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = _unique_dest_path(dest_dir, candidate.name)
        shutil.copy2(candidate, dest_file)
        results.append(
            info.model_copy(
                update={
                    "filename": dest_file.name,
                    "path": str(dest_file.resolve()),
                }
            )
        )

    return results
