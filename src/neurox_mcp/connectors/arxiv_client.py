from __future__ import annotations

import hashlib
import os
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from neurox_mcp.models import GroundingSource, SourceType

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
CACHE_TTL_SECONDS = 7 * 86400
REQUEST_TIMEOUT_SECONDS = 15.0
MAX_SUMMARY_CHARS = 1500
_FIELD_PREFIX_RE = re.compile(r"(?:^|\s)(?:all|ti|au|abs|co|jr|cat|rn):", re.IGNORECASE)
_UNSAFE_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _cache_key(query: str, limit: int) -> str:
    digest = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"arxiv:v1:{limit}:{digest}"


def _build_user_agent() -> str:
    email = os.environ.get("NEUROX_OPENALEX_EMAIL", "").strip()
    if email:
        return f"neurox-mcp/0.1 (scientific discovery MCP; mailto:{email})"
    return "neurox-mcp/0.1 (scientific discovery MCP)"


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _load_cached_sources(cached: Any) -> list[GroundingSource] | None:
    raw_items: Any = None
    if isinstance(cached, dict) and isinstance(cached.get("sources"), list):
        raw_items = cached["sources"]
    elif isinstance(cached, list):
        raw_items = cached
    else:
        return None

    try:
        return [GroundingSource.model_validate(item) for item in raw_items]
    except Exception:
        return None


def _extract_arxiv_id(raw_id: str) -> str:
    if "/abs/" in raw_id:
        return raw_id.split("/abs/", 1)[1].strip()
    return raw_id.rstrip("/").rsplit("/", 1)[-1].strip() or raw_id


def _parse_atom_feed(xml_text: str, query: str, limit: int) -> list[GroundingSource]:
    if _UNSAFE_XML_RE.search(xml_text):
        raise RuntimeError("Refusing to parse arXiv XML containing DOCTYPE or ENTITY declarations.")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise RuntimeError(f"arXiv returned invalid Atom XML: {exc}") from exc

    sources: list[GroundingSource] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        raw_summary = entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or ""
        summary = _normalize_whitespace(raw_summary)

        if "/api/errors#" in raw_id:
            raise RuntimeError(f"arXiv API error: {summary or raw_id}")

        raw_title = entry.findtext("atom:title", default="", namespaces=ATOM_NS) or ""
        title = _normalize_whitespace(raw_title) or "Untitled arXiv Preprint"

        if len(summary) > MAX_SUMMARY_CHARS:
            summary = summary[: MAX_SUMMARY_CHARS - 3].rstrip() + "..."

        source_id = _extract_arxiv_id(raw_id) if raw_id else f"arxiv_{len(sources)}"

        alt_url: str | None = None
        pdf_url: str | None = None
        for link in entry.findall("atom:link", ATOM_NS):
            href = link.attrib.get("href", "").strip()
            if not href:
                continue
            rel = link.attrib.get("rel", "")
            link_type = link.attrib.get("type", "")
            link_title = link.attrib.get("title", "")
            if rel == "alternate" and (not link_type or "html" in link_type):
                alt_url = href
            elif link_title.lower() == "pdf" or link_type == "application/pdf":
                pdf_url = href

        url = alt_url or raw_id or None

        authors = [
            _normalize_whitespace(elem.text)
            for elem in entry.findall("atom:author/atom:name", ATOM_NS)
            if elem.text and elem.text.strip()
        ]
        categories = [
            elem.attrib["term"].strip()
            for elem in entry.findall("atom:category", ATOM_NS)
            if elem.attrib.get("term", "").strip()
        ]

        primary_cat_elem = entry.find("arxiv:primary_category", ATOM_NS)
        primary_category = (
            primary_cat_elem.attrib.get("term")
            if primary_cat_elem is not None
            else (categories[0] if categories else None)
        )
        doi_text = entry.findtext("arxiv:doi", default="", namespaces=ATOM_NS)
        comment_text = entry.findtext("arxiv:comment", default="", namespaces=ATOM_NS)
        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip() or None
        updated = (entry.findtext("atom:updated", default="", namespaces=ATOM_NS) or "").strip() or None

        sources.append(
            GroundingSource(
                source_type=SourceType.ARXIV,
                source_id=source_id,
                title=title,
                url=url,
                summary=summary,
                query=query,
                metadata={
                    "arxiv_id": source_id,
                    "authors": authors[:10],
                    "categories": categories,
                    "primary_category": primary_category,
                    "published": published,
                    "updated": updated,
                    "pdf_url": pdf_url,
                    "doi": doi_text.strip() if doi_text and doi_text.strip() else None,
                    "comment": _normalize_whitespace(comment_text) if comment_text and comment_text.strip() else None,
                },
            )
        )
        if len(sources) >= limit:
            break

    return sources


async def search_arxiv(
    query: str,
    *,
    limit: int = 5,
    db: Any | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[GroundingSource], bool]:
    """Search the arXiv Atom API and return (sources, cache_hit)."""
    clean_query = _normalize_whitespace(query)
    if not clean_query or limit <= 0:
        return [], False

    bounded_limit = max(1, min(int(limit), 50))
    cache_key = _cache_key(clean_query, bounded_limit)

    if db is not None:
        cached = db.cache_get(cache_key)
        cached_sources = _load_cached_sources(cached)
        if cached_sources is not None:
            return cached_sources, True

    search_query = clean_query if _FIELD_PREFIX_RE.search(clean_query) else f"all:{clean_query}"
    params: dict[str, Any] = {
        "search_query": search_query,
        "start": 0,
        "max_results": bounded_limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers={"User-Agent": _build_user_agent()},
        transport=transport,
    ) as client:
        response = await client.get(ARXIV_API_URL, params=params)
        response.raise_for_status()
        request_url = str(response.request.url)

    sources = _parse_atom_feed(response.text, clean_query, bounded_limit)

    if db is not None:
        db.cache_set(
            cache_key,
            source=SourceType.ARXIV.value,
            request_url=request_url,
            response_data={"sources": [src.model_dump(mode="json") for src in sources]},
            ttl_seconds=CACHE_TTL_SECONDS,
        )

    return sources, False
