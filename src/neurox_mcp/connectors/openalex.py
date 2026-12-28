from __future__ import annotations

import hashlib
import os
from typing import Any

import httpx

from neurox_mcp.models import GroundingSource, SourceType

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CACHE_TTL_SECONDS = 7 * 86400
REQUEST_TIMEOUT_SECONDS = 15.0
MAX_ABSTRACT_CHARS = 1500


def _cache_key(query: str, limit: int) -> str:
    digest = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"openalex:v1:{limit}:{digest}"


def _build_user_agent(email: str | None) -> str:
    if email:
        return f"neurox-mcp/0.1 (scientific discovery MCP; mailto:{email})"
    return "neurox-mcp/0.1 (scientific discovery MCP)"


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def reconstruct_abstract(inverted_index: dict[str, Any] | None) -> str:
    """Reconstruct a readable abstract string from OpenAlex's inverted index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""

    positions: dict[int, str] = {}
    for token, indices in inverted_index.items():
        if not isinstance(token, str) or not isinstance(indices, list):
            continue
        for pos in indices:
            if isinstance(pos, int) and pos >= 0:
                positions[pos] = token

    if not positions:
        return ""

    text = _normalize_whitespace(" ".join(positions[idx] for idx in sorted(positions)))
    if len(text) > MAX_ABSTRACT_CHARS:
        return text[: MAX_ABSTRACT_CHARS - 3].rstrip() + "..."
    return text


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


def _parse_work(item: dict[str, Any], query: str, idx: int) -> GroundingSource:
    raw_id = item.get("id")
    openalex_id = (
        raw_id.rstrip("/").rsplit("/", 1)[-1]
        if isinstance(raw_id, str) and raw_id.strip()
        else f"work_{idx}"
    )

    doi_raw = item.get("doi")
    doi = doi_raw.strip() if isinstance(doi_raw, str) and doi_raw.strip() else None

    primary_location = item.get("primary_location")
    if not isinstance(primary_location, dict):
        primary_location = {}
    source_obj = primary_location.get("source")
    if not isinstance(source_obj, dict):
        source_obj = {}
    landing_page_url = primary_location.get("landing_page_url")
    venue = source_obj.get("display_name")

    url = doi or (landing_page_url if isinstance(landing_page_url, str) else None) or (
        raw_id if isinstance(raw_id, str) else None
    )

    title_raw = item.get("display_name") or item.get("title")
    title = _normalize_whitespace(title_raw) if isinstance(title_raw, str) and title_raw.strip() else "Untitled OpenAlex Work"

    year = item.get("publication_year")
    cited_by = item.get("cited_by_count")

    abstract = reconstruct_abstract(item.get("abstract_inverted_index"))
    if abstract:
        summary = abstract
    else:
        parts = []
        if year is not None:
            parts.append(f"Year: {year}")
        if cited_by is not None:
            parts.append(f"Citations: {cited_by}")
        if isinstance(venue, str) and venue.strip():
            parts.append(f"Venue: {venue.strip()}")
        summary = " | ".join(parts)

    authors: list[str] = []
    authorships = item.get("authorships")
    if isinstance(authorships, list):
        for entry in authorships[:8]:
            if not isinstance(entry, dict):
                continue
            author = entry.get("author")
            if isinstance(author, dict):
                name = author.get("display_name")
                if isinstance(name, str) and name.strip():
                    authors.append(name.strip())

    open_access = item.get("open_access")
    is_oa = open_access.get("is_oa") if isinstance(open_access, dict) else None

    metadata: dict[str, Any] = {
        "openalex_id": openalex_id,
        "doi": doi,
        "publication_year": year,
        "cited_by_count": cited_by,
        "authors": authors,
        "venue": venue if isinstance(venue, str) else None,
        "is_oa": is_oa,
    }

    return GroundingSource(
        source_type=SourceType.OPENALEX,
        source_id=openalex_id,
        title=title,
        url=url,
        summary=summary,
        query=query,
        metadata=metadata,
    )


async def search_openalex(
    query: str,
    *,
    limit: int = 5,
    email: str | None = None,
    db: Any | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[GroundingSource], bool]:
    """Search OpenAlex works and return (sources, cache_hit)."""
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

    raw_email = email if email is not None else os.environ.get("NEUROX_OPENALEX_EMAIL", "")
    resolved_email = raw_email.strip() or None

    params: dict[str, Any] = {
        "search": clean_query,
        "per-page": bounded_limit,
    }
    if resolved_email:
        params["mailto"] = resolved_email

    headers = {"User-Agent": _build_user_agent(resolved_email)}

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers=headers,
        transport=transport,
    ) as client:
        response = await client.get(OPENALEX_WORKS_URL, params=params)
        response.raise_for_status()
        request_url = str(response.request.url)

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"OpenAlex returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("OpenAlex returned unexpected non-object JSON payload.")

    results = payload.get("results", [])
    if not isinstance(results, list):
        raise RuntimeError("OpenAlex payload missing valid 'results' list.")

    sources = [
        _parse_work(item, clean_query, idx)
        for idx, item in enumerate(results[:bounded_limit])
        if isinstance(item, dict)
    ]

    if db is not None:
        db.cache_set(
            cache_key,
            source=SourceType.OPENALEX.value,
            request_url=request_url,
            response_data={"sources": [src.model_dump(mode="json") for src in sources]},
            ttl_seconds=CACHE_TTL_SECONDS,
        )

    return sources, False
