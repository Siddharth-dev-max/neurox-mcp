from __future__ import annotations

import hashlib
import os
from typing import Any
from urllib.parse import quote

import httpx

from neurox_mcp.models import GroundingSource, SourceType

PUBCHEM_BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUBCHEM_PROPERTIES = (
    "MolecularFormula",
    "MolecularWeight",
    "ExactMass",
    "IUPACName",
    "InChIKey",
    "XLogP",
    "TPSA",
)
CACHE_TTL_SECONDS = 7 * 86400
REQUEST_TIMEOUT_SECONDS = 15.0
MAX_COMPOUNDS = 5


def _cache_key(query: str) -> str:
    digest = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"pubchem:v1:{digest}"


def _build_user_agent() -> str:
    email = os.environ.get("NEUROX_OPENALEX_EMAIL", "").strip()
    if email:
        return f"neurox-mcp/0.1 (scientific discovery MCP; mailto:{email})"
    return "neurox-mcp/0.1 (scientific discovery MCP)"


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _maybe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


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


def _parse_property_row(row: dict[str, Any], query: str, endpoint: str) -> GroundingSource:
    cid = row.get("CID")
    source_id = f"CID:{cid}" if cid is not None else f"pubchem:{query}"
    url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid is not None else None

    formula = row.get("MolecularFormula")
    mw = _maybe_float(row.get("MolecularWeight"))
    exact_mass = _maybe_float(row.get("ExactMass"))
    iupac = row.get("IUPACName")
    inchikey = row.get("InChIKey")
    xlogp = _maybe_float(row.get("XLogP"))
    tpsa = _maybe_float(row.get("TPSA"))

    if isinstance(formula, str) and isinstance(iupac, str):
        title = f"{query} ({formula}) — {iupac}"
    elif isinstance(formula, str):
        title = f"{query} ({formula})"
    elif isinstance(iupac, str):
        title = f"{query} — {iupac}"
    else:
        title = query

    summary_parts: list[str] = []
    if formula is not None:
        summary_parts.append(f"Formula: {formula}")
    if mw is not None:
        summary_parts.append(f"MW: {mw:.4g} g/mol")
    if exact_mass is not None:
        summary_parts.append(f"ExactMass: {exact_mass:.6f} Da")
    if iupac is not None:
        summary_parts.append(f"IUPAC: {iupac}")
    if inchikey is not None:
        summary_parts.append(f"InChIKey: {inchikey}")
    if xlogp is not None:
        summary_parts.append(f"XLogP: {xlogp}")
    if tpsa is not None:
        summary_parts.append(f"TPSA: {tpsa} A^2")

    return GroundingSource(
        source_type=SourceType.PUBCHEM,
        source_id=source_id,
        title=title,
        url=url,
        summary="; ".join(summary_parts),
        query=query,
        metadata={
            "cid": cid,
            "endpoint": endpoint,
            "molecular_formula": formula,
            "molecular_weight": mw,
            "exact_mass": exact_mass,
            "iupac_name": iupac,
            "inchikey": inchikey,
            "xlogp": xlogp,
            "tpsa": tpsa,
        },
    )


async def lookup_pubchem(
    query: str,
    *,
    db: Any | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[GroundingSource], bool]:
    """Lookup PubChem compound properties by name with formula fallback on 404."""
    clean_query = _normalize_whitespace(query)
    if not clean_query:
        return [], False

    cache_key = _cache_key(clean_query)
    if db is not None:
        cached = db.cache_get(cache_key)
        cached_sources = _load_cached_sources(cached)
        if cached_sources is not None:
            return cached_sources, True

    encoded = quote(clean_query, safe="")
    props_csv = ",".join(PUBCHEM_PROPERTIES)
    endpoints = (
        ("name", f"{PUBCHEM_BASE_URL}/compound/name/{encoded}/property/{props_csv}/JSON"),
        ("formula", f"{PUBCHEM_BASE_URL}/compound/formula/{encoded}/property/{props_csv}/JSON"),
    )

    response: httpx.Response | None = None
    matched_endpoint = "name"
    request_url = endpoints[0][1]

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers={"User-Agent": _build_user_agent()},
        transport=transport,
    ) as client:
        for endpoint_name, url in endpoints:
            resp = await client.get(url)
            if resp.status_code == 404:
                continue
            if endpoint_name == "formula" and resp.status_code == 202:
                # PubChem occasionally queues large formula queries asynchronously.
                return [], False
            resp.raise_for_status()
            response = resp
            matched_endpoint = endpoint_name
            request_url = str(resp.request.url)
            break

    if response is None:
        return [], False

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"PubChem returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("PubChem returned unexpected non-object JSON payload.")

    table = payload.get("PropertyTable")
    if not isinstance(table, dict):
        return [], False

    rows = table.get("Properties")
    if not isinstance(rows, list):
        return [], False

    sources = [
        _parse_property_row(row, clean_query, matched_endpoint)
        for row in rows[:MAX_COMPOUNDS]
        if isinstance(row, dict)
    ]

    if db is not None and sources:
        db.cache_set(
            cache_key,
            source=SourceType.PUBCHEM.value,
            request_url=request_url,
            response_data={
                "endpoint": matched_endpoint,
                "sources": [src.model_dump(mode="json") for src in sources],
            },
            ttl_seconds=CACHE_TTL_SECONDS,
        )

    return sources, False
