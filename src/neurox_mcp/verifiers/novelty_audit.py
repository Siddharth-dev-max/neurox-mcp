"""Automated prior-art search and strict Tier 0/1/2 novelty audit for Neurox Scientia v2.0."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx

from neurox_mcp.connectors.arxiv_client import search_arxiv
from neurox_mcp.connectors.materials import lookup_materials
from neurox_mcp.connectors.openalex import search_openalex
from neurox_mcp.connectors.pubchem import lookup_pubchem


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def classify_novelty_tier(
    *,
    exact_hits: int,
    related_hits: int,
    formula: str | None = None,
    smiles: str | None = None,
    topology_signature: str | None = None,
    law_expression: str | None = None,
    e_hull_ev_atom: float | None = None,
    novelty_mechanism: str | None = None,
) -> dict[str, Any]:
    """Classify a candidate design into strict Novelty Tier 0, 1, or 2."""
    has_de_novo_artifact = any(
        bool(str(x or "").strip())
        for x in (formula, smiles, topology_signature, law_expression)
    )
    # Tier 0: exact prior-art match found (parameter optimization of known design/material)
    if exact_hits > 0:
        tier = 0
        label = "TIER_0_PARAM_OPT"
        rationale = f"Found {exact_hits} exact prior-art match(es); classified as parameter optimization."
    elif not has_de_novo_artifact:
        tier = 1 if related_hits > 0 else 0
        label = "TIER_1_COMBINATION" if tier == 1 else "TIER_0_PARAM_OPT"
        rationale = "No de novo formula/SMILES/topology/law artifact supplied."
    elif formula and e_hull_ev_atom is None and not (topology_signature or law_expression or smiles):
        tier = 1
        label = "TIER_1_COMBINATION"
        rationale = "Uncharacterized crystal formula lacks E_hull stability check; capped at Tier 1."
    elif formula and e_hull_ev_atom is not None and float(e_hull_ev_atom) > 0.10:
        tier = 1
        label = "TIER_1_COMBINATION"
        rationale = f"Proposed formula has E_hull={float(e_hull_ev_atom):.3f} eV/atom > 0.10 eV/atom; capped at Tier 1."
    elif str(novelty_mechanism or "").strip().lower() == "cross_domain_physics" and related_hits > 0:
        tier = 1
        label = "TIER_1_COMBINATION"
        rationale = "Novel cross-domain combination of known physical components."
    else:
        tier = 2
        label = "TIER_2_DE_NOVO"
        rationale = (
            "Zero exact prior-art matches across queried databases and domain novelty criteria satisfied."
        )
    return {
        "novelty_tier": tier,
        "novelty_label": label,
        "exact_hits": int(exact_hits),
        "related_hits": int(related_hits),
        "rationale": rationale,
    }


async def run_novelty_audit(
    *,
    formula: str | None = None,
    smiles: str | None = None,
    topology_signature: str | None = None,
    law_expression: str | None = None,
    queries: list[str] | None = None,
    e_hull_ev_atom: float | None = None,
    novelty_mechanism: str | None = None,
    offline_mock_hits: dict[str, list[dict[str, Any]]] | None = None,
    db: Any | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    email: str | None = None,
    mp_api_key: str | None = None,
) -> dict[str, Any]:
    """Check proposed de novo artifact against OpenAlex, arXiv, Materials Project, and PubChem."""
    hits_by_source: dict[str, list[dict[str, Any]]] = {
        "openalex": [],
        "arxiv": [],
        "materials_project": [],
        "pubchem": [],
    }
    connector_errors: dict[str, str] = {}

    if offline_mock_hits is not None:
        for src_name in hits_by_source:
            raw_list = offline_mock_hits.get(src_name) or []
            hits_by_source[src_name] = [dict(x) for x in raw_list if isinstance(x, dict)]
    else:
        search_terms = [str(q).strip() for q in (queries or []) if str(q).strip()]
        if formula and formula.strip() not in search_terms:
            search_terms.append(formula.strip())
        if smiles and smiles.strip() not in search_terms:
            search_terms.append(smiles.strip())
        if topology_signature and topology_signature.strip() not in search_terms:
            search_terms.append(topology_signature.strip())
        if law_expression and law_expression.strip() not in search_terms:
            search_terms.append(law_expression.strip())

        tasks: list[tuple[str, Any]] = []
        for q in search_terms[:4]:
            tasks.append(("openalex", search_openalex(q, limit=5, email=email, db=db, transport=transport)))
            tasks.append(("arxiv", search_arxiv(q, limit=5, db=db, transport=transport)))
        if formula:
            tasks.append(("materials_project", lookup_materials([formula.strip()], api_key=mp_api_key, db=db, transport=transport)))
        if smiles:
            tasks.append(("pubchem", lookup_pubchem(smiles.strip(), db=db, transport=transport)))

        outcomes = await asyncio.gather(*(t for _, t in tasks), return_exceptions=True)
        for (src_name, _), out in zip(tasks, outcomes):
            if isinstance(out, BaseException):
                connector_errors[src_name] = f"{type(out).__name__}: {out}"
                continue
            if src_name == "materials_project":
                records, mat_sources, _ = out
                for rec in records:
                    hits_by_source[src_name].append({"formula": rec.formula, "name": rec.name, "id": rec.material_id})
                for s in mat_sources:
                    hits_by_source[src_name].append({"title": s.title, "id": s.source_id})
            else:
                src_list, _ = out
                for s in src_list:
                    hits_by_source[src_name].append({"title": s.title, "id": s.source_id, "summary": s.summary[:200]})

    # Count exact vs related matches
    targets = [
        _norm_token(x)
        for x in (formula, smiles, topology_signature, law_expression)
        if x and _norm_token(x)
    ]
    exact_hits = 0
    related_hits = 0
    exact_matches: list[dict[str, Any]] = []

    for src_name, items in hits_by_source.items():
        for item in items:
            if item.get("exact") is True:
                exact_hits += 1
                exact_matches.append({"source": src_name, "hit": item})
                continue
            hay = " ".join(
                _norm_token(str(item.get(k) or ""))
                for k in ("formula", "smiles", "title", "name", "id", "law")
            )
            matched_exact = False
            for t in targets:
                if t and len(t) >= 3 and t in hay:
                    matched_exact = True
                    break
            if matched_exact:
                exact_hits += 1
                exact_matches.append({"source": src_name, "hit": item})
            else:
                related_hits += 1

    tier_info = classify_novelty_tier(
        exact_hits=exact_hits,
        related_hits=related_hits,
        formula=formula,
        smiles=smiles,
        topology_signature=topology_signature,
        law_expression=law_expression,
        e_hull_ev_atom=e_hull_ev_atom,
        novelty_mechanism=novelty_mechanism,
    )
    return {
        "event_type": "SCIENTIA_V2_NOVELTY_AUDIT",
        "ok": True,
        **tier_info,
        "artifact": {
            "formula": formula,
            "smiles": smiles,
            "topology_signature": topology_signature,
            "law_expression": law_expression,
            "e_hull_ev_atom": e_hull_ev_atom,
            "novelty_mechanism": novelty_mechanism,
        },
        "exact_matches": exact_matches[:10],
        "source_hit_counts": {k: len(v) for k, v in hits_by_source.items()},
        "connector_errors": connector_errors,
    }


__all__ = [
    "classify_novelty_tier",
    "run_novelty_audit",
]
