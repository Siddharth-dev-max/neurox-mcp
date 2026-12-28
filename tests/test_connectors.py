from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from scipy import constants as sc

from neurox_mcp.connectors.arxiv_client import search_arxiv
from neurox_mcp.connectors.materials import OFFLINE_MATERIALS, lookup_materials
from neurox_mcp.connectors.nist_constants import (
    constants_for_query,
    get_all_constants,
    lookup_constant,
)
from neurox_mcp.connectors.openalex import reconstruct_abstract, search_openalex
from neurox_mcp.connectors.pubchem import lookup_pubchem
from neurox_mcp.models import SourceType


class _FakeCache:
    def __init__(self) -> None:
        self.store: dict[str, dict[str, Any]] = {}

    def cache_get(self, cache_key: str) -> dict[str, Any] | list[Any] | None:
        entry = self.store.get(cache_key)
        if entry is None:
            return None
        return json.loads(json.dumps(entry["response_data"]))

    def cache_set(
        self,
        cache_key: str,
        source: str,
        request_url: str,
        response_data: Any,
        ttl_seconds: int = 7 * 86400,
    ) -> None:
        self.store[cache_key] = {
            "source": source,
            "request_url": request_url,
            "response_data": json.loads(json.dumps(response_data)),
            "ttl_seconds": ttl_seconds,
        }


async def test_openalex_search_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROX_OPENALEX_EMAIL", "researcher@example.edu")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.host == "api.openalex.org"
        assert request.url.params.get("mailto") == "researcher@example.edu"
        assert request.url.params.get("per-page") == "2"
        assert "neurox-mcp/0.1" in request.headers.get("User-Agent", "")
        assert "mailto:researcher@example.edu" in request.headers.get("User-Agent", "")
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W12345",
                        "doi": "https://doi.org/10.1000/mos2.2025",
                        "display_name": "Monolayer MoS2 Transistor Scaling",
                        "publication_year": 2025,
                        "cited_by_count": 42,
                        "primary_location": {
                            "landing_page_url": "https://example.org/paper",
                            "source": {"display_name": "Nature Electronics"},
                        },
                        "open_access": {"is_oa": True},
                        "authorships": [
                            {"author": {"display_name": "A. Researcher"}},
                            {"author": {"display_name": "B. Physicist"}},
                        ],
                        "abstract_inverted_index": {
                            "Sub-0.5V": [0],
                            "MoS2": [1],
                            "transistors": [2],
                            "achieve": [3],
                            "high": [4],
                            "cutoff": [5],
                            "frequency.": [6],
                        },
                    }
                ]
            },
        )

    cache = _FakeCache()
    transport = httpx.MockTransport(handler)
    sources, hit = await search_openalex("MoS2 transistor", limit=2, db=cache, transport=transport)
    assert hit is False
    assert calls == 1
    assert len(sources) == 1
    src = sources[0]
    assert src.source_type == SourceType.OPENALEX
    assert src.source_id == "W12345"
    assert src.title == "Monolayer MoS2 Transistor Scaling"
    assert src.url == "https://doi.org/10.1000/mos2.2025"
    assert src.summary == "Sub-0.5V MoS2 transistors achieve high cutoff frequency."
    assert src.metadata["authors"] == ["A. Researcher", "B. Physicist"]
    assert src.metadata["venue"] == "Nature Electronics"

    # Second call hits cache without touching transport.
    sources_cached, hit_cached = await search_openalex("MoS2 transistor", limit=2, db=cache, transport=transport)
    assert hit_cached is True
    assert calls == 1
    assert sources_cached == sources


async def test_openalex_http_error_propagates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    with pytest.raises(httpx.HTTPStatusError):
        await search_openalex("MoS2", transport=httpx.MockTransport(handler))


def test_reconstruct_abstract_edge_cases() -> None:
    assert reconstruct_abstract(None) == ""
    assert reconstruct_abstract({}) == ""
    assert reconstruct_abstract({"world": [1], "Hello": [0], "bad": [-1, "x"]}) == "Hello world"


async def test_arxiv_search_and_cache() -> None:
    calls = 0
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2501.01234v2</id>
        <updated>2025-01-10T12:00:00Z</updated>
        <published>2025-01-05T08:00:00Z</published>
        <title>  Ballistic   MoS2
        FETs at Low Voltage </title>
        <summary>  We analyze sub-0.5 V MoS2 transistors
        beyond 100 GHz.  </summary>
        <author><name>C. Engineer</name></author>
        <arxiv:primary_category term="cond-mat.mes-hall" />
        <category term="cond-mat.mes-hall" />
        <category term="physics.app-ph" />
        <link href="http://arxiv.org/abs/2501.01234v2" rel="alternate" type="text/html" />
        <link title="pdf" href="http://arxiv.org/pdf/2501.01234v2" rel="related" type="application/pdf" />
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.host == "export.arxiv.org"
        assert request.url.params.get("search_query") == "all:MoS2 transistor"
        assert request.url.params.get("max_results") == "3"
        assert "neurox-mcp/0.1" in request.headers.get("User-Agent", "")
        return httpx.Response(200, text=atom_xml, headers={"content-type": "application/atom+xml"})

    cache = _FakeCache()
    transport = httpx.MockTransport(handler)
    sources, hit = await search_arxiv("MoS2 transistor", limit=3, db=cache, transport=transport)
    assert hit is False
    assert calls == 1
    assert len(sources) == 1
    src = sources[0]
    assert src.source_type == SourceType.ARXIV
    assert src.source_id == "2501.01234v2"
    assert src.title == "Ballistic MoS2 FETs at Low Voltage"
    assert src.summary == "We analyze sub-0.5 V MoS2 transistors beyond 100 GHz."
    assert src.metadata["pdf_url"] == "http://arxiv.org/pdf/2501.01234v2"
    assert src.metadata["authors"] == ["C. Engineer"]
    assert src.metadata["primary_category"] == "cond-mat.mes-hall"

    cached_sources, cached_hit = await search_arxiv("MoS2 transistor", limit=3, db=cache, transport=transport)
    assert cached_hit is True
    assert calls == 1
    assert cached_sources == sources


async def test_arxiv_rejects_doctype_xml() -> None:
    malicious = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bar">]><feed/>'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=malicious)

    with pytest.raises(RuntimeError, match="DOCTYPE"):
        await search_arxiv("MoS2", transport=httpx.MockTransport(handler))


async def test_pubchem_name_lookup_and_cache() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "/compound/name/molybdenum%20disulfide/property/" in str(request.url)
        assert "neurox-mcp/0.1" in request.headers.get("User-Agent", "")
        return httpx.Response(
            200,
            json={
                "PropertyTable": {
                    "Properties": [
                        {
                            "CID": 24570,
                            "MolecularFormula": "MoS2",
                            "MolecularWeight": "160.08",
                            "ExactMass": "161.8495",
                            "IUPACName": "sulfanylidenemolybdenum;sulfur",
                            "InChIKey": "UOOQMJBCZGPWHL-UHFFFAOYSA-N",
                            "XLogP": None,
                            "TPSA": 0,
                        }
                    ]
                }
            },
        )

    cache = _FakeCache()
    transport = httpx.MockTransport(handler)
    sources, hit = await lookup_pubchem("molybdenum disulfide", db=cache, transport=transport)
    assert hit is False
    assert calls == 1
    assert len(sources) == 1
    src = sources[0]
    assert src.source_type == SourceType.PUBCHEM
    assert src.source_id == "CID:24570"
    assert src.url == "https://pubchem.ncbi.nlm.nih.gov/compound/24570"
    assert src.metadata["molecular_formula"] == "MoS2"
    assert src.metadata["molecular_weight"] == pytest.approx(160.08)

    cached_sources, cached_hit = await lookup_pubchem("molybdenum disulfide", db=cache, transport=transport)
    assert cached_hit is True
    assert calls == 1
    assert cached_sources == sources


async def test_pubchem_formula_fallback_on_404() -> None:
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if "/compound/name/" in request.url.path:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
        return httpx.Response(
            200,
            json={
                "PropertyTable": {
                    "Properties": [
                        {
                            "CID": 24570,
                            "MolecularFormula": "MoS2",
                            "MolecularWeight": "160.08",
                            "ExactMass": "161.8495",
                            "IUPACName": "sulfanylidenemolybdenum;sulfur",
                            "InChIKey": "UOOQMJBCZGPWHL-UHFFFAOYSA-N",
                        }
                    ]
                }
            },
        )

    sources, hit = await lookup_pubchem("MoS2", transport=httpx.MockTransport(handler))
    assert hit is False
    assert len(requested_paths) == 2
    assert "/compound/name/MoS2/" in requested_paths[0]
    assert "/compound/formula/MoS2/" in requested_paths[1]
    assert len(sources) == 1
    assert sources[0].metadata["endpoint"] == "formula"


async def test_pubchem_both_404_returns_empty() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

    sources, hit = await lookup_pubchem("nonexistent_compound_xyz", transport=httpx.MockTransport(handler))
    assert sources == []
    assert hit is False


def test_materials_offline_catalog_coverage() -> None:
    expected = {
        "Si",
        "Ge",
        "GaN",
        "SiC",
        "GaAs",
        "InP",
        "AlN",
        "MoS2",
        "WS2",
        "WSe2",
        "Graphene",
        "hBN",
        "Cu",
        "Al",
        "Au",
        "TiN",
        "SiO2",
        "HfO2",
    }
    assert expected.issubset(OFFLINE_MATERIALS.keys())
    assert OFFLINE_MATERIALS["Si"].band_gap_ev == pytest.approx(1.12)
    assert OFFLINE_MATERIALS["GaN"].band_gap_ev == pytest.approx(3.40)
    assert OFFLINE_MATERIALS["MoS2"].band_gap_ev == pytest.approx(1.80)
    assert OFFLINE_MATERIALS["Graphene"].is_metal is True
    assert OFFLINE_MATERIALS["Graphene"].band_gap_ev == 0.0
    assert OFFLINE_MATERIALS["SiO2"].relative_permittivity == pytest.approx(3.9)
    assert OFFLINE_MATERIALS["HfO2"].relative_permittivity == pytest.approx(25.0)
    assert all(rec.source == SourceType.MATERIALS_FALLBACK for rec in OFFLINE_MATERIALS.values())


async def test_materials_fallback_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MP_API_KEY", raising=False)
    records, sources, cache_hits = await lookup_materials(["mos2", "SiO2", "graphene", "Unobtainium99", "MOS2"])
    assert cache_hits == 0
    assert [r.formula for r in records] == ["MoS2", "SiO2", "Graphene"]
    assert all(r.source == SourceType.MATERIALS_FALLBACK for r in records)
    assert len(sources) == 3
    assert all(s.source_type == SourceType.MATERIALS_FALLBACK for s in sources)


async def test_materials_project_with_api_key_and_cache() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.host == "api.materialsproject.org"
        assert request.headers.get("X-API-KEY") == "secret-mp-key"
        assert request.url.params.get("formula") == "MoS2"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "material_id": "mp-1434",
                        "formula_pretty": "MoS2",
                        "band_gap": 1.29,
                        "formation_energy_per_atom": -0.95,
                        "energy_above_hull": 0.08,
                        "is_metal": False,
                        "density": 4.98,
                        "symmetry": {"crystal_system": "Trigonal"},
                    },
                    {
                        "material_id": "mp-2815",
                        "formula_pretty": "MoS2",
                        "band_gap": 1.23,
                        "formation_energy_per_atom": -1.03,
                        "energy_above_hull": 0.0,
                        "is_metal": False,
                        "density": 5.06,
                        "symmetry": {"crystal_system": "Hexagonal"},
                    },
                ]
            },
        )

    cache = _FakeCache()
    transport = httpx.MockTransport(handler)
    records, sources, hits = await lookup_materials(["mos2"], api_key="secret-mp-key", db=cache, transport=transport)
    assert hits == 0
    assert calls == 1
    assert len(records) == 1
    assert records[0].source == SourceType.MATERIALS_PROJECT
    assert records[0].material_id == "mp-2815"
    assert records[0].energy_above_hull_ev_atom == 0.0
    assert records[0].crystal_system == "Hexagonal"
    assert sources[0].source_type == SourceType.MATERIALS_PROJECT
    assert sources[0].source_id == "mp-2815"

    records2, sources2, hits2 = await lookup_materials(["MoS2"], api_key="secret-mp-key", db=cache, transport=transport)
    assert hits2 == 1
    assert calls == 1
    assert records2 == records
    assert sources2 == sources


async def test_materials_project_fallback_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream failure"})

    cache = _FakeCache()
    records, sources, hits = await lookup_materials(
        ["mos2", "Si"],
        api_key="bad-or-failing-key",
        db=cache,
        transport=httpx.MockTransport(handler),
    )
    assert hits == 0
    assert [r.formula for r in records] == ["MoS2", "Si"]
    assert all(r.source == SourceType.MATERIALS_FALLBACK for r in records)
    assert all("failed" in s.metadata.get("fallback_reason", "") for s in sources)
    assert cache.store == {}  # Fallback on API error must not poison cache.


def test_nist_constants_accuracy_and_lookup() -> None:
    all_consts = get_all_constants()
    symbols = {c.symbol for c in all_consts}
    expected_symbols = {
        "k_B",
        "hbar",
        "h",
        "q",
        "c",
        "eps_0",
        "mu_0",
        "m_e",
        "m_p",
        "N_A",
        "R",
        "sigma_SB",
        "alpha",
        "Phi_0",
        "G",
        "g_0",
        "V_T_300K",
    }
    assert symbols == expected_symbols

    assert lookup_constant("k_B").value == pytest.approx(sc.k, rel=1e-15)
    assert lookup_constant("boltzmann").symbol == "k_B"
    assert lookup_constant("h_bar").value == pytest.approx(sc.hbar, rel=1e-15)
    assert lookup_constant("epsilon_0").value == pytest.approx(sc.epsilon_0, rel=1e-15)
    assert lookup_constant("thermal voltage").value == pytest.approx(sc.k * 300.0 / sc.e, rel=1e-12)
    assert lookup_constant("V_T_300K").value == pytest.approx(0.025852, rel=1e-4)
    assert lookup_constant("nonexistent_constant") is None


def test_nist_constants_for_query() -> None:
    semi = {c.symbol for c in constants_for_query(["MoS2 transistor sub-0.5V cutoff frequency"])}
    assert {"k_B", "q", "V_T_300K", "eps_0", "m_e", "hbar", "c"}.issubset(semi)

    bb = {c.symbol for c in constants_for_query(["blackbody radiative cooling"])}
    assert {"sigma_SB", "k_B", "h", "c"}.issubset(bb)

    sc_q = {c.symbol for c in constants_for_query(["superconducting Josephson flux quantum"])}
    assert "Phi_0" in sc_q

    grav = {c.symbol for c in constants_for_query(["orbital escape velocity"])}
    assert {"G", "g_0"}.issubset(grav)

    assert constants_for_query(["unrelated zebra recipe"]) == []


@pytest.mark.live
async def test_live_openalex() -> None:
    try:
        sources, hit = await search_openalex("MoS2 monolayer transistor", limit=2)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            pytest.skip("OpenAlex rate-limited (HTTP 429)")
        raise
    assert hit is False
    assert len(sources) >= 1
    assert all(s.source_type == SourceType.OPENALEX for s in sources)


@pytest.mark.live
async def test_live_arxiv() -> None:
    try:
        sources, hit = await search_arxiv("MoS2 transistor", limit=2)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            pytest.skip("arXiv rate-limited (HTTP 429)")
        raise
    assert hit is False
    assert len(sources) >= 1
    assert all(s.source_type == SourceType.ARXIV for s in sources)


@pytest.mark.live
async def test_live_pubchem() -> None:
    try:
        sources, hit = await lookup_pubchem("aspirin")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            pytest.skip("PubChem rate-limited (HTTP 429)")
        raise
    assert hit is False
    assert len(sources) >= 1
    assert sources[0].source_type == SourceType.PUBCHEM
    assert sources[0].metadata.get("molecular_formula") == "C9H8O4"
