from __future__ import annotations

import hashlib
import os
from typing import Any

import httpx

from neurox_mcp.models import GroundingSource, MaterialRecord, SourceType

MATERIALS_PROJECT_SUMMARY_URL = "https://api.materialsproject.org/materials/summary/"
CACHE_TTL_SECONDS = 7 * 86400
REQUEST_TIMEOUT_SECONDS = 15.0

_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


OFFLINE_MATERIALS: dict[str, MaterialRecord] = {
    "Si": MaterialRecord(
        formula="Si",
        name="Silicon",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=1.12,
        electron_mobility_cm2_vs=1400.0,
        hole_mobility_cm2_vs=450.0,
        saturation_velocity_cm_s=1.0e7,
        breakdown_field_mv_cm=0.3,
        relative_permittivity=11.7,
        thermal_conductivity_w_mk=148.0,
        density_g_cm3=2.33,
        effective_mass_e=0.26,
        is_metal=False,
        crystal_system="Cubic (diamond)",
        notes="Indirect bandgap at 300 K; conductivity electron effective mass ~0.26 m_e (m_t=0.19, m_l=0.98).",
    ),
    "Ge": MaterialRecord(
        formula="Ge",
        name="Germanium",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=0.66,
        electron_mobility_cm2_vs=3900.0,
        hole_mobility_cm2_vs=1900.0,
        saturation_velocity_cm_s=6.0e6,
        breakdown_field_mv_cm=0.1,
        relative_permittivity=16.0,
        thermal_conductivity_w_mk=60.0,
        density_g_cm3=5.32,
        effective_mass_e=0.12,
        is_metal=False,
        crystal_system="Cubic (diamond)",
        notes="Indirect bandgap at 300 K; high intrinsic hole mobility.",
    ),
    "GaN": MaterialRecord(
        formula="GaN",
        name="Gallium Nitride",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=3.40,
        electron_mobility_cm2_vs=1000.0,
        hole_mobility_cm2_vs=30.0,
        saturation_velocity_cm_s=2.5e7,
        breakdown_field_mv_cm=3.3,
        relative_permittivity=8.9,
        thermal_conductivity_w_mk=230.0,
        density_g_cm3=6.15,
        effective_mass_e=0.20,
        is_metal=False,
        crystal_system="Hexagonal (wurtzite)",
        notes="Direct wide bandgap; AlGaN/GaN 2DEG mobility can reach ~1500-2000 cm^2/(V*s).",
    ),
    "SiC": MaterialRecord(
        formula="SiC",
        name="Silicon Carbide (4H-SiC)",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=3.26,
        electron_mobility_cm2_vs=900.0,
        hole_mobility_cm2_vs=120.0,
        saturation_velocity_cm_s=2.0e7,
        breakdown_field_mv_cm=2.8,
        relative_permittivity=9.7,
        thermal_conductivity_w_mk=370.0,
        density_g_cm3=3.21,
        effective_mass_e=0.37,
        is_metal=False,
        crystal_system="Hexagonal (4H)",
        notes="Indirect wide bandgap power semiconductor with high thermal conductivity.",
    ),
    "GaAs": MaterialRecord(
        formula="GaAs",
        name="Gallium Arsenide",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=1.42,
        electron_mobility_cm2_vs=8500.0,
        hole_mobility_cm2_vs=400.0,
        saturation_velocity_cm_s=1.2e7,
        breakdown_field_mv_cm=0.4,
        relative_permittivity=12.9,
        thermal_conductivity_w_mk=55.0,
        density_g_cm3=5.32,
        effective_mass_e=0.067,
        is_metal=False,
        crystal_system="Cubic (zincblende)",
        notes="Direct bandgap III-V; peak velocity ~2.0e7 cm/s before intervalley scattering.",
    ),
    "InP": MaterialRecord(
        formula="InP",
        name="Indium Phosphide",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=1.34,
        electron_mobility_cm2_vs=5400.0,
        hole_mobility_cm2_vs=200.0,
        saturation_velocity_cm_s=1.0e7,
        breakdown_field_mv_cm=0.5,
        relative_permittivity=12.5,
        thermal_conductivity_w_mk=68.0,
        density_g_cm3=4.81,
        effective_mass_e=0.077,
        is_metal=False,
        crystal_system="Cubic (zincblende)",
        notes="Direct bandgap III-V widely used in high-frequency RF and telecom photonics.",
    ),
    "AlN": MaterialRecord(
        formula="AlN",
        name="Aluminum Nitride",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=6.20,
        electron_mobility_cm2_vs=300.0,
        hole_mobility_cm2_vs=14.0,
        saturation_velocity_cm_s=1.4e7,
        breakdown_field_mv_cm=11.7,
        relative_permittivity=8.5,
        thermal_conductivity_w_mk=285.0,
        density_g_cm3=3.26,
        effective_mass_e=0.40,
        is_metal=False,
        crystal_system="Hexagonal (wurtzite)",
        notes="Ultra-wide direct bandgap semiconductor/dielectric with very high breakdown field.",
    ),
    "MoS2": MaterialRecord(
        formula="MoS2",
        name="Molybdenum Disulfide (2H / monolayer ref)",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=1.80,
        electron_mobility_cm2_vs=50.0,
        hole_mobility_cm2_vs=20.0,
        saturation_velocity_cm_s=3.5e6,
        breakdown_field_mv_cm=1.5,
        relative_permittivity=4.2,
        thermal_conductivity_w_mk=34.5,
        density_g_cm3=5.06,
        effective_mass_e=0.45,
        is_metal=False,
        crystal_system="Hexagonal (2H layered)",
        notes="Monolayer direct gap ~1.8 eV (bulk indirect ~1.29 eV); typical 300 K FET mobility ~50 cm^2/(V*s), phonon limit ~410 cm^2/(V*s); out-of-plane eps_r ~4.2.",
    ),
    "WS2": MaterialRecord(
        formula="WS2",
        name="Tungsten Disulfide (2H / monolayer ref)",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=2.00,
        electron_mobility_cm2_vs=80.0,
        hole_mobility_cm2_vs=50.0,
        saturation_velocity_cm_s=4.0e6,
        breakdown_field_mv_cm=1.8,
        relative_permittivity=4.1,
        thermal_conductivity_w_mk=32.0,
        density_g_cm3=7.50,
        effective_mass_e=0.31,
        is_metal=False,
        crystal_system="Hexagonal (2H layered)",
        notes="Monolayer direct gap ~2.0 eV (bulk indirect ~1.35 eV); lighter electron effective mass than MoS2.",
    ),
    "WSe2": MaterialRecord(
        formula="WSe2",
        name="Tungsten Diselenide (2H / monolayer ref)",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=1.65,
        electron_mobility_cm2_vs=100.0,
        hole_mobility_cm2_vs=180.0,
        saturation_velocity_cm_s=3.0e6,
        breakdown_field_mv_cm=1.5,
        relative_permittivity=4.5,
        thermal_conductivity_w_mk=25.0,
        density_g_cm3=9.32,
        effective_mass_e=0.34,
        is_metal=False,
        crystal_system="Hexagonal (2H layered)",
        notes="Monolayer direct gap ~1.65 eV (bulk indirect ~1.20 eV); strong ambipolar/p-type transport.",
    ),
    "Graphene": MaterialRecord(
        formula="Graphene",
        name="Graphene (monolayer)",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=0.0,
        electron_mobility_cm2_vs=15000.0,
        hole_mobility_cm2_vs=15000.0,
        saturation_velocity_cm_s=4.0e7,
        breakdown_field_mv_cm=None,
        relative_permittivity=None,
        thermal_conductivity_w_mk=3000.0,
        density_g_cm3=2.27,
        effective_mass_e=0.0,
        is_metal=True,
        crystal_system="Hexagonal (2D honeycomb)",
        notes="Zero-bandgap Dirac semimetal (v_F ~1e8 cm/s); mobility ~1.5e4 on SiO2, >1e5 cm^2/(V*s) when hBN-encapsulated.",
    ),
    "hBN": MaterialRecord(
        formula="hBN",
        name="Hexagonal Boron Nitride",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=5.95,
        electron_mobility_cm2_vs=None,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=10.0,
        relative_permittivity=3.9,
        thermal_conductivity_w_mk=400.0,
        density_g_cm3=2.10,
        effective_mass_e=None,
        is_metal=False,
        crystal_system="Hexagonal (layered)",
        notes="Atomically flat 2D dielectric substrate; out-of-plane eps_r ~3.9 (in-plane ~6.9), high in-plane thermal conductivity.",
    ),
    "Cu": MaterialRecord(
        formula="Cu",
        name="Copper",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=0.0,
        electron_mobility_cm2_vs=43.0,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=None,
        relative_permittivity=None,
        thermal_conductivity_w_mk=401.0,
        density_g_cm3=8.96,
        effective_mass_e=1.01,
        is_metal=True,
        crystal_system="Cubic (FCC)",
        notes="Low-resistivity interconnect metal (~1.68 uOhm*cm at 300 K).",
    ),
    "Al": MaterialRecord(
        formula="Al",
        name="Aluminum",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=0.0,
        electron_mobility_cm2_vs=13.0,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=None,
        relative_permittivity=None,
        thermal_conductivity_w_mk=237.0,
        density_g_cm3=2.70,
        effective_mass_e=1.48,
        is_metal=True,
        crystal_system="Cubic (FCC)",
        notes="Lightweight interconnect/contact metal (~2.65 uOhm*cm at 300 K).",
    ),
    "Au": MaterialRecord(
        formula="Au",
        name="Gold",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=0.0,
        electron_mobility_cm2_vs=48.0,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=None,
        relative_permittivity=None,
        thermal_conductivity_w_mk=318.0,
        density_g_cm3=19.30,
        effective_mass_e=1.10,
        is_metal=True,
        crystal_system="Cubic (FCC)",
        notes="Oxidation-resistant noble metal contact (~2.21 uOhm*cm at 300 K).",
    ),
    "TiN": MaterialRecord(
        formula="TiN",
        name="Titanium Nitride",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=0.0,
        electron_mobility_cm2_vs=None,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=None,
        relative_permittivity=None,
        thermal_conductivity_w_mk=19.2,
        density_g_cm3=5.40,
        effective_mass_e=None,
        is_metal=True,
        crystal_system="Cubic (rocksalt)",
        notes="CMOS-compatible diffusion barrier and work-function metal gate (~20-100 uOhm*cm).",
    ),
    "SiO2": MaterialRecord(
        formula="SiO2",
        name="Silicon Dioxide (amorphous thermal)",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=9.0,
        electron_mobility_cm2_vs=None,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=10.0,
        relative_permittivity=3.9,
        thermal_conductivity_w_mk=1.4,
        density_g_cm3=2.20,
        effective_mass_e=0.50,
        is_metal=False,
        crystal_system="Amorphous",
        notes="Standard gate/field dielectric; electron tunneling effective mass ~0.50 m_e.",
    ),
    "HfO2": MaterialRecord(
        formula="HfO2",
        name="Hafnium Dioxide",
        source=SourceType.MATERIALS_FALLBACK,
        band_gap_ev=5.7,
        electron_mobility_cm2_vs=None,
        hole_mobility_cm2_vs=None,
        saturation_velocity_cm_s=None,
        breakdown_field_mv_cm=5.0,
        relative_permittivity=25.0,
        thermal_conductivity_w_mk=1.1,
        density_g_cm3=9.68,
        effective_mass_e=0.18,
        is_metal=False,
        crystal_system="Monoclinic",
        notes="High-k CMOS gate dielectric (eps_r ~20-25 depending on phase); tunneling effective mass ~0.18 m_e.",
    ),
}

_OFFLINE_INDEX: dict[str, str] = {key.lower(): key for key in OFFLINE_MATERIALS}


def _normalize_formula(formula: str) -> str:
    return formula.strip().translate(_SUBSCRIPT_MAP)


def _cache_key(formula: str) -> str:
    digest = hashlib.sha256(formula.strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"materials_project:v1:{digest}"


def _build_user_agent() -> str:
    email = os.environ.get("NEUROX_OPENALEX_EMAIL", "").strip()
    if email:
        return f"neurox-mcp/0.1 (scientific discovery MCP; mailto:{email})"
    return "neurox-mcp/0.1 (scientific discovery MCP)"


def _format_material_summary(record: MaterialRecord) -> str:
    parts: list[str] = []
    if record.material_id:
        parts.append(f"ID: {record.material_id}")
    if record.band_gap_ev is not None:
        parts.append(f"Eg: {record.band_gap_ev} eV")
    if record.electron_mobility_cm2_vs is not None:
        parts.append(f"mu_e: {record.electron_mobility_cm2_vs} cm^2/(V*s)")
    if record.hole_mobility_cm2_vs is not None:
        parts.append(f"mu_h: {record.hole_mobility_cm2_vs} cm^2/(V*s)")
    if record.saturation_velocity_cm_s is not None:
        parts.append(f"v_sat: {record.saturation_velocity_cm_s:.2e} cm/s")
    if record.breakdown_field_mv_cm is not None:
        parts.append(f"E_br: {record.breakdown_field_mv_cm} MV/cm")
    if record.relative_permittivity is not None:
        parts.append(f"eps_r: {record.relative_permittivity}")
    if record.thermal_conductivity_w_mk is not None:
        parts.append(f"k: {record.thermal_conductivity_w_mk} W/(m*K)")
    if record.density_g_cm3 is not None:
        parts.append(f"density: {record.density_g_cm3} g/cm^3")
    if record.effective_mass_e is not None:
        parts.append(f"m_e*: {record.effective_mass_e} m_e")
    if record.energy_above_hull_ev_atom is not None:
        parts.append(f"E_hull: {record.energy_above_hull_ev_atom:.4f} eV/atom")
    if record.crystal_system:
        parts.append(f"crystal: {record.crystal_system}")
    if record.notes:
        parts.append(record.notes)
    return "; ".join(parts)


def _record_to_source(
    record: MaterialRecord,
    query: str,
    *,
    fallback_reason: str | None = None,
) -> GroundingSource:
    is_mp = record.source == SourceType.MATERIALS_PROJECT
    source_id = record.material_id if (is_mp and record.material_id) else f"offline:{record.formula}"
    url = (
        f"https://next-gen.materialsproject.org/materials/{record.material_id}"
        if (is_mp and record.material_id)
        else None
    )
    metadata: dict[str, Any] = record.model_dump(mode="json", exclude={"raw"})
    if fallback_reason:
        metadata["fallback_reason"] = fallback_reason

    return GroundingSource(
        source_type=record.source,
        source_id=source_id,
        title=f"{record.formula} — {record.name}" + ("" if is_mp else " (offline reference)"),
        url=url,
        summary=_format_material_summary(record),
        query=query,
        metadata=metadata,
    )


def _load_cached_entry(cached: Any) -> tuple[MaterialRecord, GroundingSource] | None:
    if not isinstance(cached, dict):
        return None
    if not isinstance(cached.get("record"), dict) or not isinstance(cached.get("source"), dict):
        return None
    try:
        record = MaterialRecord.model_validate(cached["record"])
        source = GroundingSource.model_validate(cached["source"])
        return record, source
    except Exception:
        return None


def _pick_most_stable(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [item for item in items if isinstance(item, dict)]
    if not valid:
        return None

    def _hull_key(item: dict[str, Any]) -> float:
        hull = item.get("energy_above_hull")
        if isinstance(hull, (int, float)) and not isinstance(hull, bool):
            return float(hull)
        return float("inf")

    return min(valid, key=_hull_key)


def _parse_mp_record(item: dict[str, Any], fallback_formula: str) -> MaterialRecord:
    symmetry = item.get("symmetry")
    crystal_system = symmetry.get("crystal_system") if isinstance(symmetry, dict) else None
    formula = item.get("formula_pretty")
    resolved_formula = formula if isinstance(formula, str) and formula.strip() else fallback_formula
    material_id = item.get("material_id")

    return MaterialRecord(
        formula=resolved_formula,
        name=f"{resolved_formula} (Materials Project)",
        source=SourceType.MATERIALS_PROJECT,
        material_id=material_id if isinstance(material_id, str) else None,
        band_gap_ev=float(item["band_gap"]) if isinstance(item.get("band_gap"), (int, float)) and not isinstance(item.get("band_gap"), bool) else None,
        density_g_cm3=float(item["density"]) if isinstance(item.get("density"), (int, float)) and not isinstance(item.get("density"), bool) else None,
        formation_energy_ev_atom=float(item["formation_energy_per_atom"]) if isinstance(item.get("formation_energy_per_atom"), (int, float)) and not isinstance(item.get("formation_energy_per_atom"), bool) else None,
        energy_above_hull_ev_atom=float(item["energy_above_hull"]) if isinstance(item.get("energy_above_hull"), (int, float)) and not isinstance(item.get("energy_above_hull"), bool) else None,
        is_metal=item["is_metal"] if isinstance(item.get("is_metal"), bool) else None,
        crystal_system=str(crystal_system) if crystal_system is not None else None,
        notes="Retrieved from Materials Project summary endpoint (DFT baseline; transport/breakdown fields not provided by summary API).",
        raw=item,
    )


def _get_offline_record(formula: str) -> MaterialRecord | None:
    canonical = _OFFLINE_INDEX.get(formula.lower())
    if canonical is None:
        return None
    return OFFLINE_MATERIALS[canonical].model_copy(deep=True)


async def lookup_materials(
    formulas: list[str],
    *,
    api_key: str | None = None,
    db: Any | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[MaterialRecord], list[GroundingSource], int]:
    """Lookup materials via Materials Project v2 API with offline semiconductor/metal fallback."""
    if not formulas:
        return [], [], 0

    raw_key = api_key if api_key is not None else os.environ.get("MP_API_KEY", "")
    resolved_api_key = raw_key.strip() or None

    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_formula in formulas:
        norm = _normalize_formula(raw_formula)
        if not norm:
            continue
        key = norm.lower()
        if key in seen:
            continue
        seen.add(key)
        canonical = _OFFLINE_INDEX.get(key, norm)
        deduped.append((raw_formula.strip(), canonical))

    if not deduped:
        return [], [], 0

    records: list[MaterialRecord] = []
    sources: list[GroundingSource] = []
    cache_hits = 0

    if not resolved_api_key:
        for raw_formula, canonical in deduped:
            offline = _get_offline_record(canonical)
            if offline is not None:
                records.append(offline)
                sources.append(
                    _record_to_source(offline, raw_formula, fallback_reason="MP_API_KEY not configured")
                )
        return records, sources, cache_hits

    headers = {
        "X-API-KEY": resolved_api_key,
        "User-Agent": _build_user_agent(),
    }

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers=headers,
        transport=transport,
    ) as client:
        for raw_formula, canonical in deduped:
            cache_key = _cache_key(canonical)
            if db is not None:
                cached = db.cache_get(cache_key)
                loaded = _load_cached_entry(cached)
                if loaded is not None:
                    rec, src = loaded
                    records.append(rec)
                    sources.append(src)
                    cache_hits += 1
                    continue

            fallback_reason: str | None = None
            mp_record: MaterialRecord | None = None
            request_url = MATERIALS_PROJECT_SUMMARY_URL
            try:
                resp = await client.get(
                    MATERIALS_PROJECT_SUMMARY_URL,
                    params={
                        "formula": canonical,
                        "_fields": "material_id,formula_pretty,band_gap,formation_energy_per_atom,energy_above_hull,is_metal,density,symmetry",
                        "_limit": 3,
                    },
                )
                request_url = str(resp.request.url)
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data", []) if isinstance(payload, dict) else []
                chosen = _pick_most_stable(data) if isinstance(data, list) else None
                if chosen is not None:
                    mp_record = _parse_mp_record(chosen, canonical)
                else:
                    fallback_reason = f"Materials Project returned no entries for {canonical}"
            except (httpx.HTTPError, ValueError) as exc:
                fallback_reason = f"Materials Project request failed: {exc}"

            if mp_record is not None:
                src = _record_to_source(mp_record, raw_formula)
                records.append(mp_record)
                sources.append(src)
                if db is not None:
                    db.cache_set(
                        cache_key,
                        source=SourceType.MATERIALS_PROJECT.value,
                        request_url=request_url,
                        response_data={
                            "record": mp_record.model_dump(mode="json"),
                            "source": src.model_dump(mode="json"),
                        },
                        ttl_seconds=CACHE_TTL_SECONDS,
                    )
            else:
                offline = _get_offline_record(canonical)
                if offline is not None:
                    records.append(offline)
                    sources.append(
                        _record_to_source(offline, raw_formula, fallback_reason=fallback_reason)
                    )

    return records, sources, cache_hits
