"""Verified, versioned offline engineering standards database (v1.0.0).

Covers two core material domains:
  1. 10 Structural / Aerospace / Energy Alloys (temperature-indexed curves).
  2. 6 Semiconductor / Electronic Materials.

Values represent nominal engineering reference data from public standards,
handbooks, and peer-reviewed datasheets suitable for preliminary design sweeps
and verification cross-checks. Always confirm flight- or code-stamped minimums
against official procurement specifications for final certification.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

STANDARDS_DB_VERSION = "1.0.0"

_NORM_RE = re.compile(r"[^a-z0-9]+")

# Each alloy carries scalar baseline metadata plus a temperature-indexed curve
# sorted by ascending T_K.
ALLOYS: dict[str, dict[str, Any]] = {
    "316L_SS": {
        "name": "316L_SS",
        "category": "alloy",
        "description": "Low-carbon austenitic stainless steel (UNS S31603)",
        "rho_kgm3": 8000.0,
        "nu": 0.29,
        "T_max_reusable_K": 1000.0,
        "source_id": "STD:ASME_BPVC_II_D_316L",
        "standard_ref": "ASME BPVC Section II Part D / ASTM A240 (UNS S31603)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 14.0, "E_GPa": 195.0, "alpha_1e6K": 16.0, "S_y_MPa": 205.0, "S_allow_100k_MPa": 115.0},
            {"T_K": 500.0, "k_WmK": 17.5, "E_GPa": 182.0, "alpha_1e6K": 17.2, "S_y_MPa": 152.0, "S_allow_100k_MPa": 102.0},
            {"T_K": 700.0, "k_WmK": 20.5, "E_GPa": 168.0, "alpha_1e6K": 18.0, "S_y_MPa": 124.0, "S_allow_100k_MPa": 95.0},
            {"T_K": 900.0, "k_WmK": 23.2, "E_GPa": 151.0, "alpha_1e6K": 18.7, "S_y_MPa": 108.0, "S_allow_100k_MPa": 54.0},
            {"T_K": 1000.0, "k_WmK": 24.5, "E_GPa": 141.0, "alpha_1e6K": 19.0, "S_y_MPa": 96.0, "S_allow_100k_MPa": 26.0},
        ],
    },
    "Inconel_617": {
        "name": "Inconel_617",
        "category": "alloy",
        "description": "Ni-Cr-Co-Mo solid-solution superalloy (UNS N06617)",
        "rho_kgm3": 8360.0,
        "nu": 0.30,
        "T_max_reusable_K": 1255.0,
        "source_id": "STD:ASME_CC_2475_IN617",
        "standard_ref": "ASME Code Case 2475 / Special Metals SMC-029 (UNS N06617)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 13.4, "E_GPa": 211.0, "alpha_1e6K": 11.6, "S_y_MPa": 322.0, "S_allow_100k_MPa": 161.0},
            {"T_K": 600.0, "k_WmK": 18.4, "E_GPa": 191.0, "alpha_1e6K": 13.2, "S_y_MPa": 245.0, "S_allow_100k_MPa": 148.0},
            {"T_K": 800.0, "k_WmK": 21.5, "E_GPa": 176.0, "alpha_1e6K": 14.1, "S_y_MPa": 220.0, "S_allow_100k_MPa": 138.0},
            {"T_K": 1000.0, "k_WmK": 24.4, "E_GPa": 160.0, "alpha_1e6K": 15.0, "S_y_MPa": 202.0, "S_allow_100k_MPa": 74.0},
            {"T_K": 1200.0, "k_WmK": 27.6, "E_GPa": 141.0, "alpha_1e6K": 15.9, "S_y_MPa": 145.0, "S_allow_100k_MPa": 24.0},
            {"T_K": 1255.0, "k_WmK": 28.5, "E_GPa": 135.0, "alpha_1e6K": 16.2, "S_y_MPa": 125.0, "S_allow_100k_MPa": 16.0},
        ],
    },
    "Haynes_282": {
        "name": "Haynes_282",
        "category": "alloy",
        "description": "Gamma-prime strengthened Ni-Cr-Co-Mo superalloy (UNS N07208)",
        "rho_kgm3": 8270.0,
        "nu": 0.31,
        "T_max_reusable_K": 1144.0,
        "source_id": "STD:HAYNES_282_H3173",
        "standard_ref": "Haynes International H-3173 / AMS 5951 (UNS N07208)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 10.3, "E_GPa": 217.0, "alpha_1e6K": 12.1, "S_y_MPa": 715.0, "S_allow_100k_MPa": 470.0},
            {"T_K": 600.0, "k_WmK": 15.8, "E_GPa": 197.0, "alpha_1e6K": 13.4, "S_y_MPa": 635.0, "S_allow_100k_MPa": 420.0},
            {"T_K": 800.0, "k_WmK": 19.6, "E_GPa": 182.0, "alpha_1e6K": 14.3, "S_y_MPa": 605.0, "S_allow_100k_MPa": 385.0},
            {"T_K": 1000.0, "k_WmK": 23.2, "E_GPa": 166.0, "alpha_1e6K": 15.2, "S_y_MPa": 570.0, "S_allow_100k_MPa": 195.0},
            {"T_K": 1144.0, "k_WmK": 25.8, "E_GPa": 152.0, "alpha_1e6K": 15.9, "S_y_MPa": 410.0, "S_allow_100k_MPa": 68.0},
        ],
    },
    "Inconel_718": {
        "name": "Inconel_718",
        "category": "alloy",
        "description": "Precipitation-hardened Ni-Cr-Fe-Nb superalloy (UNS N07718)",
        "rho_kgm3": 8190.0,
        "nu": 0.29,
        "T_max_reusable_K": 923.0,
        "source_id": "STD:AMS_5662_IN718",
        "standard_ref": "AMS 5662 / MMPDS-14 Table 6.3.5 (UNS N07718)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 11.4, "E_GPa": 200.0, "alpha_1e6K": 13.0, "S_y_MPa": 1034.0, "S_allow_100k_MPa": 690.0},
            {"T_K": 500.0, "k_WmK": 14.8, "E_GPa": 188.0, "alpha_1e6K": 13.9, "S_y_MPa": 955.0, "S_allow_100k_MPa": 635.0},
            {"T_K": 700.0, "k_WmK": 18.1, "E_GPa": 175.0, "alpha_1e6K": 14.7, "S_y_MPa": 895.0, "S_allow_100k_MPa": 595.0},
            {"T_K": 900.0, "k_WmK": 21.3, "E_GPa": 160.0, "alpha_1e6K": 15.5, "S_y_MPa": 815.0, "S_allow_100k_MPa": 360.0},
            {"T_K": 923.0, "k_WmK": 21.7, "E_GPa": 157.0, "alpha_1e6K": 15.6, "S_y_MPa": 780.0, "S_allow_100k_MPa": 290.0},
        ],
    },
    "GRCop_42": {
        "name": "GRCop_42",
        "category": "alloy",
        "description": "Dispersion-strengthened Cu-4Cr-2Nb rocket combustion liner alloy",
        "rho_kgm3": 8890.0,
        "nu": 0.34,
        "T_max_reusable_K": 973.0,
        "source_id": "STD:NASA_TM_2019_220143_GRCOP42",
        "standard_ref": "NASA TM-2019-220143 / Gradl et al. (Cu-4 at.% Cr-2 at.% Nb)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 325.0, "E_GPa": 124.0, "alpha_1e6K": 16.4, "S_y_MPa": 265.0, "S_allow_100k_MPa": 170.0},
            {"T_K": 500.0, "k_WmK": 318.0, "E_GPa": 115.0, "alpha_1e6K": 17.5, "S_y_MPa": 210.0, "S_allow_100k_MPa": 120.0},
            {"T_K": 700.0, "k_WmK": 308.0, "E_GPa": 103.0, "alpha_1e6K": 18.6, "S_y_MPa": 155.0, "S_allow_100k_MPa": 68.0},
            {"T_K": 900.0, "k_WmK": 295.0, "E_GPa": 89.0, "alpha_1e6K": 19.6, "S_y_MPa": 95.0, "S_allow_100k_MPa": 32.0},
            {"T_K": 973.0, "k_WmK": 290.0, "E_GPa": 84.0, "alpha_1e6K": 20.0, "S_y_MPa": 72.0, "S_allow_100k_MPa": 22.0},
        ],
    },
    "GRCop_84": {
        "name": "GRCop_84",
        "category": "alloy",
        "description": "Dispersion-strengthened Cu-8Cr-4Nb rocket combustion liner alloy",
        "rho_kgm3": 8760.0,
        "nu": 0.34,
        "T_max_reusable_K": 1023.0,
        "source_id": "STD:NASA_TM_2015_218956_GRCOP84",
        "standard_ref": "NASA TM-2015-218956 / Ellis (Cu-8 at.% Cr-4 at.% Nb)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 298.0, "E_GPa": 130.0, "alpha_1e6K": 15.6, "S_y_MPa": 310.0, "S_allow_100k_MPa": 205.0},
            {"T_K": 500.0, "k_WmK": 292.0, "E_GPa": 120.0, "alpha_1e6K": 16.7, "S_y_MPa": 250.0, "S_allow_100k_MPa": 148.0},
            {"T_K": 700.0, "k_WmK": 284.0, "E_GPa": 109.0, "alpha_1e6K": 17.8, "S_y_MPa": 185.0, "S_allow_100k_MPa": 88.0},
            {"T_K": 900.0, "k_WmK": 274.0, "E_GPa": 95.0, "alpha_1e6K": 18.8, "S_y_MPa": 118.0, "S_allow_100k_MPa": 42.0},
            {"T_K": 1023.0, "k_WmK": 267.0, "E_GPa": 86.0, "alpha_1e6K": 19.4, "S_y_MPa": 82.0, "S_allow_100k_MPa": 26.0},
        ],
    },
    "CuCrZr": {
        "name": "CuCrZr",
        "category": "alloy",
        "description": "Precipitation-hardened Cu-1Cr-0.1Zr high-heat-flux alloy (CW106C)",
        "rho_kgm3": 8910.0,
        "nu": 0.33,
        "T_max_reusable_K": 750.0,
        "source_id": "STD:ITER_MPH_CUCRZR",
        "standard_ref": "ITER Materials Properties Handbook / EN CW106C",
        "curve": [
            {"T_K": 293.0, "k_WmK": 320.0, "E_GPa": 128.0, "alpha_1e6K": 16.7, "S_y_MPa": 340.0, "S_allow_100k_MPa": 210.0},
            {"T_K": 473.0, "k_WmK": 335.0, "E_GPa": 120.0, "alpha_1e6K": 17.4, "S_y_MPa": 295.0, "S_allow_100k_MPa": 170.0},
            {"T_K": 623.0, "k_WmK": 330.0, "E_GPa": 111.0, "alpha_1e6K": 18.2, "S_y_MPa": 240.0, "S_allow_100k_MPa": 105.0},
            {"T_K": 750.0, "k_WmK": 318.0, "E_GPa": 101.0, "alpha_1e6K": 19.0, "S_y_MPa": 160.0, "S_allow_100k_MPa": 48.0},
        ],
    },
    "Ti_6Al_4V": {
        "name": "Ti_6Al_4V",
        "category": "alloy",
        "description": "Alpha-beta titanium alloy Grade 5 annealed (AMS 4928)",
        "rho_kgm3": 4430.0,
        "nu": 0.34,
        "T_max_reusable_K": 623.0,
        "source_id": "STD:AMS_4928_TI64",
        "standard_ref": "AMS 4928 / MMPDS-14 Table 5.4.1 (Ti-6Al-4V Grade 5)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 6.7, "E_GPa": 114.0, "alpha_1e6K": 8.6, "S_y_MPa": 880.0, "S_allow_100k_MPa": 585.0},
            {"T_K": 450.0, "k_WmK": 8.5, "E_GPa": 106.0, "alpha_1e6K": 9.1, "S_y_MPa": 715.0, "S_allow_100k_MPa": 475.0},
            {"T_K": 623.0, "k_WmK": 10.6, "E_GPa": 96.0, "alpha_1e6K": 9.6, "S_y_MPa": 585.0, "S_allow_100k_MPa": 340.0},
        ],
    },
    "Al_6061_T6": {
        "name": "Al_6061_T6",
        "category": "alloy",
        "description": "Precipitation-hardened Al-Mg-Si structural alloy (UNS A96061)",
        "rho_kgm3": 2700.0,
        "nu": 0.33,
        "T_max_reusable_K": 423.0,
        "source_id": "STD:AMS_4027_AL6061T6",
        "standard_ref": "AMS 4027 / MMPDS-14 Table 3.6.2 (6061-T6)",
        "curve": [
            {"T_K": 293.0, "k_WmK": 167.0, "E_GPa": 68.9, "alpha_1e6K": 23.6, "S_y_MPa": 276.0, "S_allow_100k_MPa": 180.0},
            {"T_K": 373.0, "k_WmK": 173.0, "E_GPa": 65.5, "alpha_1e6K": 24.4, "S_y_MPa": 248.0, "S_allow_100k_MPa": 152.0},
            {"T_K": 423.0, "k_WmK": 177.0, "E_GPa": 62.0, "alpha_1e6K": 25.0, "S_y_MPa": 185.0, "S_allow_100k_MPa": 92.0},
        ],
    },
    "SiC_CVD": {
        "name": "SiC_CVD",
        "category": "alloy",
        "description": "Chemical vapor deposited beta silicon carbide ceramic structural material",
        "rho_kgm3": 3210.0,
        "nu": 0.21,
        "T_max_reusable_K": 1873.0,
        "source_id": "STD:CVD_SIC_DATASHEET",
        "standard_ref": "Rohm & Haas / Dow CVD Silicon Carbide Technical Bulletin",
        "curve": [
            {"T_K": 293.0, "k_WmK": 250.0, "E_GPa": 466.0, "alpha_1e6K": 2.4, "S_y_MPa": 450.0, "S_allow_100k_MPa": 250.0},
            {"T_K": 700.0, "k_WmK": 120.0, "E_GPa": 455.0, "alpha_1e6K": 3.8, "S_y_MPa": 450.0, "S_allow_100k_MPa": 250.0},
            {"T_K": 1200.0, "k_WmK": 68.0, "E_GPa": 440.0, "alpha_1e6K": 4.6, "S_y_MPa": 430.0, "S_allow_100k_MPa": 230.0},
            {"T_K": 1600.0, "k_WmK": 48.0, "E_GPa": 422.0, "alpha_1e6K": 5.0, "S_y_MPa": 395.0, "S_allow_100k_MPa": 190.0},
            {"T_K": 1873.0, "k_WmK": 40.0, "E_GPa": 405.0, "alpha_1e6K": 5.2, "S_y_MPa": 350.0, "S_allow_100k_MPa": 150.0},
        ],
    },
}

SEMICONDUCTORS: dict[str, dict[str, Any]] = {
    "Si": {
        "name": "Si",
        "category": "semiconductor",
        "description": "Crystalline silicon (300 K intrinsic/bulk baseline)",
        "Eg_eV": 1.12,
        "mu_e_cm2_Vs": 1400.0,
        "mu_h_cm2_Vs": 450.0,
        "v_sat_cm_s": 1.0e7,
        "k_WmK": 148.0,
        "eps_r": 11.7,
        "E_crit_MVcm": 0.30,
        "rho_kgm3": 2329.0,
        "source_id": "STD:IOFFE_NSM_SI",
        "standard_ref": "Ioffe NSM Archive / Sze & Ng, Physics of Semiconductor Devices",
    },
    "GaN": {
        "name": "GaN",
        "category": "semiconductor",
        "description": "Wurtzite gallium nitride (300 K)",
        "Eg_eV": 3.40,
        "mu_e_cm2_Vs": 1000.0,
        "mu_h_cm2_Vs": 200.0,
        "v_sat_cm_s": 2.5e7,
        "k_WmK": 130.0,
        "eps_r": 9.0,
        "E_crit_MVcm": 3.30,
        "rho_kgm3": 6150.0,
        "source_id": "STD:IOFFE_NSM_GAN",
        "standard_ref": "Ioffe NSM Archive / Baliga, Fundamentals of Power Semiconductor Devices",
    },
    "SiC_4H": {
        "name": "SiC_4H",
        "category": "semiconductor",
        "description": "4H-polytype silicon carbide (300 K, c-axis/basal nominal)",
        "Eg_eV": 3.26,
        "mu_e_cm2_Vs": 950.0,
        "mu_h_cm2_Vs": 115.0,
        "v_sat_cm_s": 2.0e7,
        "k_WmK": 370.0,
        "eps_r": 9.7,
        "E_crit_MVcm": 2.80,
        "rho_kgm3": 3211.0,
        "source_id": "STD:IOFFE_NSM_SIC4H",
        "standard_ref": "Ioffe NSM Archive / Wolfspeed 4H-SiC Material Reference",
    },
    "MoS2_monolayer": {
        "name": "MoS2_monolayer",
        "category": "semiconductor",
        "description": "Single-layer 2H-MoS2 direct-gap 2D channel (300 K)",
        "Eg_eV": 1.85,
        "mu_e_cm2_Vs": 60.0,
        "mu_h_cm2_Vs": 10.0,
        "v_sat_cm_s": 3.4e6,
        "k_WmK": 34.5,
        "eps_r": 4.0,
        "E_crit_MVcm": 3.00,
        "rho_kgm3": 5060.0,
        "source_id": "STD:MOS2_1L_REF",
        "standard_ref": "Radisavljevic et al. Nat. Nanotech. 2011; Mak et al. PRL 2010",
    },
    "Cu_interconnect": {
        "name": "Cu_interconnect",
        "category": "semiconductor",
        "description": "High-purity electroplated copper metallization (300 K)",
        "Eg_eV": 0.0,
        "mu_e_cm2_Vs": 43.0,
        "mu_h_cm2_Vs": 0.0,
        "v_sat_cm_s": None,
        "k_WmK": 401.0,
        "eps_r": 1.0,
        "E_crit_MVcm": 0.0,
        "rho_kgm3": 8960.0,
        "resistivity_uohm_cm": 1.68,
        "source_id": "STD:NIST_CU_INTERCONNECT",
        "standard_ref": "NIST / CRC Handbook of Chemistry and Physics (OFHC Cu, 300 K)",
    },
    "HfO2": {
        "name": "HfO2",
        "category": "semiconductor",
        "description": "Amorphous/monoclinic high-k hafnium dioxide gate dielectric (300 K)",
        "Eg_eV": 5.70,
        "mu_e_cm2_Vs": 0.0,
        "mu_h_cm2_Vs": 0.0,
        "v_sat_cm_s": None,
        "k_WmK": 1.1,
        "eps_r": 20.0,
        "E_crit_MVcm": 5.00,
        "rho_kgm3": 9680.0,
        "source_id": "STD:HFO2_HIGHK_REF",
        "standard_ref": "Robertson, Eur. Phys. J. Appl. Phys. 2004; Wilk et al. JAP 2001",
    },
}

_ALL_RECORDS: dict[str, dict[str, Any]] = {**ALLOYS, **SEMICONDUCTORS}

_ALIAS_MAP: dict[str, str] = {}
for _key in _ALL_RECORDS:
    _ALIAS_MAP[_NORM_RE.sub("", _key.lower())] = _key

_EXTRA_ALIASES: dict[str, str] = {
    "316l": "316L_SS",
    "ss316l": "316L_SS",
    "in617": "Inconel_617",
    "in718": "Inconel_718",
    "h282": "Haynes_282",
    "4hsic": "SiC_4H",
    "mos2": "MoS2_monolayer",
    "cu": "Cu_interconnect",
    "ti64": "Ti_6Al_4V",
    "al6061": "Al_6061_T6",
    "sic": "SiC_CVD",
    "cucrzr": "CuCrZr",
}
_ALIAS_MAP.update(_EXTRA_ALIASES)


def list_materials() -> dict[str, Any]:
    """Return all available materials grouped by domain category."""
    return {
        "version": STANDARDS_DB_VERSION,
        "alloys": sorted(ALLOYS.keys()),
        "semiconductors": sorted(SEMICONDUCTORS.keys()),
        "total": len(_ALL_RECORDS),
    }


def resolve_material_key(name: str) -> str | None:
    """Resolve a user-supplied material name to its canonical key."""
    if not isinstance(name, str):
        return None
    norm = _NORM_RE.sub("", name.strip().lower())
    return _ALIAS_MAP.get(norm)


def all_standard_source_ids() -> list[str]:
    """Return all curated ``source_id`` tokens defined in ``standards_db``."""
    ids = {str(rec["source_id"]) for rec in _ALL_RECORDS.values() if rec.get("source_id")}
    return sorted(ids)


def _interpolate_curve(curve: list[dict[str, float]], T_K: float) -> tuple[dict[str, float], bool]:
    """Linearly interpolate a temperature-indexed property curve sorted by ``T_K``."""
    pts = sorted(curve, key=lambda row: float(row["T_K"]))
    t_min = float(pts[0]["T_K"])
    t_max = float(pts[-1]["T_K"])
    out_of_range = T_K < t_min or T_K > t_max
    t_clamped = max(t_min, min(t_max, float(T_K)))

    if t_clamped <= t_min:
        return dict(pts[0]), out_of_range
    if t_clamped >= t_max:
        return dict(pts[-1]), out_of_range

    for idx in range(len(pts) - 1):
        lo = pts[idx]
        hi = pts[idx + 1]
        t0 = float(lo["T_K"])
        t1 = float(hi["T_K"])
        if t0 <= t_clamped <= t1:
            frac = (t_clamped - t0) / max(t1 - t0, 1e-12)
            interp: dict[str, float] = {"T_K": float(t_clamped)}
            for k in lo:
                if k == "T_K":
                    continue
                interp[k] = round(float(lo[k]) + frac * (float(hi[k]) - float(lo[k])), 6)
            return interp, out_of_range
    return dict(pts[-1]), out_of_range


def lookup_material(name: str, T_K: float | None = None) -> dict[str, Any]:
    """Lookup a material record by name, optionally interpolating at ``T_K``."""
    clean = str(name or "").strip()
    if clean.lower() == "list":
        return {"ok": True, **list_materials()}

    key = resolve_material_key(clean)
    if key is None:
        return {
            "ok": False,
            "error": f"Unknown material {name!r}. Call with name='list' to see available materials.",
            "available": list_materials(),
        }

    record = dict(_ALL_RECORDS[key])
    result: dict[str, Any] = {
        "ok": True,
        "version": STANDARDS_DB_VERSION,
        "material": record,
        "source_id": record["source_id"],
        "standard_ref": record["standard_ref"],
    }
    if T_K is not None and "curve" in record:
        t_val = float(T_K)
        interp, out_of_range = _interpolate_curve(record["curve"], t_val)
        result["requested_T_K"] = t_val
        result["interpolated"] = interp
        result["out_of_range"] = out_of_range
        result["exceeds_T_max_reusable"] = t_val > float(record["T_max_reusable_K"])
    elif T_K is not None:
        result["requested_T_K"] = float(T_K)
        result["note"] = "Semiconductor entry provides 300 K nominal reference properties."
    return result


def export_standards_json(path: Path) -> Path:
    """Write the complete standards DB as JSON for sandbox access via ``NEUROX_STANDARDS_PATH``."""
    payload = {
        "version": STANDARDS_DB_VERSION,
        "alloys": ALLOYS,
        "semiconductors": SEMICONDUCTORS,
        "alias_map": _ALIAS_MAP,
        "source_ids": all_standard_source_ids(),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
