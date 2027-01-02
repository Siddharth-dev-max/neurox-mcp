"""Standalone de novo materials and molecule discovery helpers for Neurox Scientia.

Zero ``neurox_mcp`` imports are allowed in this module so it executes cleanly
inside isolated sandbox directories and self-contained Colab scripts.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Callable

import numpy as np

_audit_record_fn: Callable[[dict[str, Any]], None] | None = None
_audit_fail_fn: Callable[[str], None] | None = None
_trl_record_fn: Callable[[dict[str, Any]], None] | None = None


def set_audit_hook(
    record_fn: Callable[[dict[str, Any]], None] | None = None,
    fail_fn: Callable[[str], None] | None = None,
    trl_record_fn: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Bind optional audit-log and failure callbacks (used by ``neurox_check``)."""
    global _audit_record_fn, _audit_fail_fn, _trl_record_fn
    _audit_record_fn = record_fn
    _audit_fail_fn = fail_fn
    _trl_record_fn = trl_record_fn


def _record(entry: dict[str, Any]) -> None:
    if _audit_record_fn is not None:
        _audit_record_fn(entry)


def _record_trl(entry: dict[str, Any]) -> None:
    if _trl_record_fn is not None:
        _trl_record_fn(entry)


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else str(fv)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# Compact offline periodic data: (Pauling electronegativity, common oxidation states, ionic radius A)
_ELEMENT_DATA: dict[str, tuple[float, tuple[int, ...], float]] = {
    "H": (2.20, (1, -1), 0.31),
    "Li": (0.98, (1,), 0.76),
    "Na": (0.93, (1,), 1.02),
    "K": (0.82, (1,), 1.38),
    "Mg": (1.31, (2,), 0.72),
    "Ca": (1.00, (2,), 1.00),
    "Sr": (0.95, (2,), 1.18),
    "Ba": (0.89, (2,), 1.35),
    "B": (2.04, (3,), 0.27),
    "Al": (1.61, (3,), 0.54),
    "Ga": (1.81, (3,), 0.62),
    "In": (1.78, (3,), 0.80),
    "C": (2.55, (4, -4), 0.16),
    "Si": (1.90, (4, -4), 0.40),
    "Ge": (2.01, (4, 2), 0.53),
    "Sn": (1.96, (4, 2), 0.69),
    "N": (3.04, (-3,), 1.46),
    "P": (2.19, (5, 3, -3), 0.38),
    "As": (2.18, (5, 3, -3), 0.46),
    "Sb": (2.05, (5, 3, -3), 0.60),
    "O": (3.44, (-2,), 1.40),
    "S": (2.58, (-2, 6, 4), 1.84),
    "Se": (2.55, (-2, 6, 4), 1.98),
    "Te": (2.10, (-2, 4), 2.21),
    "F": (3.98, (-1,), 1.33),
    "Cl": (3.16, (-1,), 1.81),
    "Br": (2.96, (-1,), 1.96),
    "I": (2.66, (-1,), 2.20),
    "Sc": (1.36, (3,), 0.75),
    "Y": (1.22, (3,), 0.90),
    "La": (1.10, (3,), 1.03),
    "Ti": (1.54, (4, 3), 0.61),
    "Zr": (1.33, (4,), 0.72),
    "Hf": (1.30, (4,), 0.71),
    "V": (1.63, (5, 4, 3), 0.54),
    "Nb": (1.60, (5, 4), 0.64),
    "Ta": (1.50, (5,), 0.64),
    "Cr": (1.66, (3, 6, 2), 0.62),
    "Mo": (2.16, (6, 4), 0.65),
    "W": (2.36, (6, 4), 0.66),
    "Mn": (1.55, (4, 3, 2), 0.53),
    "Fe": (1.83, (3, 2), 0.65),
    "Co": (1.88, (3, 2), 0.61),
    "Ni": (1.91, (2, 3), 0.69),
    "Cu": (1.90, (2, 1), 0.73),
    "Zn": (1.65, (2,), 0.74),
}

_DEFAULT_ISOVALENT_SUBS: dict[str, list[str]] = {
    "Li": ["Na", "K"],
    "Na": ["Li", "K"],
    "Mg": ["Ca", "Zn"],
    "Ti": ["Zr", "Hf", "Sn"],
    "Zr": ["Hf", "Ti", "Sn"],
    "Fe": ["Co", "Ni", "Mn"],
    "Co": ["Ni", "Mn", "Fe"],
    "Ni": ["Co", "Mn", "Fe"],
    "Al": ["Ga", "In", "Sc"],
    "Ga": ["Al", "In"],
    "Si": ["Ge", "Sn"],
    "Ge": ["Si", "Sn"],
    "P": ["As", "Sb"],
    "O": ["S", "Se"],
    "S": ["Se", "Te", "O"],
    "Se": ["S", "Te"],
    "F": ["Cl", "Br"],
    "Cl": ["Br", "I", "F"],
    "Br": ["Cl", "I"],
}

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)")


def _parse_formula(formula: str) -> dict[str, float]:
    clean = str(formula or "").strip().replace(" ", "")
    if not clean:
        raise ValueError("Formula must be a non-empty string.")
    # Prefer pymatgen Composition when available
    try:
        from pymatgen.core import Composition  # type: ignore[import-not-found]

        comp = Composition(clean)
        return {str(el): float(amt) for el, amt in comp.get_el_amt_dict().items() if float(amt) > 0}
    except Exception:
        pass
    out: dict[str, float] = {}
    pos = 0
    for m in _FORMULA_TOKEN_RE.finditer(clean):
        if m.start() != pos:
            raise ValueError(f"Unsupported formula syntax in {formula!r} near index {pos}.")
        el = m.group(1)
        amt = float(m.group(2)) if m.group(2) else 1.0
        if amt <= 0:
            raise ValueError(f"Non-positive stoichiometry for {el} in {formula!r}.")
        out[el] = out.get(el, 0.0) + amt
        pos = m.end()
    if pos != len(clean) or not out:
        raise ValueError(f"Could not parse chemical formula {formula!r}.")
    return out


def _format_formula(comp: dict[str, float]) -> str:
    # Put electropositive elements first, then electronegative
    items = sorted(
        ((el, amt) for el, amt in comp.items() if amt > 1e-6),
        key=lambda kv: (_ELEMENT_DATA.get(kv[0], (2.0, (), 0.8))[0], kv[0]),
    )
    parts: list[str] = []
    for el, amt in items:
        if abs(amt - round(amt)) < 1e-4:
            n = int(round(amt))
            parts.append(el if n == 1 else f"{el}{n}")
        else:
            s = f"{amt:.3f}".rstrip("0").rstrip(".")
            parts.append(f"{el}{s}")
    return "".join(parts)


def _check_charge_balance(
    comp: dict[str, float],
    oxidation_overrides: dict[str, int] | None = None,
) -> tuple[bool, dict[str, int] | None, float]:
    """Return ``(is_neutral, assigned_oxidations, best_abs_residual)``."""
    els = [el for el, amt in comp.items() if amt > 1e-6]
    if not els:
        return False, None, float("inf")
    if len(els) == 1:
        return True, {els[0]: 0}, 0.0

    # Check if all metallic/alloy elements (no strong anion like O/S/Se/Te/F/Cl/Br/I/N)
    max_chi = max(_ELEMENT_DATA.get(e, (2.0, (), 0.8))[0] for e in els)
    min_chi = min(_ELEMENT_DATA.get(e, (2.0, (), 0.8))[0] for e in els)
    if (max_chi - min_chi) < 0.65:
        return True, {e: 0 for e in els}, 0.0

    overrides = oxidation_overrides or {}
    domains: list[tuple[int, ...]] = []
    for el in els:
        if el in overrides:
            domains.append((int(overrides[el]),))
        elif el in _ELEMENT_DATA:
            domains.append(_ELEMENT_DATA[el][1])
        else:
            domains.append((0, 1, 2, 3, -1, -2))

    # Bound combinatorial product cleanly
    if math.prod(len(d) for d in domains) > 2048:
        domains = [d[:2] for d in domains]

    best_res = float("inf")
    best_assign: dict[str, int] | None = None
    for ox_tuple in itertools.product(*domains):
        net = sum(comp[el] * ox for el, ox in zip(els, ox_tuple))
        res = abs(net)
        if res < best_res:
            best_res = res
            best_assign = {el: int(ox) for el, ox in zip(els, ox_tuple)}
            if res <= 1e-3:
                return True, best_assign, float(res)
    return best_res <= 1e-2, best_assign, float(best_res)


def _has_module(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _estimate_sa_score_fallback(smiles: str) -> float:
    """Simple synthetic-accessibility heuristic (1.0 easy .. 10.0 hard)."""
    n_atoms = len(re.findall(r"[A-Z][a-z]?", smiles))
    n_rings = len(re.findall(r"\d", smiles)) // 2
    n_chiral = smiles.count("@")
    n_branch = smiles.count("(")
    raw = 1.5 + 0.08 * n_atoms + 0.65 * n_rings + 0.85 * n_chiral + 0.25 * n_branch
    return round(float(max(1.0, min(10.0, raw))), 3)


def _tier_from_trl(trl: int, *, is_de_novo: bool = False) -> str:
    if is_de_novo and trl <= 2:
        return "DE_NOVO_UNSYNTHESIZED"
    if trl >= 7:
        return "COMMERCIAL_TRL7_PLUS"
    if trl >= 4:
        return "PILOT_TRL4_6"
    if trl >= 2:
        return "LAB_SCALE_TRL1_3"
    return "DE_NOVO_UNSYNTHESIZED"


_COMMERCIAL_TRL_CATALOG: dict[str, tuple[int, str]] = {
    "Nd2Fe14B": (9, "Mature commercial sintered/bonded magnet produced at global scale."),
    "Fe14Nd2B": (9, "Mature commercial sintered/bonded magnet produced at global scale."),
    "Sm2Co17": (9, "Mature commercial high-temperature rare-earth magnet (TRL 9)."),
    "SmCo5": (9, "Mature commercial high-temperature rare-earth magnet (TRL 9)."),
    "Fe3Si": (9, "Commercial electrical steel / soft-magnetic silicon iron."),
    "FeSi": (9, "Commercial electrical steel / soft-magnetic silicon iron."),
    "SiC": (9, "Mature commercial power semiconductor / ceramic."),
    "GaN": (9, "Mature commercial wide-bandgap semiconductor."),
    "Si": (9, "Mature commercial semiconductor."),
    "LiFePO4": (9, "Mature commercial cathode material."),
    "LiCoO2": (9, "Mature commercial cathode material."),
    "TiO2": (9, "Mature commercial oxide."),
    "Al2O3": (9, "Mature commercial ceramic."),
    "Cu": (9, "Mature commercial conductor."),
    "Al": (9, "Mature commercial structural/electrical metal."),
    "Fe": (9, "Mature commercial metal."),
}

_LAB_SCALE_TRL_CATALOG: dict[str, tuple[int, str, list[dict[str, Any]]]] = {
    "Fe6Co6Sm": (
        3,
        "Bulk sintered ThMn12-type Sm(Fe,Co)12 magnet remains lab-scale (TRL 3) with phase-stability and coercivity-scale-up barriers; no mass-production supply chain.",
        [
            {
                "formula": "Sm2Co17",
                "trl": 9,
                "manufacturability_tier": "COMMERCIAL_TRL7_PLUS",
                "note": "Commercial high-T magnet (up to 300 C), ~240-260 kJ/m^3 BHmax, mature powder-metallurgy supply chain.",
            },
            {
                "formula": "Nd2Fe14B",
                "trl": 9,
                "manufacturability_tier": "COMMERCIAL_TRL7_PLUS",
                "note": "Heavy-RE-free grain-boundary-diffused / Dy-free Nd2Fe14B (TRL 9) for EV traction up to ~150-180 C.",
            },
        ],
    ),
    "SmFe12": (
        3,
        "ThMn12-type SmFe12 magnet is lab-scale (TRL 3); requires stabilization dopants and thin-film/rapid-quench routes not yet commercialized.",
        [
            {
                "formula": "Sm2Co17",
                "trl": 9,
                "manufacturability_tier": "COMMERCIAL_TRL7_PLUS",
                "note": "Commercial TRL 9 high-temperature magnet fallback.",
            },
            {
                "formula": "Nd2Fe14B",
                "trl": 9,
                "manufacturability_tier": "COMMERCIAL_TRL7_PLUS",
                "note": "Commercial TRL 9 heavy-RE-free Nd2Fe14B fallback.",
            },
        ],
    ),
}

_DEFAULT_MAGNET_FALLBACKS: list[dict[str, Any]] = [
    {
        "formula": "Sm2Co17",
        "trl": 9,
        "manufacturability_tier": "COMMERCIAL_TRL7_PLUS",
        "note": "Commercial high-temperature rare-earth magnet (TRL 9).",
    },
    {
        "formula": "Nd2Fe14B",
        "trl": 9,
        "manufacturability_tier": "COMMERCIAL_TRL7_PLUS",
        "note": "Heavy-RE-free commercial sintered Nd2Fe14B (TRL 9).",
    },
]


def _normalize_formula_key(formula: str) -> str:
    return re.sub(r"\s+", "", str(formula or "")).strip()


def _is_thmn12_like_sm_feco(formula: str) -> bool:
    try:
        comp = _parse_formula(formula)
    except Exception:
        return False
    sm = float(comp.get("Sm", 0.0))
    tm = float(comp.get("Fe", 0.0)) + float(comp.get("Co", 0.0))
    if sm > 0.0 and tm > 0.0:
        ratio = tm / sm
        return 9.5 <= ratio <= 14.0
    return False


def classify_material_trl(
    formula_or_dict: str | dict[str, Any],
    *,
    trl: int | None = None,
    is_de_novo: bool = False,
    commercial_availability_note: str | None = None,
    trl7_fallback: list[dict[str, Any]] | None = None,
    record_audit: bool = True,
) -> dict[str, Any]:
    """Classify a material candidate's manufacturability TRL (1-9) and TRL>=7 fallbacks."""
    if isinstance(formula_or_dict, dict):
        name = str(
            formula_or_dict.get("formula")
            or formula_or_dict.get("smiles")
            or formula_or_dict.get("name")
            or "unknown"
        ).strip()
        if trl is None and formula_or_dict.get("trl") is not None:
            trl = int(formula_or_dict["trl"])
        if not is_de_novo and formula_or_dict.get("is_de_novo"):
            is_de_novo = True
        if commercial_availability_note is None and formula_or_dict.get("commercial_availability_note"):
            commercial_availability_note = str(formula_or_dict["commercial_availability_note"])
        if trl7_fallback is None and isinstance(formula_or_dict.get("trl7_fallback"), list):
            trl7_fallback = list(formula_or_dict["trl7_fallback"])
    else:
        name = str(formula_or_dict or "unknown").strip()

    key = _normalize_formula_key(name)
    resolved_fallback: list[dict[str, Any]] = list(trl7_fallback) if trl7_fallback else []

    if trl is not None:
        resolved_trl = max(1, min(9, int(trl)))
        note = commercial_availability_note or (
            "Caller-declared commercial TRL>=7 material."
            if resolved_trl >= 7
            else f"Caller-declared low-TRL material (TRL {resolved_trl} < 7); requires commercial fallback comparison."
        )
        if resolved_trl < 7 and not resolved_fallback:
            resolved_fallback = list(_DEFAULT_MAGNET_FALLBACKS) if _is_thmn12_like_sm_feco(key) else []
    elif is_de_novo:
        resolved_trl = 1
        note = commercial_availability_note or (
            "De novo computationally proposed candidate; un-synthesized at lab/commercial scale (TRL 1)."
        )
        if not resolved_fallback and _is_thmn12_like_sm_feco(key):
            resolved_fallback = list(_DEFAULT_MAGNET_FALLBACKS)
    elif key in _COMMERCIAL_TRL_CATALOG:
        resolved_trl, note = _COMMERCIAL_TRL_CATALOG[key]
        if commercial_availability_note:
            note = commercial_availability_note
    elif key in _LAB_SCALE_TRL_CATALOG:
        resolved_trl, note, default_fb = _LAB_SCALE_TRL_CATALOG[key]
        if commercial_availability_note:
            note = commercial_availability_note
        if not resolved_fallback:
            resolved_fallback = list(default_fb)
    elif _is_thmn12_like_sm_feco(key):
        resolved_trl = 3
        note = commercial_availability_note or (
            f"Bulk sintered ThMn12-type '{name}' magnet remains lab-scale (TRL 3); "
            "not commercially available at production volume."
        )
        if not resolved_fallback:
            resolved_fallback = list(_DEFAULT_MAGNET_FALLBACKS)
    else:
        # Uncatalogued composition -> conservative lab-scale default (TRL 3)
        resolved_trl = 3
        note = commercial_availability_note or (
            f"Material '{name}' is not in the commercial TRL>=7 catalog; "
            "conservatively classified as LAB_SCALE_TRL1_3 pending vendor datasheet confirmation."
        )

    tier = _tier_from_trl(resolved_trl, is_de_novo=is_de_novo and resolved_trl <= 2)
    entry: dict[str, Any] = {
        "event_type": "MATERIAL_TRL_CLASSIFICATION",
        "material": name,
        "trl": int(resolved_trl),
        "manufacturability_tier": tier,
        "commercial_availability_note": note,
        "trl7_fallback": resolved_fallback,
        "shortfall": int(resolved_trl) < 7,
    }
    if record_audit:
        _record_trl(entry)
    return entry


def invent_crystal_candidates(
    base_formula: str,
    substitutions: dict[str, list[str]] | None = None,
    dopants: dict[str, float] | list[str] | None = None,
    *,
    max_candidates: int = 12,
    check_charge_neutral: bool = True,
    oxidation_overrides: dict[str, int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate de novo inorganic crystal compositions via substitution & doping."""
    _ = seed
    base_comp = _parse_formula(base_formula)
    has_pmg = _has_module("pymatgen")
    has_ase = _has_module("ase")
    backend = "pymatgen" if has_pmg else ("ase" if has_ase else "analytical_fallback")

    sub_map = substitutions if substitutions is not None else {
        el: _DEFAULT_ISOVALENT_SUBS[el] for el in base_comp if el in _DEFAULT_ISOVALENT_SUBS
    }
    seen: set[str] = {_format_formula(base_comp)}
    candidates: list[dict[str, Any]] = []

    def _add(comp: dict[str, float], mutation: str, kind: str) -> None:
        if len(candidates) >= max_candidates:
            return
        fname = _format_formula(comp)
        if not fname or fname in seen:
            return
        neutral, ox_map, residual = _check_charge_balance(comp, oxidation_overrides)
        if check_charge_neutral and not neutral:
            return
        seen.add(fname)
        trl_meta = classify_material_trl(fname, is_de_novo=True, record_audit=False)
        candidates.append(
            {
                "formula": fname,
                "composition": {k: round(float(v), 4) for k, v in sorted(comp.items())},
                "mutation": mutation,
                "mutation_type": kind,
                "charge_neutral": neutral,
                "charge_residual": round(float(residual), 5),
                "oxidation_states": ox_map,
                "candidate_type": "crystal",
                "trl": trl_meta["trl"],
                "manufacturability_tier": trl_meta["manufacturability_tier"],
                "commercial_availability_note": trl_meta["commercial_availability_note"],
            }
        )

    # 1. Single-site full elemental substitutions
    for src_el, repl_list in sub_map.items():
        if src_el not in base_comp:
            continue
        amt = base_comp[src_el]
        for dst_el in repl_list or []:
            if dst_el == src_el:
                continue
            new_c = dict(base_comp)
            del new_c[src_el]
            new_c[dst_el] = new_c.get(dst_el, 0.0) + amt
            _add(new_c, f"{src_el}->{dst_el}", "full_substitution")

    # 2. Half-site solid-solution alloying (isovalent mixing)
    for src_el, repl_list in sub_map.items():
        if src_el not in base_comp:
            continue
        amt = base_comp[src_el]
        for dst_el in repl_list or []:
            if dst_el == src_el or amt < 1.0:
                continue
            new_c = dict(base_comp)
            new_c[src_el] = round(amt * 0.5, 4)
            new_c[dst_el] = round(new_c.get(dst_el, 0.0) + amt * 0.5, 4)
            _add(new_c, f"{src_el}0.5{dst_el}0.5", "solid_solution")

    # 3. Interstitial / aliovalent doping
    if dopants:
        dop_items: list[tuple[str, float]] = (
            [(str(k), float(v)) for k, v in dopants.items()]
            if isinstance(dopants, dict)
            else [(str(el), 0.1) for el in dopants]
        )
        host_cations = [
            el for el in base_comp
            if _ELEMENT_DATA.get(el, (2.0, (1,), 0.8))[0] <= 2.2
        ] or list(base_comp.keys())
        for dop_el, frac in dop_items:
            if frac <= 0:
                continue
            # Interstitial addition
            c_int = dict(base_comp)
            c_int[dop_el] = round(c_int.get(dop_el, 0.0) + frac, 4)
            _add(c_int, f"+{frac:g}{dop_el}(interstitial)", "interstitial_doping")
            # Substitutional doping on host cation site (with aliovalent charge check)
            for host_el in host_cations:
                if host_el == dop_el or base_comp[host_el] <= frac:
                    continue
                c_sub = dict(base_comp)
                c_sub[host_el] = round(c_sub[host_el] - frac, 4)
                c_sub[dop_el] = round(c_sub.get(dop_el, 0.0) + frac, 4)
                _add(c_sub, f"{host_el}[-{frac:g}]+{dop_el}[+{frac:g}]", "aliovalent_doping")

    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_V2_CRYSTAL_INVENTION",
            "base_formula": _format_formula(base_comp),
            "backend": backend,
            "candidates": candidates,
            "candidate_count": len(candidates),
            "charge_neutral_count": sum(1 for c in candidates if c["charge_neutral"]),
        }
    )
    _record(result)
    return result


_DEFAULT_SMILES_MUTATIONS: list[tuple[str, str, str]] = [
    ("C", "CF", "fluorination"),
    ("OC", "OCC", "ethyl_extension"),
    ("O", "S", "thio_substitution"),
    ("CC", "C(F)C", "mono_fluorination"),
    ("C=O", "C=S", "thionation"),
    ("C", "C(F)(F)F", "trifluoromethylation"),
    ("N", "O", "aza_to_oxa"),
    ("O", "N", "oxa_to_aza"),
]


def invent_molecule_candidates(
    seed_smiles: str,
    mutations: list[tuple[str, str]] | None = None,
    *,
    max_candidates: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate de novo molecular candidates via SMILES functional-group mutation."""
    _ = seed
    clean_seed = str(seed_smiles or "").strip()
    if not clean_seed:
        raise ValueError("seed_smiles must be a non-empty string.")

    has_rdkit = _has_module("rdkit")
    backend = "rdkit" if has_rdkit else "analytical_fallback"
    canon_seed = clean_seed
    Chem = Descriptors = Crippen = rdMolDescriptors = None  # type: ignore[assignment]
    if has_rdkit:
        from rdkit import Chem as _Chem  # type: ignore[import-not-found]
        from rdkit.Chem import Crippen as _Crippen  # type: ignore[import-not-found]
        from rdkit.Chem import Descriptors as _Descriptors  # type: ignore[import-not-found]
        from rdkit.Chem import rdMolDescriptors as _rdMolDescriptors  # type: ignore[import-not-found]

        Chem, Descriptors, Crippen, rdMolDescriptors = _Chem, _Descriptors, _Crippen, _rdMolDescriptors
        mol0 = Chem.MolFromSmiles(clean_seed)
        if mol0 is None:
            raise ValueError(f"Invalid seed_smiles: {seed_smiles!r}")
        canon_seed = Chem.MolToSmiles(mol0, canonical=True)

    mut_rules: list[tuple[str, str, str]] = (
        [(str(a), str(b), f"{a}->{b}") for a, b in mutations]
        if mutations is not None
        else list(_DEFAULT_SMILES_MUTATIONS)
    )
    seen: set[str] = {canon_seed}
    candidates: list[dict[str, Any]] = []

    for old_frag, new_frag, label in mut_rules:
        if len(candidates) >= max_candidates:
            break
        start = 0
        while start < len(canon_seed) and len(candidates) < max_candidates:
            pos = canon_seed.find(old_frag, start)
            if pos < 0:
                break
            mutated = canon_seed[:pos] + new_frag + canon_seed[pos + len(old_frag):]
            start = pos + max(len(old_frag), 1)
            if mutated == canon_seed:
                continue

            if has_rdkit and Chem is not None:
                mol = Chem.MolFromSmiles(mutated)
                if mol is None:
                    continue
                try:
                    Chem.SanitizeMol(mol)
                except Exception:
                    continue
                canon = Chem.MolToSmiles(mol, canonical=True)
                if canon in seen:
                    continue
                seen.add(canon)
                mw = float(Descriptors.MolWt(mol))
                logp = float(Crippen.MolLogP(mol))
                tpsa = float(rdMolDescriptors.CalcTPSA(mol))
                hbd = int(rdMolDescriptors.CalcNumHBD(mol))
                hba = int(rdMolDescriptors.CalcNumHBA(mol))
                rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
                rings = int(rdMolDescriptors.CalcNumRings(mol))
                lipinski_ok = (mw <= 500.0) and (logp <= 5.0) and (hbd <= 5) and (hba <= 10)
                sa_score = round(
                    float(max(1.0, min(10.0, 1.4 + 0.012 * mw + 0.55 * rings + 0.18 * rot))),
                    3,
                )
                trl_meta = classify_material_trl(
                    canon,
                    is_de_novo=True,
                    commercial_availability_note=(
                        "De novo mutated molecule; requires experimental synthesis route & toxicity screening (TRL 1)."
                    ),
                    record_audit=False,
                )
                candidates.append(
                    {
                        "smiles": canon,
                        "mutation": label,
                        "mw": round(mw, 3),
                        "logp": round(logp, 3),
                        "tpsa": round(tpsa, 3),
                        "hbd": hbd,
                        "hba": hba,
                        "rings": rings,
                        "lipinski_ok": lipinski_ok,
                        "sa_score": sa_score,
                        "candidate_type": "molecule",
                        "trl": trl_meta["trl"],
                        "manufacturability_tier": trl_meta["manufacturability_tier"],
                        "commercial_availability_note": trl_meta["commercial_availability_note"],
                    }
                )
            else:
                if mutated in seen:
                    continue
                seen.add(mutated)
                trl_meta = classify_material_trl(
                    mutated,
                    is_de_novo=True,
                    commercial_availability_note=(
                        "De novo mutated molecule; requires experimental synthesis route & toxicity screening (TRL 1)."
                    ),
                    record_audit=False,
                )
                candidates.append(
                    {
                        "smiles": mutated,
                        "mutation": label,
                        "sa_score": _estimate_sa_score_fallback(mutated),
                        "candidate_type": "molecule",
                        "trl": trl_meta["trl"],
                        "manufacturability_tier": trl_meta["manufacturability_tier"],
                        "commercial_availability_note": trl_meta["commercial_availability_note"],
                    }
                )
            break  # one clean substitution per rule keeps candidate diversity high

    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_V2_MOLECULE_INVENTION",
            "seed_smiles": canon_seed,
            "backend": backend,
            "candidates": candidates,
            "candidate_count": len(candidates),
        }
    )
    _record(result)
    return result


def _born_mayer_formation_energy_ev_atom(
    comp: dict[str, float],
    ox_map: dict[str, int] | None = None,
) -> tuple[float, float]:
    """Analytical Pauling/Born-Mayer formation-energy proxy (eV/atom) & strain penalty."""
    total_atoms = sum(comp.values())
    if total_atoms <= 0 or len(comp) == 1:
        return 0.0, 0.0

    els = list(comp.keys())
    fracs = {el: comp[el] / total_atoms for el in els}
    weighted_pair_en = 0.0
    max_radius_mismatch = 0.0

    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            e1, e2 = els[i], els[j]
            chi1, _, r1 = _ELEMENT_DATA.get(e1, (1.8, (0,), 0.85))
            chi2, _, r2 = _ELEMENT_DATA.get(e2, (1.8, (0,), 0.85))
            dchi = abs(chi1 - chi2)
            # Pauling ionic bond energy contribution (~23 kcal/mol = ~1.0 eV per dchi^2)
            weighted_pair_en += fracs[e1] * fracs[e2] * (dchi ** 2)
            # Radius mismatch strain penalty for like-charge ions
            if ox_map and ox_map.get(e1, 0) * ox_map.get(e2, 0) > 0:
                mm = abs(r1 - r2) / max(min(r1, r2), 0.1)
                max_radius_mismatch = max(max_radius_mismatch, mm)

    strain_ev_atom = 0.18 * max(0.0, max_radius_mismatch - 0.15)
    # Typical ionic oxides/halides yield -1.5 to -3.8 eV/atom; intermetallics ~ -0.1 to -0.5 eV/atom
    e_form = -1.65 * weighted_pair_en + strain_ev_atom - 0.04
    return float(e_form), float(strain_ev_atom)


def evaluate_candidate_stability(
    candidate: str | dict[str, Any],
    reference_phases: list[dict[str, Any]] | None = None,
    *,
    structure: Any | None = None,
    method: str = "auto",
) -> dict[str, Any]:
    """Evaluate crystal stability (CHGNet/MACE or Born-Mayer + E_hull) or molecule SAScore."""
    is_molecule = False
    smiles_str: str | None = None
    formula_str: str | None = None

    if isinstance(candidate, dict):
        if candidate.get("candidate_type") == "molecule" or ("smiles" in candidate and "formula" not in candidate):
            is_molecule = True
            smiles_str = str(candidate["smiles"])
        else:
            formula_str = str(candidate.get("formula") or "")
    elif isinstance(candidate, str):
        s = candidate.strip()
        # Heuristic: SMILES commonly contains structural symbols or lowercase aromatic tokens
        # (avoid matching element symbols like Co, Sc, Sn, Os, Mo where [cnos] follows an uppercase letter).
        if any(ch in s for ch in ("=", "#", "(", ")", "[", "]", "@", "/", "\\")) or re.search(
            r"(?<![A-Z])[cnos]", s
        ):
            is_molecule = True
            smiles_str = s
        else:
            formula_str = s
    else:
        raise ValueError(f"Unsupported candidate input: {candidate!r}")

    if is_molecule and smiles_str:
        has_rdkit = _has_module("rdkit")
        if has_rdkit:
            from rdkit import Chem  # type: ignore[import-not-found]
            from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors  # type: ignore[import-not-found]

            mol = Chem.MolFromSmiles(smiles_str)
            if mol is None:
                res_bad = {
                    "event_type": "SCIENTIA_V2_STABILITY_EVAL",
                    "candidate_type": "molecule",
                    "smiles": smiles_str,
                    "valid": False,
                    "sa_score": 10.0,
                    "stability_class": "INVALID_VALENCE",
                    "backend": "rdkit",
                }
                _record(res_bad)
                return res_bad
            mw = float(Descriptors.MolWt(mol))
            logp = float(Crippen.MolLogP(mol))
            tpsa = float(rdMolDescriptors.CalcTPSA(mol))
            rings = int(rdMolDescriptors.CalcNumRings(mol))
            rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
            sa = round(float(max(1.0, min(10.0, 1.4 + 0.012 * mw + 0.55 * rings + 0.18 * rot))), 3)
            cls = "SYNTHESIZABLE" if sa <= 5.5 else ("MODERATELY_COMPLEX" if sa <= 7.5 else "HARD_TO_SYNTHESIZE")
            canon_smi = Chem.MolToSmiles(mol, canonical=True)
            trl_meta_mol = classify_material_trl(
                canon_smi,
                trl=(candidate.get("trl") if isinstance(candidate, dict) and candidate.get("trl") is not None else None),
                is_de_novo=(bool(candidate.get("is_de_novo")) if isinstance(candidate, dict) else True),
                commercial_availability_note=(
                    str(candidate["commercial_availability_note"])
                    if isinstance(candidate, dict) and candidate.get("commercial_availability_note")
                    else "Candidate molecule; commercial manufacturability & regulatory clearance unverified (TRL 1)."
                ),
                record_audit=True,
            )
            res_mol = _to_json_safe(
                {
                    "event_type": "SCIENTIA_V2_STABILITY_EVAL",
                    "candidate_type": "molecule",
                    "smiles": canon_smi,
                    "valid": True,
                    "mw": round(mw, 3),
                    "logp": round(logp, 3),
                    "tpsa": round(tpsa, 3),
                    "sa_score": sa,
                    "stability_class": cls,
                    "backend": "rdkit",
                    "trl": trl_meta_mol["trl"],
                    "manufacturability_tier": trl_meta_mol["manufacturability_tier"],
                    "commercial_availability_note": trl_meta_mol["commercial_availability_note"],
                }
            )
            _record(res_mol)
            return res_mol
        sa = _estimate_sa_score_fallback(smiles_str)
        trl_meta_mol_fb = classify_material_trl(
            smiles_str,
            trl=(candidate.get("trl") if isinstance(candidate, dict) and candidate.get("trl") is not None else None),
            is_de_novo=(bool(candidate.get("is_de_novo")) if isinstance(candidate, dict) else True),
            commercial_availability_note=(
                str(candidate["commercial_availability_note"])
                if isinstance(candidate, dict) and candidate.get("commercial_availability_note")
                else "Candidate molecule; commercial manufacturability & regulatory clearance unverified (TRL 1)."
            ),
            record_audit=True,
        )
        res_mol_fb = _to_json_safe(
            {
                "event_type": "SCIENTIA_V2_STABILITY_EVAL",
                "candidate_type": "molecule",
                "smiles": smiles_str,
                "valid": True,
                "sa_score": sa,
                "stability_class": "SYNTHESIZABLE" if sa <= 5.5 else "HARD_TO_SYNTHESIZE",
                "backend": "analytical_fallback",
                "trl": trl_meta_mol_fb["trl"],
                "manufacturability_tier": trl_meta_mol_fb["manufacturability_tier"],
                "commercial_availability_note": trl_meta_mol_fb["commercial_availability_note"],
            }
        )
        _record(res_mol_fb)
        return res_mol_fb

    # Crystal stability path
    assert formula_str is not None
    comp = _parse_formula(formula_str)
    neutral, ox_map, charge_res = _check_charge_balance(comp)
    backend = "born_mayer_analytical"
    energy_per_atom_ev: float | None = None
    strain_ev_atom = 0.0

    # Optional MLIP relaxation (CHGNet / MACE-MP-0) when installed AND structure passed
    if structure is not None and method in ("auto", "chgnet") and _has_module("chgnet"):
        try:
            from chgnet.model import CHGNet  # type: ignore[import-not-found]
            from chgnet.model.dynamics import StructOptimizer  # type: ignore[import-not-found]

            relaxer = StructOptimizer(model=CHGNet.load())
            out = relaxer.relax(structure, verbose=False)
            energy_per_atom_ev = float(out["trajectory"].energies[-1]) / len(structure)
            backend = "chgnet"
        except Exception:
            energy_per_atom_ev = None
    elif structure is not None and method in ("auto", "mace") and _has_module("mace"):
        try:
            from mace.calculators import mace_mp  # type: ignore[import-not-found]

            atoms = structure.copy()
            atoms.calc = mace_mp(model="small", device="cpu")
            energy_per_atom_ev = float(atoms.get_potential_energy()) / len(atoms)
            backend = "mace_mp_0"
        except Exception:
            energy_per_atom_ev = None

    if energy_per_atom_ev is None:
        energy_per_atom_ev, strain_ev_atom = _born_mayer_formation_energy_ev_atom(comp, ox_map)

    # Energy above convex hull (E_hull)
    e_hull_ev_atom: float | None = None
    hull_method = "elemental_reference"
    if reference_phases:
        # Prefer pymatgen PhaseDiagram when installed
        if _has_module("pymatgen"):
            try:
                from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram  # type: ignore[import-not-found]
                from pymatgen.core import Composition  # type: ignore[import-not-found]

                entries = [PDEntry(Composition(el), 0.0) for el in comp]
                for ref in reference_phases:
                    rf = str(ref.get("formula") or "")
                    re_pa = float(ref.get("energy_per_atom_ev", 0.0))
                    rc = Composition(rf)
                    entries.append(PDEntry(rc, re_pa * rc.num_atoms))
                cand_comp = Composition(_format_formula(comp))
                cand_entry = PDEntry(cand_comp, energy_per_atom_ev * cand_comp.num_atoms)
                entries.append(cand_entry)
                pd = PhaseDiagram(entries)
                e_hull_ev_atom = float(pd.get_e_above_hull(cand_entry))
                hull_method = "pymatgen_phase_diagram"
            except Exception:
                e_hull_ev_atom = None

        if e_hull_ev_atom is None:
            # Built-in reference baseline (compare to elemental zero + minimum matching reference)
            ref_vals = [
                float(r["energy_per_atom_ev"])
                for r in reference_phases
                if isinstance(r, dict) and isinstance(r.get("energy_per_atom_ev"), (int, float))
            ]
            hull_floor = min(min(ref_vals), 0.0) if ref_vals else 0.0
            e_hull_ev_atom = max(0.0, float(energy_per_atom_ev - hull_floor))
            hull_method = "analytical_reference_floor"
    else:
        # Pure formation energy vs elemental convex hull + small charge/strain penalty
        e_hull_ev_atom = max(0.0, float(energy_per_atom_ev + 0.02)) if energy_per_atom_ev < 0 else float(energy_per_atom_ev)
        if not neutral:
            e_hull_ev_atom += 0.25 * min(charge_res, 2.0)

    if e_hull_ev_atom <= 0.025 and neutral:
        stability_class = "THERMODYNAMICALLY_STABLE"
    elif e_hull_ev_atom <= 0.10 and neutral:
        stability_class = "METASTABLE_SYNTHESIZABLE"
    else:
        stability_class = "UNSTABLE"

    trl_meta = classify_material_trl(
        formula_fmt := _format_formula(comp),
        trl=(candidate.get("trl") if isinstance(candidate, dict) and candidate.get("trl") is not None else None),
        is_de_novo=(bool(candidate.get("is_de_novo")) if isinstance(candidate, dict) else False),
        commercial_availability_note=(
            str(candidate["commercial_availability_note"])
            if isinstance(candidate, dict) and candidate.get("commercial_availability_note")
            else None
        ),
        record_audit=True,
    )
    result = _to_json_safe(
        {
            "event_type": "SCIENTIA_V2_STABILITY_EVAL",
            "candidate_type": "crystal",
            "formula": formula_fmt,
            "backend": backend,
            "hull_method": hull_method,
            "charge_neutral": neutral,
            "charge_residual": round(float(charge_res), 5),
            "oxidation_states": ox_map,
            "energy_per_atom_ev": round(float(energy_per_atom_ev), 5),
            "strain_penalty_ev_atom": round(float(strain_ev_atom), 5),
            "e_hull_ev_atom": round(float(e_hull_ev_atom), 5),
            "stability_class": stability_class,
            "trl": trl_meta["trl"],
            "manufacturability_tier": trl_meta["manufacturability_tier"],
            "commercial_availability_note": trl_meta["commercial_availability_note"],
            "trl7_fallback": trl_meta["trl7_fallback"],
        }
    )
    _record(result)
    return result


__all__ = [
    "set_audit_hook",
    "classify_material_trl",
    "invent_crystal_candidates",
    "invent_molecule_candidates",
    "evaluate_candidate_stability",
]
