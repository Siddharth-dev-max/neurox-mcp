"""Standalone engineering verification guardrails for Neurox.

Covers:
1. Stoichiometric & BOM mass-accounting verification (via ``pymatgen.core.Composition``
   with an IUPAC atomic-weight fallback).
2. Multi-stage drivetrain loss-budget completeness and consistency verification.
3. Mechanical transmission / rotor subsystem envelope checks (e.g. gearbox
   torque density vs. AGMA / ISO 6336 stress calculations).

Zero ``neurox_mcp`` imports are allowed in this module so it executes cleanly
inside isolated sandbox directories and self-contained Colab scripts.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

_bom_record_fn: Callable[[dict[str, Any]], None] | None = None
_loss_record_fn: Callable[[dict[str, Any]], None] | None = None
_envelope_record_fn: Callable[[dict[str, Any]], None] | None = None
_fail_fn: Callable[[str], None] | None = None


def set_audit_hooks(
    *,
    bom_record_fn: Callable[[dict[str, Any]], None] | None = None,
    loss_record_fn: Callable[[dict[str, Any]], None] | None = None,
    envelope_record_fn: Callable[[dict[str, Any]], None] | None = None,
    fail_fn: Callable[[str], None] | None = None,
) -> None:
    """Bind optional audit-log and failure callbacks (used by ``neurox_check``)."""
    global _bom_record_fn, _loss_record_fn, _envelope_record_fn, _fail_fn
    _bom_record_fn = bom_record_fn
    _loss_record_fn = loss_record_fn
    _envelope_record_fn = envelope_record_fn
    _fail_fn = fail_fn


def _emit_fail(msg: str) -> None:
    if _fail_fn is not None:
        _fail_fn(msg)


# Standard atomic weights (IUPAC, g/mol) used only when pymatgen is unavailable.
_ATOMIC_WEIGHTS: dict[str, float] = {
    "H": 1.008, "Li": 6.94, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085,
    "P": 30.974, "S": 32.06, "Cl": 35.45, "K": 39.098, "Ca": 40.078,
    "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938,
    "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "Y": 88.906, "Zr": 91.224, "Nb": 92.906,
    "Mo": 95.95, "Ag": 107.868, "Sn": 118.710, "La": 138.905, "Ce": 140.116,
    "Pr": 140.908, "Nd": 144.242, "Sm": 150.36, "Eu": 151.964, "Gd": 157.25,
    "Tb": 158.925, "Dy": 162.500, "Ho": 164.930, "Er": 167.259, "Tm": 168.934,
    "Yb": 173.045, "Lu": 174.967, "Hf": 178.49, "Ta": 180.948, "W": 183.84,
    "Au": 196.967, "Bi": 208.980,
}

_RARE_EARTH_ELEMENTS: frozenset[str] = frozenset(
    {"Sc", "Y", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
)

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)")
_ELEMENTAL_METRIC_RE = re.compile(r"^elemental_([A-Z][a-z]?)_mass_kg$")


def _composition_wt_fractions(formula: str) -> tuple[dict[str, float], str]:
    """Return ``({element: wt_fraction}, backend)`` for a chemical formula."""
    clean = str(formula or "").strip().replace(" ", "")
    if not clean:
        raise ValueError("Formula must be a non-empty string.")
    try:
        from pymatgen.core import Composition  # type: ignore[import-not-found]

        comp = Composition(clean)
        els = [str(el) for el in comp.elements]
        return {el: float(comp.get_wt_fraction(el)) for el in els}, "pymatgen"
    except Exception:
        pass

    counts: dict[str, float] = {}
    pos = 0
    for m in _FORMULA_TOKEN_RE.finditer(clean):
        if m.start() != pos:
            raise ValueError(f"Unsupported formula syntax in {formula!r} near index {pos}.")
        el = m.group(1)
        if el not in _ATOMIC_WEIGHTS:
            raise ValueError(f"Unknown atomic weight for element {el!r} in {formula!r}.")
        amt = float(m.group(2)) if m.group(2) else 1.0
        if amt <= 0.0:
            raise ValueError(f"Non-positive stoichiometry for {el!r} in {formula!r}.")
        counts[el] = counts.get(el, 0.0) + amt
        pos = m.end()
    if pos != len(clean) or not counts:
        raise ValueError(f"Could not parse chemical formula {formula!r}.")
    total_mw = sum(amt * _ATOMIC_WEIGHTS[el] for el, amt in counts.items())
    return {
        el: (amt * _ATOMIC_WEIGHTS[el]) / total_mw for el, amt in counts.items()
    }, "iupac_fallback"


def _is_finite_pos(val: Any) -> bool:
    try:
        fv = float(val)
        return math.isfinite(fv) and fv > 0.0
    except (TypeError, ValueError):
        return False


def _to_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def check_bom_stoichiometry(
    bom_components: list[dict[str, Any]],
    headline_metrics: dict[str, Any] | None = None,
    *,
    tol_rel: float = 0.02,
    nominal_mass_limit_kg: float | None = None,
    adversarial_mass_factor: float = 1.10,
    adversarial_mass_limit_kg: float | None = None,
) -> dict[str, Any]:
    """Cross-check BOM component alloy masses vs. elemental mass claims via stoichiometry.

    Each entry in ``bom_components`` should use explicit fields:
      - ``name`` (str)
      - ``alloy_mass_kg`` (float, total alloy/component mass)
      - ``formula`` (optional str, e.g. ``"Fe6Co6Sm"``)
      - ``elemental_re_mass_kg`` (optional float) + ``element`` (optional str, e.g. ``"Sm"``)
      - ``elemental_masses_kg`` (optional ``dict[str, float]`` for multi-element checks)
    """
    if not isinstance(bom_components, list) or len(bom_components) == 0:
        msg = "BOM_SCHEMA_AMBIGUOUS: bom_components must be a non-empty list of component dicts."
        res = {
            "event_type": "ENGINEERING_BOM_STOICHIOMETRY",
            "passed": False,
            "error_code": "BOM_SCHEMA_AMBIGUOUS",
            "failures": [msg],
            "components": [],
        }
        if _bom_record_fn is not None:
            _bom_record_fn(res)
        _emit_fail(msg)
        return res

    tol = max(0.0, float(tol_rel))
    adv_factor = float(adversarial_mass_factor)
    failures: list[str] = []
    error_codes: list[str] = []
    checked_components: list[dict[str, Any]] = []
    backends_used: set[str] = set()

    total_declared_mass_kg = 0.0
    total_corrected_mass_kg = 0.0
    magnet_alloy_sum_kg = 0.0
    re_elemental_sums: dict[str, float] = {}
    has_magnet_formula = False

    def _add_fail(code: str, message: str) -> None:
        if code not in error_codes:
            error_codes.append(code)
        failures.append(f"{code}: {message}")

    for idx, raw_comp in enumerate(bom_components):
        if not isinstance(raw_comp, dict):
            _add_fail("BOM_SCHEMA_AMBIGUOUS", f"BOM entry [{idx}] must be a dict.")
            continue

        comp_name = str(raw_comp.get("name") or f"component_{idx}").strip()
        formula = str(raw_comp.get("formula") or "").strip() or None
        raw_alloy = raw_comp.get("alloy_mass_kg")
        raw_legacy_mass = raw_comp.get("mass_kg")
        raw_el_re = raw_comp.get("elemental_re_mass_kg")
        raw_el_map = raw_comp.get("elemental_masses_kg")
        raw_el_sym = str(raw_comp.get("element") or "").strip() or None

        alloy_mass = _to_finite_float(raw_alloy)
        legacy_mass = _to_finite_float(raw_legacy_mass)
        has_el_claim = (raw_el_re is not None) or (
            isinstance(raw_el_map, dict) and len(raw_el_map) > 0
        )

        # Require explicit alloy_mass_kg rather than ambiguous mass_kg when formula/elemental mass is used.
        if alloy_mass is None:
            if legacy_mass is not None and (formula is not None or has_el_claim):
                _add_fail(
                    "BOM_SCHEMA_AMBIGUOUS",
                    f"Component '{comp_name}' uses ambiguous 'mass_kg' with formula/elemental data; "
                    "specify separate explicit 'alloy_mass_kg' and 'elemental_re_mass_kg' fields.",
                )
                alloy_mass = legacy_mass
            elif legacy_mass is not None:
                alloy_mass = legacy_mass
            else:
                _add_fail(
                    "BOM_SCHEMA_AMBIGUOUS",
                    f"Component '{comp_name}' is missing finite 'alloy_mass_kg'.",
                )
                continue

        if alloy_mass < 0.0:
            _add_fail(
                "BOM_SCHEMA_AMBIGUOUS",
                f"Component '{comp_name}' has negative alloy_mass_kg={alloy_mass}.",
            )
            continue

        comp_record: dict[str, Any] = {
            "name": comp_name,
            "formula": formula,
            "alloy_mass_kg": round(alloy_mass, 6),
            "corrected_alloy_mass_kg": round(alloy_mass, 6),
            "elemental_checks": [],
            "passed": True,
        }
        corrected_mass = alloy_mass

        if formula:
            try:
                wt_fracs, backend = _composition_wt_fractions(formula)
                backends_used.add(backend)
            except ValueError as exc:
                comp_record["passed"] = False
                _add_fail("STOICHIOMETRY_MISMATCH", f"Component '{comp_name}': {exc}")
                wt_fracs = {}
                backend = "invalid"

            comp_record["composition_backend"] = backend
            re_in_formula = sorted(el for el in wt_fracs if el in _RARE_EARTH_ELEMENTS)
            if re_in_formula:
                has_magnet_formula = True

            # Build dict of elemental mass claims to check for this component.
            el_claims: dict[str, float] = {}
            if isinstance(raw_el_map, dict):
                for ek, ev in raw_el_map.items():
                    fv = _to_finite_float(ev)
                    if fv is None or fv < 0.0:
                        comp_record["passed"] = False
                        _add_fail(
                            "BOM_SCHEMA_AMBIGUOUS",
                            f"Component '{comp_name}' has invalid elemental mass for '{ek}': {ev!r}.",
                        )
                    else:
                        el_claims[str(ek).strip()] = fv

            if raw_el_re is not None:
                re_val = _to_finite_float(raw_el_re)
                if re_val is None or re_val < 0.0:
                    comp_record["passed"] = False
                    _add_fail(
                        "BOM_SCHEMA_AMBIGUOUS",
                        f"Component '{comp_name}' has invalid elemental_re_mass_kg={raw_el_re!r}.",
                    )
                else:
                    target_el = raw_el_sym
                    if target_el is None and len(re_in_formula) == 1:
                        target_el = re_in_formula[0]
                    if target_el is None:
                        # Ambiguous multi-RE or non-RE formula: compare sum of RE wt fractions
                        re_wt_sum = sum(wt_fracs.get(e, 0.0) for e in re_in_formula)
                        if re_wt_sum <= 0.0:
                            comp_record["passed"] = False
                            _add_fail(
                                "STOICHIOMETRY_MISMATCH",
                                f"Component '{comp_name}' ({formula}) claims elemental_re_mass_kg={re_val} kg "
                                "but formula contains no rare-earth elements.",
                            )
                        else:
                            el_claims["__RE_TOTAL__"] = re_val
                            wt_fracs["__RE_TOTAL__"] = re_wt_sum
                    else:
                        el_claims[target_el] = re_val

            # Record declared or stoichiometric RE elemental mass sum for headline checks
            if el_claims:
                for ek, ev in el_claims.items():
                    if ek != "__RE_TOTAL__":
                        re_elemental_sums[ek] = re_elemental_sums.get(ek, 0.0) + ev
                magnet_alloy_sum_kg += alloy_mass
            elif re_in_formula:
                magnet_alloy_sum_kg += alloy_mass

            for el_key, claimed_el_mass in el_claims.items():
                if el_key not in wt_fracs or wt_fracs[el_key] <= 0.0:
                    comp_record["passed"] = False
                    _add_fail(
                        "STOICHIOMETRY_MISMATCH",
                        f"Component '{comp_name}' ({formula}) does not contain element '{el_key}'.",
                    )
                    continue

                wt_frac = wt_fracs[el_key]
                expected_el_mass = alloy_mass * wt_frac
                expected_alloy_mass = claimed_el_mass / wt_frac
                rel_err = abs(claimed_el_mass - expected_el_mass) / max(expected_el_mass, 1e-12)
                conflated = (
                    wt_frac < 0.95
                    and alloy_mass > 0.0
                    and abs(alloy_mass - claimed_el_mass) <= tol * max(alloy_mass, 1e-9)
                )
                el_ok = (not conflated) and (rel_err <= tol)
                el_label = "RE" if el_key == "__RE_TOTAL__" else el_key
                comp_record["elemental_checks"].append(
                    {
                        "element": el_label,
                        "wt_fraction": round(wt_frac, 6),
                        "claimed_elemental_mass_kg": round(claimed_el_mass, 6),
                        "expected_elemental_mass_kg": round(expected_el_mass, 6),
                        "expected_alloy_mass_kg": round(expected_alloy_mass, 6),
                        "rel_err_pct": round(rel_err * 100.0, 4),
                        "conflated": conflated,
                        "passed": el_ok,
                    }
                )
                if conflated:
                    comp_record["passed"] = False
                    corrected_mass = max(corrected_mass, expected_alloy_mass)
                    _add_fail(
                        "STOICHIOMETRY_MASS_CONFLATION",
                        f"Component '{comp_name}' ({formula}): elemental {el_label} mass "
                        f"({claimed_el_mass:.4f} kg) is conflated with total alloy_mass_kg "
                        f"({alloy_mass:.4f} kg). At wt_frac={wt_frac:.4f}, expected total alloy "
                        f"mass is {expected_alloy_mass:.4f} kg.",
                    )
                elif not el_ok:
                    comp_record["passed"] = False
                    corrected_mass = max(corrected_mass, expected_alloy_mass)
                    _add_fail(
                        "STOICHIOMETRY_MISMATCH",
                        f"Component '{comp_name}' ({formula}): claimed {el_label} mass "
                        f"{claimed_el_mass:.4f} kg differs from alloy_mass_kg*wt_frac = "
                        f"{expected_el_mass:.4f} kg (rel_err={rel_err:.2%} > tol={tol:.2%}; "
                        f"implied alloy mass {expected_alloy_mass:.4f} kg).",
                    )

        comp_record["corrected_alloy_mass_kg"] = round(corrected_mass, 6)
        total_declared_mass_kg += alloy_mass
        total_corrected_mass_kg += corrected_mass
        checked_components.append(comp_record)

    # Cross-check headline metrics if supplied
    headline_checks: list[dict[str, Any]] = []
    if isinstance(headline_metrics, dict):
        pm_total_headline = _to_finite_float(headline_metrics.get("total_pm_mass_kg"))
        re_total_headline = _to_finite_float(headline_metrics.get("rare_earth_mass_kg"))
        if pm_total_headline is not None and has_magnet_formula and magnet_alloy_sum_kg > 0.0:
            rel_pm = abs(pm_total_headline - magnet_alloy_sum_kg) / max(magnet_alloy_sum_kg, 1e-12)
            pm_ok = rel_pm <= tol
            headline_checks.append(
                {
                    "metric": "total_pm_mass_kg",
                    "claimed": round(pm_total_headline, 6),
                    "bom_alloy_sum_kg": round(magnet_alloy_sum_kg, 6),
                    "rel_err_pct": round(rel_pm * 100.0, 4),
                    "passed": pm_ok,
                }
            )
            if not pm_ok:
                _add_fail(
                    "STOICHIOMETRY_MISMATCH",
                    f"Headline total_pm_mass_kg ({pm_total_headline:.4f} kg) does not match "
                    f"BOM magnet alloy sum ({magnet_alloy_sum_kg:.4f} kg).",
                )
        for mk, mv in headline_metrics.items():
            m = _ELEMENTAL_METRIC_RE.match(str(mk))
            if not m:
                continue
            el = m.group(1)
            el_val = _to_finite_float(mv)
            if el_val is None:
                continue
            if pm_total_headline is not None and pm_total_headline > 0.0:
                if abs(pm_total_headline - el_val) <= tol * max(pm_total_headline, 1e-9):
                    _add_fail(
                        "STOICHIOMETRY_MASS_CONFLATION",
                        f"Headline {mk} ({el_val:.4f} kg) equals total_pm_mass_kg "
                        f"({pm_total_headline:.4f} kg) — elemental mass conflated with alloy mass.",
                    )
            if el in re_elemental_sums:
                rel_el = abs(el_val - re_elemental_sums[el]) / max(re_elemental_sums[el], 1e-12)
                if rel_el > tol:
                    _add_fail(
                        "STOICHIOMETRY_MISMATCH",
                        f"Headline {mk} ({el_val:.4f} kg) disagrees with BOM {el} mass "
                        f"({re_elemental_sums[el]:.4f} kg).",
                    )
        if re_total_headline is not None and pm_total_headline is not None and pm_total_headline > 0.0:
            if abs(pm_total_headline - re_total_headline) <= tol * max(pm_total_headline, 1e-9):
                _add_fail(
                    "STOICHIOMETRY_MASS_CONFLATION",
                    f"Headline rare_earth_mass_kg ({re_total_headline:.4f} kg) equals "
                    f"total_pm_mass_kg ({pm_total_headline:.4f} kg).",
                )

    # Re-evaluate nominal and adversarial mass limits against corrected BOM sum
    adv_corrected_mass_kg = total_corrected_mass_kg * adv_factor
    mass_limit_passed = True
    if nominal_mass_limit_kg is not None and math.isfinite(float(nominal_mass_limit_kg)):
        lim = float(nominal_mass_limit_kg)
        if total_corrected_mass_kg > lim:
            mass_limit_passed = False
            _add_fail(
                "BOM_MASS_LIMIT_EXCEEDED",
                f"Corrected nominal BOM mass ({total_corrected_mass_kg:.3f} kg) exceeds "
                f"nominal_mass_limit_kg ({lim:.3f} kg).",
            )
        adv_lim = (
            float(adversarial_mass_limit_kg)
            if adversarial_mass_limit_kg is not None and math.isfinite(float(adversarial_mass_limit_kg))
            else lim
        )
        if adv_corrected_mass_kg > adv_lim:
            mass_limit_passed = False
            _add_fail(
                "BOM_MASS_LIMIT_EXCEEDED",
                f"Corrected adversarial BOM mass ({adv_corrected_mass_kg:.3f} kg at "
                f"{adv_factor:.2f}x) exceeds limit ({adv_lim:.3f} kg).",
            )
    elif adversarial_mass_limit_kg is not None and math.isfinite(float(adversarial_mass_limit_kg)):
        adv_lim = float(adversarial_mass_limit_kg)
        if adv_corrected_mass_kg > adv_lim:
            mass_limit_passed = False
            _add_fail(
                "BOM_MASS_LIMIT_EXCEEDED",
                f"Corrected adversarial BOM mass ({adv_corrected_mass_kg:.3f} kg at "
                f"{adv_factor:.2f}x) exceeds adversarial_mass_limit_kg ({adv_lim:.3f} kg).",
            )

    passed = len(failures) == 0
    result: dict[str, Any] = {
        "event_type": "ENGINEERING_BOM_STOICHIOMETRY",
        "passed": passed,
        "error_code": error_codes[0] if error_codes else None,
        "error_codes": error_codes,
        "tol_rel": tol,
        "backends": sorted(backends_used),
        "total_declared_mass_kg": round(total_declared_mass_kg, 6),
        "total_corrected_mass_kg": round(total_corrected_mass_kg, 6),
        "adversarial_mass_factor": adv_factor,
        "adversarial_corrected_mass_kg": round(adv_corrected_mass_kg, 6),
        "nominal_mass_limit_kg": float(nominal_mass_limit_kg) if nominal_mass_limit_kg is not None else None,
        "adversarial_mass_limit_kg": float(adversarial_mass_limit_kg) if adversarial_mass_limit_kg is not None else None,
        "mass_limit_passed": mass_limit_passed,
        "components": checked_components,
        "headline_checks": headline_checks,
        "failures": failures,
    }
    if _bom_record_fn is not None:
        _bom_record_fn(result)
    if passed:
        print(
            f"[PASS] BOM stoichiometry: {len(checked_components)} component(s), "
            f"total={total_corrected_mass_kg:.3f} kg (adv {adv_factor:.2f}x={adv_corrected_mass_kg:.3f} kg)"
        )
    else:
        for msg in failures:
            _emit_fail(msg)
            print(f"[FAIL] {msg}")
    return result


def audit_metrics_stoichiometry_hint(
    metrics: dict[str, Any],
    *,
    tol_rel: float = 0.02,
) -> list[str]:
    """Server-side defense-in-depth detector for conflated headline mass metrics."""
    if not isinstance(metrics, dict):
        return []

    def _extract_num(val: Any) -> float | None:
        if isinstance(val, dict) and "value" in val:
            return _to_finite_float(val.get("value"))
        return _to_finite_float(val)

    pm_mass = _extract_num(metrics.get("total_pm_mass_kg")) or _extract_num(metrics.get("pm_mass_kg"))
    if pm_mass is None or pm_mass <= 0.0:
        return []

    hits: list[str] = []
    re_mass = _extract_num(metrics.get("rare_earth_mass_kg"))
    if re_mass is not None and abs(pm_mass - re_mass) <= tol_rel * pm_mass:
        hits.append(
            f"STOICHIOMETRY_MASS_CONFLATION: rare_earth_mass_kg ({re_mass:.4f} kg) "
            f"equals total_pm_mass_kg ({pm_mass:.4f} kg)."
        )
    for k, raw_v in metrics.items():
        if _ELEMENTAL_METRIC_RE.match(str(k)):
            el_val = _extract_num(raw_v)
            if el_val is not None and abs(pm_mass - el_val) <= tol_rel * pm_mass:
                hits.append(
                    f"STOICHIOMETRY_MASS_CONFLATION: {k} ({el_val:.4f} kg) "
                    f"equals total_pm_mass_kg ({pm_mass:.4f} kg)."
                )
    return hits


_LOSS_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "copper_i2r": ("copper", "i2r", "stator_cu", "winding_cu", "cu_loss", "ohmic"),
    "core_eddy": ("core", "iron", "eddy", "hysteresis", "stator_fe", "fe_loss"),
    "windage_churning": ("windage", "churn", "friction", "oil_churn", "mech", "bearing_motor", "rotor_drag"),
    "gearbox_mesh_bearing": ("gear", "mesh", "planetary", "transmission", "gearbox"),
}


def _classify_stage_category(name: str, explicit_category: str | None = None) -> str | None:
    if explicit_category:
        cat_clean = explicit_category.strip().lower()
        if cat_clean in _LOSS_CATEGORY_KEYWORDS:
            return cat_clean
    low = name.strip().lower()
    for cat, kws in _LOSS_CATEGORY_KEYWORDS.items():
        if any(kw in low for kw in kws):
            return cat
    return None


def check_loss_budget(
    eta_system_pct: float,
    stages: list[dict[str, Any]] | dict[str, Any],
    *,
    has_gearbox: bool = False,
    gearbox_ratio: float | None = None,
    gearbox_stages: int = 1,
    output_power_W: float | None = None,
    min_gear_stage_loss_pct: float = 0.5,
    gear_loss_justification: str | None = None,
    tol_pct: float = 0.05,
    required_stages: list[str] | None = None,
) -> dict[str, Any]:
    """Validate an itemized subsystem loss budget for multi-stage drivetrains."""
    eta_sys = _to_finite_float(eta_system_pct)
    failures: list[str] = []
    error_codes: list[str] = []

    def _add_fail(code: str, msg: str) -> None:
        if code not in error_codes:
            error_codes.append(code)
        failures.append(f"{code}: {msg}")

    if eta_sys is None or not (0.0 < eta_sys <= 100.0):
        _add_fail(
            "LOSS_BUDGET_VIOLATION",
            f"eta_system_pct must be in (0, 100] (got {eta_system_pct!r}).",
        )
        eta_sys = float("nan")

    norm_stages: list[dict[str, Any]] = []
    if isinstance(stages, dict):
        for s_name, s_val in stages.items():
            if isinstance(s_val, dict):
                entry = dict(s_val)
                entry.setdefault("name", str(s_name))
                norm_stages.append(entry)
            else:
                fv = _to_finite_float(s_val)
                norm_stages.append({"name": str(s_name), "loss_W": fv})
    elif isinstance(stages, list):
        for s_val in stages:
            if isinstance(s_val, dict):
                norm_stages.append(dict(s_val))
    else:
        _add_fail("LOSS_BUDGET_INCOMPLETE", "stages must be a dict or list of stage dicts.")

    active_categories: dict[str, float] = {}
    parsed_stages: list[dict[str, Any]] = []
    eta_prod = 1.0
    any_eta = False
    sum_loss_W = 0.0
    any_loss_W = False
    gear_loss_pct_total = 0.0
    gear_loss_W_total = 0.0
    has_nonzero_gear_stage = False

    p_out = _to_finite_float(output_power_W)
    p_in_implied = (p_out / (eta_sys / 100.0)) if (p_out is not None and math.isfinite(eta_sys) and eta_sys > 0.0) else None

    for idx, st in enumerate(norm_stages):
        s_name = str(st.get("name") or f"stage_{idx}").strip()
        cat = _classify_stage_category(s_name, st.get("category"))
        s_eta_pct = _to_finite_float(st.get("eta_pct"))
        if s_eta_pct is None:
            raw_eta = _to_finite_float(st.get("eta"))
            if raw_eta is not None:
                s_eta_pct = raw_eta * 100.0 if raw_eta <= 1.0 else raw_eta
        s_loss_W = _to_finite_float(st.get("loss_W"))

        if s_eta_pct is not None:
            if not (0.0 < s_eta_pct <= 100.0):
                _add_fail("LOSS_BUDGET_VIOLATION", f"Stage '{s_name}' eta_pct={s_eta_pct} out of (0, 100].")
            else:
                eta_prod *= s_eta_pct / 100.0
                any_eta = True
        if s_loss_W is not None:
            if s_loss_W < 0.0:
                _add_fail("LOSS_BUDGET_VIOLATION", f"Stage '{s_name}' has negative loss_W={s_loss_W}.")
            else:
                sum_loss_W += s_loss_W
                any_loss_W = True

        stage_loss_pct = (
            (100.0 - s_eta_pct)
            if s_eta_pct is not None
            else ((s_loss_W / p_in_implied) * 100.0 if (s_loss_W is not None and p_in_implied and p_in_implied > 0.0) else None)
        )
        is_nonzero = bool(
            (s_loss_W is not None and s_loss_W > 0.0)
            or (s_eta_pct is not None and s_eta_pct < 100.0)
        )
        if cat is not None:
            active_categories[cat] = max(active_categories.get(cat, 0.0), (s_loss_W or 0.0) if s_loss_W is not None else (stage_loss_pct or 0.0))
            if cat == "gearbox_mesh_bearing" and is_nonzero:
                has_nonzero_gear_stage = True
                if s_loss_W is not None:
                    gear_loss_W_total += s_loss_W
                if stage_loss_pct is not None:
                    gear_loss_pct_total += stage_loss_pct

        parsed_stages.append(
            {
                "name": s_name,
                "category": cat,
                "eta_pct": round(s_eta_pct, 4) if s_eta_pct is not None else None,
                "loss_W": round(s_loss_W, 3) if s_loss_W is not None else None,
                "loss_pct_equiv": round(stage_loss_pct, 4) if stage_loss_pct is not None else None,
                "nonzero": is_nonzero,
            }
        )

    is_multistage = len(parsed_stages) >= 2 or bool(has_gearbox)
    req_cats: list[str]
    if required_stages is not None:
        req_cats = [str(c).strip().lower() for c in required_stages if str(c).strip()]
    elif is_multistage and math.isfinite(eta_sys) and eta_sys >= 95.0:
        req_cats = ["copper_i2r", "core_eddy", "windage_churning"]
        if has_gearbox:
            req_cats.append("gearbox_mesh_bearing")
    elif has_gearbox:
        req_cats = ["gearbox_mesh_bearing"]
    else:
        req_cats = []

    missing_cats = [c for c in req_cats if active_categories.get(c, 0.0) <= 0.0]
    if missing_cats:
        _add_fail(
            "LOSS_BUDGET_INCOMPLETE",
            f"Claimed efficiency {eta_sys:.2f}% on multi-stage drivetrain is missing non-zero "
            f"loss terms for required physical stage(s): {', '.join(missing_cats)}.",
        )

    # Check eta_system <= prod(eta_subsystems)
    eta_prod_pct: float | None = None
    if any_eta and math.isfinite(eta_sys):
        eta_prod_pct = eta_prod * 100.0
        if eta_sys > eta_prod_pct + float(tol_pct):
            _add_fail(
                "LOSS_BUDGET_VIOLATION",
                f"Claimed eta_system_pct ({eta_sys:.3f}%) exceeds product of subsystem "
                f"efficiencies ({eta_prod_pct:.3f}%, tol={tol_pct:.3f}%).",
            )

    # Check implied total loss covers sum of active loss terms
    implied_total_loss_W: float | None = None
    if p_out is not None and p_in_implied is not None and any_loss_W and math.isfinite(eta_sys):
        implied_total_loss_W = max(0.0, p_in_implied - p_out)
        loss_tol_W = max(1.0, (float(tol_pct) / 100.0) * p_in_implied)
        if sum_loss_W > implied_total_loss_W + loss_tol_W:
            _add_fail(
                "LOSS_BUDGET_VIOLATION",
                f"Sum of itemized losses ({sum_loss_W:.1f} W) exceeds total loss implied by "
                f"eta_system_pct={eta_sys:.2f}% ({implied_total_loss_W:.1f} W at P_out={p_out:.1f} W).",
            )
        elif not any_eta:
            eta_from_losses = (p_out / (p_out + sum_loss_W)) * 100.0 if (p_out + sum_loss_W) > 0 else 0.0
            eta_prod_pct = eta_from_losses
            if eta_sys > eta_from_losses + float(tol_pct):
                _add_fail(
                    "LOSS_BUDGET_VIOLATION",
                    f"Claimed eta_system_pct ({eta_sys:.3f}%) exceeds loss-budget efficiency "
                    f"({eta_from_losses:.3f}%).",
                )

    # Gearbox minimum loss sanity floor
    if has_gearbox and has_nonzero_gear_stage and not (gear_loss_justification and gear_loss_justification.strip()):
        min_floor_pct = float(min_gear_stage_loss_pct) * max(1, int(gearbox_stages))
        if gear_loss_pct_total > 0.0 and gear_loss_pct_total < min_floor_pct:
            _add_fail(
                "LOSS_BUDGET_VIOLATION",
                f"Planetary gearbox loss ({gear_loss_pct_total:.3f}%) is below minimum sanity floor "
                f"({min_floor_pct:.3f}% across {max(1, int(gearbox_stages))} stage(s)) without justification.",
            )

    passed = len(failures) == 0
    result: dict[str, Any] = {
        "event_type": "ENGINEERING_LOSS_BUDGET",
        "passed": passed,
        "error_code": error_codes[0] if error_codes else None,
        "error_codes": error_codes,
        "eta_system_pct": round(eta_sys, 4) if math.isfinite(eta_sys) else None,
        "eta_product_pct": round(eta_prod_pct, 4) if eta_prod_pct is not None else None,
        "has_gearbox": bool(has_gearbox),
        "gearbox_ratio": float(gearbox_ratio) if gearbox_ratio is not None else None,
        "output_power_W": round(p_out, 2) if p_out is not None else None,
        "sum_loss_W": round(sum_loss_W, 2) if any_loss_W else None,
        "implied_total_loss_W": round(implied_total_loss_W, 2) if implied_total_loss_W is not None else None,
        "required_categories": req_cats,
        "missing_categories": missing_cats,
        "stages": parsed_stages,
        "failures": failures,
    }
    if _loss_record_fn is not None:
        _loss_record_fn(result)
    if passed:
        print(
            f"[PASS] Loss budget: eta_sys={eta_sys:.2f}%, "
            f"{len(parsed_stages)} stage(s), missing={missing_cats}"
        )
    else:
        for msg in failures:
            _emit_fail(msg)
            print(f"[FAIL] {msg}")
    return result


def check_subsystem_envelope(
    subsystem_name: str,
    *,
    mass_kg: float,
    torque_Nm: float,
    has_stress_calc: bool = False,
    agma_bending_sf: float | None = None,
    agma_contact_sf: float | None = None,
    iso6336_bending_sf: float | None = None,
    iso6336_contact_sf: float | None = None,
    max_torque_density_Nm_per_kg: float = 400.0,
    min_sf: float = 1.0,
) -> dict[str, Any]:
    """Check whether a mechanical transmission/rotor stays within verified stress envelopes."""
    name = str(subsystem_name or "subsystem").strip()
    m = _to_finite_float(mass_kg)
    t = _to_finite_float(torque_Nm)
    max_td = float(max_torque_density_Nm_per_kg)
    sf_floor = float(min_sf)

    bend_sf = _to_finite_float(agma_bending_sf)
    if bend_sf is None:
        bend_sf = _to_finite_float(iso6336_bending_sf)
    cont_sf = _to_finite_float(agma_contact_sf)
    if cont_sf is None:
        cont_sf = _to_finite_float(iso6336_contact_sf)

    stress_standard: str | None = None
    if agma_bending_sf is not None or agma_contact_sf is not None:
        stress_standard = "AGMA"
    elif iso6336_bending_sf is not None or iso6336_contact_sf is not None:
        stress_standard = "ISO 6336"

    flags: list[str] = []
    failures: list[str] = []
    torque_density: float | None = None
    stress_verified = False

    if m is None or m <= 0.0 or t is None or t < 0.0:
        msg = (
            f"UNVERIFIED_SUBSYSTEM_ENVELOPE: '{name}' has invalid mass_kg={mass_kg!r} "
            f"or torque_Nm={torque_Nm!r}."
        )
        flags.append("UNVERIFIED_SUBSYSTEM_ENVELOPE")
        failures.append(msg)
    else:
        torque_density = t / m
        stress_verified = bool(
            has_stress_calc
            and bend_sf is not None
            and cont_sf is not None
            and bend_sf >= sf_floor
            and cont_sf >= sf_floor
        )
        if torque_density > max_td:
            if not has_stress_calc or bend_sf is None or cont_sf is None:
                msg = (
                    f"UNVERIFIED_SUBSYSTEM_ENVELOPE: '{name}' claims {torque_density:.1f} N*m/kg "
                    f"({t:.1f} N*m / {m:.2f} kg > {max_td:.1f} N*m/kg) without an explicit "
                    "AGMA/ISO 6336 gear-tooth bending & contact stress calculation."
                )
                flags.append("UNVERIFIED_SUBSYSTEM_ENVELOPE")
                failures.append(msg)
            elif bend_sf < sf_floor or cont_sf < sf_floor:
                msg = (
                    f"UNVERIFIED_SUBSYSTEM_ENVELOPE: '{name}' ({torque_density:.1f} N*m/kg) fails "
                    f"{stress_standard or 'gear'} stress safety factor floor {sf_floor:.2f} "
                    f"(bending_sf={bend_sf:.3f}, contact_sf={cont_sf:.3f})."
                )
                flags.append("UNVERIFIED_SUBSYSTEM_ENVELOPE")
                failures.append(msg)

    passed = len(failures) == 0
    result: dict[str, Any] = {
        "event_type": "ENGINEERING_SUBSYSTEM_ENVELOPE",
        "subsystem_name": name,
        "passed": passed,
        "error_code": flags[0] if flags else None,
        "flags": flags,
        "mass_kg": round(m, 4) if m is not None else None,
        "torque_Nm": round(t, 3) if t is not None else None,
        "torque_density_Nm_per_kg": round(torque_density, 3) if torque_density is not None else None,
        "max_torque_density_Nm_per_kg": max_td,
        "has_stress_calc": bool(has_stress_calc),
        "stress_standard": stress_standard,
        "bending_sf": round(bend_sf, 4) if bend_sf is not None else None,
        "contact_sf": round(cont_sf, 4) if cont_sf is not None else None,
        "stress_verified": stress_verified,
        "failures": failures,
    }
    if _envelope_record_fn is not None:
        _envelope_record_fn(result)
    if passed:
        td_txt = f"{torque_density:.1f} N*m/kg" if torque_density is not None else "n/a"
        print(f"[PASS] Subsystem envelope '{name}': {td_txt} (stress_verified={stress_verified})")
    else:
        for msg in failures:
            _emit_fail(msg)
            print(f"[FAIL] {msg}")
    return result


__all__ = [
    "set_audit_hooks",
    "check_bom_stoichiometry",
    "audit_metrics_stoichiometry_hint",
    "check_loss_budget",
    "check_subsystem_envelope",
]
