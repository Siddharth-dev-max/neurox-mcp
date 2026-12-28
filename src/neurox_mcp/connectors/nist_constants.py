from __future__ import annotations

import re

from scipy import constants as sc

from neurox_mcp.models import PhysicalConstant

_CODATA_SOURCE = "NIST CODATA / scipy.constants"


def _from_scipy(name: str, symbol: str, scipy_key: str, unit: str) -> PhysicalConstant:
    value, _scipy_unit, uncertainty = sc.physical_constants[scipy_key]
    return PhysicalConstant(
        name=name,
        symbol=symbol,
        value=float(value),
        unit=unit,
        uncertainty=float(uncertainty),
        source=_CODATA_SOURCE,
    )


_CONSTANTS: tuple[PhysicalConstant, ...] = (
    _from_scipy("Boltzmann constant", "k_B", "Boltzmann constant", "J/K"),
    _from_scipy("reduced Planck constant", "hbar", "reduced Planck constant", "J*s"),
    _from_scipy("Planck constant", "h", "Planck constant", "J*s"),
    _from_scipy("elementary charge", "q", "elementary charge", "C"),
    _from_scipy("speed of light in vacuum", "c", "speed of light in vacuum", "m/s"),
    _from_scipy("vacuum electric permittivity", "eps_0", "vacuum electric permittivity", "F/m"),
    _from_scipy("vacuum magnetic permeability", "mu_0", "vacuum mag. permeability", "N/A^2"),
    _from_scipy("electron mass", "m_e", "electron mass", "kg"),
    _from_scipy("proton mass", "m_p", "proton mass", "kg"),
    _from_scipy("Avogadro constant", "N_A", "Avogadro constant", "1/mol"),
    _from_scipy("molar gas constant", "R", "molar gas constant", "J/(mol*K)"),
    _from_scipy("Stefan-Boltzmann constant", "sigma_SB", "Stefan-Boltzmann constant", "W/(m^2*K^4)"),
    _from_scipy("fine-structure constant", "alpha", "fine-structure constant", "dimensionless"),
    _from_scipy("magnetic flux quantum", "Phi_0", "mag. flux quantum", "Wb"),
    _from_scipy("Newtonian constant of gravitation", "G", "Newtonian constant of gravitation", "m^3/(kg*s^2)"),
    _from_scipy("standard acceleration of gravity", "g_0", "standard acceleration of gravity", "m/s^2"),
    PhysicalConstant(
        name="thermal voltage at 300 K",
        symbol="V_T_300K",
        value=float(sc.k * 300.0 / sc.e),
        unit="V",
        uncertainty=0.0,
        source="Derived from NIST CODATA (k_B * 300 K / q) / scipy.constants",
    ),
)

_BY_SYMBOL: dict[str, PhysicalConstant] = {c.symbol: c for c in _CONSTANTS}

_ALIASES: dict[str, str] = {
    # Boltzmann constant
    "k_b": "k_B",
    "kb": "k_B",
    "k": "k_B",
    "boltzmann": "k_B",
    "boltzmann constant": "k_B",
    # Reduced Planck constant
    "hbar": "hbar",
    "h_bar": "hbar",
    "h-bar": "hbar",
    "dirac constant": "hbar",
    "reduced planck": "hbar",
    "reduced planck constant": "hbar",
    # Planck constant
    "h": "h",
    "planck": "h",
    "planck constant": "h",
    # Elementary charge
    "q": "q",
    "e": "q",
    "elementary charge": "q",
    "electron charge": "q",
    # Speed of light
    "c": "c",
    "c_0": "c",
    "c0": "c",
    "speed of light": "c",
    "speed of light in vacuum": "c",
    # Permittivity
    "eps_0": "eps_0",
    "eps0": "eps_0",
    "epsilon_0": "eps_0",
    "epsilon0": "eps_0",
    "vacuum permittivity": "eps_0",
    "vacuum electric permittivity": "eps_0",
    "permittivity of free space": "eps_0",
    # Permeability
    "mu_0": "mu_0",
    "mu0": "mu_0",
    "vacuum permeability": "mu_0",
    "vacuum magnetic permeability": "mu_0",
    "vacuum mag. permeability": "mu_0",
    "permeability of free space": "mu_0",
    # Electron mass
    "m_e": "m_e",
    "me": "m_e",
    "electron mass": "m_e",
    # Proton mass
    "m_p": "m_p",
    "mp": "m_p",
    "proton mass": "m_p",
    # Avogadro
    "n_a": "N_A",
    "na": "N_A",
    "avogadro": "N_A",
    "avogadro constant": "N_A",
    "avogadro number": "N_A",
    # Gas constant
    "r": "R",
    "gas constant": "R",
    "ideal gas constant": "R",
    "molar gas constant": "R",
    "universal gas constant": "R",
    # Stefan-Boltzmann
    "sigma_sb": "sigma_SB",
    "sigmasb": "sigma_SB",
    "sigma": "sigma_SB",
    "stefan-boltzmann": "sigma_SB",
    "stefan boltzmann": "sigma_SB",
    "stefan-boltzmann constant": "sigma_SB",
    # Fine-structure constant
    "alpha": "alpha",
    "fine-structure constant": "alpha",
    "fine structure constant": "alpha",
    # Magnetic flux quantum
    "phi_0": "Phi_0",
    "phi0": "Phi_0",
    "flux quantum": "Phi_0",
    "magnetic flux quantum": "Phi_0",
    "mag. flux quantum": "Phi_0",
    # Gravitational constant
    "g": "G",
    "newtonian constant of gravitation": "G",
    "gravitational constant": "G",
    # Standard gravity
    "g_0": "g_0",
    "g0": "g_0",
    "g_n": "g_0",
    "standard gravity": "g_0",
    "standard acceleration of gravity": "g_0",
    # Thermal voltage
    "v_t_300k": "V_T_300K",
    "v_t": "V_T_300K",
    "vt": "V_T_300K",
    "vt_300k": "V_T_300K",
    "thermal voltage": "V_T_300K",
    "thermal voltage at 300 k": "V_T_300K",
}

_QUERY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        r"\b(?:transistor|mosfet|fet|cmos|subthreshold|bandgap|semiconductor|diode|schottky|mos2|ws2|wse2|gan|sic|gaas|inp|silicon|tunneling|cutoff|sub-?0\.5\s*v)\b",
        ("k_B", "q", "V_T_300K", "eps_0", "m_e", "hbar", "h"),
    ),
    (
        r"\b(?:thermal\s+voltage|boltzmann|k_b|subthreshold\s+swing|arrhenius|diffusion|johnson\s+noise|kbt)\b",
        ("k_B", "q", "V_T_300K"),
    ),
    (
        r"\b(?:capacitance|capacitor|dielectric|permittivity|eps_0|epsilon_0|coulomb|electrostatic|gate\s+oxide|hfo2|sio2|hbn)\b",
        ("eps_0", "q"),
    ),
    (
        r"\b(?:induct(?:or|ance)|magnetic|permeability|mu_0|rf|microwave|antenna|maxwell|electromagnetic|impedance)\b",
        ("c", "eps_0", "mu_0"),
    ),
    (
        r"\b(?:photon|photonic|optical|laser|wavelength|frequency|ghz|thz|light|speed\s+of\s+light)\b",
        ("c", "h", "hbar", "eps_0", "mu_0"),
    ),
    (
        r"\b(?:quantum|tunnel(?:ing)?|schrodinger|planck|hbar|effective\s+mass|de\s+broglie|dirac|hall|fermi)\b",
        ("hbar", "h", "m_e", "q", "alpha"),
    ),
    (
        r"\b(?:superconduct(?:or|ing)|josephson|squid|flux\s+quantum|phi_0|qubit)\b",
        ("Phi_0", "hbar", "h", "q", "k_B"),
    ),
    (
        r"\b(?:blackbody|radiat(?:ion|ive)|stefan|emissiv|irradiance|sigma_sb)\b",
        ("sigma_SB", "k_B", "h", "c"),
    ),
    (
        r"\b(?:ideal\s+gas|molar|mole|avogadro|chem(?:istry|ical)|enthalpy|entropy|nernst|thermodynam|gas\s+constant)\b",
        ("N_A", "R", "k_B"),
    ),
    (
        r"\b(?:proton|hadron|isotope|nuclear|hydrogen)\b",
        ("m_p", "m_e", "q", "alpha"),
    ),
    (
        r"\b(?:gravit(?:y|ational)|orbit|orbital|kepler|celestial|escape\s+velocity|aerospace|free\s*fall)\b",
        ("G", "g_0"),
    ),
    (
        r"\b(?:fine[\s-]structure|qed|alpha)\b",
        ("alpha", "hbar", "c", "eps_0", "q"),
    ),
)

_COMPILED_RULES = tuple((re.compile(pattern, re.IGNORECASE), symbols) for pattern, symbols in _QUERY_RULES)
_MULTI_CHAR_ALIASES = tuple(
    (re.compile(rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])", re.IGNORECASE), symbol)
    for alias, symbol in sorted(_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)
    if len(alias) >= 2
)


def get_all_constants() -> list[PhysicalConstant]:
    """Return copies of all offline NIST CODATA constants."""
    return [c.model_copy(deep=True) for c in _CONSTANTS]


def lookup_constant(name_or_alias: str) -> PhysicalConstant | None:
    """Lookup a physical constant by symbol, name, or common alias."""
    key = " ".join(name_or_alias.strip().lower().split())
    if not key:
        return None
    symbol = _ALIASES.get(key)
    if symbol is None:
        return None
    return _BY_SYMBOL[symbol].model_copy(deep=True)


def constants_for_query(queries: list[str]) -> list[PhysicalConstant]:
    """Select relevant NIST CODATA constants for one or more search queries."""
    if not queries:
        return []

    combined = " \n ".join(q for q in queries if q and q.strip())
    if not combined:
        return []

    selected: set[str] = set()
    for regex, symbols in _COMPILED_RULES:
        if regex.search(combined):
            selected.update(symbols)

    for regex, symbol in _MULTI_CHAR_ALIASES:
        if regex.search(combined):
            selected.add(symbol)

    return [c.model_copy(deep=True) for c in _CONSTANTS if c.symbol in selected]
