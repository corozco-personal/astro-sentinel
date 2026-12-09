"""Planetary radius, semi-major axis, equilibrium temperature, and habitable zone estimation."""

from typing import Any, Dict

import numpy as np


def derive_planetary_parameters(
    depth_ppm: float,
    period_days: float,
    r_star_solar: float = 1.0,
    m_star_solar: float = 1.0,
    teff: float = 5778.0,
) -> Dict[str, Any]:
    """
    Calculates physical planetary parameters:
    - Planetary radius: R_p = R_star * sqrt(depth)
    - Semi-major axis: a = (G M_star P^2 / (4 pi^2))^(1/3)
    - Equilibrium Temperature: T_eq = T_star * (R_star / (2 a))^(1/2) * (1 - A_B)^(1/4)
    - Planet Classification (Terrestrial, Super-Earth, Sub-Neptune, Gas Giant)
    - Habitable Zone (HZ) check
    """
    delta = depth_ppm * 1e-6
    r_planet_earth = float(np.sqrt(delta) * r_star_solar * 109.2)

    a_au = float((m_star_solar * (period_days / 365.25) ** 2) ** (1 / 3))
    a_rsun = a_au * 215.032
    t_eq_k = float(teff * np.sqrt(r_star_solar / (2.0 * a_rsun)) * (1.0 - 0.3) ** 0.25)

    if r_planet_earth < 1.25:
        classification = "Terrestrial (Earth-like)"
    elif r_planet_earth < 2.0:
        classification = "Super-Earth"
    elif r_planet_earth < 4.0:
        classification = "Sub-Neptune"
    elif r_planet_earth < 10.0:
        classification = "Neptunian"
    else:
        classification = "Gas Giant (Jovian)"

    in_habitable_zone = bool(180.0 <= t_eq_k <= 310.0)

    return {
        "planet_radius_earth": round(r_planet_earth, 2),
        "semi_major_axis_au": round(a_au, 4),
        "equilibrium_temp_k": round(t_eq_k, 1),
        "classification": classification,
        "in_habitable_zone": in_habitable_zone,
    }
