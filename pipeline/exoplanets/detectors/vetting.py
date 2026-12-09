"""Astrophysical vetting filters for exoplanet transit candidates."""

from typing import Any, Dict

import numpy as np


def odd_even_depth_veto(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    depth: float,
) -> Dict[str, Any]:
    """
    Vetos eclipsing binaries (EBs) masquerading as exoplanets at 2x the true period.
    Compares transit depths of odd and even transit events.
    If |depth_odd - depth_even| / sigma > 3.0, it is flagged as an Eclipsing Binary.
    """
    transit_number = np.round((time - t0) / period)
    is_odd = transit_number % 2 != 0
    is_even = transit_number % 2 == 0

    phase = ((time - t0) % period) / period
    in_transit = (phase < 0.03) | (phase > 0.97)

    odd_flux = flux[in_transit & is_odd]
    even_flux = flux[in_transit & is_even]

    if len(odd_flux) < 5 or len(even_flux) < 5:
        return {"veto_applied": False, "is_eb": False, "delta_depth_sigma": 0.0}

    odd_depth = 1.0 - np.median(odd_flux)
    even_depth = 1.0 - np.median(even_flux)
    sigma = np.sqrt(np.var(odd_flux) / len(odd_flux) + np.var(even_flux) / len(even_flux)) + 1e-7
    delta_sigma = abs(odd_depth - even_depth) / sigma

    is_eb = bool(delta_sigma > 3.0)
    return {
        "veto_applied": True,
        "is_eb": is_eb,
        "delta_depth_sigma": float(delta_sigma),
        "odd_depth_ppm": float(odd_depth * 1e6),
        "even_depth_ppm": float(even_depth * 1e6),
    }


def secondary_eclipse_veto(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
) -> Dict[str, Any]:
    """
    Checks for a secondary eclipse around phase 0.5 (anti-transit).
    Detects self-luminous M-dwarf or white dwarf companions.
    """
    phase = ((time - t0) % period) / period
    secondary_mask = (phase > 0.45) & (phase < 0.55)
    out_of_transit = (phase > 0.1) & (phase < 0.4)

    if np.sum(secondary_mask) < 5 or np.sum(out_of_transit) < 20:
        return {"secondary_detected": False, "secondary_depth_ppm": 0.0}

    sec_depth = np.median(flux[out_of_transit]) - np.median(flux[secondary_mask])
    noise = np.std(flux[out_of_transit]) / np.sqrt(np.sum(secondary_mask))
    snr_sec = sec_depth / (noise + 1e-7)

    return {
        "secondary_detected": bool(snr_sec > 3.5),
        "secondary_depth_ppm": float(max(0.0, sec_depth) * 1e6),
        "secondary_snr": float(snr_sec),
    }


def verify_distinct_transit_epochs(
    time: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float,
) -> Dict[str, Any]:
    """
    Kepler / TESS standard: requires at least 3 distinct transit epochs.
    Filters out single transits, cosmic-ray dips, and instrumental glitches.
    """
    dur_days = duration_hours / 24.0
    transit_indices = np.round((time - t0) / period)
    unique_epochs = np.unique(transit_indices)

    observed_epochs = []
    points_per_epoch = []
    for epoch in unique_epochs:
        t_center = t0 + epoch * period
        in_transit = np.abs(time - t_center) < (dur_days / 2.0)
        count = int(np.sum(in_transit))
        if count >= 2:
            observed_epochs.append(int(epoch))
            points_per_epoch.append(count)

    n_distinct = len(observed_epochs)
    has_min_transits = (n_distinct >= 3) or (period > (time[-1] - time[0]) * 0.4 and n_distinct >= 2)

    return {
        "has_min_transits": bool(has_min_transits),
        "distinct_epochs_count": n_distinct,
        "observed_epochs": observed_epochs,
        "points_per_epoch": points_per_epoch,
        "reason": (
            f"Observed in {n_distinct} distinct epochs (threshold >= 3)"
            if has_min_transits
            else f"Insufficient distinct epochs ({n_distinct} < 3, possible single-glitch artifact)"
        ),
    }


def jackknife_transit_veto(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float,
) -> Dict[str, Any]:
    """
    Jackknife test (Robovetter): excludes the deepest single transit epoch and checks
    whether the remaining epochs still support the signal.
    """
    dur_days = duration_hours / 24.0
    transit_indices = np.round((time - t0) / period)
    unique_epochs = np.unique(transit_indices)

    epoch_depths = []
    for epoch in unique_epochs:
        t_center = t0 + epoch * period
        mask_tr = np.abs(time - t_center) < (dur_days / 2.0)
        if np.sum(mask_tr) >= 2:
            depth = 1.0 - np.median(flux[mask_tr])
            epoch_depths.append((epoch, depth))

    if len(epoch_depths) < 2:
        return {"passed": True, "details": "Fewer than 2 epochs for jackknife"}

    epoch_depths.sort(key=lambda x: x[1], reverse=True)
    deepest_epoch = epoch_depths[0][0]

    remaining_depths = [d for ep, d in epoch_depths if ep != deepest_epoch]
    median_remaining = float(np.median(remaining_depths))
    deepest_depth = epoch_depths[0][1]

    is_single_event_dominated = bool(deepest_depth > 3.5 * max(median_remaining, 1e-5))

    return {
        "passed": not is_single_event_dominated,
        "deepest_epoch": int(deepest_epoch),
        "deepest_depth_ppm": round(deepest_depth * 1e6, 1),
        "median_remaining_depth_ppm": round(median_remaining * 1e6, 1),
        "is_single_event_dominated": is_single_event_dominated,
    }


def transit_duration_ratio_veto(
    period_days: float,
    duration_hours: float,
    r_star_solar: float = 1.0,
    m_star_solar: float = 1.0,
) -> Dict[str, Any]:
    """
    TDR filter (Seager & Mallen-Ornelas 2003): checks whether observed transit duration
    is physically consistent with Keplerian orbital velocity.
    """
    p_hours = period_days * 24.0
    a_au = (m_star_solar * (period_days / 365.25) ** 2) ** (1 / 3)
    a_rsun = a_au * 215.032

    sin_theta = min(1.0, (r_star_solar * 1.25) / a_rsun)
    max_duration_hours = (p_hours / np.pi) * np.arcsin(sin_theta)

    is_physically_possible = (duration_hours <= max_duration_hours * 1.5) and (duration_hours >= 0.25)

    return {
        "passed": bool(is_physically_possible),
        "observed_duration_hours": round(duration_hours, 2),
        "max_physical_duration_hours": round(max_duration_hours, 2),
        "reason": (
            "Duration consistent with Keplerian orbital velocity"
            if is_physically_possible
            else f"Unphysical transit duration ({duration_hours:.1f}h > {max_duration_hours:.1f}h max physical limit)"
        ),
    }
