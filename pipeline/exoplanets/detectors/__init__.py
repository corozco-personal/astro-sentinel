"""Exoplanet detectors package with ExoplanetDetectorEngine facade."""

from typing import Any, Dict, Tuple

import numpy as np

from pipeline.exoplanets.detectors.planetary_parameters import derive_planetary_parameters
from pipeline.exoplanets.detectors.tls_search import mask_transit_window, run_tls_analysis
from pipeline.exoplanets.detectors.vetting import (
    jackknife_transit_veto,
    odd_even_depth_veto,
    secondary_eclipse_veto,
    transit_duration_ratio_veto,
    verify_distinct_transit_epochs,
)


class ExoplanetDetectorEngine:
    """Facade exposing exoplanet transit search, vetting, and parameter derivation."""

    def run_tls_analysis(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        min_period: float = 0.5,
        max_period: float = 20.0,
    ) -> Dict[str, Any]:
        return run_tls_analysis(time, flux, min_period=min_period, max_period=max_period)

    def odd_even_depth_veto(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        period: float,
        t0: float,
        depth: float,
    ) -> Dict[str, Any]:
        return odd_even_depth_veto(time, flux, period, t0, depth)

    def secondary_eclipse_veto(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        period: float,
        t0: float,
    ) -> Dict[str, Any]:
        return secondary_eclipse_veto(time, flux, period, t0)

    def verify_distinct_transit_epochs(
        self,
        time: np.ndarray,
        period: float,
        t0: float,
        duration_hours: float,
    ) -> Dict[str, Any]:
        return verify_distinct_transit_epochs(time, period, t0, duration_hours)

    def jackknife_transit_veto(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        period: float,
        t0: float,
        duration_hours: float,
    ) -> Dict[str, Any]:
        return jackknife_transit_veto(time, flux, period, t0, duration_hours)

    def transit_duration_ratio_veto(
        self,
        period_days: float,
        duration_hours: float,
        r_star_solar: float = 1.0,
        m_star_solar: float = 1.0,
    ) -> Dict[str, Any]:
        return transit_duration_ratio_veto(
            period_days,
            duration_hours,
            r_star_solar=r_star_solar,
            m_star_solar=m_star_solar,
        )

    def mask_transit_window(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        period: float,
        t0: float,
        duration_hours: float,
        padding_factor: float = 1.2,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return mask_transit_window(
            time,
            flux,
            period,
            t0,
            duration_hours,
            padding_factor=padding_factor,
        )

    def derive_planetary_parameters(
        self,
        depth_ppm: float,
        period_days: float,
        r_star_solar: float = 1.0,
        m_star_solar: float = 1.0,
        teff: float = 5778.0,
    ) -> Dict[str, Any]:
        return derive_planetary_parameters(
            depth_ppm,
            period_days,
            r_star_solar=r_star_solar,
            m_star_solar=m_star_solar,
            teff=teff,
        )


__all__ = [
    "ExoplanetDetectorEngine",
    "run_tls_analysis",
    "mask_transit_window",
    "odd_even_depth_veto",
    "secondary_eclipse_veto",
    "verify_distinct_transit_epochs",
    "jackknife_transit_veto",
    "transit_duration_ratio_veto",
    "derive_planetary_parameters",
]
