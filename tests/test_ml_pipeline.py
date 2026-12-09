"""
Unit Tests for Astro Sentinel ML & Deep Learning Modules
--------------------------------------------------------
Verifies:
1. UnsupervisedAnomalyDetector (Isolation Forest) separates quiet stars from flares/dips.
2. SupervisedExoplanetVetter (Random Forest + SVM) approves genuine planets and rejects EBs.
3. DeepTransitNet (1D-Conv + Deep MLP) distinguishes U-shaped transits from V-shaped EBs.
"""

import numpy as np
from pipeline.shared.ml import (
    UnsupervisedAnomalyDetector,
    SupervisedExoplanetVetter,
    DeepTransitNet,
)


def test_unsupervised_isolation_forest_flags_anomaly():
    detector = UnsupervisedAnomalyDetector()
    rng = np.random.default_rng(7)

    # Normal quiet star
    quiet_flux = 1.0 + rng.normal(0, 0.0005, 500)
    res_quiet = detector.score_lightcurve(quiet_flux)
    assert res_quiet["is_anomaly"] is False

    # Extreme transient / dipper anomaly
    anomalous_flux = 1.0 + rng.normal(0, 0.0005, 500)
    anomalous_flux[200:240] += 0.12  # huge 12% flare
    res_anom = detector.score_lightcurve(anomalous_flux)
    assert res_anom["is_anomaly"] is True
    assert res_anom["anomaly_score"] > res_quiet["anomaly_score"]


def test_supervised_rf_svm_vetter_separates_planet_from_eb():
    vetter = SupervisedExoplanetVetter()

    # Genuine Hot Jupiter / Sub-Neptune
    planet_res = vetter.predict(
        sde=18.0,
        depth_ppm=4500.0,
        period_days=3.2,
        tdr_ratio=0.85,
        odd_even_sigma=0.4,
        secondary_snr=0.2,
        n_epochs=8,
    )
    assert planet_res["ml_passed"] is True
    assert planet_res["ensemble_probability"] >= 0.75

    # Eclipsing Binary (large odd-even mismatch + secondary eclipse)
    eb_res = vetter.predict(
        sde=22.0,
        depth_ppm=25000.0,
        period_days=1.8,
        tdr_ratio=1.1,
        odd_even_sigma=9.5,
        secondary_snr=6.2,
        n_epochs=10,
    )
    assert eb_res["ml_passed"] is False
    assert eb_res["ensemble_probability"] < 0.4


def test_deep_transit_net_classifies_u_vs_v_morphology():
    net = DeepTransitNet(synthetic_demo=True)
    rng = np.random.default_rng(12)
    time = np.linspace(0, 20, 2000)
    period = 2.5
    t0 = 0.5
    dur_hours = 3.0
    dur_days = dur_hours / 24.0
    phase_offset = (time - t0 + 0.5 * period) % period - 0.5 * period

    # U-shaped planetary transit
    flux_u = 1.0 + rng.normal(0, 0.0004, len(time))
    in_tr = np.abs(phase_offset) < (dur_days / 2.0)
    u_factor = np.sqrt(np.maximum(0.0, 1.0 - (phase_offset[in_tr] / (dur_days / 2.0)) ** 2))
    flux_u[in_tr] -= 0.01 * (0.85 + 0.15 * u_factor)

    res_u = net.classify_transit(time, flux_u, period, t0, dur_hours)
    assert res_u["dl_passed"] is True
    assert res_u["u_shape_probability"] >= 0.5

    # V-shaped grazing eclipsing binary
    flux_v = 1.0 + rng.normal(0, 0.0004, len(time))
    v_width = dur_days * 1.4
    in_v = np.abs(phase_offset) < (v_width / 2.0)
    flux_v[in_v] -= 0.02 * (1.0 - np.abs(phase_offset[in_v]) / (v_width / 2.0))

    res_v = net.classify_transit(time, flux_v, period, t0, dur_hours)
    assert res_v["u_shape_probability"] < res_u["u_shape_probability"]
