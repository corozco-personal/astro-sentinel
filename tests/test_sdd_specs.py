"""
ASTRO SENTINEL - Automated SDD Regression Test Suite
Executes the Judges on core observatory contracts, veto gates, per-category metrics, and UI specs.
"""
import pytest
from sdd.contracts.candidate_contracts import (
    ExoplanetCandidateContract,
    ExoplanetTLSResults,
    ExoplanetPlanetaryParams,
    ExoplanetVetoAudit,
    BlackHoleCandidateContract
)
from sdd.judges.verification_judges import (
    CandidateQualityJudge,
    NotificationPolicyJudge,
    ArchitectureIntegrityJudge
)


class TestSDDCandidateGates:
    """Tests the strict veto gates ensuring no false alarms leak into Telegram or candidates list."""

    def test_genuine_exoplanet_passes_judge(self):
        payload = {
            "target_id": "TIC 355707036",
            "ra": 1.3685,
            "dec": -61.2258,
            "tls_results": {
                "tls_detected": True,
                "sde": 9.2,
                "period_days": 0.635,
                "t0_bjd": 1325.68,
                "transit_depth_ppm": 318.5,
                "duration_hours": 0.76
            },
            "planetary_params": {
                "planet_radius_earth": 1.95,
                "semi_major_axis_au": 0.0145,
                "equilibrium_temp_k": 2119.0,
                "classification": "Super-Earth",
                "in_habitable_zone": False
            },
            "veto_results": {
                "odd_even": {"is_eb": False, "delta_depth_sigma": 0.8},
                "secondary": {"secondary_detected": False}
            },
            "is_candidate": True,
            "verdict": "HIGH-CONFIDENCE EXOPLANET CANDIDATE (Super-Earth, Rp=1.95 R⊕, P=0.64d)"
        }

        judgment = CandidateQualityJudge.judge_exoplanet(payload)
        assert judgment["passed"] is True
        assert judgment["verdict"] == "APPROVED_CANDIDATE"
        assert NotificationPolicyJudge.can_notify_telegram("exoplanet", payload) is True

    def test_eclipsing_binary_veto_rejects_candidate(self):
        payload = {
            "target_id": "TIC 999999999",
            "tls_results": {"sde": 12.0},
            "veto_results": {
                "odd_even": {"is_eb": True, "delta_depth_sigma": 5.4},
                "secondary": {"secondary_detected": False}
            },
            "is_candidate": True,
            "verdict": "VETOED (False Positive): Odd-Even EB"
        }

        judgment = CandidateQualityJudge.judge_exoplanet(payload)
        assert judgment["passed"] is False
        assert judgment["verdict"] == "REJECTED_FALSE_POSITIVE"
        assert NotificationPolicyJudge.can_notify_telegram("exoplanet", payload) is False

    def test_secondary_eclipse_veto_rejects_candidate(self):
        payload = {
            "target_id": "TIC 888888888",
            "tls_results": {"sde": 10.5},
            "veto_results": {
                "odd_even": {"is_eb": False},
                "secondary": {"secondary_detected": True}
            },
            "is_candidate": True,
            "verdict": "VETOED (False Positive): Secondary Eclipse"
        }

        judgment = CandidateQualityJudge.judge_exoplanet(payload)
        assert judgment["passed"] is False
        assert NotificationPolicyJudge.can_notify_telegram("exoplanet", payload) is False

    def test_low_sde_threshold_rejects_candidate(self):
        payload = {
            "target_id": "TIC 777777777",
            "tls_results": {"sde": 5.8},  # Below 7.0σ requirement
            "is_candidate": True,
            "verdict": "Weak signal"
        }

        judgment = CandidateQualityJudge.judge_exoplanet(payload)
        assert judgment["passed"] is False
        assert any("TLS SDE" in v for v in judgment["violations"])

    def test_multi_planet_pre_whitening_iterative_detection(self):
        """Tests that two planets orbiting the same star are sequentially unmasked and detected."""
        import numpy as np
        import lightkurve as lk
        from pipeline.application.standalone_exoplanets import ExoplanetPipeline

        pipeline = ExoplanetPipeline()

        # Synthetic 2-planet system:
        # Planet 1: Period = 3.52d, Depth = 14,600 ppm (HD 209458 b archetype)
        # Planet 2: Period = 1.09d, Depth = 14,000 ppm (WASP-12 b archetype)
        p1 = 3.5247
        p2 = 1.0914
        time = np.linspace(0, 27, 4000)
        flux = np.ones_like(time)
        t0_1 = 0.5
        dur1 = (3.05 / 24.0)
        ph1 = ((time - t0_1) % p1) / p1
        flux[(ph1 < dur1/(2*p1)) | (ph1 > 1.0 - dur1/(2*p1))] -= 0.0146

        t0_2 = 0.2
        dur2 = (2.9 / 24.0)
        ph2 = ((time - t0_2) % p2) / p2
        flux[(ph2 < dur2/(2*p2)) | (ph2 > 1.0 - dur2/(2*p2))] -= 0.0140

        np.random.seed(42)
        flux += np.random.normal(0, 0.0005, len(time))

        lc = lk.LightCurve(time=time, flux=flux)
        eval_res = pipeline.analyze_target("TIC_MULTI_TEST", lc=lc)

        assert eval_res["status"] == "SUCCESS"
        assert eval_res["is_candidate"] is True
        assert "planets_in_system" in eval_res
        assert len(eval_res["planets_in_system"]) >= 2
        assert eval_res["is_multi_planet_system"] is True
        p_detected = [p["period_days"] for p in eval_res["planets_in_system"]]
        assert any(abs(p - 1.09) < 0.25 or abs(p * 2.0 - 1.09) < 0.25 for p in p_detected)
        assert any(abs(p - 3.52) < 0.35 or abs(p - 4.36) < 0.25 for p in p_detected)


class TestSDDArchitectureIntegrity:
    """Tests the architecture integrity guaranteeing multi-modal metric isolation."""

    def test_category_metrics_isolation_passes_judge(self):
        status_payload = {
            "total_processed": 3000,
            "total_candidates": 20,
            "category_metrics": {
                "bh": {"processed": 3000, "candidates": 0},
                "exo": {"processed": 1300, "candidates": 20},
                "transient": {"processed": 1300, "candidates": 0}
            }
        }

        judgment = ArchitectureIntegrityJudge.judge_status_response(status_payload)
        assert judgment["passed"] is True

    def test_inconsistent_candidate_sum_fails_judge(self):
        status_payload = {
            "total_processed": 3000,
            "total_candidates": 50,  # Contradicts sum (0 + 20 + 0 = 20)
            "category_metrics": {
                "bh": {"processed": 3000, "candidates": 0},
                "exo": {"processed": 1300, "candidates": 20},
                "transient": {"processed": 1300, "candidates": 0}
            }
        }

        judgment = ArchitectureIntegrityJudge.judge_status_response(status_payload)
        assert judgment["passed"] is False
        assert any("Inconsistent candidate count" in v for v in judgment["violations"])


def test_transit_epoch_tracks_shifted_observation_times():
    import numpy as np

    from pipeline.detectors.exoplanet_detectors import ExoplanetDetectorEngine

    time = np.linspace(0, 24, 2401)
    period = 3.0
    phase = ((time - 0.8 + period / 2) % period) - period / 2
    flux = 1.0 - 0.008 * np.exp(-0.5 * (phase / 0.05) ** 2)

    detector = ExoplanetDetectorEngine()
    original = detector.run_tls_analysis(time, flux, 2.9, 3.1)
    shifted = detector.run_tls_analysis(time + 2459000.31, flux, 2.9, 3.1)

    assert original["tls_detected"] and shifted["tls_detected"]
    assert shifted["period_days"] == pytest.approx(original["period_days"])
    assert shifted["t0_bjd"] - original["t0_bjd"] == pytest.approx(2459000.31, abs=1e-8)
