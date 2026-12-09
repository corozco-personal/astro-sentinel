"""
Automated SDD Benchmark & Calibration Suite
-------------------------------------------
Tests the ground-truth benchmark catalogs for all three Astro Sentinel categories:
1. Black Holes & Compact Binary Systems (Cygnus X-1, Gaia BH1, V404 Cygni, MAXI J1820+070, OGLE-2011-BLG-0462)
2. Confirmed Standard Exoplanets (HD 209458 b Osiris, WASP-12 b, Kepler-186 f, LHS 1140 b)
3. High-Energy Transients & Supernovae (SN 1987A, Proxima Superflare, SS Cygni)

Verifies:
- Physical detectors detect the astrophysical signatures with high fidelity.
- Scientific vetting filters (Odd-Even, Secondary Eclipse, Aperture Blending) protect against false positives.
- Official catalog cross-matching correctly rejects known objects from uncatalogued discovery alerts.
- Automated calibration rate achieves 100% across all modalities.
"""
import pytest
from pipeline.shared.validation.multi_modal_benchmark import (
    AutomatedMultiModalBenchmarkRunner,
    GROUND_TRUTH_BLACK_HOLES,
    GROUND_TRUTH_EXOPLANETS,
    GROUND_TRUTH_TRANSIENTS
)


class TestMultiModalCalibrationSuite:
    """Verifies that the observatory pipeline and physical detectors are calibrated against ground truth."""

    @pytest.fixture(scope="class")
    @classmethod
    def runner(cls):
        return AutomatedMultiModalBenchmarkRunner()

    def test_black_hole_catalog_calibration(self, runner):
        res = runner.run_black_hole_calibration()
        assert res["total_evaluated"] >= 5
        assert res["passed"] == res["total_evaluated"], f"Failed BH targets: {[t['name'] for t in res['targets'] if not t['overall_calibrated']]}"
        assert res["calibration_rate_percent"] == 100.0

    def test_exoplanet_catalog_calibration(self, runner):
        res = runner.run_exoplanet_calibration()
        assert res["total_evaluated"] >= 4
        assert res["passed"] == res["total_evaluated"], f"Failed Exo targets: {[t['name'] for t in res['targets'] if not t['overall_calibrated']]}"
        assert res["calibration_rate_percent"] == 100.0

    def test_transient_catalog_calibration(self, runner):
        res = runner.run_transient_calibration()
        assert res["total_evaluated"] >= 3
        assert res["passed"] == res["total_evaluated"], f"Failed Transient targets: {[t['name'] for t in res['targets'] if not t['overall_calibrated']]}"
        assert res["calibration_rate_percent"] == 100.0

    def test_full_system_calibration_audit(self, runner):
        audit = runner.run_full_calibration_audit()
        assert audit["overall_system_calibrated"] is True
        assert audit["overall_calibration_rate_percent"] == 100.0
        assert audit["total_targets_calibrated"] == audit["total_targets_evaluated"]
        assert len(audit["categories"]) == 3
