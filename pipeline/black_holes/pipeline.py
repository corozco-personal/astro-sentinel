"""
Scientific pipeline for black hole signatures and follow-up evidence.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Any
from pipeline.shared.domain.contracts import Finding, Observation
from pipeline.black_holes.detectors.microlensing import MicrolensingDetector
from pipeline.black_holes.detectors.ellipsoidal import EllipsoidalDetector
from pipeline.black_holes.detectors.self_lensing import SelfLensingDetector
from pipeline.black_holes.detectors.doppler_beaming import DopplerBeamingDetector
from pipeline.black_holes.detectors.accretion_flickering import AccretionFlickeringDetector
from pipeline.shared.detectors.bls_detector import BoxLeastSquaresDetector
from pipeline.shared.detectors.centroid_veto import CentroidVetoFilter
from pipeline.black_holes.detectors.eccentric_harmonics import EccentricHarmonicsAndPhaseFilter
from pipeline.black_holes.analysis.bayesian_mcmc import BayesianMCMCAnalyzer
from pipeline.black_holes.analysis.kinematic_kick import KinematicKickAnalyzer
from pipeline.black_holes.analysis.roche_analyzer import RocheLobeAnalyzer
import numpy as np
from pipeline.safe_logger import safe_print as print

if TYPE_CHECKING:
    from config import PipelineConfig


class BlackHolePipeline:
    def __init__(self, *, assess_novelty, verify_candidate, inspect_spectrum, config: PipelineConfig,
                 neural_model=None):
        self.config = config
        self.neural_model = neural_model
        self.microlensing_detector = MicrolensingDetector(
            min_magnification=self.config.microlensing.min_magnification,
            min_tE=self.config.microlensing.min_tE_days,
            max_tE=self.config.microlensing.max_tE_days
        )
        self.ellipsoidal_detector = EllipsoidalDetector(
            min_period=self.config.ellipsoidal.min_period_days,
            max_period=self.config.ellipsoidal.max_period_days,
            min_snr=self.config.ellipsoidal.min_power_snr
        )
        self.self_lensing_detector = SelfLensingDetector()
        self.doppler_detector = DopplerBeamingDetector()
        self.flickering_detector = AccretionFlickeringDetector()
        self.bls_detector = BoxLeastSquaresDetector()
        self.centroid_filter = CentroidVetoFilter()
        self.eccentric_filter = EccentricHarmonicsAndPhaseFilter()
        self.mcmc_analyzer = BayesianMCMCAnalyzer()
        self.kinematic_analyzer = KinematicKickAnalyzer()
        self.roche_analyzer = RocheLobeAnalyzer()
        self.assess_novelty = assess_novelty
        self.verify_candidate = verify_candidate
        self.inspect_spectrum = inspect_spectrum

    def evaluate(self, observation: Observation) -> Finding:
        details = self.evaluate_in_memory(observation.target_id, observation.lightcurve, observation.catalog)
        assessment = details["assessment"]
        return Finding(assessment.get("undocumented_candidate", False), assessment.get("verdict", ""), details)

    def evaluate_in_memory(self, target_id: str, lc: Any, cross_match: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a previously prepared light curve and catalog match."""
        print(f"[Pipeline] Analyzing black hole signatures for {target_id}")

        # 2. Microlensing analysis (Paczyński 1986 / Sahu et al. 2022)
        print("[Pipeline] Evaluating Gravitational Microlensing model...")
        micro_res = self.microlensing_detector.evaluate(lc)
        print(f"[BlackHole:{target_id}] Microlensing -> candidate={micro_res.get('is_candidate')} | A_max={micro_res.get('peak_magnification')} | tE={micro_res.get('tE_days')}")

        # 3. Fetch stellar metadata from TIC
        tic_info = cross_match.get("tic_info", {})
        star_mass = tic_info.get("mass") or 1.0
        star_rad = tic_info.get("rad") or 1.5
        kinematic_res = self.kinematic_analyzer.evaluate_kinematics(
            pmra=tic_info.get("pmRA") or tic_info.get("pmra"),
            pmdec=tic_info.get("pmDEC") or tic_info.get("pmdec"),
            parallax_mas=tic_info.get("plx") or tic_info.get("parallax"),
        )

        # 4. Ellipsoidal Modulation (Morris 1985 / Gomel et al. 2021)
        print("[Pipeline] Evaluating ellipsoidal modulation and Morris model...")
        ellip_res = self.ellipsoidal_detector.evaluate(lc, star_mass=star_mass, star_rad=star_rad)
        print(f"[BlackHole:{target_id}] Ellipsoidal -> candidate={ellip_res.get('is_candidate')} | P={ellip_res.get('orbital_period_days')}d | SNR={ellip_res.get('snr')}")
        neural_signature = {"status": "model_unavailable"}
        if self.neural_model is not None:
            neural_signature = self.neural_model.evaluate(
                lc.time.value, lc.flux.value, ellip_res.get("orbital_period_days"),
            )
        print(f"[BlackHole:{target_id}] BlackHoleSignatureNet -> {neural_signature}")
        print(f"[BlackHole:{target_id}] KinematicKick -> available={kinematic_res.get('kinematics_available')} | v_tan={kinematic_res.get('tangential_velocity_km_s')} km/s | runaway={kinematic_res.get('is_runaway_natal_kick')}")

        # 5. Self-Lensing in Binary (Agol 2002 / Kruse & Agol 2014)
        print("[Pipeline] Evaluating Self-Lensing magnification pulses...")
        self_lens_res = self.self_lensing_detector.evaluate(lc, orbital_period_days=ellip_res.get("orbital_period_days"))

        # 6. Relativistic Doppler Beaming (Mazeh & Faigler 2010)
        print("[Pipeline] Evaluating relativistic Doppler Beaming...")
        doppler_res = self.doppler_detector.evaluate(lc, orbital_period_days=ellip_res.get("orbital_period_days"), star_mass=star_mass)

        # 7. Accretion and RMS–Flux Relation (Uttley et al. 2005)
        print("[Pipeline] Evaluating aperiodic variability and RMS–Flux relation...")
        flicker_res = self.flickering_detector.evaluate(lc)

        # 8. Box Least Squares (BLS) for Circumstellar Disk Eclipses
        print("[Pipeline] Evaluating BLS for disk eclipses...")
        bls_res = self.bls_detector.evaluate(lc)

        # 9. Centroid Veto Filter (Pixel Centroid Shift)
        print("[Pipeline] Verifying TESS PRF centroid stability...")
        centroid_res = self.centroid_filter.evaluate(lc)

        # 10. Phase Persistence and Eccentricity Harmonics Filter (3f, 4f)
        print("[Pipeline] Evaluating phase coherence and eccentric harmonics (anti-starspot)...")
        ecc_res = self.eccentric_filter.evaluate(lc, orbital_period_days=ellip_res.get("orbital_period_days"))

        # 11. Roche Lobe Geometry (Eggleton 1983)
        roche_res = self.roche_analyzer.calculate_roche_geometry(
            m_primary=star_mass,
            m_bh=ellip_res.get("estimated_compact_mass_msun", 6.0),
            period_days=ellip_res.get("orbital_period_days", 4.0),
            r_star_rsun=star_rad
        )

        # Select best physical model detected
        candidates_list = [d for d in [micro_res, self_lens_res, ellip_res, doppler_res, flicker_res, bls_res] if d.get("is_candidate")]
        best_detection = candidates_list[0] if candidates_list else ellip_res

        # VETO 1: Centroid shift (background contaminating star)
        if centroid_res.get("is_blended_background_artifact"):
            print(f"[Pipeline] Centroid veto triggered: variation attributable to background contaminant ({centroid_res.get('centroid_shift_arcsec', 0):.1f} arcsec)")
            best_detection = {
                "is_candidate": False,
                "type": "Rejected by Centroid Shift",
                "reason": f"False positive from background blended binary (centroid shift {centroid_res.get('centroid_shift_arcsec', 0):.1f}\")"
            }

        # VETO 2: Phase drift from rotating starspots
        if ecc_res.get("is_stellar_spot_artifact") and best_detection.get("is_candidate"):
            print(f"[Pipeline] Starspot veto triggered: temporal phase incoherence ({ecc_res.get('phase_coherence', 0):.2f})")
            best_detection = {
                "is_candidate": False,
                "type": "Rejected by Starspot Variability",
                "reason": f"Orbital phase incoherence ({ecc_res.get('phase_coherence', 0):.2f}): consistent with active starspot evolution."
            }

        # Novelty assessment (undocumented candidate check)
        assessment = self.assess_novelty(cross_match, best_detection)

        # Multi-observatory auto-verification (strict veto filter)
        auto_verification = None
        if assessment.get("undocumented_candidate"):
            print(f"[Pipeline] Running Multi-Observatory Auto-Verification (Gaia / Chandra / OV Limit)...")
            auto_verification = self.verify_candidate(
                target_id=target_id,
                detection=best_detection,
                tic_info=cross_match.get("tic_info")
            )
            v_score = auto_verification.get("final_score", 0)
            v_status = auto_verification.get("status", "")
            print(f"[Pipeline] Auto-Verification Result: Score {v_score}/100 [{v_status}]")
            print(f"[Pipeline]    {auto_verification.get('verdict')}")

            # Strict filter: if verification concludes common stellar binary or inconclusive (<60%), revoke candidate status.
            if v_score < 60 or v_status == "INCONCLUSIVE_OR_STELLAR":
                assessment["undocumented_candidate"] = False
                assessment["confidence"] = "Low"
                assessment["verdict"] = f"DISCARDED BY MULTI-OBSERVATORY VETO: Score {v_score}% - Compatible with standard stellar binary/blended artifact."
            else:
                assessment["auto_verification"] = auto_verification
                assessment["verdict"] = f"{assessment['verdict']} | {auto_verification.get('verdict')}"

                # Bayesian MCMC inference for strong confirmed candidates
                print(f"[Pipeline] Running Bayesian MCMC (emcee) for mass posterior estimation...")
                try:
                    time_v = np.ascontiguousarray(lc.time.value, dtype=float)
                    flux_v = np.ascontiguousarray(lc.flux.value, dtype=float)
                    flux_err_v = getattr(lc, 'flux_err', None)
                    err_v = np.ascontiguousarray(flux_err_v.value, dtype=float) if flux_err_v is not None else np.full_like(flux_v, 0.005)
                    valid_m = np.isfinite(time_v) & np.isfinite(flux_v) & np.isfinite(err_v)
                    mcmc_res = self.mcmc_analyzer.fit_bh_posterior(
                        time_v[valid_m], flux_v[valid_m], err_v[valid_m],
                        initial_period=best_detection.get("orbital_period_days", 5.0),
                        initial_mass=best_detection.get("estimated_compact_mass_msun", 6.0)
                    )
                    assessment["mcmc_posteriors"] = mcmc_res
                    print(f"[Pipeline] 📊 MCMC Posterior: M_BH = {mcmc_res['bh_mass_msun_median']} +{mcmc_res['bh_mass_msun_err_plus']}/-{mcmc_res['bh_mass_msun_err_minus']} M_☉")
                except Exception as e_mcmc:
                    print(f"[Pipeline] MCMC notice: {e_mcmc}")

                # Gaia DR3 spectral inspection (XP/RP)
                t_ra = cross_match.get("tic_info", {}).get("ra")
                t_dec = cross_match.get("tic_info", {}).get("dec")
                if t_ra is not None and t_dec is not None:
                    spec_res = self.inspect_spectrum(t_ra, t_dec)
                    assessment["gaia_spectrum"] = spec_res

        # Extract sampled photometry for interactive visualization (Plotly in dashboard)
        times_sample = lc.time.value
        flux_sample = lc.flux.value
        # Downsample to ~400 points for fast web transfer
        if len(times_sample) > 400:
            step = len(times_sample) // 400
            times_sample = times_sample[::step]
            flux_sample = flux_sample[::step]

        result = {
            "target_id": target_id,
            "status": "SUCCESS",
            "is_candidate": best_detection.get("is_candidate", False),
            "detection_details": best_detection,
            "validation_results": {
                "microlensing": micro_res,
                "ellipsoidal_modulation": ellip_res,
                "neural_orbital_signature": neural_signature,
                "self_lensing": self_lens_res,
                "doppler_beaming": doppler_res,
                "accretion_flickering": flicker_res,
                "box_least_squares": bls_res,
                "centroid_veto": centroid_res,
                "phase_coherence": ecc_res,
                "roche_geometry": roche_res,
                "kinematic_kick": kinematic_res,
                "novelty_and_follow_up": assessment,
                "multi_observatory_verification": auto_verification,
            },
            "simbad_info": cross_match,
            "assessment": assessment,
            "auto_verification": auto_verification,
            "raw_lightcurve": lc,
            "lightcurve_sample": {
                "time": [round(float(t), 4) for t in times_sample],
                "flux": [round(float(f), 4) for f in flux_sample]
            },
        }

        print(f"[Pipeline] Verdict: {assessment.get('verdict')}")
        print(f"[Pipeline] Undocumented Black Hole Candidate?: {assessment.get('undocumented_candidate')}")
        return result
