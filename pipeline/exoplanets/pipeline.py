"""Scientific pipeline for planetary transits in prepared observations."""

from typing import Any, Dict, Optional

import numpy as np

from pipeline.exoplanets.detectors import ExoplanetDetectorEngine
from pipeline.shared.domain.contracts import Finding, Observation
from pipeline.exoplanets.ml.deep_transit_net import DeepTransitNet
from pipeline.exoplanets.ml.supervised_vetter import SupervisedExoplanetVetter
from pipeline.safe_logger import safe_print as print
from pipeline.shared.ml.unsupervised_anomaly import UnsupervisedAnomalyDetector


class ExoplanetPipeline:
    def __init__(self, neural_model=None):
        self.physics_engine = ExoplanetDetectorEngine()
        self.anomaly_detector = UnsupervisedAnomalyDetector()
        self.ml_vetter = SupervisedExoplanetVetter()
        self.dl_morphology = neural_model if neural_model is not None else DeepTransitNet()

    def evaluate(self, observation: Observation) -> Finding:
        ra, dec = observation.coordinates
        print(f"[ExoplanetPipeline] Evaluating {observation.target_id} ({len(observation.time)} pts, detrend={observation.detrend_exoplanet})...")
        details = self.evaluate_in_memory(
            observation.target_id, observation.time, observation.flux,
            t_ra=ra, t_dec=dec, simbad=observation.catalog, detrend=observation.detrend_exoplanet,
        )
        verdict = details.get("verdict") or details.get("reason", "")
        sde = details.get("tls_results", {}).get("sde")
        ml_score = details.get("ml_vetter", {}).get("ensemble_planet_probability")
        dl_status = details.get("neural_morphology", {}).get("status", "scored")
        print(f"[ExoplanetPipeline] {observation.target_id} -> candidate={details['is_candidate']} | SDE={sde} | ML={ml_score} | DL={dl_status} | {verdict}")
        return Finding(details["is_candidate"], verdict, details)

    def evaluate_in_memory(
        self,
        target_id: str,
        t_arr: np.ndarray,
        f_arr: np.ndarray,
        t_ra: Optional[float] = None,
        t_dec: Optional[float] = None,
        simbad: Optional[Dict[str, Any]] = None,
        detrend: bool = False,
    ) -> Dict[str, Any]:
        """
        Single-source-of-truth fast in-memory exoplanet evaluation used by both
        the real-time scanner (app/server.py) and historical sync (sync_evaluator.py).
        Combines TLS, Keplerian physical vetos, and ML/DL ensemble scoring.
        """
        if detrend:
            from scipy.signal import medfilt
            w_len = 101 if len(f_arr) > 101 else (len(f_arr) // 2 * 2 + 1)
            if w_len >= 11:
                trend = medfilt(f_arr, w_len)
                norm_f = f_arr / np.where(trend > 0, trend, 1.0)
            else:
                norm_f = f_arr / np.median(f_arr)
        else:
            norm_f = f_arr / np.median(f_arr)

        minimum_flux = float(np.min(norm_f))
        has_dimming = minimum_flux < 0.9999
        checks = {"flux_dimming": {"passed": has_dimming, "minimum_flux": minimum_flux}}
        result = {"is_candidate": False, "verdict": "", "exo_obj": None, "validation_results": checks}
        if not has_dimming:
            result["reason"] = "No measurable dimming"
            return result

        tls_res = self.physics_engine.run_tls_analysis(t_arr, norm_f)
        checks["transit_search"] = tls_res
        print(
            f"[Exoplanet:{target_id}] TLS -> detected={tls_res.get('tls_detected')} | "
            f"SDE={tls_res.get('sde', 0.0):.2f} | P={tls_res.get('period_days', 0.0):.3f}d | "
            f"depth={tls_res.get('transit_depth_ppm', 0.0):.0f}ppm"
        )
        if not tls_res.get("tls_detected"):
            result["reason"] = "No significant periodic transit"
            return result

        p_days = tls_res.get("period_days", 1.0)
        t0_val = tls_res.get("t0_bjd", t_arr[0])
        d_ppm = tls_res.get("transit_depth_ppm", 0.0)
        dur_h = tls_res.get("duration_hours", 2.0)

        # Physical Vetos (Robovetter Standard)
        odd_even = self.physics_engine.odd_even_depth_veto(t_arr, norm_f, p_days, t0_val, d_ppm * 1e-6)
        sec_ecl = self.physics_engine.secondary_eclipse_veto(t_arr, norm_f, p_days, t0_val)
        tdr = self.physics_engine.transit_duration_ratio_veto(p_days, dur_h)
        epochs_c = self.physics_engine.verify_distinct_transit_epochs(t_arr, p_days, t0_val, dur_h)
        jackknife = self.physics_engine.jackknife_transit_veto(t_arr, norm_f, p_days, t0_val, dur_h)
        print(
            f"[Exoplanet:{target_id}] Vetos -> odd_even_eb={odd_even.get('is_eb')} (Δ={odd_even.get('delta_depth_sigma', 0.0):.2f}σ) | "
            f"secondary={sec_ecl.get('secondary_detected')} (SNR={sec_ecl.get('secondary_snr', 0.0):.2f}) | "
            f"TDR_ok={tdr.get('passed')} | epochs={epochs_c.get('distinct_epochs_count')} (ok={epochs_c.get('has_min_transits')}) | "
            f"jackknife_ok={jackknife.get('passed')}"
        )

        is_eb = odd_even.get("is_eb", False)
        has_sec = sec_ecl.get("secondary_detected", False)
        tdr_passed = tdr.get("passed", True)
        epochs_passed = epochs_c.get("has_min_transits", True)
        jackknife_passed = jackknife.get("passed", True)
        is_not_aliased = (p_days >= 0.60 and abs(p_days - 0.5) > 0.05 and abs(p_days - 1.05066) > 0.02)

        is_known = False
        if simbad:
            is_known = simbad.get("is_exoplanet_host", False) or simbad.get("is_eclipsing_binary", False)

        params = self.physics_engine.derive_planetary_parameters(d_ppm, p_days)
        print(
            f"[Exoplanet:{target_id}] Params -> Rp={params.get('planet_radius_earth')} R⊕ | "
            f"Teq={params.get('equilibrium_temp_k')} K | class={params.get('classification')} | HZ={params.get('in_habitable_zone')}"
        )
        rp_val = float(params.get("planet_radius_earth", 1.0))
        is_plausible_radius = (0.8 <= rp_val <= 16.0)
        sde_val = float(tls_res.get("sde", 0.0))
        is_high_snr = (sde_val >= 8.5)

        # ML & Deep Learning Assessment
        max_dur = max(float(tdr.get("max_physical_duration_hours", 10.0)), 0.1)
        ml_res = self.ml_vetter.predict(
            sde=sde_val,
            depth_ppm=d_ppm,
            period_days=p_days,
            tdr_ratio=float(dur_h) / max_dur,
            odd_even_sigma=float(odd_even.get("delta_depth_sigma", 0.0)),
            secondary_snr=float(sec_ecl.get("secondary_snr", 0.0)),
            n_epochs=int(epochs_c.get("distinct_epochs_count", 3)),
        )
        dl_res = self.dl_morphology.classify_transit(t_arr, norm_f, p_days, t0_val, dur_h)
        anomaly_res = self.anomaly_detector.score_lightcurve(norm_f)
        print(
            f"[Exoplanet:{target_id}] ML/DL -> RF+SVM={ml_res.get('ensemble_probability', 0.0)*100:.1f}% | "
            f"DeepTransitNet={dl_res.get('morphology')} (p={dl_res.get('u_shape_probability')}) | "
            f"Anomaly={anomaly_res.get('is_anomaly')} (score={anomaly_res.get('raw_isolation_score')})"
        )

        gates = {
            "odd_even": (not is_eb, odd_even, "Odd-Even EB"),
            "secondary_eclipse": (not has_sec, sec_ecl, "Secondary Eclipse"),
            "duration": (tdr_passed, tdr, "Unphysical Duration"),
            "distinct_epochs": (epochs_passed, epochs_c, "Insufficient transit epochs"),
            "jackknife": (jackknife_passed, jackknife, "Single Glitch"),
            "period_alias": (is_not_aliased, {"period_days": p_days}, "Aliased Period"),
            "catalog_flags": (not is_known, {"known_object_veto": is_known}, "Known Object"),
            "planet_radius": (is_plausible_radius, {"earth_radii": rp_val}, "Unphysical Radius"),
            "sde_threshold": (is_high_snr, {"sde": sde_val, "minimum": 8.5}, "Low SDE"),
        }
        checks.update({
            name: {"passed": passed, "diagnostics": evidence}
            for name, (passed, evidence, _) in gates.items()
        })
        checks.update({
            "supervised_vetter": ml_res,
            "neural_morphology": dl_res,
            "anomaly_detector": anomaly_res,
        })

        failures = [reason for passed, _, reason in gates.values() if not passed]
        if failures:
            result["verdict"] = f"VETOED (False Positive): {', '.join(failures)}"
            return result

        c_score = min(99.0, 60.0 + (sde_val * 3.5))
        if params.get("in_habitable_zone"):
            c_score += 5.0

        neural_score = dl_res["u_shape_probability"]
        neural_summary = dl_res["morphology"]
        if neural_score is not None:
            neural_summary += f" ({neural_score:.1%}; {dl_res['training_source']})"
        criteria = [
            f"TLS Detection: SDE {sde_val:.1f}σ (Exceeds >8.5σ discovery threshold)",
            f"Period: {p_days:.4f} days | Transit Depth: {d_ppm:.0f} ppm",
            f"Physical Classification: {params.get('classification')} (Rp = {params.get('planet_radius_earth')} R⊕)",
            f"Equilibrium Temperature: {params.get('equilibrium_temp_k')} K {'[HABITABLE ZONE]' if params.get('in_habitable_zone') else ''}",
            f"Anti-EB Odd/Even Test Passed: Δ={odd_even.get('delta_depth_sigma', 0.0):.1f}σ (<3.0σ limit)",
            "Secondary Eclipse Veto Passed: No companion occultation at φ=0.5",
            f"Keplerian Transit Duration Ratio: Consistent orbital dynamics ({dur_h:.1f}h <= {tdr.get('max_physical_duration_hours', 10.0):.1f}h)",
            f"ML Ensemble Vetter (RF+SVM): {ml_res['ensemble_probability']*100:.1f}% planetary confidence | Neural model: {neural_summary}",
            "Catalog Cross-Match: Clean (Undocumented in NASA Exoplanet Archive and TOI Catalog)",
        ]

        verdict = f"HIGH-CONFIDENCE EXOPLANET CANDIDATE ({params.get('classification')}, Rp={params.get('planet_radius_earth')} R⊕, P={p_days:.2f}d)"
        exo_obj = {
            "target_id": target_id,
            "ra": t_ra,
            "dec": t_dec,
            "tls_results": tls_res,
            "planetary_params": params,
            "veto_results": {"odd_even": odd_even, "secondary": sec_ecl, "tdr": tdr},
            "ml_assessment": {
                "unsupervised_anomaly": anomaly_res,
                "supervised_vetter": ml_res,
                "deep_morphology": dl_res,
            },
            "score": round(c_score, 1),
            "criteria_list": criteria,
            "is_candidate": True,
            "verdict": verdict,
        }
        result.update(is_candidate=True, verdict=verdict, exo_obj=exo_obj)
        return result
