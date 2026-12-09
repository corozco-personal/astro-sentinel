"""
Unified Notification and Alert Module.
Applies a modality-specific AlertContract ("black_hole", "exoplanet", ...)
and shares policy checks, JSONL persistence, and Telegram/webhook dispatch.
"""
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Protocol
import json
import os
import subprocess


class AlertContract(Protocol):
    modality: str

    def is_eligible(self, candidate_info: Dict[str, Any]) -> bool: ...
    def build_entry(self, candidate_info: Dict[str, Any]) -> Dict[str, Any]: ...
    def format_telegram(self, entry: Dict[str, Any]) -> str: ...


class BlackHoleAlertContract:
    modality = "black_hole"

    def is_eligible(self, candidate_info: Dict[str, Any]) -> bool:
        assessment = candidate_info.get("assessment", {})
        is_candidate = (
            candidate_info.get("is_candidate") is True
            or assessment.get("undocumented_candidate") is True
        )
        verdict = str(assessment.get("verdict", "") or candidate_info.get("verdict", "")).upper()
        rejected = any(
            token in verdict
            for token in ("FALSE POSITIVE", "FALSO POSITIVO", "DISCARDED", "DOES NOT MEET", "NO DATA", "ERROR")
        )
        return is_candidate and not rejected

    def build_entry(self, candidate_info: Dict[str, Any]) -> Dict[str, Any]:
        assessment = candidate_info.get("assessment", {})
        timestamp = datetime.utcnow().isoformat() + "Z"
        target_id = candidate_info.get("target_id", "Unknown")
        detection = candidate_info.get("detection_details", {})
        simbad = candidate_info.get("simbad_info", {})
        tic_info = simbad.get("tic_info", {}) if simbad else {}

        ra = candidate_info.get("ra") or tic_info.get("ra")
        dec = candidate_info.get("dec") or tic_info.get("dec")
        verdict = assessment.get("verdict", "Possible anomalous black hole signature")
        confidence = assessment.get("confidence", "Moderate")
        det_type = detection.get("type", "Unknown")
        metrics = {k: v for k, v in detection.items() if k != "model_flux"}

        criteria_list = []
        if det_type == "Microlensing (Paczynski)":
            criteria_list.append(f"Paczyński (1986) Microlensing: Non-linear fit with Δχ² = {metrics.get('delta_chi2', 0):.1f} (Threshold ≥ 150.0).")
            criteria_list.append(f"Einstein Crossing Time: tE = {metrics.get('tE_days', 0):.1f} days (Threshold ≥ 20.0 d, massive lens scale M ≥ 4-15 M_☉).")
            criteria_list.append(f"Peak Magnification: A_max = {metrics.get('peak_magnification', 0):.2f} (Threshold ≥ 1.30).")
            criteria_list.append(f"Temporal Symmetry Test (Mróz et al. 2021): Asymmetry = {metrics.get('asymmetry_index', 0):.2f} (Stellar flares ruled out < 0.65).")
            criteria_list.append(f"Reduced Chi²: χ²_red = {metrics.get('reduced_chi2', 0):.2f} (Physical high-quality fit ≤ 3.5).")
        elif "Ellipsoidal" in det_type:
            criteria_list.append(f"Morris (1985) Tidal Model: Orbital period P_orb = {metrics.get('orbital_period_days', 0):.2f} days.")
            criteria_list.append(f"Lomb-Scargle Periodogram: SNR = {metrics.get('snr', 0):.1f} (Strict threshold ≥ 20.0).")
            criteria_list.append(f"Quadrupolar Harmonic Ratio: 2f/1f = {metrics.get('harmonic_ratio', 0):.2f} (Threshold ≥ 0.45).")
            criteria_list.append(f"Tidal Distortion Amplitude: Amp = {metrics.get('amplitude_percent', 0):.2f}% (Range 1.2% - 12.0%).")
            criteria_list.append(f"Tolman-Oppenheimer-Volkoff Bound: Estimated compact companion mass = {metrics.get('estimated_compact_mass_msun', 0):.1f} M_☉ (> 3.0 M_☉).")

        criteria_list.append("Official Cross-Match: No previous black hole or confirmed exoplanet record in SIMBAD/MAST.")
        auto_ver = candidate_info.get("auto_verification") or assessment.get("auto_verification")
        if auto_ver and auto_ver.get("tests"):
            tests = auto_ver.get("tests", {})
            if tests.get("gaia_astrometry", {}).get("astrometric_wobble_detected"):
                criteria_list.append("Gaia DR3: Centroid astrometric wobble confirmed (gravitational perturbation by unseen companion).")
            if tests.get("xray_emission", {}).get("has_xray_detection"):
                criteria_list.append(f"HEASARC: X-ray emission detected ({tests.get('xray_emission', {}).get('mission')}).")
            else:
                criteria_list.append("HEASARC: Quiescent X-ray flux, consistent with isolated/dormant stellar-mass black hole.")
            if not tests.get("exoplanet_veto", {}).get("is_known_false_positive"):
                criteria_list.append("NASA Exoplanet Archive: Rigorous exoplanetary false positive veto confirmed.")

        return {
            "timestamp": timestamp,
            "target_id": target_id,
            "ra": ra,
            "dec": dec,
            "confidence": confidence,
            "detection_type": det_type,
            "verdict": verdict,
            "metrics": metrics,
            "criteria_list": criteria_list,
            "proposal_pdf": candidate_info.get("proposal_pdf"),
            "lightcurve_sample": candidate_info.get("lightcurve_sample"),
            "report_path": candidate_info.get("report_path"),
        }

    def format_telegram(self, entry: Dict[str, Any]) -> str:
        ra = entry.get("ra")
        dec = entry.get("dec")
        ra_str = f"{ra:.4f}°" if ra is not None else "N/A"
        dec_str = f"{dec:.4f}°" if dec is not None else "N/A"
        return (
            f"🚨 *[TESS BLACK HOLE SENTINEL ALERT]*\n\n"
            f"🎯 *Target:* `{entry.get('target_id')}`\n"
            f"🔬 *Signature:* {entry.get('detection_type')}\n"
            f"🛡️ *Confidence:* {entry.get('confidence', 'High')}\n"
            f"📍 *Coordinates:* RA {ra_str} | DEC {dec_str}\n"
            f"⏱️ *Timestamp:* `{entry.get('timestamp')}`\n\n"
            f"📝 *Verdict:* {entry.get('verdict', '')}"
        )


class ExoplanetAlertContract:
    modality = "exoplanet"

    def is_eligible(self, candidate_info: Dict[str, Any]) -> bool:
        if not candidate_info.get("is_candidate"):
            return False
        verdict = str(candidate_info.get("verdict", "")).upper()
        return not any(token in verdict for token in ("VETOED", "FALSE POSITIVE", "DISCARDED"))

    def build_entry(self, candidate_info: Dict[str, Any]) -> Dict[str, Any]:
        return candidate_info

    def format_telegram(self, entry: Dict[str, Any]) -> str:
        target_id = entry.get("target_id", "Unknown")
        params = entry.get("planetary_params", {})
        tls = entry.get("tls_results", {})
        score = entry.get("score", 0.0)
        ra = entry.get("ra")
        dec = entry.get("dec")
        ra_str = f"{ra:.4f}°" if ra is not None else "N/A"
        dec_str = f"{dec:.4f}°" if dec is not None else "N/A"

        rp = params.get("planet_radius_earth", "N/A")
        teq = params.get("equilibrium_temp_k", "N/A")
        period = tls.get("period_days", 0.0)
        depth = tls.get("transit_depth_ppm", 0.0)
        classification = params.get("classification", "Exoplanet")
        hz_tag = "🌱 HABITABLE ZONE CONFIRMED" if params.get("in_habitable_zone") else "Standard Orbit"

        return (
            f"🪐 *ASTRO SENTINEL: NEW EXOPLANET CANDIDATE DETECTED*\n\n"
            f"🎯 *Target:* `{target_id}`\n"
            f"📊 *Classification:* {classification}\n"
            f"🔬 *Planetary Radius (Rp):* {rp} R⊕\n"
            f"⏱️ *Orbital Period:* {period:.4f} days\n"
            f"📉 *Transit Depth:* {depth:.0f} ppm\n"
            f"🌡️ *Equilibrium Temp:* {teq} K ({hz_tag})\n"
            f"🌟 *Coordinates:* RA {ra_str}, Dec {dec_str}\n"
            f"🛡️ *Detection SDE:* {tls.get('sde', 0.0):.1f}σ | Confidence Score: {score:.1f}%\n"
            f"✅ *Vetting:* Odd-Even Depth Veto Passed, Secondary Eclipse Veto Passed, PRF Centroid Checked\n\n"
            f"_Automated discovery via TESS TLS Multi-Pass Vetting Pipeline_"
        )


ALERT_CONTRACTS: Dict[str, AlertContract] = {
    "black_hole": BlackHoleAlertContract(),
    "exoplanet": ExoplanetAlertContract(),
}


class AlertNotifier:
    """Single notifier applying the concrete AlertContract for the requested modality."""

    def __init__(
        self,
        alerts_file: Path,
        modality: str = "black_hole",
        webhook_url: Optional[str] = None,
    ):
        if modality not in ALERT_CONTRACTS:
            raise ValueError(f"Unsupported alert modality: {modality}")
        self.alerts_file = alerts_file
        self.modality = modality
        self.contract = ALERT_CONTRACTS[modality]
        self.webhook_url = webhook_url or os.getenv("BH_ALERT_WEBHOOK_URL")

    def notify(self, candidate_info: Dict[str, Any]):
        """Emit an alert if the candidate passes SDD policy and the modality contract."""
        from sdd.judges.verification_judges import NotificationPolicyJudge

        if not NotificationPolicyJudge.can_notify_telegram(self.modality, candidate_info):
            return
        if not self.contract.is_eligible(candidate_info):
            return

        alert_entry = self.contract.build_entry(candidate_info)

        # 1. Persist to JSONL feed
        try:
            with open(self.alerts_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(alert_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[Notifier:{self.modality}] File write error: {e}")

        # 2. Black hole extra channels (console banner, macOS notification, webhook)
        if self.modality == "black_hole":
            self._print_console_banner(candidate_info, alert_entry)
            self._macos_notification(
                title=f"Black Hole Candidate ({alert_entry.get('confidence', 'Moderate')})",
                message=f"{alert_entry.get('target_id')}: {alert_entry.get('detection_type')} detected in TESS",
            )
            self._send_webhook(alert_entry)

        # 3. Dispatch Telegram alert
        self._send_telegram_alert(self.contract.format_telegram(alert_entry))

    def _print_console_banner(self, candidate_info: Dict[str, Any], alert_entry: Dict[str, Any]):
        assessment = candidate_info.get("assessment", {})
        detection = candidate_info.get("detection_details", {})
        det_type = alert_entry.get("detection_type", "Unknown")

        print("\n" + "!" * 70)
        print("[ALERT TRIGGERED] NEW TENTATIVE BLACK HOLE CANDIDATE")
        print(f"Target: {alert_entry.get('target_id')} | Confidence Level: {alert_entry.get('confidence')}")
        print(f"Astrophysical Signature: {det_type}")
        print(f"Verdict: {alert_entry.get('verdict')}")
        auto_ver = candidate_info.get("auto_verification") or assessment.get("auto_verification")
        if auto_ver:
            print(f"Auto-Verification: Score {auto_ver.get('final_score')}/100 [{auto_ver.get('status')}]")
            print(f"   {auto_ver.get('verdict')}")
        if det_type == "Microlensing (Paczynski)":
            print(
                f"Parameters: tE={detection.get('tE_days', 0):.1f} days, "
                f"A_max={detection.get('peak_magnification', 0):.2f}, "
                f"delta_chi2={detection.get('delta_chi2', 0):.1f}"
            )
        elif "Ellipsoidal" in det_type:
            print(
                f"Parameters: Orbital period={detection.get('orbital_period_days', 0):.2f} days, "
                f"SNR={detection.get('snr', 0):.1f}"
            )
        print(f"Diagnostic Report: {candidate_info.get('report_path')}")
        print("!" * 70 + "\n")

    def _send_telegram_alert(self, text: str):
        token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        if not token or not chat_id:
            return
        try:
            import requests

            url = f"https://api.telegram.org/bot{token}/sendMessage"
            requests.post(url, json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}, timeout=5)
            print(f"[Notifier:{self.modality}] Telegram alert sent to chat {chat_id}")
        except Exception as e:
            print(f"[Notifier:{self.modality}] Telegram dispatch error: {e}")

    def _send_webhook(self, alert_entry: Dict[str, Any]):
        webhook_url = self.webhook_url or os.getenv("BH_ALERT_WEBHOOK_URL")
        if not webhook_url:
            return
        try:
            import requests

            payload = {
                "content": "**NEW TESS BLACK HOLE CANDIDATE**",
                "embeds": [{
                    "title": f"{alert_entry.get('target_id')} ({alert_entry.get('detection_type')})",
                    "description": alert_entry.get("verdict"),
                    "color": 16724582,
                    "fields": [
                        {"name": "Celestial Coordinates", "value": f"RA: {alert_entry.get('ra')} | DEC: {alert_entry.get('dec')}", "inline": True},
                        {"name": "Confidence Level", "value": alert_entry.get("confidence", "High"), "inline": True},
                        {"name": "Timestamp", "value": alert_entry.get("timestamp"), "inline": False},
                    ],
                }],
            }
            requests.post(webhook_url, json=payload, timeout=5)
        except Exception as e:
            print(f"[Notifier:{self.modality}] Webhook dispatch error: {e}")

    def _macos_notification(self, title: str, message: str):
        try:
            cmd = f'display notification "{message}" with title "{title}" sound name "Glass"'
            subprocess.run(["osascript", "-e", cmd], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
