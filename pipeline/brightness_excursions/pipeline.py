"""Scientific pipeline for optical brightening events."""

from pipeline.brightness_excursions.detector import BrightnessExcursionDetector
from pipeline.safe_logger import safe_print as print
from pipeline.shared.domain.contracts import Finding, Observation


class BrightnessExcursionPipeline:
    def __init__(self, detector=None):
        self.detector = detector if detector is not None else BrightnessExcursionDetector()

    def evaluate(self, observation: Observation) -> Finding:
        print(f"[BrightnessExcursions] Evaluating {observation.target_id} ({len(observation.time)} pts)...")
        details = self.detector.analyze_lightcurve(observation.time, observation.flux, observation.target_id)
        candidate = details["is_transient"]
        verdict = details["verdict"] if candidate else details.get("reason", "Below detection criteria")
        print(f"[BrightnessExcursions] {observation.target_id} -> transient={candidate} | {verdict}")
        return Finding(candidate, verdict, details)
