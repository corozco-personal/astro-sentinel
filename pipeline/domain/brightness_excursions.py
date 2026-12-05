"""Scientific pipeline for optical brightening events."""

from pipeline.detectors.brightness_excursion_detector import BrightnessExcursionDetector
from pipeline.domain.contracts import Finding, Observation


class BrightnessExcursionPipeline:
    def __init__(self, detector=None):
        self.detector = detector if detector is not None else BrightnessExcursionDetector()

    def evaluate(self, observation: Observation) -> Finding:
        details = self.detector.analyze_lightcurve(observation.time, observation.flux, observation.target_id)
        candidate = details["is_transient"]
        verdict = details["verdict"] if candidate else details.get("reason", "Below detection criteria")
        return Finding(candidate, verdict, details)
