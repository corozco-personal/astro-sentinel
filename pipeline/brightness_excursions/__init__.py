"""Brightness excursion (optical transient) detection pipeline."""

from pipeline.brightness_excursions.pipeline import BrightnessExcursionPipeline
from pipeline.brightness_excursions.detector import BrightnessExcursionDetector

__all__ = ["BrightnessExcursionPipeline", "BrightnessExcursionDetector"]
