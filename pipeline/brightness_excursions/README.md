# Brightness Excursions Pipeline (`pipeline/brightness_excursions/`)

Dedicated module for detecting isolated optical brightenings and transient photometric excursions in TESS light curves.

## Flow

1. **Input intake**: receives the cleaned time and flux arrays from `GeneralPipeline` independently of the black hole and exoplanet branches.
2. **Baseline & peak detection**: estimates the quiescent flux level and robust dispersion, then flags significant upward flux excursions (`BrightnessExcursionDetector.analyze_lightcurve`).
3. **Cadence & morphology checks**: verifies adjacent cadences to reject single-point cosmic-ray spikes, and measures rise and decline windows to classify the event morphology heuristically.
4. **Output & logging**: returns a `Finding` with event metadata and morphology scores; detected transients are written to their own alert log without affecting the black hole / exoplanet candidate flag.

## Applied methods and references

| Method | Implementation and scope | Reference |
|---|---|---|
| Robust baseline & excursion SNR | [`BrightnessExcursionDetector.analyze_lightcurve`](detector.py) computes median baseline and robust scatter (MAD/sigma) to detect isolated flux brightenings. | Implementation and thresholds in [`detector.py`](detector.py) |
| Adjacent-cadence spike rejection | [`detector.py`](detector.py) requires coherent brightening across neighboring cadences to filter single-cadence cosmic rays and instrumental glitches. | Implementation and thresholds in [`detector.py`](detector.py) |
| Rise/decline morphology scoring | [`detector.py`](detector.py) compares pre-peak rise and post-peak decay windows to assign heuristic transient labels (e.g., flare-like vs. symmetric brightening) for follow-up. | Implementation and thresholds in [`detector.py`](detector.py) |

## Contents

| File | Responsibility |
|---|---|
| [`pipeline.py`](pipeline.py) | `BrightnessExcursionPipeline`: in-memory modality evaluation registered in `GeneralPipeline`. |
| [`detector.py`](detector.py) | `BrightnessExcursionDetector`: peak detection, adjacent-cadence verification, and rise/decline morphology scoring. |
