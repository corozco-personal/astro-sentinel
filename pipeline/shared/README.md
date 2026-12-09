# Shared Pipeline Core (`pipeline/shared/`)

Cross-modality infrastructure and orchestration shared by `pipeline/exoplanets/`, `pipeline/black_holes/`, and `pipeline/brightness_excursions/`.

## Subpackages

| Folder | Responsibility |
|---|---|
| [`application/`](application/README.md) | `GeneralPipeline`, `composition.py`, `ContinuousScanner`, `SkyPatchManager`, and `HistoricalSyncManager`. |
| [`domain/`](domain/README.md) | Shared `Observation`, `Finding`, and `ScientificPipeline` contracts plus `statistical_corrector.py`. |
| [`detectors/`](detectors/README.md) | Cross-modality detectors (`bls_detector.py`, `centroid_veto.py`). |
| [`ml/`](ml/README.md) | Shared `UnsupervisedAnomalyDetector` and ML exports. |
| [`infrastructure/`](infrastructure/README.md) | TESS photometry (`photometry/`), catalog cross-matching (`catalogs/`), and shared reports/notifiers (`outputs/`). |
| [`interfaces/`](interfaces/README.md) | Console CLI (`console.py`) and Telegram control bot (`telegram_control_bot.py`). |
| [`validation/`](validation/README.md) | Multi-modal benchmark and calibration runners. |
