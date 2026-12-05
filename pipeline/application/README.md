# Application

[`composition.py`](composition.py) wires adapters and registers scientific modalities. [`GeneralPipeline`](general_pipeline.py) prepares each observation, runs the modalities concurrently, and records their results and errors.

[`ContinuousScanner`](continuous_scanner.py) tracks scan progress. [`SkyPatchManager`](sky_patch_manager.py) selects sky regions and TIC targets. [`HistoricalSyncManager`](sync_evaluator.py) reevaluates pending records. The [black hole](standalone_black_holes.py) and [exoplanet](standalone_exoplanets.py) adapters offer standalone entry points.

[General workflow](../README.md) · [Scientific pipeline contract](../domain/README.md)
