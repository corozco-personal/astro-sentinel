# Layers, components, and modules

A layer groups related responsibilities. A component brings together modules that
collaborate on an operation. A module is a concrete unit of code, such as a Python
file. The layers are logical. Analysis, data access, and publishing still have
direct dependencies in parts of the codebase.

[Interactive diagram](../architecture.html) · [Archify specification](../architecture.archify.json)

| Logical layer | Components | Main modules |
|---|---|---|
| Interface | Dashboard and API, console, Telegram commands | [`app/server.py`](../../app/server.py), [dashboard template](../../app/templates/index.html), [`console.py`](../../pipeline/shared/interfaces/console.py), [`telegram_control_bot.py`](../../pipeline/shared/interfaces/telegram_control_bot.py) |
| Application | Target selection, per-star coordination, synchronization, and scanning | [`general_pipeline.py`](../../pipeline/shared/application/general_pipeline.py), [`sky_patch_manager.py`](../../pipeline/shared/application/sky_patch_manager.py), [`sync_evaluator.py`](../../pipeline/shared/application/sync_evaluator.py), [`continuous_scanner.py`](../../pipeline/shared/application/continuous_scanner.py) |
| Scientific analysis | Black holes, exoplanets, and transients | [Scientific pipelines](../../pipeline/shared/domain/README.md), [detectors](../../pipeline/shared/detectors/), and [ML models](../../pipeline/shared/ml/) |
| Infrastructure | Photometry and catalogs, external verification, SQLite, alerts, and reports | [`tess_client.py`](../../pipeline/shared/infrastructure/photometry/tess_client.py), [`cross_match.py`](../../pipeline/shared/infrastructure/catalogs/cross_match.py), [`auto_verifier.py`](../../pipeline/shared/infrastructure/catalogs/auto_verifier.py), [`notifier.py`](../../pipeline/shared/infrastructure/outputs/notifier.py), [`report_generator.py`](../../pipeline/shared/infrastructure/outputs/report_generator.py), [`proposal_generator.py`](../../pipeline/shared/infrastructure/outputs/proposal_generator.py). Flask and the scanning, patch selection, and synchronization modules access SQLite directly. |

## Single-responsibility assessment

| Module or component | Current responsibilities |
|---|---|
| Individual physical detectors | Each module evaluates one signature or check, such as microlensing, BLS, or beaming. See the [method catalog](../methods/README.md) for evidence and sources. |
| ML models | Anomaly detection, RF/SVM vetting, and neural morphology classification each have their own module. |
| `GeneralPipeline` | Coordinates acquisition and evaluation. [The composition module](../../pipeline/shared/application/composition.py) injects the acquisition functions and pipeline registry. |
| `BlackHolePipeline` | Coordinates signatures and vetoes, with injected follow-up queries. Adapters handle reporting and standalone acquisition. |
| `ExoplanetPipeline` | Evaluates prepared photometry. A compatibility class retains the standalone analysis with partly different criteria. |
| `BrightnessExcursionPipeline` | Evaluates photometry and returns the shared result type. Its detector measures peaks, adjacent cadence behavior, and morphology. |
| `SkyPatchManager` and `HistoricalSyncManager` | The former combines geometry, TIC queries, and SQLite access. The latter combines retry selection, coordination, persistence, and publishing. |
| `app/server.py` | Handles HTTP, scanner control, direct SQLite access, and result publishing. It brings together the most cross-cutting responsibilities. |

The main dependency direction runs from interfaces to coordination to analysis.
Pipelines use injected functions to call external services when needed. Several
application modules write to SQLite directly. Detectors can be tested in isolation,
while some application modules still have multiple reasons to change.
