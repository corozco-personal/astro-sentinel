# Scientific analysis domain

Each modality implements `ScientificPipeline.evaluate(observation)` and returns a
`Finding` with the decision, verdict, and evidence. The [shared contract](contracts.py)
provides prepared photometry and catalog results as read-only inputs. The branches
share one download and run concurrently.

| Modality | Pipeline |
|---|---|
| Black holes | [`BlackHolePipeline`](black_holes.py) |
| Exoplanets | [`ExoplanetPipeline`](exoplanets.py) |
| Brightness excursions | [`BrightnessExcursionPipeline`](brightness_excursions.py) |

## Add a modality

1. Add a class to the domain and implement `evaluate`. Keep dedicated algorithms in
   separate modules and inject any external queries or adapters.
2. Register the instance under a stable identifier in [`composition.py`](../application/composition.py),
   or pass a custom registry to [`GeneralPipeline`](../application/general_pipeline.py).
3. Put validation evidence in `Finding.details["validation_results"]` so the console
   can print it per TIC. The pipeline records exceptions under the modality identifier
   and retains results from the other branches.

The combined result exposes `findings`, `branches`, and `branch_errors` by identifier.
The console iterates over these results. Add alerting, SQLite fields, or dashboard views
through adapters outside the domain when a modality needs them.
