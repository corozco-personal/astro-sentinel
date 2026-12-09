# General pipeline

[`GeneralPipeline`](shared/application/general_pipeline.py) is the shared orchestration entry point for live scanning,
Telegram priority targets, console scans and historical synchronization. It downloads the cleaned TESS light
curve and obtains the catalog match once per target. The live scanner and historical
synchronization share the analysis pool. Their target workers run separately from that pool
and submit branch jobs before waiting for any result. The jobs can overlap when workers are available.

## Target flow

1. A caller selects a target from a sky patch, a priority request or a historical record.
2. The general pipeline requests photometry from MAST. Without a light curve it returns
   `NO_DATA` and leaves all branch flags unset.
3. It obtains catalog metadata and sends the prepared inputs to the
   [black hole pipeline](../docs/pipelines/black-hole/README.md),
   [exoplanet pipeline](../docs/pipelines/exoplanet/README.md) and [brightness excursion pipeline](../docs/pipelines/brightness-excursions/README.md).
4. It waits for all branch jobs. A branch exception sets the overall status to `ERROR` and
   the other branches can still return findings. The live scan uses median normalization for
   the exoplanet branch. Historical synchronization also requests detrending.
5. The console prints the audit. The live scanner and historical synchronization write the result and completion flags to SQLite. It then routes black hole and
   exoplanet candidates to their respective notifiers and writes detected transients to their
   own alert log. The overall candidate flag represents a black hole or exoplanet candidate.
   Transients use a separate alert record.

## Flow diagram

```mermaid
flowchart TD
    A["Select a TIC automatically or accept an explicit target"] --> B["Query MAST and clean the photometry"]
    B --> C{"Usable light curve?"}
    C -->|No| D["Return NO_DATA"]
    C -->|Yes| E["Query catalogs"]
    E --> F["Evaluate black hole signatures"]
    E --> G["Evaluate exoplanet signatures"]
    E --> H["Evaluate transients"]
    F --> I["Collect results and branch errors"]
    G --> I
    H --> I
    I --> J{"Execution mode"}
    J -->|Console| K["Print audit per TIC"]
    J -->|Observatory or sync| L["Save status and publish findings"]
    D --> J
```

## Sequence diagram

```mermaid
sequenceDiagram
    participant C as Console, scanner or sync
    participant G as General pipeline
    participant A as MAST and catalogs
    participant W as Analysis workers
    participant S as SQLite and alerts
    C->>G: Analyze target
    G->>A: Request and clean TESS light curve
    A-->>G: Light curve or no data
    alt No usable curve
        G-->>C: NO_DATA and no branch results
        C->>S: Print or persist target status
    else Photometry available
        G->>A: Look up target and TIC metadata
        A-->>G: Catalog match
        par Black hole
            G->>W: Evaluate light curve and catalog match
            W-->>G: Black hole result or branch error
        and Exoplanet
            G->>W: Evaluate times, flux and catalog match
            W-->>G: Exoplanet result or branch error
        and Transient
            G->>W: Evaluate times and flux
            W-->>G: Transient result or branch error
        end
        G-->>C: Consolidated status and individual results
        C->>S: Print audit or save verdict and completion flags
        opt Eligible findings
            C->>S: Route candidate alerts and log transients
        end
    end
```

## Modality packages

Each scientific modality lives in its own top-level package inside `pipeline/`:

- [`pipeline/exoplanets/`](exoplanets/README.md): periodic transit search, vetting, ML/DL morphology classifiers, training script, and exoplanet alert notifier.
- [`pipeline/black_holes/`](black_holes/README.md): compact-companion & microlensing detectors, physical/orbital analysis (`analysis/`), signature neural network, and training script.
- [`pipeline/brightness_excursions/`](brightness_excursions/README.md): isolated optical brightening / transient excursion pipeline and detector.

Shared orchestration (`application/`), contracts (`domain/`), cross-modality detectors (`detectors/`), unsupervised anomaly detection (`ml/`), TESS photometry & catalogs (`infrastructure/`), and UI entry points (`interfaces/`) remain in their shared layers.

[Scientific domain and modality registration](shared/domain/README.md)
