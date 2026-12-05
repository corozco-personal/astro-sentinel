# Exoplanet pipeline

[`ExoplanetPipeline.evaluate_in_memory`](../../../pipeline/domain/exoplanets.py)
is the entry point used by the [general pipeline](../../../pipeline/README.md). It receives
time, flux and catalog metadata that the caller has already acquired. The [standalone adapter](../../../pipeline/application/standalone_exoplanets.py) exposes
`analyze_target` with its own acquisition and vetting flow.

## Evaluation flow

1. Normalize flux. Historical synchronization also requests median-filter detrending.
   Return without a candidate if the curve shows no meaningful dimming or the transit search
   finds no significant periodic signal.
2. Estimate the period, epoch, depth and duration. Evaluate odd/even transit depths,
   secondary eclipses, duration, separate transit epochs and whether a single event
   dominates the signal. Check aliases, catalog flags and the estimated radius.
3. Run the Random Forest/SVM vetter, the morphology MLP on the folded profile and the
   anomaly detector. These models provide diagnostics. The candidate decision uses the
   physical tests, catalog flags, radius range of 0.8–16 Earth radii and SDE of at least 8.5.
4. Return a veto verdict or a candidate record with transit parameters, vetting evidence and
   model scores. The scanner or historical sync publishes the alert.

## Flow diagram

```mermaid
flowchart TD
    A["Time, flux, and catalog context"] --> B["Normalize flux and search for recurring dips"]
    B --> C{"Significant transit?"}
    C -->|No| D["Return no candidate"]
    C -->|Yes| E["Estimate period, depth, epoch, and duration"]
    E --> F["Check eclipses, epochs, stability, and duration"]
    F --> G["Compute RF/SVM, MLP, and anomaly diagnostics"]
    G --> H{"Passes physical and catalog criteria?"}
    H -->|No| I["Return veto reasons"]
    H -->|Yes| J["Return candidate and diagnostics"]
```

## Sequence diagram

```mermaid
sequenceDiagram
    participant G as General pipeline
    participant E as Exoplanet pipeline
    participant D as Transit detector
    participant M as ML models
    G->>E: Supply target, photometry and catalog flags
    E->>E: Normalize and optionally detrend
    opt Curve contains dimming
        E->>D: Search for recurring dips
        D-->>E: Detection flag and transit parameters
    end
    alt Flat curve or no significant transit
        E-->>G: No candidate
    else Significant transit
        E->>D: Test depths, eclipse, duration, epochs and single-event sensitivity
        D-->>E: Physical veto results
        E->>M: Score candidate features and folded morphology
        M-->>E: Ensemble, morphology and anomaly diagnostics
        E->>E: Apply physical, catalog, alias, radius and SDE criteria
        alt Failed criterion
            E-->>G: Veto verdict
        else All criteria pass
            E-->>G: Candidate, parameters and diagnostics
        end
    end
```
