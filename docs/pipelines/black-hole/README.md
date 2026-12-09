# Black hole pipeline

[`BlackHolePipeline`](../../../pipeline/black_holes/pipeline.py) receives a prepared TESS light curve and
catalog match from the [general pipeline](../../../pipeline/README.md). The standalone
`analyze_target` entry point in `pipeline/black_holes/standalone.py` fetches those inputs itself.

## Evaluation flow

1. Evaluate microlensing, self-lensing, ellipsoidal modulation, Doppler beaming, flickering
   and periodic dips. Select the first positive detector in the pipeline's priority order.
   If none flags a candidate, use the ellipsoidal result for the assessment.
2. Veto contaminating sources identified by centroid motion and variability consistent with
   stellar spots. Compare the detection against catalog flags to assess novelty.
3. Run multi-observatory verification for a potential undocumented candidate. Revoke the
   candidate when the score is below 60 or the verdict is inconclusive or stellar.
4. For surviving candidates, attempt Bayesian mass inference and inspect the Gaia spectrum
   when coordinates are available. Return the assessment to the caller. The web scanner,
   synchronization and standalone adapter handle the report and proposal after the evaluation.

## Flow diagram

```mermaid
flowchart TD
    A["TESS light curve and catalog context"] --> B["Measure microlensing, self-lensing, modulation, beaming, flickering, and eclipses"]
    B --> C["Select a signature and apply centroid and phase vetoes"]
    C --> D{"Potential undocumented candidate?"}
    D -->|No| H["Return assessment"]
    D -->|Yes| E["Check astrometry, X-rays, catalogs, and mass"]
    E --> F{"Passed verification?"}
    F -->|No| G["Revoke candidate status"]
    G --> H
    F -->|Yes| I["Attempt mass inference and spectral inspection"]
    I --> K["Return candidate and diagnostics"]
```

## Sequence diagram

```mermaid
sequenceDiagram
    participant C as Caller
    participant B as Black hole pipeline
    participant D as Photometric detectors
    participant V as Verification and inference
    participant R as Report generator
    C->>B: Supply target, cleaned light curve and catalog match
    B->>D: Evaluate photometric signatures and contamination
    D-->>B: Detections and veto evidence
    B->>B: Select signature, apply vetoes and assess novelty
    opt Potential undocumented candidate
        B->>V: Run multi-observatory verification
        V-->>B: Verification score and verdict
        alt Score below 60 or inconclusive or stellar
            B->>B: Revoke candidate
        else Candidate survives
            B->>V: Attempt mass inference and Gaia spectrum inspection
            V-->>B: Follow-up diagnostics
        end
    end
    B-->>C: Detection, assessment and evidence
    opt Caller publishes reports
        C->>R: Generate report and proposal when eligible
        R-->>C: Available output paths
    end
```
