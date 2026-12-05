# Brightness excursion pipeline

[`BrightnessExcursionPipeline`](../../../pipeline/domain/brightness_excursions.py) receives
a prepared observation and delegates measurement to the
[photometric detector](../../../pipeline/detectors/brightness_excursion_detector.py).
It returns a `Finding` with the decision, the thresholds checked, and their results.
The scanner and the historical sync process record transient alerts.

```mermaid
flowchart TD
    A["Prepared light curve"] --> B{"Enough samples and variable flux?"}
    B -->|Yes| C{"Significant peak with elevated adjacent cadence?"}
    B -->|No| X["Return rejection reasons"]
    C -->|No| X
    C -->|Yes| D["Classify the windows before and after the peak"]
    D --> E{"Meets the confidence threshold?"}
    E -->|No| X
    E -->|Yes| F["Return candidate and evidence"]
```

```mermaid
sequenceDiagram
    participant G as General pipeline
    participant P as Brightness excursion pipeline
    participant D as Photometric detector
    G->>P: Provide observation
    P->>D: Evaluate TIC, time, and flux
    D->>D: Check sample count, dispersion, and significance
    opt Significant peak
        D->>D: Check adjacent cadences
        opt Elevated adjacent cadence
            D->>D: Score morphology
        end
    end
    D-->>P: Measurements, decision, and reasons
    P-->>G: Finding with verdict and evidence
```
