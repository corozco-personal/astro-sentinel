# Exoplanets Pipeline (`pipeline/exoplanets/`)

Dedicated module for periodic transit detection, astrophysical vetting, ML/DL morphology classification, and candidate notifications.

## Flow

1. **Photometry preparation**: receives the cleaned TESS light curve (and optional detrending) plus TIC/NASA Exoplanet Archive metadata from `GeneralPipeline` (or fetches them via `standalone.py`).
2. **Transit search**: scans a period grid with a binned TLS-style search (`ExoplanetDetectorEngine.run_tls_analysis`) to detect periodic dimming and estimate period, depth, duration, and SDE.
3. **Astrophysical vetting**: applies odd/even depth comparison, secondary eclipse check, distinct-epoch coverage, jackknife stability, transit duration ratio, and planetary radius/alias cuts to filter out eclipsing binaries and instrumental artifacts.
4. **ML/DL diagnostics**: scores the folded transit profile with `SupervisedExoplanetVetter` (Random Forest + calibrated SVM), `DeepTransitNet` (68 → 64 → 32 → 16 → 1 MLP when a trained artifact is loaded), and `UnsupervisedAnomalyDetector`.
5. **Verdict & alerts**: combines physical and catalog checks to emit a candidate verdict, routing eligible findings through the unified `AlertNotifier` (`modality="exoplanet"`).

## Flow diagram

```mermaid
flowchart TD
    A["Cleaned TESS light curve + TIC / NASA metadata"] --> B["Optional median-filter detrending & dimming check"]
    B --> C["Transit Least Squares (TLS) period search"]
    C -->|No periodic transit| Z["Discard (No significant transit)"]
    C -->|Transit detected| D["Physical Vetting Gates"]
    D --> D1["Odd / Even Depth Veto (>3σ EB check)"]
    D --> D2["Secondary Eclipse Veto (φ = 0.5)"]
    D --> D3["Distinct Epochs (>= 3) & Jackknife Stability"]
    D --> D4["Transit Duration Ratio (TDR) & Period Aliases"]
    D1 & D2 & D3 & D4 --> E["Planetary Parameters (Rp, a, Teq, Habitable Zone)"]
    E --> F["ML & Deep Learning Diagnostics"]
    F --> F1["SupervisedExoplanetVetter (RF + Calibrated SVM, 7 features)"]
    F --> F2["DeepTransitNet (MLP 68→64→32→16→1, trained on TESS + NASA TOI)"]
    F --> F3["UnsupervisedAnomalyDetector (Isolation Forest, 6 features)"]
    F1 & F2 & F3 --> G{"All physical & catalog gates passed?"}
    G -->|No| H["VETOED (False Positive)"]
    G -->|Yes| I["Exoplanet Candidate Verdict + AlertNotifier (JSONL & Telegram)"]
```

## Applied methods and references

| Method | Implementation and scope | Reference |
|---|---|---|
| Transit search (TLS) | [`run_tls_analysis`](detectors/tls_search.py) scans a period grid, folds and bins the photometry, and compares depth against out-of-transit dispersion. | [Hippke and Heller, 2019, TLS](https://arxiv.org/abs/1901.02015) |
| Odd/even transit depths | [`odd_even_depth_veto`](detectors/vetting.py) compares alternating transit depths to flag eclipsing binaries. | [Thompson et al., 2018](https://doi.org/10.3847/1538-4365/aab4f9) |
| Secondary eclipse | [`secondary_eclipse_veto`](detectors/vetting.py) searches for a secondary dip near phase 0.5 opposite the primary transit. | [Thompson et al., 2018](https://doi.org/10.3847/1538-4365/aab4f9) |
| Epochs & jackknife stability | [`verify_distinct_transit_epochs` & `jackknife_transit_veto`](detectors/vetting.py) verify multi-epoch coverage and check whether a single event dominates the signal. | Implementation and thresholds in [`vetting.py`](detectors/vetting.py) |
| Duration, radius & aliases | [`transit_duration_ratio_veto`](detectors/vetting.py) & [`derive_planetary_parameters`](detectors/planetary_parameters.py) apply geometric and dynamical approximations with radius/SDE/period cuts. | [Mandel and Agol, 2002](https://faculty.washington.edu/agol/MandelAgol2002.pdf) |
| Supervised vetting ensemble | [`SupervisedExoplanetVetter`](ml/supervised_vetter.py) combines Random Forest and calibrated SVM on 7 vetting features. | [Breiman, 2001](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf) · [Cortes and Vapnik, 1995](https://doi.org/10.1007/BF00994018) |
| Neural transit morphology | [`DeepTransitNet`](ml/deep_transit_net.py) extracts a 64-bin folded profile + 4 morphology features and scores it with a 64–32–16 MLP trained on TESS TOI photometry. | [Shallue and Vanderburg, 2018](https://arxiv.org/abs/1712.05044) · [Data Mining Class 15, UdeA](https://esilvavilla.github.io/MineriaDatosweb/Clase_15_Deep_Learning_1.html) |
| Unsupervised anomaly score | [`UnsupervisedAnomalyDetector`](../shared/ml/unsupervised_anomaly.py) applies Isolation Forest to light-curve summary statistics. | [Liu, Ting and Zhou, 2008](https://doi.org/10.1109/ICDM.2008.17) |

## Model reliability & evaluation (`DeepTransitNet` & `SupervisedExoplanetVetter`)

### `DeepTransitNet` (MLP `68 → 64 → 32 → 16 → 1` on real TESS + NASA TOI)

```mermaid
flowchart LR
    I["Input Layer (68 features)<br/>64 folded transit bins +<br/>4 morphology features (U, V, U-V, center)"] --> S["StandardScaler<br/>(fit on train split)"]
    S --> H1["Hidden Layer 1<br/>64 neurons · ReLU"]
    H1 --> H2["Hidden Layer 2<br/>32 neurons · ReLU"]
    H2 --> H3["Hidden Layer 3<br/>16 neurons · ReLU"]
    H3 --> O["Output Layer<br/>1 neuron · Sigmoid<br/>Planet probability (threshold ≥ 0.45)"]
```

Trained on **30** observed TESS TICs (`15` confirmed/known planets `CP/KP` + `15` vetted false positives `FP`) and evaluated on **10** held-out TICs (`5` per class, stratified by TIC, seed `42`, threshold `0.45`):

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| `planet` (`CP/KP`) | **100.0%** | **20.0%** | **0.333** | 5 |
| `false_positive` (`FP`) | **55.6%** | **100.0%** | **0.714** | 5 |
| **Overall Accuracy** | — | — | **60.0%** (`6 / 10`) | 10 |

**Confusion matrix (held-out test set, 10 observed TICs):**

| Actual \ Predicted | `false_positive` (0) | `planet` (1) |
|---|---|---|
| **`false_positive` (0)** | **5** (TN) | **0** (FP) |
| **`planet` (1)** | **4** (FN) | **1** (TP) |

- **True Negatives (`TN = 5`)**: all 5 false positives correctly rejected (**100% specificity**).
- **False Positives (`FP = 0`)**: zero false positives misclassified as planets (**100% planet precision**).
- **True Positives (`TP = 1`) / False Negatives (`FN = 4`)**: conservative recall (`20%`) due to the small 40-star observational sample relative to 68 input features; scaling `--per-class 100+` improves recall.

### `SupervisedExoplanetVetter` (Random Forest + Calibrated SVM)
- Trained in memory on **600** balanced synthetic vetting examples (`300` planetary + `300` false positive) across 7 physical vetting features (`TDR_ratio` 23.3%, `secondary_snr` 18.8%, `log10(depth)` 13.6%, `odd_even_sigma` 12.6%, `period_days` 11.3%, `SDE` 10.4%, `n_epochs` 9.9%).

> **Role in the pipeline**: ML/DL scores act as diagnostic and prioritization signals; physical vetting gates and NASA Exoplanet Archive cross-matching determine the final candidate verdict.

## Contents

| File | Responsibility |
|---|---|
| [`pipeline.py`](pipeline.py) | `ExoplanetPipeline`: in-memory modality evaluation registered in `GeneralPipeline`. |
| [`standalone.py`](standalone.py) | Standalone entry point for evaluating a TIC directly. |
| [`detectors/`](detectors/) | `ExoplanetDetectorEngine` facade plus modular [`tls_search.py`](detectors/tls_search.py), [`vetting.py`](detectors/vetting.py), and [`planetary_parameters.py`](detectors/planetary_parameters.py). |
| [`deep_transit_net.py`](ml/deep_transit_net.py) | `DeepTransitNet`: MLP morphology classifier on phase-folded light curves. |
| [`supervised_vetter.py`](ml/supervised_vetter.py) | `SupervisedExoplanetVetter`: Random Forest + calibrated SVM vetting ensemble. |
| [`train_model.py`](ml/train_model.py) | CLI script (`python -m pipeline.exoplanets.ml.train_model`) to train and evaluate `DeepTransitNet` on NASA Exoplanet Archive TOI photometry. |
