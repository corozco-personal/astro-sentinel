# Black Holes Pipeline (`pipeline/black_holes/`)

Dedicated module for stellar-mass black hole and compact-companion detection, physical/orbital analysis, and compact-binary neural signature scoring.

## Flow

1. **Photometry & catalog intake**: receives the cleaned TESS light curve and catalog metadata (local BH registry, TIC, SIMBAD/MAST) from `GeneralPipeline` (or fetches them via `standalone.py`).
2. **Multi-signature physical detection**: evaluates the light curve across compact-object photometric channels — gravitational microlensing, ellipsoidal modulation, self-lensing, Doppler beaming, accretion flickering, and BLS periodic dips.
3. **False-positive vetos & neural diagnostic**: applies centroid shift and eccentric-harmonic/phase-coherence vetos, and optionally scores the orbital harmonics with `BlackHoleSignatureNet`.
4. **Physical & multi-source verification**: estimates Roche-lobe geometry, checks multi-source evidence (`AutoVerifier` across Gaia DR3, HEASARC X-rays, and exoplanet conflict checks), and runs Gaia spectral inspection when eligible.
5. **Bayesian inference & verdict**: for candidates passing verification, fits parameter posteriors with `BayesianMCMCAnalyzer` (`emcee`) and outputs the final candidate verdict and diagnostics.

## Flow diagram

```mermaid
flowchart TD
    A["Cleaned TESS light curve + TIC / SIMBAD / BH Registry"] --> B["Multi-Channel Physical Detectors"]
    B --> B1["Gravitational Microlensing (Paczyński)"]
    B --> B2["Ellipsoidal Modulation (Morris)"]
    B --> B3["Self-Lensing Pulses"]
    B --> B4["Doppler Beaming"]
    B --> B5["Accretion Flickering (RMS-Flux)"]
    B --> B6["Box Least Squares (BLS)"]
    B2 --> M["BlackHoleSignatureNet (MLP 32→16→1, 8 harmonic/residual features · 89.6% test accuracy)"]
    B1 & B2 & B3 & B4 & B5 & B6 & M --> C["False-Positive Vetos (Centroid Shift & Eccentric Harmonics)"]
    C --> D["Physical Analysis (Roche Lobe Geometry & Gaia DR3 Kinematic Kick)"]
    D --> E{"Candidate signature?"}
    E -->|No| Z["Non-candidate / Documented object"]
    E -->|Yes| F["AutoVerifier Multi-Source Cross-Check (Gaia DR3 + HEASARC X-Ray + NASA Exoplanets)"]
    F --> G{"Verification score >= 60?"}
    G -->|No| H["Rejected / Low-confidence diagnostic"]
    G -->|Yes| I["Gaia Spectral Inspection & Bayesian MCMC Posterior (emcee)"]
    I --> J["Black Hole Candidate Verdict + AlertNotifier (JSONL, Console, Webhook & Telegram)"]
```

## Applied methods and references

| Method | Implementation and scope | Reference |
|---|---|---|
| Gravitational microlensing | [`microlensing.py`](detectors/microlensing.py) fits a point-lens Paczyński profile using magnification, timescale, symmetry, and fit quality. | [Paczyński, 1986](https://ui.adsabs.harvard.edu/abs/1986ApJ...304....1P/abstract) |
| Ellipsoidal modulation | [`ellipsoidal.py`](detectors/ellipsoidal.py) detects double-wave tidal distortion in compact binaries. | [Morris, 1985](https://ui.adsabs.harvard.edu/abs/1985ApJ...295..143M/abstract) |
| Self-lensing | [`self_lensing.py`](detectors/self_lensing.py) searches for narrow periodic brightenings caused by gravitational magnification from a compact companion. | [Agol, 2003](https://doi.org/10.1086/376833) · [Kruse and Agol, 2014](https://doi.org/10.1126/science.1250899) |
| Doppler beaming | [`doppler_beaming.py`](detectors/doppler_beaming.py) measures relativistic flux modulation at the orbital frequency. | [Mazeh and Faigler, 2010](https://arxiv.org/abs/1008.3028) |
| Accretion flickering (RMS–flux) | [`accretion_flickering.py`](detectors/accretion_flickering.py) evaluates the linear RMS–flux relation across light-curve segments. | [Uttley and McHardy, 2001](https://arxiv.org/abs/astro-ph/0103367) |
| Box Least Squares (BLS) | [`bls_detector.py`](../shared/detectors/bls_detector.py) searches for recurring box-shaped dips. | [Kovács, Zucker and Mazeh, 2002](https://arxiv.org/abs/astro-ph/0206099) |
| Centroid & phase coherence | [`centroid_veto.py`](../shared/detectors/centroid_veto.py) and [`eccentric_harmonics.py`](detectors/eccentric_harmonics.py) check centroid shifts, phase persistence, and harmonic structure. | [Thompson et al., 2018](https://doi.org/10.3847/1538-4365/aab4f9) |
| Roche-lobe geometry | [`roche_analyzer.py`](analysis/roche_analyzer.py) estimates Roche-lobe filling factor from mass ratio and orbital separation. | [Eggleton, 1983](https://ui.adsabs.harvard.edu/abs/1983ApJ...268..368E/abstract) |
| Multi-source verification | [`auto_verifier.py`](../shared/infrastructure/catalogs/auto_verifier.py) cross-checks astrometry, X-ray counterparts, and exoplanet catalog conflicts. | [Gaia DR3](https://www.cosmos.esa.int/web/gaia/dr3) · [HEASARC](https://heasarc.gsfc.nasa.gov/) · [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) |
| Bayesian MCMC inference | [`bayesian_mcmc.py`](analysis/bayesian_mcmc.py) samples parameter posteriors for verified candidates. | [Foreman-Mackey et al., 2013, emcee](https://arxiv.org/abs/1202.3665) |
| Compact-binary neural signature | [`signature_net.py`](ml/signature_net.py) scores 8 orbital-harmonic and residual features with a 32–16 ReLU MLP trained on synthetic phase curves. | Implementation and training in [`train_model.py`](ml/train_model.py) |

## Model reliability & evaluation results

### `BlackHoleSignatureNet` (MLP `8 → 32 → 16 → 1` on simulated compact-binary light curves)

```mermaid
flowchart LR
    I["Input Layer (8 features)<br/>4 orbital harmonics (1f–4f) +<br/>4 residual stats (std, q05, q50, q95)"] --> S["StandardScaler<br/>(fit on train split)"]
    S --> H1["Hidden Layer 1<br/>32 neurons · ReLU"]
    H1 --> H2["Hidden Layer 2<br/>16 neurons · ReLU"]
    H2 --> O["Output Layer<br/>1 neuron · Sigmoid<br/>Compact-binary similarity score"]
```

Trained on **2,400** simulated light curves (`1,200` compact-binary + `1,200` stellar binary / spotted rotator) and evaluated on **800** independent held-out curves (`400` per class, seed `42`):

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| `compact_binary_signature` | **85.0%** | **96.3%** | **0.903** | 400 |
| `stellar_binary_or_rotation` | **95.7%** | **83.0%** | **0.889** | 400 |
| **Overall Accuracy** | — | — | **89.63%** (`717 / 800`) | 800 |

**Confusion matrix (held-out test set, 800 curves):**

| Actual \ Predicted | `stellar_binary_or_rotation` (0) | `compact_binary_signature` (1) |
|---|---|---|
| **`stellar_binary_or_rotation` (0)** | **332** (TN) | **68** (FP) |
| **`compact_binary_signature` (1)** | **15** (FN) | **385** (TP) |

- **True Positives (`TP = 385`)**: compact-binary signatures correctly identified (**96.3% recall**).
- **False Negatives (`FN = 15`)**: compact-binary signatures missed by the neural diagnostic.
- **True Negatives (`TN = 332`)**: stellar binaries / spotted rotators correctly rejected (**83.0% specificity**).
- **False Positives (`FP = 68`)**: non-compact stars flagged by the network — filtered downstream by physical vetos and `AutoVerifier` (Gaia DR3 + HEASARC + NASA).

## Contents

| Path | Responsibility |
|---|---|
| [`pipeline.py`](pipeline.py) | `BlackHolePipeline`: in-memory modality evaluation registered in `GeneralPipeline`. |
| [`standalone.py`](standalone.py) | Standalone entry point for evaluating a TIC directly. |
| [`detectors/`](detectors/) | Physical signature detectors: `microlensing.py`, `ellipsoidal.py`, `self_lensing.py`, `doppler_beaming.py`, `accretion_flickering.py`, and `eccentric_harmonics.py`. |
| [`analysis/`](analysis/) | Physical and orbital analyzers: `bayesian_mcmc.py`, `kinematic_kick.py`, `orbit_analyzer.py`, and `roche_analyzer.py`. |
| [`signature_net.py`](ml/signature_net.py) | `BlackHoleSignatureNet`: optional MLP orbital-harmonic diagnostic classifier. |
| [`train_model.py`](ml/train_model.py) | CLI script (`python -m pipeline.black_holes.ml.train_model`) to train and evaluate `BlackHoleSignatureNet`. |
