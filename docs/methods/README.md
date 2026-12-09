# Astro Sentinel methods and sources

Each row identifies a method that can be inspected or tested independently. The references describe the scientific or technical basis. The thresholds, scores, and approximations come from the project implementation.

## Acquisition and orchestration

| Method | Implementation and scope | Source |
|---|---|---|
| Spatial target selection | [`SkyPatchManager.select_next_patch`](../../pipeline/shared/application/sky_patch_manager.py) scans 0.5° cones and queries the TIC with a Tmag limit of 13. The console and web scanner share the selector. | [MAST TESS](https://archive.stsci.edu/missions-and-data/tess) · [TIC](https://arxiv.org/abs/1706.00495) |
| Photometry | [`TESSClient.fetch_lightcurve` and `clean_lightcurve`](../../pipeline/shared/infrastructure/photometry/tess_client.py) find calibrated products, remove missing values, normalize flux, and clip extreme values. | [Lightkurve](https://lightkurve.github.io/lightkurve/) · [MAST TESS](https://archive.stsci.edu/missions-and-data/tess) |
| Catalog cross-matching | [`CatalogCrossMatcher`](../../pipeline/shared/infrastructure/catalogs/cross_match.py) queries the local black hole registry, the NASA planet and TOI archives, and TIC properties and coordinates. Available data depends on catalog coverage and query results. | [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) · [TOI table definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html) |

## Black holes and compact binaries

| Method | What Astro Sentinel evaluates | Source |
|---|---|---|
| Gravitational microlensing | [`microlensing.py`](../../pipeline/black_holes/detectors/microlensing.py) fits a point-lens profile and uses magnification, timescale, symmetry, and fit quality to select events. Mass estimates depend on model assumptions. | [Paczyński, 1986](https://ui.adsabs.harvard.edu/abs/1986ApJ...304....1P/abstract) |
| Ellipsoidal modulation | [`ellipsoidal.py`](../../pipeline/black_holes/detectors/ellipsoidal.py) looks for double-wave modulation due to tidal distortion in binaries and estimates properties under stellar assumptions. | [Morris, 1985](https://ui.adsabs.harvard.edu/abs/1985ApJ...295..143M/abstract) |
| Self-lensing | [`self_lensing.py`](../../pipeline/black_holes/detectors/self_lensing.py) looks for narrow brightenings consistent with magnification by an orbital companion. | [Agol, 2003](https://doi.org/10.1086/376833) · [Kruse and Agol, 2014](https://doi.org/10.1126/science.1250899) |
| Doppler beaming | [`doppler_beaming.py`](../../pipeline/black_holes/detectors/doppler_beaming.py) looks for flux modulation at the orbital frequency and estimates amplitude and derived parameters. | [Mazeh and Faigler, 2010](https://arxiv.org/abs/1008.3028) |
| Flickering and the RMS–flux relation | [`accretion_flickering.py`](../../pipeline/black_holes/detectors/accretion_flickering.py) measures the association between flux level and dispersion across light curve segments. | [Uttley and McHardy, 2001](https://arxiv.org/abs/astro-ph/0103367) |
| Box Least Squares | [`bls_detector.py`](../../pipeline/shared/detectors/bls_detector.py) searches for recurring dips with a box model. Different physical mechanisms can produce such dips. | [Kovács, Zucker and Mazeh, 2002](https://arxiv.org/abs/astro-ph/0206099) |
| Centroid and phase coherence | [`centroid_veto.py`](../../pipeline/shared/detectors/centroid_veto.py) and [`eccentric_harmonics.py`](../../pipeline/black_holes/detectors/eccentric_harmonics.py) check centroid shifts, phase persistence, and harmonic content. Local heuristics assess contamination and stellar activity. | [Thompson et al., 2018](https://doi.org/10.3847/1538-4365/aab4f9) |
| Roche lobe | [`RocheLobeAnalyzer.calculate_roche_geometry`](../../pipeline/black_holes/analysis/roche_analyzer.py) uses mass ratio and separation to estimate Roche lobe geometry in a binary. | [Eggleton, 1983](https://ui.adsabs.harvard.edu/abs/1983ApJ...268..368E/abstract) |
| Multi-source verification | [`AutoVerifier`](../../pipeline/shared/infrastructure/catalogs/auto_verifier.py) checks astrometry, X-ray counterparts, exoplanet catalog conflicts, and mass estimates. The combined score and cutoff of 60 are project rules. Candidates that pass may undergo spectral inspection. | [Gaia DR3](https://www.cosmos.esa.int/web/gaia/dr3) · [HEASARC](https://heasarc.gsfc.nasa.gov/) · [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) |
| Bayesian inference | [`BayesianMCMCAnalyzer.fit_bh_posterior`](../../pipeline/black_holes/analysis/bayesian_mcmc.py) fits a posterior for candidates that pass verification, conditional on the model and priors. | [Foreman-Mackey et al., 2013, emcee](https://arxiv.org/abs/1202.3665) |

## Exoplanets and machine learning

| Method | What Astro Sentinel evaluates | Source |
|---|---|---|
| Transit search | [`run_tls_analysis`](../../pipeline/exoplanets/detectors.py) scans a period grid, folds and bins the photometry, and compares depth with out-of-transit dispersion. The binned approximation fixes the initial duration to a fraction of the trial period. | [Hippke and Heller, 2019, TLS](https://arxiv.org/abs/1901.02015) |
| Odd and even transit depths | [`odd_even_depth_veto`](../../pipeline/exoplanets/detectors.py) compares depths in alternating epochs to flag possible eclipsing binaries. | [Thompson et al., 2018](https://doi.org/10.3847/1538-4365/aab4f9) |
| Secondary eclipse | [`secondary_eclipse_veto`](../../pipeline/exoplanets/detectors.py) looks for a dip near the phase opposite the primary transit. | [Thompson et al., 2018](https://doi.org/10.3847/1538-4365/aab4f9) |
| Epochs and stability | [`verify_distinct_transit_epochs` and `jackknife_transit_veto`](../../pipeline/exoplanets/detectors.py) check coverage of distinct events and assess whether one event dominates the result. | Implementation and thresholds in the linked code. |
| Duration, radius, and aliases | [`transit_duration_ratio_veto` and `derive_planetary_parameters`](../../pipeline/exoplanets/detectors.py) and [pipeline](../../pipeline/exoplanets/standalone.py) apply geometric and dynamical approximations. The pipeline applies local cuts for radius, SDE, and problematic periods. | [Mandel and Agol, 2002](https://faculty.washington.edu/agol/MandelAgol2002.pdf) |
| Supervised classification | [`SupervisedExoplanetVetter`](../../pipeline/exoplanets/ml/supervised_vetter.py) combines Random Forest and calibrated SVM using synthetic vetting and transit features. | [Breiman, 2001](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf) · [Cortes and Vapnik, 1995](https://doi.org/10.1007/BF00994018) |
| Neural morphology | [`DeepTransitNet`](../../pipeline/exoplanets/ml/deep_transit_net.py) folds the curve, extracts a 64-bin profile and fixed-filter responses, and applies a 64–32–16 MLP. Observational training uses TESS curves and TOI labels for confirmed or known planets and false positives. | [Data Mining Class 15, UdeA](https://esilvavilla.github.io/MineriaDatosweb/Clase_15_Deep_Learning_1.html) · [Shallue and Vanderburg, 2018](https://arxiv.org/abs/1712.05044) |
| Anomalies | [`UnsupervisedAnomalyDetector`](../../pipeline/shared/ml/unsupervised_anomaly.py) applies Isolation Forest to photometric statistics from a synthetic training set. | [Liu, Ting and Zhou, 2008](https://doi.org/10.1109/ICDM.2008.17) |


The general pipeline records ML results as diagnostics and uses physical and catalog checks to propose candidates. Synthetic experiments verify code behavior. The training command reports classification metrics on held-out TICs folded with catalog ephemerides.

## Transients and software verification

| Method | What Astro Sentinel evaluates | Source |
|---|---|---|
| Peak, cadences, and morphology | [`BrightnessExcursionDetector.analyze_lightcurve`](../../pipeline/brightness_excursions/detector.py) measures flux excursions, checks adjacent cadences, and scores rise and decline windows. Event labels are heuristics for follow-up. | Implementation and thresholds in the linked code. |
| Multimodal audit | [`AutomatedMultiModalBenchmarkRunner`](../../pipeline/shared/validation/multi_modal_benchmark.py) tests synthetic curves with parameters inspired by known targets. | Implementation and thresholds in the linked code. |
| Neighborhood visualization | [`NeighborhoodOrbitAnalyzer`](../../pipeline/black_holes/analysis/orbit_analyzer.py) queries nearby sources and proper motions. The dashboard orbit comes from a simulation seeded by the identifier. | [Gaia DR3](https://www.cosmos.esa.int/web/gaia/dr3) |
| Contracts and quality | [SDD judges](../../sdd/judges/verification_judges.py) check state integrity, candidate contracts, and notification policies. | [`sdd/`](../../sdd/) |

## Module boundaries

| Responsibility | Entry point |
|---|---|
| Automatic target selection and sources | [`SkyPatchManager`](../../pipeline/shared/application/sky_patch_manager.py), [`TESSClient`](../../pipeline/shared/infrastructure/photometry/tess_client.py), [`CatalogCrossMatcher`](../../pipeline/shared/infrastructure/catalogs/cross_match.py) |
| Shared acquisition and concurrency | [`GeneralPipeline.analyze_target`](../../pipeline/shared/application/general_pipeline.py) |
| Black holes | [`BlackHolePipeline.evaluate_in_memory`](../../pipeline/black_holes/pipeline.py), with a class for each major signature in [`detectors/`](../../pipeline/shared/detectors/) |
| Exoplanets | [`ExoplanetPipeline.evaluate_in_memory`](../../pipeline/exoplanets/pipeline.py), which calls methods in [`ExoplanetDetectorEngine`](../../pipeline/exoplanets/detectors.py) and classes in [`ml/`](../../pipeline/shared/ml/) |
| Brightness excursions | [`BrightnessExcursionPipeline.evaluate`](../../pipeline/brightness_excursions/pipeline.py), with measurements in the [detector](../../pipeline/brightness_excursions/detector.py) |
| Entry points and publishing | [Console](../../pipeline/shared/interfaces/console.py), [Flask](../../app/server.py), [synchronization](../../pipeline/shared/application/sync_evaluator.py), [notifier](../../pipeline/shared/infrastructure/outputs/notifier.py) and [exoplanet notifier](../../pipeline/exoplanets/notifier.py) |

Each modality orchestrator assembles its verdict and applies simple cuts. Statistical correction, multi-sector stitching, and kinematics utilities are available for workflows that use them.
