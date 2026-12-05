# Machine learning for transits

| Model | Input and output |
|---|---|
| [Morphology MLP](deep_transit_net.py) | Uses a folded light curve in 64 bins and fixed-filter responses. Produces a planet score when a trained observational model is loaded and transit coverage is sufficient. |
| [Random Forest and SVM](supervised_vetter.py) | Computes an ensemble score from transit measurements and vetting diagnostics. |
| [Isolation Forest](unsupervised_anomaly.py) | Computes an anomaly diagnostic from flux statistics. |

The observational network trains on TESS photometry with TOI catalog labels. The ensemble and anomaly detector use synthetic training examples. The [exoplanet pipeline](../domain/exoplanets.py) records model outputs as diagnostics and uses physical and catalog criteria for the final verdict.

[Training, metrics, and dashboard output](../../README.md#train-and-inspect-the-observational-transit-network)
