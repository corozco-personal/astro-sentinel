"""
Astro Sentinel — Machine Learning & Deep Learning Package
---------------------------------------------------------
Provides three complementary ML/DL layers for astrophysical time-series analysis:
1. Unsupervised Anomaly Detection (Isolation Forest + PCA)
2. Supervised Exoplanet Vetting Ensemble (Random Forest + SVM)
3. Deep Learning Transit Morphology Classifier (1D-Conv Feature Extractor + Deep MLP)
"""

from pipeline.ml.unsupervised_anomaly import UnsupervisedAnomalyDetector
from pipeline.ml.supervised_vetter import SupervisedExoplanetVetter
from pipeline.ml.deep_transit_net import DeepTransitNet

__all__ = [
    "UnsupervisedAnomalyDetector",
    "SupervisedExoplanetVetter",
    "DeepTransitNet",
]
