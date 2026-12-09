"""
Astro Sentinel — Machine Learning & Deep Learning Package
---------------------------------------------------------
Provides three complementary ML/DL layers for astrophysical time-series analysis:
1. Unsupervised Anomaly Detection (Isolation Forest + PCA)
2. Supervised Exoplanet Vetting Ensemble (Random Forest + SVM)
3. Deep Learning Transit Morphology Classifier (1D-Conv Feature Extractor + Deep MLP)
"""

from pipeline.shared.ml.unsupervised_anomaly import UnsupervisedAnomalyDetector
from pipeline.exoplanets.ml.supervised_vetter import SupervisedExoplanetVetter
from pipeline.exoplanets.ml.deep_transit_net import DeepTransitNet
from pipeline.black_holes.ml.signature_net import BlackHoleSignatureNet

__all__ = [
    "UnsupervisedAnomalyDetector",
    "SupervisedExoplanetVetter",
    "DeepTransitNet",
    "BlackHoleSignatureNet",
]
