"""
Unsupervised Photometric Anomaly Detector (Class 12: Unsupervised ML)
---------------------------------------------------------------------
Uses Isolation Forest + StandardScaler on statistical and morphological
light-curve features to flag unusual astrophysical variability that may
not match standard parametric templates (e.g., dipper stars, exotic
accretion events, or non-periodic compact binary outbursts).
"""

import numpy as np
from typing import Dict, Any
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class UnsupervisedAnomalyDetector:
    """
    Lightweight Isolation Forest trained on a calibrated baseline of normal
    quiet/periodic stellar light curves to score photometric anomalies.
    """

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
        )
        self._is_fitted = False
        self._fit_baseline()

    @staticmethod
    def extract_features(flux: np.ndarray) -> np.ndarray:
        """
        Extracts 6 robust statistical features from a normalized light curve:
        [std, skewness_proxy, kurtosis_proxy, p05_dip, p95_flare, iqr_ratio]
        """
        f = np.asarray(flux, dtype=np.float64)
        f = f[np.isfinite(f)]
        if len(f) < 20:
            return np.zeros(6, dtype=np.float64)

        med = np.median(f)
        if med != 0:
            f = f / med

        std = float(np.std(f))
        p05, p25, p75, p95 = np.percentile(f, [5, 25, 75, 95])
        iqr = float(p75 - p25) + 1e-8
        dip_depth = float(1.0 - p05)
        flare_amp = float(p95 - 1.0)

        # Robust skewness & tail-heaviness proxies
        centered = f - 1.0
        skew_proxy = float(np.mean(centered**3) / ((std + 1e-8) ** 3))
        kurt_proxy = float(np.mean(centered**4) / ((std + 1e-8) ** 4))
        iqr_ratio = float(std / iqr)

        return np.array(
            [std, skew_proxy, kurt_proxy, dip_depth, flare_amp, iqr_ratio],
            dtype=np.float64,
        )

    def _fit_baseline(self) -> None:
        """Fits the Isolation Forest on synthetic normal stellar photometry."""
        rng = np.random.default_rng(42)
        baseline_features = []
        for _ in range(300):
            # Quiet stars + mild sinusoidal rotational modulation
            n_pts = 500
            t = np.linspace(0, 27, n_pts)
            noise = rng.normal(0, rng.uniform(0.0002, 0.002), n_pts)
            rot_amp = rng.uniform(0.0, 0.003)
            rot_p = rng.uniform(2.0, 15.0)
            flux = 1.0 + rot_amp * np.sin(2.0 * np.pi * t / rot_p) + noise
            baseline_features.append(self.extract_features(flux))

        X = np.vstack(baseline_features)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self._is_fitted = True

    def score_lightcurve(self, flux: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates a light curve and returns an anomaly score and boolean flag.
        Negative decision_function values indicate anomalous light curves.
        """
        feats = self.extract_features(flux).reshape(1, -1)
        X_scaled = self.scaler.transform(feats)
        raw_score = float(self.model.decision_function(X_scaled)[0])
        pred = int(self.model.predict(X_scaled)[0])  # -1 = anomaly, 1 = normal

        # Convert decision score to intuitive 0..1 anomaly probability
        anomaly_prob = float(np.clip(0.5 - raw_score * 2.0, 0.0, 1.0))
        return {
            "is_anomaly": bool(pred == -1),
            "anomaly_score": round(anomaly_prob, 3),
            "raw_isolation_score": round(raw_score, 4),
        }
