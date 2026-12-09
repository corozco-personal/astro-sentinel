"""
Supervised Exoplanet Vetting Ensemble (Classes 13 & 14: Random Forest + SVM)
----------------------------------------------------------------------------
Robovetter-style supervised ensemble combining a RandomForestClassifier and
a Support Vector Machine (SVC with RBF kernel) trained on calibrated
astrophysical vetting features to distinguish genuine exoplanets from
eclipsing binaries (EBs) and instrumental glitches.
"""

import numpy as np
from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler


class SupervisedExoplanetVetter:
    """
    Ensemble classifier (Random Forest + RBF SVM) operating on 7 physical
    vetting features:
      [sde, log10_depth_ppm, period_days, tdr_ratio, odd_even_sigma, secondary_snr, n_epochs]
    """

    def __init__(self, random_state: int = 42):
        self.scaler = StandardScaler()
        self.rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=random_state,
        )
        self.svm = CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, random_state=random_state),
            ensemble=False,
        )
        self._fit_calibrated_model(random_state)

    def _fit_calibrated_model(self, seed: int = 42) -> None:
        """
        Trains the RF + SVM ensemble on a physically calibrated dataset of:
        - Class 1: Genuine Exoplanets (SDE >= 7.5, depth 100-25000 ppm, P >= 0.6d,
                   TDR <= 1.3, odd_even < 2.5, secondary_snr < 2.5, epochs >= 3)
        - Class 0: False Positives (Eclipsing Binaries with odd_even > 3 or
                   secondary_snr > 3.5, aliased periods, TDR > 1.5, or single glitches)
        """
        rng = np.random.default_rng(seed)
        X_pos, X_neg = [], []

        # 300 genuine exoplanet samples
        for _ in range(300):
            sde = rng.uniform(7.5, 45.0)
            depth = np.log10(rng.uniform(100.0, 22000.0))
            period = rng.uniform(0.65, 25.0)
            tdr = rng.uniform(0.3, 1.25)
            odd_even = rng.uniform(0.0, 2.2)
            sec_snr = rng.uniform(-1.0, 2.2)
            epochs = rng.integers(3, 25)
            X_pos.append([sde, depth, period, tdr, odd_even, sec_snr, float(epochs)])

        # 300 false positive samples (EBs, secondary eclipses, glitches, aliased)
        for i in range(300):
            fp_type = i % 4
            if fp_type == 0:  # Eclipsing Binary (odd-even mismatch)
                sde = rng.uniform(8.0, 50.0)
                depth = np.log10(rng.uniform(2000.0, 80000.0))
                period = rng.uniform(0.5, 15.0)
                tdr = rng.uniform(0.5, 1.8)
                odd_even = rng.uniform(3.2, 18.0)
                sec_snr = rng.uniform(0.0, 6.0)
                epochs = rng.integers(3, 20)
            elif fp_type == 1:  # Secondary Eclipse (luminous companion)
                sde = rng.uniform(8.0, 40.0)
                depth = np.log10(rng.uniform(1000.0, 50000.0))
                period = rng.uniform(0.5, 15.0)
                tdr = rng.uniform(0.5, 1.5)
                odd_even = rng.uniform(0.0, 2.5)
                sec_snr = rng.uniform(3.6, 15.0)
                epochs = rng.integers(3, 20)
            elif fp_type == 2:  # Unphysical duration / stellar variability
                sde = rng.uniform(6.0, 25.0)
                depth = np.log10(rng.uniform(300.0, 30000.0))
                period = rng.uniform(0.5, 15.0)
                tdr = rng.uniform(1.6, 5.0)
                odd_even = rng.uniform(0.0, 2.5)
                sec_snr = rng.uniform(-1.0, 2.5)
                epochs = rng.integers(2, 15)
            else:  # Low SDE / single glitch / aliased period
                sde = rng.uniform(3.0, 7.2)
                depth = np.log10(rng.uniform(50.0, 5000.0))
                period = rng.uniform(0.45, 1.1)
                tdr = rng.uniform(0.2, 2.0)
                odd_even = rng.uniform(0.0, 3.0)
                sec_snr = rng.uniform(-1.0, 2.5)
                epochs = rng.integers(1, 3)

            X_neg.append([sde, depth, period, tdr, odd_even, sec_snr, float(epochs)])

        X = np.vstack([X_pos, X_neg])
        y = np.array([1] * len(X_pos) + [0] * len(X_neg))

        X_scaled = self.scaler.fit_transform(X)
        self.rf.fit(X_scaled, y)
        self.svm.fit(X_scaled, y)

    def predict(
        self,
        sde: float,
        depth_ppm: float,
        period_days: float,
        tdr_ratio: float,
        odd_even_sigma: float,
        secondary_snr: float,
        n_epochs: int,
    ) -> Dict[str, Any]:
        """Returns ensemble probability (RF + SVM) that the candidate is a genuine planet."""
        log_depth = float(np.log10(max(depth_ppm, 1.0)))
        feats = np.array(
            [[sde, log_depth, period_days, tdr_ratio, odd_even_sigma, secondary_snr, float(n_epochs)]],
            dtype=np.float64,
        )
        X_scaled = self.scaler.transform(feats)

        rf_prob = float(self.rf.predict_proba(X_scaled)[0, 1])
        svm_prob = float(self.svm.predict_proba(X_scaled)[0, 1])
        ensemble_prob = 0.5 * (rf_prob + svm_prob)

        return {
            "ml_passed": bool(ensemble_prob >= 0.55),
            "ensemble_probability": round(ensemble_prob, 3),
            "rf_probability": round(rf_prob, 3),
            "svm_probability": round(svm_prob, 3),
        }
