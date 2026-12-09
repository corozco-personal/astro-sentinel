"""Neural diagnostic for periodic compact-binary photometric signatures."""

import joblib
import numpy as np


def orbital_features(time, flux, period):
    """Measure harmonic content at a supplied orbital period."""
    if period is None or not np.isfinite(period) or period <= 0:
        return None
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[valid], flux[valid]
    if len(time) < 64 or np.ptp(time) < 2 * period:
        return None
    phase = ((time - time.min()) / period) % 1
    if np.unique(np.floor(phase * 16)).size < 12:
        return None
    harmonics = 2 * np.pi * phase[:, None] * np.arange(1, 5)
    design = np.column_stack([np.ones(len(time)), np.sin(harmonics), np.cos(harmonics)])
    coefficients, _, rank, _ = np.linalg.lstsq(design, flux, rcond=None)
    if rank < design.shape[1]:
        return None
    spread = np.std(flux)
    if spread <= 0 or not np.isfinite(spread):
        return None
    amplitudes = np.hypot(coefficients[1:5], coefficients[5:9]) / spread
    residual = (flux - design @ coefficients) / spread
    return np.r_[amplitudes, np.std(residual), np.quantile(residual, [0.05, 0.5, 0.95])]


class BlackHoleSignatureNet:
    """Score similarity to the synthetic compact-binary training class."""

    def __init__(self, estimator):
        self.estimator = estimator

    @classmethod
    def load(cls, path):
        """Load an artifact produced by the local training command."""
        return cls(joblib.load(path))

    def evaluate(self, time, flux, period):
        features = orbital_features(time, flux, period)
        if features is None:
            return {"status": "insufficient_period_or_coverage", "training_source": "synthetic"}
        score = self.estimator.predict_proba(features[None, :])[0, 1]
        return {
            "status": "scored",
            "signature_score": float(score),
            "orbital_period_days": float(period),
            "training_source": "synthetic",
        }
