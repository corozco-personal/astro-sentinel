"""
Deep Learning Transit Morphology Classifier (Class 15: Deep Learning)
---------------------------------------------------------------------
Lightweight AstroNet-inspired neural network combining 1D convolutional
matched-filter banks (U-shape vs. V-shape kernels) with a multi-layer
perceptron (64 -> 32 -> 16 ReLU hidden layers) to classify phase-folded
transit light curves into:
  - Class 1: U-shaped planetary transit (flat bottom, sharp ingress/egress)
  - Class 0: V-shaped eclipsing binary or noisy non-transit artifact
"""

from pathlib import Path

import joblib
import numpy as np
from typing import Dict, Any
from scipy.signal import correlate
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class DeepTransitNet:
    """
    1D-Conv Feature Extractor + Deep MLP (64, 32, 16) for phase-folded
    transit morphology classification.
    """

    N_BINS = 64

    def __init__(self, random_state: int = 42, *, synthetic_demo: bool = False):
        self.training_source = None
        self.scaler = StandardScaler()
        self.mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation="relu",
            max_iter=300,
            random_state=random_state,
            early_stopping=False,
        )
        # 1D convolutional kernels for U-shaped (box/limb-darkened) vs V-shaped (triangular) dips
        self.u_kernel = np.array([0.0, 0.0, -0.5, -1.0, -1.0, -1.0, -1.0, -0.5, 0.0, 0.0])
        self.v_kernel = np.array([0.0, -0.2, -0.4, -0.7, -1.0, -0.7, -0.4, -0.2, 0.0, 0.0])
        if synthetic_demo:
            self._fit_morphology_net(random_state)

    def _extract_conv_features(self, profile: np.ndarray) -> np.ndarray:
        """
        Normalizes a 64-bin folded transit profile and appends 1D convolutional
        matched-filter responses for U-shape vs V-shape morphology.
        """
        p = np.asarray(profile, dtype=np.float64)
        p = p - np.median(p)
        scale = np.max(np.abs(p)) + 1e-8
        p_norm = p / scale

        u_resp = correlate(p_norm, self.u_kernel, mode="valid")
        v_resp = correlate(p_norm, self.v_kernel, mode="valid")
        conv_summary = np.array(
            [
                float(np.max(u_resp)),
                float(np.max(v_resp)),
                float(np.max(u_resp) - np.max(v_resp)),
                float(np.mean(p_norm[26:38])),  # central trough flatness
            ],
            dtype=np.float64,
        )
        return np.concatenate([p_norm, conv_summary])

    def _fit_morphology_net(self, seed: int = 42) -> None:
        """Trains the deep MLP on synthetic U-shaped transits vs V-shaped EBs & noise."""
        rng = np.random.default_rng(seed)
        x = np.linspace(-1.0, 1.0, self.N_BINS)
        X_all, y_all = [], []

        # 250 U-shaped planetary transits (Mandel & Agol limb-darkened approximation)
        for _ in range(250):
            width = rng.uniform(0.18, 0.42)
            noise_lvl = rng.uniform(0.03, 0.18)
            profile = np.zeros_like(x)
            in_tr = np.abs(x) < width
            u_factor = np.sqrt(np.maximum(0.0, 1.0 - (x[in_tr] / width) ** 2))
            profile[in_tr] = -(0.85 + 0.15 * u_factor)
            profile += rng.normal(0, noise_lvl, self.N_BINS)
            X_all.append(self._extract_conv_features(profile))
            y_all.append(1)

        # 250 V-shaped EBs & pure noise artifacts
        for i in range(250):
            if i % 2 == 0:
                # V-shaped grazing eclipsing binary
                width = rng.uniform(0.25, 0.65)
                noise_lvl = rng.uniform(0.03, 0.18)
                profile = -np.maximum(0.0, 1.0 - np.abs(x) / width)
                profile += rng.normal(0, noise_lvl, self.N_BINS)
            else:
                # Pure noise / single-bin spike
                profile = rng.normal(0, 0.25, self.N_BINS)
                if rng.random() > 0.5:
                    profile[rng.integers(10, 54)] -= 1.0
            X_all.append(self._extract_conv_features(profile))
            y_all.append(0)

        X_mat = np.vstack(X_all)
        y_vec = np.array(y_all)
        self.fit_features(X_mat, y_vec, source="synthetic_demo")

    def fit_features(self, features, labels, *, source):
        self.mlp.fit(self.scaler.fit_transform(features), labels)
        self.training_source = source

    def save(self, path: Path):
        if self.training_source != "tess_toi":
            raise ValueError("Only the observational model can be installed.")
        joblib.dump((self.scaler, self.mlp), path)

    @classmethod
    def load(cls, path: Path):
        """Load an artifact produced by the local training command."""
        model = cls()
        model.scaler, model.mlp = joblib.load(path)
        model.training_source = "tess_toi"
        return model

    def transit_features(self, time, flux, period, t0, duration_hours):
        """Use the same folding and binning for training and prediction."""
        if not np.isfinite([period, t0, duration_hours]).all() or period <= 0 or duration_hours <= 0:
            return None
        time, flux = np.asarray(time), np.asarray(flux)
        valid = np.isfinite(time) & np.isfinite(flux)
        time, flux = time[valid], flux[valid]
        dur_days = duration_hours / 24.0
        window = min(max(dur_days * 2.5, 0.05 * period), 0.5 * period)
        phase_offset = (time - t0 + 0.5 * period) % period - 0.5 * period
        inside = np.abs(phase_offset) < dur_days / 2
        mask = np.abs(phase_offset) <= window
        if mask.sum() < 12 or inside.sum() < 3 or (mask & ~inside).sum() < 3:
            return None

        sub_t, sub_f = phase_offset[mask], flux[mask]
        bins = np.linspace(-window, window, self.N_BINS + 1)
        index = np.clip(np.searchsorted(bins, sub_t, side="right") - 1, 0, self.N_BINS - 1)
        counts = np.bincount(index, minlength=self.N_BINS)
        sums = np.bincount(index, weights=sub_f, minlength=self.N_BINS)
        baseline = np.median(flux[mask & ~inside])
        profile = np.divide(sums, counts, out=np.full(self.N_BINS, baseline, dtype=float), where=counts > 0)
        return self._extract_conv_features(profile)

    def classify_transit(
        self, time: np.ndarray, flux: np.ndarray, period: float, t0: float, duration_hours: float
    ) -> Dict[str, Any]:
        message = "Observational model unavailable"
        if self.training_source is not None:
            features = self.transit_features(time, flux, period, t0, duration_hours)
            if features is not None:
                prediction = self.mlp.predict_proba(self.scaler.transform(features.reshape(1, -1)))[0, 1]
                return {
                    "dl_passed": bool(prediction >= 0.45),
                    "u_shape_probability": round(float(prediction), 3),
                    "morphology": "Planet-like signal" if prediction >= 0.45 else "False-positive-like signal",
                    "training_source": self.training_source,
                }
            message = "Insufficient transit coverage for neural classification"
        return {"dl_passed": None, "u_shape_probability": None, "morphology": message,
                "training_source": self.training_source}
