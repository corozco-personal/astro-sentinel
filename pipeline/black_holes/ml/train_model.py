"""Train a periodic signature classifier on simulated binary light curves."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_DIR
from pipeline.black_holes.ml.signature_net import orbital_features


def simulated_examples(rng, per_class):
    features, labels = [], []
    for label in (0, 1):
        for index in range(per_class):
            period = rng.uniform(0.5, 7)
            time = np.sort(rng.uniform(0, 27, 600))
            epoch = rng.random()
            phase = (time / period + epoch) % 1
            angle = 2 * np.pi * phase
            amplitude = rng.uniform(0.001, 0.02)
            beaming = amplitude * rng.uniform(0, 0.45)
            flux = 1 - amplitude * np.cos(2 * angle) + beaming * np.sin(angle)
            if label == 0:
                kind = index % 3
                if kind == 0:
                    # Ordinary ellipsoidal binary. Its modulation can be indistinguishable.
                    flux += amplitude * rng.uniform(0, 0.75) * np.cos(angle)
                elif kind == 1:
                    # A stellar binary with eclipses of unequal depth.
                    primary = np.minimum(phase, 1 - phase)
                    secondary = np.abs(phase - 0.5)
                    width = rng.uniform(0.015, 0.08)
                    flux -= amplitude * (rng.uniform(1, 6) * np.exp(-0.5 * (primary / width)**2)
                                         + rng.uniform(0.2, 3) * np.exp(-0.5 * (secondary / width)**2))
                else:
                    # Rotation with evolving spots and a second harmonic.
                    flux = 1 + amplitude * (1 + 0.5 * np.sin(time / 9)) * np.sin(angle)
                    flux += amplitude * rng.uniform(0, 0.6) * np.sin(2 * angle + rng.uniform(0, 6))
            flux += rng.normal(0, rng.uniform(0.0005, 0.01), len(time))
            flux += rng.uniform(0, 0.003) * np.sin(2 * np.pi * time / rng.uniform(8, 25))
            features.append(orbital_features(time, flux, period))
            labels.append(label)
    return np.stack(features), np.asarray(labels)


def train(output_dir, per_class, seed):
    train_seed, test_seed = np.random.SeedSequence(seed).spawn(2)
    train_features, train_labels = simulated_examples(np.random.default_rng(train_seed), per_class)
    test_features, test_labels = simulated_examples(np.random.default_rng(test_seed), max(10, per_class // 3))
    estimator = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=seed, early_stopping=True),
    )
    estimator.fit(train_features, train_labels)
    predictions = estimator.predict(test_features)
    classes = ["stellar_binary_or_rotation", "compact_binary_signature"]
    metrics = {
        "training_source": "synthetic",
        "scope": "Periodic morphology conditioned on a supplied orbital period",
        "seed": seed,
        "train_count": len(train_labels),
        "test_count": len(test_labels),
        "class_order": classes,
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            test_labels, predictions, labels=[0, 1], target_names=classes, output_dict=True, zero_division=0,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, output_dir / "black_hole_signature_model.joblib")
    (output_dir / "black_hole_signature_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.per_class < 30:
        parser.error("--per-class must be at least 30")
    metrics = train(args.output_dir, args.per_class, args.seed)
    print(f"Synthetic examples: {metrics['train_count']} train, {metrics['test_count']} test")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")
    print(f"Metrics: {args.output_dir / 'black_hole_signature_metrics.json'}")


if __name__ == "__main__":
    main()
