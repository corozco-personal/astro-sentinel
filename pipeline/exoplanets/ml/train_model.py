"""Train the transit network from catalog-labeled TESS photometry."""

import argparse
from datetime import datetime, timezone
from io import StringIO
import json
import re
from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import OUTPUT_DIR
from pipeline.shared.infrastructure.photometry.tess_client import TESSClient
from pipeline.exoplanets.ml.deep_transit_net import DeepTransitNet

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
LABELS = {"CP": 1, "KP": 1, "FP": 0}
COLUMNS = ["toi", "tid", "tfopwg_disp", "pl_orbper", "pl_tranmid", "pl_trandurh"]
QUERY = f"SELECT {', '.join(COLUMNS)} FROM toi WHERE tfopwg_disp IN ('CP', 'KP', 'FP')"


def fetch_catalog():
    response = requests.get(TAP_URL, params={"query": QUERY, "format": "csv"}, timeout=60)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def select_catalog_rows(catalog, seed):
    rows = catalog[COLUMNS].copy()
    for name in ("tid", "pl_orbper", "pl_tranmid", "pl_trandurh"):
        rows[name] = pd.to_numeric(rows[name], errors="coerce")
    rows["label"] = rows["tfopwg_disp"].map(LABELS)
    rows = rows.dropna()
    rows = rows[np.isfinite(rows[["tid", "pl_orbper", "pl_tranmid", "pl_trandurh"]]).all(axis=1)]
    rows = rows[(rows["tid"] > 0) & (rows["tid"] % 1 == 0) & (rows["pl_orbper"] > 0)
                & (rows["pl_trandurh"] > 0) & (rows["pl_tranmid"] > 2_400_000)]
    rows = rows[rows.groupby("tid")["label"].transform("nunique") == 1]
    return rows.sample(frac=1, random_state=seed).drop_duplicates("tid")


class CachedTESSPhotometry:
    """Read downloaded SPOC light curves without querying MAST."""

    def __init__(self, directory):
        self.files_by_tic = {}
        for path in sorted(directory.rglob("*_lc.fits"), reverse=True):
            match = re.match(r"tess\d+-s\d{4}-(\d+)-", path.name)
            if match:
                self.files_by_tic.setdefault(int(match[1]), []).append(path)
        self.cleaner = TESSClient()

    def fetch_lightcurve(self, target):
        tic = int(target.removeprefix("TIC "))
        for path in self.files_by_tic.get(tic, ()):
            try:
                return self.cleaner.clean_lightcurve(lk.read(path))
            except Exception as error:
                print(f"Skipping unreadable TESS file {path.name}: {error}")
        return None


def collect_examples(model, client, rows, per_class):
    features, examples = [], []
    for label, group in rows.groupby("label"):
        count = 0
        for row in group.itertuples(index=False):
            target = f"TIC {int(row.tid)}"
            curve = client.fetch_lightcurve(target)
            if curve is None:
                continue
            sample = model.transit_features(
                curve.time.tdb.jd, curve.flux.value, row.pl_orbper, row.pl_tranmid, row.pl_trandurh,
            )
            if sample is None:
                continue
            features.append(sample)
            examples.append({
                "tic": int(row.tid), "toi": row.toi, "disposition": row.tfopwg_disp, "label": int(label),
                "sector": curve.meta.get("SECTOR"), "period_days": row.pl_orbper,
                "epoch_bjd": row.pl_tranmid, "duration_hours": row.pl_trandurh,
            })
            count += 1
            if count == per_class:
                break
    return np.asarray(features), pd.DataFrame(examples)


def train(catalog, client, output_dir, per_class, seed):
    model = DeepTransitNet(random_state=seed)
    rows = select_catalog_rows(catalog, seed)
    features, examples = collect_examples(model, client, rows, per_class)
    if examples.empty or examples["label"].value_counts().reindex([0, 1], fill_value=0).min() < 10:
        raise ValueError("Training requires at least 10 observed TICs in each class after coverage checks.")

    labels = examples["label"].to_numpy()
    train_indices, test_indices = train_test_split(
        np.arange(len(labels)), test_size=0.25, stratify=labels, random_state=seed,
    )
    model.fit_features(features[train_indices], labels[train_indices], source="tess_toi")
    probabilities = model.mlp.predict_proba(model.scaler.transform(features[test_indices]))[:, 1]
    predictions = (probabilities >= 0.45).astype(int)
    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": TAP_URL,
        "photometry": "TESS / MAST via Lightkurve",
        "labels": LABELS,
        "seed": seed,
        "classification_threshold": 0.45,
        "train_count": len(train_indices),
        "test_count": len(test_indices),
        "class_order": ["false_positive", "planet"],
        "confusion_matrix": confusion_matrix(labels[test_indices], predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            labels[test_indices], predictions, labels=[0, 1],
            target_names=["false_positive", "planet"], output_dict=True, zero_division=0,
        ),
        "training_loss": model.mlp.loss_curve_,
    }
    examples["split"] = "train"
    examples.loc[test_indices, "split"] = "test"
    examples.loc[test_indices, "planet_score"] = probabilities
    examples.loc[test_indices, "prediction"] = predictions

    output_dir.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output_dir / "transit_catalog_snapshot.csv", index=False)
    examples.to_csv(output_dir / "transit_examples.csv", index=False)
    (output_dir / "transit_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    model.save(output_dir / "transit_model.joblib")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=100, help="Maximum observed examples per class")
    parser.add_argument("--catalog", type=Path, help="Use a previously downloaded NASA TOI CSV snapshot")
    parser.add_argument("--fits-dir", type=Path, help="Use downloaded TESS SPOC FITS files without querying MAST")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_class < 10:
        parser.error("--per-class must be at least 10")
    try:
        catalog = pd.read_csv(args.catalog) if args.catalog else fetch_catalog()
        client = CachedTESSPhotometry(args.fits_dir) if args.fits_dir else TESSClient()
        if args.fits_dir and not client.files_by_tic:
            raise ValueError(f"No TESS SPOC light curves found in {args.fits_dir}")
        metrics = train(catalog, client, args.output_dir, args.per_class, args.seed)
    except (requests.RequestException, ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(f"Observed TICs: {metrics['train_count']} train, {metrics['test_count']} test")
    print(f"Confusion matrix [false positive, planet]: {metrics['confusion_matrix']}")
    print(f"Metrics: {args.output_dir / 'transit_metrics.json'}")


if __name__ == "__main__":
    main()
