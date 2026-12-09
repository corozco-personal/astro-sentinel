# Training and validation

[`train_transit_model.py`](../../exoplanets/ml/train_model.py) joins the TOI catalog with observed TESS photometry. It separates training and test stars by TIC and exports the model, input catalog, predictions, and metrics. It accepts a local CSV catalog and cached FITS files.

```bash
python -m pipeline.exoplanets.ml.train_model --per-class 100
```

[`benchmark_calibration.py`](benchmark_calibration.py) defines reference targets and compares detections with catalog parameters. [`multi_modal_benchmark.py`](multi_modal_benchmark.py) generates synthetic signals to verify detectors across modalities. The training command reports performance on held-out observed stars.

[Training instructions and outputs](../../README.md#train-and-inspect-the-observational-transit-network)
