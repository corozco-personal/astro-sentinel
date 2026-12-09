"""Wire the observatory's adapters and registered scientific pipelines."""

import json
import os
from pathlib import Path

from config import OUTPUT_DIR, PipelineConfig
from pipeline.safe_logger import safe_print as print, setup_logging
from pipeline.black_holes.ml.signature_net import BlackHoleSignatureNet
from pipeline.exoplanets.ml.deep_transit_net import DeepTransitNet
from pipeline.shared.infrastructure.catalogs.auto_verifier import AutoVerifier
from pipeline.shared.infrastructure.catalogs.cross_match import CatalogCrossMatcher
from pipeline.black_holes.pipeline import BlackHolePipeline
from pipeline.brightness_excursions.pipeline import BrightnessExcursionPipeline
from pipeline.exoplanets.pipeline import ExoplanetPipeline
from pipeline.shared.infrastructure.catalogs.gaia_spectral import GaiaSpectralInspector
from pipeline.shared.application.general_pipeline import GeneralPipeline
from pipeline.shared.infrastructure.photometry.tess_client import TESSClient


def _log_model_metrics(label: str, model_loaded: bool, metrics_path: Path) -> None:
    if not model_loaded:
        print(f"[ML] {label}: model_unavailable (not trained yet)")
        return
    if metrics_path.is_file():
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            acc = m.get("classification_report", {}).get("accuracy")
            train_n = m.get("train_count", "?")
            test_n = m.get("test_count", "?")
            acc_str = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "N/A"
            print(f"[ML] {label}: LOADED | accuracy={acc_str} | train={train_n}, test={test_n}")
            return
        except Exception:
            pass
    print(f"[ML] {label}: LOADED")


def build_default_pipeline(max_workers: int = 4) -> GeneralPipeline:
    setup_logging()
    catalog = CatalogCrossMatcher()
    configured_model = os.getenv("ASTRO_SENTINEL_TRANSIT_MODEL")
    model_path = Path(configured_model) if configured_model else OUTPUT_DIR / "transit_model.joblib"
    neural_model = DeepTransitNet.load(model_path) if configured_model or model_path.is_file() else None
    black_hole_model_path = OUTPUT_DIR / "black_hole_signature_model.joblib"
    black_hole_model = BlackHoleSignatureNet.load(black_hole_model_path) if black_hole_model_path.is_file() else None
    _log_model_metrics("DeepTransitNet (Exoplanets)", neural_model is not None, OUTPUT_DIR / "transit_metrics.json")
    _log_model_metrics("BlackHoleSignatureNet (Black Holes)", black_hole_model is not None, OUTPUT_DIR / "black_hole_signature_metrics.json")
    pipelines = {
        "black_hole": BlackHolePipeline(
            config=PipelineConfig(),
            assess_novelty=catalog.assess_undocumented_bh_potential,
            verify_candidate=AutoVerifier().run_auto_verification,
            inspect_spectrum=GaiaSpectralInspector().inspect_spectrum,
            neural_model=black_hole_model,
        ),
        "exoplanet": ExoplanetPipeline(neural_model=neural_model),
        "transient": BrightnessExcursionPipeline(),
    }
    return GeneralPipeline(
        fetch_lightcurve=TESSClient().fetch_lightcurve,
        fetch_catalog=catalog.check_simbad_and_mast,
        pipelines=pipelines,
        max_workers=max_workers,
    )
