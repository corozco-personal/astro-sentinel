"""Wire the observatory's adapters and registered scientific pipelines."""

import os
from pathlib import Path

from config import OUTPUT_DIR, PipelineConfig
from pipeline.ml.deep_transit_net import DeepTransitNet
from pipeline.infrastructure.catalogs.auto_verifier import AutoVerifier
from pipeline.infrastructure.catalogs.cross_match import CatalogCrossMatcher
from pipeline.domain.black_holes import BlackHolePipeline
from pipeline.domain.brightness_excursions import BrightnessExcursionPipeline
from pipeline.domain.exoplanets import ExoplanetPipeline
from pipeline.infrastructure.catalogs.gaia_spectral import GaiaSpectralInspector
from pipeline.application.general_pipeline import GeneralPipeline
from pipeline.infrastructure.photometry.tess_client import TESSClient


def build_default_pipeline(max_workers: int = 4) -> GeneralPipeline:
    catalog = CatalogCrossMatcher()
    configured_model = os.getenv("ASTRO_SENTINEL_TRANSIT_MODEL")
    model_path = Path(configured_model) if configured_model else OUTPUT_DIR / "transit_model.joblib"
    neural_model = DeepTransitNet.load(model_path) if configured_model or model_path.is_file() else None
    pipelines = {
        "black_hole": BlackHolePipeline(
            config=PipelineConfig(),
            assess_novelty=catalog.assess_undocumented_bh_potential,
            verify_candidate=AutoVerifier().run_auto_verification,
            inspect_spectrum=GaiaSpectralInspector().inspect_spectrum,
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
