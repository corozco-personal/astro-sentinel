"""Standalone black hole entry point retained for the legacy scanner and CLI."""

from config import OUTPUT_DIR, PipelineConfig
from pipeline.shared.infrastructure.catalogs.auto_verifier import AutoVerifier
from pipeline.shared.infrastructure.catalogs.cross_match import CatalogCrossMatcher
from pipeline.black_holes.pipeline import BlackHolePipeline as ScientificBlackHolePipeline
from pipeline.shared.infrastructure.catalogs.gaia_spectral import GaiaSpectralInspector
from pipeline.shared.infrastructure.outputs.proposal_generator import ProposalGenerator
from pipeline.shared.infrastructure.outputs.report_generator import ReportGenerator, write_black_hole_reports
from pipeline.shared.infrastructure.photometry.tess_client import TESSClient


class BlackHolePipeline(ScientificBlackHolePipeline):
    def __init__(self, config: PipelineConfig | None = None):
        self.tess_client = TESSClient()
        self.cross_matcher = CatalogCrossMatcher()
        self.report_gen = ReportGenerator(OUTPUT_DIR)
        self.proposal_gen = ProposalGenerator(OUTPUT_DIR)
        super().__init__(
            config=config if config is not None else PipelineConfig(),
            assess_novelty=self.cross_matcher.assess_undocumented_bh_potential,
            verify_candidate=AutoVerifier().run_auto_verification,
            inspect_spectrum=GaiaSpectralInspector().inspect_spectrum,
        )

    def analyze_target(self, target_id, sector=None):
        try:
            curve = self.tess_client.fetch_lightcurve(target_id, sector=sector)
        except Exception as error:
            return {"target_id": target_id, "status": "ERROR", "reason": f"Error downloading TESS data: {error}"}
        if curve is None:
            return {"target_id": target_id, "status": "NO_DATA", "reason": "No TESS lightcurve found in MAST archive"}
        catalog = self.cross_matcher.check_simbad_and_mast(target_id)
        return self.evaluate_in_memory(target_id, curve, catalog)

    def evaluate_in_memory(self, target_id, lc, cross_match):
        result = super().evaluate_in_memory(target_id, lc, cross_match)
        return write_black_hole_reports(result, self.report_gen, self.proposal_gen)
