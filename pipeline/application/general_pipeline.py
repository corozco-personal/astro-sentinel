"""Prepare observations and schedule the registered scientific pipelines."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pipeline.domain.contracts import Observation, ScientificPipeline
from pipeline.safe_logger import safe_print as print


class GeneralPipeline:
    def __init__(self, *, fetch_lightcurve, fetch_catalog, pipelines: Mapping[str, ScientificPipeline], max_workers: int = 4):
        self.fetch_lightcurve = fetch_lightcurve
        self.fetch_catalog = fetch_catalog
        self.pipelines = dict(pipelines)
        self.executor = ThreadPoolExecutor(max_workers=max(2, max_workers), thread_name_prefix="Analysis")

    def close(self):
        self.executor.shutdown()

    def analyze_target(self, target_id: str, *, detrend_exoplanet: bool = False, sector: int | None = None) -> dict:
        result = {
            "target_id": target_id,
            "status": "NO_DATA",
            "verdict": "No TESS lightcurve found in MAST archive",
            "ra": None,
            "dec": None,
            "is_candidate": False,
            "branches": dict.fromkeys(self.pipelines),
            "findings": {},
            "branch_errors": {},
        }
        options = {} if sector is None else {"sector": sector}
        lightcurve = self.fetch_lightcurve(target_id, **options)
        if lightcurve is None:
            return result

        time = np.array(lightcurve.time.value, dtype=float)
        flux = np.array(lightcurve.flux.value, dtype=float)
        time.setflags(write=False)
        flux.setflags(write=False)
        catalog = self.fetch_catalog(target_id)
        observation = Observation(target_id, lightcurve, time, flux, catalog, detrend_exoplanet)
        ra, dec = observation.coordinates
        result.update(status="SUCCESS", ra=ra, dec=dec, observations=len(time), catalog=catalog)

        futures = {
            name: self.executor.submit(pipeline.evaluate, observation)
            for name, pipeline in self.pipelines.items()
        }

        for name, future in futures.items():
            try:
                finding = future.result()
                result["branches"][name] = finding.details
                result["findings"][name] = finding
            except Exception as error:
                result["branch_errors"][name] = str(error)
                print(f"[General pipeline] {target_id} {name}: {error}")

        findings = result["findings"].values()
        candidates = [finding for finding in findings if finding.is_candidate]
        result["is_candidate"] = bool(candidates)
        verdicts = [finding.verdict for finding in candidates or findings if finding.verdict]
        if result["branch_errors"]:
            result["status"] = "ERROR"
            verdicts.extend(f"{name}: {error}" for name, error in result["branch_errors"].items())
        result["verdict"] = " | ".join(verdicts)
        return result
