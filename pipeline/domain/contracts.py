"""Shared input and output for scientific pipelines."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class Observation:
    target_id: str
    lightcurve: Any
    time: np.ndarray
    flux: np.ndarray
    catalog: dict
    detrend_exoplanet: bool = False

    @property
    def coordinates(self):
        tic = self.catalog.get("tic_info", {})
        return tic.get("ra"), tic.get("dec")


@dataclass(frozen=True)
class Finding:
    is_candidate: bool
    verdict: str
    details: dict


class ScientificPipeline(Protocol):
    def evaluate(self, observation: Observation) -> Finding:
        """Analyze prepared photometry without controlling the scan."""
