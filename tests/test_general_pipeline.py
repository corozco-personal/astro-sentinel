from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pipeline.brightness_excursions.pipeline import BrightnessExcursionPipeline
from pipeline.shared.domain.contracts import Finding, Observation
from pipeline.shared.application.general_pipeline import GeneralPipeline


@pytest.fixture
def pipeline():
    fetch_lightcurve = Mock(return_value=SimpleNamespace(
        time=SimpleNamespace(value=np.arange(3)),
        flux=SimpleNamespace(value=np.ones(3)),
    ))
    fetch_catalog = Mock(return_value={"tic_info": {"ra": 10, "dec": 20}})
    pipelines = {
        "black_hole": Mock(),
        "exoplanet": Mock(),
        "transient": BrightnessExcursionPipeline(),
    }
    pipelines["black_hole"].evaluate.return_value = Finding(False, "", {})
    pipelines["exoplanet"].evaluate.return_value = Finding(False, "", {})
    general = GeneralPipeline(
        fetch_lightcurve=fetch_lightcurve, fetch_catalog=fetch_catalog, pipelines=pipelines, max_workers=2,
    )
    yield general
    general.close()


def test_candidate_branches_overlap_and_share_acquisition(pipeline):
    rendezvous = Barrier(2)

    def black_hole(observation):
        rendezvous.wait(timeout=3)
        assert isinstance(observation, Observation)
        return Finding(True, "black hole", {})

    def exoplanet(observation):
        rendezvous.wait(timeout=3)
        assert observation.coordinates == (10, 20)
        assert observation.detrend_exoplanet
        np.testing.assert_array_equal(observation.time, np.arange(3))
        assert not observation.flux.flags.writeable
        return Finding(True, "exoplanet", {})

    pipeline.pipelines["black_hole"].evaluate.side_effect = black_hole
    pipeline.pipelines["exoplanet"].evaluate.side_effect = exoplanet

    result = pipeline.analyze_target("TIC 1", detrend_exoplanet=True)

    pipeline.fetch_lightcurve.assert_called_once_with("TIC 1")
    pipeline.fetch_catalog.assert_called_once_with("TIC 1")
    assert result["status"] == "SUCCESS"
    assert result["is_candidate"]
    assert result["verdict"] == "black hole | exoplanet"


def test_one_branch_error_preserves_other_results(pipeline):
    pipeline.pipelines["black_hole"].evaluate.side_effect = RuntimeError("verification failed")
    pipeline.pipelines["exoplanet"].evaluate.return_value = Finding(True, "exoplanet", {})

    result = pipeline.analyze_target("TIC 1")

    assert result["status"] == "ERROR"
    assert result["is_candidate"]
    assert result["branches"]["black_hole"] is None
    assert not result["branches"]["transient"]["is_transient"]
    assert "black_hole: verification failed" in result["verdict"]


def test_missing_photometry_skips_catalog_and_branches(pipeline):
    pipeline.fetch_lightcurve.return_value = None

    result = pipeline.analyze_target("TIC 1")

    assert result["status"] == "NO_DATA"
    assert all(branch is None for branch in result["branches"].values())
    pipeline.fetch_catalog.assert_not_called()
    pipeline.pipelines["black_hole"].evaluate.assert_not_called()
    pipeline.pipelines["exoplanet"].evaluate.assert_not_called()


def test_registered_pipeline_appears_in_results_and_console(pipeline, capsys):
    from pipeline.shared.interfaces.console import print_result

    new_pipeline = Mock()
    new_pipeline.evaluate.return_value = Finding(
        True, "new science finding", {"validation_results": {"test": {"passed": True}}},
    )
    pipeline.pipelines["new_modality"] = new_pipeline

    result = pipeline.analyze_target("TIC 1")
    print_result(result)

    assert result["is_candidate"]
    assert result["findings"]["new_modality"].verdict == "new science finding"
    assert '[TIC 1] new_modality.test {"passed": true}' in capsys.readouterr().out


def test_console_automatically_selects_targets_and_respects_limit(monkeypatch, capsys):
    from pipeline.shared.interfaces import console

    selector = Mock()
    selector.select_next_patch.return_value = (280.0, -60.0, "patch", 0.5, ["TIC 1", "TIC 1", "TIC 2", "TIC 3"])
    pipeline = Mock()
    pipeline.analyze_target.side_effect = lambda target_id, **kwargs: {
        "target_id": target_id, "status": "NO_DATA", "verdict": "No observations",
        "branches": {"black_hole": None, "exoplanet": None, "transient": None},
    }
    monkeypatch.setattr(console, "SkyPatchManager", Mock(return_value=selector))
    monkeypatch.setattr(console, "build_default_pipeline", Mock(return_value=pipeline))

    assert console.main(["--max-targets", "2"]) == 0

    selector.select_next_patch.assert_called_once()
    assert [call.args[0] for call in pipeline.analyze_target.call_args_list] == ["TIC 1", "TIC 2"]
    assert "[TIC 2] END NO_DATA" in capsys.readouterr().out
    pipeline.close.assert_called_once()
