import json
from pathlib import Path
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits
from src.pipeline import ProjectPipeline
from src.calibrate_men import run_men_calibration
from src.model_io import predict_base_models
from src.validation import compare_predictions


@pytest.mark.integration
def test_replay_runs_without_retraining(root, tmp_path):
    result = ProjectPipeline("replay", root, tmp_path / "outputs", tmp_path / "models").run()
    assert result["matches_archived_final"]
    assert result["stages"]["base_training"]["skipped"]
    assert result["comparisons"]["final"]["exact_values"]


@pytest.mark.integration
def test_mens_reference_reconstruction_is_exact(root, tmp_path):
    with threadpool_limits(limits=2):
        result = run_men_calibration(root / "data/raw", root / "data/reference", tmp_path / "outputs", tmp_path / "models")
    assert result["men_candidate_accepted"]
    assert not result["women_candidate_accepted"]
    assert result["changed_rows"] == 2278
    for filename, column in [("stage2_predictions.csv", "Pred"), ("historical_oof.csv", "V9Probability")]:
        comparison = compare_predictions(tmp_path / "outputs/predictions/men_calibrated" / filename,
            root / "data/reference/men_calibrated" / filename, column=column)
        assert comparison["exact_values"]


@pytest.mark.integration
def test_saved_models_reproduce_their_fresh_fit(root, tmp_path):
    with threadpool_limits(limits=2):
        predict_base_models(root / "models/rebuild", root / "data/raw/SampleSubmissionStage2.csv", tmp_path)
    for stage in ["team_strength", "seed_history"]:
        comparison = compare_predictions(tmp_path / "predictions" / stage / "stage2_predictions.csv",
            root / "outputs/rebuild/predictions" / stage / "stage2_predictions.csv")
        assert comparison["within_tolerance"]


def test_rebuild_does_not_overwrite_replay(root):
    replay = ProjectPipeline("replay", root)
    rebuild = ProjectPipeline("rebuild", root)
    assert replay.output_dir != rebuild.output_dir
    assert replay.model_dir != rebuild.model_dir
    assert rebuild.output_dir == root / "outputs/rebuild"


def test_unknown_execution_mode_fails(root):
    with pytest.raises(ValueError):
        ProjectPipeline("unknown", root)
