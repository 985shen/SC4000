import json
import numpy as np
import pandas as pd
import pytest
from src.calibrate_women import confidence_features, apply_confidence_calibrator, parse_stage2_ids
from src.blend_predictions import blend_predictions
from src.validation import check_submission, compare_predictions


def test_shipped_final_submission_is_valid(root):
    assert check_submission(root / "outputs/submission.csv", root / "data/raw/SampleSubmissionStage2.csv")["rows"] == 132133


def test_shipped_final_is_exact_historical_reference(root):
    result = compare_predictions(root / "outputs/submission.csv", root / "data/reference/final/stage2_predictions.csv")
    assert result["exact_values"]


def test_confidence_features_reverse_sign():
    p = np.array([0.02, 0.15, 0.3, 0.5, 0.78, 0.94])
    np.testing.assert_allclose(confidence_features(p), -confidence_features(1 - p), atol=1e-13)


def test_womens_calibration_is_symmetric(root):
    model = json.loads((root / "models/replay/women_calibration.json").read_text())
    p = np.linspace(0.001, 0.999, 200)
    _, forward, _ = apply_confidence_calibrator(p, model)
    _, reverse, _ = apply_confidence_calibrator(1 - p, model)
    np.testing.assert_allclose(forward + reverse, np.ones(len(p)), atol=1e-14)


def test_only_seeded_womens_rows_change(root):
    before = pd.read_csv(root / "data/reference/men_calibrated/stage2_predictions.csv")
    after = pd.read_csv(root / "outputs/submission.csv")
    seeds = pd.read_csv(root / "data/raw/WNCAATourneySeeds.csv")
    field = set(seeds.loc[seeds["Season"].eq(2026), "TeamID"])
    ids = parse_stage2_ids(before["ID"])
    eligible = ids["Division"].eq("W") & ids["TeamA"].isin(field) & ids["TeamB"].isin(field)
    changed = before["Pred"].to_numpy() != after["Pred"].to_numpy()
    assert eligible.sum() == 2278
    np.testing.assert_array_equal(changed, eligible)


def test_blend_is_the_exact_component_average(root, tmp_path):
    blend_predictions(root / "data/reference", tmp_path)
    a = pd.read_csv(root / "data/reference/team_strength/stage2_predictions.csv")
    b = pd.read_csv(root / "data/reference/seed_history/stage2_predictions.csv")
    result = pd.read_csv(tmp_path / "stage2_predictions.csv")
    np.testing.assert_allclose(result["Pred"], 0.5 * (a["Pred"].to_numpy() + b["Pred"].to_numpy()), atol=2e-15, rtol=0)


def test_invalid_cross_division_id_is_rejected():
    with pytest.raises(ValueError):
        parse_stage2_ids(pd.Series(["2026_1101_3101"]))


def test_duplicate_ids_fail_submission_check(tmp_path):
    frame = pd.DataFrame({"ID": ["2026_1101_1102"] * 2, "Pred": [0.3, 0.4]})
    frame.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        check_submission(tmp_path / "bad.csv", tmp_path / "bad.csv")
