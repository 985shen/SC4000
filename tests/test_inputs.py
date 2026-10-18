import ast
import json
from pathlib import Path
import pandas as pd
import pytest
from src.paths import ProjectPaths, RAW_FILENAMES


def test_all_official_data_present(root):
    # Every competition table must be available for feature construction.
    paths = [root / "data/raw" / name for name in RAW_FILENAMES]
    assert len(paths) == 35
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
    assert len(list((root / "data/raw").glob("*.csv"))) == 35


def test_repository_paths_do_not_depend_on_working_directory(root, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert ProjectPaths.discover().root == root


def test_missing_root_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        ProjectPaths.discover(tmp_path)


def test_locked_snapshot_has_historical_training_targets(root):
    for stage in ["team_strength", "seed_history", "men_calibrated"]:
        frame = pd.read_csv(root / "data/reference" / stage / "historical_oof.csv")
        assert frame["Season"].max() < 2026
        assert frame["Target"].isin([0, 1]).all()


def test_reference_rows_and_official_order(root):
    ids = pd.read_csv(root / "data/raw/SampleSubmissionStage2.csv")["ID"]
    assert len(ids) == 132133 and not ids.duplicated().any()
    for stage in ["team_strength", "seed_history", "blend", "men_calibrated", "final"]:
        frame = pd.read_csv(root / "data/reference" / stage / "stage2_predictions.csv")
        assert frame["ID"].equals(ids)


def test_active_source_has_no_archive_reader(root):
    for source in (root / "src").glob("*.py"):
        code = source.read_text()
        ast.parse(code)
        assert "BundleReader" not in code
        assert "locate_source_bundle" not in code
        assert "march_machine_learning_mania_2026_complete_bundle" not in code
