"""Check matchup probabilities and compare them with the saved predictions."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

GAME_KEYS = ["Season", "Division", "TeamA", "TeamB", "Target"]

def json_native(value):
    """Prepare model parameters and validation scores for readable JSON output."""
    if isinstance(value, dict):
        return {str(k): json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_native(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value

def compare_predictions(actual: Path, reference: Path, column: str = "Pred", reference_column: str | None = None, tolerance: float = 1e-10) -> dict:
    """Align matchups and measure differences between two sets of winning probabilities."""
    a, b = pd.read_csv(actual), pd.read_csv(reference)
    rc = reference_column or column
    keys = ["ID"] if "ID" in a else GAME_KEYS
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError("Prediction comparison contains duplicate identifiers")
    merged = a[keys + [column]].rename(columns={column: "actual"}).merge(
        b[keys + [rc]].rename(columns={rc: "reference"}), on=keys, how="outer", validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all() or not merged["actual"].isna().equals(merged["reference"].isna()):
        raise ValueError("Prediction comparison has unmatched rows or different missingness")
    missing_rows = int(merged["actual"].isna().sum())
    merged = merged.dropna(subset=["actual", "reference"])
    differences = np.abs(merged["actual"] - merged["reference"])
    return {"rows": len(merged), "unevaluated_rows": missing_rows, "maximum_absolute_difference": float(differences.max()),
            "mean_absolute_difference": float(differences.mean()), "tolerance": tolerance,
            "within_tolerance": bool((differences <= tolerance).all()),
            "exact_values": bool((differences == 0).all())}

def check_submission(path: Path, sample_path: Path) -> dict:
    """Check that every official matchup has one valid winning probability."""
    frame, sample = pd.read_csv(path), pd.read_csv(sample_path)
    if frame.columns.tolist() != ["ID", "Pred"]:
        raise ValueError("Submission columns must be ID and Pred")
    if not frame["ID"].equals(sample["ID"]) or frame["ID"].duplicated().any():
        raise ValueError("Submission IDs differ from the official order")
    if not np.isfinite(frame["Pred"]).all() or not frame["Pred"].between(0, 1).all():
        raise ValueError("Submission contains invalid probabilities")
    return {"rows": len(frame), "all_checks_passed": True}
