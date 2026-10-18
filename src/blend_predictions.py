"""Combine the strength and seed-history forecasts with an equal-weight average."""

from pathlib import Path
import numpy as np
import pandas as pd
from .validation import GAME_KEYS


def blend_predictions(predictions_dir: Path, destination: Path) -> dict:
    """Average the strength and seed-history probabilities to combine their different errors."""
    predictions_dir, destination = Path(predictions_dir), Path(destination)
    a = pd.read_csv(predictions_dir / "team_strength/stage2_predictions.csv")
    b = pd.read_csv(predictions_dir / "seed_history/stage2_predictions.csv")
    if not a["ID"].equals(b["ID"]) or a["ID"].duplicated().any():
        raise ValueError("Component prediction IDs or ordering differ")
    for frame in [a, b]:
        if not np.isfinite(frame["Pred"]).all() or not frame["Pred"].between(0, 1).all():
            raise ValueError("A component contains invalid probabilities")
    destination.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame({"ID": a["ID"], "Pred": 0.5 * (a["Pred"].to_numpy(float) + b["Pred"].to_numpy(float))})
    output.to_csv(destination / "stage2_predictions.csv", index=False)
    ah = pd.read_csv(predictions_dir / "team_strength/historical_oof.csv")
    bh = pd.read_csv(predictions_dir / "seed_history/historical_oof.csv")
    history = ah[GAME_KEYS + ["V3Probability", "V4Probability"]].merge(
        bh[GAME_KEYS + ["V5Probability"]], on=GAME_KEYS, validate="one_to_one")
    history = history.dropna(subset=["V3Probability", "V4Probability", "V5Probability"])
    history["V7Probability"] = 0.5 * (history["V4Probability"] + history["V5Probability"])
    history.to_csv(destination / "historical_oof.csv", index=False)
    return {"stage": "blend", "stage2_rows": len(output), "historical_rows": len(history)}
