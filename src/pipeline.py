"""Produce Kaggle predictions through saved-probability replay or raw-data rebuilding."""

from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from .paths import ProjectPaths, RAW_FILENAMES
from .validation import check_submission, compare_predictions, json_native


class ProjectPipeline:
    """Generate matchup probabilities from saved predictions or newly trained models."""

    def __init__(self, mode: str | None = None, root: Path | None = None,
                 output_dir: Path | None = None, model_dir: Path | None = None):
        """Set the data, output locations, and model settings for this prediction run."""
        self.paths = ProjectPaths.discover(root)
        self.config = self.paths.configuration()
        self.mode = mode or self.config["default_mode"]
        if self.mode not in {"replay", "rebuild"}:
            raise ValueError("mode must be replay or rebuild")
        if self.config["target_season"] != 2026:
            raise ValueError("The supplied models, folds, and acceptance rules are locked to 2026")
        if not isinstance(self.config["threads"], int) or self.config["threads"] < 1:
            raise ValueError("threads must be a positive integer")
        default_output = self.paths.root / ("outputs" if self.mode == "replay" else "outputs/rebuild")
        self.output_dir = Path(output_dir).resolve() if output_dir else default_output
        self.model_dir = Path(model_dir).resolve() if model_dir else self.paths.root / "models" / self.mode
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.records = {"mode": self.mode}
        self.trainer = None

    def prepare(self) -> dict:
        """Load saved probabilities for replay or build raw-data features for rebuild."""
        files = sorted(self.paths.raw.glob("*.csv"))
        if {p.name for p in files} != set(RAW_FILENAMES):
            missing = sorted(set(RAW_FILENAMES) - {p.name for p in files})
            extra = sorted({p.name for p in files} - set(RAW_FILENAMES))
            raise ValueError(f"Raw snapshot differs: missing={missing}, extra={extra}")
        if self.mode == "rebuild":
            from .train_base_models import BaseTrainer
            self.trainer = BaseTrainer(self.paths.raw, self.output_dir, self.model_dir,
                tree_backend=self.config["tree_backend"], threads=self.config["threads"])
            with threadpool_limits(limits=self.config["threads"]):
                self.trainer.prepare_features()
            detail = "Raw-data features constructed; no saved probabilities used for training."
        else:
            for filename in ["stage2_predictions.csv", "historical_oof.csv"]:
                if not (self.paths.reference / "men_calibrated" / filename).is_file():
                    raise FileNotFoundError(f"Missing replay input: {filename}")
            detail = "Replay uses preserved men's-calibrated predictions; base models are not retrained."
        self.records["inputs"] = {"official_csvs": len(files), "detail": detail}
        return self.records["inputs"]

    def train_base_models(self) -> dict:
        """Train the underlying models in rebuild; reuse their saved predictions in replay."""
        if self.mode == "replay":
            result = {"skipped": True, "reason": "Saved probabilities selected explicitly."}
        else:
            if self.trainer is None:
                raise RuntimeError("Call prepare() before train_base_models()")
            with threadpool_limits(limits=self.config["threads"]):
                self.trainer.train()
            self.trainer = None
            gc.collect()
            result = {"skipped": False, "models": ["team_strength.joblib", "seed_history.joblib"],
                      "tree_backend": self.config["tree_backend"]}
        self.records["base_training"] = result
        return result

    def blend(self) -> dict:
        """Average the two newly trained prediction sets, or skip when replaying their saved results."""
        if self.mode == "replay":
            result = {"skipped": True, "reason": "The saved replay inputs already include this stage."}
        else:
            from .blend_predictions import blend_predictions
            result = blend_predictions(self.output_dir / "predictions", self.output_dir / "predictions/blend")
        self.records["blend"] = result
        return result

    def calibrate_men(self) -> dict:
        """Test a men's correction in rebuild; retain the saved men's probabilities in replay."""
        if self.mode == "replay":
            result = {"skipped": True, "reason": "Preserved men's-calibrated probabilities are used unchanged."}
        else:
            from .calibrate_men import run_men_calibration
            with threadpool_limits(limits=self.config["threads"]):
                result = run_men_calibration(self.paths.raw, self.output_dir / "predictions", self.output_dir, self.model_dir)
        self.records["men_calibration"] = result
        return result

    def calibrate_women(self) -> dict:
        """Fit and apply the final women's confidence correction in either mode."""
        from .calibrate_women import run_women_calibration
        source = (self.paths.reference if self.mode == "replay" else self.output_dir / "predictions") / "men_calibrated"
        with threadpool_limits(limits=self.config["threads"]):
            result = run_women_calibration(source / "historical_oof.csv", source / "stage2_predictions.csv",
                                           self.paths.raw, self.output_dir, self.model_dir)
        self.records["women_calibration"] = result
        return result

    def verify(self) -> dict:
        """Check the Kaggle submission and compare it with the saved historical predictions."""
        submission = self.output_dir / "submission.csv"
        integrity = check_submission(submission, self.paths.raw / "SampleSubmissionStage2.csv")
        comparisons = {"final": compare_predictions(submission,
            self.paths.reference / "final/stage2_predictions.csv",
            tolerance=self.config["reference_comparison_tolerance"])}
        if self.mode == "rebuild":
            for stage, historical_column in [
                ("team_strength", "V4Probability"), ("seed_history", "V5Probability"),
                ("men_calibrated", "V9Probability")]:
                for filename, column in [("stage2_predictions.csv", "Pred"), ("historical_oof.csv", historical_column)]:
                    comparisons[stage + "/" + filename] = compare_predictions(
                        self.output_dir / "predictions" / stage / filename,
                        self.paths.reference / stage / filename, column=column,
                        tolerance=self.config["reference_comparison_tolerance"])
        elif comparisons["final"]["maximum_absolute_difference"] > 2e-15:
            raise AssertionError("Replay does not reproduce the preserved final submission")
        from .model_io import software_versions
        result = {"mode": self.mode, "integrity": integrity, "comparisons": comparisons,
                  "matches_archived_final": comparisons["final"]["within_tolerance"],
                  "software": software_versions(), "stages": self.records}
        destination = self.output_dir / "validation/run_metadata.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(json_native(result), indent=2) + "\n")
        return result

    def run(self) -> dict:
        """Run feature preparation, training, blending, and calibration to produce the final CSV."""
        self.prepare()
        self.train_base_models()
        self.blend()
        self.calibrate_men()
        self.calibrate_women()
        return self.verify()


def main():
    """Select replay or rebuild and generate the tournament prediction CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["replay", "rebuild"], default=None)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--strict-reference", action="store_true",
                        help="Also fail when a rebuilt result differs from the historical saved submission.")
    args = parser.parse_args()
    result = ProjectPipeline(args.mode, args.root, args.output_dir, args.model_dir).run()
    print(json.dumps(json_native(result), indent=2))
    if args.strict_reference and not result["matches_archived_final"]:
        raise SystemExit("Rebuild completed, but it does not match the archived final submission. See run_metadata.json.")


if __name__ == "__main__":
    main()
