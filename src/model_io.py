"""Save trained models and use them to predict the required tournament matchups."""

from pathlib import Path
from importlib.metadata import version
import json
import joblib
import numpy as np
import pandas as pd
from .validation import json_native


def software_versions() -> dict:
    """Record package versions so fitted-model predictions can be repeated."""
    import platform
    return {"python": platform.python_version(), **{
        package: version(package) for package in
        ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib"]}}


def export_base_models(trainer) -> None:
    """Save fitted predictors, preprocessing, and team features for later matchup prediction."""
    season = trainer.PREDICTION_SEASON
    def current(frame):
        """Keep target-season team features for predicting the required matchups."""
        return frame[frame["Season"].eq(season)].copy().reset_index(drop=True)

    feature_state = {name: getattr(trainer, name) for name in [
        "BASELINE_TEAM_COLUMNS", "BASELINE_DEFAULTS", "BASELINE_LINEAR_COLUMNS",
        "NO_RECENCY_COLUMNS", "MEN_V4_QUALITY_COLUMNS", "men_tree_columns",
        "men_team_columns_v4", "BASELINE_TEMPERATURE", "PREDICTION_SEASON"]}
    feature_state["baseline_team_feature_frame"] = current(trainer.baseline_team_feature_frame)
    feature_state["men_team_context"] = current(trainer.men_team_context)
    feature_state["raw"] = {"M": {"seeds": current(trainer.raw["M"]["seeds"])}}
    women = trainer.advanced_design["W"]
    feature_state["women_features"] = current(women["team_features"])
    feature_state["women_team_columns"] = women["team_columns"]
    feature_state["women_lean_columns"] = women["lean_columns"]

    estimators = {name: getattr(trainer, source) for name, source in {
        "pooled_baseline": "final_pooled_baseline_model",
        "men_strength": "men_no_recent_model", "men_tree": "men_tree_model",
        "men_seed_prior": "final_men_seed_model", "men_context": "men_conference_quality_model",
        "women_baseline": "final_women_baseline_model", "women_strength": "women_lean_model",
    }.items()}
    provenance = {"target_season": season, "tree_backend": trainer.tree_backend,
                  "software": software_versions(), "origin": "fresh raw-data training run",
                  "historical_checkpoint": False}
    strength = {"estimators": estimators, "feature_state": feature_state,
                "settings": {"men_context_weight": trainer.final_men_candidate_weight,
                             "women_weights": trainer.final_women_weights,
                             "women_temperature": trainer.final_women_temperature},
                "provenance": provenance}
    history = {"estimator": trainer.final_v5_candidate_model,
               "team_features": current(trainer.men_team_v5),
               "team_columns": trainer.MEN_V5_TEAM_COLUMNS,
               "model_columns": trainer.MEN_V5_CANDIDATE_COLUMNS,
               "settings": {"expert_weight": trainer.final_v5_candidate_weight,
                            "temperature": trainer.final_v5_temperature},
               "provenance": provenance}
    trainer.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(strength, trainer.model_dir / "team_strength.joblib", compress=3)
    joblib.dump(history, trainer.model_dir / "seed_history.joblib", compress=3)
    (trainer.model_dir / "training_metadata.json").write_text(
        json.dumps(json_native(provenance), indent=2) + "\n")


def predict_base_models(model_dir: Path, sample_path: Path, output_dir: Path) -> dict:
    """Predict the supplied 2026 matchups from trusted saved models without retraining."""
    from .train_base_models import BaseTrainer
    from .calibrate_women import parse_stage2_ids
    strength = joblib.load(Path(model_dir) / "team_strength.joblib")
    history = joblib.load(Path(model_dir) / "seed_history.joblib")
    state, estimators, settings = strength["feature_state"], strength["estimators"], strength["settings"]
    helper = BaseTrainer.__new__(BaseTrainer)
    helper.__dict__.update(state)
    sample = pd.read_csv(sample_path)
    matchups = parse_stage2_ids(sample["ID"])
    reverse = helper.reverse_matchups(matchups)
    columns = helper.BASELINE_LINEAR_COLUMNS
    baseline_forward = helper.make_baseline_matchup_features(matchups)[columns]
    baseline_reverse = helper.make_baseline_matchup_features(reverse)[columns]
    symmetric = helper.symmetric_predict_in_chunks
    pooled = helper.apply_temperature(
        symmetric(estimators["pooled_baseline"], baseline_forward, baseline_reverse),
        helper.BASELINE_TEMPERATURE)
    men_positions = np.flatnonzero(matchups["Division"].eq("M").to_numpy())
    women_positions = np.flatnonzero(matchups["Division"].eq("W").to_numpy())
    men = matchups.iloc[men_positions].reset_index(drop=True)
    women = matchups.iloc[women_positions].reset_index(drop=True)
    mf = helper.make_advanced_matchup_features(men, helper.men_team_context, helper.men_team_columns_v4)
    mr = helper.make_advanced_matchup_features(helper.reverse_matchups(men), helper.men_team_context, helper.men_team_columns_v4)
    lean_columns = helper.NO_RECENCY_COLUMNS["M"]
    lean = symmetric(estimators["men_strength"], mf[lean_columns], mr[lean_columns])
    tree = symmetric(estimators["men_tree"], mf[helper.men_tree_columns], mr[helper.men_tree_columns], chunk_size=10000)
    seed = helper.predict_seed_bt(estimators["men_seed_prior"], men, "M", helper.PREDICTION_SEASON)
    context = symmetric(estimators["men_context"], mf[helper.MEN_V4_QUALITY_COLUMNS], mr[helper.MEN_V4_QUALITY_COLUMNS])
    anchor = np.mean(np.column_stack([pooled[men_positions], lean, tree, seed]), axis=1)
    men_probability = np.clip(anchor + settings["men_context_weight"] * (context - anchor), 0.001, 0.999)

    wf = helper.make_advanced_matchup_features(women, state["women_features"], state["women_team_columns"])
    wr = helper.make_advanced_matchup_features(helper.reverse_matchups(women), state["women_features"], state["women_team_columns"])
    women_baseline = symmetric(estimators["women_baseline"], baseline_forward.iloc[women_positions], baseline_reverse.iloc[women_positions])
    wc = state["women_lean_columns"]
    women_strength = symmetric(estimators["women_strength"], wf[wc], wr[wc])
    women_raw = np.column_stack([women_baseline, women_strength]) @ settings["women_weights"]
    women_probability = np.clip(helper.apply_temperature(women_raw, settings["women_temperature"]), 0.001, 0.999)
    team_strength = np.empty(len(sample))
    team_strength[men_positions], team_strength[women_positions] = men_probability, women_probability
    team_strength = np.clip(team_strength, 0.001, 0.999)

    hf = helper.make_advanced_matchup_features(men, history["team_features"], history["team_columns"])
    hr = helper.make_advanced_matchup_features(helper.reverse_matchups(men), history["team_features"], history["team_columns"])
    hc = history["model_columns"]
    expert = symmetric(history["estimator"], hf[hc], hr[hc])
    raw_history = np.clip(men_probability + history["settings"]["expert_weight"] * (expert - men_probability), 0.001, 0.999)
    seed_history = team_strength.copy()
    seed_history[men_positions] = np.clip(helper.apply_v5_temperature(raw_history, history["settings"]["temperature"]), 0.001, 0.999)
    result = {}
    for stage, probabilities in [("team_strength", team_strength), ("seed_history", seed_history)]:
        path = Path(output_dir) / "predictions" / stage / "stage2_predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ID": sample["ID"], "Pred": probabilities}).to_csv(path, index=False)
        result[stage] = str(path)
    return result
