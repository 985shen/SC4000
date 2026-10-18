"""Train and evaluate the strength and seed-history prediction ensembles."""

from __future__ import annotations
import os
import time
import warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import trim_mean

from .features import FeatureBuilder

class BaseTrainer(FeatureBuilder):

    """Train team-strength and seed-history ensembles using earlier tournament seasons."""
    def __init__(self, data_dir: Path, output_dir: Path, model_dir: Path,
                 tree_backend: str = "lightgbm", threads: int = 2):
        """Set the data, output locations, and model settings for this prediction run."""
        self.DATA_DIR = Path(data_dir).resolve()
        self.OUTPUT_DIR = Path(output_dir).resolve()
        self.model_dir = Path(model_dir).resolve()
        self.tree_backend = tree_backend
        self.threads = int(threads)
        for relative in ["predictions/team_strength", "predictions/seed_history",
                         "validation/team_strength", "validation/seed_history"]:
            (self.OUTPUT_DIR / relative).mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.configure()

    def prepare_features(self):
        """Build regular-season features without using target-season tournament outcomes."""
        self.load_data()
        if self.PREDICTION_SEASON != 2026:
            raise ValueError("This locked workflow expects the supplied 2026 snapshot.")
        self.prepare_rankings()
        self.build_baseline_features()
        self.build_strength_features()
        self.prepare_seed_prior()
        self.configure_component_models()
        return self

    def train(self):
        """Validate on later seasons, fit the final base models, and save matchup probabilities."""
        self.validate_component_models()
        self.summarize_components()
        self.build_context_features()
        self.validate_team_strength()
        self.summarize_team_strength()
        self.fit_team_strength()
        self.build_seed_history_features()
        self.validate_seed_history()
        self.summarize_seed_history()
        self.fit_seed_history()
        from .model_io import export_base_models
        export_base_models(self)
        return self


    def status(self, message: str) -> None:
        """Show which feature or training stage is running."""
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    def configure(self):
        """Set training seasons, regularization, blend limits, and calibration settings."""

        warnings.filterwarnings("ignore")

        pd.set_option("display.max_columns", 180)

        pd.set_option("display.width", 190)

        self.RANDOM_STATE = 42

        self.MODERN_START = {"M": 2003, "W": 2010}

        self.OOF_START = 2011

        self.REPORT_SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]

        self.BASELINE_TEMPERATURE = 1.070443

        self.LEGACY_WOMEN_SHARPNESS = 1.08055

        self.MEN_QUALITY_C = 0.12

        self.WOMEN_META_WINDOW = 3

        self.WOMEN_META_HALF_LIFE = 1.5

        self.WOMEN_WEIGHT_FLOOR = 0.20

        self.WOMEN_TEMPERATURE_BOUNDS = (0.75, 1.25)

        self.WOMEN_TEMPERATURE_PENALTY = 0.0002

        self.SELECTED_SYSTEMS = [
            "POM", "MOR", "WLK", "RTH", "DOK", "DOL", "MAS", "COL",
            "RPI", "KPK", "BIH", "WOL", "DUN", "DCI", "PGH",
        ]

    def make_baseline_model(self) -> Pipeline:
        """Impute and scale matchup statistics before fitting regularized logistic regression."""
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=0.25, max_iter=3000, random_state=self.RANDOM_STATE)),
            ]
        )

    def reverse_matchups(self, matchups: pd.DataFrame) -> pd.DataFrame:
        """Swap the teams and outcome to test complementary winning probabilities."""
        reversed_frame = matchups.copy()
        reversed_frame["TeamA"] = matchups["TeamB"].to_numpy()
        reversed_frame["TeamB"] = matchups["TeamA"].to_numpy()
        if "Target" in reversed_frame:
            reversed_frame["Target"] = 1 - matchups["Target"].to_numpy()
        return reversed_frame

    def symmetric_predict(self, model, forward: pd.DataFrame, reverse: pd.DataFrame) -> np.ndarray:
        """Average both matchup directions so reversing the teams complements the probability."""
        return 0.5 * (
            model.predict_proba(forward)[:, 1] + 1 - model.predict_proba(reverse)[:, 1]
        )

    def make_lean_model(self, C: float) -> Pipeline:
        """Fit a regularized logistic model to a compact set of team-strength features."""
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=C, max_iter=4000, solver="liblinear", random_state=self.RANDOM_STATE)),
            ]
        )

    def make_lightgbm(self):
        """Model nonlinear feature interactions with the configured boosted-tree classifier."""
        if self.tree_backend == 'lightgbm':
            from lightgbm import LGBMClassifier
            return LGBMClassifier(objective='binary', n_estimators=350, learning_rate=0.02, num_leaves=9, max_depth=4, min_child_samples=25, subsample=0.85, colsample_bytree=0.8, reg_alpha=0.2, reg_lambda=5.0, random_state=self.RANDOM_STATE, n_jobs=self.threads, verbosity=-1)
        if self.tree_backend == 'hist_gradient_boosting':
            from sklearn.ensemble import HistGradientBoostingClassifier
            return HistGradientBoostingClassifier(learning_rate=0.04, max_iter=300, max_leaf_nodes=9, l2_regularization=5.0, random_state=self.RANDOM_STATE)
        raise ValueError('Unknown tree backend: ' + self.tree_backend)

    def seed_game_frame(self, division: str) -> pd.DataFrame:
        """Join tournament outcomes to both teams' seeds for learning seed strength."""
        games = self.canonical_tournament_rows(division)
        seeds = self.raw[division]["seeds"][["Season", "TeamID", "Seed"]].copy()
        seeds["SeedNum"] = self.numeric_seed(seeds["Seed"])
        games = games.merge(
            seeds[["Season", "TeamID", "SeedNum"]].rename(columns={"TeamID": "TeamA", "SeedNum": "SeedA"}),
            on=["Season", "TeamA"], how="left",
        ).merge(
            seeds[["Season", "TeamID", "SeedNum"]].rename(columns={"TeamID": "TeamB", "SeedNum": "SeedB"}),
            on=["Season", "TeamB"], how="left",
        )
        return games.dropna(subset=["SeedA", "SeedB"]).reset_index(drop=True)

    def fit_seed_bt(self, games: pd.DataFrame, reference_season: int) -> LogisticRegression:
        """Learn relative seed strength from earlier tournaments, with more weight on recent seasons."""
        row = np.arange(len(games))
        matrix = sparse.coo_matrix(
            (
                np.r_[np.ones(len(games)), -np.ones(len(games))],
                (
                    np.r_[row, row],
                    np.r_[games["SeedA"].astype(int).to_numpy() - 1, games["SeedB"].astype(int).to_numpy() - 1],
                ),
            ),
            shape=(len(games), 16),
        ).tocsr()
        weights = np.exp(-np.log(2) * (reference_season - games["Season"].to_numpy(float)) / 15.0)
        return LogisticRegression(
            C=0.5, fit_intercept=False, solver="liblinear", max_iter=1000,
            random_state=self.RANDOM_STATE,
        ).fit(matrix, games["Target"].to_numpy(int), sample_weight=weights)

    def predict_seed_bt(
        self,
        model: LogisticRegression, matchups: pd.DataFrame, division: str, season: int
    ) -> np.ndarray:
        """Predict from the two seeds; use 0.5 when either seed is unavailable."""
        seeds = self.raw[division]["seeds"]
        seeds = seeds[seeds["Season"] == season][["TeamID", "Seed"]].copy()
        seeds["SeedNum"] = self.numeric_seed(seeds["Seed"])
        merged = matchups.merge(
            seeds[["TeamID", "SeedNum"]].rename(columns={"TeamID": "TeamA", "SeedNum": "SeedA"}),
            on="TeamA", how="left",
        ).merge(
            seeds[["TeamID", "SeedNum"]].rename(columns={"TeamID": "TeamB", "SeedNum": "SeedB"}),
            on="TeamB", how="left",
        )
        probability = np.full(len(merged), 0.5)
        available = merged["SeedA"].notna() & merged["SeedB"].notna()
        row = np.arange(int(available.sum()))
        matrix = sparse.coo_matrix(
            (
                np.r_[np.ones(len(row)), -np.ones(len(row))],
                (
                    np.r_[row, row],
                    np.r_[
                        merged.loc[available, "SeedA"].astype(int).to_numpy() - 1,
                        merged.loc[available, "SeedB"].astype(int).to_numpy() - 1,
                    ],
                ),
            ),
            shape=(len(row), 16),
        ).tocsr()
        probability[available.to_numpy()] = model.predict_proba(matrix)[:, 1]
        return probability

    def prepare_seed_prior(self):
        """Prepare historical men's seed matchups for the seed-strength component."""

        self.men_seed_games = self.seed_game_frame("M")

    def no_recency_columns(self, division: str) -> list[str]:
        """Use full-season adjusted margin instead of recent form to reduce short-term noise."""
        available = self.advanced_design[division]["forward"].columns
        result: list[str] = []
        for column in self.advanced_design[division]["lean_columns"]:
            replacement = column.replace("AdjMarginRecent", "AdjMargin")
            if replacement in available and replacement not in result:
                result.append(replacement)
        return result

    def make_quality_model(self) -> Pipeline:
        """Fit a compact logistic expert using seeds, adjusted strength, and schedule context."""
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=self.MEN_QUALITY_C,
                        max_iter=4000,
                        solver="liblinear",
                        random_state=self.RANDOM_STATE,
                    ),
                ),
            ]
        )

    def fit_two_component_weight(
        self,
        predictions: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray,
        floor: float = 0.20,
    ) -> np.ndarray:
        """Minimize Brier loss while keeping both prediction components in the blend."""
        predictions = np.asarray(predictions, dtype=float)
        target = np.asarray(target, dtype=float)
        sample_weight = np.asarray(sample_weight, dtype=float)
        delta = predictions[:, 0] - predictions[:, 1]
        base = predictions[:, 1]
        denominator = np.sum(sample_weight * delta * delta)
        if denominator <= 1e-12:
            first_weight = 0.5
        else:
            first_weight = np.sum(sample_weight * delta * (target - base)) / denominator
        first_weight = float(np.clip(first_weight, floor, 1.0 - floor))
        return np.array([first_weight, 1.0 - first_weight], dtype=float)

    def apply_temperature(self, probability: np.ndarray, temperature: float) -> np.ndarray:
        """Adjust prediction confidence without changing which team is favoured."""
        probability = np.clip(np.asarray(probability, dtype=float), 0.001, 0.999)
        return expit(logit(probability) / float(temperature))

    def fit_brier_temperature(
        self,
        probability: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray,
        bounds: tuple[float, float] = (0.75, 1.25),
    ) -> float:
        """Choose a confidence adjustment using only prior-season out-of-fold predictions."""
        probability = np.clip(np.asarray(probability, dtype=float), 0.001, 0.999)
        target = np.asarray(target, dtype=float)
        sample_weight = np.asarray(sample_weight, dtype=float)

        def objective(temperature: float) -> float:
            """Minimize historical probability error with the specified regularization."""
            calibrated = self.apply_temperature(probability, temperature)
            return float(
                np.average((target - calibrated) ** 2, weights=sample_weight)
                + self.WOMEN_TEMPERATURE_PENALTY * np.log(temperature) ** 2
            )

        result = minimize_scalar(
            objective,
            bounds=bounds,
            method="bounded",
            options={"xatol": 1e-7},
        )
        return float(result.x)

    def fit_women_meta(
        self,
        women_oof: pd.DataFrame,
        target_season: int,
    ) -> tuple[np.ndarray, float, list[int], float]:
        """Learn the women's blend and confidence adjustment from earlier tournament seasons."""
        training = women_oof[women_oof["Season"] < target_season].copy()
        eligible_seasons = sorted(int(s) for s in training["Season"].unique())
        selected_seasons = eligible_seasons[-self.WOMEN_META_WINDOW:]
        training = training[training["Season"].isin(selected_seasons)].copy()
        if training.empty:
            raise ValueError(f"No prior women's OOF predictions for {target_season}.")
        sample_weight = np.exp(
            -np.log(2)
            * (target_season - training["Season"].to_numpy(float))
            / self.WOMEN_META_HALF_LIFE
        )
        component_columns = ["BaselineProbability", "LeanProbability"]
        weights = self.fit_two_component_weight(
            training[component_columns].to_numpy(float),
            training["Target"].to_numpy(float),
            sample_weight,
        )
        raw_training_probability = training[component_columns].to_numpy(float) @ weights
        temperature = self.fit_brier_temperature(
            raw_training_probability,
            training["Target"].to_numpy(float),
            sample_weight,
        )
        training_brier = brier_score_loss(
            training["Target"],
            self.apply_temperature(raw_training_probability, temperature),
            sample_weight=sample_weight,
        )
        return weights, temperature, selected_seasons, float(training_brier)

    def configure_component_models(self):
        """Choose compact feature sets for the independent strength components."""

        self.MEN_QUALITY_COLUMNS_REQUESTED = [
            "SeedNumDiff", "SeedNumSqrtDiff", "SeedNumSquareDiff",
            "AdjMarginDiff", "BTStrengthDiff", "EloCarryDiff", "AdjNetEffDiff",
            "AdjMarginSqrtDiff", "AdjMarginSquareDiff",
            "BTStrengthSqrtDiff", "BTStrengthSquareDiff",
            "EloCarrySqrtDiff", "EloCarrySquareDiff",
            "AdjNetEffSqrtDiff", "AdjNetEffSquareDiff",
            "MasseyMedianDiff", "TopRankMedianDiff",
            "MasseyMedianSqrtDiff", "MasseyMedianSquareDiff",
            "TopRankMedianSqrtDiff", "TopRankMedianSquareDiff",
            "AvgOppAdjMarginDiff", "TopGamesDiff", "TopWinPctDiff", "TopAvgMarginDiff",
        ]

        self.MEN_QUALITY_COLUMNS = [
            column
            for column in self.MEN_QUALITY_COLUMNS_REQUESTED
            if column in self.advanced_design["M"]["forward"].columns
        ]

        self.NO_RECENCY_COLUMNS = {division: self.no_recency_columns(division) for division in ("M", "W")}

        print(f"Men's quality-model columns: {len(self.MEN_QUALITY_COLUMNS)}")

        print(f"Men's no-recency lean columns: {len(self.NO_RECENCY_COLUMNS['M'])}")

        print(f"Women's no-recency lean columns: {len(self.NO_RECENCY_COLUMNS['W'])}")

    def validate_component_models(self):
        """Train on earlier seasons and predict each held-out tournament season."""

        self.status("Generating season-safe OOF component predictions")

        self.all_canonical = pd.concat(
            [self.canonical_tournament_rows("M"), self.canonical_tournament_rows("W")],
            ignore_index=True,
        )

        self.OOF_SEASONS = [
            int(season)
            for season in sorted(self.all_canonical["Season"].unique())
            if self.OOF_START <= int(season) <= 2025 and int(season) != 2020
        ]

        self.oof_rows: list[pd.DataFrame] = []

        for self.season in self.OOF_SEASONS:
            self.validation = self.all_canonical[self.all_canonical["Season"] == self.season].copy().reset_index(drop=True)
            if self.validation.empty:
                continue
            self.status(f"OOF season {self.season}: {len(self.validation)} tournament games")

            # Train a shared baseline on historical men's and women's games.
            self.baseline_train_mask = self.baseline_training_matchups["Season"].to_numpy() < self.season
            self.pooled_baseline_model = self.make_baseline_model()
            self.pooled_baseline_model.fit(
                self.baseline_X.loc[self.baseline_train_mask, self.BASELINE_LINEAR_COLUMNS],
                self.baseline_y[self.baseline_train_mask],
            )
            self.baseline_forward = self.make_baseline_matchup_features(self.validation)[self.BASELINE_LINEAR_COLUMNS]
            self.baseline_reverse = self.make_baseline_matchup_features(
                self.reverse_matchups(self.validation)
            )[self.BASELINE_LINEAR_COLUMNS]
            self.baseline_probability = self.symmetric_predict(
                self.pooled_baseline_model, self.baseline_forward, self.baseline_reverse
            )
            self.baseline_probability = self.apply_temperature(
                self.baseline_probability, self.BASELINE_TEMPERATURE
            )

            # Compare separate division models with the shared baseline.
            self.separate_baseline_probability = np.full(len(self.validation), 0.5, dtype=float)
            for self.division in ("M", "W"):
                self.division_positions = np.where(self.validation["Division"].eq(self.division).to_numpy())[0]
                if not len(self.division_positions):
                    continue
                self.division_train_mask = (
                    self.baseline_train_mask
                    & self.baseline_training_matchups["Division"].eq(self.division).to_numpy()
                )
                self.separate_model = self.make_baseline_model()
                self.separate_model.fit(
                    self.baseline_X.loc[self.division_train_mask, self.BASELINE_LINEAR_COLUMNS],
                    self.baseline_y[self.division_train_mask],
                )
                self.separate_raw = self.symmetric_predict(
                    self.separate_model,
                    self.baseline_forward.iloc[self.division_positions],
                    self.baseline_reverse.iloc[self.division_positions],
                )
                self.separate_baseline_probability[self.division_positions] = self.apply_temperature(
                    self.separate_raw, self.BASELINE_TEMPERATURE
                )

            self.lean_probability_all = np.full(len(self.validation), np.nan, dtype=float)
            self.no_recency_probability_all = np.full(len(self.validation), np.nan, dtype=float)
            self.tree_probability_all = np.full(len(self.validation), np.nan, dtype=float)
            self.seed_probability_all = np.full(len(self.validation), np.nan, dtype=float)
            self.quality_probability_all = np.full(len(self.validation), np.nan, dtype=float)

            for self.division in ("M", "W"):
                self.division_positions = np.where(self.validation["Division"].eq(self.division).to_numpy())[0]
                if not len(self.division_positions):
                    continue
                self.design = self.advanced_design[self.division]
                self.games = self.design["games"]
                self.forward = self.design["forward"]
                self.reverse = self.design["reverse"]
                self.train_indices = np.where(self.games["Season"].to_numpy() < self.season)[0]
                self.valid_indices = np.where(self.games["Season"].to_numpy() == self.season)[0]
                if len(self.valid_indices) != len(self.division_positions):
                    raise AssertionError(
                        f"Validation alignment failed for {self.division} {self.season}: "
                        f"{len(self.valid_indices)} != {len(self.division_positions)}"
                    )
                self.train_target = np.r_[
                    self.games.iloc[self.train_indices]["Target"].to_numpy(int),
                    1 - self.games.iloc[self.train_indices]["Target"].to_numpy(int),
                ]

                # Test a compact logistic model using adjusted team strength.
                self.lean_columns = self.design["lean_columns"]
                if self.division == "M":
                    self.original_weight = np.exp(
                        -np.log(2)
                        * (self.season - self.games.iloc[self.train_indices]["Season"].to_numpy(float))
                        / 15.0
                    )
                    self.lean_c = 0.20
                else:
                    self.original_weight = np.ones(len(self.train_indices), dtype=float)
                    self.lean_c = 0.03
                self.lean_model = self.make_lean_model(self.lean_c)
                self.lean_model.fit(
                    pd.concat(
                        [
                            self.forward.iloc[self.train_indices][self.lean_columns],
                            self.reverse.iloc[self.train_indices][self.lean_columns],
                        ],
                        ignore_index=True,
                    ),
                    self.train_target,
                    model__sample_weight=np.r_[self.original_weight, self.original_weight],
                )
                self.lean_probability = self.symmetric_predict(
                    self.lean_model,
                    self.forward.iloc[self.valid_indices][self.lean_columns],
                    self.reverse.iloc[self.valid_indices][self.lean_columns],
                )
                self.lean_probability_all[self.division_positions] = self.lean_probability

                # Use full-season form with equal weights across historical seasons.
                self.stable_columns = self.NO_RECENCY_COLUMNS[self.division]
                self.no_recency_model = self.make_lean_model(self.lean_c)
                self.no_recency_model.fit(
                    pd.concat(
                        [
                            self.forward.iloc[self.train_indices][self.stable_columns],
                            self.reverse.iloc[self.train_indices][self.stable_columns],
                        ],
                        ignore_index=True,
                    ),
                    self.train_target,
                )
                self.no_recency_probability = self.symmetric_predict(
                    self.no_recency_model,
                    self.forward.iloc[self.valid_indices][self.stable_columns],
                    self.reverse.iloc[self.valid_indices][self.stable_columns],
                )
                self.no_recency_probability_all[self.division_positions] = self.no_recency_probability

                if self.division == "M":
                    # Add a shallow tree model to capture nonlinear matchup effects.
                    self.tree_weight = np.exp(
                        -np.log(2)
                        * (self.season - self.games.iloc[self.train_indices]["Season"].to_numpy(float))
                        / 12.0
                    )
                    self.tree_model = self.make_lightgbm()
                    self.tree_model.fit(
                        pd.concat(
                            [self.forward.iloc[self.train_indices], self.reverse.iloc[self.train_indices]],
                            ignore_index=True,
                        ),
                        self.train_target,
                        sample_weight=np.r_[self.tree_weight, self.tree_weight],
                    )
                    self.tree_probability_all[self.division_positions] = self.symmetric_predict(
                        self.tree_model,
                        self.forward.iloc[self.valid_indices],
                        self.reverse.iloc[self.valid_indices],
                    )

                    # Learn seed strength only from tournaments before the held-out season.
                    self.seed_model = self.fit_seed_bt(
                        self.men_seed_games[self.men_seed_games["Season"] < self.season],
                        self.season,
                    )
                    self.seed_probability_all[self.division_positions] = self.predict_seed_bt(
                        self.seed_model,
                        self.games.iloc[self.valid_indices][["Season", "Division", "TeamA", "TeamB"]],
                        "M",
                        self.season,
                    )

                    # Combine seeds, adjusted strength, rankings, and schedule quality.
                    
                    self.quality_model = self.make_quality_model()
                    self.quality_model.fit(
                        pd.concat(
                            [
                                self.forward.iloc[self.train_indices][self.MEN_QUALITY_COLUMNS],
                                self.reverse.iloc[self.train_indices][self.MEN_QUALITY_COLUMNS],
                            ],
                            ignore_index=True,
                        ),
                        self.train_target,
                    )
                    self.quality_probability_all[self.division_positions] = self.symmetric_predict(
                        self.quality_model,
                        self.forward.iloc[self.valid_indices][self.MEN_QUALITY_COLUMNS],
                        self.reverse.iloc[self.valid_indices][self.MEN_QUALITY_COLUMNS],
                    )

            self.legacy_probability = self.baseline_probability.copy()
            self.men_positions = np.where(self.validation["Division"].eq("M").to_numpy())[0]
            self.women_positions = np.where(self.validation["Division"].eq("W").to_numpy())[0]
            self.legacy_probability[self.men_positions] = (
                0.50 * self.baseline_probability[self.men_positions]
                + 0.20 * self.lean_probability_all[self.men_positions]
                + 0.10 * self.tree_probability_all[self.men_positions]
                + 0.20 * self.seed_probability_all[self.men_positions]
            )
            self.women_raw_legacy = (
                0.50 * self.baseline_probability[self.women_positions]
                + 0.50 * self.lean_probability_all[self.women_positions]
            )
            self.legacy_probability[self.women_positions] = (
                0.5 + self.LEGACY_WOMEN_SHARPNESS * (self.women_raw_legacy - 0.5)
            )

            self.fold = self.validation[["Season", "Division", "TeamA", "TeamB", "Target"]].copy()
            self.fold["BaselineProbability"] = np.clip(self.baseline_probability, 0.001, 0.999)
            self.fold["SeparateBaselineProbability"] = np.clip(
                self.separate_baseline_probability, 0.001, 0.999
            )
            self.fold["LeanProbability"] = np.clip(self.lean_probability_all, 0.001, 0.999)
            self.fold["NoRecentProbability"] = np.clip(
                self.no_recency_probability_all, 0.001, 0.999
            )
            self.fold["TreeProbability"] = self.tree_probability_all
            self.fold["SeedProbability"] = self.seed_probability_all
            self.fold["QualityProbability"] = self.quality_probability_all
            self.fold["LegacyImprovedProbability"] = np.clip(
                self.legacy_probability, 0.001, 0.999
            )
            self.oof_rows.append(self.fold)

        self.oof_components = pd.concat(self.oof_rows, ignore_index=True)

        self.status(f"Created {len(self.oof_components):,} OOF component rows")

        self.men_component_columns = [
            "BaselineProbability",
            "NoRecentProbability",
            "TreeProbability",
            "SeedProbability",
            "QualityProbability",
        ]

        self.men_mask = self.oof_components["Division"].eq("M")

        self.oof_components.loc[self.men_mask, "V3Probability"] = (
            self.oof_components.loc[self.men_mask, self.men_component_columns].mean(axis=1)
        )

        self.oof_components.loc[self.men_mask, "V3WithoutQualityProbability"] = (
            self.oof_components.loc[
                self.men_mask,
                [
                    "BaselineProbability",
                    "NoRecentProbability",
                    "TreeProbability",
                    "SeedProbability",
                ],
            ].mean(axis=1)
        )

        self.oof_components["WomenRawBlendProbability"] = np.nan

        self.women_meta_trace: list[dict[str, object]] = []

        self.women_oof = self.oof_components[self.oof_components["Division"].eq("W")].copy()

        for self.season in self.REPORT_SEASONS:
            self.valid_mask = (
                self.oof_components["Division"].eq("W")
                & self.oof_components["Season"].eq(self.season)
            )
            if not self.valid_mask.any():
                continue
            self.weights, self.temperature, self.training_seasons, self.training_brier = self.fit_women_meta(
                self.women_oof, self.season
            )
            self.raw_probability = (
                self.oof_components.loc[
                    self.valid_mask, ["BaselineProbability", "LeanProbability"]
                ].to_numpy(float)
                @ self.weights
            )
            self.calibrated_probability = self.apply_temperature(self.raw_probability, self.temperature)
            self.oof_components.loc[self.valid_mask, "WomenRawBlendProbability"] = self.raw_probability
            self.oof_components.loc[self.valid_mask, "V3Probability"] = self.calibrated_probability
            self.women_meta_trace.append(
                {
                    "ValidationSeason": self.season,
                    "TrainingSeasons": ", ".join(map(str, self.training_seasons)),
                    "BaselineWeight": self.weights[0],
                    "LeanWeight": self.weights[1],
                    "Temperature": self.temperature,
                    "PriorWeightedBrier": self.training_brier,
                    "FoldBrier": brier_score_loss(
                        self.oof_components.loc[self.valid_mask, "Target"],
                        self.calibrated_probability,
                    ),
                }
            )

        self.women_meta_trace = pd.DataFrame(self.women_meta_trace)

        self.oof_evaluation = self.oof_components[
            self.oof_components["Season"].isin(self.REPORT_SEASONS)
        ].copy()

        if self.oof_evaluation["V3Probability"].isna().any():
            raise AssertionError("A V3 OOF prediction is missing in the evaluation period.")

    def summarize_components(self):
        """Compare component Brier scores over broad and recent tournament periods."""

        self.status("Summarizing validation and ablations")

        self.summary_rows: list[dict[str, object]] = []

        for self.period, self.start_season in (("2015-2025", 2015), ("2021-2025", 2021)):
            self.period_frame = self.oof_evaluation[self.oof_evaluation["Season"] >= self.start_season]
            for self.division in ("M", "W", "Combined"):
                self.subset = self.period_frame
                if self.division != "Combined":
                    self.subset = self.subset[self.subset["Division"] == self.division]
                self.baseline_score = brier_score_loss(
                    self.subset["Target"], self.subset["BaselineProbability"]
                )
                self.legacy_score = brier_score_loss(
                    self.subset["Target"], self.subset["LegacyImprovedProbability"]
                )
                self.v3_score = brier_score_loss(self.subset["Target"], self.subset["V3Probability"])
                self.summary_rows.append(
                    {
                        "Period": self.period,
                        "Division": self.division,
                        "Games": len(self.subset),
                        "Baseline Brier": self.baseline_score,
                        "V2 Brier": self.legacy_score,
                        "V3 Brier": self.v3_score,
                        "V3 Gain vs V2": self.legacy_score - self.v3_score,
                    }
                )

        self.validation_summary = pd.DataFrame(self.summary_rows)

        self.ablation_rows: list[dict[str, object]] = []

        self.ablation_columns = {
            "M": {
                "Pooled baseline": "BaselineProbability",
                "Division-only baseline": "SeparateBaselineProbability",
                "Original lean": "LeanProbability",
                "No-recency lean": "NoRecentProbability",
                "Shallow tree": "TreeProbability",
                "Seed prior": "SeedProbability",
                "Compact quality model": "QualityProbability",
                "V2 ensemble": "LegacyImprovedProbability",
                "V3 without quality": "V3WithoutQualityProbability",
                "V3 final": "V3Probability",
            },
            "W": {
                "Pooled baseline": "BaselineProbability",
                "Division-only baseline": "SeparateBaselineProbability",
                "Original lean": "LeanProbability",
                "No-recency lean": "NoRecentProbability",
                "V2 ensemble": "LegacyImprovedProbability",
                "Rolling raw blend": "WomenRawBlendProbability",
                "V3 calibrated": "V3Probability",
            },
        }

        for self.period, self.start_season in (("2015-2025", 2015), ("2021-2025", 2021)):
            for self.division, self.candidates in self.ablation_columns.items():
                self.subset = self.oof_evaluation[
                    (self.oof_evaluation["Division"] == self.division)
                    & (self.oof_evaluation["Season"] >= self.start_season)
                ]
                for self.model_name, self.probability_column in self.candidates.items():
                    self.finite = np.isfinite(self.subset[self.probability_column].to_numpy(float))
                    self.ablation_rows.append(
                        {
                            "Period": self.period,
                            "Division": self.division,
                            "Model": self.model_name,
                            "Games": int(self.finite.sum()),
                            "Brier": brier_score_loss(
                                self.subset.loc[self.finite, "Target"],
                                self.subset.loc[self.finite, self.probability_column],
                            ),
                        }
                    )

        self.ablation_summary = pd.DataFrame(self.ablation_rows)

        self.season_rows: list[dict[str, object]] = []

        for (self.season, self.division), self.subset in self.oof_evaluation.groupby(["Season", "Division"]):
            self.season_rows.append(
                {
                    "Season": int(self.season),
                    "Division": self.division,
                    "Games": len(self.subset),
                    "V2 Brier": brier_score_loss(
                        self.subset["Target"], self.subset["LegacyImprovedProbability"]
                    ),
                    "V3 Brier": brier_score_loss(
                        self.subset["Target"], self.subset["V3Probability"]
                    ),
                }
            )

        self.season_summary = pd.DataFrame(self.season_rows)

        self.season_summary["V3 Gain vs V2"] = (
            self.season_summary["V2 Brier"] - self.season_summary["V3 Brier"]
        )

        print("Validation summary (lower Brier is better)")

        print(self.validation_summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

        print("\nComponent ablations")

        print(
            self.ablation_summary.sort_values(["Period", "Division", "Brier"]).to_string(
                index=False, float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nWomen's rolling meta-model trace")

        print(self.women_meta_trace.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

        self.validation_summary

    def make_baseline_model_with_c(self, C: float) -> Pipeline:
        """Set logistic-regression regularization for a division-specific baseline."""
        return Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    ),
                ),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=C,
                        max_iter=3000,
                        solver="liblinear",
                        random_state=self.RANDOM_STATE,
                    ),
                ),
            ]
        )

    def generate_division_baseline_oof(
        self,
        division: str,
        C: float,
        columns: list[str],
    ) -> np.ndarray:
        """Evaluate a separate baseline for each division using earlier seasons only."""
        all_predictions = np.full(
            len(self.all_canonical),
            np.nan,
            dtype=float,
        )
        for season in self.OOF_SEASONS:
            validation_mask = (
                self.all_canonical["Season"].eq(season)
                & self.all_canonical["Division"].eq(division)
            ).to_numpy()
            if not validation_mask.any():
                continue

            training_mask = (
                self.baseline_training_matchups["Season"].lt(season)
                & self.baseline_training_matchups["Division"].eq(
                    division
                )
            ).to_numpy()
            model = self.make_baseline_model_with_c(C)
            model.fit(
                self.baseline_X.loc[training_mask, columns],
                self.baseline_y[training_mask],
            )
            all_predictions[validation_mask] = (
                self.symmetric_predict(
                    model,
                    self.canonical_baseline_forward.loc[
                        validation_mask,
                        columns,
                    ],
                    self.canonical_baseline_reverse.loc[
                        validation_mask,
                        columns,
                    ],
                )
            )

        output = np.full(
            len(self.oof_components),
            np.nan,
            dtype=float,
        )
        positions = np.where(
            self.oof_components["Division"].eq(division).to_numpy()
        )[0]
        keyed = pd.DataFrame(
            {
                "Season": self.all_canonical["Season"],
                "Division": self.all_canonical["Division"],
                "TeamA": self.all_canonical["TeamA"],
                "TeamB": self.all_canonical["TeamB"],
                "Probability": all_predictions,
            }
        )
        aligned = self.oof_components.loc[
            positions,
            [
                "Season",
                "Division",
                "TeamA",
                "TeamB",
            ],
        ].merge(
            keyed,
            on=[
                "Season",
                "Division",
                "TeamA",
                "TeamB",
            ],
            how="left",
            validate="one_to_one",
        )
        output[positions] = aligned[
            "Probability"
        ].to_numpy(float)
        return output

    def generate_custom_logistic_oof(
        self,
        division: str,
        games: pd.DataFrame,
        forward: pd.DataFrame,
        reverse: pd.DataFrame,
        columns: list[str],
        C: float,
    ) -> np.ndarray:
        """Evaluate a chosen logistic feature set without training on its held-out season."""
        game_predictions = np.full(
            len(games),
            np.nan,
            dtype=float,
        )
        for season in self.OOF_SEASONS:
            training_indices = np.where(
                games["Season"].to_numpy() < season
            )[0]
            validation_indices = np.where(
                games["Season"].to_numpy() == season
            )[0]
            if len(validation_indices) == 0:
                continue

            target = np.r_[
                games.iloc[training_indices][
                    "Target"
                ].to_numpy(int),
                1
                - games.iloc[training_indices][
                    "Target"
                ].to_numpy(int),
            ]
            model = self.make_lean_model(C)
            model.fit(
                pd.concat(
                    [
                        forward.iloc[training_indices][
                            columns
                        ],
                        reverse.iloc[training_indices][
                            columns
                        ],
                    ],
                    ignore_index=True,
                ),
                target,
            )
            game_predictions[validation_indices] = (
                self.symmetric_predict(
                    model,
                    forward.iloc[validation_indices][
                        columns
                    ],
                    reverse.iloc[validation_indices][
                        columns
                    ],
                )
            )

        output = np.full(
            len(self.oof_components),
            np.nan,
            dtype=float,
        )
        positions = np.where(
            self.oof_components["Division"].eq(division).to_numpy()
        )[0]
        keyed = pd.DataFrame(
            {
                "Season": games["Season"],
                "TeamA": games["TeamA"],
                "TeamB": games["TeamB"],
                "Probability": game_predictions,
            }
        )
        aligned = self.oof_components.loc[
            positions,
            ["Season", "TeamA", "TeamB"],
        ].merge(
            keyed,
            on=["Season", "TeamA", "TeamB"],
            how="left",
            validate="one_to_one",
        )
        output[positions] = aligned[
            "Probability"
        ].to_numpy(float)
        return output

    def attach_seed_information(
        self,
        frame: pd.DataFrame,
        division: str,
    ) -> pd.DataFrame:
        """Add seed differences for comparing favourites, underdogs, and close matchups."""
        seeds = self.raw[division]["seeds"][
            ["Season", "TeamID", "Seed"]
        ].copy()
        seeds["SeedNum"] = self.numeric_seed(seeds["Seed"])
        output = frame.merge(
            seeds[
                ["Season", "TeamID", "SeedNum"]
            ].rename(
                columns={
                    "TeamID": "TeamA",
                    "SeedNum": "SeedA",
                }
            ),
            on=["Season", "TeamA"],
            how="left",
        ).merge(
            seeds[
                ["Season", "TeamID", "SeedNum"]
            ].rename(
                columns={
                    "TeamID": "TeamB",
                    "SeedNum": "SeedB",
                }
            ),
            on=["Season", "TeamB"],
            how="left",
        )
        output["SeedGap"] = (
            output["SeedA"] - output["SeedB"]
        ).abs()
        return output

    def weighted_brier(
        self,
        target: np.ndarray | pd.Series,
        probability: np.ndarray | pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> float:
        """Measure squared probability error with the selected game or season weights."""
        target = np.asarray(target, dtype=float)
        probability = np.asarray(
            probability,
            dtype=float,
        )
        if sample_weight is None:
            return float(
                np.mean((target - probability) ** 2)
            )
        return float(
            np.average(
                (target - probability) ** 2,
                weights=np.asarray(
                    sample_weight,
                    dtype=float,
                ),
            )
        )

    def rolling_candidate_blend(
        self,
        frame: pd.DataFrame,
        base_probability: np.ndarray,
        candidate_probability: np.ndarray,
        evaluation_seasons: list[int],
        *,
        window: int = 8,
        half_life: float = 2.0,
        prior_weight: float = 0.20,
        ridge: float = 0.0,
        bounds: tuple[float, float] = (
            0.05,
            0.40,
        ),
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Fit the extra expert's contribution using predictions from earlier seasons."""
        base_probability = np.asarray(
            base_probability,
            dtype=float,
        )
        candidate_probability = np.asarray(
            candidate_probability,
            dtype=float,
        )
        output = np.full(
            len(frame),
            np.nan,
            dtype=float,
        )
        trace_rows: list[dict[str, object]] = []

        for season in evaluation_seasons:
            validation_mask = frame[
                "Season"
            ].eq(season).to_numpy()
            training_mask = frame[
                "Season"
            ].lt(season).to_numpy()
            eligible = sorted(
                int(value)
                for value in frame.loc[
                    training_mask,
                    "Season",
                ].unique()
            )[-window:]
            training_mask &= frame[
                "Season"
            ].isin(eligible).to_numpy()

            target = frame.loc[
                training_mask,
                "Target",
            ].to_numpy(float)
            base = base_probability[training_mask]
            delta = (
                candidate_probability[training_mask]
                - base
            )
            sample_weight = np.exp(
                -np.log(2)
                * (
                    season
                    - frame.loc[
                        training_mask,
                        "Season",
                    ].to_numpy(float)
                )
                / half_life
            )
            sample_weight /= sample_weight.sum()

            numerator = (
                np.sum(
                    sample_weight
                    * delta
                    * (target - base)
                )
                + ridge * prior_weight
            )
            denominator = (
                np.sum(
                    sample_weight
                    * delta
                    * delta
                )
                + ridge
            )
            weight = (
                prior_weight
                if denominator <= 1e-12
                else numerator / denominator
            )
            weight = float(
                np.clip(weight, *bounds)
            )
            validation_probability = (
                base_probability[validation_mask]
                + weight
                * (
                    candidate_probability[
                        validation_mask
                    ]
                    - base_probability[
                        validation_mask
                    ]
                )
            )
            output[validation_mask] = np.clip(
                validation_probability,
                0.001,
                0.999,
            )
            trace_rows.append(
                {
                    "ValidationSeason": int(
                        season
                    ),
                    "TrainingSeasons": ", ".join(
                        map(str, eligible)
                    ),
                    "CandidateWeight": weight,
                    "FoldBrier": self.weighted_brier(
                        frame.loc[
                            validation_mask,
                            "Target",
                        ],
                        validation_probability,
                    ),
                }
            )

        return output, pd.DataFrame(trace_rows)

    def rolling_women_meta_v4(
        self,
        frame: pd.DataFrame,
        component_columns: list[str],
        evaluation_seasons: list[int],
        *,
        window: int = 4,
        half_life: float = 1.5,
        floor: float = 0.15,
        temperature_bounds: tuple[
            float,
            float,
        ] = (0.80, 1.30),
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Learn the women's blend and temperature separately for each future-season test."""
        output = np.full(
            len(frame),
            np.nan,
            dtype=float,
        )
        trace_rows: list[dict[str, object]] = []

        for season in evaluation_seasons:
            validation_mask = frame[
                "Season"
            ].eq(season).to_numpy()
            training = frame.loc[
                frame["Season"] < season
            ].copy()
            eligible = sorted(
                int(value)
                for value in training[
                    "Season"
                ].unique()
            )[-window:]
            training = training.loc[
                training["Season"].isin(eligible)
            ].copy()

            sample_weight = np.exp(
                -np.log(2)
                * (
                    season
                    - training[
                        "Season"
                    ].to_numpy(float)
                )
                / half_life
            )
            weights = self.fit_two_component_weight(
                training[
                    component_columns
                ].to_numpy(float),
                training[
                    "Target"
                ].to_numpy(float),
                sample_weight,
                floor=floor,
            )
            training_raw = (
                training[
                    component_columns
                ].to_numpy(float)
                @ weights
            )
            temperature = self.fit_brier_temperature(
                training_raw,
                training[
                    "Target"
                ].to_numpy(float),
                sample_weight,
                bounds=temperature_bounds,
            )
            validation_raw = (
                frame.loc[
                    validation_mask,
                    component_columns,
                ].to_numpy(float)
                @ weights
            )
            validation_probability = self.apply_temperature(
                validation_raw,
                temperature,
            )
            output[validation_mask] = (
                validation_probability
            )
            trace_rows.append(
                {
                    "ValidationSeason": int(
                        season
                    ),
                    "TrainingSeasons": ", ".join(
                        map(str, eligible)
                    ),
                    "RawBaselineWeight": float(
                        weights[0]
                    ),
                    "LeanWeight": float(
                        weights[1]
                    ),
                    "Temperature": float(
                        temperature
                    ),
                    "FoldBrier": self.weighted_brier(
                        frame.loc[
                            validation_mask,
                            "Target",
                        ],
                        validation_probability,
                    ),
                }
            )

        return output, pd.DataFrame(trace_rows)

    def fit_final_candidate_weight(
        self,
        frame: pd.DataFrame,
        base_probability: np.ndarray,
        candidate_probability: np.ndarray,
        target_season: int,
        *,
        window: int = 8,
        half_life: float = 2.0,
        prior_weight: float = 0.20,
        ridge: float = 0.0,
        bounds: tuple[float, float] = (
            0.05,
            0.40,
        ),
    ) -> tuple[float, list[int], float]:
        """Choose the final context-expert contribution from eligible historical predictions."""
        eligible = sorted(
            int(value)
            for value in frame.loc[
                frame["Season"] < target_season,
                "Season",
            ].unique()
        )[-window:]
        training_mask = frame[
            "Season"
        ].isin(eligible).to_numpy()
        target = frame.loc[
            training_mask,
            "Target",
        ].to_numpy(float)
        base = np.asarray(
            base_probability,
            dtype=float,
        )[training_mask]
        candidate = np.asarray(
            candidate_probability,
            dtype=float,
        )[training_mask]
        delta = candidate - base
        sample_weight = np.exp(
            -np.log(2)
            * (
                target_season
                - frame.loc[
                    training_mask,
                    "Season",
                ].to_numpy(float)
            )
            / half_life
        )
        sample_weight /= sample_weight.sum()
        numerator = (
            np.sum(
                sample_weight
                * delta
                * (target - base)
            )
            + ridge * prior_weight
        )
        denominator = (
            np.sum(
                sample_weight
                * delta
                * delta
            )
            + ridge
        )
        weight = (
            prior_weight
            if denominator <= 1e-12
            else numerator / denominator
        )
        weight = float(
            np.clip(weight, *bounds)
        )
        training_probability = (
            base + weight * delta
        )
        return (
            weight,
            eligible,
            self.weighted_brier(
                target,
                training_probability,
                sample_weight,
            ),
        )

    def fit_final_women_meta_v4(
        self,
        frame: pd.DataFrame,
        component_columns: list[str],
        target_season: int,
        *,
        window: int = 4,
        half_life: float = 1.5,
        floor: float = 0.15,
        temperature_bounds: tuple[
            float,
            float,
        ] = (0.80, 1.30),
    ) -> tuple[
        np.ndarray,
        float,
        list[int],
        float,
    ]:
        """Choose the final women's blend and temperature from prior tournament predictions."""
        eligible = sorted(
            int(value)
            for value in frame.loc[
                frame["Season"] < target_season,
                "Season",
            ].unique()
        )[-window:]
        training = frame.loc[
            frame["Season"].isin(eligible)
        ].copy()
        sample_weight = np.exp(
            -np.log(2)
            * (
                target_season
                - training[
                    "Season"
                ].to_numpy(float)
            )
            / half_life
        )
        weights = self.fit_two_component_weight(
            training[
                component_columns
            ].to_numpy(float),
            training[
                "Target"
            ].to_numpy(float),
            sample_weight,
            floor=floor,
        )
        raw_probability = (
            training[
                component_columns
            ].to_numpy(float)
            @ weights
        )
        temperature = self.fit_brier_temperature(
            raw_probability,
            training[
                "Target"
            ].to_numpy(float),
            sample_weight,
            bounds=temperature_bounds,
        )
        calibrated = self.apply_temperature(
            raw_probability,
            temperature,
        )
        return (
            weights,
            float(temperature),
            eligible,
            self.weighted_brier(
                training["Target"],
                calibrated,
                sample_weight,
            ),
        )

    def validate_team_strength(self):
        """Evaluate the context expert against the strength ensemble on later seasons."""

        self.canonical_baseline_forward = self.make_baseline_matchup_features(
            self.all_canonical
        )

        self.canonical_baseline_reverse = self.make_baseline_matchup_features(
            self.reverse_matchups(self.all_canonical)
        )

        self.status("Generating V4 season-safe OOF predictions")

        self.oof_components[
            "WomenRawBaselineProbability"
        ] = self.generate_division_baseline_oof(
            "W",
            C=0.70,
            columns=self.BASELINE_LINEAR_COLUMNS,
        )

        self.oof_components[
            "ConferenceQualityProbability"
        ] = self.generate_custom_logistic_oof(
            "M",
            self.men_games,
            self.men_forward_v4,
            self.men_reverse_v4,
            self.MEN_V4_QUALITY_COLUMNS,
            C=10.0,
        )

        self.men_oof_v4 = self.attach_seed_information(
            self.oof_components.loc[
                self.oof_components["Division"].eq("M")
            ].copy(),
            "M",
        )

        self.MEN_BASE_COMPONENTS = [
            "BaselineProbability",
            "NoRecentProbability",
            "TreeProbability",
            "SeedProbability",
        ]

        self.men_oof_v4[
            "BaseFourProbability"
        ] = self.men_oof_v4[self.MEN_BASE_COMPONENTS].mean(
            axis=1
        )

        (
            self.men_v4_oof_probability,
            self.men_v4_meta_trace,
        ) = self.rolling_candidate_blend(
            self.men_oof_v4,
            self.men_oof_v4[
                "BaseFourProbability"
            ].to_numpy(float),
            self.men_oof_v4[
                "ConferenceQualityProbability"
            ].to_numpy(float),
            self.REPORT_SEASONS,
            window=8,
            half_life=2.0,
            prior_weight=0.20,
            ridge=0.0,
            bounds=(0.05, 0.40),
        )

        self.men_oof_v4[
            "V4Probability"
        ] = self.men_v4_oof_probability

        self.women_oof_v4 = self.attach_seed_information(
            self.oof_components.loc[
                self.oof_components["Division"].eq("W")
            ].copy(),
            "W",
        )

        self.WOMEN_V4_COMPONENTS = [
            "WomenRawBaselineProbability",
            "LeanProbability",
        ]

        (
            self.women_v4_oof_probability,
            self.women_v4_meta_trace,
        ) = self.rolling_women_meta_v4(
            self.women_oof_v4,
            self.WOMEN_V4_COMPONENTS,
            self.REPORT_SEASONS,
            window=4,
            half_life=1.5,
            floor=0.15,
            temperature_bounds=(0.80, 1.30),
        )

        self.women_oof_v4[
            "V4Probability"
        ] = self.women_v4_oof_probability

        print("Men's V4 rolling meta trace")

        print(
            self.men_v4_meta_trace.to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

        print("\nWomen's V4 rolling meta trace")

        print(
            self.women_v4_meta_trace.to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    def summarize_team_strength(self):
        """Compare ensemble and individual-expert Brier scores before the final fit."""

        self.status("Summarizing V4 validation and ablations")

        self.v4_oof_evaluation = pd.concat(
            [
                self.men_oof_v4.loc[
                    self.men_oof_v4["Season"].isin(
                        self.REPORT_SEASONS
                    ),
                    [
                        "Season",
                        "Division",
                        "TeamA",
                        "TeamB",
                        "Target",
                        "V3Probability",
                        "V4Probability",
                        "BaseFourProbability",
                        "ConferenceQualityProbability",
                    ],
                ],
                self.women_oof_v4.loc[
                    self.women_oof_v4["Season"].isin(
                        self.REPORT_SEASONS
                    ),
                    [
                        "Season",
                        "Division",
                        "TeamA",
                        "TeamB",
                        "Target",
                        "V3Probability",
                        "V4Probability",
                        "WomenRawBaselineProbability",
                        "LeanProbability",
                    ],
                ],
            ],
            ignore_index=True,
            sort=False,
        )

        if self.v4_oof_evaluation[
            "V4Probability"
        ].isna().any():
            raise AssertionError(
                "A selected V4 OOF prediction is missing."
            )

        self.validation_rows: list[
            dict[str, object]
        ] = []

        for self.period, self.start_season in (
            ("2015-2025", 2015),
            ("2021-2025", 2021),
        ):
            self.period_frame = self.v4_oof_evaluation.loc[
                self.v4_oof_evaluation[
                    "Season"
                ] >= self.start_season
            ]
            for self.division in ("M", "W", "Combined"):
                self.subset = self.period_frame
                if self.division != "Combined":
                    self.subset = self.subset.loc[
                        self.subset["Division"].eq(self.division)
                    ]
                self.v3_score = self.weighted_brier(
                    self.subset["Target"],
                    self.subset["V3Probability"],
                )
                self.v4_score = self.weighted_brier(
                    self.subset["Target"],
                    self.subset["V4Probability"],
                )
                self.validation_rows.append(
                    {
                        "Period": self.period,
                        "Division": self.division,
                        "Games": len(self.subset),
                        "V3 Brier": self.v3_score,
                        "V4 Brier": self.v4_score,
                        "V4 Gain vs V3": (
                            self.v3_score - self.v4_score
                        ),
                        "Relative Brier Reduction": (
                            (self.v3_score - self.v4_score)
                            / self.v3_score
                        ),
                    }
                )

        self.v4_validation_summary = pd.DataFrame(
            self.validation_rows
        )

        self.ablation_rows: list[
            dict[str, object]
        ] = []

        self.ablation_candidates = {
            "M": {
                "V3 final": "V3Probability",
                "Four-model stable base": (
                    "BaseFourProbability"
                ),
                "Conference/consensus expert": (
                    "ConferenceQualityProbability"
                ),
                "V4 rolling residual blend": (
                    "V4Probability"
                ),
            },
            "W": {
                "V3 final": "V3Probability",
                "Women-only raw baseline": (
                    "WomenRawBaselineProbability"
                ),
                "Women lean model": (
                    "LeanProbability"
                ),
                "V4 rolling calibrated blend": (
                    "V4Probability"
                ),
            },
        }

        for self.period, self.start_season in (
            ("2015-2025", 2015),
            ("2021-2025", 2021),
        ):
            for self.division, self.candidates in (
                self.ablation_candidates.items()
            ):
                self.subset = self.v4_oof_evaluation.loc[
                    self.v4_oof_evaluation[
                        "Division"
                    ].eq(self.division)
                    & (
                        self.v4_oof_evaluation[
                            "Season"
                        ] >= self.start_season
                    )
                ]
                for self.model_name, self.column in (
                    self.candidates.items()
                ):
                    self.finite = np.isfinite(
                        self.subset[self.column].to_numpy(float)
                    )
                    self.ablation_rows.append(
                        {
                            "Period": self.period,
                            "Division": self.division,
                            "Model": self.model_name,
                            "Games": int(self.finite.sum()),
                            "Brier": self.weighted_brier(
                                self.subset.loc[
                                    self.finite,
                                    "Target",
                                ],
                                self.subset.loc[
                                    self.finite,
                                    self.column,
                                ],
                            ),
                        }
                    )

        self.v4_ablation_summary = pd.DataFrame(
            self.ablation_rows
        )

        self.season_rows: list[
            dict[str, object]
        ] = []

        for (
            self.season,
            self.division,
        ), self.subset in self.v4_oof_evaluation.groupby(
            ["Season", "Division"]
        ):
            self.season_rows.append(
                {
                    "Season": int(self.season),
                    "Division": self.division,
                    "Games": len(self.subset),
                    "V3 Brier": self.weighted_brier(
                        self.subset["Target"],
                        self.subset["V3Probability"],
                    ),
                    "V4 Brier": self.weighted_brier(
                        self.subset["Target"],
                        self.subset["V4Probability"],
                    ),
                }
            )

        self.v4_season_summary = pd.DataFrame(
            self.season_rows
        )

        self.v4_season_summary[
            "V4 Gain vs V3"
        ] = (
            self.v4_season_summary["V3 Brier"]
            - self.v4_season_summary["V4 Brier"]
        )

        print(
            "V4 validation summary "
            "(lower Brier is better)"
        )

        print(
            self.v4_validation_summary.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

        print("\nV4 component ablations")

        print(
            self.v4_ablation_summary.sort_values(
                ["Period", "Division", "Brier"]
            ).to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

        self.v4_validation_summary

    def symmetric_predict_in_chunks(
        self,
        model,
        forward: pd.DataFrame,
        reverse: pd.DataFrame,
        chunk_size: int = 20_000,
    ) -> np.ndarray:
        """Predict all matchups in batches while preserving complementary probabilities."""
        output = np.empty(
            len(forward),
            dtype=float,
        )
        for start in range(
            0,
            len(forward),
            chunk_size,
        ):
            stop = min(
                start + chunk_size,
                len(forward),
            )
            forward_probability = (
                model.predict_proba(
                    forward.iloc[start:stop]
                )[:, 1]
            )
            reverse_probability = (
                model.predict_proba(
                    reverse.iloc[start:stop]
                )[:, 1]
            )
            output[start:stop] = 0.5 * (
                forward_probability
                + 1.0
                - reverse_probability
            )
        return output

    def fit_team_strength(self):
        """Train the final strength components and generate every required Stage 2 prediction."""

        self.status(
            "Fitting all-history V4 models and "
            "generating Stage 2 predictions"
        )

        (
            self.final_men_candidate_weight,
            self.final_men_meta_seasons,
            self.final_men_training_brier,
        ) = self.fit_final_candidate_weight(
            self.men_oof_v4,
            self.men_oof_v4[
                "BaseFourProbability"
            ].to_numpy(float),
            self.men_oof_v4[
                "ConferenceQualityProbability"
            ].to_numpy(float),
            self.PREDICTION_SEASON,
            window=8,
            half_life=2.0,
            prior_weight=0.20,
            ridge=0.0,
            bounds=(0.05, 0.40),
        )

        (
            self.final_women_weights,
            self.final_women_temperature,
            self.final_women_meta_seasons,
            self.final_women_training_brier,
        ) = self.fit_final_women_meta_v4(
            self.women_oof_v4,
            self.WOMEN_V4_COMPONENTS,
            self.PREDICTION_SEASON,
            window=4,
            half_life=1.5,
            floor=0.15,
            temperature_bounds=(0.80, 1.30),
        )

        self.final_pooled_baseline_model = (
            self.make_baseline_model()
        )

        self.final_pooled_baseline_model.fit(
            self.baseline_X[self.BASELINE_LINEAR_COLUMNS],
            self.baseline_y,
        )

        self.submission_baseline_forward = (
            self.make_baseline_matchup_features(
                self.submission_matchups
            )[self.BASELINE_LINEAR_COLUMNS]
        )

        self.submission_baseline_reverse = (
            self.make_baseline_matchup_features(
                self.reverse_matchups(
                    self.submission_matchups
                )
            )[self.BASELINE_LINEAR_COLUMNS]
        )

        self.pooled_baseline_submission_probability = (
            self.apply_temperature(
                self.symmetric_predict_in_chunks(
                    self.final_pooled_baseline_model,
                    self.submission_baseline_forward,
                    self.submission_baseline_reverse,
                ),
                self.BASELINE_TEMPERATURE,
            )
        )

        self.men_submission_mask = self.submission_matchups[
            "Division"
        ].eq("M").to_numpy()

        self.men_submission_positions = np.where(
            self.men_submission_mask
        )[0]

        self.men_submission_matchups = (
            self.submission_matchups.loc[
                self.men_submission_mask
            ].copy().reset_index(drop=True)
        )

        self.men_submission_forward_v4 = (
            self.make_advanced_matchup_features(
                self.men_submission_matchups,
                self.men_team_context,
                self.men_team_columns_v4,
            )
        )

        self.men_submission_reverse_v4 = (
            self.make_advanced_matchup_features(
                self.reverse_matchups(
                    self.men_submission_matchups
                ),
                self.men_team_context,
                self.men_team_columns_v4,
            )
        )

        self.men_design = self.advanced_design["M"]

        self.men_train_target = np.r_[
            self.men_design["games"][
                "Target"
            ].to_numpy(int),
            1
            - self.men_design["games"][
                "Target"
            ].to_numpy(int),
        ]

        # Use full-season strength rather than short-term form for this men's expert.
        self.men_no_recent_model = self.make_lean_model(
            0.20
        )

        self.men_no_recent_model.fit(
            pd.concat(
                [
                    self.men_design["forward"][
                        self.NO_RECENCY_COLUMNS["M"]
                    ],
                    self.men_design["reverse"][
                        self.NO_RECENCY_COLUMNS["M"]
                    ],
                ],
                ignore_index=True,
            ),
            self.men_train_target,
        )

        self.men_no_recent_submission_probability = (
            self.symmetric_predict_in_chunks(
                self.men_no_recent_model,
                self.men_submission_forward_v4[
                    self.NO_RECENCY_COLUMNS["M"]
                ],
                self.men_submission_reverse_v4[
                    self.NO_RECENCY_COLUMNS["M"]
                ],
            )
        )

        # Let boosted trees capture nonlinear interactions among team statistics.
        self.men_tree_model = self.make_lightgbm()

        self.men_tree_weights = np.exp(
            -np.log(2)
            * (
                self.PREDICTION_SEASON
                - self.men_design["games"][
                    "Season"
                ].to_numpy(float)
            )
            / 12.0
        )

        self.men_tree_model.fit(
            pd.concat(
                [
                    self.men_design["forward"],
                    self.men_design["reverse"],
                ],
                ignore_index=True,
            ),
            self.men_train_target,
            sample_weight=np.r_[
                self.men_tree_weights,
                self.men_tree_weights,
            ],
        )

        self.men_tree_columns = list(
            self.men_design["forward"].columns
        )

        self.men_tree_submission_probability = (
            self.symmetric_predict_in_chunks(
                self.men_tree_model,
                self.men_submission_forward_v4[
                    self.men_tree_columns
                ],
                self.men_submission_reverse_v4[
                    self.men_tree_columns
                ],
                chunk_size=10_000,
            )
        )

        self.final_men_seed_model = self.fit_seed_bt(
            self.men_seed_games,
            self.PREDICTION_SEASON,
        )

        self.men_seed_submission_probability = (
            self.predict_seed_bt(
                self.final_men_seed_model,
                self.men_submission_matchups,
                "M",
                self.PREDICTION_SEASON,
            )
        )

        self.men_conference_quality_model = (
            self.make_lean_model(10.0)
        )

        self.men_conference_quality_model.fit(
            pd.concat(
                [
                    self.men_forward_v4[
                        self.MEN_V4_QUALITY_COLUMNS
                    ],
                    self.men_reverse_v4[
                        self.MEN_V4_QUALITY_COLUMNS
                    ],
                ],
                ignore_index=True,
            ),
            self.men_train_target,
        )

        self.men_conference_quality_probability = (
            self.symmetric_predict_in_chunks(
                self.men_conference_quality_model,
                self.men_submission_forward_v4[
                    self.MEN_V4_QUALITY_COLUMNS
                ],
                self.men_submission_reverse_v4[
                    self.MEN_V4_QUALITY_COLUMNS
                ],
            )
        )

        self.men_base_four_probability = np.mean(
            np.column_stack(
                [
                    self.pooled_baseline_submission_probability[
                        self.men_submission_positions
                    ],
                    self.men_no_recent_submission_probability,
                    self.men_tree_submission_probability,
                    self.men_seed_submission_probability,
                ]
            ),
            axis=1,
        )

        self.men_final_probability = (
            self.men_base_four_probability
            + self.final_men_candidate_weight
            * (
                self.men_conference_quality_probability
                - self.men_base_four_probability
            )
        )

        self.men_final_probability = np.clip(
            self.men_final_probability,
            0.001,
            0.999,
        )

        self.women_submission_mask = (
            self.submission_matchups[
                "Division"
            ].eq("W").to_numpy()
        )

        self.women_submission_positions = np.where(
            self.women_submission_mask
        )[0]

        self.women_submission_matchups = (
            self.submission_matchups.loc[
                self.women_submission_mask
            ].copy().reset_index(drop=True)
        )

        self.women_training_mask = (
            self.baseline_training_matchups[
                "Division"
            ].eq("W").to_numpy()
        )

        self.final_women_baseline_model = (
            self.make_baseline_model_with_c(0.70)
        )

        self.final_women_baseline_model.fit(
            self.baseline_X.loc[
                self.women_training_mask,
                self.BASELINE_LINEAR_COLUMNS,
            ],
            self.baseline_y[self.women_training_mask],
        )

        self.women_raw_baseline_probability = (
            self.symmetric_predict_in_chunks(
                self.final_women_baseline_model,
                self.submission_baseline_forward.iloc[
                    self.women_submission_positions
                ],
                self.submission_baseline_reverse.iloc[
                    self.women_submission_positions
                ],
            )
        )

        self.women_design = self.advanced_design["W"]

        self.women_submission_forward = (
            self.make_advanced_matchup_features(
                self.women_submission_matchups,
                self.women_design["team_features"],
                self.women_design["team_columns"],
            )
        )

        self.women_submission_reverse = (
            self.make_advanced_matchup_features(
                self.reverse_matchups(
                    self.women_submission_matchups
                ),
                self.women_design["team_features"],
                self.women_design["team_columns"],
            )
        )

        self.women_train_target = np.r_[
            self.women_design["games"][
                "Target"
            ].to_numpy(int),
            1
            - self.women_design["games"][
                "Target"
            ].to_numpy(int),
        ]

        self.women_lean_model = self.make_lean_model(
            0.03
        )

        self.women_lean_model.fit(
            pd.concat(
                [
                    self.women_design["forward"][
                        self.women_design[
                            "lean_columns"
                        ]
                    ],
                    self.women_design["reverse"][
                        self.women_design[
                            "lean_columns"
                        ]
                    ],
                ],
                ignore_index=True,
            ),
            self.women_train_target,
        )

        self.women_lean_probability = (
            self.symmetric_predict_in_chunks(
                self.women_lean_model,
                self.women_submission_forward[
                    self.women_design["lean_columns"]
                ],
                self.women_submission_reverse[
                    self.women_design["lean_columns"]
                ],
            )
        )

        self.women_raw_blend_probability = (
            np.column_stack(
                [
                    self.women_raw_baseline_probability,
                    self.women_lean_probability,
                ]
            )
            @ self.final_women_weights
        )

        self.women_final_probability = np.clip(
            self.apply_temperature(
                self.women_raw_blend_probability,
                self.final_women_temperature,
            ),
            0.001,
            0.999,
        )

        self.final_probability = np.empty(
            len(self.submission_matchups),
            dtype=float,
        )

        self.final_probability[
            self.men_submission_positions
        ] = self.men_final_probability

        self.final_probability[
            self.women_submission_positions
        ] = self.women_final_probability

        self.final_probability = np.clip(
            self.final_probability,
            0.001,
            0.999,
        )

        self.submission = self.sample_submission.copy()

        self.submission[
            self.prediction_column
        ] = self.final_probability

        self.OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.OUTPUT_PATH = (
            self.OUTPUT_DIR
            / 'predictions/team_strength/stage2_predictions.csv'
        )

        self.OOF_PATH = (
            self.OUTPUT_DIR
            / 'predictions/team_strength/historical_oof.csv'
        )

        self.VALIDATION_PATH = (
            self.OUTPUT_DIR
            / 'validation/team_strength/validation.csv'
        )

        self.submission.to_csv(
            self.OUTPUT_PATH,
            index=False,
        )

        self.v4_oof_evaluation.to_csv(
            self.OOF_PATH,
            index=False,
        )

        self.v4_validation_summary.to_csv(
            self.VALIDATION_PATH,
            index=False,
        )

        assert len(self.submission) == len(
            self.sample_submission
        )

        assert self.submission[self.id_column].equals(
            self.sample_submission[self.id_column]
        )

        assert not self.submission[
            self.id_column
        ].duplicated().any()

        assert np.isfinite(
            self.submission[self.prediction_column]
        ).all()

        assert self.submission[
            self.prediction_column
        ].between(
            0.001,
            0.999,
        ).all()

        assert self.submission_matchups[
            "Season"
        ].nunique() == 1

        self.division_counts = self.submission_matchups[
            "Division"
        ].value_counts().to_dict()

        self.submission_diagnostics = pd.DataFrame(
            [
                {
                    "Rows": len(self.submission),
                    "Men rows": int(
                        self.division_counts.get(
                            "M",
                            0,
                        )
                    ),
                    "Women rows": int(
                        self.division_counts.get(
                            "W",
                            0,
                        )
                    ),
                    "Duplicate IDs": int(
                        self.submission[
                            self.id_column
                        ].duplicated().sum()
                    ),
                    "Missing predictions": int(
                        self.submission[
                            self.prediction_column
                        ].isna().sum()
                    ),
                    "Minimum probability": float(
                        self.submission[
                            self.prediction_column
                        ].min()
                    ),
                    "Maximum probability": float(
                        self.submission[
                            self.prediction_column
                        ].max()
                    ),
                    "Mean probability": float(
                        self.submission[
                            self.prediction_column
                        ].mean()
                    ),
                }
            ]
        )

        self.status(
            f"Saved V4 submission: "
            f"{self.OUTPUT_PATH.resolve()}"
        )

        print("\nFinal men's meta-model")

        print(
            pd.Series(
                {
                    "Training seasons": ", ".join(
                        map(
                            str,
                            self.final_men_meta_seasons,
                        )
                    ),
                    "Conference/consensus weight": (
                        self.final_men_candidate_weight
                    ),
                    "Stable-base weight": (
                        1.0
                        - self.final_men_candidate_weight
                    ),
                    "Prior weighted Brier": (
                        self.final_men_training_brier
                    ),
                }
            ).to_string()
        )

        print("\nFinal women's meta-model")

        print(
            pd.Series(
                {
                    "Training seasons": ", ".join(
                        map(
                            str,
                            self.final_women_meta_seasons,
                        )
                    ),
                    "Women-only baseline weight": (
                        self.final_women_weights[0]
                    ),
                    "Lean weight": (
                        self.final_women_weights[1]
                    ),
                    "Temperature": (
                        self.final_women_temperature
                    ),
                    "Prior weighted Brier": (
                        self.final_women_training_brier
                    ),
                }
            ).to_string()
        )

        print("\nSubmission diagnostics")

        print(
            self.submission_diagnostics.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.8f}"
                ),
            )
        )

        print("\nPrediction distribution")

        print(
            self.submission[
                self.prediction_column
            ].describe(
                percentiles=[
                    0.01,
                    0.05,
                    0.25,
                    0.50,
                    0.75,
                    0.95,
                    0.99,
                ]
            )
        )

        print("\nFirst ten rows")

        print(
            self.submission.head(10).to_string(
                index=False
            )
        )

        self.submission.head(10)

    def make_v5_candidate_model(self) -> Pipeline:
        """Fit a regularized logistic expert using seed disagreement and program history."""
        return Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    LogisticRegression(
                        C=0.10,
                        max_iter=1_000,
                        solver="lbfgs",
                        random_state=42,
                        tol=1e-6,
                    ),
                ),
            ]
        )

    def symmetric_probability(
        self,
        model: Pipeline,
        forward: pd.DataFrame,
        reverse: pd.DataFrame,
    ) -> np.ndarray:
        """Average forward and reversed predictions to remove team-order bias."""
        forward_probability = (
            model.predict_proba(forward)[:, 1]
        )
        reverse_probability = (
            model.predict_proba(reverse)[:, 1]
        )
        return 0.5 * (
            forward_probability
            + 1.0
            - reverse_probability
        )

    def generate_v5_candidate_oof(self) -> np.ndarray:
        """Evaluate the seed-history expert using strictly earlier tournament training data."""
        predictions = np.full(
            len(self.men_games),
            np.nan,
            dtype=float,
        )
        seasons = sorted(
            self.men_games["Season"].unique()
        )
        for validation_season in seasons:
            if validation_season < min(self.OOF_SEASONS):
                continue
            training_positions = np.where(
                self.men_games["Season"].to_numpy()
                < validation_season
            )[0]
            validation_positions = np.where(
                self.men_games["Season"].to_numpy()
                == validation_season
            )[0]
            if (
                not len(training_positions)
                or not len(validation_positions)
            ):
                continue

            model = self.make_v5_candidate_model()
            training_features = pd.concat(
                [
                    self.men_forward_v5.iloc[
                        training_positions
                    ][self.MEN_V5_CANDIDATE_COLUMNS],
                    self.men_reverse_v5.iloc[
                        training_positions
                    ][self.MEN_V5_CANDIDATE_COLUMNS],
                ],
                ignore_index=True,
            )
            training_target = np.r_[
                self.men_games.iloc[
                    training_positions
                ]["Target"].to_numpy(int),
                1
                - self.men_games.iloc[
                    training_positions
                ]["Target"].to_numpy(int),
            ]
            model.fit(
                training_features,
                training_target,
            )
            predictions[
                validation_positions
            ] = self.symmetric_probability(
                model,
                self.men_forward_v5.iloc[
                    validation_positions
                ][self.MEN_V5_CANDIDATE_COLUMNS],
                self.men_reverse_v5.iloc[
                    validation_positions
                ][self.MEN_V5_CANDIDATE_COLUMNS],
            )
        return predictions

    def brier(
        self,
        target: np.ndarray,
        probability: np.ndarray,
    ) -> float:
        """Measure mean squared probability error; lower values are better for Kaggle."""
        return float(
            np.mean(
                (
                    np.asarray(probability, dtype=float)
                    - np.asarray(target, dtype=float)
                )
                ** 2
            )
        )

    def fit_v5_blend_weight(
        self,
        frame: pd.DataFrame,
        base_probability: np.ndarray,
        candidate_probability: np.ndarray,
        target_season: int,
        *,
        window: int,
        half_life: float,
        prior_weight: float,
        ridge: float,
        bounds: tuple[float, float],
        minimum_seasons: int,
    ) -> tuple[float, list[int], float]:
        """Fit a bounded seed-history contribution from tournaments before the target season."""
        base_probability = np.asarray(
            base_probability,
            dtype=float,
        )
        candidate_probability = np.asarray(
            candidate_probability,
            dtype=float,
        )
        eligible = (
            frame["Season"].lt(target_season).to_numpy()
            & np.isfinite(base_probability)
            & np.isfinite(candidate_probability)
        )
        training_seasons = sorted(
            frame.loc[
                eligible,
                "Season",
            ].unique()
        )[-window:]
        eligible &= frame["Season"].isin(
            training_seasons
        ).to_numpy()

        if len(training_seasons) < minimum_seasons:
            return (
                float(prior_weight),
                [int(value) for value in training_seasons],
                np.nan,
            )

        target = frame.loc[
            eligible,
            "Target",
        ].to_numpy(float)
        base = base_probability[eligible]
        candidate_delta = (
            candidate_probability[eligible]
            - base
        )
        sample_weight = np.exp(
            -np.log(2.0)
            * (
                target_season
                - frame.loc[
                    eligible,
                    "Season",
                ].to_numpy(float)
            )
            / half_life
        )
        sample_weight /= sample_weight.sum()

        numerator = (
            np.sum(
                sample_weight
                * candidate_delta
                * (target - base)
            )
            + ridge * prior_weight
        )
        denominator = (
            np.sum(
                sample_weight
                * candidate_delta**2
            )
            + ridge
        )
        fitted_weight = (
            numerator / denominator
            if denominator > 0
            else prior_weight
        )
        fitted_weight = float(
            np.clip(
                fitted_weight,
                bounds[0],
                bounds[1],
            )
        )
        fitted_probability = np.clip(
            base
            + fitted_weight
            * candidate_delta,
            0.001,
            0.999,
        )
        weighted_brier = float(
            np.average(
                (fitted_probability - target) ** 2,
                weights=sample_weight,
            )
        )
        return (
            fitted_weight,
            [int(value) for value in training_seasons],
            weighted_brier,
        )

    def generate_v5_rolling_blend(
        self,
        frame: pd.DataFrame,
        base_probability: np.ndarray,
        candidate_probability: np.ndarray,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Evaluate seed-history blending with weights learned only from earlier seasons."""
        output = np.full(
            len(frame),
            np.nan,
            dtype=float,
        )
        trace = []
        for validation_season in self.V5_REPORT_SEASONS:
            validation_mask = frame[
                "Season"
            ].eq(validation_season).to_numpy()
            (
                fitted_weight,
                training_seasons,
                training_brier,
            ) = self.fit_v5_blend_weight(
                frame,
                base_probability,
                candidate_probability,
                validation_season,
                window=self.V5_BLEND_CONFIG[
                    "window"
                ],
                half_life=self.V5_BLEND_CONFIG[
                    "half_life"
                ],
                prior_weight=self.V5_BLEND_CONFIG[
                    "prior_weight"
                ],
                ridge=self.V5_BLEND_CONFIG[
                    "ridge"
                ],
                bounds=self.V5_BLEND_CONFIG[
                    "bounds"
                ],
                minimum_seasons=self.V5_BLEND_CONFIG[
                    "minimum_seasons"
                ],
            )
            output[validation_mask] = np.clip(
                base_probability[
                    validation_mask
                ]
                + fitted_weight
                * (
                    candidate_probability[
                        validation_mask
                    ]
                    - base_probability[
                        validation_mask
                    ]
                ),
                0.001,
                0.999,
            )
            trace.append(
                {
                    "ValidationSeason": int(
                        validation_season
                    ),
                    "TrainingSeasons": ",".join(
                        map(str, training_seasons)
                    ),
                    "CandidateWeight": (
                        fitted_weight
                    ),
                    "PriorWeightedBrier": (
                        training_brier
                    ),
                    "ValidationBrier": self.brier(
                        frame.loc[
                            validation_mask,
                            "Target",
                        ],
                        output[
                            validation_mask
                        ],
                    ),
                }
            )
        return output, pd.DataFrame(trace)

    def apply_v5_temperature(
        self,
        probability: np.ndarray,
        temperature: float,
    ) -> np.ndarray:
        """Adjust the seed-history blend's confidence while preserving matchup symmetry."""
        probability = np.clip(
            np.asarray(
                probability,
                dtype=float,
            ),
            0.001,
            0.999,
        )
        return expit(
            logit(probability)
            / temperature
        )

    def fit_v5_temperature(
        self,
        probability: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray,
        *,
        bounds: tuple[float, float],
        regularization: float,
    ) -> float:
        """Minimize historical Brier loss while penalizing excessive confidence changes."""
        probability = np.clip(
            np.asarray(
                probability,
                dtype=float,
            ),
            0.001,
            0.999,
        )
        target = np.asarray(
            target,
            dtype=float,
        )
        sample_weight = np.asarray(
            sample_weight,
            dtype=float,
        )

        def objective(
            temperature: float,
        ) -> float:
            """Minimize historical probability error with the specified regularization."""
            calibrated = self.apply_v5_temperature(
                probability,
                temperature,
            )
            return float(
                np.average(
                    (calibrated - target) ** 2,
                    weights=sample_weight,
                )
                + regularization
                * np.log(temperature) ** 2
            )

        result = minimize_scalar(
            objective,
            bounds=bounds,
            method="bounded",
            options={"xatol": 1e-7},
        )
        return float(result.x)

    def fit_v5_temperature_for_season(
        self,
        frame: pd.DataFrame,
        probability: np.ndarray,
        target_season: int,
        *,
        window: int,
        half_life: float,
        regularization: float,
        bounds: tuple[float, float],
        minimum_seasons: int,
    ) -> tuple[float, list[int], float]:
        """Learn confidence scaling from eligible seasons before the prediction season."""
        probability = np.asarray(
            probability,
            dtype=float,
        )
        eligible = (
            frame["Season"].lt(target_season).to_numpy()
            & np.isfinite(probability)
        )
        training_seasons = sorted(
            frame.loc[
                eligible,
                "Season",
            ].unique()
        )[-window:]
        eligible &= frame["Season"].isin(
            training_seasons
        ).to_numpy()

        if len(training_seasons) < minimum_seasons:
            return (
                1.0,
                [int(value) for value in training_seasons],
                np.nan,
            )

        sample_weight = np.exp(
            -np.log(2.0)
            * (
                target_season
                - frame.loc[
                    eligible,
                    "Season",
                ].to_numpy(float)
            )
            / half_life
        )
        temperature = self.fit_v5_temperature(
            probability[eligible],
            frame.loc[
                eligible,
                "Target",
            ].to_numpy(float),
            sample_weight,
            bounds=bounds,
            regularization=regularization,
        )
        calibrated = self.apply_v5_temperature(
            probability[eligible],
            temperature,
        )
        weighted_brier = float(
            np.average(
                (
                    calibrated
                    - frame.loc[
                        eligible,
                        "Target",
                    ].to_numpy(float)
                )
                ** 2,
                weights=sample_weight,
            )
        )
        return (
            temperature,
            [int(value) for value in training_seasons],
            weighted_brier,
        )

    def generate_v5_rolling_temperature(
        self,
        frame: pd.DataFrame,
        raw_probability: np.ndarray,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Evaluate confidence scaling without using the held-out tournament's outcomes."""
        output = np.asarray(
            raw_probability,
            dtype=float,
        ).copy()
        trace = []
        for validation_season in self.V5_REPORT_SEASONS:
            validation_mask = frame[
                "Season"
            ].eq(validation_season).to_numpy()
            (
                temperature,
                training_seasons,
                training_brier,
            ) = self.fit_v5_temperature_for_season(
                frame,
                raw_probability,
                validation_season,
                window=self.V5_TEMPERATURE_CONFIG[
                    "window"
                ],
                half_life=self.V5_TEMPERATURE_CONFIG[
                    "half_life"
                ],
                regularization=self.V5_TEMPERATURE_CONFIG[
                    "regularization"
                ],
                bounds=self.V5_TEMPERATURE_CONFIG[
                    "bounds"
                ],
                minimum_seasons=self.V5_TEMPERATURE_CONFIG[
                    "minimum_seasons"
                ],
            )
            output[
                validation_mask
            ] = self.apply_v5_temperature(
                raw_probability[
                    validation_mask
                ],
                temperature,
            )
            trace.append(
                {
                    "ValidationSeason": int(
                        validation_season
                    ),
                    "TrainingSeasons": ",".join(
                        map(str, training_seasons)
                    ),
                    "Temperature": temperature,
                    "PriorWeightedBrier": (
                        training_brier
                    ),
                    "ValidationBrier": self.brier(
                        frame.loc[
                            validation_mask,
                            "Target",
                        ],
                        output[
                            validation_mask
                        ],
                    ),
                }
            )
        return output, pd.DataFrame(trace)

    def validate_seed_history(self):
        """Evaluate the seed-history expert, its blend, and its confidence adjustment."""

        self.status(
            "Generating V5 season-safe candidate "
            "and meta-model OOF predictions"
        )

        self.men_candidate_oof_full = (
            self.generate_v5_candidate_oof()
        )

        self.men_candidate_oof_frame = (
            self.men_games[
                [
                    "Season",
                    "Division",
                    "TeamA",
                    "TeamB",
                ]
            ].copy()
        )

        self.men_candidate_oof_frame[
            "V5ResidualExpertProbability"
        ] = self.men_candidate_oof_full

        self.men_oof_v5 = (
            self.men_oof_v4.merge(
                self.men_candidate_oof_frame,
                on=[
                    "Season",
                    "Division",
                    "TeamA",
                    "TeamB",
                ],
                how="left",
                validate="one_to_one",
            )
        )

        (
            self.men_oof_v5[
                "V5RawBlendProbability"
            ],
            self.v5_blend_trace,
        ) = self.generate_v5_rolling_blend(
            self.men_oof_v5,
            self.men_oof_v5[
                "V4Probability"
            ].to_numpy(float),
            self.men_oof_v5[
                "V5ResidualExpertProbability"
            ].to_numpy(float),
        )

        (
            self.men_oof_v5[
                "V5Probability"
            ],
            self.v5_temperature_trace,
        ) = self.generate_v5_rolling_temperature(
            self.men_oof_v5,
            self.men_oof_v5[
                "V5RawBlendProbability"
            ].to_numpy(float),
        )

        self.women_oof_v5 = self.women_oof_v4.copy()

        self.women_oof_v5[
            "V5ResidualExpertProbability"
        ] = np.nan

        self.women_oof_v5[
            "V5RawBlendProbability"
        ] = self.women_oof_v5[
            "V4Probability"
        ]

        self.women_oof_v5[
            "V5Probability"
        ] = self.women_oof_v5[
            "V4Probability"
        ]

        self.v5_oof_evaluation = pd.concat(
            [
                self.men_oof_v5,
                self.women_oof_v5,
            ],
            ignore_index=True,
            sort=False,
        )

        self.v5_oof_evaluation = (
            self.v5_oof_evaluation.sort_values(
                [
                    "Season",
                    "Division",
                    "TeamA",
                    "TeamB",
                ]
            ).reset_index(drop=True)
        )

        print("\nRolling men's blend trace")

        print(
            self.v5_blend_trace.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

        print("\nRolling men's calibration trace")

        print(
            self.v5_temperature_trace.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

    def score_probability_column(
        self,
        frame: pd.DataFrame,
        column: str,
        start_season: int,
        end_season: int = 2025,
        division: str | None = None,
    ) -> tuple[int, float]:
        """Compute a prediction column's Brier score over the chosen seasons."""
        mask = (
            frame["Season"].between(
                start_season,
                end_season,
            ).to_numpy()
            & np.isfinite(
                frame[column].to_numpy(float)
            )
        )
        if division is not None:
            mask &= frame[
                "Division"
            ].eq(division).to_numpy()
        return (
            int(mask.sum()),
            self.brier(
                frame.loc[
                    mask,
                    "Target",
                ].to_numpy(float),
                frame.loc[
                    mask,
                    column,
                ].to_numpy(float),
            ),
        )

    def summarize_seed_history(self):
        """Compare the seed-history model with the strength ensemble by division and period."""

        self.validation_rows = []

        for self.period, self.start_season in [
            ("2015-2025", 2015),
            ("2021-2025", 2021),
        ]:
            for self.division in ["M", "W", "Combined"]:
                self.division_filter = (
                    None
                    if self.division == "Combined"
                    else self.division
                )
                self.games, self.v4_score = (
                    self.score_probability_column(
                        self.v5_oof_evaluation,
                        "V4Probability",
                        self.start_season,
                        division=self.division_filter,
                    )
                )
                self._, self.v5_score = (
                    self.score_probability_column(
                        self.v5_oof_evaluation,
                        "V5Probability",
                        self.start_season,
                        division=self.division_filter,
                    )
                )
                self.validation_rows.append(
                    {
                        "Period": self.period,
                        "Division": self.division,
                        "Games": self.games,
                        "V4Brier": self.v4_score,
                        "V5Brier": self.v5_score,
                        "AbsoluteImprovement": (
                            self.v4_score - self.v5_score
                        ),
                        "RelativeImprovementPct": (
                            100.0
                            * (self.v4_score - self.v5_score)
                            / self.v4_score
                        ),
                    }
                )

        self.v5_validation_summary = pd.DataFrame(
            self.validation_rows
        )

        self.ablation_rows = []

        for self.period, self.start_season in [
            ("2015-2025", 2015),
            ("2021-2025", 2021),
        ]:
            for self.name, self.column in [
                (
                    "V4 men's prediction",
                    "V4Probability",
                ),
                (
                    "V5 residual expert alone",
                    "V5ResidualExpertProbability",
                ),
                (
                    "V5 rolling blend before calibration",
                    "V5RawBlendProbability",
                ),
                (
                    "V5 rolling blend plus calibration",
                    "V5Probability",
                ),
            ]:
                self.games, self.score = self.score_probability_column(
                    self.men_oof_v5,
                    self.column,
                    self.start_season,
                    division="M",
                )
                self.ablation_rows.append(
                    {
                        "Period": self.period,
                        "Model": self.name,
                        "Games": self.games,
                        "Brier": self.score,
                    }
                )

        self.v5_ablation_summary = pd.DataFrame(
            self.ablation_rows
        )

        assert (
            self.v5_validation_summary[
                "AbsoluteImprovement"
            ]
            .dropna()
            .ge(-1e-12)
            .all()
        ), (
            "The selected V5 configuration should not "
            "underperform V4 in the reported windows."
        )

        print("\nV5 validation summary")

        print(
            self.v5_validation_summary.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

        print("\nMen's V5 ablations")

        print(
            self.v5_ablation_summary.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

    def fit_seed_history(self):
        """Fit the final men's seed-history expert and retain the women's strength predictions."""

        self.status(
            "Fitting the all-history V5 residual expert "
            "and generating Stage 2 predictions"
        )

        (
            self.final_v5_candidate_weight,
            self.final_v5_blend_seasons,
            self.final_v5_blend_training_brier,
        ) = self.fit_v5_blend_weight(
            self.men_oof_v5,
            self.men_oof_v5[
                "V4Probability"
            ].to_numpy(float),
            self.men_oof_v5[
                "V5ResidualExpertProbability"
            ].to_numpy(float),
            self.PREDICTION_SEASON,
            window=self.V5_BLEND_CONFIG["window"],
            half_life=self.V5_BLEND_CONFIG[
                "half_life"
            ],
            prior_weight=self.V5_BLEND_CONFIG[
                "prior_weight"
            ],
            ridge=self.V5_BLEND_CONFIG["ridge"],
            bounds=self.V5_BLEND_CONFIG["bounds"],
            minimum_seasons=self.V5_BLEND_CONFIG[
                "minimum_seasons"
            ],
        )

        (
            self.final_v5_temperature,
            self.final_v5_temperature_seasons,
            self.final_v5_temperature_training_brier,
        ) = self.fit_v5_temperature_for_season(
            self.men_oof_v5,
            self.men_oof_v5[
                "V5RawBlendProbability"
            ].to_numpy(float),
            self.PREDICTION_SEASON,
            window=self.V5_TEMPERATURE_CONFIG[
                "window"
            ],
            half_life=self.V5_TEMPERATURE_CONFIG[
                "half_life"
            ],
            regularization=self.V5_TEMPERATURE_CONFIG[
                "regularization"
            ],
            bounds=self.V5_TEMPERATURE_CONFIG[
                "bounds"
            ],
            minimum_seasons=self.V5_TEMPERATURE_CONFIG[
                "minimum_seasons"
            ],
        )

        self.men_submission_forward_v5 = (
            self.make_advanced_matchup_features(
                self.men_submission_matchups,
                self.men_team_v5,
                self.MEN_V5_TEAM_COLUMNS,
            )
        )

        self.men_submission_reverse_v5 = (
            self.make_advanced_matchup_features(
                self.reverse_matchups(
                    self.men_submission_matchups
                ),
                self.men_team_v5,
                self.MEN_V5_TEAM_COLUMNS,
            )
        )

        self.final_v5_candidate_model = (
            self.make_v5_candidate_model()
        )

        self.final_v5_candidate_training_features = (
            pd.concat(
                [
                    self.men_forward_v5[
                        self.MEN_V5_CANDIDATE_COLUMNS
                    ],
                    self.men_reverse_v5[
                        self.MEN_V5_CANDIDATE_COLUMNS
                    ],
                ],
                ignore_index=True,
            )
        )

        self.final_v5_candidate_training_target = np.r_[
            self.men_games[
                "Target"
            ].to_numpy(int),
            1
            - self.men_games[
                "Target"
            ].to_numpy(int),
        ]

        self.final_v5_candidate_model.fit(
            self.final_v5_candidate_training_features,
            self.final_v5_candidate_training_target,
        )

        self.men_v5_candidate_probability = (
            self.symmetric_predict_in_chunks(
                self.final_v5_candidate_model,
                self.men_submission_forward_v5[
                    self.MEN_V5_CANDIDATE_COLUMNS
                ],
                self.men_submission_reverse_v5[
                    self.MEN_V5_CANDIDATE_COLUMNS
                ],
            )
        )

        self.men_v5_raw_probability = np.clip(
            self.men_final_probability
            + self.final_v5_candidate_weight
            * (
                self.men_v5_candidate_probability
                - self.men_final_probability
            ),
            0.001,
            0.999,
        )

        self.men_v5_probability = np.clip(
            self.apply_v5_temperature(
                self.men_v5_raw_probability,
                self.final_v5_temperature,
            ),
            0.001,
            0.999,
        )

        self.women_v5_probability = (
            self.women_final_probability.copy()
        )

        self.v5_final_probability = np.empty(
            len(self.submission_matchups),
            dtype=float,
        )

        self.v5_final_probability[
            self.men_submission_positions
        ] = self.men_v5_probability

        self.v5_final_probability[
            self.women_submission_positions
        ] = self.women_v5_probability

        self.v5_final_probability = np.clip(
            self.v5_final_probability,
            0.001,
            0.999,
        )

        self.v5_submission = self.sample_submission.copy()

        self.v5_submission[
            self.prediction_column
        ] = self.v5_final_probability

        self.V5_SUBMISSION_PATH = (
            self.OUTPUT_DIR
            / 'predictions/seed_history/stage2_predictions.csv'
        )

        self.V5_VALIDATION_PATH = (
            self.OUTPUT_DIR
            / 'validation/seed_history/validation.csv'
        )

        self.V5_OOF_PATH = (
            self.OUTPUT_DIR
            / 'predictions/seed_history/historical_oof.csv'
        )

        self.V5_META_TRACE_PATH = (
            self.OUTPUT_DIR
            / 'validation/seed_history/calibration_trace.csv'
        )

        self.v5_submission.to_csv(
            self.V5_SUBMISSION_PATH,
            index=False,
        )

        self.v5_validation_summary.to_csv(
            self.V5_VALIDATION_PATH,
            index=False,
        )

        self.v5_oof_output_columns = [
            "Season",
            "Division",
            "TeamA",
            "TeamB",
            "Target",
            "V4Probability",
            "V5ResidualExpertProbability",
            "V5RawBlendProbability",
            "V5Probability",
        ]

        self.v5_oof_evaluation[
            self.v5_oof_output_columns
        ].to_csv(
            self.V5_OOF_PATH,
            index=False,
        )

        self.v5_meta_trace = (
            self.v5_blend_trace.merge(
                self.v5_temperature_trace[
                    [
                        "ValidationSeason",
                        "Temperature",
                    ]
                ],
                on="ValidationSeason",
                how="left",
                validate="one_to_one",
            )
        )

        self.v5_meta_trace.to_csv(
            self.V5_META_TRACE_PATH,
            index=False,
        )

        assert len(self.v5_submission) == len(
            self.sample_submission
        )

        assert self.v5_submission[
            self.id_column
        ].equals(
            self.sample_submission[self.id_column]
        )

        assert not self.v5_submission[
            self.id_column
        ].duplicated().any()

        assert np.isfinite(
            self.v5_submission[
                self.prediction_column
            ]
        ).all()

        assert self.v5_submission[
            self.prediction_column
        ].between(
            0.001,
            0.999,
        ).all()

        assert np.allclose(
            self.v5_final_probability[
                self.women_submission_positions
            ],
            self.women_final_probability,
        )

        assert (
            self.submission_matchups["Season"].nunique()
            == 1
        )

        self.v5_division_counts = (
            self.submission_matchups[
                "Division"
            ].value_counts().to_dict()
        )

        self.v5_submission_diagnostics = pd.DataFrame(
            [
                {
                    "Rows": len(self.v5_submission),
                    "MenRows": int(
                        self.v5_division_counts.get(
                            "M",
                            0,
                        )
                    ),
                    "WomenRows": int(
                        self.v5_division_counts.get(
                            "W",
                            0,
                        )
                    ),
                    "DuplicateIDs": int(
                        self.v5_submission[
                            self.id_column
                        ].duplicated().sum()
                    ),
                    "MissingPredictions": int(
                        self.v5_submission[
                            self.prediction_column
                        ].isna().sum()
                    ),
                    "MinimumProbability": float(
                        self.v5_submission[
                            self.prediction_column
                        ].min()
                    ),
                    "MaximumProbability": float(
                        self.v5_submission[
                            self.prediction_column
                        ].max()
                    ),
                    "MeanProbability": float(
                        self.v5_submission[
                            self.prediction_column
                        ].mean()
                    ),
                    "MeanAbsoluteChangeFromV4": float(
                        np.mean(
                            np.abs(
                                self.v5_submission[
                                    self.prediction_column
                                ].to_numpy(float)
                                - self.submission[
                                    self.prediction_column
                                ].to_numpy(float)
                            )
                        )
                    ),
                }
            ]
        )

        self.status(
            f"Saved V5 submission: "
            f"{self.V5_SUBMISSION_PATH.resolve()}"
        )

        print("\nFinal men's V5 meta-model")

        print(
            pd.Series(
                {
                    "Blend training seasons": (
                        ", ".join(
                            map(
                                str,
                                self.final_v5_blend_seasons,
                            )
                        )
                    ),
                    "V5 residual-expert weight": (
                        self.final_v5_candidate_weight
                    ),
                    "V4 foundation weight": (
                        1.0
                        - self.final_v5_candidate_weight
                    ),
                    "Blend prior weighted Brier": (
                        self.final_v5_blend_training_brier
                    ),
                    "Calibration training seasons": (
                        ", ".join(
                            map(
                                str,
                                self.final_v5_temperature_seasons,
                            )
                        )
                    ),
                    "Symmetric temperature": (
                        self.final_v5_temperature
                    ),
                    "Calibration prior weighted Brier": (
                        self.final_v5_temperature_training_brier
                    ),
                }
            ).to_string()
        )

        print("\nV5 submission diagnostics")

        print(
            self.v5_submission_diagnostics.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.8f}"
                ),
            )
        )

        print("\nV5 prediction distribution")

        print(
            self.v5_submission[
                self.prediction_column
            ].describe(
                percentiles=[
                    0.01,
                    0.05,
                    0.25,
                    0.50,
                    0.75,
                    0.95,
                    0.99,
                ]
            )
        )

        print("\nFirst ten V5 rows")

        print(
            self.v5_submission.head(10).to_string(
                index=False
            )
        )

        self.v5_submission.head(10)
