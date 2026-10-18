"""Create pre-tournament team statistics, ratings, and matchup features."""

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


class FeatureBuilder:

    """Build pre-tournament team and matchup features for win-probability models."""
    def find_file(self, name: str, required: bool = True) -> Path | None:
        """Locate a required competition dataset or saved prediction table."""
        path = self.CSV_INDEX.get(name.lower())
        if path is None and required:
            raise FileNotFoundError(f"Required file {name!r} was not found in {self.DATA_DIR}.")
        return path

    def load_csv(self, name: str, required: bool = True) -> pd.DataFrame | None:
        """Load a competition table for feature construction."""
        path = self.find_file(name, required)
        return pd.read_csv(path) if path is not None else None

    def choose_sample_submission(self) -> tuple[pd.DataFrame, Path]:
        """Load the official matchup IDs that need winning probabilities."""
        for name in [
            "SampleSubmissionStage2.csv",
            "SampleSubmission.csv",
            "sample_submission.csv",
            "SampleSubmissionStage1.csv",
        ]:
            path = self.find_file(name, required=False)
            if path is not None:
                return pd.read_csv(path), path
        raise FileNotFoundError("No sample-submission file was found.")

    def load_data(self):
        """Load results, seeds, teams, and rankings; identify every requested matchup."""

        self.CSV_INDEX = {p.name.lower(): p for p in self.DATA_DIR.glob("*.csv")}

        self.status(f"Using data directory: {self.DATA_DIR}")

        self.sample_submission, self.sample_path = self.choose_sample_submission()

        self.status(f"Using sample submission: {self.sample_path.name} ({len(self.sample_submission):,} rows)")

        self.raw: dict[str, dict[str, pd.DataFrame]] = {}

        for self.division in ("M", "W"):
            self.raw[self.division] = {
                "regular_compact": self.load_csv(f"{self.division}RegularSeasonCompactResults.csv"),
                "regular_detailed": self.load_csv(f"{self.division}RegularSeasonDetailedResults.csv"),
                "tourney": self.load_csv(f"{self.division}NCAATourneyCompactResults.csv"),
                "seeds": self.load_csv(f"{self.division}NCAATourneySeeds.csv"),
                "teams": self.load_csv(f"{self.division}Teams.csv"),
            }

        self.massey_raw = self.load_csv("MMasseyOrdinals.csv")

        self.id_column = "ID" if "ID" in self.sample_submission.columns else self.sample_submission.columns[0]

        self.prediction_column = "Pred" if "Pred" in self.sample_submission.columns else self.sample_submission.columns[1]

        self.parts = self.sample_submission[self.id_column].astype(str).str.split("_", expand=True)

        if self.parts.shape[1] != 3:
            raise ValueError("Expected submission IDs in the form Season_Team1_Team2.")

        self.submission_matchups = pd.DataFrame(
            {
                "Season": self.parts[0].astype(int),
                "TeamA": self.parts[1].astype(int),
                "TeamB": self.parts[2].astype(int),
            }
        )

        self.team_to_division: dict[int, str] = {}

        for self.division in ("M", "W"):
            self.team_to_division.update(
                {int(team_id): self.division for team_id in self.raw[self.division]["teams"]["TeamID"]}
            )

        self.submission_matchups["Division"] = self.submission_matchups["TeamA"].map(self.team_to_division)

        if self.submission_matchups["Division"].isna().any():
            raise ValueError("Could not infer the division for every submission matchup.")

        self.PREDICTION_SEASON = int(self.submission_matchups["Season"].max())

    def prepare_rankings(self):
        """Summarize rankings available before the tournament to estimate team strength."""

        self.status("Preparing pre-tournament Massey ranking features")

        self.pre_massey = self.massey_raw[self.massey_raw["RankingDayNum"] <= 133].copy()

        self.latest_massey = (
            self.pre_massey.sort_values("RankingDayNum")
            .groupby(["Season", "SystemName", "TeamID"], as_index=False)
            .tail(1)
        )

        self.baseline_massey = (
            self.latest_massey.groupby(["Season", "TeamID"])["OrdinalRank"]
            .agg(
                MasseyMedianRank="median",
                MasseyMeanRank="mean",
                MasseyRankStd="std",
                MasseyBestRank="min",
                MasseySystems="size",
            )
            .reset_index()
        )

        self.advanced_massey = (
            self.latest_massey.groupby(["Season", "TeamID"])["OrdinalRank"]
            .agg(
                MasseyMedian="median",
                MasseyMean="mean",
                MasseyStd="std",
                MasseyBest="min",
                MasseyCount="size",
            )
            .reset_index()
        )

        self.selected_latest = self.latest_massey[self.latest_massey["SystemName"].isin(self.SELECTED_SYSTEMS)]

        self.top_consensus = (
            self.selected_latest.groupby(["Season", "TeamID"])["OrdinalRank"]
            .agg(
                TopRankMedian="median",
                TopRankMean="mean",
                TopRankStd="std",
                TopRankCount="size",
            )
            .reset_index()
        )

        self.rank_pivot = self.selected_latest.pivot_table(
            index=["Season", "TeamID"],
            columns="SystemName",
            values="OrdinalRank",
            aggfunc="last",
        ).reset_index()

        self.rank_pivot = self.rank_pivot.rename(
            columns={system: f"Rank_{system}" for system in self.SELECTED_SYSTEMS if system in self.rank_pivot}
        )

        self.advanced_massey = (
            self.advanced_massey.merge(self.top_consensus, on=["Season", "TeamID"], how="left")
            .merge(self.rank_pivot, on=["Season", "TeamID"], how="left")
        )

        del self.massey_raw, self.pre_massey, self.latest_massey, self.selected_latest, self.top_consensus, self.rank_pivot

    def safe_divide(self, numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        """Calculate basketball rates without producing infinite values for zero denominators."""
        return numerator / denominator.replace(0, np.nan)

    def reverse_location(self, location: pd.Series) -> pd.Series:
        """Express home-court location from the opposing team's perspective."""
        return location.map({"H": "A", "A": "H", "N": "N"}).fillna("N")

    def baseline_result_side(
        self,
        results: pd.DataFrame, winner_side: bool, include_box_scores: bool
    ) -> pd.DataFrame:
        """Express each game from one team's perspective for season-level statistics."""
        team_prefix, opponent_prefix = (("W", "L") if winner_side else ("L", "W"))
        location = (
            results.get("WLoc", pd.Series("N", index=results.index))
            if winner_side
            else self.reverse_location(results.get("WLoc", pd.Series("N", index=results.index)))
        )
        side = pd.DataFrame(
            {
                "Season": results["Season"].astype(int),
                "DayNum": results["DayNum"].astype(int),
                "TeamID": results[f"{team_prefix}TeamID"].astype(int),
                "OppID": results[f"{opponent_prefix}TeamID"].astype(int),
                "IsWin": int(winner_side),
                "PF": results[f"{team_prefix}Score"].astype(float),
                "PA": results[f"{opponent_prefix}Score"].astype(float),
                "Loc": location,
            }
        )
        side["Margin"] = side["PF"] - side["PA"]
        if include_box_scores:
            for stat in self.BOX_STATS:
                team_col, opponent_col = f"{team_prefix}{stat}", f"{opponent_prefix}{stat}"
                if team_col in results and opponent_col in results:
                    side[stat] = results[team_col].astype(float)
                    side[f"Opp{stat}"] = results[opponent_col].astype(float)
        return side

    def baseline_team_games(self, results: pd.DataFrame, include_box_scores: bool = False) -> pd.DataFrame:
        """Include both teams in each game when summarizing regular-season performance."""
        return pd.concat(
            [
                self.baseline_result_side(results, True, include_box_scores),
                self.baseline_result_side(results, False, include_box_scores),
            ],
            ignore_index=True,
        )

    def add_baseline_detailed_metrics(self, team_games: pd.DataFrame) -> pd.DataFrame:
        """Calculate shooting, rebounding, and possession statistics from box scores."""
        required = {
            "FGA", "OR", "TO", "FTA", "OppFGA", "OppOR", "OppTO", "OppFTA",
            "FGM", "FGM3", "DR", "OppFGM", "OppFGM3", "OppDR",
        }
        if not required.issubset(team_games.columns):
            return team_games
        out = team_games.copy()
        team_possessions = out["FGA"] - out["OR"] + out["TO"] + 0.475 * out["FTA"]
        opponent_possessions = (
            out["OppFGA"] - out["OppOR"] + out["OppTO"] + 0.475 * out["OppFTA"]
        )
        out["Possessions"] = 0.5 * (team_possessions + opponent_possessions)
        out["OffEff"] = 100 * self.safe_divide(out["PF"], out["Possessions"])
        out["DefEff"] = 100 * self.safe_divide(out["PA"], out["Possessions"])
        out["NetEff"] = out["OffEff"] - out["DefEff"]
        out["eFG"] = self.safe_divide(out["FGM"] + 0.5 * out["FGM3"], out["FGA"])
        out["Opp_eFG"] = self.safe_divide(
            out["OppFGM"] + 0.5 * out["OppFGM3"], out["OppFGA"]
        )
        out["TOVRate"] = self.safe_divide(out["TO"], out["Possessions"])
        out["OppTOVRate"] = self.safe_divide(out["OppTO"], out["Possessions"])
        out["ORRate"] = self.safe_divide(out["OR"], out["OR"] + out["OppDR"])
        out["OppORRate"] = self.safe_divide(out["OppOR"], out["OppOR"] + out["DR"])
        out["FTRate"] = self.safe_divide(out["FTA"], out["FGA"])
        out["OppFTRate"] = self.safe_divide(out["OppFTA"], out["OppFGA"])
        return out

    def baseline_elo(
        self,
        compact_results: pd.DataFrame,
        initial_rating: float = 1500,
        k_factor: float = 20,
        home_advantage: float = 65,
    ) -> pd.DataFrame:
        """Update team ratings from sequential results to summarize opponent-aware strength."""
        records: list[dict[str, float | int]] = []
        for season, games in compact_results.sort_values(["Season", "DayNum"]).groupby("Season"):
            ratings: defaultdict[int, float] = defaultdict(lambda: initial_rating)
            for game in games.itertuples(index=False):
                winner, loser = int(game.WTeamID), int(game.LTeamID)
                winner_rating, loser_rating = ratings[winner], ratings[loser]
                adjustment = home_advantage if game.WLoc == "H" else -home_advantage if game.WLoc == "A" else 0
                expected = 1 / (1 + 10 ** ((loser_rating - (winner_rating + adjustment)) / 400))
                margin = max(float(game.WScore) - float(game.LScore), 1)
                multiplier = float(np.clip(np.log1p(margin), 1, 2.5))
                change = k_factor * multiplier * (1 - expected)
                ratings[winner] += change
                ratings[loser] -= change
            records.extend(
                {"Season": int(season), "TeamID": int(team), "Elo": float(rating)}
                for team, rating in ratings.items()
            )
        return pd.DataFrame(records)

    def baseline_srs(self, compact_results: pd.DataFrame, iterations: int = 40) -> pd.DataFrame:
        """Estimate team strength by adjusting average scoring margin for opponent strength."""
        games = self.baseline_team_games(compact_results)
        records: list[dict[str, float | int]] = []
        for season, season_games in games.groupby("Season", sort=True):
            teams = np.sort(
                np.unique(
                    np.r_[
                        season_games["TeamID"].to_numpy(int),
                        season_games["OppID"].to_numpy(int),
                    ]
                )
            )
            team_index = np.searchsorted(teams, season_games["TeamID"].to_numpy(int))
            opponent_index = np.searchsorted(teams, season_games["OppID"].to_numpy(int))
            margin = season_games["Margin"].to_numpy(float)
            counts = np.bincount(team_index, minlength=len(teams)).astype(float)
            margin_sum = np.bincount(team_index, weights=margin, minlength=len(teams))
            ratings = margin_sum / np.maximum(counts, 1.0)
            ratings -= ratings.mean()
            for _ in range(iterations):
                opponent_sum = np.bincount(
                    team_index,
                    weights=ratings[opponent_index],
                    minlength=len(teams),
                )
                updated = (margin_sum + opponent_sum) / np.maximum(counts, 1.0)
                ratings = updated - updated.mean()
            records.extend(
                {
                    "Season": int(season),
                    "TeamID": int(team),
                    "SRS": float(rating),
                }
                for team, rating in zip(teams, ratings)
            )
        return pd.DataFrame(records)

    def numeric_seed(self, seed: pd.Series) -> pd.Series:
        """Extract seed numbers so models can compare the committee's team assessments."""
        return pd.to_numeric(seed.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce")

    def build_baseline_team_features(self, division: str) -> pd.DataFrame:
        """Combine seeds, results, ratings, and efficiency into one row per team-season."""
        compact = self.raw[division]["regular_compact"]
        detailed = self.raw[division]["regular_detailed"]
        seeds = self.raw[division]["seeds"]
        games = self.baseline_team_games(compact)
        base = (
            games.groupby(["Season", "TeamID"])
            .agg(
                Games=("IsWin", "size"),
                WinRate=("IsWin", "mean"),
                AvgPF=("PF", "mean"),
                AvgPA=("PA", "mean"),
                AvgMargin=("Margin", "mean"),
                MarginStd=("Margin", "std"),
            )
            .reset_index()
        )
        base["MarginStd"] = base["MarginStd"].fillna(0)
        last_day = games.groupby("Season", as_index=False)["DayNum"].max().rename(columns={"DayNum": "SeasonLastDay"})
        recent_games = games.merge(last_day, on="Season", how="left")
        recent_games = recent_games[recent_games["DayNum"] >= recent_games["SeasonLastDay"] - 30]
        recent = (
            recent_games.groupby(["Season", "TeamID"])
            .agg(
                RecentGames=("IsWin", "size"),
                RecentWinRate=("IsWin", "mean"),
                RecentAvgMargin=("Margin", "mean"),
            )
            .reset_index()
        )
        opponent_lookup = base[["Season", "TeamID", "WinRate", "AvgMargin"]].rename(
            columns={"TeamID": "OppID", "WinRate": "OppWinRate", "AvgMargin": "OppAvgMargin"}
        )
        schedule_games = games.merge(opponent_lookup, on=["Season", "OppID"], how="left")
        schedule = (
            schedule_games.groupby(["Season", "TeamID"])
            .agg(SOSWinRate=("OppWinRate", "mean"), SOSAvgMargin=("OppAvgMargin", "mean"))
            .reset_index()
        )
        features = (
            base.merge(recent, on=["Season", "TeamID"], how="left")
            .merge(schedule, on=["Season", "TeamID"], how="left")
            .merge(self.baseline_elo(compact), on=["Season", "TeamID"], how="left")
            .merge(self.baseline_srs(compact), on=["Season", "TeamID"], how="left")
        )
        detailed_games = self.add_baseline_detailed_metrics(
            self.baseline_team_games(detailed, include_box_scores=True)
        )
        detailed_columns = [
            "OffEff", "DefEff", "NetEff", "eFG", "Opp_eFG", "TOVRate",
            "OppTOVRate", "ORRate", "OppORRate", "FTRate", "OppFTRate",
        ]
        detailed_agg = (
            detailed_games.groupby(["Season", "TeamID"])[detailed_columns].mean().reset_index()
        )
        features = features.merge(detailed_agg, on=["Season", "TeamID"], how="left")
        seed_small = seeds[["Season", "TeamID", "Seed"]].copy()
        seed_small["SeedNum"] = self.numeric_seed(seed_small["Seed"])
        features = features.merge(
            seed_small.drop(columns="Seed"), on=["Season", "TeamID"], how="left"
        )
        if division == "M":
            features = features.merge(self.baseline_massey, on=["Season", "TeamID"], how="left")
        features["Division"] = division
        return features

    def mirrored_tournament_rows(self, division: str) -> pd.DataFrame:
        """Train on both matchup directions so team ordering does not favour either side."""
        results = self.raw[division]["tourney"]
        positive = results[["Season", "WTeamID", "LTeamID"]].rename(
            columns={"WTeamID": "TeamA", "LTeamID": "TeamB"}
        )
        positive["Target"] = 1
        positive["Division"] = division
        negative = results[["Season", "WTeamID", "LTeamID"]].rename(
            columns={"WTeamID": "TeamB", "LTeamID": "TeamA"}
        )
        negative["Target"] = 0
        negative["Division"] = division
        return pd.concat([positive, negative], ignore_index=True)

    def canonical_tournament_rows(self, division: str, minimum_season: int | None = None) -> pd.DataFrame:
        """Label whether the lower-ID team won, matching Kaggle's prediction convention."""
        results = self.raw[division]["tourney"]
        if minimum_season is not None:
            results = results[results["Season"] >= minimum_season]
        team_a = np.minimum(results["WTeamID"], results["LTeamID"]).astype(int)
        team_b = np.maximum(results["WTeamID"], results["LTeamID"]).astype(int)
        return pd.DataFrame(
            {
                "Season": results["Season"].astype(int),
                "TeamA": team_a,
                "TeamB": team_b,
                "Target": (results["WTeamID"].to_numpy() == team_a.to_numpy()).astype(int),
                "Division": division,
            }
        ).reset_index(drop=True)

    def make_baseline_matchup_features(self, matchups: pd.DataFrame) -> pd.DataFrame:
        """Compare the two teams' season statistics to predict the lower-ID team's win."""
        keys = ["Season", "Division"]
        left = self.baseline_team_feature_frame[keys + ["TeamID"] + self.BASELINE_TEAM_COLUMNS].rename(
            columns={"TeamID": "TeamA", **{c: f"A_{c}" for c in self.BASELINE_TEAM_COLUMNS}}
        )
        right = self.baseline_team_feature_frame[keys + ["TeamID"] + self.BASELINE_TEAM_COLUMNS].rename(
            columns={"TeamID": "TeamB", **{c: f"B_{c}" for c in self.BASELINE_TEAM_COLUMNS}}
        )
        merged = (
            matchups.merge(left, on=keys + ["TeamA"], how="left")
            .merge(right, on=keys + ["TeamB"], how="left")
        )
        output = {}
        for feature in self.BASELINE_TEAM_COLUMNS:
            default = self.BASELINE_DEFAULTS.get(feature, 0.0)
            output[f"{feature}Diff"] = (
                merged[f"A_{feature}"].fillna(default) - merged[f"B_{feature}"].fillna(default)
            )
        return pd.DataFrame(output, index=merged.index).astype(float)

    def build_baseline_features(self):
        """Prepare the regular-season matchup statistics used by the baseline classifier."""

        self.BOX_STATS = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk"]

        self.status("Building stable baseline team features")

        self.baseline_team_feature_frame = pd.concat(
            [self.build_baseline_team_features("M"), self.build_baseline_team_features("W")],
            ignore_index=True,
            sort=False,
        )

        self.BASELINE_KEYS = {"Season", "TeamID", "Division"}

        self.BASELINE_TEAM_COLUMNS = [
            column
            for column in self.baseline_team_feature_frame.columns
            if column not in self.BASELINE_KEYS
            and pd.api.types.is_numeric_dtype(self.baseline_team_feature_frame[column])
        ]

        self.BASELINE_DEFAULTS = {
            "Games": 0.0, "WinRate": 0.5, "AvgPF": 70.0, "AvgPA": 70.0,
            "AvgMargin": 0.0, "MarginStd": 10.0, "RecentGames": 0.0,
            "RecentWinRate": 0.5, "RecentAvgMargin": 0.0, "SOSWinRate": 0.5,
            "SOSAvgMargin": 0.0, "Elo": 1500.0, "SRS": 0.0, "SeedNum": 17.0,
            "MasseyMedianRank": 180.0, "MasseyMeanRank": 180.0,
            "MasseyRankStd": 25.0, "MasseyBestRank": 180.0, "MasseySystems": 0.0,
            "OffEff": 100.0, "DefEff": 100.0, "NetEff": 0.0, "eFG": 0.5,
            "Opp_eFG": 0.5, "TOVRate": 0.18, "OppTOVRate": 0.18, "ORRate": 0.30,
            "OppORRate": 0.30, "FTRate": 0.30, "OppFTRate": 0.30,
        }

        self.baseline_training_matchups = pd.concat(
            [self.mirrored_tournament_rows("M"), self.mirrored_tournament_rows("W")],
            ignore_index=True,
        )

        self.baseline_X = self.make_baseline_matchup_features(self.baseline_training_matchups)

        self.baseline_y = self.baseline_training_matchups["Target"].astype(int).to_numpy()

        self.BASELINE_PREFERRED = {
            "SeedNum", "Elo", "WinRate", "AvgMargin", "RecentWinRate",
            "RecentAvgMargin", "SOSWinRate", "SOSAvgMargin", "NetEff", "SRS",
            "MasseyMedianRank",
        }

        self.BASELINE_LINEAR_COLUMNS = [
            column
            for column in self.baseline_X.columns
            if column.removesuffix("Diff") in self.BASELINE_PREFERRED
        ]

    def compact_team_games(self, results: pd.DataFrame) -> pd.DataFrame:
        """Reshape results into team-game rows for scoring and schedule features."""
        common = results[["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc"]]
        winners = pd.DataFrame(
            {
                "Season": common["Season"].astype(int), "DayNum": common["DayNum"].astype(int),
                "TeamID": common["WTeamID"].astype(int), "OppID": common["LTeamID"].astype(int),
                "Win": 1.0, "PF": common["WScore"].astype(float), "PA": common["LScore"].astype(float),
                "Loc": common["WLoc"].astype(str),
            }
        )
        losers = pd.DataFrame(
            {
                "Season": common["Season"].astype(int), "DayNum": common["DayNum"].astype(int),
                "TeamID": common["LTeamID"].astype(int), "OppID": common["WTeamID"].astype(int),
                "Win": 0.0, "PF": common["LScore"].astype(float), "PA": common["WScore"].astype(float),
                "Loc": self.reverse_location(common["WLoc"]),
            }
        )
        games = pd.concat([winners, losers], ignore_index=True)
        games["Margin"] = games["PF"] - games["PA"]
        games["CloseWin"] = np.where(games["Margin"].abs() <= 5, games["Win"], np.nan)
        games["BlowoutWin"] = (games["Margin"] >= 10).astype(float)
        return games

    def weighted_group_means(
        self,
        frame: pd.DataFrame,
        keys: list[str],
        columns: list[str],
        weights: pd.Series | np.ndarray,
        prefix: str,
    ) -> pd.DataFrame:
        """Summarize team performance with the selected game weights."""
        working = frame[keys].copy()
        working["_weight"] = np.asarray(weights, dtype=float)
        for column in columns:
            working[column] = pd.to_numeric(frame[column], errors="coerce") * working["_weight"]
        sums = working.groupby(keys, sort=False)[["_weight"] + columns].sum(min_count=1)
        output = pd.DataFrame(index=sums.index)
        for column in columns:
            output[f"{prefix}{column}"] = sums[column] / sums["_weight"].replace(0, np.nan)
        return output.reset_index()

    def build_basic_advanced_features(self, compact: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Summarize scoring margin, consistency, recent form, and schedule difficulty."""
        games = self.compact_team_games(compact)
        keys = ["Season", "TeamID"]
        base = (
            games.groupby(keys)
            .agg(
                Games=("Win", "size"), WinPct=("Win", "mean"), AvgPF=("PF", "mean"),
                AvgPA=("PA", "mean"), AvgMargin=("Margin", "mean"),
                MarginStd=("Margin", "std"), CloseWinPct=("CloseWin", "mean"),
                BlowoutWinPct=("BlowoutWin", "mean"),
            )
            .reset_index()
        )
        location = (
            games.pivot_table(index=keys, columns="Loc", values="Win", aggfunc="mean")
            .rename(columns={"H": "HomeWinPct", "A": "AwayWinPct", "N": "NeutralWinPct"})
            .reset_index()
        )
        base = base.merge(location, on=keys, how="left")
        base["MarginStd"] = base["MarginStd"].fillna(0)
        last_day = games.groupby("Season")["DayNum"].transform("max")
        recency = np.exp(-(last_day - games["DayNum"]) / 35.0)
        recent = self.weighted_group_means(
            games, keys, ["Win", "PF", "PA", "Margin"], recency, "Recent_"
        )
        last_30 = games[games["DayNum"] >= last_day - 30]
        last_30 = (
            last_30.groupby(keys)
            .agg(
                Last30Games=("Win", "size"), Last30WinPct=("Win", "mean"),
                Last30Margin=("Margin", "mean"),
            )
            .reset_index()
        )
        base = base.merge(recent, on=keys, how="left").merge(last_30, on=keys, how="left")
        opponent_lookup = base[["Season", "TeamID", "WinPct", "AvgMargin"]].rename(
            columns={"TeamID": "OppID", "WinPct": "OppWinPct", "AvgMargin": "OppAvgMargin"}
        )
        schedule_games = games.merge(opponent_lookup, on=["Season", "OppID"], how="left")
        schedule = (
            schedule_games.groupby(keys)
            .agg(OppWinPct=("OppWinPct", "mean"), OppAvgMargin=("OppAvgMargin", "mean"))
            .reset_index()
        )
        base = base.merge(schedule, on=keys, how="left")
        opponent_opponent_lookup = base[["Season", "TeamID", "OppWinPct"]].rename(
            columns={"TeamID": "OppID", "OppWinPct": "OppOppWinPct"}
        )
        opponent_opponent_games = games.merge(
            opponent_opponent_lookup, on=["Season", "OppID"], how="left"
        )
        opponent_opponent = (
            opponent_opponent_games.groupby(keys)["OppOppWinPct"].mean().reset_index()
        )
        base = base.merge(opponent_opponent, on=keys, how="left")
        base["RPIProxy"] = (
            0.25 * base["WinPct"] + 0.50 * base["OppWinPct"] + 0.25 * base["OppOppWinPct"]
        )
        return base, games

    def game_orientation_arrays(self, games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Represent winners, losers, and venue effects for opponent-adjusted ratings."""
        team_a = np.minimum(games["WTeamID"].to_numpy(int), games["LTeamID"].to_numpy(int))
        team_b = np.maximum(games["WTeamID"].to_numpy(int), games["LTeamID"].to_numpy(int))
        a_is_winner = team_a == games["WTeamID"].to_numpy(int)
        margin = np.where(
            a_is_winner,
            games["WScore"].to_numpy(float) - games["LScore"].to_numpy(float),
            games["LScore"].to_numpy(float) - games["WScore"].to_numpy(float),
        )
        winner_location = games["WLoc"].astype(str).to_numpy()
        location = np.where(
            winner_location == "N",
            0.0,
            np.where(
                a_is_winner,
                np.where(winner_location == "H", 1.0, -1.0),
                np.where(winner_location == "H", -1.0, 1.0),
            ),
        )
        return team_a, team_b, margin, location

    def adjusted_margin_and_bt(self, compact: pd.DataFrame) -> pd.DataFrame:
        """Estimate team strength from scoring margins and head-to-head outcomes."""
        records: list[tuple[int, int, float, float, float]] = []
        for season, games in compact.groupby("Season"):
            teams = np.sort(np.unique(np.r_[games["WTeamID"], games["LTeamID"]])).astype(int)
            index = {team: position for position, team in enumerate(teams)}
            team_a, team_b, margin, location = self.game_orientation_arrays(games)
            row = np.arange(len(games))
            matrix = sparse.coo_matrix(
                (
                    np.r_[np.ones(len(games)), -np.ones(len(games)), location],
                    (
                        np.r_[row, row, row],
                        np.r_[
                            [index[team] for team in team_a],
                            [index[team] for team in team_b],
                            np.full(len(games), len(teams)),
                        ],
                    ),
                ),
                shape=(len(games), len(teams) + 1),
            ).tocsr()
            recency = np.exp(-(games["DayNum"].max() - games["DayNum"].to_numpy(float)) / 55.0)
            all_margin = Ridge(alpha=10, fit_intercept=False, solver="lsqr").fit(
                matrix, np.clip(margin, -30, 30)
            )
            recent_margin = Ridge(alpha=10, fit_intercept=False, solver="lsqr").fit(
                matrix, np.clip(margin, -30, 30), sample_weight=recency
            )
            bradley_terry = LogisticRegression(
                C=0.35, fit_intercept=False, max_iter=1000, solver="liblinear",
                random_state=self.RANDOM_STATE,
            ).fit(matrix, (margin > 0).astype(int), sample_weight=np.sqrt(recency))
            values = np.c_[
                all_margin.coef_[: len(teams)],
                recent_margin.coef_[: len(teams)],
                bradley_terry.coef_[0, : len(teams)],
            ]
            values -= values.mean(axis=0, keepdims=True)
            records.extend(
                (int(season), int(team), float(v[0]), float(v[1]), float(v[2]))
                for team, v in zip(teams, values)
            )
        return pd.DataFrame(
            records,
            columns=["Season", "TeamID", "AdjMargin", "AdjMarginRecent", "BTStrength"],
        )

    def advanced_elo(self, compact: pd.DataFrame) -> pd.DataFrame:
        """Carry rating information across seasons while updating it with new game results."""
        records: list[tuple[int, int, float, float]] = []
        previous: dict[int, float] = {}
        for season, games in compact.sort_values(["Season", "DayNum"]).groupby("Season"):
            teams = set(games["WTeamID"].astype(int)) | set(games["LTeamID"].astype(int))
            reset = {team: 1500.0 for team in teams}
            carry = {
                team: 1500 + 0.65 * (previous.get(team, 1500) - 1500)
                for team in teams
            }
            for game in games.itertuples(index=False):
                winner, loser = int(game.WTeamID), int(game.LTeamID)
                home = 65 if game.WLoc == "H" else -65 if game.WLoc == "A" else 0
                margin = max(float(game.WScore - game.LScore), 1)
                for ratings, k_factor in ((reset, 20), (carry, 18)):
                    difference = ratings[winner] + home - ratings[loser]
                    expected = 1 / (1 + 10 ** (-difference / 400))
                    multiplier = ((margin + 3) ** 0.8) / (7.5 + 0.006 * abs(difference))
                    change = k_factor * multiplier * (1 - expected)
                    ratings[winner] += change
                    ratings[loser] -= change
            records.extend(
                (int(season), int(team), float(reset[team]), float(carry[team]))
                for team in teams
            )
            previous = carry
        return pd.DataFrame(records, columns=["Season", "TeamID", "EloReset", "EloCarry"])

    def detailed_team_games(self, results: pd.DataFrame) -> pd.DataFrame:
        """Calculate each team's possessions and efficiency from game box scores."""
        statistics = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]
        frames = []
        for winner_side in (True, False):
            team_prefix, opponent_prefix = (("W", "L") if winner_side else ("L", "W"))
            location = results["WLoc"] if winner_side else self.reverse_location(results["WLoc"])
            frame = pd.DataFrame(
                {
                    "Season": results["Season"].astype(int), "DayNum": results["DayNum"].astype(int),
                    "TeamID": results[f"{team_prefix}TeamID"].astype(int),
                    "OppID": results[f"{opponent_prefix}TeamID"].astype(int),
                    "Win": float(winner_side), "PtsFor": results[f"{team_prefix}Score"].astype(float),
                    "PtsAgainst": results[f"{opponent_prefix}Score"].astype(float), "Loc": location,
                }
            )
            for statistic in statistics:
                frame[statistic] = results[f"{team_prefix}{statistic}"].astype(float)
                frame[f"Opp{statistic}"] = results[f"{opponent_prefix}{statistic}"].astype(float)
            frames.append(frame)
        games = pd.concat(frames, ignore_index=True)
        team_possessions = games["FGA"] - games["OR"] + games["TO"] + 0.475 * games["FTA"]
        opponent_possessions = games["OppFGA"] - games["OppOR"] + games["OppTO"] + 0.475 * games["OppFTA"]
        games["Poss"] = 0.5 * (team_possessions + opponent_possessions).replace(0, np.nan)
        games["OffRtg"] = 100 * games["PtsFor"] / games["Poss"]
        games["DefRtg"] = 100 * games["PtsAgainst"] / games["Poss"]
        games["NetRtg"] = games["OffRtg"] - games["DefRtg"]
        games["Pace"] = games["Poss"]
        games["eFG"] = (games["FGM"] + 0.5 * games["FGM3"]) / games["FGA"].replace(0, np.nan)
        games["Opp_eFG"] = (games["OppFGM"] + 0.5 * games["OppFGM3"]) / games["OppFGA"].replace(0, np.nan)
        games["TOVPct"] = games["TO"] / games["Poss"]
        games["Opp_TOVPct"] = games["OppTO"] / games["Poss"]
        games["ORBPct"] = games["OR"] / (games["OR"] + games["OppDR"]).replace(0, np.nan)
        games["Opp_ORBPct"] = games["OppOR"] / (games["OppOR"] + games["DR"]).replace(0, np.nan)
        games["FTRate"] = games["FTM"] / games["FGA"].replace(0, np.nan)
        games["Opp_FTRate"] = games["OppFTM"] / games["OppFGA"].replace(0, np.nan)
        games["ThreePARate"] = games["FGA3"] / games["FGA"].replace(0, np.nan)
        games["Opp_ThreePARate"] = games["OppFGA3"] / games["OppFGA"].replace(0, np.nan)
        games["ThreePct"] = games["FGM3"] / games["FGA3"].replace(0, np.nan)
        games["Opp_ThreePct"] = games["OppFGM3"] / games["OppFGA3"].replace(0, np.nan)
        games["FTPct"] = games["FTM"] / games["FTA"].replace(0, np.nan)
        games["Opp_FTPct"] = games["OppFTM"] / games["OppFTA"].replace(0, np.nan)
        games["AstRate"] = games["Ast"] / games["FGM"].replace(0, np.nan)
        games["Opp_AstRate"] = games["OppAst"] / games["OppFGM"].replace(0, np.nan)
        games["StlRate"] = games["Stl"] / games["Poss"]
        games["Opp_StlRate"] = games["OppStl"] / games["Poss"]
        games["BlkRate"] = games["Blk"] / (games["OppFGA"] - games["OppFGA3"]).replace(0, np.nan)
        games["Opp_BlkRate"] = games["OppBlk"] / (games["FGA"] - games["FGA3"]).replace(0, np.nan)
        return games

    def detailed_advanced_aggregates(self, detailed: pd.DataFrame) -> pd.DataFrame:
        """Summarize shooting, turnover, and rebounding rates across a team's season."""
        games = self.detailed_team_games(detailed)
        keys = ["Season", "TeamID"]
        columns = [
            "OffRtg", "DefRtg", "NetRtg", "Pace", "eFG", "Opp_eFG", "TOVPct",
            "Opp_TOVPct", "ORBPct", "Opp_ORBPct", "FTRate", "Opp_FTRate",
            "ThreePARate", "Opp_ThreePARate", "ThreePct", "Opp_ThreePct", "FTPct",
            "Opp_FTPct", "AstRate", "Opp_AstRate", "StlRate", "Opp_StlRate",
            "BlkRate", "Opp_BlkRate",
        ]
        aggregate = games.groupby(keys)[columns].mean().reset_index()
        aggregate = aggregate.rename(columns={column: f"Raw_{column}" for column in columns})
        last_day = games.groupby("Season")["DayNum"].transform("max")
        weights = np.exp(-(last_day - games["DayNum"]) / 35.0)
        recent = self.weighted_group_means(games, keys, columns, weights, "Rec_")
        return aggregate.merge(recent, on=keys, how="left")

    def adjusted_efficiency(self, detailed: pd.DataFrame) -> pd.DataFrame:
        """Separate offensive and defensive strength while accounting for the opponents faced."""
        records: list[tuple[int, int, float, float, float]] = []
        for season, games in detailed.groupby("Season"):
            teams = np.sort(np.unique(np.r_[games["WTeamID"], games["LTeamID"]])).astype(int)
            index = {team: position for position, team in enumerate(teams)}
            winner_possessions = games["WFGA"] - games["WOR"] + games["WTO"] + 0.475 * games["WFTA"]
            loser_possessions = games["LFGA"] - games["LOR"] + games["LTO"] + 0.475 * games["LFTA"]
            possessions = (0.5 * (winner_possessions + loser_possessions)).replace(0, np.nan).to_numpy(float)
            target = np.r_[
                100 * games["WScore"].to_numpy(float) / possessions,
                100 * games["LScore"].to_numpy(float) / possessions,
            ]
            offense = np.r_[games["WTeamID"].to_numpy(int), games["LTeamID"].to_numpy(int)]
            defense = np.r_[games["LTeamID"].to_numpy(int), games["WTeamID"].to_numpy(int)]
            row = np.arange(2 * len(games))
            matrix = sparse.coo_matrix(
                (
                    np.r_[np.ones(2 * len(games)), -np.ones(2 * len(games))],
                    (
                        np.r_[row, row],
                        np.r_[
                            [index[team] for team in offense],
                            [len(teams) + index[team] for team in defense],
                        ],
                    ),
                ),
                shape=(2 * len(games), 2 * len(teams)),
            ).tocsr()
            days = np.r_[games["DayNum"].to_numpy(float), games["DayNum"].to_numpy(float)]
            weights = np.exp(-(days.max() - days) / 45.0)
            model = Ridge(alpha=20, fit_intercept=True, solver="lsqr").fit(
                matrix, target, sample_weight=weights
            )
            offense_rating = model.coef_[: len(teams)]
            defense_rating = model.coef_[len(teams) :]
            offense_rating -= offense_rating.mean()
            defense_rating -= defense_rating.mean()
            records.extend(
                (
                    int(season), int(team), float(offense_value), float(defense_value),
                    float(offense_value + defense_value),
                )
                for team, offense_value, defense_value in zip(teams, offense_rating, defense_rating)
            )
        return pd.DataFrame(
            records, columns=["Season", "TeamID", "AdjOff", "AdjDef", "AdjNetEff"]
        )

    def build_advanced_team_features(self, division: str) -> pd.DataFrame:
        """Combine opponent-adjusted ratings, efficiency, seeds, and ranking signals."""
        compact = self.raw[division]["regular_compact"]
        detailed = self.raw[division]["regular_detailed"]
        compact = compact[compact["Season"] >= self.MODERN_START[division]].copy()
        detailed = detailed[detailed["Season"] >= self.MODERN_START[division]].copy()
        base, team_games = self.build_basic_advanced_features(compact)
        ratings = self.adjusted_margin_and_bt(compact)
        features = (
            base.merge(ratings, on=["Season", "TeamID"], how="left")
            .merge(self.advanced_elo(compact), on=["Season", "TeamID"], how="left")
            .merge(self.detailed_advanced_aggregates(detailed), on=["Season", "TeamID"], how="left")
            .merge(self.adjusted_efficiency(detailed), on=["Season", "TeamID"], how="left")
        )
        opponent_rating = ratings[["Season", "TeamID", "AdjMargin"]].rename(
            columns={"TeamID": "OppID", "AdjMargin": "OppAdjMargin"}
        )
        quality_games = team_games.merge(opponent_rating, on=["Season", "OppID"], how="left")
        quality_games["TopOpponent"] = (quality_games["OppAdjMargin"] >= 5).astype(float)
        quality_games["TopWin"] = np.where(
            quality_games["TopOpponent"] > 0, quality_games["Win"], np.nan
        )
        quality_games["TopMargin"] = np.where(
            quality_games["TopOpponent"] > 0, quality_games["Margin"], np.nan
        )
        quality = (
            quality_games.groupby(["Season", "TeamID"])
            .agg(
                AvgOppAdjMargin=("OppAdjMargin", "mean"), TopGames=("TopOpponent", "sum"),
                TopWinPct=("TopWin", "mean"), TopAvgMargin=("TopMargin", "mean"),
            )
            .reset_index()
        )
        features = features.merge(quality, on=["Season", "TeamID"], how="left")
        seeds = self.raw[division]["seeds"][["Season", "TeamID", "Seed"]].copy()
        seeds["SeedNum"] = self.numeric_seed(seeds["Seed"])
        seeds["PlayIn"] = (seeds["Seed"].str.len() > 3).astype(float)
        features = features.merge(
            seeds[["Season", "TeamID", "SeedNum", "PlayIn"]],
            on=["Season", "TeamID"], how="left",
        )
        if division == "M":
            features = features.merge(self.advanced_massey, on=["Season", "TeamID"], how="left")
        features["Division"] = division
        return features

    def advanced_numeric_columns(self, features: pd.DataFrame) -> list[str]:
        """Select team statistics, excluding identifiers, as candidate model features."""
        return [
            column
            for column in features.columns
            if column not in {"Season", "TeamID", "Division"}
            and pd.api.types.is_numeric_dtype(features[column])
        ]

    def make_advanced_matchup_features(
        self,
        matchups: pd.DataFrame, team_features: pd.DataFrame, columns: list[str]
    ) -> pd.DataFrame:
        """Construct team differences and interactions to describe a tournament matchup."""
        keys = ["Season", "Division"]
        left = team_features[keys + ["TeamID"] + columns].rename(
            columns={"TeamID": "TeamA", **{c: f"A_{c}" for c in columns}}
        )
        right = team_features[keys + ["TeamID"] + columns].rename(
            columns={"TeamID": "TeamB", **{c: f"B_{c}" for c in columns}}
        )
        merged = (
            matchups.merge(left, on=keys + ["TeamA"], how="left")
            .merge(right, on=keys + ["TeamB"], how="left")
        )
        output: dict[str, pd.Series] = {}
        for column in columns:
            a = pd.to_numeric(merged[f"A_{column}"], errors="coerce")
            b = pd.to_numeric(merged[f"B_{column}"], errors="coerce")
            output[f"{column}Diff"] = a - b
        nonlinear = [
            "SeedNum", "MasseyMedian", "MasseyMean", "TopRankMedian", "TopRankMean",
            "Rank_POM", "Rank_MOR", "Rank_WLK", "AdjMargin", "AdjMarginRecent",
            "BTStrength", "EloCarry", "AdjNetEff",
        ]
        for column in nonlinear:
            if f"A_{column}" not in merged:
                continue
            a = pd.to_numeric(merged[f"A_{column}"], errors="coerce")
            b = pd.to_numeric(merged[f"B_{column}"], errors="coerce")
            if "Rank" in column or "Massey" in column or column == "SeedNum":
                output[f"{column}SqrtDiff"] = np.sqrt(np.clip(a, 0, None)) - np.sqrt(np.clip(b, 0, None))
            else:
                output[f"{column}SqrtDiff"] = (
                    np.sign(a) * np.sqrt(np.abs(a)) - np.sign(b) * np.sqrt(np.abs(b))
                )
            output[f"{column}SquareDiff"] = a.pow(2) - b.pow(2)
        context = ["SeedNum", "MasseyMedian", "TopRankMedian", "AdjMargin", "EloCarry", "AdjNetEff", "Raw_NetRtg"]
        for column in context:
            if f"A_{column}" not in merged:
                continue
            a = pd.to_numeric(merged[f"A_{column}"], errors="coerce")
            b = pd.to_numeric(merged[f"B_{column}"], errors="coerce")
            output[f"{column}PairMean"] = 0.5 * (a + b)
            output[f"{column}AbsDiff"] = (a - b).abs()
        return pd.DataFrame(output, index=merged.index)

    def build_strength_features(self):
        """Prepare the feature sets for logistic-regression and tree-based strength models."""

        self.status("Building opponent-adjusted advanced team features")

        self.advanced_team_feature_frame = pd.concat(
            [self.build_advanced_team_features("M"), self.build_advanced_team_features("W")],
            ignore_index=True,
            sort=False,
        )

        self.advanced_games = {
            division: self.canonical_tournament_rows(division, self.MODERN_START[division])
            for division in ("M", "W")
        }

        self.advanced_design: dict[str, dict[str, object]] = {}

        for self.division in ("M", "W"):
            self.team_features = self.advanced_team_feature_frame[
                self.advanced_team_feature_frame["Division"] == self.division
            ].copy()
            self.columns = [
                column for column in self.advanced_numeric_columns(self.team_features)
                if self.team_features[column].notna().mean() >= 0.05
            ]
            self.games = self.advanced_games[self.division]
            self.forward = self.make_advanced_matchup_features(self.games, self.team_features, self.columns)
            self.reverse = self.make_advanced_matchup_features(self.reverse_matchups(self.games), self.team_features, self.columns)
            self.all_difference_columns = [
                column for column in self.forward.columns
                if not column.endswith("PairMean") and not column.endswith("AbsDiff")
            ]
            self.lean_tokens = [
                "Seed", "AdjMarginRecent", "BTStrength", "EloCarry", "AdjNetEff",
                "TopRankMedian", "MasseyMedian", "Rank_POM", "Rank_MOR", "Rank_WLK",
            ]
            self.lean_columns = [
                column for column in self.all_difference_columns
                if any(token in column for token in self.lean_tokens)
            ]
            self.advanced_design[self.division] = {
                "team_features": self.team_features,
                "team_columns": self.columns,
                "games": self.games,
                "forward": self.forward,
                "reverse": self.reverse,
                "lean_columns": self.lean_columns,
            }

    def build_massey_percentile_features(self, data_dir: Path) -> pd.DataFrame:
        """Normalize each ranking system and aggregate a robust pre-tournament consensus."""
        massey = pd.read_csv(data_dir / "MMasseyOrdinals.csv")
        latest = (
            massey.loc[massey["RankingDayNum"] <= 133]
            .sort_values("RankingDayNum")
            .groupby(["Season", "SystemName", "TeamID"], as_index=False)
            .tail(1)
            .copy()
        )
        maximum_rank = latest.groupby(
            ["Season", "SystemName"]
        )["OrdinalRank"].transform("max")
        latest["RankPct"] = (
            latest["OrdinalRank"].astype(float) - 0.5
        ) / maximum_rank.clip(lower=1)
        latest["LogRank"] = np.log1p(latest["OrdinalRank"].astype(float))

        aggregate = (
            latest.groupby(["Season", "TeamID"])
            .agg(
                MasseyPctMedian=("RankPct", "median"),
                MasseyPctMean=("RankPct", "mean"),
                MasseyPctStd=("RankPct", "std"),
                MasseyPctBest=("RankPct", "min"),
                MasseyPctWorst=("RankPct", "max"),
                MasseyLogMedian=("LogRank", "median"),
                MasseyCoverage=("RankPct", "size"),
            )
            .reset_index()
        )
        trimmed = (
            latest.groupby(["Season", "TeamID"])["RankPct"]
            .agg(
                lambda values: float(
                    trim_mean(np.asarray(values.dropna(), dtype=float), 0.10)
                )
            )
            .rename("MasseyPctTrimMean")
            .reset_index()
        )
        return aggregate.merge(trimmed, on=["Season", "TeamID"], how="left")

    def build_conference_strength(
        self,
        division: str,
        alpha: float = 20.0,
    ) -> pd.DataFrame:
        """Estimate conference strength from regular-season nonconference scoring margins."""
        compact = self.raw[division]["regular_compact"]
        conferences = pd.read_csv(self.DATA_DIR / f"{division}TeamConferences.csv")
        records: list[tuple[int, str, float, int]] = []

        for season, season_games in compact.groupby("Season", sort=True):
            mapping = conferences.loc[
                conferences["Season"].eq(season),
                ["TeamID", "ConfAbbrev"],
            ]
            team_to_conference = dict(
                zip(
                    mapping["TeamID"].astype(int),
                    mapping["ConfAbbrev"].astype(str),
                )
            )

            team_a, team_b, margin, location = self.game_orientation_arrays(
                season_games
            )
            conference_a = np.array(
                [
                    team_to_conference.get(int(team_id), "UNK")
                    for team_id in team_a
                ],
                dtype=object,
            )
            conference_b = np.array(
                [
                    team_to_conference.get(int(team_id), "UNK")
                    for team_id in team_b
                ],
                dtype=object,
            )
            nonconference = conference_a != conference_b
            if int(nonconference.sum()) < 5:
                continue

            conference_a = conference_a[nonconference]
            conference_b = conference_b[nonconference]
            response = np.clip(margin[nonconference], -30.0, 30.0)
            location = location[nonconference]
            unique_conferences = np.sort(
                np.unique(np.r_[conference_a, conference_b])
            )
            conference_index = {
                name: index
                for index, name in enumerate(unique_conferences)
            }
            row = np.arange(len(response))
            design = sparse.coo_matrix(
                (
                    np.r_[
                        np.ones(len(response)),
                        -np.ones(len(response)),
                        location,
                    ],
                    (
                        np.r_[row, row, row],
                        np.r_[
                            [
                                conference_index[name]
                                for name in conference_a
                            ],
                            [
                                conference_index[name]
                                for name in conference_b
                            ],
                            np.full(
                                len(response),
                                len(unique_conferences),
                            ),
                        ],
                    ),
                ),
                shape=(
                    len(response),
                    len(unique_conferences) + 1,
                ),
            ).tocsr()
            model = Ridge(
                alpha=alpha,
                fit_intercept=False,
                solver="lsqr",
            ).fit(design, response)
            strengths = model.coef_[: len(unique_conferences)]
            strengths -= strengths.mean()
            counts = pd.Series(
                np.r_[conference_a, conference_b]
            ).value_counts()

            records.extend(
                (
                    int(season),
                    str(conference),
                    float(strength),
                    int(counts.get(conference, 0)),
                )
                for conference, strength in zip(
                    unique_conferences,
                    strengths,
                )
            )

        return pd.DataFrame(
            records,
            columns=[
                "Season",
                "ConfAbbrev",
                "ConferenceStrength",
                "ConferenceNCGames",
            ],
        )

    def add_conference_context(
        self,
        team_features: pd.DataFrame,
        division: str,
        conference_strength: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add conference strength and depth to each team's tournament features."""
        conferences = pd.read_csv(
            self.DATA_DIR / f"{division}TeamConferences.csv"
        )
        enriched = (
            team_features.merge(
                conferences[["Season", "TeamID", "ConfAbbrev"]],
                on=["Season", "TeamID"],
                how="left",
            )
            .merge(
                conference_strength,
                on=["Season", "ConfAbbrev"],
                how="left",
            )
        )

        def top_four_average(values: pd.Series) -> float:
            """Summarize the strength of a conference's leading teams."""
            clean = np.sort(
                np.asarray(values.dropna(), dtype=float)
            )
            if len(clean) == 0:
                return np.nan
            return float(
                np.mean(clean[-min(4, len(clean)) :])
            )

        context = (
            enriched.groupby(["Season", "ConfAbbrev"])
            .agg(
                ConfAvgAdjMargin=("AdjMargin", "mean"),
                ConfMedianAdjMargin=("AdjMargin", "median"),
                ConfTop4AdjMargin=(
                    "AdjMargin",
                    top_four_average,
                ),
                ConfTeams=("TeamID", "nunique"),
            )
            .reset_index()
        )
        return enriched.merge(
            context,
            on=["Season", "ConfAbbrev"],
            how="left",
        )

    def build_context_features(self):
        """Combine ranking consensus and conference context for an additional strength expert."""

        self.status("Building V4 percentile consensus and conference context")

        self.massey_percentiles = self.build_massey_percentile_features(self.DATA_DIR)

        self.men_conference_strength = self.build_conference_strength(
            "M",
            alpha=20.0,
        )

        self.men_team_base = self.advanced_design["M"]["team_features"].copy()

        self.men_team_plus = self.men_team_base.merge(
            self.massey_percentiles,
            on=["Season", "TeamID"],
            how="left",
        )

        self.men_team_context = self.add_conference_context(
            self.men_team_plus,
            "M",
            self.men_conference_strength,
        )

        self.MASSEY_PERCENTILE_TEAM_COLUMNS = [
            "MasseyPctMedian",
            "MasseyPctMean",
            "MasseyPctStd",
            "MasseyPctBest",
            "MasseyPctWorst",
            "MasseyLogMedian",
            "MasseyCoverage",
            "MasseyPctTrimMean",
        ]

        self.CONFERENCE_TEAM_COLUMNS = [
            "ConferenceStrength",
            "ConferenceNCGames",
            "ConfAvgAdjMargin",
            "ConfMedianAdjMargin",
            "ConfTop4AdjMargin",
            "ConfTeams",
        ]

        self.men_team_columns_v4 = list(
            dict.fromkeys(
                self.advanced_design["M"]["team_columns"]
                + self.MASSEY_PERCENTILE_TEAM_COLUMNS
                + self.CONFERENCE_TEAM_COLUMNS
            )
        )

        self.men_games = self.advanced_design["M"]["games"]

        self.men_forward_v4 = self.make_advanced_matchup_features(
            self.men_games,
            self.men_team_context,
            self.men_team_columns_v4,
        )

        self.men_reverse_v4 = self.make_advanced_matchup_features(
            self.reverse_matchups(self.men_games),
            self.men_team_context,
            self.men_team_columns_v4,
        )

        self.MASSEY_PERCENTILE_MATCHUP_COLUMNS = [
            f"{column}Diff"
            for column in self.MASSEY_PERCENTILE_TEAM_COLUMNS
            if f"{column}Diff" in self.men_forward_v4.columns
        ]

        self.CONFERENCE_MATCHUP_COLUMNS = [
            f"{column}Diff"
            for column in self.CONFERENCE_TEAM_COLUMNS
            if f"{column}Diff" in self.men_forward_v4.columns
        ]

        self.MEN_V4_QUALITY_COLUMNS = list(
            dict.fromkeys(
                self.MEN_QUALITY_COLUMNS
                + self.MASSEY_PERCENTILE_MATCHUP_COLUMNS
                + self.CONFERENCE_MATCHUP_COLUMNS
            )
        )

        print(
            f"V4 men's context: {len(self.MEN_V4_QUALITY_COLUMNS)} "
            f"compact matchup features"
        )

    def build_v5_program_wins10(
        self,
        division_data: dict[str, pd.DataFrame],
        season_team_rows: pd.DataFrame,
    ) -> pd.DataFrame:
        """Count tournament wins from the ten preceding seasons to describe program history."""
        tournament_results = division_data["tourney"][
            ["Season", "WTeamID"]
        ].copy()
        season_wins = (
            tournament_results.groupby(
                ["Season", "WTeamID"]
            )
            .size()
            .rename("Wins")
            .reset_index()
            .rename(columns={"WTeamID": "TeamID"})
        )

        output = []
        unique_rows = season_team_rows[
            ["Season", "TeamID"]
        ].drop_duplicates()
        for season, group in unique_rows.groupby(
            "Season",
            sort=True,
        ):
            season = int(season)
            prior = season_wins.loc[
                season_wins["Season"].between(
                    season - 10,
                    season - 1,
                )
            ]
            prior_wins = (
                prior.groupby("TeamID")["Wins"].sum()
                if len(prior)
                else pd.Series(dtype=float)
            )
            frame = group.copy()
            frame["ProgWins10"] = (
                frame["TeamID"]
                .map(prior_wins)
                .fillna(0.0)
                .astype(float)
            )
            output.append(frame)

        return pd.concat(
            output,
            ignore_index=True,
        )

    def add_v5_analytics_consensus(
        self,
        team_features: pd.DataFrame,
        division: str,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Compare analytics-based strength with committee seeds and include program history."""
        frame = team_features.copy()
        metric_directions = {
            "AdjMargin": 1,
            "BTStrength": 1,
            "EloCarry": 1,
            "AdjNetEff": 1,
            "Raw_NetRtg": 1,
            "WinPct": 1,
        }
        if division == "M":
            # These two columns are rank percentiles where lower is stronger.
            metric_directions.update(
                {
                    "MasseyPctMedian": -1,
                    "MasseyPctTrimMean": -1,
                }
            )

        strength_percentiles = []
        for column, direction in metric_directions.items():
            if column not in frame:
                continue
            output_column = f"{column}StrengthPct"
            values = pd.to_numeric(
                frame[column],
                errors="coerce",
            )
            if direction > 0:
                frame[output_column] = (
                    values.groupby(frame["Season"])
                    .rank(
                        pct=True,
                        method="average",
                    )
                )
            else:
                within_season_rank = (
                    values.groupby(frame["Season"])
                    .rank(
                        pct=True,
                        method="average",
                    )
                )
                within_season_count = (
                    values.groupby(frame["Season"])
                    .transform("count")
                )
                frame[output_column] = (
                    1.0
                    - within_season_rank
                    + 1.0 / within_season_count
                ).clip(0.0, 1.0)
            strength_percentiles.append(
                output_column
            )

        # Win percentage is deliberately excluded from the consensus because
        # adjusted efficiency and schedule-aware ratings already contain a more
        # informative version of that signal.
        analytic_columns = [
            column
            for column in strength_percentiles
            if not column.startswith("WinPct")
        ]
        frame["AnalyticsConsensus"] = (
            frame[analytic_columns]
            .median(
                axis=1,
                skipna=True,
            )
        )
        frame["SeedStrengthPct"] = (
            17.0
            - pd.to_numeric(
                frame["SeedNum"],
                errors="coerce",
            )
        ) / 16.0
        frame["CommitteeResidual"] = (
            frame["AnalyticsConsensus"]
            - frame["SeedStrengthPct"]
        )
        return frame, analytic_columns

    def build_seed_history_features(self):
        """Prepare seed disagreement and program-history features for the men's expert."""

        self.V5_REPORT_SEASONS = list(self.REPORT_SEASONS)

        self.V5_BLEND_CONFIG = {
            "window": 3,
            "half_life": 1.5,
            "prior_weight": 0.65,
            "ridge": 0.002,
            "bounds": (0.30, 0.75),
            "minimum_seasons": 2,
        }

        self.V5_TEMPERATURE_CONFIG = {
            "window": 2,
            "half_life": 1.0,
            "regularization": 0.02,
            "bounds": (0.90, 1.15),
            "minimum_seasons": 2,
        }

        self.men_v5_program_history = (
            self.build_v5_program_wins10(
                self.raw["M"],
                self.men_team_context,
            )
        )

        self.men_team_v5 = (
            self.men_team_context.merge(
                self.men_v5_program_history,
                on=["Season", "TeamID"],
                how="left",
                validate="one_to_one",
            )
        )

        self.men_team_v5["ProgWins10"] = (
            self.men_team_v5["ProgWins10"]
            .fillna(0.0)
        )

        (
            self.men_team_v5,
            self.MEN_V5_ANALYTICS_COLUMNS,
        ) = self.add_v5_analytics_consensus(
            self.men_team_v5,
            "M",
        )

        self.MEN_V5_TEAM_COLUMNS = list(
            self.men_team_columns_v4
        )

        for self.column in [
            "ProgWins10",
            "AnalyticsConsensus",
            "CommitteeResidual",
        ]:
            if self.column not in self.MEN_V5_TEAM_COLUMNS:
                self.MEN_V5_TEAM_COLUMNS.append(self.column)

        self.men_forward_v5 = (
            self.make_advanced_matchup_features(
                self.men_games,
                self.men_team_v5,
                self.MEN_V5_TEAM_COLUMNS,
            )
        )

        self.men_reverse_v5 = (
            self.make_advanced_matchup_features(
                self.reverse_matchups(self.men_games),
                self.men_team_v5,
                self.MEN_V5_TEAM_COLUMNS,
            )
        )

        self.MEN_V5_CANDIDATE_COLUMNS = list(
            dict.fromkeys(
                self.MEN_V4_QUALITY_COLUMNS
                + [
                    "AnalyticsConsensusDiff",
                    "CommitteeResidualDiff",
                    "ProgWins10Diff",
                ]
            )
        )

        self.missing_v5_columns = [
            column
            for column in self.MEN_V5_CANDIDATE_COLUMNS
            if column not in self.men_forward_v5
        ]

        assert not self.missing_v5_columns, (
            "Missing V5 candidate features: "
            f"{self.missing_v5_columns}"
        )

        self.status(
            "Built V5 program-history and "
            "committee-residual features"
        )

        print(
            pd.Series(
                {
                    "Candidate features": len(
                        self.MEN_V5_CANDIDATE_COLUMNS
                    ),
                    "Strength inputs in consensus": len(
                        self.MEN_V5_ANALYTICS_COLUMNS
                    ),
                    "Men's team-season rows": len(
                        self.men_team_v5
                    ),
                    "Program-history leakage check": (
                        "season s uses only s-10 through s-1"
                    ),
                }
            ).to_string()
        )
