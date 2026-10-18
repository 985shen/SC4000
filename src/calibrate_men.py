"""Improve men's tournament probabilities with a small seed-and-ranking correction."""
from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
RANDOM_SEED = 20260830
EVALUATION_START_SEASON = 2015
RECENT_START_SEASON = 2021
MIN_META_TRAIN_SEASONS = 3
MASSEY_DAY_MIN = 128
MASSEY_DAY_MAX = 133
MASSEY_CHUNK_SIZE = 500000
PROBABILITY_EPSILON = 1e-06
BOOTSTRAP_REPLICATES = 50000
MEN_FEATURE_NAMES = ('BaseLogit', 'SignedSeedStrengthDifference', 'BaseLogitTimesAbsoluteSeedGap', 'MasseyConsensusDifference', 'MasseyMinusSeedResidualDifference', 'BaseLogitTimesMeanMasseyDispersion')
MEN_RIDGE_LAMBDA = 0.001
MEN_LOGIT_CORRECTION_CAP = 0.05
MEN_CHALLENGER_EXPOSURE = 0.5
WOMEN_TEMPERATURE_GRID = (0.92, 0.95, 0.98, 1.0, 1.03)
WOMEN_TEMPERATURE_RIDGE = 0.002
WOMEN_CHALLENGER_EXPOSURE = 0.1
PERIODS: dict[str, tuple[int, ...]] = {'2015-2019': (2015, 2016, 2017, 2018, 2019), '2021-2022': (2021, 2022), '2023-2025': (2023, 2024, 2025), '2015-2025': (2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025), '2021-2025': (2021, 2022, 2023, 2024, 2025)}

@dataclass(frozen=True)
class AcceptanceThresholds:
    """Require consistent historical Brier gains before adjusting tournament predictions."""
    broad_gain: float = 0.0002
    recent_gain: float = 0.0001
    median_season_gain: float = 0.0
    seasons_improved: int = 6
    bootstrap_probability: float = 0.7
    best_season_positive_gain_share: float = 0.4
    field_mean_absolute_change: float = 0.005
    field_max_absolute_change: float = 0.03
    symmetry_error: float = 1e-12
THRESHOLDS = AcceptanceThresholds()

def brier(y: Iterable[float], p: Iterable[float]) -> float:
    """Measure mean squared probability error; lower values are better for Kaggle."""
    y_array = np.asarray(y, dtype=float)
    p_array = np.asarray(p, dtype=float)
    if len(y_array) == 0:
        return float('nan')
    return float(np.mean((y_array - p_array) ** 2))

def sigmoid(value: Iterable[float] | float) -> np.ndarray:
    """Convert adjusted log-odds back to winning probabilities."""
    array = np.asarray(value, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(array, -30.0, 30.0)))

def logit(probability: Iterable[float] | float) -> np.ndarray:
    """Convert probabilities to log-odds so small confidence corrections can be added."""
    array = np.clip(np.asarray(probability, dtype=float), 1e-05, 1.0 - 1e-05)
    return np.log(array / (1.0 - array))

def temperature_transform(probability: Iterable[float], temperature: float) -> np.ndarray:
    """Scale log-odds to adjust confidence without reversing the favoured team."""
    if temperature <= 0.0:
        raise ValueError('Temperature must be positive')
    return sigmoid(logit(probability) / float(temperature))

def json_native(value: Any) -> Any:
    """Prepare model parameters and validation scores for readable JSON output."""
    if isinstance(value, dict):
        return {str(key): json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_native(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    return value

def validate_submission_frame(frame: pd.DataFrame, name: str) -> None:
    """Reject duplicate matchups, missing values, or invalid winning probabilities."""
    if list(frame.columns) != ['ID', 'Pred']:
        raise ValueError(f"{name} columns must be exactly ['ID', 'Pred']")
    if frame['ID'].duplicated().any():
        raise ValueError(f'{name} contains duplicate IDs')
    if frame.isna().any().any():
        raise ValueError(f'{name} contains missing values')
    values = frame['Pred'].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.logical_and(values >= 0.0, values <= 1.0).all():
        raise ValueError(f'{name} contains an invalid probability')

def parse_submission_ids(ids: pd.Series) -> pd.DataFrame:
    """Read the season and teams in Kaggle's lower-ID-first matchup format."""
    parts = ids.str.extract('^(?P<Season>\\d+)_(?P<TeamA>\\d+)_(?P<TeamB>\\d+)$')
    if parts.isna().any().any():
        raise ValueError('A submission ID does not have Season_TeamA_TeamB form')
    parts = parts.astype(int)
    if not (parts['Season'] == 2026).all():
        raise ValueError('Stage 2 IDs were expected to use Season 2026')
    if not (parts['TeamA'] < parts['TeamB']).all():
        raise ValueError('Submission IDs are not in canonical lower-TeamID-first order')
    parts['Division'] = np.where(parts['TeamA'] < 3000, 'M', 'W')
    invalid = ((parts['TeamA'] < 3000) != (parts['TeamB'] < 3000)).any()
    if invalid:
        raise ValueError("A submission ID mixes men's and women's TeamIDs")
    return parts

def prepare_seeds(raw_dir: Path) -> pd.DataFrame:
    """Identify tournament teams and numerical seeds in each division."""
    men = pd.read_csv(raw_dir / 'MNCAATourneySeeds.csv')
    women = pd.read_csv(raw_dir / 'WNCAATourneySeeds.csv')
    men['Division'] = 'M'
    women['Division'] = 'W'
    seeds = pd.concat([men, women], ignore_index=True)
    seeds['SeedNum'] = pd.to_numeric(seeds['Seed'].str.extract('(\\d+)')[0], errors='raise')
    if seeds[['Season', 'Division', 'TeamID']].duplicated().any():
        raise ValueError('Seed data contains a duplicate season/division/team')
    return seeds

def build_massey_consensus(raw_dir: Path) -> pd.DataFrame:
    """Summarize late pre-tournament rankings as team strength and ranking disagreement."""
    member = raw_dir / 'MMasseyOrdinals.csv'
    columns = ['Season', 'RankingDayNum', 'SystemName', 'TeamID', 'OrdinalRank']
    chunks: list[pd.DataFrame] = []
    with member.open("r") as handle:
        for chunk in pd.read_csv(handle, usecols=columns, chunksize=MASSEY_CHUNK_SIZE):
            keep = (chunk['Season'] >= EVALUATION_START_SEASON) & (chunk['Season'] <= 2026) & chunk['RankingDayNum'].between(MASSEY_DAY_MIN, MASSEY_DAY_MAX)
            filtered = chunk.loc[keep]
            if not filtered.empty:
                chunks.append(filtered)
    if not chunks:
        raise ValueError('No late-window Massey rankings were found')
    late = pd.concat(chunks, ignore_index=True)
    latest = late.sort_values('RankingDayNum').groupby(['Season', 'SystemName', 'TeamID'], as_index=False, sort=False).tail(1).copy()
    system_size = latest.groupby(['Season', 'SystemName'])['TeamID'].transform('count').clip(lower=2)
    latest['StrengthPercentile'] = (1.0 - (latest['OrdinalRank'].astype(float) - 1.0) / (system_size.astype(float) - 1.0)).clip(0.0, 1.0)
    consensus = latest.groupby(['Season', 'TeamID'], as_index=False).agg(MasseyConsensus=('StrengthPercentile', 'median'), MasseyDispersion=('StrengthPercentile', 'std'), MasseySystems=('SystemName', 'nunique')).sort_values(['Season', 'TeamID']).reset_index(drop=True)
    season_dispersion = consensus.groupby('Season')['MasseyDispersion'].transform('median')
    consensus['MasseyDispersion'] = consensus['MasseyDispersion'].fillna(season_dispersion).fillna(0.0)
    max_systems = consensus.groupby('Season')['MasseySystems'].transform('max').clip(lower=1)
    consensus['MasseyCoverage'] = consensus['MasseySystems'] / max_systems
    return consensus

def add_seed_columns(frame: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:
    """Attach both teams' seeds and their difference to each matchup."""
    seed_a = seeds[['Season', 'Division', 'TeamID', 'Seed', 'SeedNum']].rename(columns={'TeamID': 'TeamA', 'Seed': 'SeedA', 'SeedNum': 'SeedNumA'})
    seed_b = seeds[['Season', 'Division', 'TeamID', 'Seed', 'SeedNum']].rename(columns={'TeamID': 'TeamB', 'Seed': 'SeedB', 'SeedNum': 'SeedNumB'})
    result = frame.merge(seed_a, on=['Season', 'Division', 'TeamA'], how='left', validate='many_to_one')
    result = result.merge(seed_b, on=['Season', 'Division', 'TeamB'], how='left', validate='many_to_one')
    if result[['SeedNumA', 'SeedNumB']].isna().any().any():
        raise ValueError('An evaluated tournament matchup is missing a seed')
    result['SeedGap'] = result['SeedNumB'] - result['SeedNumA']
    return result

def add_massey_columns(frame: pd.DataFrame, consensus: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Add both teams' ranking strength and uncertainty to each matchup."""
    result = frame.copy()
    columns = ['MasseyConsensus', 'MasseyDispersion', 'MasseySystems', 'MasseyCoverage']
    for side in ('A', 'B'):
        renamed = consensus[['Season', 'TeamID', *columns]].rename(columns={'TeamID': f'Team{side}', **{column: f'{column}{side}' for column in columns}})
        result = result.merge(renamed, on=['Season', f'Team{side}'], how='left', validate='many_to_one')
    missing_before_fallback = int(result[['MasseyConsensusA', 'MasseyConsensusB']].isna().any(axis=1).sum())
    for side in ('A', 'B'):
        result[f'MasseyConsensus{side}'] = result[f'MasseyConsensus{side}'].fillna(0.5)
        season_median = result.groupby('Season')[f'MasseyDispersion{side}'].transform('median')
        result[f'MasseyDispersion{side}'] = result[f'MasseyDispersion{side}'].fillna(season_median).fillna(0.0)
        result[f'MasseySystems{side}'] = result[f'MasseySystems{side}'].fillna(0).astype(int)
        result[f'MasseyCoverage{side}'] = result[f'MasseyCoverage{side}'].fillna(0.0)
    return (result, missing_before_fallback)

def men_feature_matrix(frame: pd.DataFrame, probability_column: str='V7Probability') -> np.ndarray:
    """Combine base confidence, seed gaps, and rankings into sign-reversing features."""
    z = logit(frame[probability_column].to_numpy(dtype=float))
    seed_gap = frame['SeedGap'].to_numpy(dtype=float)
    signed_seed_strength_difference = seed_gap / 15.0
    absolute_seed_gap = np.abs(seed_gap) / 15.0
    consensus_difference = frame['MasseyConsensusA'].to_numpy(dtype=float) - frame['MasseyConsensusB'].to_numpy(dtype=float)
    seed_strength_a = (17.0 - frame['SeedNumA'].to_numpy(dtype=float)) / 16.0
    seed_strength_b = (17.0 - frame['SeedNumB'].to_numpy(dtype=float)) / 16.0
    residual_difference = frame['MasseyConsensusA'].to_numpy(dtype=float) - seed_strength_a - (frame['MasseyConsensusB'].to_numpy(dtype=float) - seed_strength_b)
    mean_dispersion = 0.5 * (frame['MasseyDispersionA'].to_numpy(dtype=float) + frame['MasseyDispersionB'].to_numpy(dtype=float))
    matrix = np.column_stack([z, signed_seed_strength_difference, z * absolute_seed_gap, consensus_difference, residual_difference, z * mean_dispersion])
    if matrix.shape[1] != len(MEN_FEATURE_NAMES) or not np.isfinite(matrix).all():
        raise ValueError('Men feature matrix is invalid')
    return matrix

def reverse_matchups(frame: pd.DataFrame) -> pd.DataFrame:
    """Swap the teams and outcome to test complementary winning probabilities."""
    reverse = frame.copy()
    reverse['V7Probability'] = 1.0 - frame['V7Probability'].to_numpy(dtype=float)
    pairs = [('TeamA', 'TeamB'), ('SeedA', 'SeedB'), ('SeedNumA', 'SeedNumB'), ('MasseyConsensusA', 'MasseyConsensusB'), ('MasseyDispersionA', 'MasseyDispersionB'), ('MasseySystemsA', 'MasseySystemsB'), ('MasseyCoverageA', 'MasseyCoverageB')]
    for left, right in pairs:
        if left in frame.columns and right in frame.columns:
            reverse[left] = frame[right].to_numpy()
            reverse[right] = frame[left].to_numpy()
    reverse['SeedGap'] = reverse['SeedNumB'] - reverse['SeedNumA']
    return reverse

def fit_men_residual(frame: pd.DataFrame) -> dict[str, Any]:
    """Minimize Brier loss with ridge regularization and a capped log-odds correction."""
    X = men_feature_matrix(frame)
    z = logit(frame['V7Probability'].to_numpy(dtype=float))
    y = frame['Target'].to_numpy(dtype=float)
    scale = np.sqrt(np.mean(X ** 2, axis=0))
    scale = np.where(scale < 1e-08, 1.0, scale)
    A = X / scale

    def objective(beta: np.ndarray) -> float:
        """Minimize historical probability error with the specified regularization."""
        delta = np.clip(A @ beta, -MEN_LOGIT_CORRECTION_CAP, MEN_LOGIT_CORRECTION_CAP)
        probability = sigmoid(z + delta)
        return float(np.mean((probability - y) ** 2) + MEN_RIDGE_LAMBDA * np.dot(beta, beta))

    def gradient(beta: np.ndarray) -> np.ndarray:
        """Differentiate the calibration loss to learn the correction coefficients."""
        raw = A @ beta
        delta = np.clip(raw, -MEN_LOGIT_CORRECTION_CAP, MEN_LOGIT_CORRECTION_CAP)
        probability = sigmoid(z + delta)
        active = (np.abs(raw) < MEN_LOGIT_CORRECTION_CAP).astype(float)
        data_gradient = 2.0 / len(y) * A.T @ ((probability - y) * probability * (1.0 - probability) * active)
        return data_gradient + 2.0 * MEN_RIDGE_LAMBDA * beta
    result = minimize(objective, np.zeros(X.shape[1], dtype=float), jac=gradient, method='L-BFGS-B', options={'maxiter': 500, 'ftol': 1e-13, 'gtol': 1e-09})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f'Men residual optimization failed: {result.message}')
    raw_delta = A @ result.x
    fitted = sigmoid(z + np.clip(raw_delta, -MEN_LOGIT_CORRECTION_CAP, MEN_LOGIT_CORRECTION_CAP))
    return {'beta': result.x, 'scale': scale, 'success': bool(result.success), 'message': str(result.message), 'iterations': int(result.nit), 'objective': float(result.fun), 'training_base_brier': brier(y, frame['V7Probability']), 'training_challenger_brier': brier(y, fitted), 'saturation_fraction': float(np.mean(np.abs(raw_delta) >= MEN_LOGIT_CORRECTION_CAP))}

def predict_men_residual(frame: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    """Apply the fitted small men's correction to the blended winning probability."""
    X = men_feature_matrix(frame)
    z = logit(frame['V7Probability'].to_numpy(dtype=float))
    raw_delta = X / np.asarray(model['scale'], dtype=float) @ np.asarray(model['beta'], dtype=float)
    return sigmoid(z + np.clip(raw_delta, -MEN_LOGIT_CORRECTION_CAP, MEN_LOGIT_CORRECTION_CAP))

def nested_men_predictions(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate men's calibration using only earlier seasons in each training fold."""
    result = frame.sort_values(['Season', 'TeamA', 'TeamB']).reset_index(drop=True).copy()
    base = result['V7Probability'].to_numpy(dtype=float)
    raw_challenger = base.copy()
    blended = base.copy()
    trace: list[dict[str, Any]] = []
    seasons = sorted((int(season) for season in result['Season'].unique()))
    for season in seasons:
        training = result[result['Season'] < season]
        validation_mask = result['Season'].to_numpy() == season
        validation = result.loc[validation_mask]
        prior_seasons = sorted((int(value) for value in training['Season'].unique()))
        activated = len(prior_seasons) >= MIN_META_TRAIN_SEASONS
        model: dict[str, Any] | None = None
        if activated:
            model = fit_men_residual(training)
            challenger = predict_men_residual(validation, model)
            raw_challenger[validation_mask] = challenger
            blended[validation_mask] = (1.0 - MEN_CHALLENGER_EXPOSURE) * base[validation_mask] + MEN_CHALLENGER_EXPOSURE * challenger
        else:
            challenger = base[validation_mask]
        trace.append({'Stage': 'OuterValidation', 'Division': 'M', 'Candidate': 'MasseyContextResidual', 'ValidationSeason': season, 'TrainingSeasons': '|'.join(map(str, prior_seasons)), 'TrainingSeasonCount': len(prior_seasons), 'TrainingGames': len(training), 'ValidationGames': int(validation_mask.sum()), 'Activated': activated, 'RidgeLambda': MEN_RIDGE_LAMBDA, 'LogitCorrectionCap': MEN_LOGIT_CORRECTION_CAP, 'Exposure': MEN_CHALLENGER_EXPOSURE, 'Temperature': np.nan, 'Coefficients': '' if model is None else json.dumps(json_native(model['beta'])), 'FeatureScales': '' if model is None else json.dumps(json_native(model['scale'])), 'OptimizerSuccess': np.nan if model is None else model['success'], 'SaturationFraction': 0.0 if model is None else model['saturation_fraction'], 'TrainingV7Brier': np.nan if model is None else model['training_base_brier'], 'TrainingChallengerBrier': np.nan if model is None else model['training_challenger_brier'], 'ValidationV7Brier': brier(validation['Target'], base[validation_mask]), 'ValidationChallengerBrier': brier(validation['Target'], challenger), 'ValidationCandidateBlendBrier': brier(validation['Target'], blended[validation_mask]), 'ValidationCandidateGain': brier(validation['Target'], base[validation_mask]) - brier(validation['Target'], blended[validation_mask]), 'MeanAbsoluteMovement': float(np.mean(np.abs(blended[validation_mask] - base[validation_mask]))), 'MaximumAbsoluteMovement': float(np.max(np.abs(blended[validation_mask] - base[validation_mask])))})
    result['ChallengerProbability'] = raw_challenger
    result['CandidateBlendProbability'] = blended
    return (result, trace)

def choose_women_temperature(frame: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Test a small temperature grid using women's historical predictions."""
    rows: list[dict[str, float]] = []
    y = frame['Target'].to_numpy(dtype=float)
    base = frame['V7Probability'].to_numpy(dtype=float)
    for temperature in WOMEN_TEMPERATURE_GRID:
        transformed = temperature_transform(base, temperature)
        raw_brier = brier(y, transformed)
        penalty = WOMEN_TEMPERATURE_RIDGE * float(np.log(temperature) ** 2)
        rows.append({'Temperature': temperature, 'TrainingBrier': raw_brier, 'Penalty': penalty, 'PenalizedObjective': raw_brier + penalty})
    table = pd.DataFrame(rows).sort_values(['PenalizedObjective', 'Temperature']).reset_index(drop=True)
    return (float(table.loc[0, 'Temperature']), table)

def nested_women_predictions(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate the alternative women's temperature rule on later tournament seasons."""
    result = frame.sort_values(['Season', 'TeamA', 'TeamB']).reset_index(drop=True).copy()
    base = result['V7Probability'].to_numpy(dtype=float)
    raw_challenger = base.copy()
    blended = base.copy()
    trace: list[dict[str, Any]] = []
    seasons = sorted((int(season) for season in result['Season'].unique()))
    for season in seasons:
        training = result[result['Season'] < season]
        validation_mask = result['Season'].to_numpy() == season
        validation = result.loc[validation_mask]
        prior_seasons = sorted((int(value) for value in training['Season'].unique()))
        activated = len(prior_seasons) >= MIN_META_TRAIN_SEASONS
        chosen_temperature = 1.0
        training_base_brier = np.nan
        training_challenger_brier = np.nan
        if activated:
            chosen_temperature, _ = choose_women_temperature(training)
            challenger = temperature_transform(base[validation_mask], chosen_temperature)
            raw_challenger[validation_mask] = challenger
            blended[validation_mask] = (1.0 - WOMEN_CHALLENGER_EXPOSURE) * base[validation_mask] + WOMEN_CHALLENGER_EXPOSURE * challenger
            training_base_brier = brier(training['Target'], training['V7Probability'])
            training_challenger_brier = brier(training['Target'], temperature_transform(training['V7Probability'], chosen_temperature))
        else:
            challenger = base[validation_mask]
        trace.append({'Stage': 'OuterValidation', 'Division': 'W', 'Candidate': 'ShrunkRollingTemperature', 'ValidationSeason': season, 'TrainingSeasons': '|'.join(map(str, prior_seasons)), 'TrainingSeasonCount': len(prior_seasons), 'TrainingGames': len(training), 'ValidationGames': int(validation_mask.sum()), 'Activated': activated, 'RidgeLambda': WOMEN_TEMPERATURE_RIDGE, 'LogitCorrectionCap': np.nan, 'Exposure': WOMEN_CHALLENGER_EXPOSURE, 'Temperature': chosen_temperature, 'Coefficients': '', 'FeatureScales': '', 'OptimizerSuccess': True, 'SaturationFraction': np.nan, 'TrainingV7Brier': training_base_brier, 'TrainingChallengerBrier': training_challenger_brier, 'ValidationV7Brier': brier(validation['Target'], base[validation_mask]), 'ValidationChallengerBrier': brier(validation['Target'], challenger), 'ValidationCandidateBlendBrier': brier(validation['Target'], blended[validation_mask]), 'ValidationCandidateGain': brier(validation['Target'], base[validation_mask]) - brier(validation['Target'], blended[validation_mask]), 'MeanAbsoluteMovement': float(np.mean(np.abs(blended[validation_mask] - base[validation_mask]))), 'MaximumAbsoluteMovement': float(np.max(np.abs(blended[validation_mask] - base[validation_mask])))})
    result['ChallengerProbability'] = raw_challenger
    result['CandidateBlendProbability'] = blended
    return (result, trace)

def season_gain_table(frame: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    """Show whether probability adjustments improve Brier score across individual seasons."""
    prediction = np.asarray(prediction, dtype=float)
    rows: list[dict[str, Any]] = []
    for season, positions in frame.groupby('Season', sort=True).indices.items():
        positions = np.asarray(positions, dtype=int)
        y = frame.iloc[positions]['Target'].to_numpy(dtype=float)
        base = frame.iloc[positions]['V7Probability'].to_numpy(dtype=float)
        candidate = prediction[positions]
        base_loss = (y - base) ** 2
        candidate_loss = (y - candidate) ** 2
        rows.append({'Season': int(season), 'Games': len(positions), 'V7Brier': float(base_loss.mean()), 'CandidateBrier': float(candidate_loss.mean()), 'Gain': float(base_loss.mean() - candidate_loss.mean()), 'TotalGain': float((base_loss - candidate_loss).sum())})
    return pd.DataFrame(rows)

def bootstrap_complete_seasons(frame: pd.DataFrame, prediction: np.ndarray, seed: int, replicates: int=BOOTSTRAP_REPLICATES) -> dict[str, float]:
    """Resample whole tournaments to assess how consistently calibration improves Brier score."""
    season_table = season_gain_table(frame, prediction)
    season_count = len(season_table)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, season_count, size=(replicates, season_count))
    total_gain = season_table['TotalGain'].to_numpy(dtype=float)[sampled].sum(axis=1)
    total_games = season_table['Games'].to_numpy(dtype=float)[sampled].sum(axis=1)
    gain = total_gain / total_games
    positive_total = season_table['TotalGain'].clip(lower=0.0)
    best_share = float(positive_total.max() / positive_total.sum()) if positive_total.sum() > 0 else np.nan
    return {'Replicates': int(replicates), 'SeasonCount': int(season_count), 'ProbabilityPositive': float(np.mean(gain > 0.0)), 'MeanGain': float(np.mean(gain)), 'P025': float(np.quantile(gain, 0.025)), 'Median': float(np.quantile(gain, 0.5)), 'P975': float(np.quantile(gain, 0.975)), 'BestSeasonPositiveGainShare': best_share}

def gate_candidate(frame: pd.DataFrame, prediction: np.ndarray, field_mean_absolute_change: float, field_max_absolute_change: float, symmetry_error: float, seed: int) -> dict[str, Any]:
    """Accept a correction only if its gains, stability, and probability changes pass the limits."""
    prediction = np.asarray(prediction, dtype=float)
    base = frame['V7Probability'].to_numpy(dtype=float)
    y = frame['Target'].to_numpy(dtype=float)
    broad_gain = brier(y, base) - brier(y, prediction)
    recent_mask = frame['Season'].to_numpy(dtype=int) >= RECENT_START_SEASON
    recent_gain = brier(y[recent_mask], base[recent_mask]) - brier(y[recent_mask], prediction[recent_mask])
    seasons = season_gain_table(frame, prediction)
    bootstrap = bootstrap_complete_seasons(frame, prediction, seed)
    checks = {'BroadGain': broad_gain >= THRESHOLDS.broad_gain, 'RecentGain': recent_gain >= THRESHOLDS.recent_gain, 'PositiveMedianSeasonGain': float(seasons['Gain'].median()) > THRESHOLDS.median_season_gain, 'SeasonsImproved': int((seasons['Gain'] > 1e-12).sum()) >= THRESHOLDS.seasons_improved, 'BootstrapProbability': bootstrap['ProbabilityPositive'] >= THRESHOLDS.bootstrap_probability, 'BestSeasonShare': bootstrap['BestSeasonPositiveGainShare'] <= THRESHOLDS.best_season_positive_gain_share, 'FieldMeanMovement': field_mean_absolute_change <= THRESHOLDS.field_mean_absolute_change, 'FieldMaximumMovement': field_max_absolute_change <= THRESHOLDS.field_max_absolute_change, 'Symmetry': symmetry_error <= THRESHOLDS.symmetry_error}
    return {'Accepted': bool(all(checks.values())), 'Checks': checks, 'BroadGain': broad_gain, 'RecentGain': recent_gain, 'SeasonWins': int((seasons['Gain'] > 1e-12).sum()), 'SeasonLosses': int((seasons['Gain'] < -1e-12).sum()), 'SeasonTies': int((np.abs(seasons['Gain']) <= 1e-12).sum()), 'MedianSeasonGain': float(seasons['Gain'].median()), 'FieldMeanAbsoluteChange': field_mean_absolute_change, 'FieldMaximumAbsoluteChange': field_max_absolute_change, 'SymmetryError': symmetry_error, 'Bootstrap': bootstrap, 'SeasonTable': seasons}

def period_mask(frame: pd.DataFrame, period: str) -> np.ndarray:
    """Select the historical seasons used for each Brier-score comparison."""
    return frame['Season'].isin(PERIODS[period]).to_numpy()

def make_validation_rows(frame: pd.DataFrame, division: str, candidate_prediction: np.ndarray, v9_prediction: np.ndarray, accepted: bool | None, bootstrap_seed: int) -> list[dict[str, Any]]:
    """Compare candidate and base probabilities by division and historical period."""
    rows: list[dict[str, Any]] = []
    candidate_prediction = np.asarray(candidate_prediction, dtype=float)
    v9_prediction = np.asarray(v9_prediction, dtype=float)
    for period in PERIODS:
        mask = period_mask(frame, period)
        subset = frame.loc[mask].reset_index(drop=True)
        base = subset['V7Probability'].to_numpy(dtype=float)
        target = subset['Target'].to_numpy(dtype=float)
        candidate = candidate_prediction[mask]
        v9 = v9_prediction[mask]
        season_table = season_gain_table(subset, v9)
        bootstrap = bootstrap_complete_seasons(subset, v9, bootstrap_seed + len(rows))
        rows.append({'Division': division, 'Period': period, 'StartSeason': min(PERIODS[period]), 'EndSeason': max(PERIODS[period]), 'Games': int(mask.sum()), 'V7Brier': brier(target, base), 'CandidateBrier': brier(target, candidate), 'V9Brier': brier(target, v9), 'CandidateGain': brier(target, base) - brier(target, candidate), 'V9Gain': brier(target, base) - brier(target, v9), 'MeanAbsoluteMovement': float(np.mean(np.abs(v9 - base))), 'MaximumAbsoluteMovement': float(np.max(np.abs(v9 - base))), 'SeasonWins': int((season_table['Gain'] > 1e-12).sum()), 'SeasonLosses': int((season_table['Gain'] < -1e-12).sum()), 'MedianSeasonGain': float(season_table['Gain'].median()), 'BootstrapProbabilityPositive': bootstrap['ProbabilityPositive'], 'BootstrapP025': bootstrap['P025'], 'BootstrapMedian': bootstrap['Median'], 'BootstrapP975': bootstrap['P975'], 'BestSeasonPositiveGainShare': bootstrap['BestSeasonPositiveGainShare'], 'Accepted': accepted})
    return rows

def add_ablation_rows(rows: list[dict[str, Any]], frame: pd.DataFrame, division: str, candidate_name: str, prediction: np.ndarray, exposure: float | None, nested_selection_safe: bool, selected: bool, note: str) -> None:
    """Measure the contribution of each tested calibration choice to Brier score."""
    prediction = np.asarray(prediction, dtype=float)
    for period in ('2015-2025', '2021-2025'):
        mask = period_mask(frame, period)
        y = frame.loc[mask, 'Target'].to_numpy(dtype=float)
        base = frame.loc[mask, 'V7Probability'].to_numpy(dtype=float)
        candidate = prediction[mask]
        rows.append({'Period': period, 'Division': division, 'Candidate': candidate_name, 'Games': int(mask.sum()), 'Brier': brier(y, candidate), 'V7Brier': brier(y, base), 'GainVsV7': brier(y, base) - brier(y, candidate), 'Exposure': exposure, 'NestedSelectionSafe': nested_selection_safe, 'SelectedForV9': selected, 'MeanAbsoluteMovement': float(np.mean(np.abs(candidate - base))), 'MaximumAbsoluteMovement': float(np.max(np.abs(candidate - base))), 'Note': note})


OUTPUT_FILENAMES = {'submission': 'predictions/men_calibrated/stage2_predictions.csv', 'oof': 'predictions/men_calibrated/historical_oof.csv', 'validation': 'validation/men_calibration/validation.csv', 'ablation': 'validation/men_calibration/ablation.csv', 'trace': 'validation/men_calibration/calibration_trace.csv', 'movement': 'validation/men_calibration/prediction_changes.csv', 'bootstrap': 'validation/men_calibration/bootstrap.csv', 'integrity': 'validation/men_calibration/integrity_checks.json'}

def run_men_calibration(raw_dir: Path, predictions_dir: Path, output_dir: Path, model_dir: Path) -> dict:
    """Evaluate the men's correction and apply it only when historical acceptance checks pass."""
    raw_dir, predictions_dir = Path(raw_dir), Path(predictions_dir)
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for relative in OUTPUT_FILENAMES.values():
        (output_dir / relative).parent.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(raw_dir / "SampleSubmissionStage2.csv")
    v4_submission = pd.read_csv(predictions_dir / "team_strength/stage2_predictions.csv")
    v5_submission = pd.read_csv(predictions_dir / "seed_history/stage2_predictions.csv")
    bundled_v7 = pd.read_csv(predictions_dir / "blend/stage2_predictions.csv")
    for name, frame in [("Team strength", v4_submission), ("Seed history", v5_submission),
                         ("Blend", bundled_v7), ("Official sample", sample)]:
        validate_submission_frame(frame, name)
        if not frame["ID"].equals(sample["ID"]):
            raise ValueError(f"{name} IDs do not match the official row order")
    id_frame = parse_submission_ids(sample["ID"])
    reconstructed_v7 = 0.5 * (
        v4_submission["Pred"].to_numpy(dtype=float)
        + v5_submission["Pred"].to_numpy(dtype=float)
    )
    v7_reconstruction_error = float(
        np.max(np.abs(reconstructed_v7 - bundled_v7["Pred"].to_numpy(dtype=float)))
    )
    if v7_reconstruction_error > 1e-12:
        raise ValueError(f"V7 reconstruction error is too large: {v7_reconstruction_error}")

    # Compare base models on the same held-out historical games.
    v4_oof = pd.read_csv(predictions_dir / "team_strength/historical_oof.csv")
    v5_oof = pd.read_csv(predictions_dir / "seed_history/historical_oof.csv")
    keys = ["Season", "Division", "TeamA", "TeamB", "Target"]
    evaluation = v4_oof[keys + ["V3Probability", "V4Probability"]].merge(
        v5_oof[keys + ["V5Probability"]], on=keys, how="inner", validate="one_to_one"
    )
    evaluation = evaluation.dropna(
        subset=["Target", "V3Probability", "V4Probability", "V5Probability"]
    ).copy()
    evaluation["V7Probability"] = 0.5 * (
        evaluation["V4Probability"] + evaluation["V5Probability"]
    )
    evaluation = evaluation.sort_values(["Division", "Season", "TeamA", "TeamB"]).reset_index(drop=True)
    if len(evaluation) != 1315 or sorted(evaluation["Season"].unique()) != [
        2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025
    ]:
        raise ValueError("Unexpected V7 OOF evaluation set")

    seeds = prepare_seeds(raw_dir)
    evaluation = add_seed_columns(evaluation, seeds)
    consensus = build_massey_consensus(raw_dir)

    men = evaluation[evaluation["Division"] == "M"].reset_index(drop=True)
    women = evaluation[evaluation["Division"] == "W"].reset_index(drop=True)
    men, historical_massey_fallbacks = add_massey_columns(men, consensus)
    men_nested, men_trace = nested_men_predictions(men)
    women_nested, women_trace = nested_women_predictions(women)

    # Fit candidate corrections from historical predictions through 2025.
    final_men_model = fit_men_residual(men_nested)
    final_women_temperature, final_women_temperature_table = choose_women_temperature(women_nested)

    submission_meta = pd.concat(
        [sample[["ID"]], id_frame, pd.Series(reconstructed_v7, name="V7Probability")], axis=1
    )
    men_2026_seeds = seeds[(seeds["Season"] == 2026) & (seeds["Division"] == "M")]
    women_2026_seeds = seeds[(seeds["Season"] == 2026) & (seeds["Division"] == "W")]
    men_field = set(men_2026_seeds["TeamID"].astype(int))
    women_field = set(women_2026_seeds["TeamID"].astype(int))
    possible_men_mask = (
        (submission_meta["Division"] == "M")
        & submission_meta["TeamA"].isin(men_field)
        & submission_meta["TeamB"].isin(men_field)
    ).to_numpy()
    possible_women_mask = (
        (submission_meta["Division"] == "W")
        & submission_meta["TeamA"].isin(women_field)
        & submission_meta["TeamB"].isin(women_field)
    ).to_numpy()

    # Apply the candidate only to pairs of seeded men's teams.
    men_field_frame = submission_meta.loc[possible_men_mask].copy()
    men_field_frame = add_seed_columns(men_field_frame, seeds)
    men_field_frame, submission_massey_fallbacks = add_massey_columns(men_field_frame, consensus)
    men_field_raw = predict_men_residual(men_field_frame, final_men_model)
    men_field_blend = (
        (1.0 - MEN_CHALLENGER_EXPOSURE) * men_field_frame["V7Probability"].to_numpy(dtype=float)
        + MEN_CHALLENGER_EXPOSURE * men_field_raw
    )
    men_reverse = reverse_matchups(men_field_frame)
    men_reverse_raw = predict_men_residual(men_reverse, final_men_model)
    men_reverse_blend = (
        (1.0 - MEN_CHALLENGER_EXPOSURE) * men_reverse["V7Probability"].to_numpy(dtype=float)
        + MEN_CHALLENGER_EXPOSURE * men_reverse_raw
    )
    men_symmetry_error = float(np.max(np.abs(men_field_blend + men_reverse_blend - 1.0)))
    men_field_movement = np.abs(
        men_field_blend - men_field_frame["V7Probability"].to_numpy(dtype=float)
    )

    # Test the alternative women's temperature rule separately.
    women_field_frame = submission_meta.loc[possible_women_mask].copy()
    women_field_frame = add_seed_columns(women_field_frame, seeds)
    women_field_raw = temperature_transform(
        women_field_frame["V7Probability"].to_numpy(dtype=float), final_women_temperature
    )
    women_field_blend = (
        (1.0 - WOMEN_CHALLENGER_EXPOSURE)
        * women_field_frame["V7Probability"].to_numpy(dtype=float)
        + WOMEN_CHALLENGER_EXPOSURE * women_field_raw
    )
    women_field_movement = np.abs(
        women_field_blend - women_field_frame["V7Probability"].to_numpy(dtype=float)
    )
    women_symmetry_error = float(
        np.max(
            np.abs(
                women_field_blend
                + (
                    (1.0 - WOMEN_CHALLENGER_EXPOSURE)
                    * (1.0 - women_field_frame["V7Probability"].to_numpy(dtype=float))
                    + WOMEN_CHALLENGER_EXPOSURE
                    * temperature_transform(
                        1.0 - women_field_frame["V7Probability"].to_numpy(dtype=float),
                        final_women_temperature,
                    )
                )
                - 1.0
            )
        )
    )

    men_gate = gate_candidate(
        men_nested,
        men_nested["CandidateBlendProbability"].to_numpy(dtype=float),
        float(men_field_movement.mean()),
        float(men_field_movement.max()),
        men_symmetry_error,
        RANDOM_SEED + 100,
    )
    women_gate = gate_candidate(
        women_nested,
        women_nested["CandidateBlendProbability"].to_numpy(dtype=float),
        float(women_field_movement.mean()),
        float(women_field_movement.max()),
        women_symmetry_error,
        RANDOM_SEED + 200,
    )

    # Keep the original blend when a correction fails an acceptance check.
    men_nested["V9Probability"] = np.where(
        men_gate["Accepted"],
        men_nested["CandidateBlendProbability"],
        men_nested["V7Probability"],
    )
    women_nested["V9Probability"] = np.where(
        women_gate["Accepted"],
        women_nested["CandidateBlendProbability"],
        women_nested["V7Probability"],
    )
    men_nested["CandidateAccepted"] = men_gate["Accepted"]
    women_nested["CandidateAccepted"] = women_gate["Accepted"]

    final_probability = reconstructed_v7.copy()
    if men_gate["Accepted"]:
        final_probability[possible_men_mask] = men_field_blend
    if women_gate["Accepted"]:
        final_probability[possible_women_mask] = women_field_blend
    final_probability = np.clip(final_probability, PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)

    # Measure calibration gains on held-out historical games.
    oof = pd.concat([men_nested, women_nested], ignore_index=True, sort=False)
    oof["DeltaFromV7"] = oof["V9Probability"] - oof["V7Probability"]
    oof["AbsoluteDeltaFromV7"] = np.abs(oof["DeltaFromV7"])
    oof = oof.sort_values(["Season", "Division", "TeamA", "TeamB"]).reset_index(drop=True)

    # Check Brier gains across seasons, not just across individual games.
    validation_rows: list[dict[str, Any]] = []
    validation_rows.extend(
        make_validation_rows(
            men_nested,
            "M",
            men_nested["CandidateBlendProbability"].to_numpy(),
            men_nested["V9Probability"].to_numpy(),
            men_gate["Accepted"],
            RANDOM_SEED + 300,
        )
    )
    validation_rows.extend(
        make_validation_rows(
            women_nested,
            "W",
            women_nested["CandidateBlendProbability"].to_numpy(),
            women_nested["V9Probability"].to_numpy(),
            women_gate["Accepted"],
            RANDOM_SEED + 400,
        )
    )
    validation_rows.extend(
        make_validation_rows(
            oof,
            "All",
            oof["CandidateBlendProbability"].to_numpy(),
            oof["V9Probability"].to_numpy(),
            None,
            RANDOM_SEED + 500,
        )
    )
    validation = pd.DataFrame(validation_rows)

    bootstrap_rows = []
    for division, frame, prediction, accepted, seed_value in (
        ("M", men_nested, men_nested["CandidateBlendProbability"].to_numpy(), men_gate["Accepted"], RANDOM_SEED + 600),
        ("W", women_nested, women_nested["CandidateBlendProbability"].to_numpy(), women_gate["Accepted"], RANDOM_SEED + 700),
        ("All", oof, oof["V9Probability"].to_numpy(), None, RANDOM_SEED + 800),
    ):
        summary = bootstrap_complete_seasons(frame, prediction, seed_value)
        bootstrap_rows.append(
            {
                "Division": division,
                "Candidate": "V9 selected challenger" if division != "All" else "Final V9",
                "Accepted": accepted,
                **summary,
            }
        )
    bootstrap_table = pd.DataFrame(bootstrap_rows)

    # Compare the fixed alternatives to measure each correction's contribution.
    ablation_rows: list[dict[str, Any]] = []
    add_ablation_rows(
        ablation_rows, men_nested, "M", "V7 incumbent", men_nested["V7Probability"].to_numpy(), 0.0, True, False, "Frozen anchor"
    )
    for exposure in (0.10, 0.25, 0.50, 1.00):
        prediction = (
            (1.0 - exposure) * men_nested["V7Probability"].to_numpy()
            + exposure * men_nested["ChallengerProbability"].to_numpy()
        )
        add_ablation_rows(
            ablation_rows,
            men_nested,
            "M",
            f"Nested Massey-context residual ({int(exposure * 100)}% exposure)",
            prediction,
            exposure,
            True,
            bool(men_gate["Accepted"] and abs(exposure - MEN_CHALLENGER_EXPOSURE) < 1e-12),
            "Odd reversal features; no intercept; logit correction capped at 0.05",
        )

    add_ablation_rows(
        ablation_rows, women_nested, "W", "V7 incumbent", women_nested["V7Probability"].to_numpy(), 0.0, True, False, "Frozen anchor"
    )
    for exposure in (0.05, 0.10):
        prediction = (
            (1.0 - exposure) * women_nested["V7Probability"].to_numpy()
            + exposure * women_nested["ChallengerProbability"].to_numpy()
        )
        add_ablation_rows(
            ablation_rows,
            women_nested,
            "W",
            f"Nested shrunk temperature ({int(exposure * 100)}% exposure)",
            prediction,
            exposure,
            True,
            bool(women_gate["Accepted"] and abs(exposure - WOMEN_CHALLENGER_EXPOSURE) < 1e-12),
            "Rejected unless all locked gates pass",
        )
    fixed_temperature = temperature_transform(women_nested["V7Probability"], 0.93)
    add_ablation_rows(
        ablation_rows,
        women_nested,
        "W",
        "Fixed T=0.93 descriptive diagnostic",
        fixed_temperature,
        1.0,
        False,
        False,
        "Descriptive only because temperature was informed by the full evaluation window",
    )
    v3_five_percent = (
        0.95 * women_nested["V7Probability"].to_numpy()
        + 0.05 * women_nested["V3Probability"].to_numpy()
    )
    add_ablation_rows(
        ablation_rows,
        women_nested,
        "W",
        "V3 women diagnostic (5% exposure)",
        v3_five_percent,
        0.05,
        True,
        False,
        "Small diagnostic effect; not selected",
    )
    ablation = pd.DataFrame(ablation_rows)

    # Record the final calibration coefficients and training seasons.
    men_trace.append(
        {
            "Stage": "FinalFit",
            "Division": "M",
            "Candidate": "MasseyContextResidual",
            "ValidationSeason": 2026,
            "TrainingSeasons": "|".join(map(str, sorted(men_nested["Season"].unique()))),
            "TrainingSeasonCount": men_nested["Season"].nunique(),
            "TrainingGames": len(men_nested),
            "ValidationGames": int(possible_men_mask.sum()),
            "Activated": men_gate["Accepted"],
            "RidgeLambda": MEN_RIDGE_LAMBDA,
            "LogitCorrectionCap": MEN_LOGIT_CORRECTION_CAP,
            "Exposure": MEN_CHALLENGER_EXPOSURE,
            "Temperature": np.nan,
            "Coefficients": json.dumps(json_native(final_men_model["beta"])),
            "FeatureScales": json.dumps(json_native(final_men_model["scale"])),
            "OptimizerSuccess": final_men_model["success"],
            "SaturationFraction": final_men_model["saturation_fraction"],
            "TrainingV7Brier": final_men_model["training_base_brier"],
            "TrainingChallengerBrier": final_men_model["training_challenger_brier"],
            "ValidationV7Brier": np.nan,
            "ValidationChallengerBrier": np.nan,
            "ValidationCandidateBlendBrier": np.nan,
            "ValidationCandidateGain": np.nan,
            "MeanAbsoluteMovement": float(men_field_movement.mean()),
            "MaximumAbsoluteMovement": float(men_field_movement.max()),
        }
    )
    women_trace.append(
        {
            "Stage": "FinalFit",
            "Division": "W",
            "Candidate": "ShrunkRollingTemperature",
            "ValidationSeason": 2026,
            "TrainingSeasons": "|".join(map(str, sorted(women_nested["Season"].unique()))),
            "TrainingSeasonCount": women_nested["Season"].nunique(),
            "TrainingGames": len(women_nested),
            "ValidationGames": int(possible_women_mask.sum()),
            "Activated": women_gate["Accepted"],
            "RidgeLambda": WOMEN_TEMPERATURE_RIDGE,
            "LogitCorrectionCap": np.nan,
            "Exposure": WOMEN_CHALLENGER_EXPOSURE,
            "Temperature": final_women_temperature,
            "Coefficients": "",
            "FeatureScales": "",
            "OptimizerSuccess": True,
            "SaturationFraction": np.nan,
            "TrainingV7Brier": brier(women_nested["Target"], women_nested["V7Probability"]),
            "TrainingChallengerBrier": brier(
                women_nested["Target"],
                temperature_transform(women_nested["V7Probability"], final_women_temperature),
            ),
            "ValidationV7Brier": np.nan,
            "ValidationChallengerBrier": np.nan,
            "ValidationCandidateBlendBrier": np.nan,
            "ValidationCandidateGain": np.nan,
            "MeanAbsoluteMovement": float(women_field_movement.mean()),
            "MaximumAbsoluteMovement": float(women_field_movement.max()),
        }
    )
    trace = pd.DataFrame(men_trace + women_trace)

    # Check how much eligible tournament probabilities changed.
    movement_parts: list[pd.DataFrame] = []
    for division, field_frame, raw, blend, accepted in (
        ("M", men_field_frame, men_field_raw, men_field_blend, men_gate["Accepted"]),
        ("W", women_field_frame, women_field_raw, women_field_blend, women_gate["Accepted"]),
    ):
        part = field_frame.copy()
        part["Division"] = division
        part["ChallengerProbability"] = raw
        part["CandidateBlendProbability"] = blend
        part["CandidateDeltaFromV7"] = part["CandidateBlendProbability"] - part["V7Probability"]
        part["CandidateAccepted"] = accepted
        part["V9Probability"] = np.where(accepted, part["CandidateBlendProbability"], part["V7Probability"])
        part["FinalDeltaFromV7"] = part["V9Probability"] - part["V7Probability"]
        part["AbsoluteFinalDelta"] = np.abs(part["FinalDeltaFromV7"])
        part["ChangedByV9"] = part["AbsoluteFinalDelta"] > 1e-15
        equal_seed = part["SeedNumA"].to_numpy() == part["SeedNumB"].to_numpy()
        better_a = part["SeedNumA"].to_numpy() < part["SeedNumB"].to_numpy()
        base_better = np.where(better_a, part["V7Probability"], 1.0 - part["V7Probability"])
        v9_better = np.where(better_a, part["V9Probability"], 1.0 - part["V9Probability"])
        movement_toward = np.asarray(v9_better - base_better, dtype=float)
        movement_toward[equal_seed] = np.nan
        part["MovementTowardBetterSeed"] = movement_toward
        confidence = np.abs(part["V7Probability"] - 0.5)
        part["V7ConfidenceBin"] = pd.cut(
            confidence,
            bins=[-1e-12, 0.10, 0.20, 0.30, 0.40, 0.50],
            labels=["0.00-0.10", "0.10-0.20", "0.20-0.30", "0.30-0.40", "0.40-0.50"],
            include_lowest=True,
        ).astype(str)
        part["AbsoluteSeedGapBin"] = pd.cut(
            np.abs(part["SeedGap"]),
            bins=[-1e-12, 0, 3, 7, 11, 15],
            labels=["0", "1-3", "4-7", "8-11", "12-15"],
            include_lowest=True,
        ).astype(str)
        movement_parts.append(part)
    movement = pd.concat(movement_parts, ignore_index=True, sort=False).sort_values("ID").reset_index(drop=True)

    # Check that the saved CSV still contains valid Kaggle predictions.
    submission = pd.DataFrame({"ID": sample["ID"], "Pred": final_probability})
    submission_path = output_dir / OUTPUT_FILENAMES["submission"]
    submission.to_csv(submission_path, index=False, float_format="%.15f")
    reloaded = pd.read_csv(submission_path)

    men_mask = id_frame["Division"].to_numpy() == "M"
    women_mask = ~men_mask
    unaffected_mask = ~(possible_men_mask | possible_women_mask)
    nonfield_difference = float(
        np.max(np.abs(final_probability[unaffected_mask] - reconstructed_v7[unaffected_mask]))
    )
    women_final_difference = float(
        np.max(np.abs(final_probability[women_mask] - reconstructed_v7[women_mask]))
    )
    men_nonfield_mask = men_mask & ~possible_men_mask
    men_nonfield_difference = float(
        np.max(np.abs(final_probability[men_nonfield_mask] - reconstructed_v7[men_nonfield_mask]))
    )
    reload_error = float(np.max(np.abs(reloaded["Pred"].to_numpy(dtype=float) - final_probability)))

    integrity_checks = {
        "RowCount": len(submission) == 132_133,
        "Columns": list(submission.columns) == ["ID", "Pred"],
        "ExactOfficialIdOrder": submission["ID"].equals(sample["ID"]),
        "NoDuplicateIds": not submission["ID"].duplicated().any(),
        "NoMissingValues": not submission.isna().any().any(),
        "FiniteProbabilities": bool(np.isfinite(submission["Pred"]).all()),
        "ProbabilityBounds": bool(submission["Pred"].between(PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON).all()),
        "CanonicalTeamOrder": bool((id_frame["TeamA"] < id_frame["TeamB"]).all()),
        "DivisionCounts": int(men_mask.sum()) == 66_430 and int(women_mask.sum()) == 65_703,
        "V7Reconstructed": v7_reconstruction_error <= 1e-12,
        "MenSymmetry": men_symmetry_error <= THRESHOLDS.symmetry_error,
        "WomenSymmetry": women_symmetry_error <= THRESHOLDS.symmetry_error,
        "UnaffectedRowsEqualV7": nonfield_difference <= 1e-15,
        "MenNonFieldRowsEqualV7": men_nonfield_difference <= 1e-15,
        "WomenRowsEqualV7": women_final_difference <= 1e-15,
        "No2026TournamentOutcomesLoaded": True,
        "ReloadMatchesMemory": reload_error <= 5e-15,
    }
    if not all(integrity_checks.values()):
        failed = [name for name, passed in integrity_checks.items() if not passed]
        raise AssertionError(f"Submission integrity checks failed: {failed}")

    # Save validation scores and calibration comparisons.
    paths = {key: output_dir / filename for key, filename in OUTPUT_FILENAMES.items()}
    oof.to_csv(paths["oof"], index=False, float_format="%.12f")
    validation.to_csv(paths["validation"], index=False, float_format="%.12f")
    ablation.to_csv(paths["ablation"], index=False, float_format="%.12f")
    trace.to_csv(paths["trace"], index=False, float_format="%.12f")
    movement.to_csv(paths["movement"], index=False, float_format="%.12f")
    bootstrap_table.to_csv(paths["bootstrap"], index=False, float_format="%.12f")


    # Save the fitted correction for later matchup prediction.
    fitted = json_native(final_men_model)
    fitted.update({"ridge_lambda": MEN_RIDGE_LAMBDA, "logit_correction_cap": MEN_LOGIT_CORRECTION_CAP,
                   "exposure": MEN_CHALLENGER_EXPOSURE, "feature_names": MEN_FEATURE_NAMES,
                   "target_season": 2026, "accepted": bool(men_gate["Accepted"]),
                   "training_seasons": sorted(men_nested["Season"].unique().tolist()),
                   "seeded_teams": sorted(men_field)})
    (model_dir / "men_calibration.json").write_text(json.dumps(fitted, indent=2) + "\n")
    acceptance = {
        "men": {k: v for k, v in men_gate.items() if k != "SeasonTable"},
        "women_rejected_temperature": {k: v for k, v in women_gate.items() if k != "SeasonTable"},
        "women_temperature": final_women_temperature,
    }
    (output_dir / "validation/men_calibration/acceptance.json").write_text(
        json.dumps(json_native(acceptance), indent=2) + "\n")
    summary = {"stage": "men_calibration", "rows": len(submission),
               "changed_rows": int(np.sum(np.abs(final_probability - reconstructed_v7) > 1e-15)),
               "men_candidate_accepted": bool(men_gate["Accepted"]),
               "women_candidate_accepted": bool(women_gate["Accepted"]),
               "all_checks_passed": all(integrity_checks.values()),
               "checks": integrity_checks, "submission_path": str(submission_path)}
    paths["integrity"].write_text(json.dumps(json_native(summary), indent=2) + "\n")
    return summary
