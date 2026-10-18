"""Improve seeded women's matchup probabilities with a bounded confidence correction."""

from __future__ import annotations
import json
from .validation import json_native
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.optimize import minimize
RANDOM_SEED = 20260830
TARGET_SEASON = 2026
RECENT_START_SEASON = 2021
MINIMUM_PRIOR_SEASONS = 2
RIDGE_PENALTY = 0.0005
LOGIT_CORRECTION_LIMIT = 0.08
CALIBRATED_MODEL_WEIGHT = 0.5
PROBABILITY_EPSILON = 1e-05
BOOTSTRAP_REPLICATES = 50000
VALIDATION_LIMITS = {'broad_gain': 0.0002, 'recent_gain': 0.0001, 'median_season_gain': 0.0, 'seasons_improved': 6, 'bootstrap_probability': 0.7, 'largest_positive_season_share': 0.4, 'mean_field_movement': 0.005, 'maximum_field_movement': 0.03, 'symmetry_error': 1e-12}

def require(condition: bool, message: str) -> None:
    """Stop when a required data or prediction check fails."""
    if not bool(condition):
        raise ValueError(message)

def validate_probability_values(values: Iterable[float], name: str) -> None:
    """Ensure all submitted winning probabilities are finite and between zero and one."""
    array = np.asarray(values, dtype=float)
    require(np.isfinite(array).all(), f'{name} contains a non-finite probability')
    require(np.logical_and(array >= 0.0, array <= 1.0).all(), f'{name} contains a probability outside [0, 1]')

def parse_stage2_ids(ids: pd.Series) -> pd.DataFrame:
    """Read the target season, division, and lower-ID-first teams from submission IDs."""
    parts = ids.str.extract('^(?P<Season>\\d+)_(?P<TeamA>\\d+)_(?P<TeamB>\\d+)$')
    require(not parts.isna().any().any(), 'At least one Stage 2 ID is malformed')
    parts = parts.astype(int)
    require(parts['Season'].eq(TARGET_SEASON).all(), f'All Stage 2 IDs must use season {TARGET_SEASON}')
    require((parts['TeamA'] < parts['TeamB']).all(), 'Each ID must list the lower TeamID first')
    men_a = parts['TeamA'] < 3000
    men_b = parts['TeamB'] < 3000
    require(men_a.eq(men_b).all(), "A Stage 2 ID mixes men's and women's TeamIDs")
    parts['Division'] = np.where(men_a, 'M', 'W')
    return parts

def brier_score(target: Iterable[float], probability: Iterable[float]) -> float:
    """Measure squared probability error against the actual win or loss."""
    target_array = np.asarray(target, dtype=float)
    probability_array = np.asarray(probability, dtype=float)
    require(len(target_array) == len(probability_array), 'Target and probability lengths differ')
    return float(np.mean((target_array - probability_array) ** 2))

def sigmoid(value: Iterable[float] | float) -> np.ndarray:
    """Convert adjusted log-odds back to winning probabilities."""
    array = np.asarray(value, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(array, -30.0, 30.0)))

def logit(probability: Iterable[float] | float) -> np.ndarray:
    """Convert probabilities to log-odds so small confidence corrections can be added."""
    array = np.clip(np.asarray(probability, dtype=float), PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
    return np.log(array / (1.0 - array))

def confidence_features(probability: Iterable[float]) -> np.ndarray:
    """Use two odd log-odds features so reversing a matchup reverses the correction."""
    z = logit(probability)
    return np.column_stack([z, z / (1.0 + z * z)])

def fit_confidence_calibrator(probability: Iterable[float], target: Iterable[float]) -> dict[str, Any]:
    """Learn a small confidence correction by minimizing Brier loss with ridge regularization."""
    probability_array = np.asarray(probability, dtype=float)
    target_array = np.asarray(target, dtype=float)
    require(len(probability_array) == len(target_array), 'Training arrays have different lengths')
    base_logit = logit(probability_array)
    raw_features = confidence_features(probability_array)
    feature_scales = np.sqrt(np.mean(raw_features * raw_features, axis=0))
    feature_scales = np.where(np.isfinite(feature_scales) & (feature_scales > 1e-10), feature_scales, 1.0)
    features = raw_features / feature_scales

    def objective(coefficients: np.ndarray) -> float:
        """Minimize historical probability error with the specified regularization."""
        correction = np.clip(features @ coefficients, -LOGIT_CORRECTION_LIMIT, LOGIT_CORRECTION_LIMIT)
        prediction = sigmoid(base_logit + correction)
        loss = np.mean((target_array - prediction) ** 2)
        penalty = RIDGE_PENALTY * np.sum(coefficients * coefficients)
        return float(loss + penalty)

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        """Differentiate the calibration loss to learn the correction coefficients."""
        raw_correction = features @ coefficients
        active = (np.abs(raw_correction) < LOGIT_CORRECTION_LIMIT).astype(float)
        correction = np.clip(raw_correction, -LOGIT_CORRECTION_LIMIT, LOGIT_CORRECTION_LIMIT)
        prediction = sigmoid(base_logit + correction)
        chain = 2.0 * (prediction - target_array) * prediction * (1.0 - prediction) * active
        return features.T @ chain / len(target_array) + 2.0 * RIDGE_PENALTY * coefficients
    coefficient_bounds = [(-1.0, 1.0)] * features.shape[1]
    primary_result = minimize(objective, np.zeros(features.shape[1], dtype=float), jac=gradient, method='L-BFGS-B', bounds=coefficient_bounds, options={'maxiter': 2000, 'ftol': 1e-13, 'gtol': 1e-08, 'maxls': 50})
    candidates = [(primary_result, 'L-BFGS-B')]
    if not primary_result.success:
        fallback_result = minimize(objective, primary_result.x, method='Powell', bounds=coefficient_bounds, options={'maxiter': 4000, 'xtol': 1e-10, 'ftol': 1e-13})
        candidates.append((fallback_result, 'Powell'))
    result, method = min(candidates, key=lambda item: float(item[0].fun))
    coefficients = np.asarray(result.x, dtype=float)
    raw_correction = features @ coefficients
    return {'coefficients': coefficients, 'feature_scales': feature_scales, 'correction_limit': LOGIT_CORRECTION_LIMIT, 'optimizer_method': method, 'optimizer_success': bool(result.success), 'optimizer_message': str(result.message), 'objective': float(result.fun), 'saturation_fraction': float(np.mean(np.abs(raw_correction) >= LOGIT_CORRECTION_LIMIT - 1e-12))}

def apply_confidence_calibrator(probability: Iterable[float], model: dict[str, Any], calibrated_weight: float=CALIBRATED_MODEL_WEIGHT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cap the confidence correction and blend it equally with the original probability."""
    base_probability = np.asarray(probability, dtype=float)
    base_logit = logit(base_probability)
    features = confidence_features(base_probability) / np.asarray(model['feature_scales'], dtype=float)
    raw_correction = features @ np.asarray(model['coefficients'], dtype=float)
    correction = np.clip(raw_correction, -float(model['correction_limit']), float(model['correction_limit']))
    calibrated_probability = sigmoid(base_logit + correction)
    final_probability = (1.0 - calibrated_weight) * base_probability + calibrated_weight * calibrated_probability
    return (calibrated_probability, final_probability, correction)

def expanding_season_validation(women_history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit calibration on earlier seasons and score it on the next held-out tournament."""
    result = women_history.copy().reset_index(drop=True)
    result['CalibratedProbability'] = result['BaseProbability'].to_numpy(dtype=float)
    result['FinalProbability'] = result['BaseProbability'].to_numpy(dtype=float)
    result['LogitCorrection'] = 0.0
    trace_rows: list[dict[str, Any]] = []
    for validation_season in sorted((int(value) for value in result['Season'].unique())):
        training = result[result['Season'] < validation_season].copy()
        validation_mask = result['Season'].eq(validation_season).to_numpy()
        validation = result.loc[validation_mask].copy()
        training_seasons = sorted((int(value) for value in training['Season'].unique()))
        if len(training_seasons) < MINIMUM_PRIOR_SEASONS:
            trace_rows.append({'ValidationSeason': validation_season, 'TrainingSeasons': len(training_seasons), 'TrainingGames': len(training), 'ValidationGames': len(validation), 'Activated': False, 'BaseBrier': brier_score(validation['Target'], validation['BaseProbability']), 'FinalBrier': brier_score(validation['Target'], validation['BaseProbability']), 'Gain': 0.0})
            continue
        model = fit_confidence_calibrator(training['BaseProbability'], training['Target'])
        calibrated, final, correction = apply_confidence_calibrator(validation['BaseProbability'], model)
        result.loc[validation_mask, 'CalibratedProbability'] = calibrated
        result.loc[validation_mask, 'FinalProbability'] = final
        result.loc[validation_mask, 'LogitCorrection'] = correction
        base_brier = brier_score(validation['Target'], validation['BaseProbability'])
        final_brier = brier_score(validation['Target'], final)
        trace_rows.append({'ValidationSeason': validation_season, 'TrainingSeasons': len(training_seasons), 'TrainingGames': len(training), 'ValidationGames': len(validation), 'Activated': True, 'BaseBrier': base_brier, 'FinalBrier': final_brier, 'Gain': base_brier - final_brier})
    return (result, pd.DataFrame(trace_rows))

def season_gain_table(frame: pd.DataFrame, final_probability: Iterable[float]) -> pd.DataFrame:
    """Show whether probability adjustments improve Brier score across individual seasons."""
    final_array = np.asarray(final_probability, dtype=float)
    rows: list[dict[str, Any]] = []
    for season, positions in frame.groupby('Season', sort=True).indices.items():
        positions = np.asarray(positions, dtype=int)
        target = frame.iloc[positions]['Target'].to_numpy(dtype=float)
        base = frame.iloc[positions]['BaseProbability'].to_numpy(dtype=float)
        final = final_array[positions]
        base_loss = (target - base) ** 2
        final_loss = (target - final) ** 2
        rows.append({'Season': int(season), 'Games': len(positions), 'BaseBrier': float(base_loss.mean()), 'FinalBrier': float(final_loss.mean()), 'Gain': float(base_loss.mean() - final_loss.mean()), 'TotalGain': float((base_loss - final_loss).sum())})
    return pd.DataFrame(rows)

def bootstrap_complete_seasons(frame: pd.DataFrame, final_probability: Iterable[float], seed: int=RANDOM_SEED, replicates: int=BOOTSTRAP_REPLICATES) -> dict[str, float]:
    """Resample whole tournaments to assess how consistently calibration improves Brier score."""
    season_table = season_gain_table(frame, final_probability)
    season_count = len(season_table)
    random_generator = np.random.default_rng(seed)
    sampled_positions = random_generator.integers(0, season_count, size=(replicates, season_count))
    sampled_total_gain = season_table['TotalGain'].to_numpy(dtype=float)[sampled_positions].sum(axis=1)
    sampled_games = season_table['Games'].to_numpy(dtype=float)[sampled_positions].sum(axis=1)
    sampled_gain = sampled_total_gain / sampled_games
    positive_total_gain = season_table['TotalGain'].clip(lower=0.0)
    largest_positive_share = float(positive_total_gain.max() / positive_total_gain.sum()) if positive_total_gain.sum() > 0.0 else np.nan
    return {'Replicates': int(replicates), 'ProbabilityPositive': float(np.mean(sampled_gain > 0.0)), 'MeanGain': float(np.mean(sampled_gain)), 'P025': float(np.quantile(sampled_gain, 0.025)), 'Median': float(np.quantile(sampled_gain, 0.5)), 'P975': float(np.quantile(sampled_gain, 0.975)), 'LargestPositiveSeasonShare': largest_positive_share}

def summarize_period(frame: pd.DataFrame, final_column: str, division: str, period: str, start_season: int) -> dict[str, Any]:
    """Compare base and adjusted Brier scores across the chosen tournament period."""
    subset = frame[frame['Season'] >= start_season].reset_index(drop=True)
    base_brier = brier_score(subset['Target'], subset['BaseProbability'])
    final_brier = brier_score(subset['Target'], subset[final_column])
    return {'Division': division, 'Period': period, 'Games': len(subset), 'BaseBrier': base_brier, 'FinalBrier': final_brier, 'Gain': base_brier - final_brier}

def run_women_calibration(historical_path: Path, base_path: Path, raw_dir: Path, output_dir: Path, model_dir: Path) -> dict:
    """Validate the women's correction and adjust only pairs of seeded women's teams."""
    raw_dir, OUTPUT_DIR, model_dir = (Path(raw_dir), Path(output_dir), Path(model_dir))
    historical_predictions = pd.read_csv(historical_path)
    base_stage2_predictions = pd.read_csv(base_path)
    keys = ['Season', 'Division', 'TeamA', 'TeamB', 'Target']
    if 'BaseProbability' not in historical_predictions:
        historical_predictions = historical_predictions.rename(columns={'V9Probability': 'BaseProbability'})
    historical_predictions = historical_predictions[keys + ['BaseProbability']]
    if 'BaseProbability' not in base_stage2_predictions:
        base_stage2_predictions = base_stage2_predictions.rename(columns={'Pred': 'BaseProbability'})
    base_stage2_predictions = base_stage2_predictions[['ID', 'BaseProbability']]
    sample_submission = pd.read_csv(raw_dir / 'SampleSubmissionStage2.csv')
    women_seeds = pd.read_csv(raw_dir / 'WNCAATourneySeeds.csv')
    expected_historical_columns = ['Season', 'Division', 'TeamA', 'TeamB', 'Target', 'BaseProbability']
    require(historical_predictions.columns.tolist() == expected_historical_columns, 'Historical input columns are not as expected')
    require(base_stage2_predictions.columns.tolist() == ['ID', 'BaseProbability'], 'Base Stage 2 columns are not as expected')
    require(sample_submission.columns.tolist() == ['ID', 'Pred'], 'Sample submission columns are not as expected')
    require({'Season', 'Seed', 'TeamID'}.issubset(women_seeds.columns), "Women's seed table is missing a required column")
    require(not historical_predictions.isna().any().any(), 'Historical input contains missing values')
    require(historical_predictions['Division'].isin(['M', 'W']).all(), 'Historical input contains an invalid division')
    require(historical_predictions['Target'].isin([0, 1]).all(), 'Historical targets must be binary')
    require((historical_predictions['Season'] < TARGET_SEASON).all(), 'Historical input contains target-season outcomes')
    require(not base_stage2_predictions['ID'].duplicated().any(), 'Base Stage 2 IDs are not unique')
    require(base_stage2_predictions['ID'].equals(sample_submission['ID']), 'Base Stage 2 IDs are not in official order')
    validate_probability_values(historical_predictions['BaseProbability'], 'Historical input')
    validate_probability_values(base_stage2_predictions['BaseProbability'], 'Base Stage 2 input')
    stage2_id_parts = parse_stage2_ids(base_stage2_predictions['ID'])
    input_checks = pd.DataFrame({'Check': ['Historical rows end before the target season', 'Historical outcomes are binary', 'Historical probabilities are valid', 'Stage 2 IDs match the official order', 'Stage 2 probabilities are valid', 'Stage 2 IDs use canonical team order'], 'Passed': [True] * 6})
    women_history = historical_predictions[historical_predictions['Division'].eq('W')].sort_values(['Season', 'TeamA', 'TeamB']).reset_index(drop=True)
    men_history = historical_predictions[historical_predictions['Division'].eq('M')].sort_values(['Season', 'TeamA', 'TeamB']).reset_index(drop=True)
    require(len(women_history) == 646, "Unexpected number of historical women's games")
    require(len(men_history) == 669, "Unexpected number of historical men's games")
    women_validation, validation_trace = expanding_season_validation(women_history)
    women_evaluation = women_validation.copy()
    men_evaluation = men_history.copy()
    men_evaluation['FinalProbability'] = men_evaluation['BaseProbability'].to_numpy(dtype=float)
    combined_evaluation = pd.concat([men_evaluation, women_evaluation], ignore_index=True)
    validation_rows: list[dict[str, Any]] = []
    for division, frame in (('Women', women_evaluation), ('Men', men_evaluation), ('Combined', combined_evaluation)):
        validation_rows.append(summarize_period(frame, 'FinalProbability', division, '2015-2025', 2015))
        validation_rows.append(summarize_period(frame, 'FinalProbability', division, '2021-2025', RECENT_START_SEASON))
    validation_summary = pd.DataFrame(validation_rows)
    women_season_results = season_gain_table(women_evaluation, women_evaluation['FinalProbability'])
    women_bootstrap = bootstrap_complete_seasons(women_evaluation, women_evaluation['FinalProbability'])
    production_model = fit_confidence_calibrator(women_history['BaseProbability'], women_history['Target'])
    require(production_model['optimizer_success'], production_model['optimizer_message'])
    production_model_summary = pd.DataFrame({'Feature': ['Base logit', 'Bounded-center logit'], 'Coefficient': production_model['coefficients'], 'FeatureScale': production_model['feature_scales']})
    seeded_women = set(women_seeds.loc[women_seeds['Season'].eq(TARGET_SEASON), 'TeamID'].astype(int).tolist())
    require(len(seeded_women) == 68, f"Expected 68 seeded women's teams; found {len(seeded_women)}")
    seeded_women_field_mask = (stage2_id_parts['Division'].eq('W') & stage2_id_parts['TeamA'].isin(seeded_women) & stage2_id_parts['TeamB'].isin(seeded_women)).to_numpy()
    require(int(seeded_women_field_mask.sum()) == 2278, "Unexpected number of seeded women's field matchups")
    base_field_probability = base_stage2_predictions.loc[seeded_women_field_mask, 'BaseProbability'].to_numpy(dtype=float)
    calibrated_field_probability, final_field_probability, field_logit_correction = apply_confidence_calibrator(base_field_probability, production_model)
    final_probability = base_stage2_predictions['BaseProbability'].to_numpy(dtype=float, copy=True)
    final_probability[seeded_women_field_mask] = final_field_probability
    submission = pd.DataFrame({'ID': base_stage2_predictions['ID'], 'Pred': final_probability})
    field_movement = np.abs(final_field_probability - base_field_probability)
    _, reversed_final_probability, _ = apply_confidence_calibrator(1.0 - base_field_probability, production_model)
    symmetry_error = float(np.max(np.abs(final_field_probability + reversed_final_probability - 1.0)))
    movement_summary = pd.DataFrame({'Measure': ["Seeded women's teams", 'Eligible field matchups', 'Mean absolute probability movement', 'Maximum absolute probability movement', 'Maximum symmetry error'], 'Value': [len(seeded_women), int(seeded_women_field_mask.sum()), float(field_movement.mean()), float(field_movement.max()), symmetry_error]})
    wide_women = validation_summary[(validation_summary['Division'] == 'Women') & (validation_summary['Period'] == '2015-2025')].iloc[0]
    recent_women = validation_summary[(validation_summary['Division'] == 'Women') & (validation_summary['Period'] == '2021-2025')].iloc[0]
    season_wins = int((women_season_results['Gain'] > 1e-12).sum())
    season_losses = int((women_season_results['Gain'] < -1e-12).sum())
    season_ties = int((women_season_results['Gain'].abs() <= 1e-12).sum())
    median_season_gain = float(women_season_results['Gain'].median())
    base_all = base_stage2_predictions['BaseProbability'].to_numpy(dtype=float)
    changed_rows = np.abs(final_probability - base_all) > 0.0
    men_mask = stage2_id_parts['Division'].eq('M').to_numpy()
    women_mask = stage2_id_parts['Division'].eq('W').to_numpy()
    nonfield_women_mask = women_mask & ~seeded_women_field_mask
    validate_probability_values(submission['Pred'], 'Final submission')
    require(submission.columns.tolist() == ['ID', 'Pred'], 'Submission columns are incorrect')
    require(submission['ID'].equals(sample_submission['ID']), 'Submission IDs are not in official order')
    require(not submission['ID'].duplicated().any(), 'Submission IDs are not unique')
    require(int(men_mask.sum()) == 66430, "Unexpected number of men's Stage 2 rows")
    require(int(women_mask.sum()) == 65703, "Unexpected number of women's Stage 2 rows")
    require(int(changed_rows.sum()) == 2278, 'Unexpected number of changed Stage 2 rows')
    require(int((changed_rows & men_mask).sum()) == 0, "A men's probability changed")
    require(int((changed_rows & nonfield_women_mask).sum()) == 0, "A non-field women's probability changed")
    validation_checks = pd.DataFrame([{'Check': "Broad women's historical gain", 'Observed': float(wide_women['Gain']), 'Requirement': '>= 0.00020', 'Passed': float(wide_women['Gain']) >= VALIDATION_LIMITS['broad_gain']}, {'Check': "Recent women's historical gain", 'Observed': float(recent_women['Gain']), 'Requirement': '>= 0.00010', 'Passed': float(recent_women['Gain']) >= VALIDATION_LIMITS['recent_gain']}, {'Check': 'Median complete-season gain', 'Observed': median_season_gain, 'Requirement': '> 0', 'Passed': median_season_gain > VALIDATION_LIMITS['median_season_gain']}, {'Check': 'Seasons improved', 'Observed': float(season_wins), 'Requirement': '>= 6', 'Passed': season_wins >= VALIDATION_LIMITS['seasons_improved']}, {'Check': 'Season bootstrap probability of positive gain', 'Observed': women_bootstrap['ProbabilityPositive'], 'Requirement': '>= 0.70', 'Passed': women_bootstrap['ProbabilityPositive'] >= VALIDATION_LIMITS['bootstrap_probability']}, {'Check': 'Largest positive-season contribution', 'Observed': women_bootstrap['LargestPositiveSeasonShare'], 'Requirement': '<= 0.40', 'Passed': women_bootstrap['LargestPositiveSeasonShare'] <= VALIDATION_LIMITS['largest_positive_season_share']}, {'Check': 'Mean field movement', 'Observed': float(field_movement.mean()), 'Requirement': '<= 0.005', 'Passed': float(field_movement.mean()) <= VALIDATION_LIMITS['mean_field_movement']}, {'Check': 'Maximum field movement', 'Observed': float(field_movement.max()), 'Requirement': '<= 0.03', 'Passed': float(field_movement.max()) <= VALIDATION_LIMITS['maximum_field_movement']}, {'Check': 'Maximum symmetry error', 'Observed': symmetry_error, 'Requirement': '<= 1e-12', 'Passed': symmetry_error <= VALIDATION_LIMITS['symmetry_error']}, {'Check': 'Changed rows are exactly the eligible field rows', 'Observed': float(changed_rows.sum()), 'Requirement': '= 2278', 'Passed': bool(np.array_equal(changed_rows, seeded_women_field_mask))}, {'Check': "Men's probabilities remain unchanged", 'Observed': float((changed_rows & men_mask).sum()), 'Requirement': '= 0', 'Passed': int((changed_rows & men_mask).sum()) == 0}, {'Check': "Non-field women's probabilities remain unchanged", 'Observed': float((changed_rows & nonfield_women_mask).sum()), 'Requirement': '= 0', 'Passed': int((changed_rows & nonfield_women_mask).sum()) == 0}])
    require(validation_checks['Passed'].all(), 'At least one final validation check failed')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    submission_path = OUTPUT_DIR / 'submission.csv'
    submission.to_csv(submission_path, index=False)
    saved_submission = pd.read_csv(submission_path)
    require(saved_submission['ID'].equals(submission['ID']), 'Saved ID order changed')
    maximum_saved_difference = float(np.max(np.abs(saved_submission['Pred'].to_numpy(dtype=float) - submission['Pred'].to_numpy(dtype=float))))
    require(maximum_saved_difference <= 2e-15, 'Saved probabilities changed unexpectedly')
    diagnostics = OUTPUT_DIR / 'validation' / 'women_calibration'
    diagnostics.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in {'validation.csv': validation_summary, 'season_gains.csv': women_season_results, 'calibration_trace.csv': validation_trace, 'acceptance.csv': validation_checks, 'movement_summary.csv': movement_summary, 'bootstrap.csv': pd.DataFrame([women_bootstrap])}.items():
        frame.to_csv(diagnostics / filename, index=False)
    predictions = OUTPUT_DIR / 'predictions' / 'final'
    predictions.mkdir(parents=True, exist_ok=True)
    combined_evaluation.to_csv(predictions / 'historical_oof.csv', index=False)
    model_record = json_native(production_model)
    model_record.update({'calibrated_weight': CALIBRATED_MODEL_WEIGHT, 'target_season': TARGET_SEASON, 'training_seasons': sorted(women_history['Season'].unique().tolist()), 'seeded_teams': sorted(seeded_women), 'probability_epsilon': PROBABILITY_EPSILON})
    (model_dir / 'women_calibration.json').write_text(json.dumps(model_record, indent=2) + '\n')
    summary = {'stage': 'women_calibration', 'submission_path': str(submission_path), 'rows': len(submission), 'changed_rows': int(changed_rows.sum()), 'historical_brier': float(wide_women['FinalBrier']), 'all_checks_passed': bool(validation_checks['Passed'].all()), 'maximum_save_reload_difference': maximum_saved_difference}
    (diagnostics / 'integrity_checks.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary
