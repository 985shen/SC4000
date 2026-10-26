"""Check that the report's EDA graphs agree with the competition source tables."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "visualizations/figures"
RAW = ROOT / "data/raw"
PERIODS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]


def test_seed_upsets_use_real_seeded_games():
    """Worse-seeded wins must be calculated from historical NCAA results."""
    summary = pd.read_csv(FIGS / "eda_seed_upset_counts.csv")
    assert len(summary) == 10
    assert summary.groupby("Division").Games.sum().to_dict() == {"Men": 619, "Women": 619}
    assert np.allclose(summary.Rate, summary.Upsets / summary.Games, atol=1e-12)
    assert summary.Rate.between(0, 1).all()
    assert (summary.Lower >= -1e-10).all() and (summary.Upper <= 1 + 1e-10).all()
    men_large_gap = summary.loc[(summary.Division == "Men") & (summary.GapGroup == "12–15")]
    women_large_gap = summary.loc[(summary.Division == "Women") & (summary.GapGroup == "12–15")]
    assert men_large_gap.Upsets.item() == 7 and men_large_gap.Games.item() == 82
    assert women_large_gap.Upsets.item() == 0 and women_large_gap.Games.item() == 80


def test_margin_distributions_match_competition_scores():
    """The margin boxplots describe actual men's and women's game scores."""
    summary = pd.read_csv(FIGS / "eda_scoring_margin_summary.csv")
    for division, letter in [("Men", "M"), ("Women", "W")]:
        for group, stem in [("Regular season", "RegularSeason"), ("NCAA tournament", "NCAATourney")]:
            frame = pd.read_csv(RAW / f"{letter}{stem}CompactResults.csv")
            frame = frame.loc[frame.Season.isin(PERIODS)]
            margins = frame.WScore - frame.LScore
            row = summary.loc[(summary.Division == division) & (summary.Type == group)].iloc[0]
            assert int(row.Games) == len(margins)
            assert float(row.Median) == float(margins.median())
            assert np.isclose(row.Q1, margins.quantile(.25))
            assert np.isclose(row.Q3, margins.quantile(.75))


def test_team_feature_correlations_are_valid():
    """The heatmap must display a symmetric correlation matrix, not invented values."""
    frame = pd.read_csv(FIGS / "eda_feature_correlations.csv", index_col=0)
    corr = frame.to_numpy()
    assert frame.shape == (7, 7)
    assert np.array_equal(frame.index.to_numpy(), frame.columns.to_numpy())
    assert np.allclose(corr, corr.T, atol=1e-12)
    assert np.allclose(np.diag(corr), np.ones(7), atol=1e-12)
    assert np.all(np.abs(corr) <= 1 + 1e-12)
    assert abs(frame.loc["Win rate", "Score margin"] - .9447) < .001


def test_all_visualizations_exist_and_open():
    """All 13 charts and diagrams remain valid PNGs without report-building code."""
    expected = [
        "eda_seed_upsets.png", "eda_scoring_margins.png", "eda_feature_correlations.png",
        "figure1_features.png", "figure2_pipeline.png", "figure3_temporal.png",
        "figure4_gains.png", "figure5_models.png", "figure6_ablation.png",
        "figure7_seasons.png", "figure8_confidence.png",
        "calibration_probability_curve.png", "bootstrap_brier_distribution.png",
    ]
    assert {p.name for p in FIGS.glob("*.png")} == set(expected)
    for filename in expected:
        picture = FIGS / filename
        assert picture.stat().st_size > 1000
        with Image.open(picture) as image:
            image.verify()


def test_figures_regenerate_without_word_report(tmp_path):
    """The figure-generation entry point must work without a report directory."""
    assert not (ROOT / "report").exists()
    command = [sys.executable, str(ROOT / "visualizations/create_report_figures.py")]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "Generated 13 report figures" in result.stdout
    assert {p.name for p in FIGS.glob("*.png")} == {
        "eda_seed_upsets.png", "eda_scoring_margins.png", "eda_feature_correlations.png",
        "figure1_features.png", "figure2_pipeline.png", "figure3_temporal.png",
        "figure4_gains.png", "figure5_models.png", "figure6_ablation.png",
        "figure7_seasons.png", "figure8_confidence.png",
        "calibration_probability_curve.png", "bootstrap_brier_distribution.png",
    }
