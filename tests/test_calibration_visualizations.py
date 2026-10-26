"""Confirm that confidence, bootstrap and reliability plots use saved predictions."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "visualizations/figures"
sys.path.insert(0, str(ROOT / "visualizations"))
from calibration_visualizations import (  # noqa: E402
    probability_curve, bootstrap_draws, reliability_bins, generate,
)


def test_curve_matches_the_original_fitted_calibrator():
    """The plotted curve must use the actual ridge-fit coefficients and cap."""
    from src.calibrate_women import apply_confidence_calibrator
    model_data = json.loads((ROOT / "data/reference/final/calibration_settings.json").read_text())
    final = model_data["FinalModel"]
    model = {
        "coefficients":final["Coefficients"],
        "feature_scales":final["FeatureScales"],
        "correction_limit":model_data["Configuration"]["LogitCorrectionCap"],
    }
    from pathlib import Path
    values=np.array([.02,.10,.35,.48,.50,.52,.65,.90,.98])
    output=probability_curve(values)
    _, originals, clipped = apply_confidence_calibrator(values, model)
    np.testing.assert_allclose(output.FinalProbability, originals,atol=1e-13)
    np.testing.assert_allclose(output.LogitShift,clipped,atol=1e-13)
    assert abs(output.loc[output.BaseProbability.eq(.5),"ProbabilityPointChange"].item())<1e-10
    assert np.max(np.abs(output.ProbabilityPointChange))<1.1


def test_bootstrap_distribution_matches_stored_statistics():
    """Reproduce all 50,000 whole-season draws with the archived random seed."""
    draws=bootstrap_draws()
    saved=pd.read_csv(ROOT / "data/reference/final/bootstrap.csv").iloc[0]
    assert len(draws)==int(saved.Replicates)==50000
    assert np.isclose(np.mean(draws>0), saved.ProbabilityPositive,rtol=0,atol=1e-12)
    assert np.isclose(np.quantile(draws,.025),saved.P025,rtol=0,atol=1e-12)
    assert np.isclose(np.quantile(draws,.975),saved.P975,rtol=0,atol=1e-12)
    assert np.quantile(draws,.025)<0<np.quantile(draws,.975)


def test_reliability_bins_cover_the_same_historical_womens_games():
    """Five fixed base-probability bins must preserve the same outcome labels."""
    bins=reliability_bins()
    assert len(bins)==5 and bins.Games.sum()==646
    assert bins.Games.min()>=120
    assert ((bins.EmpiricalWinRate>=bins.WilsonLower)&(bins.EmpiricalWinRate<=bins.WilsonUpper)).all()
    assert (bins.WilsonLower>=0).all() and (bins.WilsonUpper<=1).all()


def test_all_calibration_figures_regenerate(tmp_path):
    """Generate chart files without a Word report or an external ZIP."""
    assert not (ROOT/"report").exists()
    expected = generate(tmp_path)
    assert set(expected)=={
        "calibration_probability_curve.png",
        "bootstrap_brier_distribution.png",
        "figure8_confidence.png",
    }
    for name,p in expected.items():
        with Image.open(p) as image, Image.open(FIGURES/name) as archived:
            assert image.size==archived.size
            assert np.array_equal(np.asarray(image),np.asarray(archived))
