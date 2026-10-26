"""Reproducible calibration and uncertainty figures for the NCAA prediction report.

Run from anywhere:
    python visualizations/calibration_visualizations.py

All values come from bundled, previously saved historical predictions and
calibration settings. Tournament labels are used only for validation plots;
these plots do not retrain or alter any model or submitted probability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/reference/final"
OUT = ROOT / "visualizations/figures"
NAVY, GREY, INK, RED = "#285a78", "#9aaab7", "#1c2d3b", "#b0635f"
GRID = "#dce4e8"


def model_parameters() -> dict:
    """Load coefficients, feature scales, logit cap, and blend weight from the accepted run."""
    data = json.loads((DATA / "calibration_settings.json").read_text())
    return {
        "coefficients": np.asarray(data["FinalModel"]["Coefficients"], dtype=float),
        "feature_scales": np.asarray(data["FinalModel"]["FeatureScales"], dtype=float),
        "correction_cap": float(data["Configuration"]["LogitCorrectionCap"]),
        "blend_weight": float(data["Configuration"]["ChallengerExposure"]),
        "seed": int(data["Configuration"]["RandomSeed"]),
        "replicates": int(data["Configuration"]["BootstrapReplicates"]),
    }


def probability_curve(probabilities: np.ndarray | None = None) -> pd.DataFrame:
    """Apply the saved, bounded, two-feature correction across base probabilities."""
    p = np.linspace(0.01, 0.99, 401) if probabilities is None else np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
        raise ValueError("Calibration curve inputs must be strictly within (0,1)")
    model = model_parameters()
    z = np.log(p / (1 - p))
    features = np.column_stack((z, z / (1 + z*z))) / model["feature_scales"]
    raw_shift = features @ model["coefficients"]
    shift = np.clip(raw_shift, -model["correction_cap"], model["correction_cap"])
    calibrated = 1 / (1 + np.exp(-(z + shift)))
    final = (1 - model["blend_weight"]) * p + model["blend_weight"] * calibrated
    return pd.DataFrame({"BaseProbability":p,"FinalProbability":final,
                         "ProbabilityPointChange":(final-p)*100,"LogitShift":shift})


def bootstrap_draws() -> np.ndarray:
    """Resample complete seasons with the original RNG seed and game-count weighting."""
    params = model_parameters()
    seasons = pd.read_csv(DATA / "season_gains.csv").sort_values("Season")
    if len(seasons) != 10 or seasons.Games.le(0).any():
        raise ValueError("Expected ten completed validation tournaments")
    sampled = np.random.default_rng(params["seed"]).integers(
        0, len(seasons), size=(params["replicates"], len(seasons))
    )
    total = seasons.TotalGain.to_numpy(float)[sampled].sum(axis=1)
    games = seasons.Games.to_numpy(float)[sampled].sum(axis=1)
    draws = total / games
    saved = pd.read_csv(DATA / "bootstrap.csv").iloc[0]
    for key, computed in {
        "ProbabilityPositive":np.mean(draws > 0),
        "MeanGain":np.mean(draws),
        "P025":np.quantile(draws, .025),
        "Median":np.median(draws),
        "P975":np.quantile(draws, .975),
    }.items():
        if not np.isclose(computed, float(saved[key]), rtol=0, atol=1e-12):
            raise ValueError(f"Bootstrap reproduction mismatch for {key}")
    return draws


def reliability_bins() -> pd.DataFrame:
    """Group the same women's games in five base-probability quantile bins."""
    predictions = pd.read_csv(DATA / "historical_oof.csv")
    women = predictions.loc[predictions.Division.eq("W")].copy()
    if len(women) != 646:
        raise ValueError("Expected 646 historical women's tournament games")
    women["Bin"] = pd.qcut(women.V9Probability, q=5, labels=False, duplicates="raise")
    grouped = women.groupby("Bin", sort=True)
    summary = grouped.agg(Games=("Target","size"), Wins=("Target","sum"),
                          EmpiricalWinRate=("Target","mean"),
                          BaseMean=("V9Probability","mean"),
                          FinalMean=("V10Probability","mean")).reset_index()
    # Wilson 95% binomial interval. Show uncertainty of observed win frequencies.
    z = 1.96
    n = summary.Games.to_numpy(float)
    phat = summary.EmpiricalWinRate.to_numpy(float)
    center = (phat + z*z/(2*n))/(1+z*z/n)
    half = (z/(1+z*z/n))*np.sqrt(phat*(1-phat)/n + z*z/(4*n*n))
    summary["WilsonLower"] = center-half
    summary["WilsonUpper"] = center+half
    if int(summary.Games.sum()) != 646 or len(summary) != 5:
        raise ValueError("Reliability plot must contain five bins covering 646 games")
    return summary


def setup():
    """Use legible, clean, single-column figures without code screenshots."""
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":10.1,
        "axes.labelsize":10.3, "xtick.labelsize":9.9, "ytick.labelsize":9.9,
        "legend.fontsize":9.6,"savefig.dpi":320,
        "axes.spines.top":False,"axes.spines.right":False,
    })


def save_plot(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.10, facecolor="white")
    plt.close(fig)


def draw_calibration_curve(path: Path):
    """Visualize the fitted final probability adjustment in percentage points."""
    df = probability_curve()
    fig, ax = plt.subplots(figsize=(3.34,2.12))
    x, delta = df.BaseProbability.to_numpy(), df.ProbabilityPointChange.to_numpy()
    ax.plot(x,delta,color=NAVY,lw=1.75)
    ax.axhline(0,color=INK,lw=.75)
    ax.axvline(.5,color=GREY,lw=.8,linestyle="--")
    ax.fill_between(x, 0, delta, color=NAVY, alpha=.12)
    ax.set_xlabel("Original win probability")
    ax.set_ylabel("Adjustment (percentage points)")
    ax.set_xlim(0,1);ax.set_ylim(-1.2,1.2)
    ax.set_xticks([0,.25,.5,.75,1],['0','0.25','0.50','0.75','1'])
    ax.grid(axis="y",color=GRID,lw=.65);ax.set_axisbelow(True)
    fig.subplots_adjust(left=.205,right=.99,bottom=.25,top=.97)
    save_plot(fig,path)


def draw_bootstrap(path: Path):
    """Show the distribution of complete-season bootstrap Brier improvements."""
    g = bootstrap_draws() * 1e4  # Scale only the plot, not the analysis.
    lower, upper = np.quantile(g,[.025,.975])
    fig, ax = plt.subplots(figsize=(3.35,2.17))
    counts,edges = np.histogram(g,bins=38)
    for i,height in enumerate(counts):
        left,right=edges[i:i+2]
        ax.bar(left,height,width=right-left,align="edge",color=RED if right<=0 else GREY,
               alpha=.88,edgecolor="white",linewidth=.4)
    ax.axvline(0,color=INK,lw=1.1,label="Zero gain")
    ax.axvline(lower,color=RED,lw=1.15,linestyle="--")
    ax.axvline(upper,color=NAVY,lw=1.15,linestyle="--")
    ax.set_xlabel("Brier gain (×10⁻⁴)")
    ax.set_ylabel("Bootstrap samples")
    ax.grid(axis="y",color=GRID,lw=.65);ax.set_axisbelow(True)
    fig.subplots_adjust(left=.20,right=.99,bottom=.25,top=.96)
    save_plot(fig,path)


def draw_confidence_reliability(path: Path):
    """Combine existing confidence gains with a five-bin reliability diagnostic."""
    confidence = pd.read_csv(DATA / "confidence_bins.csv")
    bins = reliability_bins()
    fig,(ax1,ax2) = plt.subplots(nrows=2,figsize=(3.40,3.75),gridspec_kw={"height_ratios":[1,1.30]})
    labels=["Extreme","Strong","Moderate","Near 0.5"]
    gain = confidence.GainVsV9.to_numpy(float)*1e4
    ypos = np.arange(4)[::-1]
    ax1.barh(ypos,gain,color=[NAVY if value >= 0 else RED for value in gain],height=.62)
    ax1.axvline(0,color=INK,lw=.8)
    ax1.set_yticks(ypos,labels)
    ax1.set_xlabel("Brier improvement (×10⁻⁴)")
    ax1.set_title("A. Gain by original confidence",fontsize=10.4,pad=5)
    ax1.grid(axis="x",color=GRID,lw=.6);ax1.set_axisbelow(True)
    ax2.plot([0,1],[0,1],linestyle="--",color="#6c7d87",lw=.95,label="Ideal")
    observed=bins.EmpiricalWinRate.to_numpy(float)
    lower=bins.WilsonLower.to_numpy(float)
    upper=bins.WilsonUpper.to_numpy(float)
    for idx,(col,marker,offset,label) in enumerate([
        (GREY,"o",-.008,"Before"), (NAVY,"s",+.008,"After")
    ]):
        x = bins.BaseMean.to_numpy(float) if idx == 0 else bins.FinalMean.to_numpy(float)
        ax2.errorbar(x+offset,observed,yerr=[observed-lower,upper-observed],
                     color=col,marker=marker,markersize=3.6,linestyle="none",
                     capsize=2.0,lw=.9,label=label)
    ax2.set_xlim(-.02,1.02);ax2.set_ylim(-.02,1.02)
    ax2.set_xticks([0,.25,.5,.75,1],['0','0.25','0.50','0.75','1'])
    ax2.set_yticks([0,.25,.5,.75,1],['0','0.25','0.50','0.75','1'])
    ax2.set_xlabel("Mean predicted win probability")
    ax2.set_ylabel("Observed win fraction")
    ax2.set_title("B. Reliability by five fixed bins",fontsize=10.4,pad=5)
    ax2.grid(color=GRID,lw=.6);ax2.set_axisbelow(True)
    ax2.legend(loc="lower right",frameon=False,ncol=3,fontsize=9.2,
               handletextpad=.3,columnspacing=.6)
    fig.subplots_adjust(left=.23,right=.98,top=.975,bottom=.115,hspace=.58)
    save_plot(fig,path)


def generate(output_dir: Path = OUT):
    setup()
    output_dir.mkdir(parents=True,exist_ok=True)
    paths = {
        "calibration_probability_curve.png":output_dir/"calibration_probability_curve.png",
        "bootstrap_brier_distribution.png":output_dir/"bootstrap_brier_distribution.png",
        "figure8_confidence.png":output_dir/"figure8_confidence.png",
    }
    draw_calibration_curve(paths["calibration_probability_curve.png"])
    draw_bootstrap(paths["bootstrap_brier_distribution.png"])
    draw_confidence_reliability(paths["figure8_confidence.png"])
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    args=parser.parse_args()
    result=generate(args.output_dir)
    for file in result.values():print("Generated:", file)
