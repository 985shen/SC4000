# SC4000 - Machine Learning

## Members

- Ong Jee Shen
- Renee Teo Rui Ning
- Radinka Shanmuganantham
- Lee Xing Juan Rennie
- Nah Wei Jie

# March Machine Learning Mania 2026

- Score: 0.1272030
- Ranking: 311/3462 (Top 10%)

## How the predictions are built

In **rebuild** mode, the pipeline trains two models on historical games. One estimates team strength and the other uses tournament seed history. The pipeline averages their probabilities and evaluates a calibration adjustment for the men's games. **Replay** starts from the archived predictions at that point. Both modes then fit the women's calibration and validate the submission.

```mermaid
flowchart TD
    Raw["35 competition CSVs"] --> Features["Rebuild matchup features"]
    Features --> Strength["Team-strength model"]
    Features --> Seed["Seed-history model"]
    Strength --> Blend["Average predicted probabilities"]
    Seed --> Blend
    Blend --> Men["Evaluate men's calibration"]
    Men --> Women["Fit and apply women's calibration"]
    Replay["Replay archived predictions after men's calibration"] --> Women
    Raw --> Women
    Women --> Output["Write submission.csv"]
    Output --> Verify["Validate matchup IDs and probabilities"]
```

## Dataset

1. Open the [March Machine Learning Mania 2026 data page on Kaggle](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data) to download the CSVs.
2. Create `data/raw/` in the repository root and extract the 35 CSVs into it.
3. After installing the Python dependencies, run `python -m pytest -q tests/test_inputs.py` from the repository root to check the dataset.

## Run the predictions

Before running replay or rebuild, download the competition archive from the [Kaggle data page](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data). Create `data/raw/` at the repository root and extract all 35 CSV files directly into it.

Then run these commands from the repository root using Python 3.13.

```bash
python -m pip install -r requirements.txt
jupyter lab main.ipynb
```

Set `MODE` in the first code cell of the notebook, restart the kernel, and run all cells in order.

| Mode | When to use it | Prediction file |
| --- | --- | --- |
| `"replay"` (default) | Reproduce the archived submission using saved base predictions. | `outputs/submission.csv` |
| `"rebuild"` | Train the models from raw data. Rebuilt probabilities can differ from the archive. | `outputs/rebuild/submission.csv` |

The same pipeline runs from the command line with `python -m src.pipeline --mode replay` or `python -m src.pipeline --mode rebuild`.

## Results and calibration

Brier score is used to evaluate forecast quality on historical games, the mean squared difference between the predicted win probability and the outcome (1 for a win, 0 for a loss). Lower scores are better.

Across 646 women's tournament games from 2015 through 2025, calibration lowered the historical Brier score from 0.13525 to 0.13501. The improvement varied by period. [Historical validation results](data/reference/final/validation.csv)

![Brier score improvement by confidence level and observed win rates before and after calibration](visualizations/figures/figure8_confidence.png)

In panel A, bars to the right of zero indicate a lower Brier score after calibration.
Panel B groups 646 historical women's tournament games by their original predicted win probability.
For each group, the circle and square show the mean prediction before and after calibration.
The dashed diagonal marks agreement with the observed win rate. For example, a well-calibrated
70% prediction corresponds to a win in about seven out of ten games.

## Explore the project

- Run the workflow one stage at a time in the [prediction notebook](main.ipynb).
- Follow how each stage selects its inputs and writes its outputs in the [Python pipeline](src/pipeline.py).
- Explore alternative modeling approaches in the [experiment notebooks](experiments/) and inspect the [evaluation figures](visualizations/figures/).
