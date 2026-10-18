# Run the tournament predictions

Use Python 3.13. From the extracted `SC4000` folder, run:

```bash
python -m pip install -r requirements.txt
jupyter lab main.ipynb
```

## Replay

In the first code cell, set:

```python
MODE = "replay"
```

Run all cells from top to bottom. This reuses the saved base predictions and
refits the final women's calibration. The prediction CSV is:

```text
outputs/submission.csv
```

## Rebuild

Change the same cell to:

```python
MODE = "rebuild"
```

Restart the kernel and run all cells from top to bottom. This trains from
`data/raw/`, blends the predictions, and evaluates the calibration steps.
The prediction CSV is:

```text
outputs/rebuild/submission.csv
```

Rebuilt predictions can differ from the saved historical predictions.
Both CSVs contain `ID` and `Pred`, where `Pred` is the lower-ID team's win probability.
