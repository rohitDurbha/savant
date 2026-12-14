# Savant

Savant turns a raw table into a finished analysis. It cleans the data, works out what every column means, chooses the numbers worth watching, builds the dashboard, forecasts and predicts where the data allows, and reports only the findings that hold up. A small open language model writes the plan for each analysis, and an engine built from scratch checks that plan and computes everything in it. The model is never allowed to type a number, so every figure links back to code that actually ran.

Try it in your browser at https://rohitdurbha.github.io/savant, where the engine runs on the real tables behind well-known dashboards or on a file of your own.

## Why findings are checked so strictly

Analysts and models both mistake noise for signal when they look at many slices of data. Savant treats that as the main failure to prevent, so every relationship between columns passes the same gates before anyone reads it.

1. Every test the scan runs goes into a ledger, and false discovery control runs over the whole ledger.
2. A finding needs a practical effect size, and pairs that follow from keys or hierarchies are never tested.
3. Near-perfect single-column relationships are flagged as likely leakage and never reported as insights.
4. A finding must hold again on rows the scan never explored, split by time when the table has dates.
5. A finding must reappear in most half-sample bootstraps before it is reported.

Findings that pass these gates are labeled as associations only. Savant does not claim causes from observational data.

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"
savant plant data/demo --null 2 --planted 2
savant analyze data/demo/plant-000.csv
savant calibrate --null 50 --planted 50
```

To ask questions through a local model, run any OpenAI-compatible server such as Ollama and point Savant at it.

```bash
savant ask data/demo/plant-000.csv "What drives score0?" --base-url http://localhost:11434/v1 --model qwen3.5:4b
```

## Calibration

The engine is tuned on two kinds of generated tables. Null tables have no real relationship between any two columns, so every finding on them is false. Planted tables carry known patterns, so they measure how much real signal still gets through. Development runs use their own seeds, and the held-out bench seed is never used to choose a setting.

## Training on Kaggle

The `kaggle` workflow builds the package, writes the held-out bench tables, publishes both as a private Kaggle dataset and pushes the notebooks in `kaggle/notebooks`, which then run on a free GPU. It needs two repository secrets, `KAGGLE_USERNAME` and `KAGGLE_TOKEN`, which come from the API section of your Kaggle settings. A run starts only when `kaggle/RUN` changes, so ordinary pushes never spend GPU quota, and every run is recorded in `docs/kaggle-runs.md`.

## Status

Savant is being widened from one skill to the whole job of an analyst, which covers cleaning, understanding columns, building a dashboard, finding relationships, forecasting and prediction. The engine, the analyst bench and the rule baseline are in place, and the model is trained on them next. Beside the generated tables there is now a real-table bench of thirteen public tables behind well-known dashboards, such as the Tableau Superstore, hotel booking and Telco churn dashboards and the Our World in Data CO2 explorer, each with a key written by hand. The phases and their gates are in `docs/PLAN.md`.

## License

The code is released under the MIT license.
