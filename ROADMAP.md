# Savant roadmap

## Live link

https://rohitdurbha.github.io/savant

The demo runs the statistics engine in the browser with Pyodide. It analyzes four demo tables and scores the engine against their planted truth, three public example tables, any small table at a cross-origin address and any local file, which never leaves the browser. It also shows the held-out bench results for the engine and for the guided model from `results/`.

The `pages` workflow builds the site, checks it in headless Chromium before publishing, then checks the live link the same way after every push and once a week.

## Bugs found on the live site

1. Fixed. Tables under 500 rows, such as the 406-row cars table, said that nothing survived the checks, even when 31 of 33 tests passed false discovery control. They are too small for a held-out split, so nothing can be confirmed. Those findings now appear as grouped leads under their own heading and never as insights.
2. Fixed. The cleaning report listed parsed date formats as digit masks such as `9999-99-99`, which reads like a bad value. It now shows one real value per format.
3. Fixed. A long error message overflowed the page at phone width.
4. Fixed. GitHub Pages could not be switched on by the workflow token, so the first deploy published nothing. Each checked build now also goes to the `gh-pages` branch.

## Work items

1. Done. Publish an in-browser demo of the engine with the bench results.
2. Done on 2026-12-09. Measure the missing confirmed pairs feedback on Kaggle. With the feedback, the round two adapter named 111 of 114 confirmed pairs (97.4%, up from 85.1%) with no false pair on any null table. The seen group sits at 95.7% and the fresh group fails half of its few code steps, so the Phase 2 gate is close but not yet passed. Results are in `results/eval-05.json`.
3. Done on 2026-12-13. Round three of self-play regressed, naming 105 of 114 confirmed pairs against 111 for round two, so round two stays the best adapter. Relationship conversations will be mixed into analyst self-play. Results in `results/eval-06.json`.
4. Done on 2026-12-20. Forecast engine improved with two exponential smoothing methods: Holt's damped trend for non-seasonal data and Holt-Winters additive for seasonal data. Both use grid-searched smoothing parameters and compete on backtest MAE. Average real-table forecast score rose from 0.6298 to 0.6728, with owid_co2 jumping from 0.50 to 0.89. Tables stuck at 0.50 (no skill) dropped from five to four. No existing table regressed. The four remaining tables (superstore, netflix, global_temp, sp500) resist improvement because their holdout periods contain structural breaks, holiday effects or random-walk behavior that backtesting cannot anticipate.
5. Research roadmap items R1 to R12 in `docs/PLAN.md`, worked in order with a gate fixed for each.
   - [x] R1 intervals and paired tests on both benches, done on 2026-12-25. Rules score 0.53 [0.42, 0.64] on real tables, and the December 14 base model trails them by 0.28 [0.07, 0.48] with a sign-flip p of 0.016. Details are in `docs/experiments/R1.md`.
   - [x] R2 a real bench of at least 60 tables with a frozen test split, done on 2026-12-30. The bench holds 61 tables (46 dev, 15 test, split by publisher), the provisional blind role annotation gives kappa 0.62 and AC1 0.63, and on the full dev split the gold plans score 0.97 [0.95, 0.98] against 0.55 [0.50, 0.60] for the rules. Details are in `docs/experiments/R2.md` and `results/real-dev.json`.
   - [ ] R3 grammar-constrained plans
   - [ ] R4 plans split into short calls with a rationale field
   - [ ] R5 cleaning fixes proposed by the engine and judged by the model
   - [ ] R6 role priors and role remapping
   - [ ] R7 rolling-origin forecast selection against seasonal naive with stronger methods
   - [ ] R8 TabPFN against gradient boosting for prediction
   - [ ] R9 base model comparison
   - [ ] R10 analyst self-play on corrupted real tables
   - [ ] R11 rewards with group-relative training
   - [ ] R12 critic, sequential hypothesis tests and the model-backed demo on a Hugging Face Space

## Needs Rohit

1. **Turn on GitHub Pages.** Done on 2026-12-09. Open the repository settings, then Pages, and set Source to GitHub Actions. The workflow token is not allowed to do this, and after it is on, every push deploys to rohitdurbha.github.io/savant with no further steps. The `gh-pages` branch is already up to date.
2. **Add an `HF_TOKEN` repository secret** with write access before Phase 4, so the model-backed demo can deploy to a Hugging Face Space. The in-browser demo does not need it.
