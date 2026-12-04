# Savant roadmap

## Live link

https://rohitdurbha.github.io/savant

The demo runs the statistics engine in the browser with Pyodide. It analyzes four demo tables and scores the engine against their planted truth, three public example tables, any small table at a cross-origin address and any local file, which never leaves the browser. It also shows the held-out bench results for the engine and for the guided model from `results/`.

The `pages` workflow builds the site, checks it in headless Chromium before publishing, then checks the live link the same way after every push and once a week.

**Note:** The link above will work once Rohit enables GitHub Pages from the repository settings. See the Needs Rohit section.

## Bugs found on the live site

1. Fixed. Tables under 500 rows, such as the 406-row cars table, said that nothing survived the checks, even when 31 of 33 tests passed false discovery control. They are too small for a held-out split, so nothing can be confirmed. Those findings now appear as grouped leads under their own heading and never as insights.
2. Fixed. The cleaning report listed parsed date formats as digit masks such as `9999-99-99`, which reads like a bad value. It now shows one real value per format.
3. Fixed. A long error message overflowed the page at phone width.
4. Fixed. GitHub Pages could not be switched on by the workflow token, so the first deploy published nothing. Each checked build now also goes to the `gh-pages` branch.

## Work items

1. Done. Publish an in-browser demo of the engine with the bench results.
2. In progress. Measure the missing confirmed pairs feedback on Kaggle. The agent loop now sends back confirmed pairs the answer left out, symmetric with the existing unverified pairs check. Notebook 08-eval-feedback started 2026-12-04. Results will be in `results/eval-05.json`.
3. Round three of self-play from the round two adapter, as planned at the end of Phase 2 in `docs/PLAN.md`, with seeds from 5,200,000.
4. Phase 3, rewards with GRPO, once the Phase 2 gate of 97% of confirmed pairs named is met.
5. Phase 4, the model-backed demo on a Hugging Face Space with a model card, after the distilled 2B model exists.

## Needs Rohit

1. **Turn on GitHub Pages.** Open the repository settings, then Pages, and set Source to GitHub Actions. The workflow token is not allowed to do this, and after it is on, every push deploys to rohitdurbha.github.io/savant with no further steps. The `gh-pages` branch is already up to date.
2. **Add an `HF_TOKEN` repository secret** with write access before Phase 4, so the model-backed demo can deploy to a Hugging Face Space. The in-browser demo does not need it.
