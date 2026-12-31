# Kaggle runs

Each row below records one Kaggle run. A run starts only when `kaggle/RUN` changes, and the publish workflow then rebuilds the bench dataset from the current code and runs the notebook named in that file.

| Date | Notebook | Reason |
| --- | --- | --- |
| 2026-11-05 | 00-baseline, versions 1 and 2 | First baseline, cancelled because the time split hid trends and version 2 was started by mistake |
| 2026-11-05 | 00-baseline, version 3 | Baseline with the interleaved time split, failed with out of memory after five tables |
| 2026-11-05 | 00-baseline, version 4 | Failed in its first minute because it mounted the previous dataset version |
| 2026-11-05 | 00-baseline, version 5 | Completed, results in results/baseline-00.json |
| 2026-11-09 | 00-baseline, version 6 | Completed, blind and guided results in results/baseline-01.json |
| 2026-11-10 | 01-real, version 1 | Completed, exposed six problems listed in PLAN.md, results in results/real-01.json |
| 2026-11-10 | 01-real, version 2 | Completed, results in results/real-02.json |
| 2026-11-10 | 02-reports, version 1 | Completed, CDC table missed as long, range placeholder zeros noted |
| 2026-11-10 | 02-reports, version 2 | Completed, CDC table analyzed by measure, counts noted as a problem |
| 2026-11-10 | 03-finetune, version 1 | First LoRA pilot, failed before training because the image had an old torchao that peft refuses, after the generator kept 357 of 358 conversations |
| 2026-11-10 | 03-finetune, version 2 | Completed, adapter trained, guided recall fell below the base model, results in results/finetune-01.json |
| 2026-11-10 | 03-finetune, version 3 | Completed, adapter fell behind the base model in guided mode after learning the planted mistakes, results in results/finetune-02.json |
| 2026-11-10 | 04-guided, version 1 | Completed, failed steps fell to 31% and date errors vanished, but two hard null tables gave many false pairs, results in results/guided-01.json |
| 2026-11-10 | 04-guided, version 2 | Completed, no false pairs on null or hard null tables and recall 0.784, results in results/guided-02.json |
| 2026-11-10 | 05-selfplay, version 1 | Completed probe, vLLM ran on both T4 cards at 745 runs per hour and kept 71 of 96 runs, results in results/selfplay-probe.json |
| 2026-11-10 | 05-selfplay, version 2 | Completed, kept 1,482 of 2,000 runs and chose 621 conversations from 462 tables, results in results/selfplay-full.json |
| 2026-11-11 | 06-train, version 1 | Completed, held-out loss fell from 0.20 to 0.116 over two epochs in 2.6 hours, results in results/train-03.json |
| 2026-11-11 | 07-eval, version 1 | Stopped after the base model, because the newest peft refused to import beside the torchao that Kaggle preinstalls |
| 2026-11-11 | 07-eval, version 2 | Stopped after the base model again, because the engine process of the first vLLM server outlived it and still held the GPU when the merged checkpoint started |
| 2026-11-11 | 07-eval, version 3 | Completed, chose the epoch 1.0 checkpoint, which beat the base model on seen and unseen bench tables but missed the Phase 2 gate, results in results/eval-03.json |
| 2026-11-11 | 05-selfplay, version 3 | Completed round two from the round one adapter, kept 1,933 of 2,400 runs and chose 722 conversations from 550 tables, results in results/selfplay-round2.json |
| 2026-11-11 | 06-train, version 2 | Completed round two training, held-out loss fell from 0.20 to 0.078 over two epochs in 3.1 hours, results in results/train-04.json |
| 2026-11-12 | 07-eval, version 4 | Completed, chose the round two checkpoint at epoch 1.5, which named no false pair on any null table and needed the fewest rounds but still missed the 97% target for confirmed pairs, results in results/eval-04.json |
| 2026-12-04 | 08-eval-feedback, version 1 | Never started, because Kaggle refused the push after the weekly GPU quota of 30 hours ran out, while the workflow still reported success |
| 2026-12-09 | 08-eval-feedback, version 1 | Completed, with the missing confirmed pairs feedback the round two adapter named 111 of 114 confirmed pairs across the three bench groups, up from 97 in eval-04, with no false pair on any null table, results in results/eval-05.json |
| 2026-12-10 | 05-selfplay, version 4 | Completed round three from the round two epoch-1.5 adapter with seeds from 5,200,000 and the feedback active, kept 2,204 runs and chose 677 conversations from 586 tables, results in results/selfplay-round3.json |
| 2026-12-12 | kaggle-archive | Copied the round two epoch-1.5 adapter into the private savant-round2-adapter dataset, because retraining replaces the 06-train output that held its only copy |
| 2026-12-12 | 06-train, version 3 | Completed, round three adapter trained on 607 of the 677 round three conversations with 70 held out, 152 steps in 9,873 seconds, results in results/train-05.json |
| 2026-12-13 | 07-eval, version 5 | Completed, the round three epoch-1.5 adapter named 105 of 114 confirmed pairs across the bench groups against 111 for the round two adapter, so round three regressed and round two stays the best, results in results/eval-06.json |
| 2026-12-13 | 09-analyst-eval, version 1 | Failed for every table after about three hours in the queue. The base model wrote some plan entries as plain strings, such as predict as a list of column names, and the validator crashed on them instead of sending a correction. The rule baseline in the same run matched results/analyst-baseline.json |
| 2026-12-13 | 09-analyst-eval, version 2 | Completed after about eight hours in the queue with no crash, but the base model wrote no valid plan on any of the 60 tables. 53 of its 89 code steps were the word python, copied from the prompt, 19 read a data.csv file that does not exist, and its plans reversed roles, used its own shape for cleaning steps and put invented numbers in the headline. Results in results/analyst-eval-00.json |
| 2026-12-13 | 09-analyst-eval, version 3 | Completed after about four and a half hours in the queue. With the example plan the base model wrote a valid plan on 59 of 60 tables with no failed code step, in 2.57 rounds on average, and scored 0.58 overall against 0.52 for the rules, 0.49 against 0.41 on renamed tables. 9 runs graded 0.75 or more. Results in results/analyst-eval-01.json |
| 2026-12-13 | 09-analyst-eval, version 4 | Completed overnight. The base model scored 0.25 on the 26 real-table tasks against 0.53 for the rules, with only 54% of its plans valid, and 0.52 on the generated tables against 0.52 for the rules. Results in results/analyst-eval-02.json |
| 2026-12-31 | 09-analyst-eval, version 5 | Never started, because Kaggle refused the push with its weekly GPU quota of 30 hours used up. It was meant for R3. The base model plans the 92 real dev tasks three ways, with a per-table JSON Schema, with the current code loop and with the same JSON prompt but no grammar, recorded in docs/experiments/R3.md |
