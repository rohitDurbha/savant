# Savant plan

## What Savant is for

Savant is meant to work the way a good analyst does. Handed a raw table, it should clean it, work out what every column is and how the columns relate, decide which numbers matter, chart them as a dashboard, and judge where forecasting or prediction makes sense. A statistics engine computes every number, so every figure in a Savant report traces back to code that ran. A small open model makes the analyst decisions, and it is never allowed to type a number.

Until December 2026 the model was trained on one narrow skill. It read the relationships that the engine had already confirmed and named them back without inventing false ones. That work is recorded below as the relationship skill, and it stays part of Savant. The plan from December 12, 2026 widens the model to the whole job, as five skills with their own benchmarks.

## The five analyst skills

| Skill | What the model decides | What the engine does | How it is graded |
| --- | --- | --- | --- |
| Clean | Fixes the engine cannot guess, such as a missing code like -999, zeros that stand for missing values and repeated rows | Fixes formats on its own, then applies the model's fixes | Planted damage that was fixed, with wrong fixes counted against it |
| Understand | The role of every column, such as time, a measure that adds up, a level that is averaged, a group, an entity or an id | Profiles every column and shows the model a data card | Columns given the right role, with half credit for a near miss |
| Dashboard | Headline measures and up to eight panels, such as trends, the shape of a typical year, ranked groups, comparisons and distributions | Builds every number, chart and sentence | Whether the dashboard leads with the measure that matters and shows the planted season, trend and leading group |
| Relationships | Which confirmed relationships to report and how to explain them | Runs every test through the five guarded checks | Planted pairs named, no false pairs, as before |
| Forecast and predict | Which measures are worth forecasting, at what grain and horizon, and which column is worth predicting | Compares forecasting methods on a backtest and tests prediction on held-out rows | Forecast skill against the real future held back from the table, and whether the predictable column was chosen |

The model answers in analyst mode (`savant/analyst.py`). It sees the data card and plain checks on the raw values, may run short code to look closer, and then writes one JSON plan (`savant/plan.py`). The engine validates the plan, sends back plain errors at most twice, and executes it.

## The analyst bench

The analyst tasks (`savant/atasks.py`) are raw tables in three shapes, which are an event log of orders, a regular daily series and a panel of stores tracked month by month. Each one carries the truth about its columns, planted damage, a planted season, trend and leading group, three months of real future values held back for the forecast, and a column that can be predicted. About half of the tables have their columns renamed to col_1, col_2 and so on, so a planner has to read the values and cannot lean on names.

The bench is 60 tables from seed 20261212, 20 of each shape, and it is never used to choose a setting. Self-play uses development tables from seed 7,000,000 upward. Because every evaluation since December 12 has read it, it now counts as a development bench. Seed 20261225 is reserved as the frozen generated test bench, has never been generated, and is read only to confirm a decision already made.

## Baseline from the built-in rules

The dashboard on the website is built by hand-written rules today. They are graded on the bench as the baseline the model has to beat (`results/analyst-baseline.json`).

| Tables | Clean | Understand | Dashboard | Forecast | Predict | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Real column names, 31 tables | 0.69 | 0.92 | 0.77 | 0.48 | 0.19 | 0.61 |
| Renamed columns, 29 tables | 0.48 | 0.75 | 0.47 | 0.08 | 0.29 | 0.41 |
| All 60 tables | 0.59 | 0.84 | 0.63 | 0.29 | 0.24 | 0.52 |

Since December 25 every summary also carries 95% intervals clustered by table (`savant/evalstats.py`). With the December 20 forecaster the rules score 0.52 [0.47, 0.57] overall on all 60 generated tables and 0.53 [0.42, 0.64] on the 13 real tables, and gold plans score 0.95 [0.93, 0.98] on the real tables. The method, every skill with its interval and the reanalysis of the December 14 base model are in `docs/experiments/R1.md`.

The rules lose a third of their score once the names are gone, and they do worst on the order log at 0.37 overall, where they lead with the unit price over the revenue. These are the gaps the model is trained to close.

## Where the untrained model starts

The base model, Qwen3 4B Instruct with no adapter, was graded on the same 60 tables with one greedy plan each (`results/analyst-eval-01.json`). Its first run produced no valid plan, because the prompt never showed a complete example and printed a code placeholder that the model copied. With a complete example plan in the prompt it wrote a valid plan on 59 of the 60 tables, failed none of its 83 code steps and needed 2.57 rounds on average.

| Planner and tables | Clean | Understand | Dashboard | Forecast | Predict | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Rules, real names | 0.69 | 0.92 | 0.77 | 0.48 | 0.19 | 0.61 |
| Base model, real names | 0.67 | 0.91 | 0.68 | 0.27 | 0.81 | 0.67 |
| Rules, renamed | 0.48 | 0.75 | 0.47 | 0.08 | 0.29 | 0.41 |
| Base model, renamed | 0.63 | 0.73 | 0.57 | 0.18 | 0.34 | 0.49 |
| Rules, all 60 | 0.59 | 0.84 | 0.63 | 0.29 | 0.24 | 0.52 |
| Base model, all 60 | 0.65 | 0.82 | 0.63 | 0.22 | 0.58 | 0.58 |

The untrained model already edges past the rules overall, mostly because it chooses a sensible column to predict and spots more of the planted damage on renamed tables. It is weaker at forecasting, where it often forecasts the wrong measure or averages one that should be summed, and its dashboards on named tables are less complete than the rules. Only 9 of its 60 runs graded 0.75 or more, which is the self-play keep bar, so Phase C starts from a model that is valid almost every time but good only some of the time. That is the situation ReST-EM is built for, since sampling several plans per table and keeping the best should find many more runs above the bar.

## The real-table bench

The synthetic bench only shows how well Savant handles tables from its own generator, so a second bench was added on December 13, 2026. It holds thirteen public tables that analysts have built well-known dashboards on, each pinned to one commit on GitHub and checked by its sha256 (`src/savant/realbench.py`). Every table has a key written by hand after reading the raw file, which lists the real problems a plan must fix, the roles a careful analyst could defend for each column, what the dashboard has to show, what to forecast and what is worth predicting. The newest rows of every table with a time column are held back, so a forecast is scored on what really happened. Every table is planned twice, once with its real column names and once renamed to col_1, col_2 and so on.

| Table | Dashboards the key is modelled on | What a good plan has to notice |
| --- | --- | --- |
| Superstore | Tableau Viz of the Day Superstore sales dashboards | 806 rows from the Returns and People sheets pasted under the orders, and profit margin as a derived metric |
| Hotel bookings | Hotel demand dashboards in Tableau and Power BI | The arrival date is split over three columns with month names, cancellation rate is the average of a 0 and 1 column, and revenue is ADR times nights |
| Telco churn | The PwC Switzerland Power BI churn case | Churn is Yes or No and has to become a rate, and lost revenue comes from churn times monthly charges |
| HR attrition | IBM HR analytics attrition dashboards | Attrition is Yes or No, and three columns hold one value on every row |
| Netflix titles | Netflix catalogue dashboards in Tableau | Titles are counted, since the table has no measure, and dates are written as words |
| Spotify songs | Spotify genre and popularity dashboards | A track repeats once for every playlist it sits on |
| Chocolate ratings | Flavors of Cacao dashboards | Cocoa percent is written with a percent sign |
| Fremont Bridge | Seattle DOT bike counter dashboard | Hourly counts with AM and PM times, best shown as an hour by weekday pattern |
| Bike share | Capital Bikeshare demand dashboards | Casual plus registered equals the total, so the share of casual riders is the useful metric |
| Walmart | Walmart sales forecasting dashboards | Dates are written day first and stores form a weekly panel |
| Global temperature | NASA GISS and NOAA anomaly dashboards | Two sources are stacked in one column, so each needs its own line |
| S&P 500 | Shiller data dashboards such as multpl | One hundred and fifty years of monthly prices that wander like a random walk |
| CO2 by country | Our World in Data CO2 explorer | Rows such as World, Africa and High-income countries sum the countries above them and have no iso_code |

The plan format grew to cover what real tables need. A plan can now drop rows where a column is empty, drop a column that never changes, treat impossible values as missing, turn a yes or no column into 1 and 0, build a date from year, month and day columns, keep one row per key, and derive a measure from two columns by adding, subtracting, multiplying or dividing them. The grader names a derived measure by what it computes, so a margin earns credit whatever the plan calls it.

| Planner and tables | Clean | Understand | Dashboard | Forecast | Predict | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Gold plans, all 26 | 1.00 | 1.00 | 1.00 | 0.77 | 1.00 | 0.95 |
| Rules, real names | 0.62 | 0.83 | 0.54 | 0.38 | 0.35 | 0.54 |
| Rules, renamed | 0.62 | 0.80 | 0.42 | 0.34 | 0.38 | 0.51 |
| Untrained model, real names | 0.04 | 0.59 | 0.32 | 0.29 | 0.46 | 0.34 |
| Untrained model, renamed | 0.00 | 0.36 | 0.16 | 0.12 | 0.15 | 0.16 |

The gold plans earn full marks on every skill except forecasting, which confirms that the keys and the grader agree with each other. On real data, half of the forecast grade is for choosing the right measure, grain and sum or mean, and the other half for beating a repeat of the last value on the held-back rows. The gold plans originally stopped at 0.74 because the engine's forecaster did no better than that repeat on five of the thirteen tables. After adding Holt's damped trend and Holt-Winters additive smoothing, the gold plans reach 0.77, with the CO2 table jumping from 0.50 to 0.89. Four tables still sit at 0.50 (Superstore holiday quarter, Netflix late 2020, global temperature monthly noise and the S&P 500 random walk). The rules fall apart on the hotel bookings at 0.20 and on the CO2 table at 0.24, since they cannot build a date from parts and they add the continent rows into every total.

Building the bench found eight engine bugs, all now fixed. The cleaner could not read times written with AM and PM or months written as 1880-01. A forecast that counts rows crashed. Yearly trends refused to draw more than 90 years. A season panel failed on data shorter than two years, and hourly data with a measure had no hour by weekday view. Two panels of one kind silently replaced each other, and a trend starting at zero divided by zero. Results are in `results/real-baseline.json`, and notebook 09 now scores the model on this bench beside the synthetic one.

The untrained model was scored on this bench on December 14, 2026 (`results/analyst-eval-02.json`), and it scored 0.25 overall against 0.53 for the rules. Only 54% of its plans were accepted by the engine, against 98% on the generated tables. Its plans broke in three repeated ways. On wide tables such as HR attrition, with 35 columns, the plan grew long enough to be cut off mid-JSON. It dropped columns and then could not work out that a dropped column needs no role. It also invented roles such as target and put trend panels on tables with no time column. On the tables where its plan was accepted, it sometimes beat the rules clearly, with 0.74 on HR attrition, 0.70 on bike share and 0.63 on the CO2 table, where it found the continent rows. Cleaning scored almost nothing, since it rarely chose the real fixes these tables need. The same run scored the model at 0.52 on the generated tables, down from 0.58, which suggests that the longer instructions describing the new cleaning steps also pulled it toward fixes those tables do not need. Analyst training now has a much clearer target, and the real bench is the harder of the two.

The San Jose tables behind the public safety and budget dashboards are not in the bench yet. Their build scripts read data.sanjoseca.gov, which this build workspace cannot reach, and they will be added once that host is allowed or the rows are fetched inside a Kaggle notebook.

## Phases from December 2026

| Phase | Scope | Gate |
| --- | --- | --- |
| A Analyst harness | Analyst tasks, plan format, plan executor, forecasting with backtests, graders, rule baseline, analyst mode loop and self-play judge | Done on December 12, 2026. The rules are graded and the loop runs end to end in tests |
| B Analyst baseline | Score the untrained model on the analyst bench with notebook 09-analyst-eval | Done on December 13, 2026. The base model scores 0.58 overall against 0.52 for the rules, in `results/analyst-eval-01.json` |
| B2 Real-table bench | Thirteen public tables behind well-known dashboards with hand-written keys, and the plan steps real tables need | Done on December 13, 2026. Gold plans score 0.95 and the rules 0.53, in `results/real-baseline.json` |
| C Analyst self-play | Sample plans on development tables, keep runs that grade well, train a LoRA adapter, and repeat as in ReST-EM, mixed with the relationship conversations so that skill is kept | The adapter beats the rules overall on the renamed synthetic tables and on the real-table bench, and does not lose ground on the relationship bench |
| D Rewards | GRPO with the analyst grades as rewards, plus the grounding and execution rewards | Overall analyst score rises on both named and renamed tables while no number is ever typed |
| E Launch | The model writes the plan on the website in place of the rules, through a Hugging Face Space, with a model card and the analyst results | The public demo shows dashboards planned by the model |

Prediction runs in the full engine with scikit-learn. The in-browser demo skips it until those packages are added to the browser build.

## History of the relationship skill

The original phases are kept as a record of the relationship work. Their table follows, then every result in the order it happened.

| Phase | Weeks | Scope | Gate |
| --- | --- | --- | --- |
| 0 Harness | 1 to 2 | Ingest, data card, agent loop on the base model, sandbox, planted and null generator, evaluation harness, Kaggle pipeline | The loop runs on real files and baseline scores are recorded |
| 1 Statistics | 3 to 5 | Driver, causal, anomaly and segment tools, insight ranker, chart linter and designer, calibration of every threshold | False findings on null files stay under target while recall holds |
| 2 Fine-tuning | 6 to 9 | Teacher runs with rejection, QLoRA SFT in two stages on Kaggle, hourly checkpoints | Beats the base model on the held-out planted set |
| 3 Rewards | 10 to 13 | GRPO with execution, answer and grounding rewards, trajectory monitor | Recall rises while invented numbers do not |
| 4 Launch | 14 to 16 | Distill to 2B, Hugging Face Space, gallery, model card, analyst comparison | Public demo is live with its model card and results |

## Phase 0 status

Work on Phase 0 started on November 5, 2026. The guarded engine, the null and planted generator, the grader, the sandbox, the grounded report and the agent loop are in place with tests. The baseline notebook and the bench dataset are published to Kaggle by the `kaggle` workflow once the repository has the `KAGGLE_USERNAME` and `KAGGLE_TOKEN` secrets.

Development calibration uses seed 1 and lives in `results/calibration-dev.json`. The bench uses seed 20261105 and is never used to choose a setting.

## Phase 0 baseline

The first full baseline ran on Kaggle on November 5, 2026, and its numbers live in `results/baseline-00.json`. The engine scanned all 100 held-out tables in under a minute and reported no false findings across the 50 null tables. It found 88% of planted patterns, and it flagged every one of the 31 planted leaks.

The untrained Qwen3-4B model produced a grounded answer on all ten tables it was given, in about three to four rounds each. Two of its weaknesses are already clear from this run. Nearly two thirds of its code steps failed, and its answers mostly restate the guarded findings it was handed, so the mention rate of 93% says more about the engine than about the model.

Phase 0 still needs a way to score the model on its own discoveries, and an inspection of why its code steps fail. Segment differences are the weakest pattern type for the engine at 72% recall.

## Phase 0 calibration

The development sweep on November 9, 2026, covered 100 easy null tables, 100 hard null tables and 100 planted tables from seed 1, and every setting lives in `results/calibration-dev.json`. The easy null tables could not tell the settings apart, because every setting reported nothing on them. The hard null tables add repeat customers, slowly drifting sensor readings, heavy tails, outliers, missing cells and rare categories, which are the conditions that fool tests built for independent rows.

The first run on hard null tables found false findings in 19 of 30 tables. Each one had a clear cause. A repeated customer id was tested as a number, rows from one customer were counted as independent evidence, and slowly drifting series looked like trends and like each other. The engine now treats a repeated id as an entity, keeps each entity on one side of the split, and runs every test except time trends on one row per entity. Tests in time order use the effective number of independent rows from the lag one autocorrelation, and a test with fewer than 30 effective rows counts as failing its assumptions.

| False discovery rate | False findings per hard null table | Hard null tables with any false finding | Recall on planted tables |
| --- | --- | --- | --- |
| 0.01 | 0 | 0 of 100 | 89% |
| 0.05 | 0 | 0 of 100 | 89% |
| 0.10 | 0.02 | 2 of 100 | 89% |

The default false discovery rate stays at 0.05, which is now the loosest setting that kept every hard null table clean. Halving the effect size bars added under one point of recall and doubling them cut recall to 66%, so the conventional small effect sizes stay too.

Segment differences remain the weakest pattern type at 70% recall, and the misses are all shifts below about 0.35 standard deviations in one of four groups. A 0.3 standard deviation shift was found in 3 of 12 tables at 2,000 rows and in 12 of 12 at 8,000 rows, so the limit is the amount of evidence in small tables and not the guards. Segment effects are now measured as the standout group against the rest, which matches the 0.2 bar in the design and tells the model which group differs.

Three findings on planted tables first looked false, and each one turned out to be two metrics that both trend over time. They are real associations with a shared cause, so the grader counts them as derived. The engine should learn to explain such pairs through the shared time column, and that check is planned for Phase 1.

## Phase 0 blind and guided baseline

The second baseline ran on Kaggle on November 9, 2026, and its numbers live in `results/baseline-01.json`. The untrained Qwen3-4B model answered ten bench tables twice. In blind mode it saw only the data card, and in guided mode it also saw the engine's guarded findings. Every answer ended with PAIR lines, which were graded against the planted truth exactly like the engine.

| Measure | Engine alone | Model blind | Model guided |
| --- | --- | --- | --- |
| Planted relationships found | 88% | 0% | 70% |
| False findings per easy null table | 0 | 0.67 | 0 |
| False findings per hard null table | 0.04 | 0.33 | 0 |
| False findings per planted table | 0 | 5.5 | 0.25 |
| Grounded answers | not applicable | 50% | 90% |
| Seconds per table | under 1 | 131 | 31 |

The blind model found none of the planted relationships and reported 22 false ones on a single table, while the guided model was faster, grounded and nearly clean. This is the clearest evidence so far for the core design, and it sets the target for training, which is a blind model that finds real patterns without inventing them.

The engine reported two false findings on the 50 hard null tables in the bench, against none on the 100 hard null development tables. This bench result was seen after the settings were fixed, so it is recorded here and the settings are not changed because of it. A larger development sweep with more varied hard null tables is the honest way to study it.

Model code could not import scipy on Kaggle, because BLAS libraries reserved more address space than the 2 GB sandbox cap. The sandbox now pins BLAS to one thread and allows 3 GB.

The Phase 0 gate also asks for the loop to run on real files, and that has not happened yet. A few public datasets with a clear license, run through the engine and the guided model on Kaggle, will close Phase 0.

## Phase 0 first real data run

The first run on real tables used the private savant-real dataset on November 10, 2026. It held a Washington State electric vehicle registration table with 172,796 rows, a CDC chronic disease indicator table with 144,053 rows, and two small synthetic tables made messy on purpose. The full output lives in `results/real-01.json`.

The cleaning stage handled the two messy tables well. It read written numbers such as thirty and two hundred, five mixed date formats, day first dates, padded text and text placeholders for missing values, and the engine then reported no findings on either table, which fits how they were generated. Both large files were exactly 45 MB and ended mid row, and the cleaner dropped each partial last line and said so.

The run also exposed serious problems, recorded here in full.

1. The rule that merged rare spellings into a common one changed real data. It rewrote 12,501 VIN prefixes, 8,577 model names such as MODEL X to MODEL Y, real town names such as Creston to Preston, and question codes such as CVD01 to CKD01. Possible typos are now only reported and never changed.
2. Integer codes such as postal codes, legislative districts, census GEOIDs and location ids were tested as quantities. They are now a code kind that is never tested.
3. Text columns with thousands of distinct values, such as map points and city names, were tested as categories. Categories now stop at 100 distinct values.
4. Columns that repeat each other, such as a state code and a state name, or two identical value columns, doubled the findings. Each duplicate is now tested once.
5. Near-perfect links between definitional columns, such as a county and its postal codes, were labeled as leakage. They are now described as near-deterministic, likely a definition or a leak.
6. The chronic disease table produced 94 findings, and the prompt that listed all of them ran the GPU out of memory. The model now sees at most fifteen findings, strongest first, with a count of the rest.

The chronic disease table is in long format, with one row per indicator, place and year, and its findings are mostly structural. Detecting long tables and reshaping them before analysis belongs to Phase 1. The model also used all ten rounds on two tables without a grounded answer, and the next run saves its transcripts so the cause can be read.

## Phase 0 second real data run

The second run on the same four tables, on November 10, 2026, confirmed the fixes, and its output lives in `results/real-02.json`. No value was changed on a guess, since the 12,501 VIN prefixes, 8,577 model names, three town names and 65 question codes were listed as possible typos and left alone. Postal codes, districts, GEOIDs and location ids were treated as codes, and map points, cities, counties and model names with too many distinct values were left out of the tests.

The electric vehicle table now gives four confirmed findings, each of which a domain expert would recognize. Battery electric vehicles are mostly eligible for the clean fuel program, newer model years have longer electric range, range differs by make, and battery electric vehicles are newer than plug-in hybrids on average. The chronic disease table still gives 34 structural findings because it is in long format. The two messy tables give none.

Reading the saved transcripts showed three more problems, which are fixed with tests.

1. The model often wrote its final PAIR lines without the Answer tags, so the loop kept asking until it ran out of rounds. A plain reply with no code is now treated as the answer and still has to pass grounding.
2. On the warehouse table the engine found nothing, yet the guided model listed five relationships. In guided mode every claimed pair is now checked against the guarded findings, and any pair without one is marked in the report as not confirmed and possibly noise.
3. A group difference larger than 0.95 standard deviations was labeled near-deterministic, which caught ordinary large effects such as Nissans being older cars on average. Group differences now count as near-deterministic only when the groups explain at least 90% of the variance, and the development sweep is unchanged at zero false findings and 89% recall.

## Phase 0 result

The Phase 0 gate is met. The loop runs end to end on real files on Kaggle, and the baseline scores for the engine, the blind model and the guided model are recorded in `results/`. The fixes from the transcripts of the second real data run have tests but have not yet run on Kaggle, so the first Phase 1 run will confirm them.

## Phase 1 progress

Work on Phase 1 started on November 10, 2026, and each piece below began with a failing test.

1. Pairs that only move together because both trend over time are retested with time held fixed, using ranks with the straight-line time trend removed. A pair whose link disappears is marked as explained by time, and derived findings on the development suite fell from three to zero.
2. Long tables such as the CDC indicators are detected from a measure column and a value column. The most common measures are analyzed one at a time with one value type each, confidence limits and footnotes are set aside, and each measure's false discovery rate is divided by the number of measures.
3. Guarded findings are ranked into a short list of insights. Each score is the effect against the conventional large effect for its measure, times an impact that grows with the share of rows covered, and findings that share a column are grouped under the strongest one with a plain sentence that never claims a cause.
4. Level shifts over time are tested at seventeen candidate cuts, with the p-value multiplied by the number of cuts and corrected for autocorrelation left after the step. Unusual values are counted in the data card with the Iglewicz and Hoaglin rule, and no row is dropped because of them.

Level shifts are now one of six planted pattern types, so the development suite and the held-out bench both changed composition from this commit on. The sweep in `results/calibration-dev.json` at the default settings found no false findings on 100 easy and 100 hard null tables, recall of 90% overall and 95% for level shifts, and all 50 planted leaks flagged.

5. Driver analysis fits a regularized gradient boosted model on the exploration rows and shuffles each feature on the confirmation rows. A feature counts only when its held-out importance stays above zero across repeats, only when the model beats a simple baseline, and never when the feature alone predicts the target almost perfectly.
6. Every insight gets a Vega-Lite chart chosen for its kind of finding, and a linter blocks bars that skip zero, dual axes, crowded pies and unordered categories. The report command writes one HTML page with ranked insights, charts and the cleaning report.

## Phase 1 gate

The gate asks that false findings on null tables stay under target while recall holds. The target follows from the false discovery rate of 0.05 that was fixed in Phase 0, since under a fully null table that rate bounds the chance of any false finding at 5%. This is the first time the target is written as a number, and it is written after the bench result below was seen.

The held-out bench ran once at the default settings on November 10, 2026, and its output lives in `results/bench-phase1.json`.

| Measure | Phase 0 bench | Phase 1 bench |
| --- | --- | --- |
| Easy null tables with any false finding | 0 of 50 | 0 of 50 |
| Hard null tables with any false finding | 2 of 50 | 1 of 50 |
| Recall on planted tables | 88% | 92% |
| Planted leaks flagged | 31 of 31 | 26 of 26 |

Both null rates sit under 5% and recall rose by four points, so the gate passes. The bench composition changed between the two phases when level shifts became a planted pattern, so the two columns are close but not identical tests.

The one false finding linked two slowly drifting sensors in a table with repeat customers. It was studied after the bench result was seen, and no setting was changed because of it. On 200 fresh hard tables from a new development seed the same pair was never reported, and across every hard table checked so far the rate is one in 350, which is well inside what the false discovery rate allows. Two regression tests now cover independent slow drifts and a real link between drifting series.

## Phase 1 real data reports

The first CPU run of the report notebook on November 10, 2026, wrote HTML reports for all four savant-real files, and it showed two problems. The CDC table was not detected as long, because the check that the measure explains the value failed when a few raw counts in the tens of thousands sat beside percentages. Detection now relies on the measure and value column names and on each measure repeating across many rows, with a test that mixes counts and percentages.

The electric vehicle report says that range falls as model year rises, which is true in this file and misleading about cars. The file records an electric range of zero when the range has not been researched, which is the case for most recent models, so a placeholder zero bends the result. Detecting zeros that stand for unknown values, and flagging insights that rest on them, is the first item for the next phase.

The second CPU run detected the CDC table as long and analyzed its eight most common measures one at a time. The findings read as public health statements, such as arthritis and asthma mortality being higher among people aged 65 and older. For asthma mortality the most common value type was likely a raw count, so a state with a large population stood out for its size. Value types are now chosen in the order age-adjusted rate, crude rate, rate, prevalence, percent, mean and median, with raw counts used only when nothing else exists.

## Phase 1 result

The Phase 1 gate is met on the held-out bench, and every new piece also ran on real files. Two known issues carry into Phase 2, which are placeholder zeros such as an unresearched vehicle range and the guided model fixes that still await a Kaggle run.

## Phase 2 progress

Phase 2 started on November 10, 2026, and its first item closed the placeholder zero issue from Phase 1. A numeric column is flagged when its zeros form a spike with almost nothing just above zero, in a column whose typical value is large, and the data card names any text column whose label lines up with the zero rows. Every confirmed finding on such a column is tested again with the zeros set aside. A finding that weakens, fails or flips direction is marked as resting on zeros that likely mean unknown and is never reported, while a finding that holds keeps a note saying so. A test built to look like the electric vehicle file reproduces the false fall in range and now drops it, and a second test confirms that real zeros in counts are left alone.

Training conversations are written by code. A scripted analyst reads the same opening the model reads, writes pandas code that measures each guarded finding, runs that code in the sandbox and answers with placeholders and PAIR lines. A conversation is kept only when its code ran, every number in the answer resolves to an emitted result and no named pair is false in the planted truth. A weak plant that the engine missed is simply not named, which is honest given the evidence, so those conversations are kept and their recall is recorded. Lookup questions such as which region has the highest average price are included too, and their answers say whether the guarded scan confirmed the gap. The generator refuses any seed within the bench range, and the pilot uses seeds from 3,000,000 upward.

A local trial on 40 development tables kept all 60 conversations it wrote, 17 of which correctly answered with PAIR: none. The kept planted conversations name 81% of the planted pairs, which matches the engine because the analyst only repeats what the engine confirmed.

The pilot trains a LoRA adapter in half precision with the peft library and a short custom loop, which only scores the tokens the analyst wrote. This replaces the QLoRA and Unsloth plan for the pilot, because it avoids two extra installs on Kaggle and a 4B model fits on one 16 GB card with gradient checkpointing. The pilot is then measured on the same ten bench tables as the Phase 0 baseline, in blind and guided modes.

Two limits are known before the pilot runs. Training and bench tables come from the same generator with the same column names, so a gain on the bench may overstate the gain on real files, and a real data check follows the pilot. The pilot also trains only the guided mode, so blind mode is expected to stay near the baseline.

## Phase 2 first pilot result

The first pilot ran on November 10, 2026, on two T4 GPUs, and it did not beat the base model in guided mode. The generator kept 357 of 358 conversations, and 333 of them trained a LoRA adapter for 41 steps in about 38 minutes. Loss on the held-out conversations fell from 2.82 to 0.03. That fall mostly shows that the scripted answers repeat a small set of sentence templates, which the adapter learned almost word for word.

| Mode | Measure | Base model | Pilot adapter |
| --- | --- | --- | --- |
| Guided | Grounded answers | 0.9 | 0.8 |
| Guided | Recall on planted pairs | 0.70 | 0.36 |
| Guided | Mean rounds | 2.5 | 4.2 |
| Guided | False pairs per table, null and hard null and planted | 0, 0, 0.25 | 0, 0, 0 |
| Blind | Grounded answers | 0.5 | 0.7 |
| Blind | Recall on planted pairs | 0 | 0 |
| Blind | False pairs per planted table | 5.5 | 0 |

The adapter made the model more cautious in both modes, and blind mode stopped inventing relationships. In guided mode it lost recall for three reasons that the transcripts show clearly. Every training conversation was one clean code step followed by an answer, so the adapter never saw how to recover when its own code failed, and 32% of its code steps failed on dates, text columns and the scipy result object. The adapter also copied numbers from the findings list into its answers, and the grounding check then rejected those answers until the last round. Finally, ten tables with eleven planted pairs make a small test, so a gap of this size can come from a few tables.

The next pilot should add conversations where a first code step fails and the second step fixes it, using the error types seen here. It should also lower the learning rate or the number of steps, because the loss curve flattened by step 30. The evaluation should grow to at least twenty planted tables in guided mode, so that one or two tables cannot decide the result. These changes come from reading the pilot transcripts on bench tables, so they are recorded here as choices made after seeing bench results.

## Phase 2 second pilot design

The second pilot makes the three changes proposed after the first pilot, and every one of them was chosen after reading bench transcripts. About two in five training conversations now begin with a realistic wrong first try, such as comparing plain dates with text, averaging a whole table that holds text columns or reading a chi2 attribute that scipy does not provide. Each of those conversations shows the real error from the sandbox, a short note on the fix and the working code as the second step. Answers now come in two phrasings for each kind of finding, and the plan text tells the model that numbers in the findings list are measured again in code before they are cited. Training uses 400 development tables and half the earlier learning rate. Guided mode is measured on 5 null, 5 hard null and 20 planted bench tables, with the base model and the adapter answering the same tables in the same session, so the comparison does not lean on the earlier baseline run.

## Phase 2 second pilot result

The second pilot finished on Kaggle, and the adapter did worse than the base model on every guided measure. The generator kept 606 of 607 conversations, training ran 72 steps in about an hour, and held-out loss fell from 2.69 to 0.08.

| Run | Tables | Grounded answers | Mean rounds | Failed code steps | Recall | False per planted table | False per null table | False per hard null table |
|---|---|---|---|---|---|---|---|---|
| base guided | 30 | 1.0 | 1.8 | 0.375 | 0.824 | 0.2 | 0.0 | 0.0 |
| adapter guided | 30 | 0.7 | 5.5 | 0.533 | 0.275 | 0.0 | 0.0 | 0.0 |
| adapter blind | 10 | 0.9 | 4.4 | 0.208 | 0.0 | 0.0 | 1.667 | 2.333 |

The transcripts point to two causes that we can name with confidence. The first cause is that the broken first steps in the recovery conversations carried training labels, so the adapter learned to write the same mistakes on purpose. Its failed steps include the chi2 attribute error, dates compared with text and the date accessor on plain dates, which are exactly the mistakes we planted. It also assumed that variables from an earlier step still exist, which they never do in the sandbox. The second cause is that the very low held-out loss shows the adapter memorized the answer templates. Many of its answers cite placeholders such as a mean price from steps that never emitted them, or they type dates and sizes copied from the findings list, so the grounding check rejects them until the round limit runs out.

The base model in guided mode is the strongest setup we have measured so far. It grounded every answer, found 42 of the 51 planted pairs and named no pair on any null or hard null table. Its weak spot is that more than a third of its code steps still fail before it recovers.

## Phase 2 fixes for failed code steps

After the second pilot we chose to keep the base model and reduce its failed code steps, because it already grounds every guided answer and names no pair on null tables. This choice was made after reading bench transcripts. Date columns now reach the model's code as pandas datetimes, which removes most of the date errors seen in both pilots. The prompt now says that every step starts fresh in a new process, so the model imports what it needs and rebuilds its variables inside each step. Common errors such as a missing name, resampling without a date index, the chi2 attribute and averaging text columns now come back with a one-line hint. The 04-guided notebook measures the base model on the same 30 guided tables as the second pilot and on the ten blind baseline tables, with no training.

## Phase 2 result after the fixes for failed code steps

The 04-guided run measured the base model on the same tables as the second pilot, and the full output lives in `results/guided-01.json`. The blind columns compare with the blind run in `results/baseline-01.json`.

| Run | Grounded answers | Mean rounds | Failed code steps | Recall | False per null table | False per hard null table | False per planted table | Unverified claims |
|---|---|---|---|---|---|---|---|---|
| guided before the fixes | 1.0 | 1.8 | 0.375 | 0.824 | 0.0 | 0.0 | 0.2 | 4 |
| guided after the fixes | 1.0 | 2.47 | 0.31 | 0.804 | 0.0 | 7.0 | 0.3 | 42 |
| blind baseline | 0.5 | 7.0 | not measured | 0.0 | 0.667 | 0.333 | 5.5 | 0 |
| blind after the fixes | 1.0 | 3.2 | 0.227 | 0.0 | 6.667 | 0.333 | 1.0 | 0 |

The date errors are gone, and the remaining failures are mostly names from an earlier step. The fixes also exposed a weakness that the failing code had been hiding from us. Once its own code ran, the model built its own correlation tables and listed every pair above its cutoff, which gave 27 false pairs on one hard null table and 6 on another. The report already marked these pairs as possibly noise, yet the answer still named them. In guided mode an answer that names a pair the guarded checks did not confirm now goes back to the model once, with a request to drop the pair or mention it only as exploratory. This change was also made after reading bench results, and the second 04-guided run measures it on the same tables.

## Phase 2 result after the unconfirmed pair check

The second 04-guided run answered the same tables, and its output lives in `results/guided-02.json`. Sending an unconfirmed pair back once removed every false pair from the null and hard null tables, and the base model in guided mode now gives its cleanest result so far.

| Guided run on the same 30 tables | Grounded answers | Mean rounds | Failed code steps | Recall | False per null table | False per hard null table | False per planted table | Unverified claims |
|---|---|---|---|---|---|---|---|---|
| before the fixes | 1.0 | 1.8 | 0.375 | 0.824 | 0.0 | 0.0 | 0.2 | 4 |
| after the fixes for failed steps | 1.0 | 2.47 | 0.31 | 0.804 | 0.0 | 7.0 | 0.3 | 42 |
| after the unconfirmed pair check | 1.0 | 2.83 | 0.333 | 0.784 | 0.0 | 0.0 | 0.1 | 2 |

Recall moved from 42 to 40 of the 51 planted pairs, which is within the noise we expect from one run on twenty planted tables. Blind mode is unchanged because the check only applies when the guarded findings are shown. The remaining failed steps are almost all names from an earlier step, which the model still reaches for even with a hint.

Three of these choices were made after reading results from the same 30 bench tables, so these numbers may flatter the setup. The other bench tables have never been shown to the guided model, and a run on them is the honest check before any claim is made. The Phase 2 gate asks for a fine-tuned model that beats the base model, and neither pilot has done that, so the gate is not met.

## Phase 2 third pilot design

The third pilot follows what recent work on data analysis agents found, and it was designed after reading results from both earlier pilots and the bench. On the 20 planted guided tables the engine confirmed 46 of the 51 planted pairs, while the base model named 40 of them, so the model drops about 13% of the confirmed findings it is handed. A third of its code steps still fail, and in blind mode it finds nothing real on its own.

The earlier pilots trained on answers written by a script. That put the training targets far from how the model writes, which the self-distillation paper links to forgetting, and the very low held-out loss showed that the adapter memorized templates. The broken first steps also carried labels, so the adapter learned the mistakes we planted. The third pilot changes both choices in the way ReST-EM and DataMind recommend.

1. The base model writes its own training data. It answers 300 development tables four times each at temperature 0.7 through a vLLM server, using seeds from 4,000,000 upward.
2. A run is kept only when it is grounded, names every real pair the engine confirmed, names no false pair and never lost context to the message window. At most two kept runs per table are used, shortest first, so easy tables cannot dominate.
3. Failed code steps, empty turns and rejected answers stay in the context without labels, so the model learns how a fix follows an error without learning the error itself.
4. Null and hard null tables answered with PAIR: none stay in the mix as negative examples.
5. Checkpoints are chosen on separate development tables by task results, never by loss, and the bench is used once at the end with the base model and the adapter in the same session, on the 30 tables used so far and on bench tables the model has never seen.

The targets for the adapter in guided mode are to name at least 97% of the confirmed pairs, to keep failed code steps under 15%, to answer within two rounds on average and to name no false pair on null tables. A short probe run of the sampling notebook comes first, so that the speed of vLLM on the T4 cards and the keep rate are known before the full run.

The probe ran on 24 development tables with four samples each, and vLLM worked on both T4 cards without any special flags. It finished 745 runs per hour, which is about thirteen times the speed of the earlier generation loop, after about eight minutes spent installing vLLM and loading the model. The checks kept 71 of the 96 runs, including every hard null run, 79% of the null runs and 70% of the planted runs. Even with sampling at temperature 0.7, the base model named 86% of the confirmed pairs, and 26% of its code steps failed. The most common failures were scipy functions that an earlier step had imported, dates passed straight to spearmanr and code that tried to read a file named data.csv.

The full sampling run covered 500 development tables with four samples each, so the model wrote 2,000 runs in about two hours and twenty minutes at 870 runs per hour. The checks kept 1,482 of them, and at least one run survived on 462 of the 500 tables. The keep rate was 85% on both kinds of null table and 68% on planted tables, where the model named about 80% of the confirmed pairs on average while sampling at temperature 0.7. After the cap of two runs per table, 621 conversations remain for training, and 245 of them answer PAIR: none on a null table. Failed code steps stayed near 27% of all steps, and the most common ones were still a scipy function used without an import, code that read a file named data.csv and dates passed straight into a correlation. The hints help the model repair those steps, and since failed steps carry no labels, the adapter only learns the repairs. The summary is in results/selfplay-full.json.

The LoRA training run used 562 of the 621 conversations and kept the other 59, drawn from separate tables, aside to measure held-out loss. Every conversation fit inside the length limit, with a median of about 1,800 tokens and a longest one of about 3,900. Two epochs took 142 optimizer steps and about two hours and forty minutes on one T4 card. Held-out loss started at 0.20, because the targets were already written in the model's own words, and it fell steadily to 0.127, 0.124, 0.118 and 0.116 at the four saved checkpoints. The second pilot pushed held-out loss close to zero when the adapter memorized scripted templates, and this run shows no sign of that. Loss does not choose the checkpoint, so the evaluation notebook scores every checkpoint on separate development tables before it touches the bench. The summary is in results/train-03.json.

The evaluation ran the base model and all four checkpoints on 30 separate development tables, then compared the base model with the chosen checkpoint on the bench. Every checkpoint answered the development tables in fewer rounds than the base model, and the checkpoint from the end of the first epoch was chosen because it named every confirmed pair without a single false pair. It answered in 1.5 rounds on average against 2.5 for the base model, and its failed code steps fell from 31% to 15%. The two later checkpoints named three false pairs on one hard null table, which suggests the second epoch began to overfit even while held-out loss kept falling. The full numbers for every model are in results/eval-03.json.

On the 30 bench tables used in earlier pilots, the adapter named 89% of the confirmed pairs against 87% for the base model, needed 2.0 rounds against 2.7 and cut failed steps from 30% to 24%. On the 40 bench tables the model had never seen, the gains were larger, with confirmed pairs named rising from 74% to 83%, recall rising from 0.71 to 0.79, rounds falling from 3.0 to 2.2 and failed steps falling from 41% to 8%. The adapter named no false pair on the unseen hard null tables, where the base model named two. It did name one false pair, segment with price, on an unseen null table after four rounds, and the base model named none on those tables.

Measured against the targets, the adapter keeps failed steps under 15% on the unseen tables but not on the seen ones, and it averages close to two rounds on the seen tables but 2.2 on the unseen ones. It names between 83% and 89% of the confirmed pairs, which is well short of the 97% target, and the single false pair on a null table misses the last target as well. The Phase 2 gate is therefore not passed yet, although the adapter beats the base model on almost every measure and is the stronger starting point for the next round of self-play.

### Phase 2 round two design

The round one adapter beat the base model but missed the gate, so the next step is a second round of ReST-EM. The adapter fails far fewer code steps and answers in fewer rounds, which means more of its samples should pass the checks, and planted tables where the base model rarely named every confirmed pair should now yield kept runs as well.

1. The 05-selfplay notebook merges the epoch 1.0 adapter into the base model and samples four answers on each of 600 new development tables with seeds from 4,600,000. The judge and the cap of two kept runs per table stay the same.
2. The 06-train notebook trains a fresh adapter from the base model on those samples with the same recipe, as ReST-EM does in each round, so the second adapter never stacks on top of the first.
3. The 07-eval notebook scores the base model, the round one adapter and every round two checkpoint on the same 30 development tables, chooses a round two checkpoint by the same rule and then compares all three models on three groups of bench tables. The seen and unseen groups match the round one evaluation, and a fresh group of ten null, ten hard null and ten planted tables has never been answered by any model.

The execution feedback also got two sharper hints. An undefined scipy function now gets the exact import line, any other undefined name is called out with a note to compute it again inside the same step, and unpacking errors get a reminder to check how many values a call returns. These hints were written after reading the failed step listing from the round one evaluation, which mixed development and bench runs, so they count as a choice made after seeing bench results. They change only the message that follows a failed step, and the base model receives the same hints in the comparison.

Before this round, an engine-only check on 300 development tables looked at how each confirmed planted pair reaches the prompt. Every one of the 254 confirmed pairs appeared in the findings list, and all but five carried the confirmed label, so the pairs that adapters leave out are a choice the model makes and the prompt is not hiding them. That points the fix at training data where every confirmed pair is named, which is exactly what the round two judge keeps.

Round two sampling covered 600 new development tables with four samples each, and the 2,400 runs took one hour and fifty minutes at 1,302 runs per hour. The checks kept 1,933 runs, which is 80.5% against 74.1% in round one, and 550 of the 600 tables kept at least one run. The keep rate on planted tables rose from 68% to 76%, and the share of confirmed pairs named on those tables rose from about 80% to about 84%. Null tables kept 93% of runs and hard null tables kept 87%, both a little higher than before. Failed code steps fell from 27% to 22% of all steps, and each run finished in 85 seconds on average where round one needed 128. After the cap of two runs per table, 722 conversations remain for training, and 262 of them answer PAIR: none on a null table. The summary is in results/selfplay-round2.json.

Round two training used 648 of the 722 conversations and kept the other 74, drawn from separate tables, aside to measure held-out loss. Every conversation fit inside the length limit, and two epochs took 162 optimizer steps and a little over three hours on one T4 card. Held-out loss started at 0.20 again, because the adapter always starts fresh from the base model, and it fell to 0.092, 0.082, 0.081 and 0.078 at the four saved checkpoints. These values sit well below round one, which fits targets that came from a model already closer to the task, but the second pilot also reached 0.08 while it memorized templates. For that reason the loss alone says nothing about which checkpoint is best, and the evaluation on development tables makes that choice as before. The summary is in results/train-04.json.

The round two evaluation scored six models on the same 30 development tables. Every adapter named all 27 confirmed pairs there, so the choice came down to false pairs and rounds. The round two checkpoint at epoch 1.5 was the only one with no false pair, no failed step and 1.4 rounds on average, so the rule chose it. The checkpoints at epoch 0.5 and epoch 2.0 each named false pairs on null tables, which repeats the pattern of the first round where the middle of training did best.

| Bench group | Measure | Base | Round one | Round two |
| --- | --- | --- | --- | --- |
| Seen, 30 tables | Confirmed pairs named | 83% | 89% | 87% |
| Seen | Mean rounds | 2.77 | 2.03 | 1.57 |
| Seen | Failed steps | 30% | 13% | 8% |
| Seen | Null tables with a false pair | 0 of 10 | 2 of 10 | 0 of 10 |
| Unseen, 40 tables | Confirmed pairs named | 80% | 85% | 80% |
| Unseen | Mean rounds | 2.92 | 2.48 | 1.88 |
| Unseen | Failed steps | 37% | 14% | 9% |
| Unseen | Null tables with a false pair | 2 of 20 | 2 of 20 | 0 of 20 |
| Fresh, 30 tables | Confirmed pairs named | 73% | 91% | 91% |
| Fresh | Mean rounds | 3.10 | 2.63 | 1.87 |
| Fresh | Failed steps | 27% | 31% | 13% |
| Fresh | Null tables with a false pair | 0 of 20 | 1 of 20 | 0 of 20 |

The round two adapter is the strongest model so far. It answered every one of the 50 null and hard null bench tables without a single false pair, it needed fewer rounds than either other model in every group, and its failed steps stayed under 15% everywhere. On the fresh tables, which no model had answered before, it named 91% of the confirmed pairs against 73% for the base model. Its one weakness is on planted tables in the unseen group, where it named the same share of confirmed pairs as the base model and added three false pairs across two tables.

The round one adapter behaved differently here than in its own evaluation, even though decoding is greedy in both runs. The new hints change the message that follows a failed step, and on five null and hard null bench tables that small change led the round one adapter into false pairs. Three of those answers listed eight or more pairs at once, with as many as 33 false pairs on a single table. The round two adapter was trained on runs that already carried the new hints, so this part of the comparison favors it. It also shows that a single table can swing these averages, which is why the table above counts the null tables that drew any false pair. A mean per table would let one bad answer hide the pattern.

Measured against the targets, the round two adapter keeps failed steps under 15%, answers in under two rounds on average and names no false pair on any null table, so it meets three of the four targets on every bench group. It names between 80% and 91% of the confirmed pairs, which still falls short of the 97% target, so the Phase 2 gate is not passed yet. The engine-only check showed that the prompt lists every confirmed pair, so the remaining gap is a choice the model makes, and the next change should look at which confirmed pairs it leaves out and why. The full numbers for every model are in results/eval-04.json.

### Missing confirmed pairs feedback

An engine-only check on the round two runs showed that the prompt always lists every confirmed pair, yet the model names only 80–91% of them. The model's choices were the gap, not the prompt, and the loop already sent back unverified pairs once to protect against false claims. There was no symmetric check for the opposite failure, confirmed pairs the model left out.

The agent loop now carries that symmetric check. After a grounded answer passes the unverified pairs test, the loop looks at which engine-confirmed pairs are absent from the answer's PAIR lines. If any are missing, the model receives a single correction that names them and asks it to add their PAIR lines before replying. This check fires at most once per run, the same limit as the unverified pairs check, so it cannot trap the model in a loop. Leakage pairs, which are near-deterministic and should not appear in PAIR lines, are excluded from the check: `Opening.confirmed` holds only findings with status confirmed, while `Opening.guarded` holds confirmed and leakage together.

The rule text in the system prompt was also made more direct. The earlier wording said to prefer the guarded findings, which implies that skipping some is acceptable. The new wording says to report all confirmed guarded findings, which matches what the check enforces.

Both changes go through the existing test suite. The two tests that scripted a model naming only one of three confirmed pairs were updated to include all confirmed pairs in their answers, and two new tests were added: one that checks the correction round fires and clears, and one that verifies `Opening.confirmed` is always a subset of `Opening.guarded`.

The round three sampling run should be designed to measure whether this feedback narrows the gap. The plan is to run the round two adapter on 600 new tables with seeds from 5,200,000, using the same sampling and training recipe as round two, and to score the chosen checkpoint on the full bench against the round two adapter.

The 08-eval-feedback notebook was first pushed on 2026-12-04, but Kaggle refused it because the weekly GPU quota had run out, so it actually ran on 2026-12-09. It compares the base model and the round two epoch-1.5 adapter on the same SEEN, UNSEEN and FRESH bench groups as eval-04.json with the confirmed pairs feedback active. The result will go in results/eval-05.json once the run finishes. If confirmed_named rises toward the 97% target on the fresh group, the feedback is working and round three sampling can begin. If it stays near the round two numbers, the feedback alone is not enough and the sampling data is the lever that matters.

### Missing confirmed pairs feedback, result

The feedback worked. With it active, the round two epoch-1.5 adapter named 111 of the 114 confirmed pairs across the seen, unseen and fresh bench groups, which is 97.4%, up from 97 of 114 (85.1%) in eval-04.json on the same tables. Planted recall rose on every group, the mean number of rounds fell on every group, and no null or hard null table received a false pair. The base model with the same feedback moved far less, from 91 to 93 of 114, so most of the gain comes from the adapter acting on the correction.

| Group | Confirmed named, eval-04 | Confirmed named, eval-05 | Recall, eval-05 | Failed steps, eval-05 | Mean rounds, eval-05 |
| --- | --- | --- | --- | --- | --- |
| Seen, 30 tables | 87.0% | 95.7% | 0.863 | 0% | 1.33 |
| Unseen, 40 tables | 80.4% | 97.8% | 0.938 | 0% | 1.38 |
| Fresh, 30 tables | 90.9% | 100% | 0.880 | 50% | 1.20 |

The Phase 2 gate asks for all four targets on every bench group, so it is still not passed, although it is now close. The seen group names 95.7% of confirmed pairs, just under the 97% target. The fresh group fails half of its code steps, which breaks the 15% target. Its answers needed only 1.2 rounds on average, so there were few code steps in all and a handful of failures moves the share a long way. The failed steps in runs.jsonl show the pattern. When the correction lists pairs the model left out, the model sometimes doubts the engine and writes its own recheck with scipy, which then fails on a missing import, a column that does not exist or a Kruskal-Wallis test called with a single group.

Round three of self-play is the next step, with the feedback active during sampling, so that kept runs teach the model to add the missing pairs directly without rechecking them in code. The full numbers are in results/eval-05.json.

### Phase 2 round three design

The eval-05 results showed that the confirmed pairs feedback lifts confirmed_named from 85.1% to 97.4% at inference time, with 100% on the fresh group. The remaining problem is how the model responds to the correction. On fresh tables, it rechecks the missing pairs with scipy code instead of adding them directly, and 50% of those code steps fail because of missing imports, nonexistent columns or single-group Kruskal-Wallis calls. Round three is designed to fix that by training on trajectories where the feedback fires and the model handles the correction cleanly.

The sampling recipe is the same as round two. The round two epoch-1.5 adapter runs on 600 new development tables with seeds from 5,200,000, with six samples per table, greedy decoding and a cap of two kept runs per table. The confirmed pairs feedback is already integrated in the agent loop, so it fires automatically during sampling whenever the model leaves out confirmed pairs. Runs where the model adds the missing pairs directly, without writing a code step that fails, will be preferred by the judge because they finish in fewer rounds and have no failed steps. The training data therefore selects for the right behavior without any change to the sampling code.

Training uses the same recipe as round two: a fresh LoRA adapter from the base model, rank 16, learning rate 5e-5, two epochs with checkpoints at 0.5, 1.0, 1.5 and 2.0 epochs. The evaluation notebook scores every checkpoint on the full bench against the round two adapter and picks the one with the highest confirmed_named that also meets the other three targets.

The hypothesis is that confirmed_named will stay at or above the 97% target on all three bench groups, since the feedback already brought it there in eval-05, and that the failed steps rate on fresh tables will drop well below 15% because the training data no longer rewards scipy rechecks. If both of those hold, the Phase 2 gate is passed and the project moves to Phase 3.

Round three sampling finished on 2026-12-10. The round two adapter answered 600 new tables, 2,204 runs passed the filters, up from 1,933 in round two, and 677 conversations were chosen from 586 tables. The failed step share during sampling rose from 21.7% to 26.2%, which matches the rechecking pattern seen in eval-05. Training did not start that day, because Kaggle never starts a notebook when a notebook it reads from finishes, so each step has to be pushed through `kaggle/RUN` on its own. Before training was pushed on 2026-12-12, the round two epoch-1.5 adapter was copied into a private dataset, savant-round2-adapter, because retraining replaces the only copy in the 06-train output and 07-eval needs it as the comparison. The sampling numbers are in results/selfplay-round3.json.

### Phase 2 round three result

Round three did not help. On the same seen, unseen and fresh bench groups, the round three epoch-1.5 adapter named 105 of the 114 confirmed pairs, against 111 for the round two epoch-1.5 adapter and 93 for the base model. It matched round two on the seen group at 44 of 46 and fell behind on the unseen group, 41 of 46 against 45, and on the fresh group, 20 of 22 against 22. Every model reported no false pair on any null or hard null table, and both adapters failed no code step.

| Group | Base model | Round two | Round three |
| --- | --- | --- | --- |
| Seen, 30 tables | 82.6% named, 1.80 rounds | 95.7% named, 1.33 rounds | 95.7% named, 1.30 rounds |
| Unseen, 40 tables | 73.9% named, 2.42 rounds, 38.7% failed steps | 97.8% named, 1.38 rounds | 89.1% named, 1.40 rounds |
| Fresh, 30 tables | 95.5% named, 1.63 rounds | 100% named, 1.13 rounds | 90.9% named, 1.13 rounds |

The 30 development tables could not choose between checkpoints, because every round three checkpoint named all of their confirmed pairs. The development set has reached its ceiling, so a later round needs a harder one before it can pick a checkpoint. The 50% failed step share that the round two adapter showed on the fresh group in eval-05 did not come back in this run, where it failed no code step at all, so that figure came from a handful of steps and was noise.

Round two remains the best adapter for the relationship skill. It meets every gate target except the seen group, at 95.7% of confirmed pairs named against the 97% target. Further rounds of relationship-only self-play are not planned. The relationship conversations from round two will be mixed into analyst self-play in Phase C, so the skill is kept while the model learns the other four. The numbers are in results/eval-06.json.

## Plan robustness for real tables

The base model's real-table score of 0.25 showed three structural failures: truncated JSON on wide tables, dropped columns still expected to have a role, and invented roles or time panels on tables without time. These are addressed before analyst training starts.

A compact roles format lets the model map each role to its columns instead of repeating the role for every column. On HR attrition, with 35 columns, this cuts the roles section from 35 entries to about 7. `normalize_roles()` in `plan.py` detects the format by checking whether keys are known roles and any value is a list, and expands it to the standard column-to-role dict before validation.

`_dropped_columns()` collects the columns that a plan's `drop_column` clean steps will remove. The validator skips those columns when checking that every column has a role, so the model no longer has to assign a role to a column it already decided to drop.

Error messages for invented roles now list the valid options, so the model can correct itself in one round instead of guessing. The time-panel-without-time check was already in place and needed no change.

The cleaning section of the analyst prompt was compressed from ten lines to eight, with each fix on one line instead of a flowing paragraph, to reduce the tendency toward false fixes that the Dec 14 eval showed on generated tables.


## Research roadmap from December 23, 2026

A review of recent work on self-training, reinforcement learning for small models, structured output, column typing, forecasting and evaluation was checked against this code base. It showed that measurement and plan structure are the weakest links today, more than the training recipe. Training rounds already restart from the base model and the supervised loss is already masked, so those stay as they are. The items below run in order, one per working session where possible, and each has a gate fixed before the work starts. Phases C and D above become items R10 and R11, and they wait until the cheaper engine-side items have landed.

| Item | Work | Compute | Gate |
| --- | --- | --- | --- |
| R1 (done 2026-12-25) | Table-clustered bootstrap intervals and paired tests (McNemar for pass or fail items, paired bootstrap for skill scores) in `agrade.summarize`, `scripts/real_bench.py` and notebook 09, plus the named minus renamed gap as a contamination signal | CPU | Rules and gold baselines on both benches are reported with intervals |
| R2 (done 2026-12-30, 61 tables) | Grow `realbench.py` to at least 40 pinned tables, then 60 to 100, split into development and frozen test by source, with a 2026 stratum and two annotators on ten tables | CPU, several sessions | At least 40 tables, Cohen's kappa reported, gold plans at least 0.9 on development |
| R3 | `plan_schema(df)` with column names, roles, fixes and operations as enums, passed to vLLM structured outputs with the XGrammar backend, and a larger answer cap for wide tables | About 2 GPU hours | At least 95% valid plans on real tables, with no skill lower where plans were already valid |
| R4 | Split the plan into short calls for roles, cleaning, metrics and panels, then forecast and prediction, each with a short rationale field before the constrained fields | About 2 GPU hours | A paired gain over R3 with an interval above zero, or a recorded null result |
| R5 | The engine turns its table facts into candidate cleaning fixes and the model accepts or rejects each one | CPU, then about 2 GPU hours | Clean skill on real tables from about 0.02 to at least 0.5, with no fall on generated tables |
| R6 | Cheap column features shown as a role prior, and remapping of any role outside the schema to the nearest valid one | CPU | Roles on renamed real tables beat R5 with an interval |
| R7 | Rolling-origin backtests over at least three origins, MASE against seasonal naive, and AutoETS, AutoTheta and Chronos-Bolt small in the Python method pool | CPU | Gold forecast score above 0.77, and no table worse than seasonal naive beyond its interval |
| R8 | TabPFN v2 against the current gradient boosting on every prediction task, after a licence check | CPU | A recorded comparison and decision |
| R9 | Base model comparison of Qwen3-4B-Instruct-2507, Qwen3.5-4B, Qwen3.5-2B and Qwen3.5-9B in 4-bit on the R3 to R6 harness | About 4 GPU hours | A chosen base model, with the README and command line default made consistent |
| R10 | Analyst self-play (Phase C) on corrupted real public tables disjoint from both benches, 8 samples per table, at most 4 kept, with free teacher models where the student rarely passes | About 6 GPU hours a round | A paired gain on renamed real tables, confirmed once on the frozen test split |
| R11 | Rewards (Phase D) with the Dr. GRPO loss, a raised upper clip near 0.28, dynamic sampling and groups of 8, watching reward variance and entropy | Several GPU sessions | A real-table gain with an interval above zero and no false finding on the null tables |
| R12 | A critic or variance filtering over revision rounds if R11 plateaus, hypothesis tests with sequential error control, and serving on a free CPU Space | Later | Set when started |

Both current benches have been read many times while the engine and prompts were built, so from now on they count as development sets. The frozen test split from R2 is read only to confirm a decision already made, and every read is recorded. The answer caps of 1,536 tokens in notebook 09 and 768 tokens in notebook 05 are a likely cause of the plans cut off on wide tables, and R3 measures this directly.
