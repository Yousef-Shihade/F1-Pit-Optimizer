# F1 Pit Optimizer report

[Read the final report (PDF)](Report.pdf) or open [the XeLaTeX source](F1_Pit_Optimizer_Report.tex). The 19 pages include the cover, English abstract, linked table of contents, four figures, nine tables and 16 references. The complete literature review appears on pages 4–5.

Across 3,072 simulated races and six training seeds, Dueling Double DQN saved an average of 4.42 seconds per race against a fixed schedule and 0.68 seconds against the rolling planner. In the predictable-wear scenarios the fixed schedule was 2.74 seconds faster. Pages 13–17 report uncertainty, scenario differences and limits on applying these results to real races.

## Build

Use XeLaTeX, BibTeX and Arial. Run these commands from the Report directory with the experiment folders in place. The cover omits the university logo unless a local copy exists at `../Logo/Logo.png`.

```sh
xelatex -jobname=Report F1_Pit_Optimizer_Report.tex
bibtex Report
xelatex -jobname=Report F1_Pit_Optimizer_Report.tex
xelatex -jobname=Report F1_Pit_Optimizer_Report.tex
```

The main document uses A4, 12 pt Arial body text, one-inch margins and one-and-a-half spacing. The title page counts as page 1. The bibliography is generated from [references.bib](references.bib).

## Report contents

| Pages | Source |
|---|---|
| 1–2 | [Cover](cover.tex), [abstract](abstract.tex) and automatic contents |
| 3–5 | [Introduction](introduction.tex) and [literature review](related_work.tex) |
| 6–7 | [Problem formulation](problem_formulation.tex) |
| 8–11 | [Methodology](methodology.tex) |
| 12 | [Experimental design](experimental_design.tex) |
| 13–15 | [Results](results.tex) |
| 16–17 | [Discussion](discussion.tex) and [conclusion](conclusion.tex) |
| 18–19 | References |

## Evidence selection

| Page | Figure or table | Purpose |
|---|---|---|
| 8 | [Pace calibration](../03_race_simulator/figures/pace_calibration.png) | Distinguish the historical fit from the 2024 validation check. |
| 9 | [Pit costs](../03_race_simulator/README.md) | Show sample sizes beside track-phase estimates. |
| 10 | [Tabular grid](../05_rl_training/figures/hyperparameter_grid.png) | Document the joint selection of learning rate and age bins. |
| 11 | [Neural hyperparameter comparisons](../06_experiments/learning_study/sensitivity.csv) | Compare Adam learning rates and target update intervals at 3,000 episodes across three seeds before adding pace inputs. |
| 13 | [Training curves](../06_experiments/learning_study/budget_curves.png) | Show how validation performance changes across checkpoints. |
| 14 | [Test comparisons](../06_experiments/learning_study/budget_effects.csv) | Report signed savings and paired intervals without repeating the same data in a plot. |
| 15 | [History experiment](../06_experiments/learning_study/history_effects.png) | Compare longer history against its own matched control on a separate cohort. |

The primary comparison follows the [training-duration protocol](../06_experiments/learning_study/budget_protocol.md). The lap-31 example uses case 302820000 and seed 2101 from [the race records](../06_experiments/learning_study/budget_test.csv.gz).

## Method checks

The [timing model](../03_race_simulator/calibrate.py) and [planning benchmarks](../04_baselines/strategies.py) supply cost assumptions. The [tabular](../05_rl_training/q_learning.py) and [neural](../06_experiments/learning_study/network.py) training rewards differ. Evaluation uses elapsed race time.

The validation data match the digest in [budget_selection.json](../06_experiments/learning_study/budget_selection.json). Averaging matched savings across 384 validation races and six seeds reproduces the 24,000-episode dueling and 48,000-episode standard selections. The 3,072 test race IDs do not overlap validation. The [nine-lap study](../06_experiments/learning_study/history_protocol.md) uses a separate test cohort.

## Results verification

Pages 13–15 use historical calibration errors from [metrics.json](../03_race_simulator/artifacts/metrics.json), [tabular comparisons](../06_experiments/artifacts/comparisons.csv) and [gains over initialization](../06_experiments/artifacts/learning_effect.csv). The reported lower endpoint for age-only training is rounded directly from −0.3746706 s to −0.37 s.

We recomputed 40 duration-study and 20 history-study means with both interval endpoints from the saved race records. For each of 10,000 bootstrap draws, we resampled six matched seeds and 1,024 cases within each family, using random seed 91248. The recomputed estimates matched the [duration](../06_experiments/learning_study/budget_effects.csv) and [history](../06_experiments/learning_study/history_effects.csv) tables within 0.0000001 s. The win count uses 3,072 races crossed with six seeds. These 18,432 paired outcomes share races and training runs.

## Discussion evidence

Table 9 combines mean first-stop laps from [per-seed race summaries](../06_experiments/learning_study/budget_test_seeds.csv) with the paired dueling-versus-planner intervals from [the duration experiment](../06_experiments/learning_study/budget_effects.csv). The equal-weight green-flag comparison averages the unrounded predictable and fast-wear differences against fixed. This descriptive comparison changes the scenario mix and cannot isolate the effect of a safety car.

The discussion refers to the [observed tire ages](../06_experiments/artifacts/wear_support.csv) and [2025 historical replay](../06_experiments/artifacts/historical.json). Replay errors concern absolute timing under recorded stop choices. The learned strategies are compared in simulation.
