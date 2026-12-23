# Pitwall

Open index.html directly in a browser. Keep the JS and CSS files alongside it.
Select a scenario, race number and training seed. Click the timeline or use the slider to inspect the decision at the start of a lap. Next pit advances to the next recorded stop across all four strategies. Tyre age counts completed laps on the current set.

Replay uses the frozen training-duration study (budget_test.csv.gz). Finish times are complete race totals. The study panel uses budget_effects.csv and remains independent of the individual race and seed selectors. No live simulation or server is required.

Run node dashboard/build.mjs from the repository root to regenerate data.js and check the three scenario means against the source study.
