# Pitwall

## Live simulation

On this workstation, double-click Start.cmd. Elsewhere use Python 3.12 in a virtual environment and run the following from the repository root.

```sh
python -m pip install -r 03_race_simulator/requirements.txt
python dashboard/server.py --open
```

Open http://127.0.0.1:8726/ if the browser does not open. Keep the server running while using the dashboard. Ctrl+C stops it.

Select a scenario and strategy, then Start race. Speed changes display time only. Pause or switch to Study replay to suspend the race. New race clears the run and unlocks settings. The next start picks a random scenario replicate. Training seed selects frozen network weights, separately from the scenario number.

Each lap calls RaceEnv.step with the legal action selected by the original DuelingPolicy (24k), PacePolicy (48k) or the fixed lap-28 plan. The server uses scenario_case in the test namespace. SC and VSC periods come from the simulator. A stop adds time at the finish line and the next lap starts on the replacement compound. This is a single-car simulation.

The circuit uses [OpenF1 location samples](https://openf1.org/docs/#location) for Singapore 2023, session 9165, driver 55, lap 5 (12:10:31.325 to 12:12:11.876 UTC). circuit.js stores normalized sample times and projected XY coordinates. The car follows this reference trace scaled to the simulated lap duration. Intra-lap position and pit location are illustrative. RaceEnv supplies times and decisions.

Run `python dashboard/test_live.py` to compare actions and totals for nine complete races with the saved study.

## Study replay

Open index.html directly in a browser. Keep the JS and CSS files alongside it.
Select a scenario, race number and training seed. Click the timeline or use the slider to inspect the decision at the start of a lap. Next pit advances to the next recorded stop across all four strategies. Tyre age counts completed laps on the current set.

Replay uses the frozen training-duration study (budget_test.csv.gz). Finish times are complete race totals. The study panel uses budget_effects.csv and remains independent of the individual race and seed selectors. No live simulation or server is required.

Run node dashboard/build.mjs from the repository root to regenerate data.js and check the three scenario means against the source study.
