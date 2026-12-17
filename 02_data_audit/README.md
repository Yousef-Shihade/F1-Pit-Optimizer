# Data audit and circuit selection

The data pipeline establishes a consistent historical basis for a single-circuit strategy experiment. The audit measures coverage across full race weekends, reconstructs stint and race-control timing, and freezes chronological partitions before pace-model fitting.

## Methodology

The candidate pool covers Monza, Spielberg, Catalunya, Singapore, and Austin over the 2023–2025 seasons. All 15 race snapshots were retrieved from OpenF1, with 17,311 driver-lap records in total.

### Screening and selection method

1. Join the driver-lap records to inclusive stint ranges and compute tire age at the start of each lap. Screen positive timed laps on identified dry compounds with a valid age and timestamp, excluding lap one and pit-in and pit-out laps.
2. Reconstruct observed safety-car and virtual-safety-car intervals from deployment messages through track-wide clearance. Exclude laps overlapping these intervals from the preliminary pace candidates. Count pit records timestamped inside the intervals. This screen does not yet remove local sector caution periods or all traffic-related outliers.
3. Require three available years, in-race weather records with no reported rainfall, no wet/intermediate stints, no race-time red flags, closed safety-car intervals, and candidate laps for every compound in 2023. Rank eligible circuits first by whether the training year has pit records during safety-car periods, then by the least-represented compound's training stint count, lap count, and the number of SC/VSC pit records.

The rank uses training-year coverage for compound balance and SC/VSC pit support. The validation and test years are checked for data availability and compatibility with the dry-race scope. Lap counts are coverage measurements, with additional quality filters applied during calibration.

## Audit results

**Singapore** is the selected circuit.

| Circuit | 2023 soft | 2023 medium | 2023 hard | 2023 SC/VSC pit records | Eligible |
| --- | ---: | ---: | ---: | ---: | --- |
| Singapore | 53 | 383 | 521 | 20 | Yes |
| Spielberg | 1 | 518 | 667 | 33 | Yes |
| Austin | 8 | 520 | 394 | 0 | Yes |
| Catalunya | 324 | 374 | 509 | 0 | No, one reported rainfall sample in 2024 |
| Monza | 0 | 404 | 475 | 0 | No, no training soft laps |

Singapore has the best minimum training-compound stint support among circuits with dry, eligible weekends and training SC/VSC pit records. The 53 soft candidate laps come from three stints, so soft-tire calibration is still relatively uncertain.

![Circuit comparison by compound coverage, weekend eligibility, and pits during SC/VSC](figures/comparison.png)

### Frozen chronological split

| Role | Season | OpenF1 session | Lap records | Pace candidates | SC/VSC deployments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model fitting | 2023 | 9165 | 1,091 | 957 | 2 |
| Validation | 2024 | 9606 | 1,179 | 1,111 | 0 |
| Final test | 2025 | 9896 | 1,229 | 1,163 | 0 |
| **Total** | | | **3,499** | **3,231** | **2** |

The [split manifest](race_split.json) records the session IDs, snapshot names, and SHA-256 hashes of the downloaded versions. The simulator uses 2023 for fitting, 2024 for historical validation and 2025 for the final replay. Policy selection uses simulated validation scenarios. Each split contains one historical race. Both recorded Singapore SC/VSC events occur in 2023. The [strategy experiments](../06_experiments/README.md) evaluate caution behavior using simulated scenarios.

The dry-weather screen is based on compounds and rainfall during the recorded race window. Pirelli reports that the 2025 race started with residual dampness from earlier rain, despite the dry compounds. The held-out split remains fixed, and final historical evaluation must identify this starting condition when interpreting transfer error. [Pirelli Singapore review](https://press.pirelli.com/spotlight-on-singapore/).

![Singapore 2023 pit-lane times overlaid on the safety-car and virtual-safety-car intervals](figures/training_pit_timeline.png)

Shaded bands mark the two observed caution intervals. Twenty of the 25 pit records are timestamped within these intervals. Some pit-lane times are substantially longer than the main cluster. The [calibration analysis](../03_race_simulator/README.md) matches verified stint changes and pit-out laps to estimate incremental pit losses and quantify uncertainty.

## Reproducibility

From the project root, use an isolated Python environment with the declared analysis dependencies.

```powershell
python -m pip install -r 02_data_audit/requirements-openf1.txt
python 02_data_audit/fetch_candidate_races.py
python 02_data_audit/compare_circuits.py
```

The scripts reuse downloaded snapshots. Data outputs are under `output/circuit_comparison/` and the report-ready charts are under `figures/`. Downloaded snapshots and detailed generated CSV files remain local. The frozen manifest records the source snapshot hashes and the charts preserve the screening results. API revisions may change newly fetched snapshots, so compare their hashes with the manifest when reproducing the historical calibration.

Re-running the comparison on the 15 cached snapshots with Python 3.12.14, pandas 3.0.1, and Matplotlib 3.11.2 reproduced the Singapore selection, eligibility ranking, chronological session IDs, and all three SHA-256 snapshot hashes in the frozen manifest. The simulator dependency file pins these analysis package versions for exact environment reproduction.

| Output | What it shows |
| --- | --- |
| `race_coverage.csv` | Per-weekend lap, stint, weather, and caution coverage |
| `circuit_coverage.csv` | Eligibility and ranking criteria |
| `figures/comparison.png` | Training compound coverage, dry-weekend screening, and SC/VSC pit counts |
| `figures/training_pit_timeline.png` | The Singapore 2023 SC/VSC intervals and recorded pit-lane times |
| `selected_laps.csv` | All joined Singapore lap records with split, reconstructed tire age, caution-overlap flag, and preliminary pace-screen flag |
| `selected_stints.csv`, `selected_pits.csv`, `selected_race_control.csv`, `selected_weather.csv` | Structured Singapore source tables with split labels |
| `selected_neutralizations.csv` | SC/VSC time intervals and split labels for phase-aware calibration |
| `selection.json` | Generated circuit decision and input snapshot hashes |

The [simulation and calibration module](../03_race_simulator/README.md) uses the 2023 training records to estimate lap pace, compound-specific wear, and incremental pit penalties. It applies further sector-time and local-yellow screening, matches pit records to completed stint changes, and independently validates the model on 2024.

## Limitations and implications

- Each partition contains one race weekend. Circuit selection is based on coverage and scope eligibility, and generalization to other circuits or season-specific performance remains uncertain.
- Soft-tire support comes from three training stints. Long-stint degradation and compound effects are poorly constrained outside observed age ranges.
- OpenF1 lap-start timestamps are approximate. SC/VSC overlap and pit timestamps provide evidence of event proximity; they cannot establish the causal time benefit of stopping under caution.
- Recorded pit-lane duration measures transit through the lane. Incremental race-time loss requires an estimate of the on-track counterfactual, implemented during calibration.
- The rainfall and compound screen describes the recorded window. Residual dampness at the start of the held-out 2025 race and unobserved traffic or track evolution can influence transfer performance.
- The two observed neutralizations both occur in the training weekend. The [baseline experiments](../04_baselines/README.md) therefore evaluate uncertainty and safety-car decisions using explicitly defined, seeded simulation scenarios.

## Initial Monza pilot

The 2024 Italian Grand Prix served as the initial data-access and field-coverage test.

### Verified route using OpenF1

OpenF1 supplies historical laps, tire stints, pit stops, race control, weather, and driver labels without requiring a subscription. [OpenF1 historical API documentation](https://openf1.org/docs/)

From the `FinalProject` folder, run the following in an isolated Python environment. The downloader uses the standard library. The analysis uses pandas and Matplotlib.

```powershell
python -m pip install -r 02_data_audit/requirements-openf1.txt
python 02_data_audit/fetch_openf1_race.py 2024 Monza
python 02_data_audit/audit_openf1_race.py 02_data_audit/output/openf1_9590.json
```

The downloader saves the source URLs with the snapshot. The analysis joins each driver-lap to its stint, reconstructs tire age at the start of the lap, and screens for positive timed laps on dry compounds after excluding lap one and pit-in and pit-out laps. Outputs are `joined_laps.csv`, `coverage.json`, and the three-panel `race_audit.png` under `output/openf1_9590_audit/`.

| Monza pilot check | Result |
| --- | --- |
| Lap and stint coverage | 1,009 lap records from 20 drivers, 1,008 with a lap duration and 1,008 matched to a tire stint |
| Preliminary pace candidates | 1 soft, 240 medium, and 687 hard laps |
| Pit records | 30 with lane duration, median 24.65 seconds |
| Race-control coverage | 61 messages, with no safety car or virtual safety car deployment recorded during the race |

The pilot scatter plot illustrates raw lap time versus tire age. The observed relationship combines tire degradation, race-progress effects, car pace, traffic, and caution periods. The limited soft-tire and caution support motivated the wider circuit comparison.

### Alternative data acquisition using FastF1

From the `FinalProject` folder, create an isolated environment for the audit:

```powershell
python -m venv 02_data_audit/.venv
$auditPython = ".\02_data_audit\.venv\Scripts\python.exe"
& $auditPython -m pip install -r 02_data_audit/requirements.txt
& $auditPython 02_data_audit/audit_race.py 2024 "Italian Grand Prix"
```

FastF1 fetches the race over the internet and caches it in `02_data_audit/output/fastf1_cache/`. Each race export goes in its own round-number folder under `output/`. To repeat an export into a different location, pass `--output-dir` with a new path.

Formula 1's timing feed requires F1TV authentication. FastF1 can prompt for sign-in in your own terminal or use an existing valid token. Its documentation lists active Access, Pro, and Premium subscriptions for most data. Sign in locally and keep credentials out of the project files. [FastF1 authentication documentation](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/accounts_auth.rst)

| File | Contents |
| --- | --- |
| `laps.csv` | Driver laps with pace, tire stint, compound and age, pit markers, and lap-start timestamps |
| `track_status.csv` | Time-stamped track status on the same session clock as `LapStartTime` |
| `race_control_messages.csv` | Recorded race-control messages for checking incidents and their timing |
| `weather.csv` | Session weather readings, including reported rain |
| `coverage.json` | Session identity, data source version, missingness, pit markers, preliminary pace-lap counts, track status, and rain observations |

The preliminary pace screen excludes lap one, laps flagged inaccurate or deleted, pit-entry and pit-exit laps, and laps outside green-flag running. It also requires a positive lap time, known stint and start time, and an identified dry compound and tire age. It checks coverage for later calibration. A dry compound alone gives incomplete evidence about weather, and a pit timestamp marks a stop without estimating its time cost.

Use the time-stamped track status at or before each lap-start cutoff when building simulator observations. The lap-level `TrackStatus` field summarizes the entire lap and is used here only to screen historical laps for calibration.

The FastF1 audit is an alternative ingestion route for a user with the required access. The OpenF1 comparison above establishes the circuit and whole-weekend assignments used by the project.
