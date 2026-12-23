# Reproducing extended training

Start in the learning study directory with the Python 3.12 environment from the root README. The analysis and frozen evaluation require only the simulator requirements. Use a separate copy for reruns as the scripts regenerate results in place.

## Regenerate curves and test estimates

```powershell
$python = "../.venv/Scripts/python.exe"
& $python -B budget_analysis.py
```

The [validation](budget_validation.csv.gz) and [test](budget_test.csv.gz) files store elapsed seconds and 62 lap-end actions per simulated race. Preserve leading zeros by reading actions as text. Codes 0 through 3 represent staying out, soft, medium and hard. Each [validation row by seed](budget_validation_seeds.csv) and [test row by seed](budget_test_seeds.csv) summarizes a family, architecture, seed and training budget. First stop is measured in laps and win is the fraction faster than fixed. The [test contrasts](budget_effects.csv) report reference time minus agent time.

## Replay frozen networks

The validation screen uses the same cases for all budgets. Group 0 contains the fixed and rolling pace controls. Groups 1 to 3 split the training seeds across jobs. Run all groups before collection. Selection breaks ties toward shorter training. A digest of the validation file is stored with the [decision](budget_selection.json) before scoring test races.

```powershell
function Invoke-BudgetEvaluation([string]$Split, [switch]$Extended) {
    $flags = @()
    if ($Extended) { $flags += "--extended" }
    foreach ($part in 0,1,2,3,"collect") {
        & $python -B budget_eval.py $Split $part @flags
        if ($LASTEXITCODE) { throw "Evaluation failed" }
    }
}
Invoke-BudgetEvaluation validation
Get-Content budget_selection.json
# The published run met the extension rule.
Invoke-BudgetEvaluation validation -Extended
Invoke-BudgetEvaluation test
& $python -B budget_analysis.py
```

Checkpoints are verified against the [weight manifest](frozen/budget_sha256.json). Test scoring checks the selected validation record and excludes unselected checkpoints except for the 6,000-race controls.

## Retrain from scratch

Run the function definition above before this block. Training requires CPU PyTorch. Across machines, changes in floating-point arithmetic can affect the screen. The six seed pairs can run in parallel. Each uninterrupted trajectory has its own optimizer, target network, replay buffer and random streams. Local continuation files are kept in the ignored output directory. They are required to extend a new training run. Inference checkpoints alone cannot resume training.

```powershell
& $python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
function Invoke-BudgetTraining([switch]$ContinueRun) {
    $flags = @()
    if ($ContinueRun) { $flags += "--extend" }
    foreach ($seed in 2101..2106) {
        foreach ($kind in "standard","dueling") {
            & $python -B budget_train.py $kind $seed @flags
            if ($LASTEXITCODE) { throw "Training failed" }
        }
    }
    $flags = @()
    if ($ContinueRun) { $flags += "--extended" }
    & $python -B budget_eval.py validation seal @flags
    if ($LASTEXITCODE) { throw "Missing checkpoint" }
    Invoke-BudgetEvaluation validation -Extended:$ContinueRun
}
Invoke-BudgetTraining
if ((Get-Content budget_selection.json -Raw | ConvertFrom-Json).extend) {
    Invoke-BudgetTraining -ContinueRun
}
Invoke-BudgetEvaluation test
& $python -B budget_analysis.py
& $python -B -m unittest test_budget
```

The [training script](budget_train.py) holds the exploration probability at 0.03 after episode 4,800. The extra training therefore evaluates more updates and more simulator experience under the same hyperparameters. The [analysis](budget_analysis.py) uses the earlier crossed bootstrap procedure, sharing six paired seed draws across families and independently resampling matched scenarios within each family. Intervals condition on the selected budgets and simulator. They exclude uncertainty about a new selection process.
