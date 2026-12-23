"""Verify the public project offline without downloading data or retraining."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "06_experiments"
STUDY = EXPERIMENTS / "learning_study"


def check(file, expected):
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {file.relative_to(ROOT)}")


def verify_artifacts():
    training = ROOT / "05_rl_training" / "artifacts"
    summary = json.loads((training / "training_summary.json").read_text())
    check(ROOT / "03_race_simulator/artifacts/model.json", summary["model_sha256"])
    frozen = STUDY / "frozen"
    expected = {training / "policies" / name: digest
                for name, digest in summary["policy_sha256"].items()}
    for item in summary["matched_budget_policies"].values():
        file = training / item["path"]
        if expected.setdefault(file, item["sha256"]) != item["sha256"]:
            raise ValueError(f"Conflicting digests for {file}")
    for manifest in frozen.glob("*sha256.json"):
        for name, digest in json.loads(manifest.read_text()).items():
            if Path(name).name != name or not name.endswith(".npz"):
                raise ValueError(f"Invalid artifact entry in {manifest}")
            expected[frozen / name] = digest
    actual = set(training.rglob("*.npz")) | set(frozen.glob("*.npz"))
    if actual != set(expected):
        raise ValueError(f"Unmatched policies: {actual.symmetric_difference(expected)}")
    for file, digest in expected.items():
        check(file, digest)
    lock = json.loads((STUDY / "budget_selection.json").read_text())
    check(STUDY / "budget_validation.csv.gz", lock["validation_sha256"])
    print(f"Verified model, {len(expected)} policy files and selection input.", flush=True)


if __name__ == "__main__":
    verify_artifacts()
    for folder, args in [(EXPERIMENTS, ["test_integrity.py"]),
                         (STUDY, ["-m", "unittest", "discover"])]:
        subprocess.run([sys.executable, "-B", *args], cwd=folder, check=True)
