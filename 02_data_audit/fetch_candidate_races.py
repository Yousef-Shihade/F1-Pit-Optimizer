"""Collect the race weekends for the initial circuit comparison."""

import argparse
from pathlib import Path
import sys
from time import sleep
from urllib.error import URLError

from fetch_openf1_race import fetch, save_race


CANDIDATE_CIRCUITS = ("Monza", "Spielberg", "Catalunya", "Singapore", "Austin")
YEARS = (2023, 2024, 2025)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    args = parser.parse_args()
    failures = []
    for year in YEARS:
        try:
            url, sessions = fetch("sessions", year=year, session_name="Race")
        except (URLError, ValueError, TimeoutError) as exc:
            failures.append(f"{year} calendar: {exc}")
            continue
        for circuit in CANDIDATE_CIRCUITS:
            matches = [
                session for session in sessions
                if session["circuit_short_name"] == circuit
                and not session.get("is_cancelled", False)
            ]
            if len(matches) != 1:
                failures.append(f"{year} {circuit}: {len(matches)} races found")
                continue
            try:
                save_race(matches[0], url, args.output_dir)
            except (URLError, OSError, ValueError, KeyError) as exc:
                failures.append(f"{year} {circuit}: {exc}")
        sleep(0.4)

    if failures:
        parser.exit(1, "Incomplete candidate collection:\n"
                    + "\n".join(failures) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
