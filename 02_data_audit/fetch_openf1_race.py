"""Save a historical race from the public OpenF1 API."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_ROOT = "https://api.openf1.org/v1"
TABLES = ("laps", "stints", "pit", "race_control", "weather", "drivers")


def fetch(endpoint: str, **query: str | int) -> tuple[str, list[dict]]:
    url = f"{API_ROOT}/{endpoint}?{urlencode(query)}"
    request = Request(url, headers={"User-Agent": "F1-course-data-audit"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                records = json.load(response)
            break
        except HTTPError as exc:
            if exc.code not in (429, 502, 503, 504) or attempt == 2:
                raise
            wait = exc.headers.get("Retry-After", "")
            sleep(min(30, int(wait)) if wait.isdigit() else 2 ** (attempt + 1))
    if not isinstance(records, list) or not all(
        isinstance(row, dict) for row in records
    ):
        raise ValueError(f"Unexpected response from the {endpoint} endpoint.")
    return url, records


def save_race(session: dict, sessions_url: str, output_dir: Path) -> Path:
    """Fetch a complete session snapshot, or reuse its existing export."""
    key = session["session_key"]
    destination = output_dir / f"openf1_{key}.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing["session"]["session_key"] != key or any(
            endpoint not in existing["tables"] for endpoint in TABLES
        ):
            raise ValueError(f"Incomplete cached snapshot {destination}")
        print(f"Using existing snapshot for session {key}")
        return destination

    sources = {"sessions": sessions_url}
    tables = {}
    for endpoint in TABLES:
        sleep(1.0)
        url, rows = fetch(endpoint, session_key=key)
        if any(row.get("session_key") != key for row in rows):
            raise ValueError(f"{endpoint} contains rows from another race.")
        sources[endpoint] = url
        tables[endpoint] = rows

    payload = {"session": session, "sources": sources, "tables": tables}
    serialized = json.dumps(payload, ensure_ascii=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\r\n", dir=output_dir, delete=False,
    ) as stream:
        pending = Path(stream.name)
        try:
            stream.write(serialized + "\n")
        except OSError:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.rename(destination)
    finally:
        pending.unlink(missing_ok=True)

    counts = ", ".join(f"{name}={len(rows)}" for name, rows in tables.items())
    print(f"{session['year']} {session['circuit_short_name']} "
          f"(session {key}): {counts}", flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    parser.add_argument("circuit", help="OpenF1 circuit short name")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    args = parser.parse_args()

    try:
        sessions_url, matches = fetch(
            "sessions", year=args.year, circuit_short_name=args.circuit,
            session_name="Race",
        )
        if len(matches) != 1:
            raise ValueError(
                f"Expected one race. OpenF1 returned {len(matches)}."
            )
        save_race(matches[0], sessions_url, args.output_dir)
    except (URLError, ValueError, KeyError, TimeoutError) as exc:
        parser.exit(1, f"OpenF1 request failed: {exc}\n")

if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
