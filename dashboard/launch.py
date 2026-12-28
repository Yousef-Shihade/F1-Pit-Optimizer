"""Open the current local dashboard or start the simulator."""
from urllib.request import urlopen
from urllib.error import URLError
from pathlib import Path
import runpy
import sys
import webbrowser

url = "http://127.0.0.1:8726/"
try:
    with urlopen(url, timeout=2) as response:
        if b"Pitwall" not in response.read(1024):
            raise SystemExit("Port 8726 is already in use by another app.")
except (URLError, TimeoutError):
    sys.argv.append("--open")
    runpy.run_path(str(Path(__file__).with_name("server.py")), run_name="__main__")
else:
    webbrowser.open(url)
