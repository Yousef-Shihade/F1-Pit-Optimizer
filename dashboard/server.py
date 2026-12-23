"""Local Pitwall server. Each request advances one reproducible RaceEnv lap."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
from threading import Lock
import webbrowser

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "06_experiments" / "learning_study"))
from dueling import DuelingPolicy, PacePolicy, RaceEnv, RaceModel, FROZEN
from race_model import PHASES
from scenario_protocol import FAMILIES, scenario_case

MODEL = RaceModel.load()
LOCK = Lock()
FILES = {"index.html", "app.js", "style.css", "data.js", "live.js", "circuit.js"}


@lru_cache(maxsize=12)
def policy(kind, seed):
    cls, budget = (DuelingPolicy, 24000) if kind == "dueling" else (PacePolicy, 48000)
    return cls.load(FROZEN / f"budget_{kind}_{seed}_{budget}.npz")


class Race:
    def __init__(self, family, replicate, kind, seed):
        case = scenario_case(MODEL, "test", family, replicate)
        self.env = RaceEnv(MODEL, include_pace=True)
        self.obs, self.info = self.env.reset(options={"scenario": case.scenario})
        self.agent = None if kind == "fixed" else policy(kind, seed)
        self.history = []

    def lap(self, number):
        # Repeated requests and reconnects return the same lap.
        while len(self.history) < number:
            lap = len(self.history) + 1
            obs = self.obs
            action = (self.agent.choose(obs, self.info["action_mask"])
                      if self.agent else int(lap == 28))
            self.obs, _, done, _, self.info = self.env.step(action)
            self.history.append(dict(
                lap=lap, phase=PHASES[obs["track_phase"]], age=obs["tyre_age"],
                tyre=obs["compound"] + 1, action=action, done=done,
                running=self.info["lap_seconds"], pit=self.info["pit_loss_seconds"],
                elapsed=self.info["elapsed_seconds"]))
        return self.history[number - 1]


get_race = lru_cache(maxsize=32)(Race)


def step(params):
    family, kind = params["family"], params["kind"]
    lap, seed, replicate = (params[k] for k in ("lap", "seed", "replicate"))
    if (family not in FAMILIES or kind not in ("fixed", "dueling", "standard")
            or any(type(n) is not int for n in (lap, seed, replicate))
            or seed not in range(2101, 2107) or not 0 <= replicate < 1000000
            or not 1 <= lap <= MODEL.race_laps):
        raise ValueError
    with LOCK:
        return get_race(family, replicate, kind, seed).lap(lap)


class Handler(BaseHTTPRequestHandler):
    def reply(self, content, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        name = self.path[1:] or "index.html"
        if name not in FILES:
            return self.send_error(404)
        self.reply((HERE / name).read_bytes(), mimetypes.guess_type(name)[0])

    def do_POST(self):
        if (self.path != "/lap" or self.headers.get_content_type() != "application/json"
                or self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}",
                                                     f"localhost:{self.server.server_port}")):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 512:
                raise ValueError
            result = step(json.loads(self.rfile.read(n)))
        except (KeyError, ValueError, TypeError):
            return self.send_error(400)
        self.reply(json.dumps(result).encode(), "application/json")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8726), Handler) as server:
        url = "http://127.0.0.1:8726/"
        print(url, flush=True)
        if "--open" in sys.argv:
            webbrowser.open(url)
        server.serve_forever()
