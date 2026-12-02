import hashlib
import random
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import Feedback  # noqa: E402
from method.config import WORKER_KEY, load_config  # noqa: E402
from method.core.llm import zero_usage  # noqa: E402

ISLAND_NAMES = ["eoh", "funsearch", "mcts_ahd"]   # the methods config/archipelago.yaml runs as islands
METHOD_NAMES = ISLAND_NAMES + ["reevo", "hsevo", "partevo"]
ALL_METHOD_NAMES = METHOD_NAMES + ["archipelago", "archipelago_adaptive_unseen", "archipelago_merge",
                                   "archipelago_merge_stuck"]
PROBLEM = "Toy problem.\n\n# Implement in Solve Function\n\ndef solve(**kwargs):\n    return {}"


def worker_overrides(name, workers):
    """Config overrides that set a method's worker count; for an archipelago, every island's."""
    if not name.startswith("archipelago"):
        return [f"params.{WORKER_KEY[name]}={workers}"]
    islands = [spec["config"] for spec in load_config(name)["params"]["islands"]]
    specs = ", ".join(f"{{config: {m}, params: {{{WORKER_KEY[m]}: {workers}}}}}" for m in islands)
    return [f"params.islands=[{specs}]"]


class InFlight:
    """Counts concurrent entries; `peak` is the maximum seen."""

    def __init__(self):
        self.current = 0
        self.peak = 0
        self.total = 0
        self._lock = threading.Lock()

    def __enter__(self):
        with self._lock:
            self.current += 1
            self.total += 1
            self.peak = max(self.peak, self.current)

    def __exit__(self, *exc):
        with self._lock:
            self.current -= 1


class FakeLLM:
    """`ok`: always a new valid program. `flaky`: 60% no code block, 15% the same duplicate program."""

    temperature = 1.0

    def __init__(self, mode="ok", latency=0.0, seed=0):
        self.usage = zero_usage()
        self.mode = mode
        self.latency = latency
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.calls = InFlight()

    def __call__(self, prompt, temperature=None, top_p=None, system_prompt=None):
        with self.calls:
            time.sleep(self.latency)
        with self.lock:
            r, n = self.rng.random(), self.rng.getrandbits(48)
        if "re-describe the algorithm" in prompt:
            return "Refined description of the algorithm."
        if self.mode == "flaky":
            if r < 0.6:
                return "I am not able to write this."
            if r < 0.75:
                return "{Same idea every time.}\n```python\ndef solve(**kwargs):\n    return {'dup': 1}\n```"
        if "parameter_ranges" in prompt:
            return (f"```python\ndef solve(alpha=0.5, **kwargs):\n    return {{'v': {n}, 'alpha': alpha}}\n```\n"
                    "```python\nparameter_ranges = {'alpha': (0.0, 1.0)}\n```")
        return f"{{Idea number {n}.}}\n```python\ndef solve(**kwargs):\n    return {{'v': {n}}}\n```"


class _NoDevSplit:
    def get_dev(self):
        return None


class FakeEvaluator:
    """Deterministic score from the code hash; `fail_rate` of programs fail on every instance."""

    def __init__(self, latency=0.0, fail_rate=0.0):
        self.data = _NoDevSplit()
        self.latency = latency
        self.fail_rate = fail_rate
        self.in_flight = InFlight()

    @property
    def calls(self):
        return self.in_flight.total

    def evaluate(self, code):
        with self.in_flight:
            time.sleep(self.latency)
        h = int(hashlib.md5(code.encode()).hexdigest(), 16)
        if h % 100 < self.fail_rate * 100:
            score, results = 0.0, {"case": (["Exception: infeasible"], None)}
        else:
            score = (h % 10_000) / 10_000
            results = {"case": ([score], None)}
        return Feedback(score=score, dev_score=score, test_score=score, feedback="",
                        dev_feedback=f"case -> Scores: [{score}]", test_feedback="", results=results)


@pytest.fixture
def toy_task(tmp_path):
    """A CO-Bench-style task folder whose instances log (start, end, cpus, elapsed) to `log.jsonl`."""
    task_dir = tmp_path / "toy"
    task_dir.mkdir()
    (task_dir / "config.py").write_text(textwrap.dedent('''
        DESCRIPTION = "Toy task."

        def solve(**kwargs):
            return {}

        def load_data(input_path):
            n, work, log = open(input_path).read().split()
            return [{"i": i, "work": int(work), "log": log} for i in range(int(n))]

        def eval_func(**kwargs):
            if kwargs["i"] == 2:
                raise ValueError("instance 2 is infeasible")
            return kwargs["value"]

        def get_dev():
            return {"case.txt": [0, 1, 2]}
    '''))
    log = tmp_path / "log.jsonl"

    def write_case(n_instances, work):
        (task_dir / "case.txt").write_text(f"{n_instances} {work} {log}")
        log.write_text("")

    write_case(6, 10_000)
    return {"src_dir": str(tmp_path), "task": "toy", "log": log, "write_case": write_case}


TOY_SOLVE = '''
import json, os, time

def solve(i, work, log, **kwargs):
    start, t0 = time.time(), time.perf_counter()
    x = 0
    for k in range(work):
        x += k * k % 7
    record = {"start": start, "end": time.time(), "elapsed": time.perf_counter() - t0,
              "cpus": sorted(os.sched_getaffinity(0)), "pid": os.getpid(), "run": os.getppid()}
    with open(log, "a") as f:
        f.write(json.dumps(record) + "\\n")
    return {"value": float(i + 1)}
'''
