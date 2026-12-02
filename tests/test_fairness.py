"""Parallel runs and worker counts keep the comparison fair.

1. Every method config shares the same run protocol (task, budget, timeout, seed, evaluator, LLM endpoint) and the
   same concurrency; only documented paper LLM-sampling keys may differ.
2. Each method really runs at the configured concurrency (MCTS-AHD is capped by its 2k+2 leaf expansions).
3. ParallelEvaluator scores exactly like upstream `evaluation.Evaluator`, also when candidates are evaluated
   concurrently.
4. With pinning, an instance always gets one whole physical core: its CPU time does not depend on how full the
   pool is, and concurrent runs (separate processes) never place two instances on one core.
"""
import json
import os
import statistics
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import ISLAND_NAMES, METHOD_NAMES, PROBLEM, ROOT, TOY_SOLVE, FakeEvaluator, FakeLLM
from evaluation import Evaluator, get_data
from method.config import WORKER_KEY, build_method, candidates_in_flight, load_config, resolve_island
from method.core import ParallelEvaluator, parallel_map
from method.core.evaluator import cpu_slots, parse_cpu_list

SHARED_KEYS = ["task", "src_dir", "timeout", "budget", "seed", "evaluator"]
SHARED_LLM_KEYS = ["model", "base_url", "reasoning_effort", "max_tokens", "system_prompt", "max_concurrency"]
PAPER_LLM_SAMPLING_KEYS = {"temperature", "top_p"}


# ── 1. configs ────────────────────────────────────────────────────────────────

def test_configs_share_the_run_protocol():
    configs = {name: load_config(name) for name in METHOD_NAMES + [
        "archipelago", "archipelago_eoh", "archipelago_funsearch", "archipelago_mcts_ahd", "funsearch_reset30",
        "archipelago_adaptive", "archipelago_adaptive_frontier", "archipelago_unseen", "archipelago_adaptive_unseen",
        "archipelago_merge", "archipelago_merge_frontier", "archipelago_merge_stuck", "archipelago_merge_frontier_eoh",
        "archipelago_merge_frontier_funsearch", "archipelago_merge_frontier_mcts_ahd"]}
    reference = configs["eoh"]
    for name, cfg in configs.items():
        for key in SHARED_KEYS:
            assert cfg[key] == reference[key], f"{name}: `{key}` differs from the other methods"
        for key in SHARED_LLM_KEYS:
            assert cfg["llm"][key] == reference["llm"][key], f"{name}: `llm.{key}` differs"
        differing = {k for k in cfg["llm"] if cfg["llm"].get(k) != reference["llm"].get(k)}
        assert differing <= PAPER_LLM_SAMPLING_KEYS, f"{name}: undocumented LLM differences {differing}"
        assert cfg["evaluator"]["pin"] == "core", "pinning is what keeps per-instance CPU equal across methods"


def test_concurrency_matches_each_methods_structure():
    """Concurrency never changes scores (pinning) or core share (gate); it is set by each algorithm's own unit of
    independent work so that parallelism does not change the algorithm."""
    eoh, funsearch, mcts, reevo, hsevo, partevo = (load_config(name)["params"] for name in METHOD_NAMES)
    assert eoh["num_samplers"] == eoh["pop_size"], "EoH: one wave per N samples of a batch"
    assert funsearch["num_samplers"] == funsearch["samples_per_prompt"], "FunSearch: one prompt's samples in flight"
    leaf_expansions = sum(w for op, w in zip(mcts["operators"], mcts["operator_weights"]) if op != "e1")
    assert mcts["num_workers"] == leaf_expansions, "MCTS-AHD: all 2k+2 leaf expansions at once"
    assert reevo["num_workers"] == reevo["pop_size"], "ReEvo: all crossovers of a generation at once"
    assert hsevo["num_workers"] == hsevo["pop_size"], "HSEvo: all crossovers of a generation at once"
    assert partevo["num_workers"] == partevo["m"] * partevo["n_niches"], "PartEvo: one operator across all niches"
    total = sum(load_config(name)["params"][WORKER_KEY[name]] for name in METHOD_NAMES)
    assert total <= 48, "measured: the LLM endpoint serves 48 concurrent calls without retries"


def island_workers(cfg):
    return {island["method"]: candidates_in_flight(island)
            for island in map(resolve_island, cfg["params"]["islands"])}


def test_archipelago_islands_use_each_methods_worker_count():
    """An island is the standalone method, so it keeps that method's unit of independent work; the run's samplers
    fit in the LLM client and the endpoint."""
    cfg = load_config("archipelago")
    assert island_workers(cfg) == {name: candidates_in_flight(load_config(name)) for name in ISLAND_NAMES}
    assert candidates_in_flight(cfg) <= cfg["llm"]["max_concurrency"] <= 32


@pytest.mark.parametrize("sync", [False, True])
def test_archipelago_measured_concurrency(sync):
    """Islands never exceed their configured workers. Without sync, EoH's and FunSearch's samplers overlap; with
    sync, islands that reach the barrier first pause, so only EoH's full wave is guaranteed."""
    cfg = load_config("archipelago", [f"params.sync={str(sync).lower()}"])
    evaluator = FakeEvaluator(latency=0.2)
    method = build_method(cfg, PROBLEM, FakeLLM(latency=0.05))
    method.run(evaluator, budget=60, verbose=False)
    workers = island_workers(cfg)
    peak = evaluator.in_flight.peak
    lower = workers["eoh"] + workers["funsearch"] if not sync else workers["eoh"]
    assert lower <= peak <= candidates_in_flight(cfg), f"archipelago peak {peak}"


# ── 2. measured concurrency ───────────────────────────────────────────────────

@pytest.mark.parametrize("name", METHOD_NAMES)
def test_measured_concurrency_matches_config(name):
    cfg = load_config(name)
    workers = cfg["params"][WORKER_KEY[name]]
    evaluator = FakeEvaluator(latency=0.2)
    method = build_method(cfg, PROBLEM, FakeLLM(latency=0.05))
    method.run(evaluator, budget=30, verbose=False)
    peak = evaluator.in_flight.peak
    if name == "mcts_ahd":
        leaf_expansions = sum(cfg["params"]["operator_weights"])
        assert 2 <= peak <= min(workers, leaf_expansions), f"MCTS-AHD peak {peak}"
    else:
        assert peak == workers, f"{name} evaluated {peak} candidates at once, config says {workers}"


# ── 3. score parity with upstream ─────────────────────────────────────────────

def test_parallel_evaluator_matches_upstream(toy_task, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # upstream Evaluator writes cpu.lock into the working directory
    data = get_data(toy_task["task"], src_dir=toy_task["src_dir"])
    upstream = Evaluator(data, timeout=10).evaluate(TOY_SOLVE)
    evaluator = ParallelEvaluator(data, timeout=10, slot_dir=str(tmp_path / "slots"))
    try:
        ours = evaluator.evaluate(TOY_SOLVE)
        concurrent = parallel_map(evaluator.evaluate, [TOY_SOLVE] * 4, num_workers=4)
    finally:
        evaluator.close()
    assert ours.results == upstream.results
    assert (ours.score, ours.dev_score, ours.test_score) == (upstream.score, upstream.dev_score, upstream.test_score)
    assert ours.dev_feedback == upstream.dev_feedback
    assert all(fb.results == ours.results and fb.dev_score == ours.dev_score for fb in concurrent)


# ── 4. CPU fairness ───────────────────────────────────────────────────────────

def _siblings(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return parse_cpu_list(path.read_text()) & os.sched_getaffinity(0) if path.exists() else {cpu}


def test_core_slots_are_whole_physical_cores():
    slots = cpu_slots("core")
    flat = [cpu for slot in slots for cpu in slot]
    assert len(flat) == len(set(flat)), "slots must be disjoint"
    assert set(flat) == os.sched_getaffinity(0), "slots must cover every allowed CPU"
    for slot in slots:
        assert set(slot) == _siblings(slot[0]), f"slot {slot} is not one whole physical core"


def _read_log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _evaluate_toy(toy_task, n_instances, work, slot_dir, num_workers=None):
    toy_task["write_case"](n_instances, work)
    data = get_data(toy_task["task"], src_dir=toy_task["src_dir"])
    evaluator = ParallelEvaluator(data, timeout=60, slot_dir=slot_dir, num_workers=num_workers)
    try:
        evaluator.evaluate(TOY_SOLVE)
    finally:
        evaluator.close()
    return _read_log(toy_task["log"]), evaluator


@pytest.mark.slow
def test_instance_cpu_time_does_not_depend_on_load(toy_task, tmp_path):
    slot_dir = str(tmp_path / "slots")
    work = 3_000_000
    alone = [r["elapsed"] for r in _evaluate_toy(toy_task, 8, work, slot_dir, num_workers=1)[0]]
    full, evaluator = _evaluate_toy(toy_task, 2 * len(cpu_slots("core")), work, slot_dir)
    slots = {tuple(s) for s in evaluator.slots}
    assert all(tuple(r["cpus"]) in slots for r in full), "every instance runs pinned to one physical core"
    ratio = statistics.mean(r["elapsed"] for r in full) / statistics.mean(alone)
    assert ratio < 1.25, f"an instance ran {ratio:.2f}x slower with a full pool than alone"


def _run_concurrently(toy_task, tmp_path, in_flight_per_run, n_candidates):
    """Start one evaluator process per entry, each evaluating `n_candidates` with that many in flight."""
    slot_dir = str(tmp_path / "slots")
    runs = []
    for in_flight in in_flight_per_run:
        script = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {str(ROOT)!r})
            from evaluation import get_data
            from method.core import ParallelEvaluator, parallel_map
            data = get_data({toy_task['task']!r}, src_dir={toy_task['src_dir']!r})
            evaluator = ParallelEvaluator(data, timeout=60, slot_dir={slot_dir!r})
            codes = [{TOY_SOLVE!r} + f"\\n# candidate {{i}}" for i in range({n_candidates})]
            parallel_map(evaluator.evaluate, codes, {in_flight})
            evaluator.close()
        """)
        runs.append(subprocess.Popen([sys.executable, "-c", script], cwd=tmp_path))
    assert all(p.wait(timeout=300) == 0 for p in runs)
    return _read_log(toy_task["log"])


@pytest.mark.slow
def test_instance_startup_does_not_depend_on_working_directory(toy_task, tmp_path):
    """Instance processes must start from a preloaded forkserver from any cwd; a re-import (~0.8 s) would be
    charged to the instance's timeout."""
    toy_task["write_case"](32, 1)
    script = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from evaluation import get_data
        from method.core import ParallelEvaluator
        evaluator = ParallelEvaluator(get_data({toy_task['task']!r}, src_dir={toy_task['src_dir']!r}), timeout=60,
                                      slot_dir={str(tmp_path / 'slots')!r})
        evaluator.evaluate({TOY_SOLVE!r})
        start = time.time()
        evaluator.evaluate({TOY_SOLVE!r})
        print(time.time() - start)
        evaluator.close()
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=300, check=True)
    elapsed = float(out.stdout.strip().splitlines()[-1])
    assert elapsed < 1.0, f"32 trivial instances took {elapsed:.2f}s: instance processes are re-importing modules"


@pytest.mark.slow
def test_concurrent_runs_get_equal_core_share(toy_task, tmp_path):
    """A run with fewer candidates in flight (e.g. MCTS-AHD) is not starved by runs with a constant backlog."""
    toy_task["write_case"](16, 2_000_000)
    records = _run_concurrently(toy_task, tmp_path, in_flight_per_run=[6, 6, 1], n_candidates=12)
    runs = {r["run"] for r in records}
    assert len(runs) == 3
    start = max(min(r["start"] for r in records if r["run"] == run) for run in runs)
    end = min(max(r["end"] for r in records if r["run"] == run) for run in runs)
    core_time = {run: sum(max(0.0, min(r["end"], end) - max(r["start"], start)) for r in records if r["run"] == run)
                 for run in runs}
    shares = sorted(t / sum(core_time.values()) for t in core_time.values())
    assert shares[0] > 0.25 and shares[-1] < 0.42, f"core-time shares while all runs were active: {shares}"


@pytest.mark.slow
def test_concurrent_runs_never_share_a_core(toy_task, tmp_path):
    toy_task["write_case"](12, 2_000_000)
    records = _run_concurrently(toy_task, tmp_path, in_flight_per_run=[1, 1, 1], n_candidates=1)
    assert len(records) == 3 * 12
    assert len({r["pid"] for r in records}) == len(records)
    n_slots = len(cpu_slots("core"))
    for i, a in enumerate(records):
        overlapping = [b for b in records[i + 1:] if a["start"] < b["end"] and b["start"] < a["end"]]
        for b in overlapping:
            assert not set(a["cpus"]) & set(b["cpus"]), "two concurrent instances shared a physical core"
        concurrent = 1 + sum(1 for b in records if b is not a and b["start"] <= a["start"] < b["end"])
        assert concurrent <= n_slots, "more instances ran at once than there are physical cores"
