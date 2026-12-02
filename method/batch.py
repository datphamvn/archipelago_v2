"""Run a grid of configs x tasks with `method.run`, keeping the candidates in flight within the LLM endpoint's limit.

    .venv/bin/python -m method.batch --configs archipelago eoh funsearch mcts_ahd \
        --tasks "Job shop scheduling" "Aircraft landing" --set budget=500 --capacity 30
    .venv/bin/python -m method.batch --job "eoh=Crew scheduling" --job "funsearch=Crew scheduling" \
        --set budget=500 --capacity 30

A run's weight is its configured candidates in flight (EoH/FunSearch `num_samplers`, MCTS-AHD `num_workers`; an
archipelago sums its islands). Runs start, largest weight first, whenever their weight fits in `--capacity`, so
concurrent runs never exceed it. Scores do not depend on which runs share the machine (evaluation is pinned to
whole cores). Each run logs to runs/logs/batch/<task>__<config>__<overrides>.log; a run that fails is reported,
not retried.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from method.config import candidates_in_flight, load_config
from method.run import slug


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=[])
    parser.add_argument("--tasks", nargs="+", default=[])
    parser.add_argument("--job", dest="extra_jobs", action="append", default=[], metavar="CONFIG=TASK",
                        help="one more run outside the --configs x --tasks grid, e.g. eoh='Crew scheduling'")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override applied to every run, e.g. budget=500 or seed=1")
    parser.add_argument("--capacity", type=int, required=True, help="max candidates in flight over all runs")
    args = parser.parse_args()

    pairs = [(config, task) for task in args.tasks for config in args.configs]
    pairs += [tuple(job.split("=", 1)) for job in args.extra_jobs]
    if not pairs:
        parser.error("no runs: give --configs and --tasks, or --job")
    jobs = []
    for config, task in pairs:
        cfg = load_config(config, [f"task={json.dumps(task)}", *args.overrides])
        if not (Path(cfg["src_dir"]) / task / "config.py").exists():
            raise FileNotFoundError(f"No data for task {task!r} in {cfg['src_dir']}/")
        weight = candidates_in_flight(cfg)
        if weight > args.capacity:
            raise ValueError(f"{config} on {task!r} needs {weight} > capacity {args.capacity}")
        jobs.append({"config": config, "task": task, "weight": weight})
    jobs.sort(key=lambda j: -j["weight"])   # stable: tasks stay in the given order within one weight

    log_dir = Path("runs/logs/batch")
    log_dir.mkdir(parents=True, exist_ok=True)
    running, results = [], []

    def start(job):
        log = log_dir / f"{slug(job['task'])}__{job['config']}__{slug('_'.join(args.overrides))}.log"
        cmd = [sys.executable, "-m", "method.run", job["config"], "--set", f"task={json.dumps(job['task'])}"]
        for override in args.overrides:
            cmd += ["--set", override]
        with open(log, "w") as out:
            job["proc"] = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        job["log"], job["t0"] = log, time.time()
        running.append(job)
        print(f"[batch] start {job['config']} on {job['task']!r} (weight {job['weight']}, "
              f"in flight {sum(j['weight'] for j in running)}/{args.capacity}) -> {log}", flush=True)

    pending = list(jobs)
    while pending or running:
        for job in list(running):
            code = job["proc"].poll()
            if code is not None:
                running.remove(job)
                results.append((job, code))
                print(f"[batch] {'done' if code == 0 else f'FAILED ({code})'} {job['config']} on {job['task']!r} "
                      f"after {(time.time() - job['t0']) / 60:.0f} min", flush=True)
        used = sum(j["weight"] for j in running)
        for job in list(pending):
            if used + job["weight"] <= args.capacity:
                pending.remove(job)
                start(job)
                used += job["weight"]
        time.sleep(10)

    failed = [(j, c) for j, c in results if c != 0]
    print(f"[batch] finished {len(results)} runs, {len(failed)} failed", flush=True)
    for job, code in failed:
        print(f"[batch]   FAILED {job['config']} on {job['task']!r} (exit {code}), see {job['log']}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
