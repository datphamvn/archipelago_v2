"""Run a grid of configs x tasks with `method.run`, keeping the candidates in flight within the LLM endpoint's limit.

    .venv/bin/python -m method.batch --configs archipelago eoh funsearch mcts_ahd \
        --tasks "Job shop scheduling" "Aircraft landing" --set budget=500 --capacity 30
    .venv/bin/python -m method.batch --job "eoh=Crew scheduling" --job "funsearch=Crew scheduling" \
        --set budget=500 --capacity 30
    .venv/bin/python -m method.batch --job "eoh@1=Crew scheduling" --job "eoh@2=Crew scheduling" \
        --job "eoh@1=Aircraft landing" --ordered --lookahead 2 --set budget=500 --capacity 30

A run's weight is its configured candidates in flight (EoH/FunSearch `num_samplers`, MCTS-AHD `num_workers`; an
archipelago sums its islands). Runs start, largest weight first, whenever their weight fits in `--capacity`, so
concurrent runs never exceed it. With `--ordered` they start in the given order instead, so the first tasks of a
long queue finish first: only the `--lookahead` runs behind the first run that is waiting for capacity may start
ahead of it (default 0: none), so a heavy run is passed a bounded number of times. `CONFIG@SEED=TASK` gives a run
its own seed. Scores do not depend on which runs share the machine (evaluation is pinned to whole cores). Each run
logs to runs/logs/batch/<task>__<config>__<overrides>.log; a run that fails is reported, not retried, and its log
is kept as <log>.failed-<time>.log. With `--stall-minutes` a run whose log has not grown for that long is stopped
and counts as failed, so a run that hangs does not hold the runs behind it. With `--count-other-runs` the
`method.run` processes that this batch did not start (runs of an earlier batch, or started by hand) count against
the capacity too, so a batch can be started while runs are in flight.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from method.config import candidates_in_flight, load_config
from method.run import slug


def stop(proc):
    """Kill a run with every process it started. Each run is a session of its own; the instance processes of its
    evaluator are in process groups of their own, so they are found by session. An instance left running would
    keep its core without holding the core's slot."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            session = int(stat.read_text().rsplit(")", 1)[1].split()[3])
            if session == proc.pid:
                os.kill(int(stat.parent.name), signal.SIGKILL)
        except (OSError, ValueError, IndexError):
            pass   # the process has ended
    proc.kill()


def other_runs(own_pids):
    """Candidates in flight of the `python -m method.run <config> --set ...` processes not in `own_pids`."""
    weight = 0
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmdline.read_text().split("\0")
            i = argv.index("method.run")
            if argv[i - 1] == "-m" and int(cmdline.parent.name) not in own_pids:
                weight += candidates_in_flight(load_config(argv[i + 1], argv[i + 3::2]))
        except (OSError, ValueError, IndexError, KeyError):
            pass   # not a run, or the process has ended
    return weight


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=[])
    parser.add_argument("--tasks", nargs="+", default=[])
    parser.add_argument("--job", dest="extra_jobs", action="append", default=[], metavar="CONFIG[@SEED]=TASK",
                        help="one more run outside the --configs x --tasks grid, e.g. eoh='Crew scheduling', or "
                             "eoh@1='Crew scheduling' for a run with seed 1")
    parser.add_argument("--jobs-file", help="file with one CONFIG[@SEED]=TASK per line, added after the --job runs")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override applied to every run, e.g. budget=500 or seed=1")
    parser.add_argument("--capacity", type=int, required=True, help="max candidates in flight over all runs")
    parser.add_argument("--ordered", action="store_true",
                        help="start the runs in the given order instead of largest weight first")
    parser.add_argument("--lookahead", type=int, default=0,
                        help="with --ordered: how many runs behind the first waiting run may start ahead of it")
    parser.add_argument("--max-failures", type=int,
                        help="start no more runs once this many runs in a row have failed, e.g. while the LLM "
                             "endpoint is down (the runs in flight finish)")
    parser.add_argument("--count-other-runs", action="store_true",
                        help="count the method.run processes that this batch did not start against the capacity")
    parser.add_argument("--stall-minutes", type=float,
                        help="stop a run whose log has not grown for this long (it counts as failed)")
    args = parser.parse_args()

    specs = [f"{config}={task}" for task in args.tasks for config in args.configs] + args.extra_jobs
    if args.jobs_file:
        specs += [line for line in Path(args.jobs_file).read_text().splitlines() if line.strip()]
    if not specs:
        parser.error("no runs: give --configs and --tasks, --job, or --jobs-file")
    jobs = []
    for spec in specs:
        name, task = spec.split("=", 1)
        config, _, seed = name.partition("@")
        overrides = args.overrides + ([f"seed={seed}"] if seed else [])
        cfg = load_config(config, [f"task={json.dumps(task)}", *overrides])
        if not (Path(cfg["src_dir"]) / task / "config.py").exists():
            raise FileNotFoundError(f"No data for task {task!r} in {cfg['src_dir']}/")
        weight = candidates_in_flight(cfg)
        if weight > args.capacity:
            raise ValueError(f"{config} on {task!r} needs {weight} > capacity {args.capacity}")
        jobs.append({"name": name, "config": config, "task": task, "weight": weight, "overrides": overrides})
    if not args.ordered:
        jobs.sort(key=lambda j: -j["weight"])   # stable: tasks stay in the given order within one weight
    for index, job in enumerate(jobs):
        job["index"] = index

    log_dir = Path("runs/logs/batch")
    log_dir.mkdir(parents=True, exist_ok=True)
    running, results, skipped = [], [], []

    def start(job):
        log = log_dir / f"{slug(job['task'])}__{job['config']}__{slug('_'.join(job['overrides']))}.log"
        cmd = [sys.executable, "-m", "method.run", job["config"], "--set", f"task={json.dumps(job['task'])}"]
        for override in job["overrides"]:
            cmd += ["--set", override]
        with open(log, "w") as out:
            job["proc"] = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        job["log"], job["t0"] = log, time.time()
        job["log_size"], job["log_grew"] = 0, job["t0"]
        running.append(job)
        print(f"[batch] start {job['name']} on {job['task']!r} (weight {job['weight']}, "
              f"in flight {used + job['weight']}/{args.capacity}) -> {log}", flush=True)

    pending, failures_in_a_row, used = list(jobs), 0, 0
    while pending or running:
        for job in list(running):
            code = job["proc"].poll()
            if code is None and args.stall_minutes:
                size = job["log"].stat().st_size
                if size != job["log_size"]:
                    job["log_size"], job["log_grew"] = size, time.time()
                elif time.time() - job["log_grew"] > 60 * args.stall_minutes:
                    print(f"[batch] no output of {job['name']} on {job['task']!r} for {args.stall_minutes:g} min: "
                          f"stopping it", flush=True)
                    stop(job["proc"])
                    job["log_grew"] = time.time()
            if code is not None:
                running.remove(job)
                results.append((job, code))
                failures_in_a_row = 0 if code == 0 else failures_in_a_row + 1
                if code != 0:   # a later run of the same job would overwrite the log
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    job["log"] = job["log"].replace(job["log"].with_name(f"{job['log'].stem}.failed-{stamp}.log"))
                print(f"[batch] {'done' if code == 0 else f'FAILED ({code})'} {job['name']} on {job['task']!r} "
                      f"after {(time.time() - job['t0']) / 60:.0f} min", flush=True)
        if pending and args.max_failures and failures_in_a_row >= args.max_failures:
            print(f"[batch] {failures_in_a_row} runs failed in a row: the {len(pending)} runs left are not started",
                  flush=True)
            skipped, pending = pending, []
        used = sum(j["weight"] for j in running)
        if args.count_other_runs and pending:
            used += other_runs({j["proc"].pid for j in running})
        for job in list(pending):
            if args.ordered and job["index"] > pending[0]["index"] + args.lookahead:
                break
            if used + job["weight"] <= args.capacity:
                pending.remove(job)
                start(job)
                used += job["weight"]
        time.sleep(10)

    failed = [(j, c) for j, c in results if c != 0]
    print(f"[batch] finished {len(results)} runs, {len(failed)} failed"
          + (f", {len(skipped)} not started" if skipped else ""), flush=True)
    for job, code in failed:
        print(f"[batch]   FAILED {job['name']} on {job['task']!r} (exit {code}), see {job['log']}", flush=True)
    sys.exit(1 if failed or skipped else 0)


if __name__ == "__main__":
    main()
