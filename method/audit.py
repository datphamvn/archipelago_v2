"""Find recorded programs whose score depended on changing the instance in place.

Until Dec 7, 2026 (18:06 UTC) `ParallelEvaluator` scored a solution on the instance object that `solve` had received,
as upstream does, so a program that changed its input was scored on the changed instance (method/core/evaluator.py).
This tool runs recorded programs again and scores each solution twice: on the instance `solve` worked on (`before`,
the score before the fix) and on the instance as loaded (`after`, the score now). Both scores come from the same
call of `solve`, so they differ only when the change of the input changed the score.

    .venv/bin/python -m method.audit --all                    # every run in runs/ and runs/backbone/
    .venv/bin/python -m method.audit runs/<task>/<config>/<run> ...
        --screen 1     every evaluated program on the smallest instance of the task (N: of the N case files
                       with the smallest instances)
        --best         the best program of each run on every instance: its recorded score against its score now
        --flagged      every program the screen flagged, on every instance
        --unknown 60   every program whose checks all timed out, again on those instances with 60 s instead of
                       the timeout of the run (a result that took longer than a run allows still tells whether
                       the program changes its input, and counts as a timeout where scores are computed)
        --report       no evaluation: print what the results so far say about each run

A program is flagged when it changed its input or its two scores differ on an instance that was checked. Results
are kept in runs/logs/audit/<task>.jsonl, one line per program and instance, so a call continues where the last
one stopped. Instances run through the machine-wide core slots, one per core, like those of a run.
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import os
import pickle
import random
import signal
import threading
import time
from pathlib import Path

import yaml

from evaluation import get_data
from evaluation.utils import capture_all_output, import_func
from method.core.evaluator import ParallelEvaluator
from method.run import slug

OUT_DIR = Path("runs/logs/audit")
EVAL_GRACE = 60   # seconds a program that has returned its solution gets for the two evaluations


def _audit_worker(instance, solve_source, config_path, queue, cores, copy_seconds, solved):
    try:
        os.setpgrp()
        if cores:
            os.sched_setaffinity(0, cores)
        _, eval_func = import_func(config_path, "load_data", "eval_func")
        namespace = {}
        exec(solve_source, namespace)
        start = time.perf_counter()
        blob = pickle.dumps(instance, protocol=pickle.HIGHEST_PROTOCOL)
        own_instance = pickle.loads(blob)
        copy_seconds.value = time.perf_counter() - start
        with capture_all_output():
            start = time.perf_counter()
            solution = namespace["solve"](**own_instance)
            solved.value = seconds = time.perf_counter() - start
            solution = {str(k): v for k, v in solution.items()}
            changed = _fingerprint(own_instance) != _fingerprint(pickle.loads(blob))
            try:
                solution_copy = copy.deepcopy(solution)
            except Exception:
                solution_copy = solution
            scores = []
            for scored_on, answer in ((own_instance, solution), (instance, solution_copy)):
                start = time.perf_counter()
                try:
                    scores.append(eval_func(**scored_on, **answer))
                except Exception as e:
                    scores.append(f"Exception: {str(e)}")
                seconds += (time.perf_counter() - start) if scored_on is own_instance else 0.0
        queue.put({"changed": changed, "before": _plain(scores[0]), "after": _plain(scores[1]),
                   "seconds": round(seconds, 3)})   # seconds: solve and the first evaluation, as a run timed them
    except Exception as e:
        queue.put({"error": f"Exception: {str(e)}"})


def _fingerprint(instance):
    """Bytes that differ when an instance was changed: two objects unpickled from the same bytes pickle to the
    same bytes unless one was changed. A networkx graph is reduced to its nodes, edges and attributes first,
    because reading a graph already stores cached views in the object."""
    def content(x):
        if hasattr(x, "nodes") and hasattr(x, "edges") and hasattr(x, "graph"):
            return ("graph", type(x).__name__, list(x.nodes(data=True)), list(x.edges(data=True)), dict(x.graph))
        if isinstance(x, dict):
            return {k: content(v) for k, v in x.items()}
        if type(x) in (list, tuple):
            return type(x)(content(v) for v in x)
        return x
    return pickle.dumps(content(instance), protocol=pickle.HIGHEST_PROTOCOL)


def _plain(score):
    """A score as JSON: numbers as float, anything else (an error message, an unexpected object) as text."""
    try:
        return score if isinstance(score, str) else float(score)
    except (TypeError, ValueError):
        return repr(score)


def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


class AuditEvaluator(ParallelEvaluator):
    """Runs one program on one instance and returns {"changed", "before", "after", "seconds"}, {"error"} (the
    program raised, with either evaluator) or {"timeout"}."""

    def _run_instance(self, instance, solve_source):
        cores, slot_fd = self._slots.acquire() if self._slots is not None else (None, None)
        try:
            result_queue = self._ctx.Queue()
            copy_seconds, solved = (self._ctx.Value("d", 0.0, lock=False) for _ in range(2))
            process = self._ctx.Process(target=_audit_worker, args=(
                instance, solve_source, self.data.config_path, result_queue, cores, copy_seconds, solved))
            process.start()
            process.join(self.timeout + 1)
            if process.is_alive():
                process.join(copy_seconds.value)
            if process.is_alive() and solved.value:
                process.join(EVAL_GRACE)
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.join()
                return {"timeout": True}
            try:
                return result_queue.get(timeout=5)
            except Exception:
                return {"error": "No result"}
        finally:
            if slot_fd is not None:
                self._slots.release(slot_fd)

    def as_scored(self, result, key):
        """What a run records for the instance: the score, or the text of a failure. A program that took longer
        than a run allows (solve and the evaluation within timeout + 1 s) counts as a timeout, as in the run."""
        if result is None:
            return "Not checked"
        if "timeout" in result or ("seconds" in result and result["seconds"] > self.timeout + 1):
            return f"Timeout ({self.timeout}s)"
        return result.get("error") or result[key]

    def scores(self, results, key):
        """(dev score, test score) from {(case, index): result}, as `evaluate` computes them."""
        cases = self._cases()
        fb = self._feedback({case: ([self.as_scored(results.get((case, i)), key) for i in range(len(instances))],
                                    None) for case, instances in cases.items()})
        return fb.dev_score, fb.test_score


def code_id(code):
    return hashlib.sha1(code.encode()).hexdigest()


def load_runs(run_dirs):
    """{task: [run]}; a run has its directory, config name, seed, records with code that were evaluated, and its
    best record (None while the run is in flight or when it found no valid program)."""
    by_task = collections.defaultdict(list)
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        if not (run_dir / "samples.jsonl").exists():
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        records = [json.loads(line) for line in open(run_dir / "samples.jsonl")]
        records = [r for r in records if r["code"] and r["dev_score"] is not None]
        summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
        best_id = (summary.get("best") or {}).get("id")
        by_task[cfg["task"]].append({
            "dir": str(run_dir), "config": run_dir.parts[-2], "seed": cfg["seed"], "timeout": cfg["timeout"],
            "src_dir": cfg["src_dir"], "records": records, "finished": bool(summary),
            "best": next((r for r in records if r["id"] == best_id), None)})
    return by_task


class Cache:
    """runs/logs/audit/<task>.jsonl: {"code": sha1, "case": name, "index": i, ...result}, appended as they come."""

    def __init__(self, task):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.path = OUT_DIR / f"{slug(task)}.jsonl"
        self.results = collections.defaultdict(dict)   # code id -> {(case, index): result}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in open(self.path):
                row = json.loads(line)
                self.results[row.pop("code")][row.pop("case"), row.pop("index")] = row

    def add(self, cid, case, index, result):
        with self._lock:
            self.results[cid][case, index] = result
            with open(self.path, "a") as f:
                f.write(json.dumps({"code": cid, "case": case, "index": index, **result}) + "\n")

    def flagged(self, cid):
        """(changed its input, scored differently) over the instances checked so far."""
        results = self.results.get(cid, {}).values()
        return (any(r.get("changed") for r in results),
                any("before" in r and not same(r["before"], r["after"]) for r in results))


def screen_instances(cases, n_cases):
    """The smallest instance (by pickled size) of each of the `n_cases` case files with the smallest instances."""
    smallest = []
    for name in sorted(cases):
        sizes = [len(pickle.dumps(instance, protocol=pickle.HIGHEST_PROTOCOL)) for instance in cases[name]]
        smallest.append((min(sizes), name, sizes.index(min(sizes))))
    return [(name, index) for _, name, index in sorted(smallest)[:n_cases]]


def check(evaluator, cache, jobs, label, again=False):
    """Run every (code, case, index) of `jobs` that has no result yet (with `again`: every job)."""
    cases = evaluator._cases()
    todo = [(code, case, i) for code, case, i in jobs
            if again or (case, i) not in cache.results.get(code_id(code), {})]
    print(f"  {label}: {len(jobs) - len(todo)} of {len(jobs)} checks were done before, {len(todo)} to do",
          flush=True)
    start, done, lock = time.time(), [0], threading.Lock()

    def one(job):
        code, case, i = job
        cache.add(code_id(code), case, i, evaluator._run_instance(cases[case][i], code))
        with lock:
            done[0] += 1
            if done[0] % 2000 == 0:
                print(f"    {done[0]} of {len(todo)} after {(time.time() - start) / 60:.0f} min", flush=True)

    list(evaluator._pool.map(one, todo))


def audit_task(task, runs, args):
    cache = Cache(task)
    programs = {}   # code id -> code, over all runs of the task
    for run in runs:
        for r in run["records"]:
            programs.setdefault(code_id(r["code"]), r["code"])
    evaluator = AuditEvaluator(get_data(task, src_dir=runs[0]["src_dir"]), timeout=runs[0]["timeout"])
    cases = evaluator._cases()
    everything = [(case, i) for case in sorted(cases) for i in range(len(cases[case]))]
    print(f"{task}: {len(runs)} runs, {len(programs)} programs, {len(everything)} instances", flush=True)
    try:
        if args.screen:
            picked = screen_instances(cases, args.screen)
            codes = sorted(programs.values())
            if args.limit:
                codes = random.Random(0).sample(codes, min(args.limit, len(codes)))
            check(evaluator, cache, [(code, case, i) for code in codes for case, i in picked],
                  f"screen of {len(codes)} programs on {picked}")
        if args.best:
            best = {code_id(run["best"]["code"]): run["best"]["code"] for run in runs if run["best"]}
            check(evaluator, cache, [(code, case, i) for code in best.values() for case, i in everything],
                  f"best programs of {len(best)} runs on every instance")
        if args.flagged:
            flagged = [code for cid, code in programs.items() if any(cache.flagged(cid))]
            check(evaluator, cache, [(code, case, i) for code in flagged for case, i in everything],
                  f"{len(flagged)} flagged programs on every instance")
        if args.unknown:
            unknown = [(code, case, i) for cid, code in programs.items() for case, i in cache.results.get(cid, {})
                       if all("timeout" in r for r in cache.results[cid].values())]
            run_timeout, evaluator.timeout = evaluator.timeout, args.unknown
            check(evaluator, cache, unknown, f"checks that timed out, with {args.unknown} s", again=True)
            evaluator.timeout = run_timeout
        return [report_run(task, run, cache, evaluator) for run in runs]
    finally:
        evaluator.close()


def report_run(task, run, cache, evaluator):
    """What the checks say about one run. `score_changed` counts the records whose score depended on changing the
    input, and `records_with_such_a_parent` the records that had one of them in their prompt."""
    checked = changed = 0
    wrong = []
    for r in run["records"]:
        cid = code_id(r["code"])
        checked += cid in cache.results
        input_changed, score_changed = cache.flagged(cid)
        changed += input_changed
        if score_changed:
            wrong.append(r)
    wrong_ids = {r["id"] for r in wrong}
    children = sum(1 for r in run["records"] if wrong_ids & set(r.get("parents") or []))
    out = {"task": task, "dir": run["dir"], "config": run["config"], "seed": run["seed"],
           "finished": run["finished"], "evaluated": len(run["records"]), "checked": checked,
           "input_changed": changed, "score_changed": len(wrong), "score_changed_ids": sorted(wrong_ids)[:20],
           "records_with_such_a_parent": children, "best": None}
    best = run["best"]
    if best:
        results = cache.results.get(code_id(best["code"]), {})
        out["best"] = {"id": best["id"], "recorded_dev": best["dev_score"], "recorded_test": best["test_score"],
                       "input_changed": cache.flagged(code_id(best["code"]))[0],
                       "score_changed": cache.flagged(code_id(best["code"]))[1], "instances_checked": len(results)}
        if len(results) >= sum(len(v) for v in evaluator._cases().values()):
            for key in ("before", "after"):
                out["best"][f"{key}_dev"], out["best"][f"{key}_test"] = evaluator.scores(results, key)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="*")
    parser.add_argument("--all", action="store_true", help="every run in runs/ and runs/backbone/")
    parser.add_argument("--tasks", nargs="+", help="only these tasks (names as in data/)")
    parser.add_argument("--screen", type=int, default=0, metavar="N")
    parser.add_argument("--limit", type=int, metavar="K", help="screen a random sample of K programs per task")
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--flagged", action="store_true")
    parser.add_argument("--unknown", type=int, default=0, metavar="SECONDS")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--name", default="report", help="the report is written to runs/logs/audit/<name>.json")
    args = parser.parse_args()
    run_dirs = list(args.run_dirs)
    if args.all:
        run_dirs += sorted(str(p.parent) for pattern in ("*/*/*/config.yaml", "backbone/*/*/*/*/config.yaml")
                           for p in Path("runs").glob(pattern))
    if not run_dirs or not (args.screen or args.best or args.flagged or args.unknown or args.report):
        parser.error("give runs (or --all) and at least one of --screen, --best, --flagged, --unknown, --report")
    reports = []
    for task, runs in sorted(load_runs(run_dirs).items()):
        if args.tasks and task not in args.tasks:
            continue
        reports += audit_task(task, runs, args)
        for rep in reports[-len(runs):]:
            if rep["score_changed"] or (rep["best"] and rep["best"]["input_changed"]):
                best = rep["best"] or {}
                print(f"  ! {rep['dir']}: {rep['score_changed']} of {rep['evaluated']} records scored differently, "
                      f"{rep['records_with_such_a_parent']} records have such a parent; best: recorded test "
                      f"{best.get('recorded_test')}, now {best.get('after_test', 'not checked on every instance')}",
                      flush=True)
    name = f"{args.name}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(json.dumps(reports, indent=1))
    runs_checked = [r for r in reports if r["checked"]]
    print(f"{len(reports)} runs, {len(runs_checked)} with checked programs: "
          f"{sum(1 for r in runs_checked if r['score_changed'])} have records that scored differently, "
          f"{sum(1 for r in runs_checked if r['input_changed'])} have records that changed their input "
          f"-> {OUT_DIR / name}")


if __name__ == "__main__":
    main()
