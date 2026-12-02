"""PocketFlow plumbing shared by every method.

Each method is a top-level `Flow` whose nodes read/write one `shared` dict. Per-candidate work (select parents,
call the LLM, evaluate, register) is a small sub-flow that `run_parallel` executes from several threads at once.
Node instances must keep no per-run state on `self` (PocketFlow shallow-copies them per run); everything
per-run lives in the `shared` dict passed to that run, and method-wide state is guarded by a lock.
"""
import json
import re
import textwrap
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pocketflow import Flow

from evaluation.utils import filter_dev
from method.core.llm import TOKEN_KEYS, add_usage, take_thread_usage, zero_usage

SOLVE_MARKER = "# Implement in Solve Function"
TIMEOUT_HINT = "Your function has a {timeout}-second timeout; aim to return the best possible results within this limit."


def split_problem_description(problem_description: str):
    """Split a CO-Bench `problem_description` into (task text, solve template)."""
    task, marker, template = problem_description.partition(SOLVE_MARKER)
    if not marker:
        raise ValueError(f"problem_description has no {SOLVE_MARKER!r} section")
    return task.strip(), template.strip()


def extract_code_blocks(response: str):
    pattern_backticks = r"```python\s*(.*?)\s*```"
    pattern_dashes = r"^-{3,}\s*\n(.*?)\n-{3,}"
    blocks = re.findall(pattern_backticks, response, re.DOTALL)
    blocks.extend(re.findall(pattern_dashes, response, re.DOTALL | re.MULTILINE))
    return [textwrap.dedent(b) for b in blocks]


@dataclass
class Evaluation:
    score: float               # dev score (higher is better); the only number a method may use
    feedback: str              # dev feedback shown to the method
    failed: bool               # True when no dev instance produced a numeric score
    test_score: float          # recorded only, never shown to a method
    dev_scores: tuple          # per dev instance (errors as 0.0), in sorted case order; FunSearch's signature


def evaluate_code(evaluator, code: str) -> Evaluation:
    fb = evaluator.evaluate(code)
    dev_results = filter_dev(fb.results, evaluator.data.get_dev())
    failed = not any(
        not error and scores and any(not isinstance(s, str) for s in scores)
        for scores, error in dev_results.values()
    )
    dev_scores = tuple(
        0.0 if isinstance(s, str) else round(float(s), 6)
        for case in sorted(dev_results) for s in (dev_results[case][0] or []))
    return Evaluation(score=fb.dev_score, feedback=fb.dev_feedback, failed=failed, test_score=fb.test_score,
                      dev_scores=dev_scores)


@dataclass
class MethodResult:
    code: Optional[str]
    dev_score: Optional[float]
    test_score: Optional[float]
    summary: dict


class RunRecorder:
    """Thread-safe log of every attempt (one upstream step() each); tracks the best candidate by dev score."""

    def __init__(self, method: str, out_dir=None, verbose=True):
        self.method = method
        self.out_dir = Path(out_dir) if out_dir else None
        self.verbose = verbose
        self.records = []
        self.best = None
        self.t0 = time.time()
        self._lock = threading.Lock()
        self._first_id = {}   # code -> id of the first record with that code
        take_thread_usage()   # so calls made before this run aren't charged to its first attempt
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def record(self, operator: str, code: Optional[str], evaluation: Optional[Evaluation], parent_codes=(),
               **meta) -> dict:
        """Log one attempt; `evaluation=None` means nothing was evaluated (`meta["reason"]` says why).

        `parent_codes` are the programs shown in the attempt's prompt; they are logged as `parents`, the ids of the
        records that first produced them, so every parent must already be recorded. `llm` is what the recording
        thread spent on the LLM since its previous record."""
        llm_usage = take_thread_usage()
        with self._lock:
            rec = {
                "id": len(self.records) + 1,
                "operator": operator,
                "parents": [self._first_id[c] for c in parent_codes],
                "llm": llm_usage,
                "elapsed_s": round(time.time() - self.t0, 1),
                "dev_score": None if evaluation is None else evaluation.score,
                "test_score": None if evaluation is None else evaluation.test_score,
                "failed": evaluation is None or evaluation.failed,
                "dev_feedback": None if evaluation is None else evaluation.feedback,
                "code": code,
                **meta,
            }
            self.records.append(rec)
            if code is not None:
                self._first_id.setdefault(code, rec["id"])
            is_best = not rec["failed"] and (self.best is None or rec["dev_score"] > self.best["dev_score"])
            if is_best:
                self.best = rec
            if self.out_dir:
                with open(self.out_dir / "samples.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
            if self.verbose:
                score = meta.get("reason", "generation failed") if evaluation is None else (
                    "failed" if evaluation.failed else f"{evaluation.score:.4f}")
                best = f"{self.best['dev_score']:.4f}" if self.best else "N/A"
                print(f"[{self.method}] #{rec['id']:<4} {operator:<4} dev={score:<18} best={best}"
                      f"{'  *' if is_best else ''}  t={rec['elapsed_s']}s", flush=True)
            return rec

    def first_id(self, code: str) -> int:
        with self._lock:
            return self._first_id[code]

    def save(self, extra: dict) -> dict:
        with self._lock:
            summary = {
                "method": self.method,
                "n_samples": len(self.records),
                "n_evaluated": sum(r["dev_score"] is not None for r in self.records),
                "n_failed": sum(r["failed"] for r in self.records),
                "elapsed_s": round(time.time() - self.t0, 1),
                "best": None if self.best is None else {
                    k: self.best[k] for k in ("id", "operator", "dev_score", "test_score")},
                **extra,
            }
            if self.out_dir:
                (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
                if self.best:
                    (self.out_dir / "best.py").write_text(self.best["code"])
            return summary


def ancestors(records, record_id) -> list:
    """Ids of every ancestor of `record_id` through `parents` links, nearest first."""
    by_id = {r["id"]: r for r in records}
    seen, queue = [], list(by_id[record_id]["parents"])
    while queue:
        parent = queue.pop(0)
        if parent in seen:
            continue
        seen.append(parent)
        queue.extend(by_id[parent]["parents"])
    return seen


class IslandHooks:
    """Points where a method can exchange programs with other islands; no-ops outside an archipelago."""

    def absorb_immigrants(self):
        """Called at the method's own synchronisation point, holding no lock."""

    def start_attempt(self):
        """Called right after an attempt is claimed, holding no lock; an island may pause here."""


def run_method_flow(start_node, shared, recorder: RunRecorder, llm, summary_extra=dict) -> MethodResult:
    """Run a method's top-level flow and return the best candidate; the summary is saved even if the run fails."""
    try:
        Flow(start=start_node).run(shared)
    finally:
        charged = zero_usage()
        for rec in recorder.records:
            add_usage(charged, rec["llm"])
        # calls no attempt paid for, e.g. MCTS-AHD generations that found the budget used up
        outside = {k: llm.usage[k] - charged[k] for k in TOKEN_KEYS}
        summary = recorder.save({**summary_extra(), "llm_usage": dict(llm.usage),
                                 "llm_usage_outside_attempts": outside})
    best = recorder.best
    return MethodResult(code=best and best["code"], dev_score=best and best["dev_score"],
                        test_score=best and best["test_score"], summary=summary)


class Budget:
    """Atomic counter of remaining attempts."""

    def __init__(self, total: int):
        self.total = total
        self.used = 0
        self._lock = threading.Lock()

    def claim(self) -> bool:
        with self._lock:
            if self.used >= self.total:
                return False
            self.used += 1
            return True

    def claim_up_to(self, n: int) -> int:
        """Claim up to `n` units; return how many were granted."""
        return sum(self.claim() for _ in range(n))

    @property
    def remaining(self) -> int:
        with self._lock:
            return self.total - self.used


class BudgetSpent(Exception):
    """A budget shared with other searches ran out; the method stops where it is."""


def run_parallel(sample_flow, n_runs: int, num_workers: int, make_shared):
    """Run `sample_flow` `n_runs` times, keeping up to `num_workers` runs in flight (steady state).

    `make_shared()` is called right after a run slot is claimed and must return that run's shared dict. The first
    exception in any run is re-raised after all workers stop.
    """
    budget = Budget(n_runs)
    errors = []

    def worker():
        while not errors and budget.claim():
            try:
                sample_flow.run(make_shared())
            except Exception as e:
                if not isinstance(e, BudgetSpent):
                    traceback.print_exc()
                errors.append(e)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(num_workers, n_runs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def parallel_map(fn, items, num_workers: int):
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(num_workers, len(items)))) as executor:
        return list(executor.map(fn, items))
