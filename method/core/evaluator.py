"""Concurrent drop-in for `evaluation.Evaluator`.

Scores and feedback strings are computed exactly as upstream (same per-instance subprocess + timeout, same
`norm_score` / `filter_dev` / `average_score` / `get_feedback`), with one exception: `solve` gets its own copy of
the instance. Upstream passes one object to `solve` and to `eval_func`, so a program that changes its input in
place is scored on the changed instance (a solver that reduced the cost matrix of the assignment problem in place
scored 322 instead of 1.0). The time the copy takes is added to the timeout, so a program has the same time as
before. Otherwise only scheduling differs:
- instance runs from every concurrent `evaluate()` call share one bounded worker pool (FIFO), so several
  candidates can be evaluated at once without oversubscribing the CPU;
- there is no global `cpu.lock`, and instances are loaded once and cached;
- subprocesses come from a `forkserver`, which is safe while LLM threads are running;
- with `pin="core"` (default) each instance runs alone on one physical core (both hyperthreads), so the CPU an
  instance gets does not depend on how many candidates a method evaluates at once. Timeouts are wall-clock, so
  this keeps scores comparable across methods. `pin="none"` reproduces upstream scheduling;
- core slots are file locks under `slot_dir`, shared by every evaluator process on the machine, so several runs
  started at once share the cores without ever putting two instances on one core.
"""
import fcntl
import multiprocessing as mp
import os
import pickle
import random
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.evaluate import Evaluator, Feedback
from evaluation.utils import average_score, capture_all_output, filter_dev, filter_test, import_func


_REPO_ROOT = str(Path(__file__).resolve().parents[2])


def _put_repo_on_pythonpath():
    """Python 3.11's forkserver preloads modules without the parent's sys.path; outside the repo root the preload
    then fails silently and every instance process re-imports this module (~0.8 s) inside its timeout."""
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if _REPO_ROOT not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([_REPO_ROOT, *paths])


def parse_cpu_list(text):
    """'0-3,8,10-11' -> {0, 1, 2, 3, 8, 10, 11}"""
    cpus = set()
    for part in text.strip().split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def cpu_slots(pin="core", cpus=None):
    """One slot per physical core (`core`: its hyperthread siblings together), or None (`none`: no pinning)."""
    if pin == "none":
        return None
    if pin != "core":
        raise ValueError(f"pin must be 'core' or 'none', got {pin!r}")
    allowed = set(cpus) if cpus is not None else os.sched_getaffinity(0)
    slots, seen = [], set()
    for cpu in sorted(allowed):
        if cpu not in seen:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                siblings = parse_cpu_list(f.read()) & allowed
            seen |= siblings
            slots.append(sorted(siblings))
    return slots


class CoreSlots:
    """Machine-wide CPU slots: a slot is held while its lock file is flock-ed by some evaluator thread.

    Waiters pass one at a time through a machine-wide gate before looking for a free slot, so a thread that just
    released a slot queues behind the waiters of every run instead of re-taking it at once; without the gate, runs
    with a constant backlog starve runs that evaluate one candidate at a time.
    """

    def __init__(self, slots, slot_dir, poll_s=0.01):
        self.slots = slots
        self.poll_s = poll_s
        os.makedirs(slot_dir, exist_ok=True)
        self.gate_path = os.path.join(slot_dir, "gate.lock")
        self.paths = [os.path.join(slot_dir, "cpu" + "_".join(map(str, slot)) + ".lock") for slot in slots]

    def acquire(self):
        order = list(range(len(self.slots)))
        with open(self.gate_path, "a") as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            while True:
                random.shuffle(order)
                for i in order:
                    fd = os.open(self.paths[i], os.O_CREAT | os.O_RDWR, 0o666)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        return self.slots[i], fd
                    except BlockingIOError:
                        os.close(fd)
                time.sleep(self.poll_s)

    @staticmethod
    def release(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def evaluate_instance(instance, solve, eval_func, copy_seconds=None):
    """As upstream `evaluation.evaluate.evaluate_instance`, but `solve` works on a copy of the instance and
    `eval_func` scores its solution on the instance as loaded. `copy_seconds.value` is set to the time of the copy.
    The copy is made with pickle, as the instance came into this process, which is 3 to 4 times faster than
    `copy.deepcopy` on the large instances (0.7 s instead of 2.6 s on a graph of 15 MB)."""
    start = time.perf_counter()
    own_instance = pickle.loads(pickle.dumps(instance, protocol=pickle.HIGHEST_PROTOCOL))
    if copy_seconds is not None:
        copy_seconds.value = time.perf_counter() - start
    solution = solve(**own_instance)
    solution = {str(k): v for k, v in solution.items()}
    return eval_func(**instance, **solution)


def _instance_worker(instance, solve_source, config_path, queue, cores, copy_seconds):
    try:
        os.setpgrp()
        if cores:
            os.sched_setaffinity(0, cores)
        _, eval_func = import_func(config_path, "load_data", "eval_func")
        namespace = {}
        exec(solve_source, namespace)
        if "solve" not in namespace:
            raise ValueError("The source code does not define a 'solve' function.")
        with capture_all_output():
            result = evaluate_instance(instance, namespace["solve"], eval_func, copy_seconds)
        queue.put(result)
    except Exception as e:
        queue.put(f"Exception: {str(e)}")


class ParallelEvaluator(Evaluator):
    def __init__(self, data, timeout=10, num_workers=None, feedback_length=64, pin="core", cpus=None,
                 slot_dir="/tmp/cobench-core-slots"):
        self.data = data
        self.timeout = timeout
        self.feedback_length = feedback_length
        slots = cpu_slots(pin, cpus)
        if slots is None:
            self.num_workers = num_workers or os.cpu_count()
            self._slots = None
        else:
            slots = slots[:num_workers] if num_workers else slots
            self.num_workers = len(slots)
            self._slots = CoreSlots(slots, slot_dir)
        self.slots = slots
        _put_repo_on_pythonpath()
        self._ctx = mp.get_context("forkserver")
        self._ctx.set_forkserver_preload([__name__])
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="eval")
        self._instances = None
        self._load_lock = threading.Lock()

    def _cases(self):
        with self._load_lock:
            if self._instances is None:
                self._instances = {
                    case: list(self.data.load_data(os.path.join(self.data.src_dir, self.data.task, case)))
                    for case in self.data.test_cases}
        return self._instances

    def _run_instance(self, instance, solve_source):
        cores, slot_fd = self._slots.acquire() if self._slots is not None else (None, None)
        try:
            result_queue = self._ctx.Queue()
            copy_seconds = self._ctx.Value("d", 0.0, lock=False)
            process = self._ctx.Process(target=_instance_worker, args=(
                instance, solve_source, self.data.config_path, result_queue, cores, copy_seconds))
            process.start()
            process.join(self.timeout + 1)
            if process.is_alive():
                process.join(copy_seconds.value)   # the copy of the instance is not the program's time
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass  # exited between is_alive() and killpg()
                process.join()
                return f"Timeout ({self.timeout}s)"
            try:
                return result_queue.get_nowait()
            except Exception:
                return "No result"  # the program exited without reporting (e.g. os._exit), as upstream
        finally:
            if slot_fd is not None:
                self._slots.release(slot_fd)

    def evaluate(self, code):
        pending = {case: [self._pool.submit(self._run_instance, instance, code) for instance in instances]
                   for case, instances in self._cases().items()}
        results = {case: ([future.result() for future in futures], None) for case, futures in pending.items()}
        return self._feedback(results)

    def _feedback(self, results):
        results = self.data.norm_score(results)
        dev = self.data.get_dev()
        score = average_score(results, self.data.test_cases)
        dev_score = average_score(filter_dev(results, dev), self.data.test_cases)
        test_score = average_score(filter_test(results, dev), self.data.test_cases)
        return Feedback(
            score=score,
            dev_score=dev_score,
            test_score=test_score,
            feedback=self.get_feedback(results, dev_score),
            dev_feedback=self.get_feedback(filter_dev(results, dev), dev_score),
            test_feedback=self.get_feedback(filter_test(results, dev), test_score),
            results=results,
        )

    def close(self):
        self._pool.shutdown(wait=True)
