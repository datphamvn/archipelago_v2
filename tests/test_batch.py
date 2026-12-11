"""`method.batch` scheduling with fake runs (nothing is started for real): the default order (largest weight
first), `--ordered` (the given order) with `--lookahead`, a seed per run (`CONFIG@SEED=TASK`), `--jobs-file`, and
`--max-failures`."""
import json
import sys
import time
from types import SimpleNamespace

import pytest

from method import batch

WEIGHT = {"eoh": 10, "mcts_ahd": 6, "funsearch": 4}   # candidates in flight of the configs used here


class FakeRuns:
    """Stands in for `subprocess` and `time` in method.batch. Each sleep of the scheduler is one tick; the run
    `<config>[@<seed>]=<task>` takes `durations[run]` ticks (default 1) and exits with `codes[run]` (default 0)."""

    STDOUT = None
    strftime = staticmethod(time.strftime)

    def __init__(self, durations=(), codes=(), silent=()):
        self.durations, self.codes, self.silent = dict(durations), dict(codes), set(silent)
        self.now, self.started, self.killed, self.logs = 0, [], {}, {}

    def Popen(self, cmd, stdout=None, stderr=None, start_new_session=False):
        assert cmd[1:3] == ["-m", "method.run"] and start_new_session
        sets = dict(override.split("=", 1) for override in cmd[5::2])   # as method.run: the last value of a key wins
        run = cmd[3] + (f"@{sets['seed']}" if "seed" in sets else "") + "=" + json.loads(sets["task"])
        end = self.now + self.durations.get(run, 1)
        self.started.append((run, self.now))
        self.logs[run] = (stdout.name, end)

        def poll():
            if run in self.killed:
                return -9
            return self.codes.get(run, 0) if self.now >= end else None
        return SimpleNamespace(pid=-1, poll=poll, kill=lambda: self.killed.setdefault(run, self.now))

    def sleep(self, seconds):
        self.now += 1
        for run, (log, end) in self.logs.items():   # a run that is alive writes a line per tick, unless silent
            if run not in self.silent and run not in self.killed and self.now <= end:
                with open(log, "a") as f:
                    f.write("a sample\n")

    def time(self):
        return 60.0 * self.now

    def peak_weight(self):
        ends = {run: tick + self.durations.get(run, 1) for run, tick in self.started}
        return max(sum(WEIGHT[run.split("=")[0].split("@")[0]] for run, tick in self.started if tick <= t < ends[run])
                   for t in range(self.now))


@pytest.fixture
def run_batch(monkeypatch, tmp_path):
    """run_batch(*argv, durations=, codes=) -> (FakeRuns, exit code), with tasks A and B and logs under tmp_path."""
    for task in ("A", "B"):
        (tmp_path / task).mkdir()
        (tmp_path / task / "config.py").touch()
    monkeypatch.chdir(tmp_path)

    def run(*argv, durations=(), codes=(), silent=()):
        fake = FakeRuns(durations, codes, silent)
        monkeypatch.setattr(batch, "subprocess", fake)
        monkeypatch.setattr(batch, "time", fake)
        monkeypatch.setattr(sys, "argv", ["batch", *argv, "--set", f"src_dir={tmp_path}", "--set", "budget=500"])
        with pytest.raises(SystemExit) as exit_info:
            batch.main()
        return fake, exit_info.value.code
    return run


def jobs_args(jobs):
    return [arg for job in jobs for arg in ("--job", job)]


def starts(fake):
    return [run for run, _ in fake.started]


def test_default_starts_the_largest_weight_first_within_the_capacity(run_batch):
    fake, code = run_batch("--configs", "funsearch", "mcts_ahd", "eoh", "--tasks", "A", "B", "--capacity", "20")
    assert code == 0
    assert starts(fake) == ["eoh=A", "eoh=B", "mcts_ahd=A", "mcts_ahd=B", "funsearch=A", "funsearch=B"]
    assert fake.peak_weight() == 20


def test_ordered_never_starts_a_run_ahead_of_an_earlier_one(run_batch):
    jobs = ["mcts_ahd@1=A", "eoh@1=A", "funsearch@1=A", "funsearch@2=A", "mcts_ahd@1=B"]
    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--capacity", "12", durations={"mcts_ahd@1=A": 3})
    assert code == 0 and starts(fake) == jobs
    tick = dict(fake.started)
    assert tick["eoh@1=A"] == 3, "EoH waits for the capacity that MCTS-AHD holds"
    assert tick["funsearch@1=A"] == tick["funsearch@2=A"] == 4, "FunSearch fits at tick 0 but stays behind EoH"
    assert tick["mcts_ahd@1=B"] == 5 and fake.peak_weight() <= 12

    fake, code = run_batch(*jobs_args(jobs), "--capacity", "12", durations={"mcts_ahd@1=A": 3})
    assert code == 0 and starts(fake)[0] == "eoh@1=A", "without --ordered the largest weight starts first"


def test_lookahead_bounds_how_far_behind_the_first_waiting_run_a_run_may_start(run_batch):
    jobs = ["eoh@1=A", "eoh@2=A", "funsearch@1=A", "funsearch@2=A", "funsearch@1=B"]
    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--lookahead", "2", "--capacity", "14",
                           durations={"eoh@1=A": 3})
    assert code == 0 and fake.peak_weight() <= 14
    tick = dict(fake.started)
    assert (tick["funsearch@1=A"], tick["funsearch@2=A"]) == (0, 1), "the 2 runs behind the waiting EoH pass it"
    assert tick["eoh@2=A"] == tick["funsearch@1=B"] == 3, "the third run behind it fits at tick 2 but waits"


def test_a_run_gets_its_own_seed_and_log(run_batch, tmp_path):
    fake, code = run_batch("--job", "eoh@1=A", "--job", "eoh@2=A", "--job", "eoh=B", "--set", "seed=7",
                           "--capacity", "30")
    assert code == 0 and starts(fake) == ["eoh@1=A", "eoh@2=A", "eoh@7=B"], "a run's seed overrides --set seed"
    logs = sorted(log.name for log in (tmp_path / "runs/logs/batch").iterdir())
    assert len(logs) == 3 and logs[0].endswith("budget_500_seed_1.log") and logs[1].endswith("budget_500_seed_2.log")


def test_jobs_file_adds_runs_in_its_order(run_batch, tmp_path):
    (tmp_path / "jobs.txt").write_text("funsearch@1=A\n\neoh@1=B\n")
    fake, code = run_batch("--jobs-file", str(tmp_path / "jobs.txt"), "--ordered", "--capacity", "10")
    assert code == 0 and fake.started == [("funsearch@1=A", 0), ("eoh@1=B", 1)]


def test_max_failures_stops_after_failures_in_a_row_and_failed_logs_are_kept(run_batch, tmp_path):
    jobs = [f"eoh@{seed}=A" for seed in range(1, 7)]
    codes = {"eoh@1=A": 1, "eoh@3=A": 1, "eoh@4=A": 1}   # the success of seed 2 starts the count again
    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--capacity", "10", "--max-failures", "2", codes=codes)
    assert code == 1 and starts(fake) == jobs[:4], "seeds 5 and 6 are not started"
    logs = [log.name for log in (tmp_path / "runs/logs/batch").iterdir()]
    assert len(logs) == 4 and sum(".failed-" in log for log in logs) == 3

    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--capacity", "10", codes=codes)
    assert code == 1 and starts(fake) == jobs, "without --max-failures every run is started"


def test_a_run_without_output_is_stopped_and_the_runs_behind_it_start(run_batch, tmp_path):
    """One tick of the fake clock is a minute. Both runs take 30 minutes; eoh@1 writes nothing (it hangs)."""
    jobs = ["eoh@1=A", "eoh@2=A", "eoh@1=B"]
    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--capacity", "20", "--stall-minutes", "5",
                           durations={"eoh@1=A": 30, "eoh@2=A": 30}, silent=["eoh@1=A"])
    assert code == 1 and fake.killed == {"eoh@1=A": 6}, "stopped once its log had not grown for more than 5 minutes"
    tick = dict(fake.started)
    assert tick["eoh@1=B"] == 7 and "eoh@2=A" not in fake.killed, "the next run takes its place; a live run goes on"
    logs = [log.name for log in (tmp_path / "runs/logs/batch").iterdir()]
    assert sum(".failed-" in log for log in logs) == 1

    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--capacity", "20",
                           durations={"eoh@1=A": 30, "eoh@2=A": 30}, silent=["eoh@1=A"])
    assert code == 0 and not fake.killed, "without --stall-minutes no run is stopped"


def test_stop_kills_a_run_with_the_processes_of_its_session():
    """A run's instance processes change their process group, so the run is stopped by session."""
    import os
    import subprocess as real_subprocess
    child = ("import os, subprocess, sys, time; "
             "subprocess.Popen([sys.executable, '-c', 'import os, time; os.setpgrp(); time.sleep(600)']); "
             "time.sleep(600)")
    run = real_subprocess.Popen([sys.executable, "-c", child], start_new_session=True)

    def members():
        out = []
        for stat in os.listdir("/proc"):
            try:
                if stat.isdigit() and int(open(f"/proc/{stat}/stat").read().rsplit(")", 1)[1].split()[3]) == run.pid:
                    out.append(int(stat))
            except OSError:
                pass
        return out

    deadline = time.time() + 10
    while len(members()) < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert len(members()) == 2, "the run and the process it started in another process group"
    batch.stop(run)
    run.wait(10)
    deadline = time.time() + 10
    while members() and time.time() < deadline:
        time.sleep(0.05)
    assert members() == []


def test_other_runs_count_against_the_capacity(run_batch, monkeypatch):
    """Runs that this batch did not start hold 30 of the 44 candidates until tick 3."""
    seen = []

    def other_runs(own_pids):
        seen.append(set(own_pids))
        return 30 if batch.time.now < 3 else 0   # batch.time is the fake clock here

    monkeypatch.setattr(batch, "other_runs", other_runs)
    jobs = ["eoh@1=A", "eoh@2=A", "funsearch@1=A"]
    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--lookahead", "5", "--capacity", "44",
                           "--count-other-runs", durations={job: 10 for job in jobs})
    assert code == 0
    tick = dict(fake.started)
    assert (tick["eoh@1=A"], tick["funsearch@1=A"]) == (0, 0), "30 + 10 + 4 fit in 44"
    assert tick["eoh@2=A"] == 3, "the second EoH run starts when the other runs have ended"
    assert all(pids <= {-1} for pids in seen), "the batch passes its own runs, which are not counted twice"

    fake, code = run_batch(*jobs_args(jobs), "--ordered", "--lookahead", "5", "--capacity", "44",
                           durations={job: 10 for job in jobs})
    assert dict(fake.started)["eoh@2=A"] == 0, "without --count-other-runs they are not counted"


def test_other_runs_finds_a_run_by_its_command_line():
    import subprocess as real_subprocess
    before = batch.other_runs(set())
    run = real_subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", "-m", "method.run", "eoh",
                                 "--set", 'task="Aircraft landing"', "--set", "budget=500", "--set", "seed=1"])
    try:
        deadline = time.time() + 10
        while batch.other_runs(set()) == before and time.time() < deadline:
            time.sleep(0.05)
        assert batch.other_runs(set()) == before + WEIGHT["eoh"]
        assert batch.other_runs({run.pid}) == before, "a run of the batch itself is left out"
    finally:
        run.kill()
        run.wait()
