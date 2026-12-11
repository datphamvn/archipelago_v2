"""ParallelEvaluator gives `solve` its own copy of the instance: a program that changes its input in place is scored
on the instance as loaded (upstream scores it on the changed instance), and the time of the copy is not taken from
the program's timeout."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import ROOT
from evaluation import get_data
from evaluation.evaluate import evaluate_instance as upstream_evaluate_instance
from method.core import ParallelEvaluator
from method.core.evaluator import evaluate_instance

# the cost of the assignment 0, 1, 2 on the instance as loaded is 3 + 1 + 2 = 6
ZEROES_ITS_INPUT = '''
def solve(costs, **kwargs):
    for i in range(len(costs)):
        costs[i] = 0
    return {"order": [0, 1, 2]}
'''
HONEST = '''
import time

def solve(costs, **kwargs):
    time.sleep(SECONDS)
    return {"order": [0, 1, 2]}
'''


def write_cost_task(tmp_path, costs="[3, 1, 2]", imports=""):
    """A task that scores a solution by the costs of the instance; `costs` is the expression that builds them."""
    task_dir = tmp_path / "costs"
    task_dir.mkdir()
    (task_dir / "config.py").write_text(textwrap.dedent(f'''
        {imports}

        DESCRIPTION = "Toy task."

        def solve(**kwargs):
            return {{}}

        def load_data(input_path):
            return [{{"costs": {costs}}}]

        def eval_func(**kwargs):
            return sum(kwargs["costs"][j] for j in kwargs["order"])
    '''))
    (task_dir / "case.txt").write_text("")


def _solve(source):
    namespace = {}
    exec(source, namespace)
    return namespace["solve"]


def test_a_program_that_changes_its_input_is_scored_on_the_instance_as_loaded(tmp_path):
    def eval_func(**kwargs):
        return sum(kwargs["costs"][j] for j in kwargs["order"])

    honest = HONEST.replace("SECONDS", "0")
    assert upstream_evaluate_instance({"costs": [3, 1, 2]}, _solve(ZEROES_ITS_INPUT), eval_func) == 0, "the loophole"
    instance = {"costs": [3, 1, 2]}
    assert evaluate_instance(instance, _solve(ZEROES_ITS_INPUT), eval_func) == 6
    assert instance == {"costs": [3, 1, 2]}
    assert evaluate_instance({"costs": [3, 1, 2]}, _solve(honest), eval_func) == 6

    write_cost_task(tmp_path)
    evaluator = ParallelEvaluator(get_data("costs", src_dir=str(tmp_path)), timeout=10,
                                  slot_dir=str(tmp_path / "slots"))
    try:
        results = [evaluator.evaluate(code) for code in (ZEROES_ITS_INPUT, honest, ZEROES_ITS_INPUT)]
    finally:
        evaluator.close()
    assert all(fb.results == {"case.txt": ([6], None)} and fb.dev_score == 6 for fb in results)


@pytest.mark.slow
def test_the_copy_of_the_instance_is_not_taken_from_the_timeout(tmp_path):
    """Timeout 1 s gives a program 2 s from the start of its process (as upstream). Here the copy takes 1.5 s, so a
    program that needs 1 s ends 2.5 s after the start and must still be scored; one that needs 3 s is stopped."""
    (tmp_path / "slow_costs.py").write_text(textwrap.dedent('''
        import time

        class Costs(list):
            """Slow to pickle only where SLOW is set: in the instance process, which copies the instance."""
            SLOW = 0.0

            def __reduce__(self):
                time.sleep(Costs.SLOW)
                return (Costs, (list(self),))
    '''))
    write_cost_task(tmp_path, costs="Costs([3, 1, 2])", imports="from slow_costs import Costs")
    # config.py is imported again in the instance process (for eval_func), before the copy is made
    with open(tmp_path / "costs" / "config.py", "a") as f:
        f.write("\nimport multiprocessing\nif multiprocessing.parent_process() is not None:\n    Costs.SLOW = 1.5\n")
    script = textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(ROOT)!r})
        from evaluation import get_data
        from method.core import ParallelEvaluator
        evaluator = ParallelEvaluator(get_data("costs", src_dir={str(tmp_path)!r}), timeout=1,
                                      slot_dir={str(tmp_path / 'slots')!r})
        honest = {HONEST!r}
        print(json.dumps([evaluator.evaluate(honest.replace("SECONDS", s)).results for s in ("1.0", "3.0")]))
        evaluator.close()
    """)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}   # the instance processes import slow_costs to load `Costs`
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=300, check=True)
    in_time, too_slow = json.loads(out.stdout.strip().splitlines()[-1])
    assert in_time == {"case.txt": [[6], None]}
    assert too_slow == {"case.txt": [["Timeout (1s)"], None]}


def test_the_audit_finds_the_program_whose_score_depended_on_changing_its_input(tmp_path, monkeypatch):
    """method.audit scores one call of `solve` on the instance it worked on (before the fix) and as loaded (now)."""
    from method import audit

    write_cost_task(tmp_path)
    monkeypatch.setattr(audit, "OUT_DIR", tmp_path / "audit")
    honest = HONEST.replace("SECONDS", "0")
    records = [{"id": 1, "code": honest, "dev_score": 6, "test_score": 6, "parents": []},
               {"id": 2, "code": ZEROES_ITS_INPUT, "dev_score": 0, "test_score": 0, "parents": [1]},
               {"id": 3, "code": honest + "\n", "dev_score": 6, "test_score": 6, "parents": [2]}]
    run = {"dir": "run", "config": "eoh", "seed": 1, "timeout": 10, "src_dir": str(tmp_path), "records": records,
           "finished": True, "best": records[1]}
    args = audit.argparse.Namespace(screen=1, limit=None, best=True, flagged=True, unknown=0)
    report, = audit.audit_task("costs", [run], args)
    cache = audit.Cache("costs")   # read back from the file
    assert cache.results[audit.code_id(ZEROES_ITS_INPUT)]["case.txt", 0] == {
        "changed": True, "before": 0.0, "after": 6.0, "seconds": pytest.approx(0, abs=1)}
    assert cache.flagged(audit.code_id(honest)) == (False, False)
    assert (report["input_changed"], report["score_changed"], report["score_changed_ids"]) == (1, 1, [2])
    assert report["records_with_such_a_parent"] == 1
    best = report["best"]
    assert (best["before_dev"], best["after_dev"], best["score_changed"]) == (0, 6, True)
