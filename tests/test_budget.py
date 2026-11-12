"""Budget = upstream step() count.

Upstream CO-Bench runs `for _ in range(budget): code = agent.step(); evaluate(code); agent.feedback(...)`, so one
budget unit is one candidate attempt and costs at most one evaluation. A failed generation still costs a step
(upstream agents return a fallback program that is evaluated). Retries inside one attempt (LLM extraction retries,
regenerating duplicate code) do not cost extra steps. The archipelago spends the same units: its islands' attempts
sum to the budget, split statically, and migration never evaluates.
"""
import pytest

from conftest import ALL_METHOD_NAMES, PROBLEM, FakeEvaluator, FakeLLM, worker_overrides
from method.archipelago import split_budget
from method.config import build_method, load_config

BUDGET = 24


def make(name, llm, workers=None, overrides=()):
    overrides = list(overrides)
    if workers is not None:
        overrides += worker_overrides(name, workers)
    return build_method(load_config(name, overrides), PROBLEM, llm)


def assert_archipelago_split(method, budget):
    per_island = [sum(r["island"] == i for r in method.recorder.records) for i in range(len(method.islands))]
    assert per_island == split_budget(budget, method.budget_shares), "each island spends exactly its static share"


@pytest.mark.parametrize("workers", [1, 6])
@pytest.mark.parametrize("llm_mode", ["ok", "flaky"])
@pytest.mark.parametrize("name", ALL_METHOD_NAMES)
def test_budget_counts_one_unit_per_step(name, llm_mode, workers):
    llm, evaluator = FakeLLM(llm_mode, seed=7), FakeEvaluator(fail_rate=0.2)
    method = make(name, llm, workers)
    method.run(evaluator, budget=BUDGET, verbose=False)
    records = method.recorder.records
    evaluated = [r for r in records if r["dev_score"] is not None]

    assert len(records) == BUDGET, "every attempt (one upstream step) is recorded and counted exactly once"
    assert evaluator.calls == len(evaluated) <= BUDGET, "at most one evaluation per step, never beyond the budget"
    if llm_mode == "flaky":
        assert len(evaluated) < BUDGET, "failed generations must still consume steps"
        assert llm.calls.total > BUDGET, "in-attempt retries happen without consuming extra steps"
    if name == "archipelago":
        assert_archipelago_split(method, BUDGET)


@pytest.mark.parametrize("name", ALL_METHOD_NAMES)
def test_budget_is_exact_for_other_sizes(name):
    for budget in ((3, 7, 13) if name == "archipelago" else (1, 7, 13)):   # >= 1 attempt per island
        evaluator = FakeEvaluator()
        method = make(name, FakeLLM(seed=budget), workers=6)
        method.run(evaluator, budget=budget, verbose=False)
        assert len(method.recorder.records) == budget
        assert evaluator.calls <= budget
        if name == "archipelago":
            assert_archipelago_split(method, budget)


def test_eoh_generations_follow_operator_schedule():
    method = make("eoh", FakeLLM(), workers=6)
    method.run(FakeEvaluator(), budget=64, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops.count("i1") == 10, "paper: N initial heuristics"
    evolution = sorted(ops[10:])
    assert len(evolution) == 54
    assert {op: evolution.count(op) for op in set(evolution)} == {"e1": 11, "e2": 11, "m1": 11, "m2": 11, "m3": 10}


def test_full_paper_budgets():
    assert make("eoh", FakeLLM()).default_budget() == 10 + 20 * 5 * 10
    assert make("mcts_ahd", FakeLLM()).max_evaluations == 1000
    with pytest.raises(ValueError):
        make("funsearch", FakeLLM()).run(FakeEvaluator(), budget=None, verbose=False)


def test_funsearch_resets_are_logged_and_free():
    """Wall-clock resets of the weaker islands are logged and never cost or add attempts."""
    method = make("funsearch", FakeLLM(latency=0.01), overrides=["params.reset_period=0.05"])
    method.run(FakeEvaluator(latency=0.01), budget=60, verbose=False)
    assert len(method.recorder.records) == 60
    resets = method.summary_extra()["resets"]
    assert resets, "a 50 ms period must reset during a run of 60 attempts"
    ids = [r["after_record"] for r in resets]
    assert ids == sorted(ids) and all(1 <= i <= 60 for i in ids)


def test_funsearch_seed_counts_as_a_step():
    method = make("funsearch", FakeLLM())
    method.run(FakeEvaluator(), budget=5, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops[0] == "seed" and len(ops) == 5
