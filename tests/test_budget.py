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


def test_reevo_generations_follow_reference_schedule():
    method = make("reevo", FakeLLM())
    method.run(FakeEvaluator(), budget=64, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops[0] == "seed" and ops[1:31] == ["init"] * 30, "seed + 30 initial heuristics"
    generation = ["crossover"] * 10 + ["mutation"] * 5
    assert ops[31:] == generation * 2 + ["crossover"] * 3, "per generation: 10 crossovers, then 5 elitist mutations"
    assert all(r["reflection"] for r in method.recorder.records if r["operator"] == "crossover")
    assert method.long_term_reflection


def test_hsevo_generations_follow_reference_schedule():
    method = make("hsevo", FakeLLM())
    method.run(FakeEvaluator(), budget=64, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops[0] == "seed" and ops[1:31] == ["init"] * 30, "seed + 30 initial heuristics"
    generation = ["crossover"] * 10 + ["mutation"] * 5 + ["hs"] * (5 + 5)
    assert ops[31:] == generation + ["crossover"] * 8, "crossovers, elitist mutations, hm_size + max_iter harmonies"
    hs = [r for r in method.recorder.records if r["operator"] == "hs"]
    assert all(0.0 <= r["parameters"]["alpha"] <= 1.0 for r in hs[:5]), "initial harmonies sample the given range"
    assert len({r["code"] for r in hs}) > 1


def test_hsevo_failed_harmony_search_costs_one_unit_per_try():
    class NoParameters(FakeLLM):
        def __call__(self, prompt, **kwargs):
            return super().__call__(prompt.replace("parameter_ranges", "ranges"), **kwargs)

    method = make("hsevo", NoParameters())
    method.run(FakeEvaluator(), budget=60, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops[31:49] == ["crossover"] * 10 + ["mutation"] * 5 + ["hs"] * 3, "3 failed tries, one unit each"
    assert len(ops) == 60


def test_hsevo_extracts_solve_parameters():
    from method.hsevo import extract_to_hs
    response = ("```python\nimport math\n\ndef helper(x, w=2.0):\n    return x * w\n\n"
                "def solve(alpha: float = 0.3, beta=4, **kwargs):\n    return {'v': helper(alpha) + beta}\n```\n"
                "```python\nparameter_ranges = {'alpha': (0.1, 0.9), 'beta': (1.0, 8.0)}\n```")
    ranges, block, int_names = extract_to_hs(response)
    assert ranges == {"alpha": (0.1, 0.9), "beta": (1.0, 8.0)}
    assert "def solve(alpha: float = {alpha}, beta= {beta}, **kwargs):" in block
    assert "def helper(x, w=2.0):" in block, "only the solve signature is parameterized"
    assert int_names == {"beta"}, "an int default keeps int values"
    assert extract_to_hs(response.replace("(1.0, 8.0)", "(1.0, float('inf'))")) == (None, None, None)
    assert extract_to_hs(response.replace("(1.0, 8.0)", "(__import__('os'), 8.0)")) == (None, None, None)


class StructurallyDiverseLLM(FakeLLM):
    """Programs of four different shapes, so that CodeBLEU features separate them into several niches."""

    SHAPES = [
        "def solve(**kwargs):\n    total = 0\n    for i in range({n} % 7):\n        total += i * i\n    return {{'v': total}}",
        "def helper(x):\n    return x if x < 2 else helper(x - 1) + helper(x - 2)\n\n"
        "def solve(**kwargs):\n    return {{'v': helper({n} % 9)}}",
        "def solve(**kwargs):\n    values = [k * 3 for k in range({n} % 11) if k % 2]\n    return {{'v': sum(values)}}",
        "class Solver:\n    def __init__(self, seed):\n        self.seed = seed\n\n    def run(self):\n"
        "        return self.seed % 13\n\ndef solve(**kwargs):\n    return {{'v': Solver({n}).run()}}",
    ]

    def __call__(self, prompt, **kwargs):
        with self.lock:
            n = self.rng.getrandbits(48)
        if "provide targeted suggestions" in prompt or "summarize" in prompt:
            return "{Use a better neighbourhood.}"
        return f"{{Shape {n % 4} idea {n}.}}\n```python\n{self.SHAPES[n % 4].format(n=n)}\n```"


def test_partevo_generation_follows_reference_schedule():
    method = make("partevo", StructurallyDiverseLLM())
    method.run(FakeEvaluator(), budget=80, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops[:18] == ["init"] * 18, "batches of 3 until N=16 valid individuals"
    sizes = [niche["size"] for niche in method.niches]
    assert sum(sizes) == 16 and 2 <= len(sizes) <= 4, f"niche sizes {sizes}"
    per_niche = sum(min(2, size) for size in sizes)
    expected = ["re"] * per_niche + ["cn"] * per_niche + ["se"] * per_niche + ["lge"] * 16
    assert ops[18:18 + len(expected)] == expected[:80 - 18], "RE, CN, SE: m per niche; LGE: every member"
    assert all(r["reflection"] == "Use a better neighbourhood." for r in method.recorder.records
               if r["operator"] == "re")
    assert method.summary == "Use a better neighbourhood."
    assert [len(niche["population"]) for niche in method.niches] == sizes, "niches keep their initial size"
    assert [sol["obj"] for sol in method.archive.solutions] == sorted(sol["obj"] for sol in method.archive.solutions)


def test_partevo_reflection_keeps_nested_braces():
    from method.partevo import first_brace_group
    response = 'Advice:\n{"suggestions": [{"issue": "a"}, {"issue": "b"}]}\nThanks.'
    assert first_brace_group(response) == '"suggestions": [{"issue": "a"}, {"issue": "b"}]'
    assert first_brace_group("{unbalanced {x}") is None


def test_partevo_roulette_selection():
    import numpy as np
    from method.partevo import roulette_select, selection_weights
    objs = np.array([-0.2247, -0.6597, -0.2693, -0.4482])
    assert np.allclose(selection_weights(objs, "rank"), [1 / 4, 1, 1 / 3, 1 / 2]), "rank 1 = lowest objective"
    reference = selection_weights(objs, "reference")
    assert reference.max() / reference.min() < 1.5, "reference weights are near-uniform on CO-Bench scores"
    pop = [{"obj": o} for o in objs]
    np.random.seed(0)
    for weighting in ("reference", "rank"):
        assert all(pop[1] in roulette_select(pop, 2, elite=True, weighting=weighting) for _ in range(50))
    assert any(pop[1] not in roulette_select(pop, 2, elite=False) for _ in range(50))
    kept = sum(pop[1] in roulette_select(pop, 1, elite=False, weighting="rank") for _ in range(400)) / 400
    assert kept > 0.4, f"rank weights favour the best (kept {kept:.2f}, uniform would be 0.25)"

    method = make("partevo", StructurallyDiverseLLM(),
                  overrides=["params.niche_management=elite_roulette", "params.selection_weights=rank"])
    method.run(FakeEvaluator(), budget=80, verbose=False)
    for niche_id, niche in enumerate(method.niches):
        offspring = [r["objective"] for r in method.recorder.records if r["niche"] == niche_id and r["objective"]]
        assert min(ind["obj"] for ind in niche["population"]) <= min(offspring), "elite trimming keeps the best"


def test_full_paper_budgets():
    assert make("eoh", FakeLLM()).default_budget() == 10 + 20 * 5 * 10
    assert make("mcts_ahd", FakeLLM()).max_evaluations == 1000
    assert make("reevo", FakeLLM()).default_budget() == 1 + 30 + 5 * 15
    assert make("partevo", FakeLLM()).max_samples == 500
    hsevo = make("hsevo", FakeLLM())
    hsevo.run(FakeEvaluator(), budget=None, verbose=False)
    assert len(hsevo.recorder.records) == 1 + 30 + 17 * 25, "HSEvo: generations start while fewer than max_fe"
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


@pytest.mark.parametrize("name", ["funsearch", "reevo", "hsevo"])
def test_seed_counts_as_a_step(name):
    method = make(name, FakeLLM())
    method.run(FakeEvaluator(), budget=5, verbose=False)
    ops = [r["operator"] for r in method.recorder.records]
    assert ops[0] == "seed" and len(ops) == 5
