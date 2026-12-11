"""Heterogeneous archipelago: same budget unit as a single method, static split, and working migration."""
import threading
import time

import pytest
from pocketflow import Node

from conftest import ALL_METHOD_NAMES, PROBLEM, FakeEvaluator, FakeLLM, worker_overrides
from method.archipelago import Migrant, adaptive_shares, epoch_gains, split_budget
from method.config import build_method, load_config
from method.core.workflow import Evaluation


def run_with_timeout(method, evaluator, budget, timeout=60):
    """Run in a thread; fail instead of hanging forever if the islands deadlock. Returns the raised error."""
    outcome = {}

    def target():
        try:
            method.run(evaluator, budget=budget, verbose=False)
        except Exception as e:
            outcome["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "the archipelago deadlocked"
    return outcome.get("error")


def make(llm, overrides=()):
    return build_method(load_config("archipelago", list(overrides)), PROBLEM, llm)


def island_records(method, index):
    return [r for r in method.recorder.records if r["island"] == index]


def test_split_budget_is_exact():
    assert split_budget(64, [1, 1, 1]) == [22, 21, 21]
    assert split_budget(10, [2, 1, 1]) == [5, 3, 2]
    for budget in (3, 7, 13, 100):
        assert sum(split_budget(budget, [1, 2, 3])) == budget


def test_ring_migration_reaches_every_island():
    # EoH absorbs migrants only between generations; N=4 gives it several generations in 50 attempts.
    small_eoh = "[{config: eoh, params: {pop_size: 4, n_parents: 2, num_samplers: 4}}, {config: funsearch}, " \
                "{config: mcts_ahd}]"
    method = make(FakeLLM(seed=3), ["params.topology=ring", f"params.islands={small_eoh}"])
    evaluator = FakeEvaluator(fail_rate=0.2)
    method.run(evaluator, budget=150, verbose=False)
    assert len(method.recorder.records) == 150 and evaluator.calls <= 150, "migration costs no budget"
    names = [island.name for island in method.islands]
    assert len(method.hub.log) >= 3
    for entry in method.hub.log:
        for route in entry["routes"]:
            assert names.index(route["to"]) == (names.index(route["from"]) + 1) % 3, "ring: i -> i+1"
    assert all(island.n_immigrants > 0 for island in method.islands)


def test_each_method_absorbs_a_migrant():
    method = make(FakeLLM(), ["params.migration_interval=1000"])
    method.run(FakeEvaluator(), budget=60, verbose=False)
    eoh, funsearch, mcts = method.islands
    evaluation = Evaluation(score=2.0, feedback="", failed=False, test_score=2.0, dev_scores=(2.0,))
    code = "def solve(**kwargs):\n    return {'migrant': 1}"
    weakest = min(range(len(funsearch.database.islands)),
                  key=lambda i: funsearch.database.islands[i].best.score)
    for index in range(3):
        method.hub.inboxes[index].append(Migrant(code, None, evaluation, source=(index + 1) % 3))
        method.islands[index].absorb_immigrants()

    assert eoh.population[0]["code"] == code and eoh.population[0]["objective"] == -2.0
    assert eoh.population[0]["algorithm"], "a program without a description is described before entering EoH"
    assert funsearch.database.islands[weakest].best.code == code, "registered in the weakest internal island"
    assert mcts.tree.root.children[-1].code == code and mcts.nodes_set[0]["code"] == code
    assert mcts.nodes_set[0]["algorithm"] == eoh.population[0]["algorithm"], "one description per program"


def test_broadcast_sends_the_global_best_to_every_other_island():
    method = make(FakeLLM(seed=3), ["params.topology=broadcast"])
    method.run(FakeEvaluator(), budget=90, verbose=False)
    assert method.hub.log
    for entry in method.hub.log:
        sources = {route["from"] for route in entry["routes"]}
        assert len(sources) <= 1 and len(entry["routes"]) in (0, 2)
        assert all(route["to"] != route["from"] for route in entry["routes"])


def test_known_programs_are_not_migrated_again():
    method = make(FakeLLM(), ["params.migration_interval=1000"])
    method.run(FakeEvaluator(), budget=9, verbose=False)
    island = method.islands[1]
    own_code = next(iter(island.known_codes))
    evaluation = Evaluation(score=0.5, feedback="", failed=False, test_score=0.5, dev_scores=(0.5,))
    new = Migrant("def solve(**kwargs):\n    return {'new': 1}", None, evaluation, source=0)
    method.hub.inboxes[1] += [Migrant(own_code, None, evaluation, source=0), new, new]
    assert [m.code for m in island.receive(describe=False)] == [new.code]
    method.hub.inboxes[1].append(new)
    assert island.receive(describe=False) == []


def test_islands_keep_their_method_config_sampling():
    eoh, funsearch, mcts = make(FakeLLM()).islands
    base = load_config("eoh")["llm"]
    assert (eoh.llm.temperature, eoh.llm.top_p) == (base["temperature"], base["top_p"])
    assert (funsearch.llm.temperature, funsearch.llm.top_p) == (1.0, 0.95)
    assert (mcts.llm.temperature, mcts.llm.top_p) == (1.0, None)
    assert eoh.pop_size == load_config("eoh")["params"]["pop_size"], "island params come from the method config"


@pytest.mark.parametrize("name", ALL_METHOD_NAMES)
def test_parents_link_to_earlier_records(name):
    method = build_method(load_config(name), PROBLEM, FakeLLM(seed=4))
    method.run(FakeEvaluator(fail_rate=0.2), budget=60, verbose=False)
    records = method.recorder.records
    assert any(r["parents"] for r in records)
    for r in records:
        assert all(p < r["id"] for p in r["parents"]), f"record {r['id']}: parents {r['parents']}"
        if r["operator"].split(":")[-1] in ("i1", "seed"):
            assert r["parents"] == [], "initial samples have no parent"


def test_migrants_become_parents_across_islands():
    method = make(FakeLLM(seed=3), ["params.migration_interval=8"])
    method.run(FakeEvaluator(fail_rate=0.2), budget=150, verbose=False)
    by_id = {r["id"]: r for r in method.recorder.records}
    cross = [(r["id"], p) for r in by_id.values() for p in r["parents"] if by_id[p]["island"] != r["island"]]
    assert cross, "a migrant shown in a prompt links the record to the island that produced it"
    sent = {route["record_id"] for entry in method.hub.log for route in entry["routes"]}
    assert {p for _, p in cross} <= sent, "a cross-island parent is always a program that migrated"
    lineage = method.summary_extra()["best_lineage"]
    assert set(lineage["ancestors_per_island"]) == {island.name for island in method.islands}
    for link in lineage["cross_island_links"]:
        assert by_id[link["parent"]]["island"] != by_id[link["child"]]["island"]


@pytest.mark.parametrize("shares", [[1, 1, 1], [2, 1, 1]])
def test_sync_epochs_keep_islands_in_step(shares):
    """At every synchronous migration each island has made exactly epoch * k attempts, or has finished."""
    k = 5
    method = make(FakeLLM(seed=5), [f"params.migration_interval={k}", f"params.budget_shares={shares}"])
    budget = 80
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), budget) is None
    budgets = split_budget(budget, shares)
    assert method.hub.log
    for entry in method.hub.log:
        assert entry["sync"]
        for attempts, island_budget in zip(entry["island_attempts"], budgets):
            assert attempts == min(entry["epoch"] * k, island_budget), entry
    if shares == [2, 1, 1]:
        assert any(entry["island_attempts"][1:] == [20, 20] and entry["island_attempts"][0] > 20
                   for entry in method.hub.log), "finished islands leave the barrier; the others go on"


@pytest.mark.parametrize("config", ["archipelago", "archipelago_adaptive_unseen", "archipelago_merge",
                                    "archipelago_merge_stuck"])
@pytest.mark.parametrize("llm_mode", ["ok", "flaky"])
@pytest.mark.parametrize("workers", [1, 6])
def test_sync_never_deadlocks(config, llm_mode, workers):
    method = build_method(load_config(config, ["params.migration_interval=2", *worker_overrides(config, workers)]),
                          PROBLEM, FakeLLM(llm_mode, seed=workers))
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), 45) is None
    assert len(method.recorder.records) == 45


class Crash(Node):
    def exec(self, prep_res):
        raise RuntimeError("island crashed")


def test_a_crashed_island_does_not_block_the_others():
    method = make(FakeLLM(), ["params.migration_interval=4"])
    method.islands[2].build_flow = lambda: (Crash(), {})
    error = run_with_timeout(method, FakeEvaluator(), 60)
    assert isinstance(error, RuntimeError) and "island crashed" in str(error)
    assert [len(island_records(method, i)) for i in range(3)] == [20, 20, 0]


def test_a_failed_migration_stops_the_run():
    method = make(FakeLLM(), ["params.migration_interval=4"])

    def broken_export():
        raise KeyError("export failed")

    method.islands[0].export_elite = broken_export
    error = run_with_timeout(method, FakeEvaluator(), 60)
    assert error is not None, "the coordinator's error stops the islands instead of leaving them paused"


def test_topology_none_isolates_the_islands():
    method = make(FakeLLM(seed=2), ["params.topology=none", "params.migration_interval=2"])
    evaluator = FakeEvaluator()
    method.run(evaluator, budget=60, verbose=False)
    assert method.hub.log == [] and not method.hub.sync
    assert all(island.n_immigrants == 0 for island in method.islands)
    by_id = {r["id"]: r for r in method.recorder.records}
    assert all(by_id[p]["island"] == r["island"] for r in by_id.values() for p in r["parents"])
    assert [len(island_records(method, i)) for i in range(3)] == [20, 20, 20]


@pytest.mark.parametrize("config", ["archipelago_eoh", "archipelago_funsearch", "archipelago_mcts_ahd"])
def test_homogeneous_archipelago_migrates(config):
    # 100 attempts per island: EoH (N=10) absorbs migrants before generations 1 and 2, at attempts 10 and 60.
    method = build_method(load_config(config, ["params.migration_interval=8"]), PROBLEM, FakeLLM(seed=6))
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), 300) is None
    assert [len(island_records(method, i)) for i in range(3)] == [100, 100, 100]
    assert len({island.name for island in method.islands}) == 3, "islands of one method are told apart"
    assert sum(island.n_immigrants for island in method.islands) > 0


def test_adaptive_shares_follow_gains_with_a_floor():
    assert adaptive_shares([0, 0.3, 0.1], [1, 1, 1], 0.1, [True] * 3) == pytest.approx([0.1, 0.625, 0.275])
    assert adaptive_shares([0, 0, 0], [1, 2, 1], 0.1, [True] * 3) == [1, 2, 1], "no gain: back to budget_shares"
    assert adaptive_shares([0.5, 0.2, 0], [1, 1, 1], 0.1, [False, True, True])[0] == 0, "finished islands get none"


def test_frontier_credit_ignores_catching_up():
    bests, starts = [0.95, 0.80, 0.99], [0.50, 0.80, 0.98]   # island 0 catches up, island 2 moves the frontier
    assert epoch_gains(bests, starts, [False] * 3) == pytest.approx([0.45, 0, 0.01])
    assert epoch_gains(bests, starts, [True] * 3) == pytest.approx([0, 0, 0.01])


def test_stuck_islands_alone_receive_help():
    method = build_method(load_config("archipelago_merge_stuck", ["params.migration_interval=4"]), PROBLEM,
                          FakeLLM(seed=4))
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), 200) is None
    names = [island.name for island in method.islands]
    routes = 0
    for entry in method.hub.log:
        for route in entry["routes"]:
            routes += 1
            assert entry["stalled"][names.index(route["to"])] >= method.patience, "help goes to stuck islands"
    assert routes > 0


def test_adaptive_islands_start_exactly_their_quotas():
    k, budget = 4, 90
    method = make(FakeLLM(seed=8), ["params.allocation=adaptive", f"params.migration_interval={k}"])
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), budget) is None
    assert len(method.recorder.records) == budget
    done = [0, 0, 0]
    for entry in method.hub.log:
        done = [d + q for d, q in zip(done, entry["quotas"])]
        assert entry["island_attempts"] == done and sum(entry["quotas"]) == 3 * k
    assert len({tuple(entry["quotas"]) for entry in method.hub.log}) > 1, "the split follows the islands' gains"


def test_send_unseen_never_sends_a_program_twice():
    method = make(FakeLLM(seed=3), ["params.send_unseen=true", "params.migration_interval=8"])
    method.run(FakeEvaluator(fail_rate=0.2), budget=150, verbose=False)
    routes = [(route["to"], route["record_id"]) for entry in method.hub.log for route in entry["routes"]]
    assert routes and len(routes) == len(set(routes))
    pending = sum(len(inbox) for inbox in method.hub.inboxes)   # EoH absorbs only between generations
    assert sum(island.n_immigrants for island in method.islands) + pending == len(routes), \
        "every send is new to its target"


@pytest.mark.parametrize("override", ["params.allocation=adaptive", "params.topology=stuck"])
def test_epoch_based_settings_need_sync(override):
    with pytest.raises(ValueError):
        make(FakeLLM(), [override, "params.sync=false"])


def test_merges_combine_the_method_islands_and_reach_them():
    method = build_method(load_config("archipelago_merge", ["params.migration_interval=8"]), PROBLEM, FakeLLM(seed=2))
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), 200) is None
    by_id = {r["id"]: r for r in method.recorder.records}
    merges = [r for r in by_id.values() if r["operator"] == "synthesis4:merge"]
    assert merges and method.hub.log[0]["quotas"][3] == 0, "no merge before the first epoch's programs"
    assert all(len(set(merge["parents"])) == len(merge["parents"]) >= 2 for merge in merges), "distinct parents"
    sent = {route["to"] for entry in method.hub.log for route in entry["routes"] if route["from"] == "synthesis4"}
    assert sent == {"eoh1", "funsearch2", "mcts_ahd3"}


@pytest.mark.parametrize("method_name", ["eoh", "funsearch", "mcts_ahd"])
def test_merges_combine_islands_of_one_method(method_name):
    config = f"archipelago_merge_frontier_{method_name}"
    method = build_method(load_config(config, ["params.migration_interval=8"]), PROBLEM, FakeLLM(seed=2))
    assert run_with_timeout(method, FakeEvaluator(fail_rate=0.2), 200) is None
    assert len(method.recorder.records) == 200
    by_id = {r["id"]: r for r in method.recorder.records}
    merges = [r for r in by_id.values() if r["operator"] == "synthesis4:merge"]
    assert merges and all(len(set(merge["parents"])) == len(merge["parents"]) >= 2 for merge in merges)
    assert {by_id[p]["island"] for merge in merges for p in merge["parents"]} >= {0, 1, 2}, "parents of every copy"
    sent = {route["to"] for entry in method.hub.log for route in entry["routes"] if route["from"] == "synthesis4"}
    assert sent == {f"{method_name}{i}" for i in (1, 2, 3)}


def test_a_merging_island_needs_adaptive_allocation():
    with pytest.raises(ValueError):
        build_method(load_config("archipelago_merge", ["params.allocation=static"]), PROBLEM, FakeLLM())


@pytest.mark.parametrize("override", [
    "params.topology=star",
    "params.sync=maybe",
    "params.send_unseen=maybe",
    "params.credit=best",
    "params.patience=0",
    "params.allocation=greedy",
    "params.min_share=0.5",
    "params.budget_shares=[1, 1]",
    "params.budget_shares=[1, 0, 1]",
    "params.islands=[{config: eoh}]",
    "params.islands=[{config: eoh, params: {not_a_param: 1}}, {config: funsearch}]",
    "params.islands=[{config: archipelago}, {config: funsearch}]",
])
def test_invalid_settings_raise(override):
    with pytest.raises((ValueError, KeyError)):
        make(FakeLLM(), [override])


def test_budget_must_cover_every_island():
    with pytest.raises(ValueError):
        make(FakeLLM()).run(FakeEvaluator(), budget=None, verbose=False)
    with pytest.raises(ValueError):
        make(FakeLLM()).run(FakeEvaluator(), budget=2, verbose=False)


class FailsWhileSiblingsWait(FakeLLM):
    """The fifth FunSearch prompt is answered slowly and then refused for good. By then the island's other samplers
    have recorded their attempts and wait for the next epoch, which starts when the island has recorded its quota."""

    def __init__(self):
        super().__init__()
        self.funsearch_calls = 0

    def __call__(self, prompt, temperature=None, top_p=None, system_prompt=None):
        if prompt.startswith("You are an expert in Operation Research problem"):
            with self.lock:
                self.funsearch_calls += 1
                fails = self.funsearch_calls == 5
            if fails:
                time.sleep(0.5)
                raise RuntimeError("the provider refused the request")
        return super().__call__(prompt, temperature, top_p, system_prompt)


def test_an_attempt_that_fails_while_its_island_waits_at_the_barrier_does_not_deadlock():
    """The failed attempt is never recorded, so its island never reaches its quota: without `MigrationHub.abandon`
    the island's other samplers wait for the next epoch and the other islands wait for the island (a run hung this
    way for 14 hours on Dec 11, 2026)."""
    method = make(FailsWhileSiblingsWait(), ["params.migration_interval=4"])
    error = run_with_timeout(method, FakeEvaluator(), 60, timeout=30)
    assert isinstance(error, RuntimeError) and "refused" in f"{error} {error.__cause__}"
    assert [len(island_records(method, i)) for i in (0, 2)] == [20, 20], "the other islands finish their budgets"
    assert len(island_records(method, 1)) < 20
