"""Heterogeneous archipelago: islands that run different methods (EoH, FunSearch, MCTS-AHD) and exchange programs.

Derived from: no upstream file; built from method/eoh.py, method/funsearch.py and method/mcts_ahd.py.
Reference:    the island model of FunSearch (submodules/funsearch), generalised to islands with different searches.

- Each island is the unmodified method built from its own `config/<method>.yaml` (params and LLM sampling, plus
  optional `params` overrides); between migrations it searches exactly like the standalone baseline.
- `budget` is split statically by `budget_shares` (largest remainder). Every attempt goes to one shared recorder as
  `<island>:<operator>`, so a run makes exactly `budget` attempts. Migrants are already evaluated: migration is free.
- `sync: true`: epochs of `migration_interval` attempts per island. An island that has started its k attempts pauses
  in `start_attempt` until every running island has recorded its k; then a coordinator thread migrates. MCTS-AHD
  claims an attempt after generating, so it may hold generated programs across a barrier. `sync: false`: an epoch is
  due every `migration_interval` attempts of all islands together, and fast islands run ahead.
- Topology: `ring` sends each island's best `migration_size` programs to the next island, `broadcast` the overall
  best to every other island, `none` never migrates (the control). A program the target already knows is skipped.
- Each method absorbs migrants at its own synchronisation point: EoH before each generation (population
  management), FunSearch before each prompt (its weakest internal island), MCTS-AHD before each tree descent (a new
  root child that also joins the elite set). A FunSearch program gets a one-off LLM description (temperature 0)
  before it enters EoH or MCTS-AHD.
- Islands never hold their own lock while calling the hub or pausing, and the hub only takes island locks inside its
  own, so migration cannot deadlock. Islands share the global RNG, so a run is not reproducible bit for bit.
"""
import dataclasses
import json
import random
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from pocketflow import Flow, Node

from method.config import resolve_island
from method.core.llm import TOKEN_KEYS, add_usage, thread_usage, zero_usage
from method.core.workflow import (TIMEOUT_HINT, Evaluation, MethodResult, RunRecorder, ancestors, parallel_map,
                                  run_method_flow, split_problem_description)
from method.eoh import EoH
from method.eoh import population_management as eoh_population_management
from method.funsearch import FunSearch, Program
from method.mcts_ahd import MCTSAHD
from method.mcts_ahd import population_management as mcts_population_management

TOPOLOGIES = ("ring", "broadcast", "none")


@dataclass
class Migrant:
    code: str
    algorithm: Optional[str]   # None when the source method keeps no description (FunSearch)
    evaluation: Evaluation
    source: int                # island index

    @property
    def objective(self):
        return -round(self.evaluation.score, 5)


def split_budget(budget, shares):
    """Largest-remainder split of `budget` attempts by `shares`; the parts sum exactly to `budget`."""
    total = sum(shares)
    exact = [budget * s / total for s in shares]
    parts = [int(x) for x in exact]
    by_remainder = sorted(range(len(shares)), key=lambda i: exact[i] - parts[i], reverse=True)
    for i in by_remainder[:budget - sum(parts)]:
        parts[i] += 1
    return parts


class IslandLLM:
    """The shared LLM client with one island's sampling settings; an explicit `temperature` still wins.
    `usage` is what this island spent, migrant descriptions included."""

    def __init__(self, llm, temperature, top_p):
        self.llm = llm
        self.temperature = temperature
        self.top_p = top_p
        self.usage = zero_usage()
        self._lock = threading.Lock()

    def __call__(self, prompt, temperature=None):
        before = dict(thread_usage())
        text = self.llm(prompt, temperature=self.temperature if temperature is None else temperature,
                        top_p=self.top_p)
        spent = {k: thread_usage()[k] - before[k] for k in TOKEN_KEYS}
        with self._lock:
            add_usage(self.usage, spent)
        return text


class IslandRecorder:
    """Records an island's attempts in the shared recorder, tagged with the island; remembers their evaluations."""

    def __init__(self, recorder, island):
        self.recorder = recorder
        self.island = island
        self.verbose = recorder.verbose

    def record(self, operator, code, evaluation, **meta):
        if code is not None:
            self.island.known_codes.add(code)
            if evaluation is not None and not evaluation.failed:
                self.island.evaluations[code] = evaluation
        rec = self.recorder.record(f"{self.island.name}:{operator}", code, evaluation, island=self.island.index,
                                   **meta)
        self.island.hub.on_record(self.island.index)
        return rec


class MigrationHub:
    """Inboxes of the islands and the migration schedule.

    Asynchronous (`sync=False`): an epoch is due every `migration_interval` attempts of all islands together; the
    island that next reaches a checkpoint migrates. Synchronous (`sync=True`): an island may start at most
    `migration_interval` attempts per epoch; when every island still running has recorded them, a coordinator
    thread migrates and starts the next epoch. `topology="none"` never migrates.
    """

    def __init__(self, islands, recorder, topology, sync, migration_interval, migration_size, task):
        self.islands = islands
        self.recorder = recorder
        self.topology = topology
        self.sync = sync and topology != "none"
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.task = task
        self.inboxes = [[] for _ in islands]
        self.log = []
        self.descriptions = {}
        self.lock = threading.Lock()
        self._descriptions_lock = threading.Lock()
        self.island_attempts = [0] * len(islands)
        # sync state, guarded by `self.cond`
        self.cond = threading.Condition()
        self.started = [0] * len(islands)    # attempts started in the current epoch
        self.recorded = [0] * len(islands)   # attempts recorded in the current epoch
        self.done = [False] * len(islands)
        self.error = None

    # ── schedule ──

    def start(self):
        if self.sync:
            self._coordinator = threading.Thread(target=self._coordinate, daemon=True)
            self._coordinator.start()

    def stop(self):
        """Called after every island has finished; re-raises a coordinator error."""
        if self.sync:
            self._coordinator.join()
        if self.error is not None:
            raise self.error

    def start_attempt(self, index):
        if not self.sync:
            return
        with self.cond:
            self.cond.wait_for(lambda: self.started[index] < self.migration_interval or self.error is not None)
            if self.error is not None:
                raise RuntimeError("migration failed; stopping the island") from self.error
            self.started[index] += 1

    def on_record(self, index):
        with self.cond:
            self.island_attempts[index] += 1
            self.recorded[index] += 1
            self.cond.notify_all()

    def finish(self, index):
        with self.cond:
            self.done[index] = True
            self.cond.notify_all()

    def _at_barrier(self):
        k = self.migration_interval
        return all(done or (started == k and recorded == k)
                   for done, started, recorded in zip(self.done, self.started, self.recorded))

    def _coordinate(self):
        try:
            while True:
                with self.cond:
                    self.cond.wait_for(lambda: all(self.done) or self._at_barrier())
                    if all(self.done):
                        return
                with self.lock:
                    self._migrate()
                with self.cond:
                    self.started = [0] * len(self.islands)
                    self.recorded = [0] * len(self.islands)
                    self.cond.notify_all()
        except Exception as e:
            with self.cond:
                self.error = e
                self.cond.notify_all()

    def maybe_migrate(self):
        """Asynchronous schedule: migrate if an epoch is due. Called from island checkpoints."""
        if self.sync or self.topology == "none":
            return
        with self.lock:
            if len(self.recorder.records) // self.migration_interval > len(self.log):
                self._migrate()

    # ── one epoch ──

    def _migrate(self):
        """Send every island's elite along the topology. Caller holds `self.lock`."""
        with self.cond:
            island_attempts = list(self.island_attempts)
        attempts = sum(island_attempts)
        elites = [island.export_elite(self.migration_size) for island in self.islands]
        routes = self._routes(elites)
        for target, migrant in routes:
            self.inboxes[target].append(migrant)
        with self._descriptions_lock:
            for _, migrant in routes:
                if migrant.algorithm is not None:
                    self.descriptions.setdefault(migrant.code, migrant.algorithm)
        entry = {"epoch": len(self.log) + 1, "attempts": attempts, "island_attempts": island_attempts,
                 "topology": self.topology, "sync": self.sync,
                 "routes": [{"from": self.islands[m.source].name, "to": self.islands[t].name,
                             "dev_score": m.evaluation.score, "record_id": self.recorder.first_id(m.code)}
                            for t, m in routes]}
        self.log.append(entry)
        if self.recorder.out_dir:
            with open(self.recorder.out_dir / "migrations.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
        if self.recorder.verbose:
            moves = ", ".join(f"{r['from']}->{r['to']} ({r['dev_score']:.4f})" for r in entry["routes"])
            print(f"[Archipelago] migration {entry['epoch']} at attempts {island_attempts}: "
                  f"{moves or 'nothing to send'}", flush=True)

    def _routes(self, elites):
        """[(target island, migrant)] for one epoch."""
        if self.topology == "ring":
            return [((i + 1) % len(elites), m) for i, migrants in enumerate(elites) for m in migrants]
        candidates = [m for migrants in elites for m in migrants]
        if not candidates:
            return []
        best = max(candidates, key=lambda m: m.evaluation.score)
        return [(i, best) for i in range(len(elites)) if i != best.source]

    def take(self, index):
        with self.lock:
            migrants, self.inboxes[index] = self.inboxes[index], []
        return migrants

    def describe(self, code, llm):
        """A description for a program that has none, written once per program (temperature 0)."""
        with self._descriptions_lock:
            if code in self.descriptions:
                return self.descriptions[code]
        prompt = (f"{self.task}\n"
                  "Following is the code with function name 'solve' implementing an algorithm for the problem.\n\n"
                  f"Code:\n{code}\n\n"
                  "Describe the design idea and main steps of the algorithm in less than 3 sentences. "
                  "Do not give additional explanations.")
        description = llm(prompt, temperature=0).strip()
        with self._descriptions_lock:
            return self.descriptions.setdefault(code, description)


# ── islands: the method classes plus migration export/import ─────────────────

class IslandMixin:
    def attach(self, index, hub):
        self.index = index
        self.hub = hub
        self.known_codes = set()   # every program this island generated or received
        self.evaluations = {}      # code -> Evaluation of its feasible programs, for export
        self.n_immigrants = 0

    def receive(self, describe):
        """Run a due migration, then return the migrants new to this island (described when `describe`)."""
        self.hub.maybe_migrate()
        received = []
        for migrant in self.hub.take(self.index):
            if migrant.code in self.known_codes:
                continue
            self.known_codes.add(migrant.code)
            self.evaluations[migrant.code] = migrant.evaluation
            if describe and migrant.algorithm is None:
                migrant = dataclasses.replace(migrant, algorithm=self.hub.describe(migrant.code, self.llm))
            received.append(migrant)
        self.n_immigrants += len(received)
        return received

    def start_attempt(self):
        self.hub.start_attempt(self.index)

    def _migrants(self, individuals):
        return [Migrant(ind["code"], ind["algorithm"], self.evaluations[ind["code"]], self.index)
                for ind in individuals]


class EoHIsland(IslandMixin, EoH):
    def export_elite(self, k):
        return self._migrants(self.population[:k])

    def absorb_immigrants(self):
        immigrants = [{"algorithm": m.algorithm, "code": m.code, "objective": m.objective}
                      for m in self.receive(describe=True)]
        if immigrants:
            self.population = eoh_population_management(self.population + immigrants, self.pop_size)


class FunSearchIsland(IslandMixin, FunSearch):
    def export_elite(self, k):
        with self.lock:
            bests = {}
            for island in self.database.islands:
                if island.best is not None:
                    bests.setdefault(island.best.code, island.best)
        top = sorted(bests.values(), key=lambda p: p.score, reverse=True)[:k]
        return [Migrant(p.code, None, self.evaluations[p.code], self.index) for p in top]

    def absorb_immigrants(self):
        immigrants = self.receive(describe=False)
        if not immigrants:
            return
        with self.lock:
            for m in immigrants:
                weakest = min(self.database.islands, key=lambda i: i.best.score if i.best else float("-inf"))
                weakest.register(Program(m.code, m.evaluation))


class MCTSAHDIsland(IslandMixin, MCTSAHD):
    def export_elite(self, k):
        return self._migrants(self.nodes_set[:k])

    def absorb_immigrants(self):
        root = self.tree.root
        for m in self.receive(describe=True):
            if any(child.raw_info["objective"] == m.objective for child in root.children):
                continue
            ind = {"algorithm": m.algorithm, "thought": m.algorithm, "code": m.code, "objective": m.objective}
            self.nodes_set = mcts_population_management(self.nodes_set + [ind], self.pop_size)
            self.tree.add_child(root, ind)


ISLAND_CLASSES = {"eoh": EoHIsland, "funsearch": FunSearchIsland, "mcts_ahd": MCTSAHDIsland}


# ── top-level node ────────────────────────────────────────────────────────────

class RunIslands(Node):
    def prep(self, shared):
        return shared["archipelago"]

    def exec(self, archipelago):
        hub = archipelago.hub

        def run_island(island):
            try:
                start, island_shared = island.build_flow()
                Flow(start=start).run(island_shared)
            finally:
                hub.finish(island.index)

        hub.start()
        parallel_map(run_island, archipelago.islands, len(archipelago.islands))
        hub.stop()


class Archipelago:
    def __str__(self):
        return "Archipelago"

    def __init__(self, problem_description, timeout, llm, islands, budget_shares, topology, sync, migration_interval,
                 migration_size, seed):
        if len(islands) < 2:
            raise ValueError(f"An archipelago needs at least 2 islands, got {len(islands)}")
        if len(budget_shares) != len(islands) or any(s <= 0 for s in budget_shares):
            raise ValueError(f"budget_shares must be {len(islands)} positive numbers, got {budget_shares}")
        if topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {TOPOLOGIES}, got {topology!r}")
        if not isinstance(sync, bool):
            raise ValueError(f"sync must be true or false, got {sync!r}")
        if migration_interval < 1 or migration_size < 1:
            raise ValueError(f"migration_interval and migration_size must be >= 1, got "
                             f"{migration_interval} and {migration_size}")
        task, _ = split_problem_description(problem_description)
        self.task = f"{task}\n{TIMEOUT_HINT.format(timeout=timeout)}"
        self.llm = llm
        self.budget_shares = list(budget_shares)
        self.topology = topology
        self.sync = sync
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.seed = seed
        self.islands, self.island_configs = [], []
        for index, spec in enumerate(islands):
            cfg = resolve_island(spec)
            if cfg["method"] not in ISLAND_CLASSES:
                raise ValueError(f"Island {index}: method {cfg['method']!r} cannot be an island "
                                 f"(one of {sorted(ISLAND_CLASSES)})")
            sampling = {"temperature": cfg["llm"]["temperature"], "top_p": cfg["llm"]["top_p"]}
            island = ISLAND_CLASSES[cfg["method"]](problem_description, timeout=timeout,
                                                   llm=IslandLLM(llm, **sampling), seed=seed, **cfg["params"])
            island.name = f"{cfg['method']}{index + 1}"
            self.islands.append(island)
            self.island_configs.append({"name": island.name, "method": cfg["method"], "params": cfg["params"],
                                        **sampling})

    def summary_extra(self):
        records = self.recorder.records
        best = self.recorder.best
        islands = []
        for i, (island, cfg) in enumerate(zip(self.islands, self.island_configs)):
            scores = [r["dev_score"] for r in records if r["island"] == i and not r["failed"]]
            islands.append({**cfg, "budget": self.budgets[i], "attempts": sum(r["island"] == i for r in records),
                            "best_dev_score": max(scores, default=None), "immigrants_received": island.n_immigrants,
                            "llm_usage": dict(island.llm.usage), **island.summary_extra()})
        return {"best_island": best and self.islands[best["island"]].name, "islands": islands,
                "topology": self.topology, "sync": self.hub.sync, "migrations": len(self.hub.log),
                "best_lineage": best and self.lineage(best["id"])}

    def lineage(self, record_id):
        """Ancestry of a record: ancestors per island, and the links where a parent came from another island."""
        by_id = {r["id"]: r for r in self.recorder.records}
        ids = [record_id] + ancestors(self.recorder.records, record_id)
        names = [island.name for island in self.islands]
        per_island = {name: 0 for name in names}
        for i in ids[1:]:
            per_island[names[by_id[i]["island"]]] += 1
        cross = [{"child": i, "parent": p, "from": names[by_id[p]["island"]], "to": names[by_id[i]["island"]]}
                 for i in ids for p in by_id[i]["parents"] if by_id[p]["island"] != by_id[i]["island"]]
        return {"ancestors_per_island": per_island, "cross_island_links": cross}

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        if budget is None:
            raise ValueError("Archipelago has no natural run length; set budget >= the number of islands")
        self.budgets = split_budget(budget, self.budget_shares)
        if min(self.budgets) < 1:
            raise ValueError(f"budget {budget} gives an island no attempt (split {self.budgets})")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.recorder = RunRecorder(str(self), out_dir, verbose)
        self.hub = MigrationHub(self.islands, self.recorder, self.topology, self.sync, self.migration_interval,
                                self.migration_size, self.task)
        for index, (island, island_budget) in enumerate(zip(self.islands, self.budgets)):
            island.attach(index, self.hub)
            island.setup(evaluator, island_budget, IslandRecorder(self.recorder, island))
        return run_method_flow(RunIslands(), {"archipelago": self}, self.recorder, self.llm, self.summary_extra)
