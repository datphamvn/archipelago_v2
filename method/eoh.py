"""EoH (Evolution of Heuristics) as a PocketFlow workflow.

Derived from: agents/eoh_agent.py and agents/eoh/ (CO-Bench wrapper).
Reference:    paper arXiv:2401.02051v3 (Sec. 3.2, 4.1) and submodules/EoH/eoh/src/eoh/eoh/{eoh.py,evolution.py}.

Kept from the paper (generational EoH):
- N initial heuristics with i1; then each generation calls every operator (E1, E2, M1, M2, M3) N times on the same
  population (5N offspring), adds the feasible ones, and keeps the N best (unique objectives, lower is better).
  Paper settings: N=10 (TSP/FSSP), 20 generations, p=5 parents for E1/E2.
- Rank-based parent selection p_i ~ 1/(r_i + N) (p parents for e1/e2, one for m1/m2/m3).
Kept from the reference code: the prompts (task + "implement the following Python function: <template>"), up to
4 LLM attempts to extract {description} + code, and up to 2 regenerations when the code duplicates a population
member.

Changes for CO-Bench:
- objective = -round(dev_score, 5); a program that fails on every dev instance is not added to the population.
- The task text carries the CO-Bench timeout hint.
- A budget that ends mid-generation keeps the operators balanced (round-robin order).
- Workflow:   InitPopulation >> Evolve
  Per sample: SelectParents >> Generate >> Evaluate >> Register
              Generate -"duplicate"-> SelectParents,  Generate -"failed"-> Register
  All samples of a batch (the initial population, or one generation) read the same population snapshot and run
  `num_samplers` at a time, so parallelism does not change the algorithm.
"""
import ast
import heapq
import random
import re
import threading

from pocketflow import Flow, Node

from method.core.workflow import (TIMEOUT_HINT, IslandHooks, MethodResult, RunRecorder, evaluate_code,
                                  run_method_flow, run_parallel, split_problem_description)

MAX_EXTRACT_ATTEMPTS = 4
MAX_DUPLICATE_REGENERATIONS = 2


def parent_selection(pop, m):
    if not pop:
        raise ValueError("Cannot select parents from an empty population.")
    ranks = list(range(len(pop)))
    probs = [1 / (rank + 1 + len(pop)) for rank in ranks]
    return random.choices(pop, weights=probs, k=m)


def population_management(pop, size):
    seen = set()
    unique = []
    for ind in pop:
        if ind["objective"] not in seen:
            seen.add(ind["objective"])
            unique.append(ind)
    return heapq.nsmallest(min(size, len(unique)), unique, key=lambda x: x["objective"])


def extract(response: str):
    """Return ([algorithm descriptions], [code blocks]) exactly as the reference `Evolution._extract`."""
    code = re.findall(r"```(?:python)?\n(.*?)```", response, re.DOTALL)
    if not code:
        start = re.search(r"^(?:import |from |def |class |@)", response, re.MULTILINE)
        if start:
            lines = response[start.start():].strip().splitlines()
            for trim in range(len(lines)):
                snippet = "\n".join(lines[:len(lines) - trim]).strip()
                if not snippet:
                    break
                try:
                    ast.parse(snippet)
                    code = [snippet]
                    break
                except SyntaxError:
                    continue
    code = [re.sub(r"^\s*\{[^}]*\}\s*\n+", "", c, flags=re.DOTALL).strip() for c in code]
    code = [c for c in code if c]
    if "```" in response:
        pre_code = response[:response.find("```")].strip()
    elif code:
        idx = response.find(code[0][:60])
        pre_code = response[:idx].strip() if idx > 0 else response.strip()
    else:
        pre_code = response.strip()
    algorithm = re.findall(r"\{([^{}]{8,})\}", pre_code)
    if not algorithm and pre_code:
        algorithm = [pre_code]
    return algorithm, code


# ── per-sample nodes ──────────────────────────────────────────────────────────

class SelectParents(Node):
    def prep(self, shared):
        return shared["operator"], shared["population"], shared["eoh"].n_parents

    def exec(self, prep_res):
        operator, population, n_parents = prep_res
        if operator == "i1":
            return None
        if operator in ("e1", "e2"):
            return parent_selection(population, n_parents)
        if operator in ("m1", "m2", "m3"):
            return parent_selection(population, 1)[0]
        raise ValueError(f"Unknown operator: {operator}")

    def post(self, shared, prep_res, parents):
        shared["parents"] = parents


class Generate(Node):
    def prep(self, shared):
        return shared["eoh"], shared["operator"], shared["parents"]

    def exec(self, prep_res):
        eoh, operator, parents = prep_res
        prompt = eoh.build_prompt(operator, parents)
        for _ in range(MAX_EXTRACT_ATTEMPTS):
            algorithm, code = extract(eoh.llm(prompt))
            if algorithm and code:
                return code[0], algorithm[0]
        return None

    def post(self, shared, prep_res, result):
        if result is None:
            shared["offspring"] = None
            return "failed"
        code, algorithm = result
        is_duplicate = any(ind["code"] == code for ind in shared["population"])
        if is_duplicate and shared["n_regenerations"] < MAX_DUPLICATE_REGENERATIONS:
            shared["n_regenerations"] += 1
            return "duplicate"
        shared["offspring"] = {"algorithm": algorithm, "code": code, "objective": None}


class Evaluate(Node):
    def prep(self, shared):
        return shared["eoh"].evaluator, shared["offspring"]["code"]

    def exec(self, prep_res):
        return evaluate_code(*prep_res)

    def post(self, shared, prep_res, evaluation):
        shared["evaluation"] = evaluation
        shared["offspring"]["objective"] = None if evaluation.failed else -round(evaluation.score, 5)


class Register(Node):
    def post(self, shared, prep_res, exec_res):
        eoh = shared["eoh"]
        offspring = shared["offspring"]
        with eoh.lock:
            eoh.recorder.record(shared["operator"], offspring and offspring["code"], shared.get("evaluation"),
                                parent_codes=_parent_codes(shared["parents"]),
                                objective=offspring and offspring["objective"])
            if offspring and offspring["objective"] is not None:
                eoh.batch_offspring.append(offspring)


def _parent_codes(parents):
    """i1 has no parents, e1/e2 a list, m1-m3 a single individual."""
    if parents is None:
        return []
    return [p["code"] for p in parents] if isinstance(parents, list) else [parents["code"]]


def build_sample_flow():
    select_parents, generate, evaluate, register = SelectParents(), Generate(), Evaluate(), Register()
    select_parents >> generate >> evaluate >> register
    generate - "duplicate" >> select_parents
    generate - "failed" >> register
    return Flow(start=select_parents)


# ── top-level nodes ───────────────────────────────────────────────────────────

class InitPopulation(Node):
    def prep(self, shared):
        return shared["eoh"]

    def exec(self, eoh):
        return eoh.run_batch(["i1"] * min(eoh.pop_size, eoh.budget), population=[])

    def post(self, shared, eoh, offspring):
        eoh.population = population_management(offspring, eoh.pop_size)
        if not eoh.population:
            raise RuntimeError("Initial population is empty: every i1 sample failed.")


class Evolve(Node):
    def prep(self, shared):
        return shared["eoh"]

    def exec(self, eoh):
        remaining = eoh.budget - min(eoh.pop_size, eoh.budget)
        for generation in range(eoh.n_generations):
            if remaining <= 0:
                return
            eoh.absorb_immigrants()
            operators = [op for _ in range(eoh.pop_size) for op in eoh.operators][:remaining]
            remaining -= len(operators)
            offspring = eoh.run_batch(operators, population=list(eoh.population))
            eoh.population = population_management(eoh.population + offspring, eoh.pop_size)
            if eoh.recorder.verbose:
                print(f"[EoH] generation {generation + 1}/{eoh.n_generations}: {len(offspring)}/{len(operators)} "
                      f"feasible, best objective={eoh.population[0]['objective']}", flush=True)


class EoH(IslandHooks):
    def __str__(self):
        return "EoH"

    def __init__(self, problem_description, timeout, llm, pop_size, n_generations, operators, n_parents,
                 num_samplers, seed):
        if not 2 <= n_parents <= pop_size:
            raise ValueError(f"n_parents must be in [2, pop_size={pop_size}], got {n_parents}")
        task, self.template = split_problem_description(problem_description)
        self.task = f"{task}\n{TIMEOUT_HINT.format(timeout=timeout)}"
        self.llm = llm
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.operators = list(operators)
        self.n_parents = n_parents
        self.num_samplers = num_samplers
        self.seed = seed
        self.sample_flow = build_sample_flow()

    def default_budget(self):
        """Attempts of a full paper run: N initial + n_generations * len(operators) * N."""
        return self.pop_size + self.n_generations * len(self.operators) * self.pop_size

    def run_batch(self, operators, population):
        """Generate, evaluate, and record one sample per operator, all against `population`; return the feasible."""
        self.batch_offspring = []
        pending = iter(operators)

        def make_shared():
            self.start_attempt()
            with self.lock:
                return {"eoh": self, "operator": next(pending), "population": population, "n_regenerations": 0}

        run_parallel(self.sample_flow, len(operators), self.num_samplers, make_shared)
        return self.batch_offspring

    # ── prompts (reference: Evolution._build_prompt) ──

    def _func_spec(self):
        return ("implement the following Python function:\n"
                f"```python\n{self.template}\n```\n"
                "Do not give additional explanations.")

    @staticmethod
    def _parent_block(parents):
        return "\n".join(f"No.{i + 1} algorithm and the corresponding code are:\n{p['algorithm']}\n{p['code']}"
                         for i, p in enumerate(parents))

    def build_prompt(self, operator, parents):
        spec = self._func_spec()
        if operator == "i1":
            return (f"{self.task}\n"
                    "First, describe your new algorithm and main steps in one sentence. "
                    f"The description must be inside a brace. Next, {spec}")
        if operator == "e1":
            return (f"{self.task}\n"
                    f"I have {len(parents)} existing algorithms with their codes as follows:\n"
                    f"{self._parent_block(parents)}\n"
                    "Please help me create a new algorithm that has a totally different form from the given ones.\n"
                    "First, describe your new algorithm and main steps in one sentence. "
                    f"The description must be inside a brace. Next, {spec}")
        if operator == "e2":
            return (f"{self.task}\n"
                    f"I have {len(parents)} existing algorithms with their codes as follows:\n"
                    f"{self._parent_block(parents)}\n"
                    "Please help me create a new algorithm that has a totally different form from the given ones "
                    "but can be motivated from them.\n"
                    "Firstly, identify the common backbone idea in the provided algorithms. "
                    "Secondly, based on the backbone idea describe your new algorithm in one sentence. "
                    f"The description must be inside a brace. Thirdly, {spec}")
        if operator == "m1":
            return (f"{self.task}\n"
                    "I have one algorithm with its code as follows.\n"
                    f"Algorithm description: {parents['algorithm']}\nCode:\n{parents['code']}\n"
                    "Please assist me in creating a new algorithm that has a different form but can be a "
                    "modified version of the algorithm provided.\n"
                    "First, describe your new algorithm and main steps in one sentence. "
                    f"The description must be inside a brace. Next, {spec}")
        if operator == "m2":
            return (f"{self.task}\n"
                    "I have one algorithm with its code as follows.\n"
                    f"Algorithm description: {parents['algorithm']}\nCode:\n{parents['code']}\n"
                    "Please identify the main algorithm parameters and assist me in creating a new algorithm "
                    "that has different parameter settings.\n"
                    "First, describe your new algorithm and main steps in one sentence. "
                    f"The description must be inside a brace. Next, {spec}")
        if operator == "m3":
            return ("First, identify the main components in the code below. "
                    "Next, analyze whether any can be overfit to in-distribution instances. "
                    "Then, simplify the components to enhance generalization to out-of-distribution instances. "
                    "Finally, provide the revised code keeping the function name, inputs, and outputs unchanged.\n"
                    f"{parents['code']}\nDo not give additional explanations.")
        raise ValueError(f"Unknown operator: {operator}")

    def setup(self, evaluator, budget, recorder):
        self.evaluator = evaluator
        self.budget = self.default_budget() if budget is None else budget
        self.recorder = recorder
        self.lock = threading.Lock()
        self.population = []

    def build_flow(self):
        """Return (start node, shared dict) of the top-level flow."""
        init, evolve = InitPopulation(), Evolve()
        init >> evolve
        return init, {"eoh": self}

    def summary_extra(self):
        return {"population": [ind["objective"] for ind in self.population]}

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        random.seed(self.seed)
        self.setup(evaluator, budget, RunRecorder(str(self), out_dir, verbose))
        return run_method_flow(*self.build_flow(), self.recorder, self.llm, self.summary_extra)
