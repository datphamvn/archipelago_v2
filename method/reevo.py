"""ReEvo (Reflective Evolution) as a PocketFlow workflow.

Derived from: agents/reevo.py (CO-Bench wrapper).
Reference:    paper arXiv:2402.01145 (Sec. 4, Table 2) and submodules/reevo/{reevo.py,utils/utils.py,prompts/common/,
              cfg/config.yaml}.

Paper settings (Table 2 and cfg/config.yaml): population size 10, initial population 30, mutation rate 0.5,
100 evaluations (max_fe), LLM temperature 1 for generator and reflector, +0.3 for the initial population.

Kept from the reference `ReEvo`:
- Init: evaluate the seed heuristic, then sample `init_pop_size` heuristics from one prompt (task + seed) at
  temperature + 0.3; they form the population. The elitist is the all-time best (lowest objective).
- Each generation, in the reference order: random selection of `pop_size` parent pairs with different objectives
  from the successfully executed individuals (plus the elitist); one short-term reflection per pair (worse vs better
  code); one crossover per pair from its reflection; the crossed offspring replace the population; one long-term
  reflection from the prior one and the new short-term ones; `int(pop_size * mutation_rate)` mutations of the
  elitist from the long-term reflection, appended to the population. Every generated heuristic is evaluated.
- Generations start while fewer than `max_fe` evaluations were made (seed included), so a full run
  (budget: null) is 1 + 30 + 5 * 15 = 106 evaluations. A run stops with an error when every individual of the
  population is invalid or no parent pair can be selected, like the reference.
- The reference prompts (prompts/common/*.txt) and system prompts for the generator and the reflector.

Changes for CO-Bench:
- objective = -dev_score; a program that fails on every dev instance is invalid (objective inf).
- The seed heuristic is the task's solve template; a seed that fails does not stop the run (CO-Bench templates are
  placeholders, the reference requires a valid seed).
- Heuristics are whole `solve(**kwargs)` programs, so prompts show the code whole: no `filter_code`, no versioned
  `_v1`/`_v2` signatures. The function description is the solve template plus the CO-Bench timeout hint. No external
  knowledge (the long-term reflection starts empty).
- Code extraction takes the first ```python block like the reference; the reference's fallback (lines from `def` to
  the first `return`) truncates whole programs, so it is dropped. `import numpy as np` is added only when missing,
  `import torch` never (not installed).
- A response without code is resampled (up to 3 LLM calls) before the attempt counts as failed; the reference marks
  it invalid at once.
- Budget counts attempts, like upstream step() calls: the seed, every evaluated heuristic, and every failed
  generation cost one unit. A budget that ends mid-generation truncates the current batch.
- Workflow:   InitPopulation >> Select >> Crossover >> LongTermReflection >> Mutate,  Mutate -"next"-> Select
  Per crossover: ShortTermReflection >> Generate >> Evaluate >> Register
  Per sample:    Generate >> Evaluate >> Register,  Generate -"failed"-> Register
  The samples of one batch (the initial population, a generation's crossovers, or its mutations) are independent and
  read the same population, elitist, and reflection, so they run `num_workers` at a time without changing the
  algorithm. The batches stay sequential, as in the reference.
"""
import random
import re

import numpy as np
from pocketflow import Flow, Node

from method.core.workflow import (TIMEOUT_HINT, Budget, MethodResult, RunRecorder, evaluate_code, parallel_map,
                                  run_method_flow, split_problem_description)

MAX_GENERATION_ATTEMPTS = 3
FUNC_NAME = "solve"

SYSTEM_GENERATOR = (
    "You are an expert in the domain of optimization heuristics. Your task is to design heuristics that can "
    "effectively solve optimization problems.\n"
    "Your response outputs Python code and nothing else. Format your code as a Python code string: "
    "\"```python ... ```\".")
SYSTEM_REFLECTOR = ("You are an expert in the domain of optimization heuristics. Your task is to give hints to design "
                    "better heuristics.")
OUTPUT_CODE = "Output code only and enclose your code with Python code block: ```python ... ```."


def extract_code(content):
    """First ```python block (reference `utils.extract_code_from_generator`), or None."""
    match = re.search(r"```python(.*?)```", content, re.DOTALL)
    return (match.group(1).strip() or None) if match else None


def extract_code_from_generator(content):
    code = extract_code(content)
    if code is None:
        return None
    if "np" in code and "import numpy as np" not in code:
        code = "import numpy as np\n" + code
    return code


class Prompts:
    """prompts/common/*.txt with the CO-Bench problem as `problem_desc` and the solve template as `func_desc`."""

    def __init__(self, problem_description, timeout):
        task, template = split_problem_description(problem_description)
        self.problem_desc = f"the following problem:\n{task}"
        self.func_desc = (f"The {FUNC_NAME} function receives one problem instance as keyword arguments and returns its "
                          f"solution, as specified in this template:\n```python\n{template}\n```\n"
                          f"{TIMEOUT_HINT.format(timeout=timeout)}")
        self.seed_func = template
        self.user_generator = f"Write a {FUNC_NAME} function for {self.problem_desc}\n{self.func_desc}"

    def init(self, long_term_reflection):
        seed = (f"{self.seed_func}\n\nRefer to the format of a trivial design above. Be very creative and give "
                f"`{FUNC_NAME}`. {OUTPUT_CODE}")
        return f"{self.user_generator}\n{seed}\n{long_term_reflection}"

    def short_term_reflection(self, worse_code, better_code):
        return (f"Below are two {FUNC_NAME} functions for {self.problem_desc}\n{self.func_desc}\n\n"
                "You are provided with two code versions below, where the second version performs better than the "
                "first one.\n\n"
                f"[Worse code]\n{worse_code}\n\n[Better code]\n{better_code}\n\n"
                "You respond with some hints for designing better heuristics, based on the two code versions and "
                "using less than 20 words.")

    def long_term_reflection(self, prior_reflection, new_reflections):
        new_reflection = "\n".join(new_reflections)
        return (f"Below is your prior long-term reflection on designing heuristics for {self.problem_desc}\n"
                f"{prior_reflection}\n\nBelow are some newly gained insights.\n{new_reflection}\n\n"
                "Write constructive hints for designing better heuristics, based on prior reflections and new "
                "insights and using less than 50 words.")

    def crossover(self, reflection, worse_code, better_code):
        return (f"{self.user_generator}\n\n[Worse code]\n{worse_code}\n\n[Better code]\n{better_code}\n\n"
                f"[Reflection]\n{reflection}\n\n[Improved code]\n"
                f"Please write an improved function `{FUNC_NAME}`, according to the reflection. {OUTPUT_CODE}")

    def mutation(self, reflection, elitist_code):
        return (f"{self.user_generator}\n\n[Prior reflection]\n{reflection}\n\n[Code]\n{elitist_code}\n\n"
                f"[Improved code]\n"
                f"Please write a mutated function `{FUNC_NAME}`, according to the reflection. {OUTPUT_CODE}")


def random_select(population, pop_size):
    """Reference `ReEvo.random_select`: 2 * pop_size parents in pairs with different objectives, or None."""
    population = [ind for ind in population if ind["exec_success"]]
    if len(population) < 2:
        return None
    selected = []
    trial = 0
    while len(selected) < 2 * pop_size:
        trial += 1
        i, j = np.random.choice(len(population), size=2, replace=False)
        if population[i]["obj"] != population[j]["obj"]:
            selected.extend([population[i], population[j]])
        if trial > 1000:
            return None
    return selected


# ── per-offspring nodes ───────────────────────────────────────────────────────

class ShortTermReflection(Node):
    def prep(self, shared):
        return shared["reevo"], shared["pair"]

    def exec(self, prep_res):
        reevo, (worse, better) = prep_res
        return reevo.llm(reevo.prompts.short_term_reflection(worse["code"], better["code"]),
                         system_prompt=SYSTEM_REFLECTOR)

    def post(self, shared, prep_res, reflection):
        reevo, (worse, better) = prep_res
        shared["reflection"] = reflection
        shared["prompt"] = reevo.prompts.crossover(reflection, worse["code"], better["code"])


class Generate(Node):
    def prep(self, shared):
        return shared["reevo"].llm, shared["prompt"], shared.get("temperature")

    def exec(self, prep_res):
        llm, prompt, temperature = prep_res
        for _ in range(MAX_GENERATION_ATTEMPTS):
            code = extract_code_from_generator(llm(prompt, temperature=temperature, system_prompt=SYSTEM_GENERATOR))
            if code is not None:
                return code
        return None

    def post(self, shared, prep_res, code):
        shared["code"] = code
        if code is None:
            return "failed"


class Evaluate(Node):
    def prep(self, shared):
        return shared["reevo"].evaluator, shared["code"]

    def exec(self, prep_res):
        return evaluate_code(*prep_res)

    def post(self, shared, prep_res, evaluation):
        shared["evaluation"] = evaluation


class Register(Node):
    def post(self, shared, prep_res, exec_res):
        shared["individual"] = shared["reevo"].register(shared["operator"], shared["code"], shared.get("evaluation"),
                                                        reflection=shared.get("reflection"),
                                                        parent_codes=shared.get("parent_codes", ()))


def build_offspring_flow(reflect):
    generate, evaluate, register = Generate(), Evaluate(), Register()
    generate >> evaluate >> register
    generate - "failed" >> register
    if not reflect:
        return Flow(start=generate)
    reflection = ShortTermReflection()
    reflection >> generate
    return Flow(start=reflection)


# ── top-level nodes (one reference `evolve` iteration: Select >> Crossover >> LongTermReflection >> Mutate) ──

class InitPopulation(Node):
    def prep(self, shared):
        return shared["reevo"]

    def exec(self, reevo):
        reevo.budget.claim()
        code = reevo.prompts.seed_func
        seed = reevo.register("seed", code, evaluate_code(reevo.evaluator, code))
        prompt = reevo.prompts.init(reevo.long_term_reflection)
        temperature = reevo.llm.temperature + reevo.init_temperature_offset
        n = reevo.budget.claim_up_to(reevo.init_pop_size)
        return seed, reevo.run_batch([{"operator": "init", "prompt": prompt, "temperature": temperature}] * n)

    def post(self, shared, reevo, result):
        seed, population = result
        reevo.update_elitist([seed])
        reevo.population = population
        reevo.update_elitist(population)
        if reevo.budget.remaining == 0:
            return "done"


class Select(Node):
    def prep(self, shared):
        return shared["reevo"]

    def exec(self, reevo):
        if all(not ind["exec_success"] for ind in reevo.population):
            raise RuntimeError("All individuals of the ReEvo population are invalid.")
        candidates = reevo.population if reevo.elitist in reevo.population else [reevo.elitist] + reevo.population
        selected = random_select(candidates, reevo.pop_size)
        if selected is None:
            raise RuntimeError("ReEvo selection failed: fewer than two valid individuals with different objectives.")
        pairs = []
        for parent_1, parent_2 in zip(selected[::2], selected[1::2]):
            better, worse = (parent_1, parent_2) if parent_1["obj"] < parent_2["obj"] else (parent_2, parent_1)
            pairs.append((worse, better))
        return pairs

    def post(self, shared, reevo, pairs):
        shared["pairs"] = pairs


class Crossover(Node):
    def prep(self, shared):
        return shared["reevo"], shared["pairs"]

    def exec(self, prep_res):
        reevo, pairs = prep_res
        jobs = [{"operator": "crossover", "pair": (worse, better), "parent_codes": [worse["code"], better["code"]]}
                for worse, better in pairs]
        return reevo.run_batch(jobs[:reevo.budget.claim_up_to(len(jobs))])

    def post(self, shared, prep_res, offspring):
        reevo = prep_res[0]
        reevo.population = offspring
        reevo.update_elitist(offspring)
        shared["short_term_reflections"] = [ind["reflection"] for ind in offspring]
        if reevo.budget.remaining == 0:
            return "done"


class LongTermReflection(Node):
    def prep(self, shared):
        return shared["reevo"], shared["short_term_reflections"]

    def exec(self, prep_res):
        reevo, short_term_reflections = prep_res
        return reevo.llm(reevo.prompts.long_term_reflection(reevo.long_term_reflection, short_term_reflections),
                         system_prompt=SYSTEM_REFLECTOR)

    def post(self, shared, prep_res, reflection):
        prep_res[0].long_term_reflection = reflection


class Mutate(Node):
    def prep(self, shared):
        return shared["reevo"]

    def exec(self, reevo):
        prompt = reevo.prompts.mutation(reevo.long_term_reflection, reevo.elitist["code"])
        n = reevo.budget.claim_up_to(reevo.n_mutations)
        job = {"operator": "mutation", "prompt": prompt, "parent_codes": [reevo.elitist["code"]]}
        return reevo.run_batch([job] * n)

    def post(self, shared, reevo, offspring):
        reevo.population = reevo.population + offspring
        reevo.update_elitist(offspring)
        reevo.generation += 1
        if reevo.recorder.verbose:
            print(f"[ReEvo] generation {reevo.generation}: elitist objective={reevo.elitist['obj']}", flush=True)
        return "done" if reevo.budget.remaining == 0 else "next"


class ReEvo:
    def __str__(self):
        return "ReEvo"

    def __init__(self, problem_description, timeout, llm, pop_size, init_pop_size, mutation_rate, max_fe,
                 init_temperature_offset, num_workers, seed):
        if pop_size < 1 or init_pop_size < 1:
            raise ValueError(f"pop_size and init_pop_size must be >= 1, got {pop_size} and {init_pop_size}")
        if not 0 <= mutation_rate <= 1:
            raise ValueError(f"mutation_rate must be in [0, 1], got {mutation_rate}")
        self.prompts = Prompts(problem_description, timeout)
        self.llm = llm
        self.pop_size = pop_size
        self.init_pop_size = init_pop_size
        self.n_mutations = int(pop_size * mutation_rate)
        self.max_fe = max_fe
        self.init_temperature_offset = init_temperature_offset
        self.num_workers = num_workers
        self.seed = seed
        self.crossover_flow = build_offspring_flow(reflect=True)
        self.sample_flow = build_offspring_flow(reflect=False)

    def default_budget(self):
        """Evaluations of a full reference run: seed + init, then whole generations while fewer than max_fe."""
        n = 1 + self.init_pop_size
        while n < self.max_fe:
            n += self.pop_size + self.n_mutations
        return n

    def run_batch(self, jobs):
        """Generate, evaluate, and register one offspring per job, `num_workers` at a time; keep the job order."""
        def run_one(job):
            shared = {"reevo": self, **job}
            (self.crossover_flow if job["operator"] == "crossover" else self.sample_flow).run(shared)
            return shared["individual"]

        return parallel_map(run_one, jobs, self.num_workers)

    def register(self, operator, code, evaluation, reflection=None, parent_codes=()):
        exec_success = evaluation is not None and not evaluation.failed
        individual = {"operator": operator, "code": code, "exec_success": exec_success,
                      "obj": -evaluation.score if exec_success else float("inf"), "reflection": reflection}
        self.recorder.record(operator, code, evaluation, parent_codes=parent_codes,
                             objective=individual["obj"] if exec_success else None, reflection=reflection)
        return individual

    def update_elitist(self, population):
        if not population:
            return
        best = min(population, key=lambda ind: ind["obj"])
        if self.elitist is None or best["obj"] < self.elitist["obj"]:
            self.elitist = best

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        budget = self.default_budget() if budget is None else budget
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.evaluator = evaluator
        self.budget = Budget(budget)
        self.recorder = RunRecorder(str(self), out_dir, verbose)
        self.population = []
        self.elitist = None
        self.long_term_reflection = ""
        self.generation = 0

        init, select, crossover, long_term, mutate = (InitPopulation(), Select(), Crossover(), LongTermReflection(),
                                                      Mutate())
        init >> select >> crossover >> long_term >> mutate
        mutate - "next" >> select
        return run_method_flow(init, {"reevo": self}, self.recorder, self.llm, lambda: {
            "elitist_objective": self.elitist["obj"] if self.elitist and self.elitist["exec_success"] else None,
            "population": [ind["obj"] if ind["exec_success"] else None for ind in self.population],
            "long_term_reflection": self.long_term_reflection,
        })
