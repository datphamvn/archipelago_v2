"""HSEvo (Harmony Search + Evolution with flash reflection) as a PocketFlow workflow.

Derived from: method/reevo.py (HSEvo extends ReEvo's GA loop; there is no upstream CO-Bench wrapper).
Reference:    Dat, Doan & Binh, AAAI-25 (39(25):26931-26938) and submodules/HSEvo/{hsevo.py,utils/utils.py,
              prompts/common/,cfg/config.yaml}.

Reference settings (cfg/config.yaml): population size 10, initial population 30, mutation rate 0.5, 450 evaluations
(max_fe), LLM temperature 1 (+0.3 for the initial population); harmony search with harmony memory size 5,
HMCR 0.7, PAR 0.5, bandwidth 0.2, 5 iterations.

Kept from the reference `HSEvo`:
- Init: evaluate the seed heuristic, then sample `init_pop_size` heuristics at temperature + 0.3, the i-th one with
  the i-th scientist persona (of 10) in the system and user prompts.
- Each generation, in the reference order: random selection of `pop_size` parent pairs with different objectives
  (ReEvo's, plus the elitist); one flash reflection over the selected list ranked best to worst (split into
  **Analysis:** and **Experience:**); one comprehensive reflection from the current experience and the effective /
  ineffective experiences of earlier generations; one crossover per pair (better and worse code, analysis,
  comprehensive memory), which replace the population; `int(pop_size * mutation_rate)` mutations of the elitist from
  the comprehensive memory, appended. The experience is filed as effective if the elitist changed during
  crossover + mutation, else as ineffective.
- Harmony search, up to 3 tries per generation: the best individual not yet tried is rewritten by the LLM with its
  hard-coded values as default parameters plus `parameter_ranges`; `hm_size` uniform samples form the harmony
  memory; then `max_iter` improvisations (memory consideration with HMCR, pitch adjustment with PAR * bandwidth *
  range, else uniform), each replacing the worst harmony when better. The best harmony joins the population.
  A try fails when the response does not parse, the first parameter has no placeholder, or every initial harmony
  is invalid.
- Generations start while fewer than `max_fe` evaluations were made (seed included). The run ends early, keeping the
  best program, when the whole population is invalid or no parent pair can be selected.
- The reference prompts (prompts/common/*.txt), personas, and system prompts.

Changes for CO-Bench:
- objective = -dev_score; a program that fails on every dev instance is invalid (objective inf).
- The seed heuristic is the task's solve template; a seed that fails does not stop the run.
- Heuristics are whole `solve(**kwargs)` programs: prompts show the code whole (no `filter_code`, no `_v1`/`_v2`
  signatures), the function description is the solve template plus the CO-Bench timeout hint, and harmony search
  parameterizes the signature of `solve` (the reference takes the first `def`, which may be a helper).
- Code extraction is ReEvo's (method/reevo.py). The reference's global imports are added only when missing and
  without `import torch` (not installed). A response without code is resampled (up to 3 LLM calls).
- The harmony search prompt adds one line asking for the complete program in the first block: on whole programs the
  LLM otherwise answers with `parameter_ranges` alone (6 of 7 responses on Crew scheduling).
- `parameter_ranges` is read with `ast.literal_eval` instead of `exec`, and must map names to two finite numbers.
- A parameter whose default in the rewritten `solve` signature is an int literal gets rounded int values (counts,
  seeds, and indices of whole programs crash on floats); the others get floats, as in the reference.
- The harmony search candidate is the best valid untried individual (the reference indexes the population with the
  index into the untried list).
- Budget counts attempts, like upstream step() calls: the seed, every evaluated heuristic (harmonies included), every
  failed generation, and every failed harmony-search parse cost one unit. The reference refunds the evaluations of a
  try whose initial harmonies are all invalid; here they count. A budget that ends mid-generation truncates the
  current batch or harmony search. budget: null runs the reference stopping rule (generations while < max_fe).
- Workflow:   InitPopulation >> Select >> FlashReflection >> ComprehensiveReflection >> Crossover >> Mutate
                >> HarmonySearch,  HarmonySearch -"next"-> Select
  Per sample:     Generate >> Evaluate >> Register,  Generate -"failed"-> Register
  Harmony search: PickCandidate >> ExtractParameters >> InitHarmonyMemory >> Improvise >> FinishHarmonySearch,
                  Improvise -"improvise"-> Improvise,  ExtractParameters / InitHarmonyMemory -"retry"-> PickCandidate
  The samples of one batch (the initial population, a generation's crossovers, its mutations, the initial harmony
  memory) are independent and read the same state, so they run `num_workers` at a time without changing the
  algorithm. Improvisations depend on the updated memory and stay sequential, as do the batches.
"""
import ast
import math
import random
import re

import numpy as np
from pocketflow import Flow, Node

from method.core.workflow import (TIMEOUT_HINT, Budget, MethodResult, RunRecorder, evaluate_code, parallel_map,
                                  run_method_flow, split_problem_description)
from method.reevo import extract_code, random_select

MAX_GENERATION_ATTEMPTS = 3
MAX_HS_TRIES = 3
FUNC_NAME = "solve"
GLOBAL_IMPORTS = ["import numpy as np", "import random", "import math", "import scipy"]

SCIENTISTS = [
    "You are an expert in the domain of optimization heuristics.",
    "You are Albert Einstein, relativity theory developer.",
    "You are Isaac Newton, the father of physics.",
    "You are Marie Curie, pioneer in radioactivity.",
    "You are Nikola Tesla, master of electricity.",
    "You are Galileo Galilei, champion of heliocentrism.",
    "You are Stephen Hawking, black hole theorist.",
    "You are Richard Feynman, quantum mechanics genius.",
    "You are Rosalind Franklin, DNA structure revealer.",
    "You are Ada Lovelace, computer programming pioneer.",
]
SYSTEM_REFLECTOR = ("You are an expert in the domain of optimization heuristics. Your task is to provide useful advice "
                    "based on analysis to design better heuristics.")
SYSTEM_HARMONY_SEARCH = ("You are an expert in code review. Your task extract all threshold, weight or hardcode variable "
                         "of the function make it become default parameters.")
OUTPUT_CODE = "Output code only and enclose your code with Python code block: ```python ... ```."


def system_generator(persona):
    return (f"{persona} Your task is to design heuristics that can effectively solve optimization problems.\n"
            "Your response outputs Python code and nothing else. Format your code as a Python code string: "
            "\"```python ... ```\".")


def add_global_imports(code):
    lines = code.splitlines()
    missing = [imp for imp in GLOBAL_IMPORTS if imp not in lines]
    return "\n".join(missing + [code]) if missing else code


def extract_code_from_generator(content):
    code = extract_code(content)
    return None if code is None else add_global_imports(code)


def ordinal(n):
    return f"{n}{'th' if 11 <= n <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def parse_flash_reflection(response):
    """Split a flash reflection into (analysis, experience) at the reference's markers."""
    analysis, _, experience = response.partition("**Experience:**")
    return analysis.split("**Analysis:**")[-1].strip(), experience.strip()


def _parameter_ranges(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "parameter_ranges"
                                                 for t in node.targets)):
            try:
                ranges = ast.literal_eval(node.value)
            except (ValueError, SyntaxError, TypeError):
                return None
            if not isinstance(ranges, dict) or not ranges:
                return None
            for name, bounds in ranges.items():
                if (not isinstance(name, str) or not name.isidentifier() or not isinstance(bounds, (tuple, list))
                        or len(bounds) != 2 or not all(isinstance(b, (int, float)) and not isinstance(b, bool)
                                                       and math.isfinite(b) for b in bounds)):
                    return None
            return {name: (float(lo), float(hi)) for name, (lo, hi) in ranges.items()}
    return None


def _is_int_literal(text):
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError, TypeError):
        return False
    return isinstance(value, int) and not isinstance(value, bool)


def extract_to_hs(response):
    """Reference `utils.extract_to_hs` for `solve`: (parameter_ranges, code with `{name}` defaults, names whose
    default is an int literal), or (None, None, None)."""
    failed = None, None, None
    blocks = response.split("```python\n")[1:]
    if len(blocks) < 2:
        return failed
    ranges = _parameter_ranges(blocks[1].split("```")[0].strip())
    if ranges is None:
        return failed
    block = blocks[0].split("```")[0].strip()
    start = block.find(f"def {FUNC_NAME}(")
    if start == -1:
        return failed
    depth, end = 0, None
    for i in range(start, len(block)):
        if block[i] == "(":
            depth += 1
        elif block[i] == ")":
            depth -= 1
        elif block[i] == ":" and depth == 0:
            end = i
            break
    if end is None:
        return failed
    signature = re.sub(r"(\w+\s*:\s*\w+\s*=\s*[\d.e-]+)(\.[a-zA-Z]+)", r"\1", block[start:end + 1])
    int_names = set()
    for name in ranges:
        default = re.search(rf"\b{name}\b[^=]*=([^,)]+)", signature, flags=re.DOTALL)
        if default and _is_int_literal(default.group(1)):
            int_names.add(name)
        signature = re.sub(rf"(\b{name}\b[^=]*=)[^,)]+", r"\1 {" + name + "}", signature, flags=re.DOTALL)
    block = block[:start] + signature + block[end + 1:]
    if "{" + next(iter(ranges)) + "}" not in block:
        return failed
    return ranges, block, int_names


class Prompts:
    """prompts/common/*.txt with the CO-Bench problem as `problem_desc` and the solve template as `func_desc`."""

    def __init__(self, problem_description, timeout):
        task, template = split_problem_description(problem_description)
        self.problem_desc = f"the following problem:\n{task}"
        self.func_desc = (f"The {FUNC_NAME} function receives one problem instance as keyword arguments and returns its "
                          f"solution, as specified in this template:\n```python\n{template}\n```\n"
                          f"{TIMEOUT_HINT.format(timeout=timeout)}")
        self.seed_func = template

    def user_generator(self, persona):
        return f"{persona} Your task is to write a {FUNC_NAME} function for {self.problem_desc}\n{self.func_desc}\n"

    def init(self, persona):
        seed = (f"{self.seed_func}\n\nRefer to the format of a trivial design above. Be very creative and give "
                f"`{FUNC_NAME}`. {OUTPUT_CODE}")
        return f"{self.user_generator(persona)}\n{seed}\n"

    @staticmethod
    def flash_reflection(ranked_codes):
        methods = "\n".join(f"[Heuristics {ordinal(i + 1)}]\n{code}\n" for i, code in enumerate(ranked_codes))
        return ("### List heuristics\nBelow is a list of design heuristics ranked from best to worst.\n"
                f"{methods}\n\n"
                "### Guide\n"
                "- Keep in mind, list of design heuristics ranked from best to worst. Meaning the first function in "
                "the list is the best and the last function in the list is the worst.\n"
                "- The response in Markdown style and nothing else has the following structure:\n"
                "\"**Analysis:**\n**Experience:**\"\n"
                "In there:\n"
                "+ Meticulously analyze comments, docstrings and source code of several pairs (Better code - Worse "
                "code) in List heuristics to fill values for **Analysis:**.\n"
                "Example: \"Comparing (best) vs (worst), we see ...;  (second best) vs (second worst) ...; Comparing "
                "(1st) vs (2nd), we see ...; (3rd) vs (4th) ...; Comparing (second worst) vs (worst), we see ...; "
                "Overall:\"\n\n"
                "+ Self-reflect to extract useful experience for design better heuristics and fill to "
                "**Experience:** (<60 words).\n\n"
                "I'm going to tip $999K for a better heuristics! Let's think step by step.")

    @staticmethod
    def comprehensive_reflection(current, good, bad):
        good = "\n\n".join(good) if good else "None"
        bad = "\n\n".join(bad) if bad else "None"
        return ("Your task is to redefine 'Current self-reflection' paying attention to avoid all things in "
                "'Ineffective self-reflection' in order to come up with ideas to design better heuristics.\n\n"
                f"### Current self-reflection\n{current}\n{good}\n\n"
                f"### Ineffective self-reflection\n{bad}\n\n"
                "Response (<100 words) should have 4 bullet points: Keywords, Advice, Avoid, Explanation.\n"
                "I'm going to tip $999K for a better heuristics! Let's think step by step.")

    def crossover(self, better_code, worse_code, analysis, experience):
        return (f"{self.user_generator(SCIENTISTS[0])}\n"
                f"### Better code\n{better_code}\n\n### Worse code\n{worse_code}\n\n"
                f"### Analyze & experience\n- {analysis}\n- {experience}\n\n"
                f"Your task is to write an improved function `{FUNC_NAME}` by COMBINING elements of two above "
                "heuristics base Analyze & experience.\n"
                "Output the code within a Python code block: ```python ... ```, has comment and docstring (<50 words) "
                "to description key idea of heuristics design.\n\n"
                "I'm going to tip $999K for a better heuristics! Let's think step by step.")

    def mutation(self, elitist_code, reflection):
        return (f"{self.user_generator(SCIENTISTS[0])}\n"
                f"Current heuristics:\n{elitist_code}\n\n"
                f"Now, think outside the box write a mutated function `{FUNC_NAME}` better than current version.\n"
                f"You can use some hints below:\n- {reflection}\n\n"
                f"{OUTPUT_CODE}\n"
                "I'm going to tip $999K for a better solution!")

    @staticmethod
    def harmony_search(code):
        return (f"[code]\n{code}\n\n"
                "Now extract all threshold, weight or hardcode variable of the function make it become default "
                "parameters and give me a 'parameter_ranges' dictionary representation. Key of dict is name of "
                "variable. Value of key is a tuple in Python MUST include 2 float elements, first element is begin "
                "value, second element is end value corresponding with parameter.\n\n"
                "- Output code only and enclose your code with Python code block: ```python ... ```.\n"
                "- Output 'parameter_ranges' dictionary only and enclose your code with other Python code block: "
                "```python ... ```.\n"
                f"- The first code block must be the complete program, with `{FUNC_NAME}` taking the extracted "
                "variables as default parameters; do not omit any part of it.")


# ── per-sample nodes (init, crossover, mutation) ──────────────────────────────

class Generate(Node):
    def prep(self, shared):
        return shared["hsevo"].llm, shared["system"], shared["prompt"], shared.get("temperature")

    def exec(self, prep_res):
        llm, system, prompt, temperature = prep_res
        for _ in range(MAX_GENERATION_ATTEMPTS):
            code = extract_code_from_generator(llm(prompt, temperature=temperature, system_prompt=system))
            if code is not None:
                return code
        return None

    def post(self, shared, prep_res, code):
        shared["code"] = code
        if code is None:
            return "failed"


class Evaluate(Node):
    def prep(self, shared):
        return shared["hsevo"].evaluator, shared["code"]

    def exec(self, prep_res):
        return evaluate_code(*prep_res)

    def post(self, shared, prep_res, evaluation):
        shared["evaluation"] = evaluation


class Register(Node):
    def post(self, shared, prep_res, exec_res):
        shared["individual"] = shared["hsevo"].register(shared["operator"], shared["code"], shared.get("evaluation"),
                                                        parent_codes=shared.get("parent_codes", ()))


def build_sample_flow():
    generate, evaluate, register = Generate(), Evaluate(), Register()
    generate >> evaluate >> register
    generate - "failed" >> register
    return Flow(start=generate)


# ── harmony search nodes (reference: HSEvo.harmony_search) ────────────────────

def _failed_try(shared):
    shared["tries_left"] -= 1
    return "retry" if shared["tries_left"] > 0 and shared["hsevo"].budget.remaining > 0 else "failed"


class PickCandidate(Node):
    def prep(self, shared):
        return shared["hsevo"]

    def exec(self, hsevo):
        candidates = [ind for ind in hsevo.population if ind["exec_success"] and not ind["try_hs"]]
        return min(candidates, key=lambda ind: ind["obj"]) if candidates else None

    def post(self, shared, hsevo, candidate):
        if candidate is None:
            return "skip"
        candidate["try_hs"] = True
        shared["candidate"] = candidate


class ExtractParameters(Node):
    def prep(self, shared):
        return shared["hsevo"], shared["candidate"]

    def exec(self, prep_res):
        hsevo, candidate = prep_res
        response = hsevo.llm(Prompts.harmony_search(candidate["code"]), system_prompt=SYSTEM_HARMONY_SEARCH)
        return extract_to_hs(response)

    def post(self, shared, prep_res, result):
        hsevo = prep_res[0]
        ranges, block, int_names = result
        if ranges is None:
            hsevo.budget.claim()
            hsevo.recorder.record("hs", None, None, parent_codes=[shared["candidate"]["code"]],
                                  reason="no parameter_ranges")
            return _failed_try(shared)
        shared["ranges"], shared["block"], shared["int_names"] = ranges, block, int_names
        shared["bounds"] = list(ranges.values())


class InitHarmonyMemory(Node):
    def prep(self, shared):
        return shared["hsevo"], shared

    def exec(self, prep_res):
        hsevo, shared = prep_res
        bounds = shared["bounds"]
        n = hsevo.budget.claim_up_to(hsevo.hm_size)
        memory = np.zeros((n, len(bounds)))
        for i, (lower, upper) in enumerate(bounds):
            memory[:, i] = np.random.uniform(lower, upper, n)
        return memory, hsevo.evaluate_harmonies(shared, memory)

    def post(self, shared, prep_res, result):
        shared["memory"], shared["population_hs"] = result
        shared["iteration"] = 0
        if not any(ind["exec_success"] for ind in shared["population_hs"]):
            return _failed_try(shared)


class Improvise(Node):
    def prep(self, shared):
        return shared["hsevo"], shared

    def exec(self, prep_res):
        hsevo, shared = prep_res
        if shared["iteration"] >= hsevo.max_iter or not hsevo.budget.claim():
            return None
        memory, bounds = shared["memory"], shared["bounds"]
        harmony = np.zeros(memory.shape[1])
        for i in range(memory.shape[1]):
            if np.random.rand() < hsevo.hmcr:
                harmony[i] = memory[np.random.randint(0, memory.shape[0]), i]
                if np.random.rand() < hsevo.par:
                    harmony[i] += np.random.uniform(-1, 1) * (bounds[i][1] - bounds[i][0]) * hsevo.bandwidth
            else:
                harmony[i] = np.random.uniform(bounds[i][0], bounds[i][1])
        return harmony, hsevo.evaluate_harmonies(shared, [harmony])[0]

    def post(self, shared, prep_res, result):
        hsevo = prep_res[0]
        if result is None:
            return None
        harmony, individual = result
        shared["iteration"] += 1
        population_hs = shared["population_hs"]
        worst = int(np.argmax([ind["obj"] for ind in population_hs]))
        if individual["obj"] < population_hs[worst]["obj"]:
            population_hs[worst] = individual
            shared["memory"][worst] = harmony
        if shared["iteration"] < hsevo.max_iter and hsevo.budget.remaining > 0:
            return "improvise"


class FinishHarmonySearch(Node):
    def post(self, shared, prep_res, exec_res):
        best = min(shared["population_hs"], key=lambda ind: ind["obj"])
        best["try_hs"] = True
        shared["individual"] = best


def build_harmony_search_flow():
    pick, extract, init_memory, improvise, finish = (PickCandidate(), ExtractParameters(), InitHarmonyMemory(),
                                                     Improvise(), FinishHarmonySearch())
    pick >> extract >> init_memory >> improvise >> finish
    extract - "retry" >> pick
    init_memory - "retry" >> pick
    improvise - "improvise" >> improvise
    return Flow(start=pick)


# ── top-level nodes (one reference `evolve` iteration) ────────────────────────

class InitPopulation(Node):
    def prep(self, shared):
        return shared["hsevo"]

    def exec(self, hsevo):
        hsevo.budget.claim()
        code = add_global_imports(hsevo.prompts.seed_func)
        seed = hsevo.register("seed", code, evaluate_code(hsevo.evaluator, code))
        temperature = hsevo.llm.temperature + hsevo.init_temperature_offset
        jobs = [{"operator": "init", "temperature": temperature,
                 "system": system_generator(SCIENTISTS[i % len(SCIENTISTS)]),
                 "prompt": hsevo.prompts.init(SCIENTISTS[i % len(SCIENTISTS)])}
                for i in range(hsevo.budget.claim_up_to(hsevo.init_pop_size))]
        return seed, hsevo.run_batch(jobs)

    def post(self, shared, hsevo, result):
        seed, population = result
        hsevo.update_elitist([seed])
        hsevo.population = population
        hsevo.update_elitist(population)
        if hsevo.budget.remaining == 0:
            return "done"


class Select(Node):
    def prep(self, shared):
        return shared["hsevo"]

    def exec(self, hsevo):
        if hsevo.budget.used >= hsevo.max_fe and hsevo.budget.total == math.inf:
            return None
        if all(not ind["exec_success"] for ind in hsevo.population):
            hsevo.stop_reason = "all individuals are invalid"
            return None
        candidates = hsevo.population if hsevo.elitist in hsevo.population else [hsevo.elitist] + hsevo.population
        selected = random_select(candidates, hsevo.pop_size)
        if selected is None:
            hsevo.stop_reason = "selection failed"
        return selected

    def post(self, shared, hsevo, selected):
        if selected is None:
            if hsevo.stop_reason and hsevo.recorder.verbose:
                print(f"[HSEvo] evolution terminated: {hsevo.stop_reason}", flush=True)
            return "done"
        shared["selected"] = selected


class FlashReflection(Node):
    def prep(self, shared):
        return shared["hsevo"], shared["selected"]

    def exec(self, prep_res):
        hsevo, selected = prep_res
        ranked = [ind["code"] for ind in sorted(selected, key=lambda ind: ind["obj"])]
        return parse_flash_reflection(hsevo.llm(Prompts.flash_reflection(ranked), system_prompt=SYSTEM_REFLECTOR))

    def post(self, shared, prep_res, result):
        prep_res[0].flash_analysis, prep_res[0].flash_experience = result


class ComprehensiveReflection(Node):
    def prep(self, shared):
        return shared["hsevo"]

    def exec(self, hsevo):
        prompt = Prompts.comprehensive_reflection(hsevo.flash_experience, hsevo.good_reflections,
                                                  hsevo.bad_reflections)
        return hsevo.llm(prompt, system_prompt=SYSTEM_REFLECTOR)

    def post(self, shared, hsevo, reflection):
        hsevo.comprehensive_memory = f"\n{reflection}"


class Crossover(Node):
    def prep(self, shared):
        return shared["hsevo"], shared["selected"]

    def exec(self, prep_res):
        hsevo, selected = prep_res
        system = system_generator(SCIENTISTS[0])
        jobs = []
        for parent_1, parent_2 in zip(selected[::2], selected[1::2]):
            better, worse = (parent_1, parent_2) if parent_1["obj"] < parent_2["obj"] else (parent_2, parent_1)
            prompt = hsevo.prompts.crossover(better["code"], worse["code"], hsevo.flash_analysis,
                                             hsevo.comprehensive_memory)
            jobs.append({"operator": "crossover", "system": system, "prompt": prompt,
                         "parent_codes": [better["code"], worse["code"]]})
        hsevo.elitist_before = hsevo.elitist
        return hsevo.run_batch(jobs[:hsevo.budget.claim_up_to(len(jobs))])

    def post(self, shared, prep_res, offspring):
        hsevo = prep_res[0]
        hsevo.population = offspring
        hsevo.update_elitist(offspring)
        if hsevo.budget.remaining == 0:
            return "done"


class Mutate(Node):
    def prep(self, shared):
        return shared["hsevo"]

    def exec(self, hsevo):
        job = {"operator": "mutation", "system": system_generator(SCIENTISTS[0]),
               "prompt": hsevo.prompts.mutation(hsevo.elitist["code"], hsevo.comprehensive_memory),
               "parent_codes": [hsevo.elitist["code"]]}
        return hsevo.run_batch([job] * hsevo.budget.claim_up_to(hsevo.n_mutations))

    def post(self, shared, hsevo, offspring):
        hsevo.population = hsevo.population + offspring
        hsevo.update_elitist(offspring)
        effective = hsevo.elitist is not hsevo.elitist_before
        (hsevo.good_reflections if effective else hsevo.bad_reflections).append(hsevo.flash_experience)
        if hsevo.budget.remaining == 0:
            return "done"


class HarmonySearch(Node):
    def prep(self, shared):
        return shared["hsevo"]

    def exec(self, hsevo):
        shared = {"hsevo": hsevo, "tries_left": MAX_HS_TRIES}
        hsevo.harmony_search_flow.run(shared)
        return shared.get("individual")

    def post(self, shared, hsevo, individual):
        if individual is not None:
            hsevo.population = hsevo.population + [individual]
            hsevo.update_elitist([individual])
        hsevo.generation += 1
        if hsevo.recorder.verbose:
            print(f"[HSEvo] generation {hsevo.generation}: elitist objective={hsevo.elitist['obj']}", flush=True)
        return "done" if hsevo.budget.remaining == 0 else "next"


class HSEvo:
    def __str__(self):
        return "HSEvo"

    def __init__(self, problem_description, timeout, llm, pop_size, init_pop_size, mutation_rate, max_fe,
                 init_temperature_offset, hm_size, hmcr, par, bandwidth, max_iter, num_workers, seed):
        if pop_size < 1 or init_pop_size < 1 or hm_size < 1:
            raise ValueError(f"pop_size, init_pop_size and hm_size must be >= 1, got {pop_size}, {init_pop_size}, "
                             f"{hm_size}")
        for name, value in (("mutation_rate", mutation_rate), ("hmcr", hmcr), ("par", par)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        self.prompts = Prompts(problem_description, timeout)
        self.llm = llm
        self.pop_size = pop_size
        self.init_pop_size = init_pop_size
        self.n_mutations = int(pop_size * mutation_rate)
        self.max_fe = max_fe
        self.init_temperature_offset = init_temperature_offset
        self.hm_size = hm_size
        self.hmcr = hmcr
        self.par = par
        self.bandwidth = bandwidth
        self.max_iter = max_iter
        self.num_workers = num_workers
        self.seed = seed
        self.sample_flow = build_sample_flow()
        self.harmony_search_flow = build_harmony_search_flow()

    def run_batch(self, jobs):
        """Generate, evaluate, and register one offspring per job, `num_workers` at a time; keep the job order."""
        def run_one(job):
            shared = {"hsevo": self, **job}
            self.sample_flow.run(shared)
            return shared["individual"]

        return parallel_map(run_one, jobs, self.num_workers)

    def evaluate_harmonies(self, shared, harmonies):
        """Evaluate and register the program of each harmony (budget already claimed), in order."""
        names, int_names = list(shared["ranges"]), shared["int_names"]

        def run_one(harmony):
            parameters = {name: int(round(value)) if name in int_names else float(value)
                          for name, value in zip(names, harmony)}
            code = shared["block"]
            for name, value in parameters.items():
                code = code.replace("{" + name + "}", str(value))
            code = add_global_imports(code)
            return self.register("hs", code, evaluate_code(self.evaluator, code),
                                 parent_codes=[shared["candidate"]["code"]], parameters=parameters)

        return parallel_map(run_one, harmonies, self.num_workers)

    def register(self, operator, code, evaluation, **meta):
        exec_success = evaluation is not None and not evaluation.failed
        individual = {"operator": operator, "code": code, "exec_success": exec_success,
                      "obj": -evaluation.score if exec_success else float("inf"), "try_hs": False}
        self.recorder.record(operator, code, evaluation, objective=individual["obj"] if exec_success else None, **meta)
        return individual

    def update_elitist(self, population):
        if not population:
            return
        best = min(population, key=lambda ind: ind["obj"])
        if self.elitist is None or best["obj"] < self.elitist["obj"]:
            self.elitist = best

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        if budget is not None and budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.evaluator = evaluator
        self.budget = Budget(math.inf if budget is None else budget)
        self.recorder = RunRecorder(str(self), out_dir, verbose)
        self.population = []
        self.elitist = None
        self.elitist_before = None
        self.flash_analysis = self.flash_experience = ""
        self.comprehensive_memory = ""
        self.good_reflections, self.bad_reflections = [], []
        self.generation = 0
        self.stop_reason = None

        nodes = (InitPopulation(), Select(), FlashReflection(), ComprehensiveReflection(), Crossover(), Mutate(),
                 HarmonySearch())
        for a, b in zip(nodes, nodes[1:]):
            a >> b
        nodes[-1] - "next" >> nodes[1]
        return run_method_flow(nodes[0], {"hsevo": self}, self.recorder, self.llm, lambda: {
            "stop_reason": self.stop_reason,
            "elitist_objective": self.elitist["obj"] if self.elitist and self.elitist["exec_success"] else None,
            "population": [ind["obj"] if ind["exec_success"] else None for ind in self.population],
            "flash_reflection": {"analysis": self.flash_analysis, "experience": self.flash_experience},
            "comprehensive_memory": self.comprehensive_memory,
            "n_effective_reflections": len(self.good_reflections),
            "n_ineffective_reflections": len(self.bad_reflections),
        })
