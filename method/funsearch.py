"""FunSearch as a PocketFlow workflow.

Derived from: agents/funsearch.py and agents/funsearch_agent/model.py (CO-Bench adaptation: prompt text).
Reference:    Romera-Paredes et al., Nature 2023 (Methods, Appendix A.1, Table E.2, pseudocode F.3) and
              submodules/funsearch/implementation/{programs_database.py,config.py}.

Kept from the paper and reference code:
- `num_islands` islands seeded with the initial program (the task's solve template); only correct programs (at
  least one numeric dev score) are registered.
- Programs are clustered by signature (per-dev-instance scores). A prompt picks a random island, samples k clusters
  (with replacement) with Boltzmann probabilities, T_cluster = T0 * (1 - (n mod N) / N), takes one program per
  cluster (shorter preferred: softmax(-(len - min) / (max + 1e-6), T_program)), and lists them in ascending score
  order. Each prompt is used for `samples_per_prompt` samples.
- Every `reset_period` seconds the weaker half of the islands (ties broken by 1e-6 noise) is reset and seeded with
  the best program of a uniformly chosen surviving island.
  Paper values: m=10, k=2, reset every 4 h, T0=0.1, N=30000, T_program=1.0, 4 samples per prompt, LLM temperature
  1.0 and top-p 0.95, 15 samplers and 140 evaluators.

Changes for CO-Bench:
- Prompts use the CO-Bench text (whole `solve(**kwargs)` programs with per-instance dev feedback) instead of the
  paper's versioned `priority_v0/v1` skeleton.
- Samplers run asynchronously against the shared database (`num_samplers` in flight); database state is
  lock-guarded. A response without a code block is retried (up to 3 LLM calls). Budget counts attempts, including
  the seed evaluation and failed generations. The final program is the best-scoring one.
- Workflow:   SeedIslands >> Search
  Per sample: BuildPrompt >> Generate >> Evaluate >> Register,  Generate -"failed"-> Register
"""
import random
import threading
import time

import numpy as np
from pocketflow import Flow, Node

from method.core.workflow import (Budget, IslandHooks, MethodResult, RunRecorder, evaluate_code,
                                  extract_code_blocks, run_method_flow, run_parallel, split_problem_description)

MAX_GENERATION_ATTEMPTS = 3


def softmax(logits, temperature):
    """Tempered softmax that sums exactly to 1 (reference `_softmax`)."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    p = np.exp(z - z.max())
    p /= p.sum()
    i = int(np.argmax(p))
    p[i] = 1 - np.sum(p[:i]) - np.sum(p[i + 1:])
    return p


class Program:
    def __init__(self, code, evaluation):
        self.code = code
        self.score = evaluation.score
        self.feedback = evaluation.feedback
        self.signature = evaluation.dev_scores


class Cluster:
    def __init__(self, program):
        self.score = program.score
        self.programs = [program]

    def sample_program(self, temperature):
        lengths = np.array([len(p.code) for p in self.programs], dtype=np.float64)
        normalized = (lengths - lengths.min()) / (lengths.max() + 1e-6)
        return self.programs[np.random.choice(len(self.programs), p=softmax(-normalized, temperature))]


class Island:
    def __init__(self, template, functions_per_prompt, temperature_init, temperature_period, program_temperature):
        self.template = template
        self.functions_per_prompt = functions_per_prompt
        self.temperature_init = temperature_init
        self.temperature_period = temperature_period
        self.program_temperature = program_temperature
        self.clusters = {}
        self.num_programs = 0
        self.best = None

    def register(self, program):
        if self.best is None or program.score > self.best.score:
            self.best = program
        if program.signature in self.clusters:
            self.clusters[program.signature].programs.append(program)
        else:
            self.clusters[program.signature] = Cluster(program)
        self.num_programs += 1

    def get_prompt(self):
        """Return (prompt, codes of the programs shown in it)."""
        if not self.clusters:
            return self.template, []
        clusters = list(self.clusters.values())
        period = self.temperature_period
        temperature = self.temperature_init * (1 - (self.num_programs % period) / period)
        probs = softmax([c.score for c in clusters], temperature)
        k = min(len(clusters), self.functions_per_prompt)
        chosen = sorted((clusters[i] for i in np.random.choice(len(clusters), size=k, p=probs)),
                        key=lambda c: c.score)
        programs = [c.sample_program(self.program_temperature) for c in chosen]
        return self._prompt(programs), [p.code for p in programs]

    def _prompt(self, programs):
        prompt = self.template + "\n\n"
        prompt += ("# Here are some previous solutions for reference. "
                   "Note that the score is normalized relative to the reference score, "
                   "where a higher value is always better "
                   "(score 1.0 mean the performance is same as the reference score):\n\n")
        for i, program in enumerate(programs):
            prompt += f"# Solution {i + 1} (score: {program.score}):\n"
            prompt += program.code + "\n\n"
            prompt += "Per instances score:" + program.feedback + "\n\n"
        prompt += ("# Please provide an improved solution that addresses the limitations of previous attempts. "
                   "You can analyse above evaluation results and think about how to improve it."
                   "For this you should first outline a brief plan in natural language for how the solution can be "
                   "improved and then implement this improvement in Python based on the provided previous solution."
                   "Ensure your algorithm is as effective as possible. You may use any Python package. "
                   "Your new solution should be significantly different and better than previous solution. "
                   "Enclose all your code within a code block: ```python ... ``` and name the main function "
                   "`def solve(**kwargs) "
                   "Do not use -----, make sure use ```python ... ``` to enclose your code. "
                   "Your function has timeout; aim to return the best possible results within this limit.")
        return prompt


class ProgramsDatabase:
    def __init__(self, problem_description, timeout, num_islands, functions_per_prompt, reset_period,
                 cluster_sampling_temperature_init, cluster_sampling_temperature_period, program_sampling_temperature,
                 samples_per_prompt):
        template = (f"You are an expert in Operation Research problem. Solve the following problem:\n\n"
                    f"# Problem Description:\n{problem_description}\n\n"
                    f"Ensure your algorithm is as effective as possible. You may use any Python package. "
                    f"Enclose all your code within a code block: ```python ... ``` and name the main function "
                    f"`def solve(**kwargs)`. "
                    f"Your function has a {timeout}-second timeout; aim to return the best possible results within "
                    f"this limit.")
        self.island_params = dict(template=template, functions_per_prompt=functions_per_prompt,
                                  temperature_init=cluster_sampling_temperature_init,
                                  temperature_period=cluster_sampling_temperature_period,
                                  program_temperature=program_sampling_temperature)
        self.islands = [Island(**self.island_params) for _ in range(num_islands)]
        self.samples_per_prompt = samples_per_prompt
        self.reset_period = reset_period
        self.last_reset_time = time.time()
        self.prompt_island = {}   # prompt_id -> island_id
        self._next_prompt_id = 0
        self._current = None      # [prompt, parent codes, island_id, remaining uses]

    def get_prompt(self):
        """Return (prompt, prompt id, codes of the programs shown in the prompt)."""
        if self._current is None or self._current[3] == 0:
            island_id = random.randrange(len(self.islands))
            self._current = [*self.islands[island_id].get_prompt(), island_id, self.samples_per_prompt]
        self._current[3] -= 1
        prompt_id = self._next_prompt_id
        self._next_prompt_id += 1
        self.prompt_island[prompt_id] = self._current[2]
        return self._current[0], prompt_id, self._current[1]

    def register_seed(self, program):
        for island in self.islands:
            island.register(program)

    def register(self, prompt_id, program):
        """Register a program; return True when this triggered a reset of the weaker islands."""
        self.islands[self.prompt_island[prompt_id]].register(program)
        if time.time() - self.last_reset_time > self.reset_period:
            self.reset_islands()
            self.last_reset_time = time.time()
            return True
        return False

    def best_scores(self):
        return [island.best.score if island.best else float("-inf") for island in self.islands]

    def reset_islands(self):
        order = np.argsort(np.array(self.best_scores()) + np.random.randn(len(self.islands)) * 1e-6)
        reset_ids, keep_ids = order[:len(self.islands) // 2], order[len(self.islands) // 2:]
        for island_id in reset_ids:
            founder = self.islands[np.random.choice(keep_ids)].best
            self.islands[island_id] = Island(**self.island_params)
            if founder is not None:
                self.islands[island_id].register(founder)


# ── per-sample nodes ──────────────────────────────────────────────────────────

class BuildPrompt(Node):
    def prep(self, shared):
        return shared["fs"]

    def exec(self, fs):
        fs.absorb_immigrants()
        with fs.lock:
            return fs.database.get_prompt()

    def post(self, shared, fs, result):
        shared["prompt"], shared["prompt_id"], shared["parent_codes"] = result


class Generate(Node):
    def prep(self, shared):
        return shared["fs"], shared["prompt"]

    def exec(self, prep_res):
        fs, prompt = prep_res
        for _ in range(MAX_GENERATION_ATTEMPTS):
            blocks = extract_code_blocks(fs.llm(prompt))
            if blocks:
                return blocks[0]
        return None

    def post(self, shared, prep_res, code):
        shared["code"] = code
        if code is None:
            return "failed"


class Evaluate(Node):
    def prep(self, shared):
        return shared["fs"].evaluator, shared["code"]

    def exec(self, prep_res):
        return evaluate_code(*prep_res)

    def post(self, shared, prep_res, evaluation):
        shared["evaluation"] = evaluation


class Register(Node):
    def post(self, shared, prep_res, exec_res):
        fs = shared["fs"]
        evaluation = shared.get("evaluation")
        with fs.lock:
            rec = fs.recorder.record("gen", shared["code"], evaluation, parent_codes=shared["parent_codes"],
                                     prompt_id=shared["prompt_id"])
            if evaluation is not None and not evaluation.failed:
                if fs.database.register(shared["prompt_id"], Program(shared["code"], evaluation)):
                    fs.resets.append({"after_record": rec["id"], "elapsed_s": rec["elapsed_s"]})


def build_sample_flow():
    build_prompt, generate, evaluate, register = BuildPrompt(), Generate(), Evaluate(), Register()
    build_prompt >> generate >> evaluate >> register
    generate - "failed" >> register
    return Flow(start=build_prompt)


# ── top-level nodes ───────────────────────────────────────────────────────────

class SeedIslands(Node):
    def prep(self, shared):
        return shared["fs"]

    def exec(self, fs):
        fs.budget.claim()
        fs.start_attempt()
        return evaluate_code(fs.evaluator, fs.seed_code)

    def post(self, shared, fs, evaluation):
        fs.recorder.record("seed", fs.seed_code, evaluation)
        if not evaluation.failed:
            fs.database.register_seed(Program(fs.seed_code, evaluation))


class Search(Node):
    def prep(self, shared):
        return shared["fs"]

    def exec(self, fs):
        def make_shared():
            fs.start_attempt()
            return {"fs": fs}

        run_parallel(fs.sample_flow, fs.budget.remaining, fs.num_samplers, make_shared)


class FunSearch(IslandHooks):
    def __str__(self):
        return "FunSearch"

    def __init__(self, problem_description, timeout, llm, num_islands, functions_per_prompt, reset_period,
                 cluster_sampling_temperature_init, cluster_sampling_temperature_period, program_sampling_temperature,
                 samples_per_prompt, num_samplers, seed):
        self.problem_description = problem_description
        self.llm = llm
        self.db_params = dict(timeout=timeout, num_islands=num_islands, functions_per_prompt=functions_per_prompt,
                              reset_period=reset_period,
                              cluster_sampling_temperature_init=cluster_sampling_temperature_init,
                              cluster_sampling_temperature_period=cluster_sampling_temperature_period,
                              program_sampling_temperature=program_sampling_temperature,
                              samples_per_prompt=samples_per_prompt)
        self.seed_code = split_problem_description(problem_description)[1]
        self.num_samplers = num_samplers
        self.seed = seed
        self.sample_flow = build_sample_flow()

    def setup(self, evaluator, budget, recorder):
        if budget is None or budget < 1:
            raise ValueError(f"FunSearch has no natural run length; set budget >= 1, got {budget!r}")
        self.evaluator = evaluator
        self.budget = Budget(budget)
        self.recorder = recorder
        self.database = ProgramsDatabase(self.problem_description, **self.db_params)
        self.lock = threading.Lock()
        self.resets = []   # one entry per reset of the weaker islands (wall-clock `reset_period`)

    def build_flow(self):
        """Return (start node, shared dict) of the top-level flow."""
        seed_islands, search = SeedIslands(), Search()
        seed_islands >> search
        return seed_islands, {"fs": self}

    def summary_extra(self):
        return {"island_best": [i.best and i.best.score for i in self.database.islands], "resets": self.resets}

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.setup(evaluator, budget, RunRecorder(str(self), out_dir, verbose))
        return run_method_flow(*self.build_flow(), self.recorder, self.llm, self.summary_extra)
