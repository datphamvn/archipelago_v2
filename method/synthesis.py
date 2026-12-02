"""Cross-method recombination: an archipelago island whose one operator merges programs found by the other islands.

New method (no upstream file); it only runs inside an archipelago, which provides `self.hub`. The prompt follows
MCTS-AHD's s1 ("inspired by all the above algorithms") and EoH's e2, and shows each parent's per-instance dev scores
like the CO-Bench FunSearch prompt, so the LLM can see which program wins on which instances.

- Parents: one program from each method island, drawn uniformly from that island's `top_k` best in the hub's last
  epoch snapshot, all distinct (migration puts copies of a program on several islands). A parent without a
  description (FunSearch keeps none) gets one from the hub first.
- Each merge is one attempt, claimed through the archipelago's gate and recorded with its parents, so it counts
  against the budget like any other attempt. A response without a code block is retried (up to 3 LLM calls).
- Workflow per attempt: SelectParents >> Generate >> Evaluate >> Register,  Generate -"failed"-> Register
"""
import random
import threading

from pocketflow import Flow, Node

from method.core.workflow import (TIMEOUT_HINT, IslandHooks, evaluate_code, extract_code_blocks, run_parallel,
                                  split_problem_description)
from method.mcts_ahd import extract_thought

MAX_GENERATION_ATTEMPTS = 3


class SelectParents(Node):
    def prep(self, shared):
        return shared["synthesis"]

    def exec(self, synthesis):
        parents = []
        for ranked in synthesis.hub.merge_pool(synthesis.index):
            chosen = {p.code for p in parents}
            options = [m for m in ranked[:synthesis.top_k] if m.code not in chosen]   # migration copies programs
            if options:
                parents.append(random.choice(options))
        return parents

    def post(self, shared, prep_res, parents):
        shared["parents"] = parents


class Generate(Node):
    def prep(self, shared):
        return shared["synthesis"], shared["parents"]

    def exec(self, prep_res):
        synthesis, parents = prep_res
        prompt = synthesis.build_prompt(parents)
        for _ in range(MAX_GENERATION_ATTEMPTS):
            response = synthesis.llm(prompt)
            blocks = extract_code_blocks(response)
            if blocks:
                return blocks[0], extract_thought(response)
        return None

    def post(self, shared, prep_res, result):
        shared["result"] = result
        if result is None:
            return "failed"


class Evaluate(Node):
    def prep(self, shared):
        return shared["synthesis"].evaluator, shared["result"][0]

    def exec(self, prep_res):
        return evaluate_code(*prep_res)

    def post(self, shared, prep_res, evaluation):
        shared["evaluation"] = evaluation


class Register(Node):
    def post(self, shared, prep_res, exec_res):
        synthesis, result, evaluation = shared["synthesis"], shared["result"], shared.get("evaluation")
        code, algorithm = result if result else (None, None)
        with synthesis.lock:
            synthesis.recorder.record("merge", code, evaluation, parent_codes=[p.code for p in shared["parents"]])
            if evaluation is not None and not evaluation.failed:
                synthesis.programs.append({"code": code, "algorithm": algorithm, "score": evaluation.score})


def build_sample_flow():
    select_parents, generate, evaluate, register = SelectParents(), Generate(), Evaluate(), Register()
    select_parents >> generate >> evaluate >> register
    generate - "failed" >> register
    return Flow(start=select_parents)


class Merge(Node):
    def prep(self, shared):
        return shared["synthesis"]

    def exec(self, synthesis):
        def make_shared():
            synthesis.start_attempt()
            return {"synthesis": synthesis}

        run_parallel(synthesis.sample_flow, synthesis.budget, synthesis.num_samplers, make_shared)


class Synthesis(IslandHooks):
    def __str__(self):
        return "Synthesis"

    def __init__(self, problem_description, timeout, llm, num_samplers, top_k, seed):
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        task, _ = split_problem_description(problem_description)
        self.task = f"{task}\n{TIMEOUT_HINT.format(timeout=timeout)}"
        self.llm = llm
        self.num_samplers = num_samplers
        self.top_k = top_k
        self.seed = seed
        self.sample_flow = build_sample_flow()

    def setup(self, evaluator, budget, recorder):
        self.evaluator = evaluator
        self.budget = budget
        self.recorder = recorder
        self.lock = threading.Lock()
        self.programs = []   # feasible merges: {"code", "algorithm", "score"}

    def build_flow(self):
        return Merge(), {"synthesis": self}

    def summary_extra(self):
        return {"feasible_merges": len(self.programs)}

    def build_prompt(self, parents):
        blocks = []
        for i, parent in enumerate(parents, start=1):
            description = parent.algorithm or self.hub.describe(parent.code, self.llm)
            blocks.append(f"No.{i} algorithm: {description}\nCode:\n{parent.code}\n"
                          f"Average score: {parent.evaluation.score:.4f}. Score per instance:\n"
                          f"{parent.evaluation.feedback}\n")
        return (f"{self.task}\n"
                f"I have {len(parents)} algorithms for this problem, each found by a different search method, with "
                "their codes and evaluation scores (normalized to a reference; higher is better):\n\n"
                + "\n".join(blocks)
                + "\nThe algorithms are strong on different instances. Please create one new algorithm that combines "
                  "their strengths rather than choosing one of them.\n"
                  "Firstly, identify which components make each algorithm strong on the instances where it scores "
                  "best. Secondly, describe the design idea and main steps of your new algorithm, which unites those "
                  "components, in one sentence inside a brace. Thirdly, implement it in Python as a function named "
                  "`solve(**kwargs)` returning the same output as the algorithms above, enclosed in a ```python ... "
                  "``` code block.")
