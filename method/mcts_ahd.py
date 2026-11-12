"""MCTS-AHD (Monte Carlo Tree Search for Automatic Heuristic Design) as a PocketFlow workflow.

Derived from: agents/mcts_agent.py and agents/mcts/source/ (CO-Bench wrapper).
Reference:    paper arXiv:2501.08603v3 (Sec. 3, Appendix "Other Parameters", Algorithm 1) and
              submodules/MCTS-AHD/source/{mcts_ahd.py,mcts.py,evolution.py,evolution_interface.py}.

Paper settings (all equal to the reference defaults): N_I=4 initial nodes, max depth H=10, k=2 (m1 and m2 twice,
e2 and s1 once per expansion), e1 references from 2-5 subtrees, lambda_0=0.1 with linear exploration decay,
alpha=0.5, elite set of 10 sampled with p ~ 1/(r + 10), T=1000 evaluations, LLM temperature 1.0.
Algorithm 1 in the paper writes the widening test as floor(N^alpha) >= |children| on the node just descended
into; this follows the released code (the node being left, strict >), which produced the paper's results.

Kept from the reference `MCTS_AHD.run`:
- Init: one i1 sample, then e1 samples from the growing sibling set until `init_size` root children exist;
  an init sample is retried while it fails or duplicates a sibling's objective.
- Search: UCT descent with exploration lambda_0 * (1 - t/T); progressive widening (e1 at the root, e2 elsewhere)
  whenever int(visits ** alpha) > #children; at the reached node apply every operator `operator_weights[i]` times.
- Expansion: up to 3 attempts while the offspring fails or duplicates a population member's code; one regeneration
  on duplicate code; thought-alignment refinement of the description at temperature 0; duplicate-objective check
  for root e1; greedy elite set of size pop_size; Q = -objective; Q(parent) = max Q(children).
- Reference prompts with the CO-Bench prompt interface (func `solve`, input `**kwargs`).

Changes:
- objective = -round(dev_score, 5); a program that fails on every dev instance has objective inf (never added).
- The CO-Bench wrapper returned after the first operator at the leaf (only e2 ever ran); this applies the full
  operator list like the reference.
- The leaf expansions run in parallel. In the reference only e2 reads the population for parent selection and it
  comes first, so parents are the same; results are applied to the tree in the reference order.
- Duplicate code is detected before evaluation and before the thought-alignment call.
- Budget counts attempts, like upstream step() calls: every evaluation, every generation without a code block after
  4 LLM calls, and every duplicate skipped before evaluation costs one unit. Such attempts are retried like a
  failed evaluation (3 per expansion, 10 per initial node) instead of the reference's unbounded retry.
- e2 with no elite member other than the father uses the father alone (the reference would retry forever).
- UCT uses 0 for the exploitation term while all Q values are equal (the reference divides by zero).
- Workflow:   Initialize >> Search
  Per expansion: SelectParents >> Generate >> PostThought >> Evaluate
                 Generate -"duplicate"/"retry"-> SelectParents,  Evaluate -"retry"-> SelectParents
"""
import heapq
import math
import random
import re

from pocketflow import Flow, Node

from method.core.workflow import (TIMEOUT_HINT, Budget, IslandHooks, MethodResult, RunRecorder, evaluate_code,
                                  extract_code_blocks, parallel_map, run_method_flow)

MAX_GENERATION_ATTEMPTS = 4
MAX_EXPANSION_ATTEMPTS = 3
MAX_INIT_ATTEMPTS = 10


# ── tree (reference: source/mcts.py) ──────────────────────────────────────────

class MCTSNode:
    def __init__(self, code, depth, Q, parent=None, raw_info=None):
        self.code = code
        self.depth = depth
        self.Q = Q
        self.parent = parent
        self.raw_info = raw_info
        self.children = []
        self.subtree = []   # depth-1 nodes: every node below them, for e1 references
        self.visits = 0 if parent is None else 1


class MCTS:
    def __init__(self, exploration_constant_0, alpha, max_depth):
        self.exploration_constant_0 = exploration_constant_0
        self.alpha = alpha
        self.max_depth = max_depth
        self.q_min = 0
        self.q_max = -10000
        self.root = MCTSNode("Root", depth=0, Q=0)

    def add_child(self, parent, offspring):
        node = MCTSNode(offspring["code"], parent.depth + 1, -offspring["objective"], parent, offspring)
        if parent is self.root:
            node.subtree.append(node)
        parent.children.append(node)
        self._backpropagate(node)

    def _backpropagate(self, node):
        self.q_min = min(self.q_min, node.Q)
        self.q_max = max(self.q_max, node.Q)
        parent = node.parent
        while parent:
            parent.Q = max(child.Q for child in parent.children)
            parent.visits += 1
            if parent.depth == 1:
                parent.subtree.append(node)
            parent = parent.parent

    def uct(self, node, eval_remain):
        spread = self.q_max - self.q_min
        exploit = (node.Q - self.q_min) / spread if spread else 0.0
        exploration = self.exploration_constant_0 * eval_remain
        return exploit + exploration * math.sqrt(math.log(node.parent.visits + 1) / node.visits)


# ── selection / elite management (reference: source/prob_rank.py, source/pop_greedy.py) ──

def parent_selection(pop, m):
    probs = [1 / (rank + 1 + len(pop)) for rank in range(len(pop))]
    return random.choices(pop, weights=probs, k=m)


def parent_selection_e1(pop, m):
    return random.choices(pop, k=m)


def population_management(pop, size):
    unique_pop, unique_objectives = [], []
    for ind in pop:
        if ind["objective"] not in unique_objectives:
            unique_pop.append(ind)
            unique_objectives.append(ind["objective"])
    return heapq.nsmallest(min(size, len(unique_pop)), unique_pop, key=lambda x: x["objective"])


def population_management_s1(pop):
    unique_pop, unique_algorithms = [], []
    for ind in pop:
        if ind["algorithm"] not in unique_algorithms:
            unique_pop.append(ind)
            unique_algorithms.append(ind["algorithm"])
    return heapq.nlargest(len(unique_pop), unique_pop, key=lambda x: x["objective"])


# ── prompts (reference: source/evolution.py with the CO-Bench prompt interface) ──

class Prompts:
    FUNC_NAME = "solve"
    FUNC_INPUTS = ["**kwargs"]
    FUNC_OUTPUTS = ["a dict that same as defined in solve template"]
    INOUT_INF = "The solve function takes problem-specific inputs and returns a solution."
    OTHER_INF = ""

    def __init__(self, task):
        self.task = task

    def _signature(self, with_outputs=True):
        text = ("'" + self.FUNC_NAME + "'.\nThis function should accept " + str(len(self.FUNC_INPUTS))
                + " input(s): " + ", ".join("'" + s + "'" for s in self.FUNC_INPUTS) + ". ")
        if with_outputs:
            text += ("The function should return " + str(len(self.FUNC_OUTPUTS)) + " output(s): "
                     + ", ".join("'" + s + "'" for s in self.FUNC_OUTPUTS) + ". ")
        return text + self.INOUT_INF + " " + self.OTHER_INF + "\n" + "Do not give additional explanations."

    @staticmethod
    def _indivs(indivs):
        return "".join(
            "No." + str(i + 1) + " algorithm's description, its corresponding code and its objective value are: \n"
            + ind["algorithm"] + "\n" + ind["code"] + "\n" + f"Objective value: {ind['objective']}" + "\n\n"
            for i, ind in enumerate(indivs))

    def refine(self, code, algorithm):
        return (self.task + "\n" + "Following is the Design Idea of a heuristic algorithm for the problem and the code "
                "with function name '" + self.FUNC_NAME + "' for implementing the heuristic algorithm.\n"
                + self.INOUT_INF + " " + self.OTHER_INF
                + "\nDesign Idea:\n" + algorithm
                + "\n\nCode:\n" + code
                + "\n\nThe content of the Design Idea idea cannot fully represent what the algorithm has done "
                  "informative. So, now you should re-describe the algorithm using less than 3 sentences.\n"
                + "Hint: You should reference the given Design Idea and highlight the most critical design ideas of "
                  "the code. You can analyse the code to describe which variables are given higher priorities and "
                  "which variables are given lower priorities, the parameters and the structure of the code.")

    def build(self, operator, parents):
        if operator == "i1":
            return (self.task + "\n" + "First, describe the design idea and main steps of your algorithm in one "
                    "sentence. The description must be inside a brace outside the code implementation. Next, "
                    "implement it in Python as a function named " + self._signature())
        if operator == "e1":
            return (self.task + "\n" + "I have " + str(len(parents))
                    + " existing algorithms with their codes as follows: \n\n" + self._indivs(parents)
                    + "Please create a new algorithm that has a totally different form from the given algorithms. "
                      "Try generating codes with different structures, flows or algorithms. The new algorithm should "
                      "have a relatively low objective value. \n"
                      "First, describe the design idea and main steps of your algorithm in one sentence. The "
                      "description must be inside a brace outside the code implementation. Next, implement it in "
                      "Python as a function named " + self._signature())
        if operator == "e2":
            n = len(parents)
            return (self.task + "\n" + "I have " + str(n)
                    + " existing algorithms with their codes and objective values as follows: \n\n"
                    + self._indivs(parents)
                    + f"Please create a new algorithm that has a similar form to the No.{n} algorithm and is "
                      f"inspired by the No.{1} algorithm. The new algorithm should have a objective value lower "
                      f"than both algorithms.\n"
                      f"Firstly, list the common ideas in the No.{1} algorithm that may give good performances. "
                      f"Secondly, based on the common idea, describe the design idea based on the No.{n} algorithm "
                      f"and main steps of your algorithm in one sentence. The description must be inside a brace. "
                      f"Thirdly, implement it in Python as a function named " + self._signature())
        if operator == "m1":
            ind = parents[0]
            return (self.task + "\n" + "I have one algorithm with its code as follows. \n\n"
                    "Algorithm's description: " + ind["algorithm"] + "\nCode:\n" + ind["code"] + "\n"
                    "Please create a new algorithm that has a different form but can be a modified version of the "
                    "provided algorithm. Attempt to introduce more novel mechanisms and new equations or programme "
                    "segments.\n"
                    "First, describe the design idea based on the provided algorithm and main steps of the new "
                    "algorithm in one sentence. The description must be inside a brace outside the code "
                    "implementation. Next, implement it in Python as a function named " + self._signature())
        if operator == "m2":
            ind = parents[0]
            return (self.task + "\n" + "I have one algorithm with its code as follows. \n\n"
                    "Algorithm's description: " + ind["algorithm"] + "\nCode:\n" + ind["code"] + "\n"
                    "Please identify the main algorithm parameters and help me in creating a new algorithm that has "
                    "different parameter settings to equations compared to the provided algorithm. \n"
                    "First, describe the design idea based on the provided algorithm and main steps of the new "
                    "algorithm in one sentence. The description must be inside a brace outside the code "
                    "implementation. Next, implement it in Python as a function named "
                    + self._signature(with_outputs=False))
        if operator == "s1":
            return (self.task + "\n" + "I have " + str(len(parents))
                    + " existing algorithms with their codes and objective values as follows: \n\n"
                    + self._indivs(parents)
                    + "Please help me create a new algorithm that is inspired by all the above algorithms with its "
                      "objective value lower than any of them.\n"
                      "Firstly, list some ideas in the provided algorithms that are clearly helpful to a better "
                      "algorithm. Secondly, based on the listed ideas, describe the design idea and main steps of "
                      "your new algorithm in one sentence. The description must be inside a brace. Thirdly, "
                      "implement it in Python as a function named " + self._signature())
        raise ValueError(f"Unknown operator: {operator}")


def extract_thought(response):
    pre_code = response.split("```")[0]
    match = re.search(r"\{(.*?)\}", pre_code, re.DOTALL)
    return match.group(1).strip() if match else response.strip().split("\n")[0]


# ── per-expansion nodes (reference: InterfaceEC._get_alg / get_offspring / evolve_algorithm) ──

class SelectParents(Node):
    def prep(self, shared):
        return shared["operator"], shared["pop"], shared["father"], shared["mcts"].m

    def exec(self, prep_res):
        operator, pop, father, m = prep_res
        if operator == "i1":
            return None
        if operator == "e1":
            return parent_selection_e1(pop, min(random.randint(2, m), len(pop)))
        if operator == "e2":
            others = list(pop)
            if father in others:
                others.remove(father)
            return (parent_selection(others, 1) if others else []) + [father]
        if operator in ("m1", "m2"):
            return [father]
        if operator == "s1":
            return pop
        raise ValueError(f"Unknown operator: {operator}")

    def post(self, shared, prep_res, parents):
        shared["parents"] = parents


class Generate(Node):
    def prep(self, shared):
        return shared["mcts"], shared["operator"], shared["parents"]

    def exec(self, prep_res):
        mcts, operator, parents = prep_res
        prompt = mcts.prompts.build(operator, parents)
        for _ in range(MAX_GENERATION_ATTEMPTS):
            response = mcts.llm(prompt)
            blocks = extract_code_blocks(response)
            if blocks:
                return blocks[0], extract_thought(response)
        return None

    def post(self, shared, prep_res, result):
        if result is None:
            return _spend_failed_attempt(shared, None, "generation failed")
        code, thought = result
        is_duplicate = any(ind["code"] == code for ind in shared["pop"])
        if is_duplicate and shared["n_regenerations"] < 1:
            shared["n_regenerations"] += 1
            return "duplicate"
        shared["n_regenerations"] = 0
        if is_duplicate and shared["context"] == "expand":
            return _spend_failed_attempt(shared, code, "duplicate code")
        shared["offspring"] = {"algorithm": None, "thought": thought, "code": code, "objective": None}


class PostThought(Node):
    """Thought-alignment: describe the generated code (second LLM call, temperature 0)."""

    def prep(self, shared):
        return shared["mcts"], shared["offspring"]

    def exec(self, prep_res):
        mcts, offspring = prep_res
        return mcts.llm(mcts.prompts.refine(offspring["code"], offspring["thought"]), temperature=0)

    def post(self, shared, prep_res, algorithm):
        shared["offspring"]["algorithm"] = algorithm


class Evaluate(Node):
    def prep(self, shared):
        return shared["mcts"], shared["offspring"]

    def exec(self, prep_res):
        mcts, offspring = prep_res
        if not mcts.evals.claim():
            return None
        mcts.start_attempt()
        return evaluate_code(mcts.evaluator, offspring["code"])

    def post(self, shared, prep_res, evaluation):
        mcts, offspring = prep_res
        if evaluation is None:
            shared["offspring"] = None
            return "exhausted"
        offspring["objective"] = float("inf") if evaluation.failed else -round(evaluation.score, 5)
        mcts.recorder.record(shared["operator"], offspring["code"], evaluation, parent_codes=_parent_codes(shared),
                             objective=offspring["objective"])
        rejected = offspring["objective"] == float("inf")
        if shared["context"] == "init":
            rejected = rejected or any(ind["objective"] == offspring["objective"] for ind in shared["pop"])
        if rejected:
            return _next_attempt(shared)


def _spend_failed_attempt(shared, code, reason):
    """An attempt that produced nothing to evaluate still costs one budget unit (one upstream step())."""
    mcts = shared["mcts"]
    if not mcts.evals.claim():
        shared["offspring"] = None
        return "exhausted"
    mcts.start_attempt()
    mcts.recorder.record(shared["operator"], code, None, parent_codes=_parent_codes(shared), reason=reason)
    return _next_attempt(shared)


def _parent_codes(shared):
    return [ind["code"] for ind in shared["parents"] or []]


def _next_attempt(shared):
    shared["attempt"] += 1
    if shared["attempt"] < shared["max_attempts"]:
        return "retry"
    shared["offspring"] = None
    return "exhausted"


def build_expand_flow():
    select_parents, generate, post_thought, evaluate = SelectParents(), Generate(), PostThought(), Evaluate()
    select_parents >> generate >> post_thought >> evaluate
    generate - "duplicate" >> select_parents
    generate - "retry" >> select_parents
    evaluate - "retry" >> select_parents
    return Flow(start=select_parents)


# ── top-level nodes ───────────────────────────────────────────────────────────

class Initialize(Node):
    def prep(self, shared):
        return shared["mcts"]

    def exec(self, mcts):
        brothers = []
        for i in range(mcts.init_size):
            offspring = mcts.expand_once("i1" if i == 0 else "e1", brothers, father=None, context="init")
            if offspring is None:
                break
            brothers.append(offspring)
            mcts.tree.add_child(mcts.tree.root, offspring)
        return population_management(brothers, mcts.pop_size)

    def post(self, shared, mcts, nodes_set):
        if not nodes_set:
            raise RuntimeError("MCTS-AHD initialization produced no valid algorithm.")
        mcts.nodes_set = nodes_set


class Search(Node):
    def prep(self, shared):
        return shared["mcts"]

    def exec(self, mcts):
        tree = mcts.tree
        while mcts.evals.remaining > 0:
            mcts.absorb_immigrants()
            cur = tree.root
            while cur.children and cur.depth < tree.max_depth and mcts.evals.remaining > 0:
                eval_remain = max(1 - mcts.evals.used / mcts.evals.total, 0)
                uct_scores = [tree.uct(node, eval_remain) for node in cur.children]
                selected = uct_scores.index(max(uct_scores))
                if int(cur.visits ** tree.alpha) > len(cur.children):
                    mcts.expand_node(cur, ["e1" if cur is tree.root else "e2"])
                cur = cur.children[selected]
            mcts.expand_node(cur, mcts.leaf_operators)


class MCTSAHD(IslandHooks):
    def __str__(self):
        return "MCTS-AHD"

    def __init__(self, problem_description, timeout, llm, pop_size, init_size, m, operators, operator_weights,
                 exploration_constant_0, alpha, max_depth, max_evaluations, num_workers, seed):
        self.leaf_operators = [op for op, w in zip(operators, operator_weights) for _ in range(w)]
        if not set(self.leaf_operators) - {"s1"}:
            raise ValueError("operator_weights must apply at least one of e1/e2/m1/m2 at each expansion")
        self.prompts = Prompts(f"{problem_description}\n{TIMEOUT_HINT.format(timeout=timeout)}")
        self.llm = llm
        self.pop_size = pop_size
        self.init_size = init_size
        self.m = m
        self.tree_params = dict(exploration_constant_0=exploration_constant_0, alpha=alpha, max_depth=max_depth)
        self.max_evaluations = max_evaluations
        self.num_workers = num_workers
        self.seed = seed
        self.expand_flow = build_expand_flow()

    def expand_once(self, operator, pop, father, context):
        """One reference `evolve_algorithm` (context="expand") or `get_algorithm` (context="init") call."""
        shared = {"mcts": self, "operator": operator, "pop": pop, "father": father, "context": context,
                  "attempt": 0, "n_regenerations": 0,
                  "max_attempts": MAX_EXPANSION_ATTEMPTS if context == "expand" else MAX_INIT_ATTEMPTS}
        self.expand_flow.run(shared)
        return shared.get("offspring")

    def _expansion_pool(self, cur, operator):
        """Programs an operator may draw parents from; None when the reference skips the expansion."""
        if operator == "s1":
            path, node = [], cur
            while node is not self.tree.root:
                path.append(node.raw_info)
                node = node.parent
            path = population_management_s1(path)
            return None if len(path) == 1 else path
        if operator == "e1":
            return [random.choice(child.subtree).raw_info for child in self.tree.root.children]
        return list(self.nodes_set)

    def expand_node(self, cur, operators):
        """Apply `operators` at `cur`: generate/evaluate in parallel, then update the tree in order."""
        jobs = [(op, pool) for op in operators if (pool := self._expansion_pool(cur, op)) is not None]
        offsprings = parallel_map(lambda job: self.expand_once(job[0], job[1], cur.raw_info, "expand"),
                                  jobs, self.num_workers)
        for (op, _), offspring in zip(jobs, offsprings):
            self._apply(cur, op, offspring)

    def _apply(self, cur, operator, offspring):
        if offspring is None or offspring["objective"] == float("inf"):
            return
        if operator == "e1" and cur is self.tree.root and any(
                child.raw_info["objective"] == offspring["objective"] for child in cur.children):
            return
        self.nodes_set = population_management(self.nodes_set + [offspring], self.pop_size)
        self.tree.add_child(cur, offspring)

    def setup(self, evaluator, budget, recorder):
        self.evaluator = evaluator
        self.evals = Budget(self.max_evaluations if budget is None else budget)
        self.recorder = recorder
        self.tree = MCTS(**self.tree_params)
        self.nodes_set = []

    def build_flow(self):
        """Return (start node, shared dict) of the top-level flow."""
        initialize, search = Initialize(), Search()
        initialize >> search
        return initialize, {"mcts": self}

    def summary_extra(self):
        return {"elite": [ind["objective"] for ind in self.nodes_set]}

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        random.seed(self.seed)
        self.setup(evaluator, budget, RunRecorder(str(self), out_dir, verbose))
        return run_method_flow(*self.build_flow(), self.recorder, self.llm, self.summary_extra)
