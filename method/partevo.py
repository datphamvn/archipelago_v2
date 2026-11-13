"""PartEvo (Partition to Evolve: niching-enhanced evolution) as a PocketFlow workflow.

Derived from: method/eoh.py (thought + code individuals; there is no upstream CO-Bench wrapper).
Reference:    Hu & Zhang, NeurIPS 2025 (Sec. 3, Appendix B.1 Table 8, C, D, E) and
              submodules/PartEvo/src/PartEvo/methods/partevo/{partevo.py,partevo_evolution.py,
              partevo_interface_EC_multiprocess.py,individual_cluster.py,partevo_summarizer.py,partevo_monitor.py,
              util.py} with the settings of submodules/PartEvo/examples/*/partevo_run.py.

Paper settings (Table 8): N=16 individuals, K=4 niches, m=2 parents per operator and niche, k=2 cooperating niches,
external archive E=40, LLM temperature 1, 500 sampled algorithms. Run scripts: branch novelty 30%, operators
(RE, CN, SE, LGE) each applied with probability 1, code-similarity features, K-means.

Kept from the reference:
- Init: batches of 3 samples, each prompted with the thoughts of the valid individuals so far ("differs from the
  existing algorithms by at least 30%"), until N valid individuals or 3N samples; the best N are kept.
- Niches: Code Similarity Vectors (CodeBLEU S = 0.5 syntax + 0.5 dataflow, symmetrized), standardized and reduced
  with PCA (up to 10 components), clustered by K-means into K niches; each niche keeps its initial size.
- Each generation: the Summarizer updates the summary from up to 10 archive entries sampled evenly by rank; then,
  in order, every operator (applied with its probability) runs in every niche:
  RE: m parents, each with a Reviewer reflection; CN: m parents, each crossed with one representative from each of
  k other randomly chosen niches; SE: m parents with the archive's thoughts and the summary; LGE: every member with
  the niche best and the global best (taken at the start of the generation). After each operator the valid
  offspring join their parent's niche and the archive, and each niche is cut back to its size by roulette-wheel
  selection without replacement (weights max + 1 - objective).
- The reference prompts (Appendix D, partevo_evolution.py, summarizer, monitor); up to 5 LLM calls to extract a
  {thought} and code.

Changes for CO-Bench:
- objective = -round(dev_score, 8); a program that fails on every dev instance is invalid and never registered.
- The task is the CO-Bench problem description with the solve template and the timeout hint; the function is
  `solve(**kwargs)` returning the template's dict. Thought and code are extracted like EoH (brace before a code
  block) instead of the reference regex `import.*return`, which cuts whole programs.
- Parent selection follows the paper (elite-preserving: the niche best plus m-1 by roulette wheel without
  replacement); `parent_selection: roulette` gives the released code (roulette only).
- Options for CO-Bench's score scale, off by default: the reference weights max + 1 - objective are nearly uniform on
  scores in [0, 1] (0.31/0.26/0.22/0.21 on Crew scheduling, where the best program left its niche), while the
  reference problems' objectives span orders of magnitude. `selection_weights: rank` uses 1 / rank (the released
  code's unused `rank_based_selection`, ranked best first) for parents and trimming; `niche_management:
  elite_roulette` always keeps each niche's best when trimming.
- CodeBLEU is computed on code, as in the paper and LLM4AD (the released code compares the thoughts).
- A reflection is the first balanced {...} group: the reference's first-brace match cut JSON-style suggestions
  after their first nested object (709 of the response's characters on Crew scheduling).
- K is capped by the number of initial individuals and k by K - 1 (the reference fails); the reference's keyword
  tags for the initial individuals are skipped (they are only logged).
- Budget counts attempts, like upstream step() calls: every init sample and every offspring costs one unit, also
  when generation fails. A budget that ends mid-operator truncates its batch. budget: null runs the paper's 500.
- Workflow:   InitBatch >> BuildNiches >> Summarize >> ApplyOperator,  InitBatch -"more"-> InitBatch,
              ApplyOperator -"next_operator"-> ApplyOperator,  ApplyOperator -"next_generation"-> Summarize
  Per RE offspring: Reflect >> Generate >> Evaluate >> Register
  Per offspring:    Generate >> Evaluate >> Register,  Generate -"failed"-> Register
  The samples of one init batch, and the offspring of one operator across all niches, read the same state and run
  `num_workers` at a time, as in the reference; batches and operators stay sequential.
"""
import random
import re

import numpy as np
from pocketflow import Flow, Node

from method.core.workflow import (TIMEOUT_HINT, Budget, MethodResult, RunRecorder, evaluate_code, parallel_map,
                                  run_method_flow)
from method.eoh import extract

MAX_GENERATION_ATTEMPTS = 5
INIT_BATCH_SIZE = 3
SUMMARY_SAMPLE_SIZE = 10
OPERATORS = ("re", "cn", "se", "lge")


class Prompts:
    """Reference prompts (partevo_evolution.py, partevo_summarizer.py, partevo_monitor.py) for `solve(**kwargs)`."""

    def __init__(self, problem_description, timeout, branch_novelty):
        self.task = f"{problem_description}\n{TIMEOUT_HINT.format(timeout=timeout)}"
        self.branch_novelty = branch_novelty

    @staticmethod
    def _implement(runnable=True):
        return (f"Next, implement it in Python as a {'runnable ' if runnable else ''}function named 'solve'. "
                "This function should accept 1 input(s): '**kwargs'. It should return 1 output(s): 'a dict as "
                "specified in the solve template'. The solve function receives one problem instance as keyword "
                "arguments, as described in the template. \n")

    def init(self, population):
        if population:
            cue = (f"Experts have proposed {len(population)} algorithms to solve this problem. The ideas for these "
                   "algorithms are as follows:")
            task = f"Please create a new algorithm that differs from the existing algorithms by at least {self.branch_novelty}%."
        else:
            cue = ""
            task = "Based on your expertise, please create a novel and efficient algorithm to solve this problem."
        ideas = "".join(f"No.{i + 1} algorithm's idea is : \n{ind['algorithm']}\n" for i, ind in enumerate(population))
        return (f"You and a group of experts are working on a task:' {self.task}'\n{cue}{ideas}{task}"
                " First, describe your concept for the new algorithm and its main steps in as few words as possible "
                "while ensuring clarity. The description must be enclosed in braces. " + self._implement()
                + "Do not include any comments in the code.")

    def reflection(self, ind):
        return (f"An intelligent agent is currently executing the following design task: \"{self.task}\" \n "
                f"The agent has designed an algorithm with the following ideas and code: {ind['algorithm']}\n"
                f"{ind['code']}\n"
                "Based on your understanding and knowledge of this design task, please provide targeted suggestions "
                "for the current algorithm to guide the agent in improving it."
                "Please return your final suggestions in curly braces so that the agent can interpret your advice.")

    def _tail(self):
        return ("First, describe your concept for the new algorithm and its main steps as succinctly as possible while "
                "ensuring clarity. The description must be enclosed in braces. " + self._implement()
                + "You can understand the inputs and outputs based on the current algorithm's code. "
                "Do not include any comments in the code.")

    def re(self, ind, reflection):
        prompt = (f"You are an algorithm design expert. An intelligent agent is currently executing the following "
                  f"design task: \"{self.task}\" \n The agent has designed an algorithm with the following ideas and "
                  f"code: {ind['algorithm']}\n{ind['code']}\n")
        if reflection:
            prompt += ("\nAn expert has provided some suggestions for this algorithm. You can decide whether to "
                       "incorporate the expert's feedback, and then create a new algorithm that differs from the given "
                       f"one but motivated by it.\n The suggestion is:{reflection}")
        else:
            prompt += "\nPlease help me create a new algorithm that is different from the given one but motivated by it.\n"
        return prompt + self._tail()

    def cn(self, main, cooperators):
        algorithms = "".join(f"The No.{i + 1} algorithm and the corresponding code are: \n{ind['algorithm']}\n"
                             f"{ind['code']}\n" for i, ind in enumerate([main] + cooperators))
        return (f"You are an algorithm design expert, currently collaborating with other experts on the following "
                f"task: '{self.task}'\n"
                f"Experts have designed {len(cooperators) + 1} algorithms with their corresponding codes as follows:\n"
                f"{algorithms}\n"
                "Please take Algorithm No. 1 as the main framework and try to incorporate the characteristics of the "
                "other algorithms into it to create a better algorithm.\n" + self._tail())

    def se(self, ind, archive, summary):
        ideas = "".join(f"No. {i + 1} algorithm is:\n{sol['algorithm']}\n" for i, sol in enumerate(archive))
        summary_text = (f"Based on the validation of various algorithms for this problem, I have summarized the "
                        f"following insights: {summary}\n") if summary else ""
        return (f"You are an algorithm design expert, currently collaborating with other experts on the following "
                f"task: '{self.task}'\n"
                f"Currently, {len(archive)} algorithms have been explored for this problem, with their effectiveness "
                f"decreasing from No. 1 to No. {len(archive)}. The concepts for these methods are as follows:\n{ideas}"
                f"{summary_text}"
                "Please analyze the summary and then modify the following algorithm to create a more promising "
                "solution for this problem. The thoughts and code for the algorithm to be modified are as follows:\n"
                f"{ind['algorithm']}\n{ind['code']}\n" + self._tail())

    def lge(self, ind, niche_best, global_best):
        local = "" if ind["code"] == niche_best["code"] else (
            "During the iterations in your cluster, a better-performing algorithm appeared, and its idea and code are "
            f"as follows:\n{niche_best['algorithm']}\n{niche_best['code']}\n")
        return (f"You are an algorithm design expert, currently collaborating with other experts on the following "
                f"task: '{self.task}'.\n"
                "Experts are divided into several groups, with each group responsible for the development of a "
                "specific algorithm cluster. Each cluster incorporates different techniques while maintaining its own "
                "framework to explore diverse algorithms. "
                "On your algorithm cluster, after several iterations, the current algorithm (idea and the "
                f"corresponding code) is:\n{ind['algorithm']}\n{ind['code']}\n{local}"
                "In addition, among all the algorithms tested (including those from other clusters), the "
                f"best-performing algorithm's idea and code are as follows:\n{global_best['algorithm']}\n"
                f"{global_best['code']}\n"
                "Using the above information and adhering to the core framework of the current algorithm, please "
                "suggest potential improvements to enhance its performance in solving this problem.\n"
                "First, briefly describe your concept for the new algorithm and its main steps. The description must "
                "be enclosed in braces. " + self._implement(runnable=False) + "Do not include any comments in the code.")

    def summary(self, sampled, old_summary):
        ideas = "".join(f"Algorithm No. {i + 1} has an objective function value of {sol['obj']}, and its idea is:\n"
                        f"{sol['algorithm']}\n" for i, sol in enumerate(sampled))
        head = ("You are the person responsible for recording the progress of the experts' research. Some experts are "
                f"working on the following task: '{self.task}'\n")
        ranking = (f"ranging from No. 1 to No. {len(sampled)}, with performance gradually declining "
                   "(the smaller the objective function value, the better the performance).\n")
        if old_summary:
            return (f"{head}Based on previous design methods, we have the following summary:\n{{{old_summary}}}\n"
                    f"Experts have now explored an additional {len(sampled)} algorithms to tackle this problem, "
                    f"{ranking}{ideas}\n"
                    "Please review the previous experiences and the current algorithms, analyzing which techniques "
                    "within the algorithms are effective in solving this problem and which are not. Finally, summarize "
                    "both the effective and ineffective techniques, and update the previous summary accordingly. "
                    "Please ensure that the summary you provide is enclosed in braces. ")
        return (f"{head}Experts have proposed {len(sampled)} algorithms to solve the problem, {ranking}{ideas}\n"
                "Please review these algorithms, analyzing which techniques within the algorithms are effective in "
                "solving this problem and which are not. Finally, summarize both the effective and ineffective "
                "techniques, providing a concise yet clear summary to record the experts' progress. "
                "Please ensure that the summary you provide is enclosed in braces. ")


class ExternalArchive:
    """Reference `util.ExternalSet`: the `size` best valid individuals, sorted by objective (ascending)."""

    def __init__(self, size):
        self.size = size
        self.solutions = []

    def add(self, ind):
        self.solutions = sorted(self.solutions + [ind], key=lambda s: s["obj"])[:self.size]

    def best(self):
        return self.solutions[0]

    def sample_for_summary(self, n=SUMMARY_SAMPLE_SIZE):
        if len(self.solutions) < n:
            return list(self.solutions)
        step = len(self.solutions) / n
        return [self.solutions[int(i * step)] for i in range(n)]


def selection_weights(objs, weighting):
    """`reference`: max + 1 - objective (released code); `rank`: 1 / rank with rank 1 for the lowest objective."""
    if weighting == "reference":
        return np.clip(objs.max() + 1 - objs, 1e-6, None)
    ranks = np.empty(len(objs))
    ranks[np.argsort(objs, kind="stable")] = np.arange(1, len(objs) + 1)
    return 1.0 / ranks


def roulette_select(population, m, elite, weighting="reference"):
    """Roulette wheel without replacement; with `elite`, the best is always chosen."""
    if m >= len(population):
        return list(population)
    objs = np.array([ind["obj"] for ind in population])
    weights = selection_weights(objs, weighting)
    chosen = []
    if elite:
        best = int(np.argmin(objs))
        chosen.append(best)
        weights[best] = 0.0
        m -= 1
    if m > 0:
        chosen += list(np.random.choice(len(population), size=m, replace=False, p=weights / weights.sum()))
    return [population[i] for i in chosen]


def code_similarity_features(codes):
    """Code Similarity Vectors (paper Appendix E.1): rows of the symmetrized CodeBLEU matrix, standardized, PCA."""
    from codebleu import calc_codebleu
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    n = len(codes)
    similarity = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            result = calc_codebleu([codes[i]], [codes[j]], lang="python", weights=(0.25, 0.25, 0.25, 0.25),
                                   tokenizer=None)
            similarity[i, j] = 0.5 * result["syntax_match_score"] + 0.5 * result["dataflow_match_score"]
    similarity = (similarity + similarity.T) / 2
    features = StandardScaler().fit_transform(similarity)
    return PCA(n_components=min(10, n, features.shape[1])).fit_transform(features)


def outermost_braces(response):
    match = re.search(r"\{(.*)\}", response, re.DOTALL)
    return match.group(1).strip() if match else None


def first_brace_group(response):
    """Content of the first balanced {...} group, or None."""
    start = response.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(response)):
        depth += {"{": 1, "}": -1}.get(response[i], 0)
        if depth == 0:
            return response[start + 1:i].strip()
    return None


# ── per-offspring nodes ───────────────────────────────────────────────────────

class Reflect(Node):
    def prep(self, shared):
        return shared["partevo"], shared["parent"]

    def exec(self, prep_res):
        partevo, parent = prep_res
        return first_brace_group(partevo.llm(partevo.prompts.reflection(parent))) or ""

    def post(self, shared, prep_res, reflection):
        partevo, parent = prep_res
        shared["reflection"] = reflection
        shared["prompt"] = partevo.prompts.re(parent, reflection)


class Generate(Node):
    def prep(self, shared):
        return shared["partevo"].llm, shared["prompt"]

    def exec(self, prep_res):
        llm, prompt = prep_res
        for _ in range(MAX_GENERATION_ATTEMPTS):
            algorithm, code = extract(llm(prompt))
            if algorithm and code:
                return code[0], algorithm[0]
        return None

    def post(self, shared, prep_res, result):
        if result is None:
            shared["code"] = shared["algorithm"] = None
            return "failed"
        shared["code"], shared["algorithm"] = result


class Evaluate(Node):
    def prep(self, shared):
        return shared["partevo"].evaluator, shared["code"]

    def exec(self, prep_res):
        return evaluate_code(*prep_res)

    def post(self, shared, prep_res, evaluation):
        shared["evaluation"] = evaluation


class Register(Node):
    def post(self, shared, prep_res, exec_res):
        partevo, evaluation = shared["partevo"], shared.get("evaluation")
        valid = evaluation is not None and not evaluation.failed
        parent = shared.get("parent")
        shown = shared.get("shown", [parent] if parent else [])
        individual = {"code": shared["code"], "algorithm": shared["algorithm"],
                      "obj": -round(evaluation.score, 8) if valid else None,
                      "niche": parent["niche"] if parent else None}
        partevo.recorder.record(shared["operator"], shared["code"], evaluation,
                                parent_codes=list(dict.fromkeys(ind["code"] for ind in shown)),
                                objective=individual["obj"], niche=individual["niche"],
                                reflection=shared.get("reflection"))
        shared["individual"] = individual if valid else None


def build_offspring_flow(reflect):
    generate, evaluate, register = Generate(), Evaluate(), Register()
    generate >> evaluate >> register
    generate - "failed" >> register
    if not reflect:
        return Flow(start=generate)
    reflection = Reflect()
    reflection >> generate
    return Flow(start=reflection)


# ── top-level nodes ───────────────────────────────────────────────────────────

class InitBatch(Node):
    """One reference initialization batch: up to 3 samples prompted with the current population's thoughts."""

    def prep(self, shared):
        return shared["partevo"]

    def exec(self, partevo):
        prompt = partevo.prompts.init(partevo.population)
        n = partevo.budget.claim_up_to(min(INIT_BATCH_SIZE, partevo.init_attempts_limit - partevo.init_attempts))
        partevo.init_attempts += n
        return partevo.run_batch([{"operator": "init", "prompt": prompt}] * n)

    def post(self, shared, partevo, offspring):
        population = partevo.population + [ind for ind in offspring if ind is not None]
        partevo.population = sorted(population, key=lambda ind: ind["obj"])[:partevo.pop_size]
        if partevo.budget.remaining == 0:
            return "done" if not partevo.population else None
        if len(partevo.population) < partevo.pop_size and partevo.init_attempts < partevo.init_attempts_limit:
            return "more"
        if not partevo.population:
            raise RuntimeError("PartEvo initialization produced no valid algorithm.")


class BuildNiches(Node):
    def prep(self, shared):
        return shared["partevo"]

    def exec(self, partevo):
        from sklearn.cluster import KMeans
        population = partevo.population
        n_niches = min(partevo.n_niches, len(population))
        if n_niches == 1:
            return np.zeros(len(population), dtype=int)
        features = code_similarity_features([ind["code"] for ind in population])
        return KMeans(n_clusters=n_niches, random_state=partevo.seed, n_init=10).fit(features).labels_

    def post(self, shared, partevo, labels):
        partevo.niches = []
        for niche_id in sorted(set(int(label) for label in labels)):
            members = [ind for ind, label in zip(partevo.population, labels) if label == niche_id]
            for ind in members:
                ind["niche"] = len(partevo.niches)
            partevo.niches.append({"size": len(members), "population": members})
        for ind in partevo.population:
            partevo.archive.add(ind)
        if partevo.recorder.verbose:
            print(f"[PartEvo] {len(partevo.niches)} niches of sizes {[n['size'] for n in partevo.niches]}", flush=True)
        if partevo.budget.remaining == 0:
            return "done"


class Summarize(Node):
    def prep(self, shared):
        return shared["partevo"]

    def exec(self, partevo):
        prompt = partevo.prompts.summary(partevo.archive.sample_for_summary(), partevo.summary)
        for _ in range(MAX_GENERATION_ATTEMPTS):
            summary = outermost_braces(partevo.llm(prompt))
            if summary is not None:
                return summary
        return ""

    def post(self, shared, partevo, summary):
        partevo.summary = summary
        partevo.global_best = partevo.archive.best()
        shared["operator_index"] = 0


class ApplyOperator(Node):
    """Run one operator in every niche, register the valid offspring, then manage each niche."""

    def prep(self, shared):
        return shared["partevo"], shared["partevo"].operators[shared["operator_index"]]

    def exec(self, prep_res):
        partevo, operator = prep_res
        if np.random.rand() >= partevo.operator_weights[operator]:
            return []
        jobs = partevo.operator_jobs(operator)
        return partevo.run_batch(jobs[:partevo.budget.claim_up_to(len(jobs))])

    def post(self, shared, prep_res, offspring):
        partevo = prep_res[0]
        for ind in offspring:
            if ind is not None:
                partevo.niches[ind["niche"]]["population"].append(ind)
                partevo.archive.add(ind)
        for niche in partevo.niches:
            if len(niche["population"]) > niche["size"]:
                niche["population"] = roulette_select(niche["population"], niche["size"],
                                                      elite=partevo.elite_management,
                                                      weighting=partevo.selection_weights)
        if partevo.budget.remaining == 0:
            return "done"
        shared["operator_index"] += 1
        if shared["operator_index"] < len(partevo.operators):
            return "next_operator"
        partevo.generation += 1
        if partevo.recorder.verbose:
            print(f"[PartEvo] generation {partevo.generation}: best objective={partevo.archive.best()['obj']}",
                  flush=True)
        return "next_generation"


class PartEvo:
    def __str__(self):
        return "PartEvo"

    def __init__(self, problem_description, timeout, llm, pop_size, n_niches, m, k, archive_size, operators,
                 operator_weights, parent_selection, niche_management, selection_weights, branch_novelty, max_samples,
                 num_workers, seed):
        if not set(operators) <= set(OPERATORS) or len(operators) != len(operator_weights):
            raise ValueError(f"operators must be a subset of {OPERATORS} with one weight each, got {operators} / "
                             f"{operator_weights}")
        if not all(0 <= w <= 1 for w in operator_weights) or not any(operator_weights):
            raise ValueError(f"operator_weights are probabilities in [0, 1], at least one > 0, got {operator_weights}")
        for name, value in (("parent_selection", parent_selection), ("niche_management", niche_management)):
            if value not in ("elite_roulette", "roulette"):
                raise ValueError(f"{name} must be elite_roulette or roulette, got {value!r}")
        if selection_weights not in ("reference", "rank"):
            raise ValueError(f"selection_weights must be reference or rank, got {selection_weights!r}")
        if min(pop_size, n_niches, m, k, archive_size) < 1:
            raise ValueError("pop_size, n_niches, m, k and archive_size must be >= 1")
        self.prompts = Prompts(problem_description, timeout, branch_novelty)
        self.llm = llm
        self.pop_size = pop_size
        self.n_niches = n_niches
        self.m = m
        self.k = k
        self.archive_size = archive_size
        self.operators = list(operators)
        self.operator_weights = dict(zip(operators, operator_weights))
        self.elite_parent = parent_selection == "elite_roulette"
        self.elite_management = niche_management == "elite_roulette"
        self.selection_weights = selection_weights
        self.max_samples = max_samples
        self.init_attempts_limit = 3 * pop_size
        self.num_workers = num_workers
        self.seed = seed
        self.reflect_flow = build_offspring_flow(reflect=True)
        self.sample_flow = build_offspring_flow(reflect=False)

    def run_batch(self, jobs):
        """Generate, evaluate, and record one offspring per job, `num_workers` at a time; keep the job order."""
        def run_one(job):
            shared = {"partevo": self, **job}
            (self.reflect_flow if job["operator"] == "re" else self.sample_flow).run(shared)
            return shared["individual"]

        return parallel_map(run_one, jobs, self.num_workers)

    def select_parents(self, niche, m):
        return roulette_select(niche["population"], min(m, niche["size"]), elite=self.elite_parent,
                               weighting=self.selection_weights)

    def operator_jobs(self, operator):
        """One job per parent in every niche (reference `get_algorithm`): prompts read the current niches."""
        jobs = []
        if operator == "cn" and len(self.niches) == 1:
            return jobs
        for niche_id, niche in enumerate(self.niches):
            if operator == "lge":
                niche_best = min(niche["population"], key=lambda ind: ind["obj"])
                for parent in niche["population"]:
                    jobs.append({"operator": operator, "parent": parent,
                                 "shown": [parent, niche_best, self.global_best],
                                 "prompt": self.prompts.lge(parent, niche_best, self.global_best)})
                continue
            parents = self.select_parents(niche, self.m)
            if operator == "re":
                jobs += [{"operator": operator, "parent": parent} for parent in parents]
            elif operator == "se":
                jobs += [{"operator": operator, "parent": parent,
                          "prompt": self.prompts.se(parent, self.archive.solutions, self.summary)}
                         for parent in parents]
            elif operator == "cn":
                others = [n for i, n in enumerate(self.niches) if i != niche_id]
                partners = random.sample(others, min(self.k, len(others)))
                cooperators = [self.select_parents(partner, 1)[0] for partner in partners]
                jobs += [{"operator": operator, "parent": parent, "shown": [parent] + cooperators,
                          "prompt": self.prompts.cn(parent, cooperators)} for parent in parents]
        return jobs

    def run(self, evaluator, budget=64, out_dir=None, verbose=True) -> MethodResult:
        budget = self.max_samples if budget is None else budget
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.evaluator = evaluator
        self.budget = Budget(budget)
        self.recorder = RunRecorder(str(self), out_dir, verbose)
        self.population = []
        self.init_attempts = 0
        self.niches = []
        self.archive = ExternalArchive(self.archive_size)
        self.summary = ""
        self.global_best = None
        self.generation = 0

        init, build, summarize, apply = InitBatch(), BuildNiches(), Summarize(), ApplyOperator()
        init >> build >> summarize >> apply
        init - "more" >> init
        apply - "next_operator" >> apply
        apply - "next_generation" >> summarize
        return run_method_flow(init, {"partevo": self}, self.recorder, self.llm, lambda: {
            "niches": [sorted(ind["obj"] for ind in niche["population"]) for niche in self.niches],
            "archive": [sol["obj"] for sol in self.archive.solutions],
            "summary": self.summary,
            "generations": self.generation,
        })
