# Archipelago

Archipelago is an island model for LLM-based algorithm search on combinatorial optimization problems. Instead of
relying on a single search method, it runs several of them side by side, each on its own island, and lets them
trade their best programs along the way.

The motivation is simple. EoH, FunSearch and MCTS-AHD organise their search in different ways (a population, a
program database, a tree), so they tend to get stuck in different places. A program found on one island is often
what another island needs to move on.

## How it works

Each island is one of the three methods, unmodified and with the settings of its paper. The islands advance in
epochs of a few attempts each. Between epochs they exchange their best programs, and every method takes a migrant
in where it naturally fits: EoH's population, FunSearch's database, or a new branch of the MCTS-AHD tree.

All islands draw from one budget. After each epoch, more of it goes to the islands that pushed the overall best
score further. A fourth island does no search of its own: it shows the LLM the best programs of the other three
and asks for one program that combines them.

A run makes exactly `budget` attempts in total, the same unit as a single method, so the comparison with the
baselines is at equal cost.

## Getting started

After cloning the repository:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
huggingface-cli download CO-Bench/CO-Bench --repo-type dataset --local-dir data
echo "OPENAI_API_KEY=<your key>" > .env
```

The default configuration calls `gpt-6-luna` through the OpenAI API. To use another model or endpoint, change
`llm.model` and `llm.base_url` in `config/base.yaml`; the endpoint has to serve the Responses API.

```bash
# Archipelago: three islands, adaptive budget, synthesis island
.venv/bin/python -m method.run archipelago_merge_frontier --set task="Crew scheduling" --set budget=500

# a single method at the same budget
.venv/bin/python -m method.run eoh --set task="Crew scheduling" --set budget=500
```

Results go to `runs/<task>/<config>/<timestamp>-seed<seed>/`: `summary.json` has the scores, `best.py` the best
program and `samples.jsonl` every attempt. To see where the best program came from, island by island:

```bash
.venv/bin/python -m method.lineage runs/<task>/<config>/<run>
```

The tests need neither an API key nor the data: `.venv/bin/python -m pytest`.

## What is in the repository

- `method/`: Archipelago, and our implementations of EoH, FunSearch, MCTS-AHD, ReEvo, HSEvo and PartEvo, all
  under the same evaluation protocol.
- `config/`: one YAML file per method and per ablation; `base.yaml` holds the shared protocol.
- `agents/`, `evaluation/`: the CO-Bench code, unchanged.
- `submodules/`: the original repositories of the methods, kept for reference.

## Acknowledgement

This repository is built on [CO-Bench](https://github.com/sunnweiwei/CO-Bench) and uses its tasks, data and
evaluators. The original README, which also covers FrontierCO, is in [CO-Bench.md](CO-Bench.md).
