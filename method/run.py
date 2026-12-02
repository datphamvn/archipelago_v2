"""Run one method on one CO-Bench task from a YAML config in config/.

    .venv/bin/python -m method.run eoh                                   # config/eoh.yaml (+ config/base.yaml)
    .venv/bin/python -m method.run eoh --set task="Aircraft landing" --set budget=null
    .venv/bin/python -m method.run funsearch --set params.num_samplers=8 --set llm.temperature=1.0
    .venv/bin/python -m method.run archipelago --set params.topology=broadcast   # EoH + FunSearch + MCTS-AHD islands
    .venv/bin/python -m method.run path/to/my_config.yaml
"""
import argparse
import json
import re
import time
from pathlib import Path

import yaml

from evaluation import get_data
from method import METHODS
from method.config import build_evaluator, build_llm, build_method, load_config, resolve_config_path


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help=f"config name in config/ ({', '.join(METHODS)}) or a YAML path")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override an existing key, e.g. budget=null or params.num_samplers=8")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    data = get_data(cfg["task"], src_dir=cfg["src_dir"])
    evaluator = build_evaluator(cfg, data)
    llm = build_llm(cfg)
    method = build_method(cfg, data.problem_description, llm)

    config_name = resolve_config_path(args.config).stem
    run_name = f"{time.strftime('%Y%m%d-%H%M%S')}-seed{cfg['seed']}"
    out_dir = Path(cfg["out"]) / slug(cfg["task"]) / config_name / run_name
    out_dir.mkdir(parents=True)   # two runs must never share a folder
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Running {method} on {cfg['task']!r}: budget={cfg['budget']} eval_workers={evaluator.num_workers} "
          f"model={llm.model} -> {out_dir}\nparams={json.dumps(cfg['params'])}", flush=True)
    try:
        result = method.run(evaluator, budget=cfg["budget"], out_dir=out_dir)
    finally:
        evaluator.close()

    print(json.dumps({"method": str(method), "task": cfg["task"], "dev_score": result.dev_score,
                      "test_score": result.test_score, **result.summary}, indent=2))


if __name__ == "__main__":
    main()
