"""YAML run configs in `config/`: load (with `base:` inheritance and overrides) and build the run objects."""
import copy
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
WORKER_KEY = {"eoh": "num_samplers", "funsearch": "num_samplers", "mcts_ahd": "num_workers", "reevo": "num_workers",
              "hsevo": "num_workers", "partevo": "num_workers", "synthesis": "num_samplers"}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text())
    base = raw.pop("base", None)
    return _deep_merge(_load(path.parent / base), raw) if base else raw


def resolve_config_path(name_or_path) -> Path:
    """`eoh` -> config/eoh.yaml; an existing .yaml path is used as is."""
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml") and path.exists():
        return path
    candidate = CONFIG_DIR / f"{name_or_path}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"No config {name_or_path!r} (looked for {path} and {candidate})")
    return candidate


def load_config(name_or_path, overrides=()) -> dict:
    """Load a config and apply `dotted.key=value` overrides (values parsed as YAML); unknown keys are rejected."""
    cfg = _load(resolve_config_path(name_or_path))
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got {override!r}")
        node = cfg
        *parents, leaf = key.strip().split(".")
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise KeyError(f"Override {key!r}: no section {part!r} in the config")
            node = node[part]
        if leaf not in node:
            raise KeyError(f"Override {key!r}: no key {leaf!r} in the config")
        old, new = node[leaf], yaml.safe_load(value)
        numbers = isinstance(old, (int, float)) and isinstance(new, (int, float))
        if old is not None and new is not None and not numbers and type(old) is not type(new):
            raise ValueError(f"Override {key!r}: {value!r} parses as {type(new).__name__}, the config has "
                             f"{type(old).__name__} (quote strings that contain ': ')")
        node[leaf] = new
    return cfg


def resolve_island(spec) -> dict:
    """An archipelago island `{config: <name>, params: {...}}`: its config with the island's params overrides."""
    if "config" not in spec or set(spec) - {"config", "params"}:
        raise ValueError(f"An island must be {{config: <name>, params: {{...}}}}, got {spec}")
    cfg = load_config(spec["config"])
    overrides = spec.get("params") or {}
    unknown = set(overrides) - set(cfg["params"])
    if unknown:
        raise KeyError(f"Island {spec['config']!r}: unknown params {sorted(unknown)}")
    cfg["params"].update(overrides)
    return cfg


def candidates_in_flight(cfg) -> int:
    """Configured candidates in flight of a run; an archipelago sums its islands."""
    if cfg["method"] == "archipelago":
        return sum(candidates_in_flight(resolve_island(spec)) for spec in cfg["params"]["islands"])
    return cfg["params"][WORKER_KEY[cfg["method"]]]


def build_llm(cfg):
    from method.core import LLMClient
    return LLMClient(**cfg["llm"])


def build_evaluator(cfg, data):
    from method.core import ParallelEvaluator
    from method.core.evaluator import parse_cpu_list
    ev = dict(cfg["evaluator"])
    if ev["cpus"] is not None:
        ev["cpus"] = parse_cpu_list(str(ev["cpus"]))
    return ParallelEvaluator(data, timeout=cfg["timeout"], **ev)


def build_method(cfg, problem_description, llm):
    from method import METHODS
    return METHODS[cfg["method"]](problem_description, timeout=cfg["timeout"], llm=llm, seed=cfg["seed"],
                                  **cfg["params"])
