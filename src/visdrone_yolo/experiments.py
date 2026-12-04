"""Resolve named experiments from configs/experiments.yaml into Ultralytics train kwargs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from visdrone_yolo.paths import CONFIGS_DIR, ROOT_DIR, RUNS_DIR

EXPERIMENTS_FILE: Path = CONFIGS_DIR / "experiments.yaml"

# Keys that document an experiment but are not Ultralytics training arguments.
METADATA_KEYS = {"name", "notes", "hypothesis", "base", "overrides"}
# Keys consumed by later pipeline stages (architecture swaps, tiled inference) rather than model.train().
PIPELINE_KEYS = {"p2_head", "transfer_layers", "sahi_slice_size", "sahi_overlap", "wbf_iou_thr"}


def _iter_entries(node: Any):
    """Yield every experiment dict (anything with a 'name') nested anywhere in the YAML tree."""
    if isinstance(node, dict):
        if "name" in node:
            yield node
        else:
            for value in node.values():
                yield from _iter_entries(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_entries(item)


def load_experiments(path: Path = EXPERIMENTS_FILE) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return (defaults, {name: raw_entry}) and fail loudly on duplicate names."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = raw.pop("defaults", {})
    entries: dict[str, dict[str, Any]] = {}
    for entry in _iter_entries(raw):
        if entry["name"] in entries:
            raise ValueError(f"Duplicate experiment name in {path.name}: {entry['name']}")
        entries[entry["name"]] = entry
    return defaults, entries


def resolve_experiment(name: str, path: Path = EXPERIMENTS_FILE) -> dict[str, Any]:
    """Flatten an experiment (following 'base' chains) into one settings dict, defaults included."""
    defaults, entries = load_experiments(path)

    def flatten(exp_name: str, seen: tuple[str, ...]) -> dict[str, Any]:
        if exp_name not in entries:
            raise KeyError(f"Unknown experiment '{exp_name}'. Known: {', '.join(sorted(entries))}")
        if exp_name in seen:
            raise ValueError(f"Circular 'base' chain: {' -> '.join(seen + (exp_name,))}")
        entry = entries[exp_name]
        settings = flatten(entry["base"], seen + (exp_name,)) if "base" in entry else {}
        settings.update({k: v for k, v in entry.items() if k not in METADATA_KEYS})
        settings.update(entry.get("overrides", {}))
        return settings

    settings = {**defaults, **flatten(name, ())}
    settings["name"] = name
    return settings


def to_train_kwargs(settings: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Split resolved settings into (model_path, Ultralytics train kwargs, pipeline-only keys)."""
    settings = dict(settings)
    model = str(ROOT_DIR / settings.pop("model"))
    pipeline = {k: settings.pop(k) for k in list(settings) if k in PIPELINE_KEYS}
    settings["data"] = str(ROOT_DIR / settings["data"])
    settings["project"] = str(RUNS_DIR if settings.get("project", "runs") == "runs" else ROOT_DIR / settings["project"])
    return model, settings, pipeline
