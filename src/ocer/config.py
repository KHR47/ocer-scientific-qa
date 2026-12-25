"""YAML configs and the command-line arguments shared by every script."""

import argparse
from pathlib import Path

import yaml


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            value = _merge(merged[key], value)
        merged[key] = value
    return merged


def load_config(path: str | Path) -> dict:
    """Load a YAML file. `extends: other.yaml` is resolved relative to that file."""
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = config.pop("extends", None)
    return _merge(load_config(path.parent / parent), config) if parent else config


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def make_parser(description: str) -> argparse.ArgumentParser:
    """Create a parser with the shared arguments. Scripts add their own to it."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True, help="YAML config file")
    parser.add_argument("--limit", type=_positive_int, help="use only N items (quick test)")
    parser.add_argument("--seed", type=int, help="override the seed in the config")
    parser.add_argument("--overwrite", action="store_true", help="rebuild existing output")
    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    """Load the config named by --config and apply --seed."""
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    return config
