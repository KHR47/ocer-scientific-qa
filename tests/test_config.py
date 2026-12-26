from pathlib import Path

import pytest

from ocer.config import config_from_args, load_config, make_parser

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

SLOTS = {
    "R": ("random", "random"),
    "H": ("unmarked", "unmarked"),
    "A": ("any_negative", "any_negative"),
    "B": ("type_negative", "any_negative"),
    "C": ("any_negative", "support_negative"),
    "D": ("type_negative", "support_negative"),
}


@pytest.mark.parametrize("version", SLOTS)
def test_versions_differ_only_in_name_and_slots(version):
    config = load_config(CONFIGS / f"train_{version}.yaml")
    assert config.pop("version") == version
    slots = config.pop("slots")
    assert slots == dict(zip(("slot1", "slot2"), SLOTS[version]))
    assert config == load_config(CONFIGS / "base.yaml")


def test_learning_rate_is_a_number():
    # YAML reads "2e-5" as text, so the config must write "2.0e-5".
    assert load_config(CONFIGS / "base.yaml")["training"]["learning_rate"] == 2e-5


def test_extends_merges_nested_values(tmp_path):
    (tmp_path / "base.yaml").write_text("a: {x: 1, y: 2}\nb: 3\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\na: {y: 9}\n", encoding="utf-8")
    assert load_config(child) == {"a": {"x": 1, "y": 9}, "b": 3}


def test_shared_arguments():
    base = str(CONFIGS / "base.yaml")
    parser = make_parser("test")
    args = parser.parse_args(["--config", base, "--limit", "20", "--seed", "0"])
    assert (args.limit, args.overwrite) == (20, False)
    assert config_from_args(args)["seed"] == 0
    assert config_from_args(parser.parse_args(["--config", base]))["seed"] == 1
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", base, "--limit", "0"])
