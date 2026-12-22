"""Compare the gateway's labels with the research repository, reading files only."""

import ast
from pathlib import Path

from gateway.labels import LABELS

REPO_ROOT = Path(__file__).resolve().parents[2]


def _reference_labels() -> tuple[str, ...]:
    source = (REPO_ROOT / "src" / "st1" / "constants.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "LABELS":
            return ast.literal_eval(node.value)
    raise AssertionError("LABELS not found in src/st1/constants.py")


def test_labels_match_reference_in_exact_order():
    assert LABELS == _reference_labels()


def test_there_are_14_unique_labels():
    assert len(LABELS) == len(set(LABELS)) == 14
