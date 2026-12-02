"""Single source of truth for labels, paths and constants."""

from __future__ import annotations

from pathlib import Path

# The 14 official framing dimensions, in the order used everywhere in this repo.
# The official scorer is order-insensitive, but a single order avoids silent bugs.
LABELS: tuple[str, ...] = (
    "Capacity_and_resources",
    "Crime_and_punishment",
    "Cultural_identity",
    "Economic",
    "External_regulation_and_reputation",
    "Fairness_and_equality",
    "Health_and_safety",
    "Legality_Constitutionality_and_jurisprudence",
    "Morality",
    "Policy_prescription_and_evaluation",
    "Political",
    "Public_opinion",
    "Quality_of_life",
    "Security_and_defense",
)

NUM_LABELS: int = len(LABELS)
LABEL_TO_ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {i: label for label, i in LABEL_TO_ID.items()}

# "No framing" conventions.
# The official scorer maps an EMPTY label list to the synthetic class "None".
# In the released `*-with-paragraphs.txt` files the same thing is written as "-".
NONE_LABEL: str = "None"
NONE_TOKEN: str = "-"

# Labels that may appear in raw annotations but are not part of the task.
IGNORED_LABELS: frozenset[str] = frozenset({"Other"})

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT: Path = REPO_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR: Path = REPO_ROOT / "data" / "processed"
DEFAULT_RUNS_DIR: Path = REPO_ROOT / "runs"
