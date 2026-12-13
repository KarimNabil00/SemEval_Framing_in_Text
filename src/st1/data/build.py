"""Dataset construction: raw release folders -> canonical parquet tables."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from st1.constants import LABEL_TO_ID, LABELS
from st1.data.articles import (
    article_title,
    load_article,
    normalize_ws,
    slice_span,
)
from st1.data.readers import (
    read_annotations_with_paragraphs,
    read_participant,
)

TRAIN_FILE = "subtask-1-annotations-with-paragraphs.txt"
PARTICIPANT_FILE = "subtask-1-participant.txt"
RAW_DIR = "raw-documents"

DATASET_COLUMNS = [
    "doc_id",
    "para_idx",
    "start",
    "end",
    "text",
    "title",
    "labels",
    "n_labels",
    "source",
    "split",
    "is_labeled",
    "offset_ok",
    "text_sha1",
]


@dataclass(frozen=True)
class SourceSpec:
    name: str
    lang: str
    split: str
    root: Path
    kind: str  # "gold" | "participant"


def _text_sha1(text: str) -> str:
    return hashlib.sha1(normalize_ws(text).encode("utf-8")).hexdigest()[:16]


def _find_drop(data_root: Path, prefix: str) -> Path:
    """Find e.g. ``2_training-second-batch-oct-revised`` under a release root."""
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    candidates = [p for p in data_root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not candidates and (data_root / "data").is_dir():
        candidates = [
            p for p in (data_root / "data").iterdir() if p.is_dir() and p.name.startswith(prefix)
        ]
    if not candidates:
        raise FileNotFoundError(f"No folder starting with {prefix!r} under {data_root}")
    if len(candidates) > 1:
        names = sorted(path.name for path in candidates)
        raise ValueError(
            f"Multiple folders start with {prefix!r} under {data_root}: {names}. "
            "Configure the intended release root explicitly instead of guessing."
        )
    return candidates[0]


def resolve_sources(
    data_root: Path,
    lang: str = "EN",
    sources: tuple[str, ...] = ("train", "dev"),
) -> dict[str, SourceSpec]:
    """Resolve only the requested splits.

    The test release is not guaranteed to be mounted as ``3_*``. Callers that
    only need the training split must not be blocked by a missing dev drop.
    """
    unknown = set(sources) - {"train", "dev"}
    if unknown:
        raise ValueError(f"Unknown source(s): {sorted(unknown)}")
    specs: dict[str, SourceSpec] = {}
    if "train" in sources:
        train_root = _find_drop(data_root, "2_") / lang
        specs["train"] = SourceSpec("train", lang, "train", train_root, "gold")
    if "dev" in sources:
        dev_root = _find_drop(data_root, "3_") / lang
        specs["dev"] = SourceSpec("dev", lang, "dev", dev_root, "participant")
    return specs


def _build_gold(spec: SourceSpec) -> pd.DataFrame:
    ann_path = spec.root / TRAIN_FILE
    raw_dir = spec.root / RAW_DIR
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing {TRAIN_FILE} in {spec.root}")

    records = read_annotations_with_paragraphs(ann_path)
    raw_cache: dict[str, str] = {}
    rows = []
    for idx, record in enumerate(records):
        if record.doc_id not in raw_cache:
            raw_cache[record.doc_id] = load_article(raw_dir / record.doc_id)
        article = raw_cache[record.doc_id]
        sliced = normalize_ws(slice_span(article, record.start, record.end))
        text = record.text or sliced
        rows.append(
            {
                "doc_id": record.doc_id,
                "para_idx": idx,
                "start": record.start,
                "end": record.end,
                "text": text,
                "title": article_title(article),
                "labels": list(record.labels),
                "n_labels": len(record.labels),
                "source": spec.name,
                "split": spec.split,
                "is_labeled": True,
                "offset_ok": sliced == normalize_ws(text),
                "text_sha1": _text_sha1(text),
            }
        )
    return pd.DataFrame(rows, columns=DATASET_COLUMNS)


def _build_participant(spec: SourceSpec) -> pd.DataFrame:
    part_path = spec.root / PARTICIPANT_FILE
    raw_dir = spec.root / RAW_DIR
    if not part_path.exists():
        raise FileNotFoundError(f"Missing {PARTICIPANT_FILE} in {spec.root}")

    records = read_participant(part_path)
    raw_cache: dict[str, str] = {}
    rows = []
    for idx, record in enumerate(records):
        if record.doc_id not in raw_cache:
            raw_cache[record.doc_id] = load_article(raw_dir / record.doc_id)
        article = raw_cache[record.doc_id]
        text = slice_span(article, record.start, record.end)
        rows.append(
            {
                "doc_id": record.doc_id,
                "para_idx": idx,
                "start": record.start,
                "end": record.end,
                "text": text,
                "title": article_title(article),
                "labels": [],
                "n_labels": 0,
                "source": spec.name,
                "split": spec.split,
                "is_labeled": False,
                "offset_ok": bool(text.strip()),
                "text_sha1": _text_sha1(text),
            }
        )
    return pd.DataFrame(rows, columns=DATASET_COLUMNS)


def frame_from_participant(participant_path: str | Path, raw_dir: str | Path) -> pd.DataFrame:
    """Build a DataFrame from an unlabelled input file plus its raw documents.

    Used at inference time for both the dev and the final test release, where
    only ``doc_id start end`` is provided.
    """
    participant_path = Path(participant_path)
    raw_dir = Path(raw_dir)
    records = read_participant(participant_path)
    raw_cache: dict[str, str] = {}
    rows = []
    for idx, record in enumerate(records):
        if record.doc_id not in raw_cache:
            raw_cache[record.doc_id] = load_article(raw_dir / record.doc_id)
        article = raw_cache[record.doc_id]
        text = slice_span(article, record.start, record.end)
        rows.append(
            {
                "doc_id": record.doc_id,
                "para_idx": idx,
                "start": record.start,
                "end": record.end,
                "text": text,
                "title": article_title(article),
                "labels": [],
                "n_labels": 0,
                "source": "participant",
                "split": "infer",
                "is_labeled": False,
                "offset_ok": bool(text.strip()),
                "text_sha1": _text_sha1(text),
            }
        )
    return pd.DataFrame(rows, columns=DATASET_COLUMNS)


def build_split(spec: SourceSpec) -> pd.DataFrame:
    if spec.kind == "gold":
        return _build_gold(spec)
    if spec.kind == "participant":
        return _build_participant(spec)
    raise ValueError(f"Unknown source kind: {spec.kind}")


def dataset_stats(df: pd.DataFrame) -> dict:
    labeled = df[df["is_labeled"]]
    label_counts = {
        label: int(labeled["labels"].map(lambda ls, lbl=label: lbl in ls).sum())
        for label in LABELS
    }
    n_paras = len(labeled)
    # Word-length statistics describe the input text, so use every row. On the
    # unlabelled dev/test splits ``labeled`` is empty and would report zeros.
    words = df["text"].map(lambda t: len(str(t).split()))

    stats = {
        "rows": int(len(df)),
        "documents": int(df["doc_id"].nunique()),
        "paragraphs": int(len(df)),
        "labeled_paragraphs": int(n_paras),
        "frameless_paragraphs": int((labeled["n_labels"] == 0).sum()),
        "frameless_rate": float((labeled["n_labels"] == 0).mean()) if n_paras else 0.0,
        "mean_labels_per_paragraph": float(labeled["n_labels"].mean()) if n_paras else 0.0,
        "paragraphs_per_document": {
            "mean": float(len(df) / max(df["doc_id"].nunique(), 1)),
            "median": float(df.groupby("doc_id").size().median()),
            "min": int(df.groupby("doc_id").size().min()),
            "max": int(df.groupby("doc_id").size().max()),
        },
        "words_per_paragraph": {
            "mean": float(words.mean()) if len(words) else 0.0,
            "p50": float(words.quantile(0.50)) if len(words) else 0.0,
            "p90": float(words.quantile(0.90)) if len(words) else 0.0,
            "p99": float(words.quantile(0.99)) if len(words) else 0.0,
            "max": int(words.max()) if len(words) else 0,
        },
        "label_counts": label_counts,
        "duplicate_paragraph_texts": int(df["text_sha1"].duplicated().sum()),
        "offset_mismatches": int((~df["offset_ok"]).sum()),
    }
    return stats


def build_dataset(
    data_root: Path,
    *,
    lang: str = "EN",
    out_dir: Path,
    sources: tuple[str, ...] = ("train", "dev"),
) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = resolve_sources(data_root, lang, sources=tuple(sources))
    built: dict[str, pd.DataFrame] = {}

    for name in sources:
        spec = specs[name]
        df = build_split(spec)
        built[name] = df
        path = out_dir / f"{lang.lower()}_st1_{name}.parquet"
        df.to_parquet(path, index=False)
        (out_dir / f"{lang.lower()}_st1_{name}_stats.json").write_text(
            json.dumps(dataset_stats(df), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return built


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a canonical parquet and restore list-typed label columns."""
    df = pd.read_parquet(path)
    df["labels"] = df["labels"].map(lambda value: list(value) if value is not None else [])
    return df


def label_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """14-column 0/1 frame from the ``labels`` list column."""
    import numpy as np

    matrix = np.zeros((len(df), len(LABELS)), dtype="int8")
    for row_idx, labels in enumerate(df["labels"]):
        for label in labels:
            matrix[row_idx, LABEL_TO_ID[label]] = 1
    return pd.DataFrame(matrix, columns=list(LABELS), index=df.index)


__all__ = [
    "DATASET_COLUMNS",
    "SourceSpec",
    "build_dataset",
    "build_split",
    "dataset_stats",
    "frame_from_participant",
    "label_matrix",
    "load_dataset",
    "resolve_sources",
]
