"""Wrapper around the organisers' scorer (run it, don't reimplement it).

The scorer has two output modes:

* default (``-o`` omitted): logs ``micro-F1=...\\tmacro-F1=...``
* ``-o``: prints a bare ``micro\\tmacro`` line, which is what Codabench reads

This wrapper accepts both so it works whichever way it is invoked.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_LABELLED = re.compile(r"micro-F1=([0-9.]+)\s+macro-F1=([0-9.]+)")
_BARE = re.compile(r"^([0-9.]+)\t([0-9.]+)\s*$", re.MULTILINE)


def run_official_scorer(
    scorer_path: str | Path,
    *,
    gold_path: str | Path,
    pred_path: str | Path,
    frames_path: str | Path,
) -> dict[str, float]:
    """Run ``scorer-subtask-1.py -o`` and parse its micro/macro output."""
    command = [
        sys.executable,
        str(scorer_path),
        "-g",
        str(gold_path),
        "-p",
        str(pred_path),
        "-f",
        str(frames_path),
        "-o",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Official scorer failed with exit code {completed.returncode}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    output = completed.stdout

    match = _LABELLED.search(output)
    if match:
        micro, macro = match.group(1), match.group(2)
    else:
        bare = _BARE.search(output)
        if not bare:
            raise RuntimeError(
                "Could not parse scorer output.\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
        micro, macro = bare.group(1), bare.group(2)

    return {
        "micro_f1": float(micro),
        "macro_f1": float(macro),
        "returncode": completed.returncode,
    }
