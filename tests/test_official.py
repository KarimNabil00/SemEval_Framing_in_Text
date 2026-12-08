from __future__ import annotations

import pytest

from st1.eval.official import run_official_scorer


def _write_script(path, body: str):
    path.write_text(body, encoding="utf-8")
    return path


def test_official_scorer_propagates_nonzero_exit(tmp_path):
    script = _write_script(
        tmp_path / "scorer.py",
        "import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n",
    )
    with pytest.raises(RuntimeError, match="exit code 3"):
        run_official_scorer(
            script,
            gold_path="gold.tsv",
            pred_path="pred.tsv",
            frames_path="labels.txt",
        )


def test_official_scorer_parses_bare_output(tmp_path):
    script = _write_script(
        tmp_path / "scorer.py",
        "import sys\nsys.stdout.write('0.5123\\t0.4789\\n')\nsys.exit(0)\n",
    )
    result = run_official_scorer(
        script,
        gold_path="gold.tsv",
        pred_path="pred.tsv",
        frames_path="labels.txt",
    )
    assert result["micro_f1"] == pytest.approx(0.5123)
    assert result["macro_f1"] == pytest.approx(0.4789)
    assert result["returncode"] == 0
