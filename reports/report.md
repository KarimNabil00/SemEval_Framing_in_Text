# Course project report

Draft structure. Numbers in `results/` are the source of truth; regenerate the
tables rather than typing them by hand.

1. **Task and data** — ST1 definition, 14 frames + `None`, corpus statistics,
   annotation conventions (`-` vs empty field, offsets with CRLF/BOM).
2. **Related work** — SemEval-2023 Task 3 framing, media framing detection,
   multi-label text classification, context-aware paragraph classification.
3. **Method** — TF-IDF baseline; XLM-R base; context ladder
   (paragraph → title → neighbours); document-level auxiliary loss;
   per-label thresholds tuned on OOF.
4. **Experimental setup** — document-grouped 5-fold CV, metrics (official
   scorer), hyperparameters, hardware (Colab/Kaggle), seeds.
5. **Results** — CV table, per-label table, ablation, error analysis
   (confusions, rare classes, frameless calibration).
6. **Discussion** — what context buys, where the model fails, `None`
   calibration, data-size limits.
7. **Conclusion and future work** — multilingual extension, external
   pretraining on `copenlu/mm-framing`, ensembling.
8. **Team contributions.**

## Figures

- label distribution (train),
- context ablation bar chart,
- per-label F1,
- confusion between frequent frames,
- threshold vs micro-F1 curve.

## Tables

- dataset statistics,
- experiment registry (`results/experiments.csv`),
- leaderboard history (`results/leaderboard.csv`),
- per-label metrics (`results/final/per_label.csv`).
