# SemEval-2027 Task 9 — Subtask 1: Framing in Text

**A Research Framework for Multi-Label Framing Detection Using Transformer Models, Contextual Representations, and Ensemble Learning**

<p align="center">
  <strong>Natural Language Processing · Multi-Label Classification · Transformers · Nested Cross-Validation · Ensemble Learning</strong>
</p>

Repository: [KarimNabil00/SemEval_Framing_in_Text](https://github.com/KarimNabil00/SemEval_Framing_in_Text)

---

## 1. Project Overview

This project investigates automated framing detection in English news articles as part of **SemEval-2027 Task 9 — Subtask 1**.

The objective is to identify the framing dimensions expressed in individual paragraphs of news articles using multi-label text classification.

The project combines contextual language models, document-level information, duplicate-aware data processing, rigorous evaluation methodologies, and ensemble learning.

The research progresses through four complementary development stages:

1. **Baseline Pipeline:** Establishing an end-to-end framing detection system.
2. **Research Hardening:** Developing a reliable, leakage-aware evaluation methodology.
3. **Submission Pipeline Enhancement:** Improving inference, calibration, validation, and submission packaging.
4. **Experimental Model Zoo:** Investigating additional transformer architectures and ensemble strategies.

The overall goal is to build a reproducible NLP framework that combines reliable experimental evaluation with competitive framing detection performance.

## 2. Task Description

The task focuses on paragraph-level multi-label classification.

Given a paragraph from an English news article, the system predicts which of the 14 framing dimensions are expressed in that paragraph.

A paragraph may:
- Express one framing dimension.
- Express multiple framing dimensions.
- Contain no identifiable framing.

The classification system therefore supports multiple simultaneous labels and an implicit frameless category.

**Task:** SemEval-2027 Task 9 — Subtask 1  
**Language:** English  
**Primary evaluation metrics:** Micro-F1 and Macro-F1

Official task website: https://semeval2027-task9.github.io/

## 3. Dataset Overview

The project uses the English dataset released for SemEval Task 9.

| Dataset characteristic | Value |
|---|---:|
| Training paragraphs | 1,036 |
| Training documents | 96 |
| Development paragraphs | 558 |
| Development documents | 55 |
| Framing dimensions | 14 |
| Frameless training paragraphs | 258 |
| Frameless training percentage | 24.90% |

### Dataset processing

The data processing pipeline includes:

- Dataset auditing and integrity verification.
- Paragraph-level data construction.
- Label normalization.
- Document identification.
- Duplicate-aware document grouping.
- Text preprocessing and normalization.
- Training and inference dataset preparation.

The project also incorporates document-level relationships when constructing evaluation folds, helping ensure that related textual samples are handled consistently.

The dataset itself is not redistributed in this repository.

## 4. Project Development Stages

### Stage 1 — Baseline Kaggle Submission Pipeline

Branch: `opencode-kaggle-submision-pipeline`

This stage established the original end-to-end NLP pipeline.

Its main components include:

- Dataset auditing.
- Data preprocessing and construction.
- Transformer-based model training.
- Multi-label prediction.
- Model evaluation.
- Per-label threshold calibration.
- Inference.
- Kaggle submission generation.

The original framework introduced several model configurations to investigate the effect of different contextual representations.

#### Baseline experiments

| Experiment | Model architecture | Main idea |
|---|---|---|
| E1 | TF-IDF | Traditional machine-learning baseline |
| E2 | XLM-R | Paragraph-level contextual representation |
| E3 | XLM-R | Title-aware representation |
| E4 | XLM-R | Title and neighboring paragraph context |
| E5 | XLM-R | Document-level auxiliary objective |
| E6 | RoBERTa | Context-aware representation |

The initial TF-IDF baseline achieved:

| Metric | Score |
|---|---:|
| Micro-F1 | 0.3468 |
| Macro-F1 | 0.2652 |

#### Official competition result

The project produced an official SemEval Development leaderboard submission.

| Field | Result |
|---|---|
| Team | AlexCode |
| Username | thehobaa |
| Submission ID | 1615 |
| Submission date | 13 December 2026 |
| Micro-F1 | **0.4054** |
| Macro-F1 | **0.3424** |

This result represents the official Development leaderboard evaluation.

---

### Stage 2 — Phase 4.1: Research Hardening

Branch: `phase-4.1-research-hardening`

This stage focused on strengthening the scientific methodology behind model evaluation.

The main contribution was the introduction of a more rigorous evaluation framework that considers document relationships and duplicate-related samples.

#### Main contributions

**1. Dataset integrity analysis**

The research audit identified:

- 96 training documents.
- 93 duplicate-aware clusters.
- 7 shared text hashes.
- 3 clusters containing two documents each.

These findings informed the evaluation splitting strategy.

**2. Duplicate-aware grouping**

Related documents and duplicate textual samples are grouped together during evaluation.

This approach helps prevent closely related samples from appearing in separate training and validation partitions.

**3. Grouped multilabel stratification**

The splitting methodology considers both document groups and label distributions when constructing folds.

**4. Nested cross-validation**

The project uses a 5-fold outer evaluation combined with 3-fold inner cross-validation.

This separates model selection and calibration from final evaluation.

**5. Inner-only threshold calibration**

Per-label prediction thresholds are selected using inner out-of-fold predictions.

Outer validation data is reserved for evaluating the selected configuration.

**6. Cluster-level bootstrap**

Cluster-level bootstrap confidence intervals provide additional information about the uncertainty of evaluation metrics.

**7. Reproducibility**

The evaluation framework records experiment configurations, seeds, model information, and relevant artifacts.

#### Nested cross-validation workflow

```text
                 Training Dataset
                        |
                        v
               Outer Cross-Validation
                  (5 Folds)
                        |
            +-----------+-----------+
            |                       |
            v                       v
       Outer Training          Outer Validation
            |
            v
     Inner Cross-Validation
          (3 Folds)
            |
            v
      Model Selection
            |
            v
      Epoch Selection
            |
            v
     Threshold Calibration
            |
            v
    Train Selected Configuration
            |
            v
     Evaluate on Outer Fold
```

This methodology provides a structured approach to evaluating model generalization while keeping model selection separate from outer-fold evaluation.

---

### Stage 3 — Phase 4.2: Kaggle Submission Pipeline Enhancement

Branch: `phase-4.2-kaggle-submission-final`

This stage strengthened the engineering architecture of the research pipeline, focusing on reliable model inference and submission generation.

#### Main contributions

| Component | Enhancement |
|---|---|
| Inference | Strict input and prediction validation |
| Model artifacts | Model metadata and artifact validation |
| Calibration | Calibration configuration validation |
| Kaggle integration | Automatic input discovery and resolution |
| Submission packaging | Transactional packaging workflow |
| Final model fitting | Structured and staged artifact generation |
| Data protection | Sensitive-data redaction |
| Text processing | Normalization while preserving offsets |

#### Submission workflow

```text
Kaggle Dataset Input
        |
        v
Data Discovery and Audit
        |
        v
Canonical Dataset Construction
        |
        v
Model Evaluation and Selection
        |
        v
Final Model Artifacts
        |
        v
Calibration and Metadata Validation
        |
        v
Participant Data Inference
        |
        v
Prediction TSV Generation
        |
        v
Submission ZIP Packaging
        |
        v
Submission Validation
```

#### Automated validation

The Phase 4.2 implementation achieved the following automated validation results:

- **395 tests passed.**
- Synthetic Kaggle end-to-end smoke test passed.
- All 13 pipeline stages passed in the smoke test.
- Ruff quality checks passed.
- Python compilation checks passed.
- Git diff validation passed.

These checks demonstrate the consistency of the pipeline components and their integration under the tested environment.

---

### Stage 4 — Experimental Model Zoo

Branch: `exp-ensemble-model-zoo`

The Model Zoo expands the experimental scope by investigating additional transformer architectures and probability-based ensemble learning.

The purpose is to compare different pretrained language models and investigate how combining their predictions affects multi-label classification performance.

#### Investigated architectures

| Experiment | Model |
|---|---|
| E2 | XLM-R base |
| E3 | XLM-R with title information |
| E6 | RoBERTa base |
| E8 | RoBERTa-large |
| E9 | ELECTRA-base |

#### Experimental configuration

| Parameter | Configuration |
|---|---|
| Training paragraphs | 1,036 |
| Documents | 96 |
| Duplicate-aware clusters | 93 |
| Outer folds | 5 |
| Inner folds | 3 |
| Random seed | 42 |
| GPU hardware | 2 × Tesla T4 |
| Evaluation | Grouped nested cross-validation |

The Model Zoo uses a dedicated experimental training architecture and a separate ensemble implementation.

This provides a structured environment for comparing different transformer backbones.

## 5. Model Zoo Experimental Results

The following results were obtained from the reported Model Zoo experiment.

### Individual model comparison

| Model | Micro-F1 | Macro-F1 |
|---|---:|---:|
| E2 — XLM-R base | 0.3625 | 0.3271 |
| E3 — XLM-R title | 0.3575 | 0.3230 |
| E6 — RoBERTa base | 0.3612 | 0.3289 |
| E8 — RoBERTa-large | **0.37917** | 0.33753 |
| E9 — ELECTRA-base | 0.2999 | 0.2317 |

### Key observation

RoBERTa-large achieved the strongest individual Micro-F1 and Macro-F1 results among the models reported in this experiment.

Its performance makes it an important reference architecture for subsequent ensemble comparisons.

## 6. Ensemble Learning

The Model Zoo also investigates probability-based ensemble learning.

Instead of relying on one model, ensemble methods combine the predicted probabilities of multiple architectures.

The investigated approaches include:

- Soft voting.
- Weighted soft voting.
- Model subset selection.
- Per-label threshold calibration.
- Inner out-of-fold-based ensemble selection.

### Individual model versus ensemble

| Configuration | Micro-F1 | Macro-F1 |
|---|---:|---:|
| Best individual model — E8 | 0.37917 | 0.33753 |
| Selected ensemble | 0.37595 | **0.34715** |

The ensemble achieved a Macro-F1 of 0.34715, demonstrating the potential benefit of combining complementary model predictions when evaluating performance across multiple framing categories.

The comparison highlights the importance of considering both Micro-F1 and Macro-F1 when evaluating multi-label classification systems.

### Ensemble uncertainty estimation

The reported 95% cluster-bootstrap intervals are:

| Metric | 95% confidence interval |
|---|---|
| Micro-F1 | 0.3449–0.4085 |
| Macro-F1 | 0.3092–0.3735 |

These intervals describe the uncertainty around the ensemble's reported performance.

## 7. Consolidated Experimental Results

The project has explored several stages of model development and evaluation.

| Experiment | Micro-F1 | Macro-F1 |
|---|---:|---:|
| E1 TF-IDF baseline | 0.3468 | 0.2652 |
| E2 XLM-R base | 0.3625 | 0.3271 |
| E3 XLM-R title | 0.3575 | 0.3230 |
| E6 RoBERTa base | 0.3612 | 0.3289 |
| E8 RoBERTa-large | **0.37917** | 0.33753 |
| E9 ELECTRA-base | 0.2999 | 0.2317 |
| Selected ensemble | 0.37595 | **0.34715** |
| Official Development submission | **0.4054** | 0.3424 |

**Evaluation note:** The official Development leaderboard result and the internal Model Zoo cross-validation results come from different evaluation settings. They are presented separately as distinct experimental outcomes.

## 8. Overall System Architecture

The project is organized into complementary components:

```text
                 SEMEVAL FRAMING DETECTION
                           |
                           v
                  DATA PROCESSING
                           |
              +------------+------------+
              |                         |
              v                         v
       DATA AUDITING              DATA BUILDING
              |                         |
              +------------+------------+
                           |
                           v
                  MODEL DEVELOPMENT
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          XLM-R         RoBERTa        ELECTRA
             |             |             |
             +-------------+-------------+
                           |
                           v
                 EXPERIMENTAL EVALUATION
                           |
                           v
                NESTED CROSS-VALIDATION
                           |
                           v
                 MODEL SELECTION
                           |
                           v
                  ENSEMBLE LEARNING
                           |
                           v
                  INFERENCE SYSTEM
                           |
                           v
                SUBMISSION GENERATION
```

### Main system components

| Component | Responsibility |
|---|---|
| Data processing | Dataset preparation and normalization |
| Data auditing | Integrity and duplicate analysis |
| Model training | Transformer-based multi-label learning |
| Evaluation | Grouped nested cross-validation |
| Calibration | Per-label threshold optimization |
| Model Zoo | Comparative architecture experiments |
| Ensemble | Probability-based prediction combination |
| Inference | Participant paragraph prediction |
| Submission | TSV generation and ZIP packaging |

## 9. Repository Structure

The repository is organized around reusable configurations, research documentation, scripts, source modules, experiments, and tests.

```text
SemEval_Framing_in_Text/
│
├── configs/
│   ├── base.yaml
│   ├── labels.txt
│   └── exp/
│       ├── e1_tfidf.yaml
│       ├── e2_xlmr_para.yaml
│       ├── e3_xlmr_title.yaml
│       ├── e4_xlmr_ctx.yaml
│       ├── e5_xlmr_docaux.yaml
│       ├── e6_roberta_ctx.yaml
│       ├── e8_roberta_large.yaml
│       └── e9_electra_base.yaml
│
├── docs/
│   ├── data_notes.md
│   ├── decisions.md
│   ├── runbook.md
│   └── research documentation
│
├── notebooks/
│   ├── kaggle_st1_submission.ipynb
│   └── research notebooks
│
├── scripts/
│   ├── 01_audit_data.py
│   ├── 02_build_dataset.py
│   ├── 03_train.py
│   ├── 04_predict.py
│   ├── 05_evaluate.py
│   ├── 06_make_submission.py
│   ├── 07_prepare_inference.py
│   ├── 08_nested_eval.py
│   └── 09_zoo_ensemble.py
│
├── src/
│   └── st1/
│       ├── data/
│       ├── eval/
│       ├── infer/
│       ├── models/
│       ├── train/
│       ├── submit/
│       ├── ensemble/
│       ├── zoo/
│       └── utils/
│
├── tests/
│
├── reports/
│
├── results/
│   └── model_zoo/
│
├── pyproject.toml
└── README.md
```

## 10. Installation and Usage

### Requirements

- Python 3.11+
- Git
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- scikit-learn
- pandas
- NumPy

### Clone the repository

```bash
git clone https://github.com/KarimNabil00/SemEval_Framing_in_Text.git

cd SemEval_Framing_in_Text
```

### Install dependencies

```bash
pip install -e ".[train]"
```

### Dataset audit

```bash
python scripts/01_audit_data.py
```

### Dataset construction

```bash
python scripts/02_build_dataset.py --sources train
```

### Nested evaluation

```bash
python scripts/08_nested_eval.py \
  --candidate e2_xlmr_para \
  --candidate e3_xlmr_title \
  --candidate e6_roberta_ctx \
  --data data/processed/en_st1_train.parquet \
  --outer-folds 5 \
  --inner-folds 3 \
  --seed-index 0 \
  --frames configs/labels.txt \
  --strict-metrics \
  --fit-final
```

### Model Zoo experiment

```bash
python scripts/09_zoo_ensemble.py --list-config
```

The Model Zoo configurations define the candidate architectures, training profiles, evaluation settings, and ensemble experiment parameters.

### Testing

```bash
pytest -v
```

## 11. Reproducibility and Experiment Tracking

Reproducibility is an important part of the research framework.

The project uses:

- Explicit experiment configuration files.
- Controlled random seeds.
- Document-aware evaluation splits.
- Duplicate-aware grouping.
- Inner-only model selection.
- Inner out-of-fold threshold calibration.
- Outer-fold performance evaluation.
- Cluster-level bootstrap estimates.
- Model and dataset fingerprints.
- Experiment manifests and metadata.
- Automated testing.

These components support consistent experimental comparisons and traceability across model configurations.

## 12. Research Contributions

The project brings together several important contributions to multi-label framing detection:

1. **End-to-end NLP pipeline:** A complete workflow from dataset processing to prediction and submission generation.

2. **Context-aware classification:** Investigation of transformer architectures using paragraph, title, and neighboring paragraph information.

3. **Duplicate-aware evaluation:** Grouping related textual samples to support reliable experimental splitting.

4. **Nested cross-validation:** Separating model selection, calibration, and outer-fold evaluation.

5. **Transformer comparison:** Experimental evaluation of XLM-R, RoBERTa, and ELECTRA architectures.

6. **Ensemble learning:** Investigation of soft voting and weighted probability-based prediction combination.

7. **Automated validation:** A structured testing framework for data processing, model evaluation, inference, and submission generation.

8. **Reproducible experiments:** Configuration-driven experiments with controlled seeds and recorded metadata.

## 13. Future Research Directions

The framework provides a foundation for further research in:

- Improving contextual representations.
- Investigating additional pretrained transformer architectures.
- Exploring alternative ensemble selection strategies.
- Improving performance on less frequent framing dimensions.
- Evaluating additional random seeds.
- Studying document-level contextual modeling.
- Investigating more efficient training configurations.
- Expanding comparative evaluation across different NLP architectures.

## 14. Technologies

| Area | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| NLP | Hugging Face Transformers |
| Pretrained models | XLM-R, RoBERTa, ELECTRA |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn |
| Evaluation | Micro-F1, Macro-F1, nested CV |
| Experimentation | YAML configurations and experiment manifests |
| Testing | pytest, Ruff |
| Competition environment | Kaggle |

## 15. References

- [SemEval-2027 Task 9](https://semeval2027-task9.github.io/)
- [XLM-R: Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116)
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)
- [ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555)
- [DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)

---

## Acknowledgment

This project explores the application of modern NLP architectures and rigorous experimental methodologies to framing detection.

It brings together data processing, contextual language modeling, reliable evaluation, and ensemble learning in a unified research framework.

**Project:** SemEval-2027 Task 9 — Subtask 1  
**Focus:** Multi-Label Framing Detection in English News Text

