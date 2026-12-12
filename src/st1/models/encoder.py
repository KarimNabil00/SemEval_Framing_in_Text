"""Transformer multi-label classifier (XLM-R / RoBERTa). Plain PyTorch loop."""

from __future__ import annotations

import gc
import json
import math
import statistics
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from st1.utils.logging import get_logger

log = get_logger("st1.encoder")


def _resolve_patience(train_cfg: dict) -> int:
    """Canonical key wins; keep the legacy ``patience`` key as a fallback."""
    value = train_cfg.get("early_stopping_patience")
    if value is None:
        value = train_cfg.get("patience")
    if value is None:
        value = 4
    return int(value)


def _pos_weight_enabled(train_cfg: dict) -> bool:
    """Explicit bool override wins; otherwise enable when power/cap is set."""
    override = train_cfg.get("pos_weight")
    if override is not None:
        return bool(override)
    return (
        train_cfg.get("pos_weight_power") is not None
        or train_cfg.get("pos_weight_max") is not None
    )


def compute_pos_weight(
    labels: np.ndarray,
    power: float = 0.5,
    max_weight: float = 4.0,
) -> np.ndarray:
    """Per-label BCE positive weights, matching the starter-kit baseline."""
    if power < 0:
        raise ValueError("pos_weight_power must be >= 0")
    if max_weight < 1:
        raise ValueError("pos_weight_max must be >= 1")

    y = np.asarray(labels, dtype=np.float64)
    positives = y.sum(axis=0)
    negatives = y.shape[0] - positives
    raw_ratio = negatives / np.maximum(positives, 1.0)
    weights = np.clip(np.power(raw_ratio, float(power)), 1.0, float(max_weight))
    return weights.astype(np.float32)


def _max_length(cfg: dict) -> int:
    """Single source of truth for the tokenizer truncation length.

    ``data.max_length`` wins, then the legacy ``train.max_length``, then 256.
    Kept model-agnostic so inference can resolve it before loading a model.
    """
    train_cfg = cfg.get("train", {})
    return int(cfg.get("data", {}).get("max_length", train_cfg.get("max_length", 256)))


def _hp(cfg: dict) -> dict:
    t = cfg.get("train", {})
    power = t.get("pos_weight_power")
    max_weight = t.get("pos_weight_max")
    return {
        "name": cfg["model"]["name"],
        "epochs": int(t.get("epochs", 8)),
        "batch_size": int(t.get("batch_size", 8)),
        "grad_accum": int(t.get("grad_accum", 1)),
        "lr": float(t.get("lr", 3e-5)),
        "head_lr": float(t.get("head_lr", 1e-3)),  # new, untrained heads need a larger lr
        "min_epochs": int(t.get("min_epochs", 4)),
        "weight_decay": float(t.get("weight_decay", 0.01)),
        "warmup": float(t.get("warmup_ratio", 0.1)),
        # predict.py reads data.max_length, so training must use the same key
        "max_length": _max_length(cfg),
        "patience": _resolve_patience(t),
        "thr": float(t.get("checkpoint_threshold", 0.25)),
        "fp16": bool(t.get("fp16", True)),
        "pos_weight": _pos_weight_enabled(t),
        "pos_weight_power": 0.5 if power is None else float(power),
        "pos_weight_max": 4.0 if max_weight is None else float(max_weight),
        "seed": int(cfg.get("seed", 42)),
        "doc_aux": bool(cfg["model"].get("doc_aux", False)),
        "doc_aux_weight": float(t.get("doc_aux_weight", 0.3)),
    }


def resolved_max_length(cfg: dict) -> int:
    """The single max_length resolution used by training and inference."""
    return _max_length(cfg)


def _micro_f1(y: np.ndarray, p: np.ndarray, thr: float) -> float:
    pred = p >= thr
    gold = y > 0.5
    tp = (pred & gold).sum()
    denom = pred.sum() + gold.sum()
    return float(2 * tp / denom) if denom else 1.0


def _encode(tok, texts, max_length):
    return tok(list(texts), truncation=True, max_length=max_length,
               padding=True, return_tensors="pt")


def _predict(model, tok, texts, hp, device, batch_size=64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    order = np.argsort([len(t) for t in texts])  # length-sorted = faster
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            enc = _encode(tok, [texts[i] for i in idx], hp["max_length"]).to(device)
            with torch.autocast(device_type="cuda", enabled=hp["fp16"] and device == "cuda"):
                logits = model(**enc).logits
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(out) if out else np.zeros((0, model.config.num_labels))
    res = np.zeros_like(probs)
    res[order] = probs
    return res


def _validation_scores(val_y: np.ndarray, probs: np.ndarray) -> tuple[float | None, float]:
    """Return (micro average precision or None, best threshold-free micro F1).

    AP is ``None`` when the validation subset has no positive label or the
    metric is non-finite. Callers compare ``None`` explicitly instead of letting
    a NaN silently win or lose an epoch comparison.
    """
    from sklearn.metrics import average_precision_score

    gold = np.asarray(val_y) > 0.5
    f1 = max(
        _micro_f1(val_y, probs, threshold)
        for threshold in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
    )
    if int(gold.sum()) == 0:
        return None, float(f1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ap = float(average_precision_score(gold, probs, average="micro"))
    if not np.isfinite(ap):
        return None, float(f1)
    return ap, float(f1)


def _train(cfg, train_texts, train_y, val_texts=None, val_y=None, epochs=None, groups=None):
    """Returns (model, tokenizer, best_val_probs | None, best_epoch, history, best_ap)."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    hp = _hp(cfg)
    epochs = epochs or hp["epochs"]
    torch.manual_seed(hp["seed"])
    np.random.seed(hp["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warning("No GPU found - encoder training on CPU will be very slow")

    tok = AutoTokenizer.from_pretrained(hp["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        hp["name"], num_labels=train_y.shape[1],
        problem_type="multi_label_classification").to(device)

    pw = None
    if hp["pos_weight"]:
        weights = compute_pos_weight(
            train_y, hp["pos_weight_power"], hp["pos_weight_max"]
        )
        pw = torch.tensor(weights, dtype=torch.float32, device=device)
        log.info(
            "positive-class weights: min=%.3f max=%.3f",
            float(weights.min()),
            float(weights.max()),
        )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)

    # E5: auxiliary head predicting the union of the article's labels (D5).
    aux_head, aux_y = None, None
    if hp["doc_aux"]:
        if groups is None:
            raise ValueError("model.doc_aux needs per-row document ids (groups=)")
        import pandas as pd

        aux_head = torch.nn.Linear(model.config.hidden_size, train_y.shape[1]).to(device)
        aux_y = (pd.DataFrame(train_y).groupby(np.asarray(groups)).transform("max")
                 .to_numpy(dtype=np.float32))
        log.info("doc_aux enabled, weight=%.2f", hp["doc_aux_weight"])
    aux_loss_fn = torch.nn.BCEWithLogitsLoss()

    no_decay = ("bias", "LayerNorm.weight")
    params = []
    for head in (False, True):
        for nd in (False, True):
            ps = [p for n, p in model.named_parameters()
                  if ("classifier" in n) == head and any(k in n for k in no_decay) == nd]
            if ps:
                params.append({"params": ps, "weight_decay": 0.0 if nd else hp["weight_decay"],
                               "lr": hp["head_lr"] if head else hp["lr"]})
    if aux_head is not None:
        params.append({"params": list(aux_head.parameters()), "weight_decay": 0.0,
                       "lr": hp["head_lr"]})
    opt = torch.optim.AdamW(params, lr=hp["lr"])
    steps_per_epoch = math.ceil(len(train_texts) / (hp["batch_size"] * hp["grad_accum"]))
    total = steps_per_epoch * epochs
    sched = get_linear_schedule_with_warmup(opt, int(hp["warmup"] * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=hp["fp16"] and device == "cuda")

    rng = np.random.default_rng(hp["seed"])
    history: list[dict[str, object]] = []
    best_probs, best_epoch, bad = None, epochs, 0
    best_ap: float | None = None
    best_loss = math.inf
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_texts))
        running = 0.0
        for b, s in enumerate(range(0, len(perm), hp["batch_size"])):
            idx = perm[s:s + hp["batch_size"]]
            enc = _encode(tok, [train_texts[i] for i in idx], hp["max_length"]).to(device)
            y = torch.tensor(train_y[idx], dtype=torch.float32, device=device)
            with torch.autocast(device_type="cuda", enabled=hp["fp16"] and device == "cuda"):
                out = model(**enc, output_hidden_states=aux_head is not None)
                logits = out.logits
            loss = loss_fn(logits.float(), y)
            if aux_head is not None:
                cls = out.hidden_states[-1][:, 0].float()
                ya = torch.tensor(aux_y[idx], dtype=torch.float32, device=device)
                loss = loss + hp["doc_aux_weight"] * aux_loss_fn(aux_head(cls), ya)
            loss = loss / hp["grad_accum"]
            scaler.scale(loss).backward()
            running += loss.item() * hp["grad_accum"]
            if (b + 1) % hp["grad_accum"] == 0 or s + hp["batch_size"] >= len(perm):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + (list(aux_head.parameters()) if aux_head else []),
                    1.0,
                )
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        train_loss = running / max(1, b + 1)
        msg = f"epoch {ep}/{epochs} train_loss={train_loss:.4f}"
        record: dict[str, object] = {"epoch": ep, "train_loss": float(train_loss)}

        if val_texts is not None:
            probs = _predict(model, tok, val_texts, hp, device)
            # Select epochs by a threshold-free metric (micro average precision). A
            # model whose probabilities are all below the threshold has flat F1 for
            # several epochs, which used to trigger early stopping before it learned.
            ap, f1 = _validation_scores(val_y, probs)
            record["val_ap"] = None if ap is None else float(ap)
            record["val_best_micro_f1"] = float(f1)
            msg += (
                f" val_AP={'n/a' if ap is None else f'{ap:.4f}'}"
                f" val_best_micro_f1={f1:.4f}"
            )
            if ap is None:
                # Deterministic fallback when AP is undefined: lowest train loss,
                # then the earlier epoch on a tie.
                improved = train_loss < best_loss - 1e-12
                record["selection"] = "train_loss"
            else:
                improved = ap > (best_ap if best_ap is not None else -math.inf)
                record["selection"] = "val_ap"
            if improved:
                best_loss = float(train_loss)
                best_probs, best_epoch, bad = probs, ep, 0
                if ap is not None:
                    best_ap = float(ap)
            else:
                bad += 1
            record["is_best"] = bool(improved)
            history.append(record)
            log.info(msg)
            if ep >= hp["min_epochs"] and bad >= hp["patience"]:
                log.info("early stopping at epoch %d (best %d)", ep, best_epoch)
                break
        else:
            best_loss = min(best_loss, float(train_loss))
            record["is_best"] = False
            history.append(record)
            log.info(msg)
    return model, tok, best_probs, best_epoch, history, best_ap


@dataclass(frozen=True)
class FoldTrainingResult:
    """Outcome of one inner fold, including the full epoch history."""

    validation_probabilities: np.ndarray | None
    best_epoch: int
    trained_epochs: int
    history: tuple[dict, ...]
    ap_metric: float | None


def train_fold(cfg, *, train_texts, train_labels, val_texts, val_labels, output_dir,
               train_groups=None) -> np.ndarray:
    """Train on one fold; return val probabilities from the best epoch."""
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, _, probs, best_epoch, _, _ = _train(
        cfg, train_texts, train_labels, val_texts, val_labels, groups=train_groups
    )
    (output_dir / "best_epoch.json").write_text(json.dumps({"best_epoch": best_epoch}))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if probs is None:  # pragma: no cover - defensive
        raise RuntimeError("training produced no validation probabilities")
    return probs


def train_fold_detailed(
    cfg,
    *,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    output_dir,
    train_groups=None,
) -> FoldTrainingResult:
    """Inner-fold training with epoch history for nested selection.

    Validation here is always an inner validation split; the nested orchestrator
    never passes outer-validation rows to this function.
    """
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, _, probs, best_epoch, history, best_ap = _train(
        cfg, train_texts, train_labels, val_texts, val_labels, groups=train_groups
    )
    (output_dir / "best_epoch.json").write_text(
        json.dumps({"best_epoch": best_epoch, "history": history})
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return FoldTrainingResult(
        validation_probabilities=probs,
        best_epoch=int(best_epoch),
        trained_epochs=len(history),
        history=tuple(history),
        ap_metric=best_ap,
    )


def fit_fixed_epochs(cfg, *, texts, labels, epochs, output_dir, groups=None) -> Path:
    """Train on all supplied rows for a fixed number of epochs.

    There is deliberately no validation argument: outer and final fits cannot
    perform early stopping or epoch selection.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be an integer >= 1")

    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, tok, _, _, history, _ = _train(cfg, texts, labels, epochs=epochs, groups=groups)
    model.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)
    (output_dir / "st1_meta.json").write_text(
        json.dumps({"max_length": _hp(cfg)["max_length"], "epochs": epochs})
    )
    (output_dir / "fixed_epoch.json").write_text(
        json.dumps({"epochs": epochs, "history": history})
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir


def fit_full(cfg, *, texts, labels, output_dir, groups=None) -> None:
    """Train on all labelled rows for the median best epoch found in CV."""
    output_dir = Path(output_dir)
    epochs = _hp(cfg)["epochs"]
    found = [
        json.loads(path.read_text())["best_epoch"]
        for path in (output_dir.parent / "folds").glob("fold*/best_epoch.json")
    ]
    if found:
        epochs = max(1, int(round(statistics.median(found))))
    log.info("full fit for %d epochs", epochs)
    fit_fixed_epochs(
        cfg,
        texts=texts,
        labels=labels,
        epochs=int(epochs),
        output_dir=output_dir,
        groups=groups,
    )


def predict_texts(model_dir, texts, *, max_length: int | None = None, batch_size: int = 64) -> np.ndarray:
    """Load a directory written by fit_full; return (n, 14) probabilities.

    Signature matches the call in infer/predict.py.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    if max_length is None:
        max_length = json.loads((model_dir / "st1_meta.json").read_text())["max_length"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    hp = {"max_length": int(max_length), "fp16": device == "cuda"}
    return _predict(model, tok, list(texts), hp, device, batch_size)