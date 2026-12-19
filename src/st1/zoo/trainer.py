"""Configurable transformer trainer used by the Model Zoo experiment.

This module deliberately lives outside ``st1.models.encoder`` so the frozen
baseline encoder/training loop stays byte-identical. Its defaults mirror the
baseline algorithm (AdamW, linear warmup schedule, BCE with positive weights,
threshold-free AP epoch selection) while adding model/tokenizer overrides,
HF revision pinning, scheduler choice, gradient checkpointing, worker-aware
batching and fp16/bf16 mixed precision.
"""

from __future__ import annotations

import gc
import json
import math
import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from st1.constants import LABELS
from st1.data.build import label_matrix
from st1.models.encoder import compute_pos_weight
from st1.train.artifacts import sha256_json, write_json_atomic
from st1.utils.logging import get_logger
from st1.zoo.config import resolved_training_config

log = get_logger("st1.zoo.trainer")


class ZooTrainingError(RuntimeError):
    """Raised with an actionable message when a candidate cannot be trained."""


@dataclass
class ZooModelHandle:
    """Handle passed back to the protocol after a fixed-epoch outer fit."""

    path: Path
    kind: str
    candidate: Any
    metadata: dict = field(default_factory=dict)
    model: Any = None
    tokenizer: Any = None
    saved_checkpoint: bool = False


def _micro_f1(y: np.ndarray, p: np.ndarray, thr: float) -> float:
    pred = p >= thr
    gold = y > 0.5
    tp = (pred & gold).sum()
    denom = pred.sum() + gold.sum()
    return float(2 * tp / denom) if denom else 1.0


def _validation_scores(val_y: np.ndarray, probs: np.ndarray) -> tuple[float | None, float]:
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


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _autocast_kwargs(mixed_precision: str, device: str) -> tuple[dict[str, Any], bool]:
    if device != "cuda" or mixed_precision == "none":
        return {"device_type": "cuda", "enabled": False}, False
    if mixed_precision == "bf16":
        import torch

        if not torch.cuda.is_bf16_supported():
            return {"device_type": "cuda", "enabled": False}, False
        return {"device_type": "cuda", "dtype": torch.bfloat16, "enabled": True}, False
    import torch

    return {"device_type": "cuda", "dtype": torch.float16, "enabled": True}, True


def _grad_scaler(enabled: bool):
    import torch

    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _make_scheduler(optimizer, scheduler_name: str, num_warmup_steps: int, total_steps: int):
    from transformers import (
        get_constant_schedule_with_warmup,
        get_cosine_schedule_with_warmup,
        get_linear_schedule_with_warmup,
    )

    if scheduler_name == "linear":
        return get_linear_schedule_with_warmup(optimizer, num_warmup_steps, total_steps)
    if scheduler_name == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, total_steps)
    if scheduler_name in ("constant", "constant_with_warmup"):
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps)
    raise ValueError(f"unsupported scheduler: {scheduler_name!r}")


def _load_tokenizer(training: dict):
    from transformers import AutoTokenizer

    tokenizer_id = training["tokenizer_id"]
    try:
        return AutoTokenizer.from_pretrained(
            tokenizer_id,
            revision=training.get("tokenizer_revision"),
            trust_remote_code=bool(training.get("trust_remote_code", False)),
        )
    except Exception as exc:  # noqa: BLE001 - preserve the exact failure reason
        raise ZooTrainingError(
            "failed to load tokenizer "
            f"{tokenizer_id!r} (revision={training.get('tokenizer_revision')!r}): "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _load_model(training: dict, num_labels: int):
    from transformers import AutoModelForSequenceClassification

    model_id = training["model_id"]
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            revision=training.get("revision"),
            num_labels=int(num_labels),
            problem_type="multi_label_classification",
            trust_remote_code=bool(training.get("trust_remote_code", False)),
        )
    except Exception as exc:  # noqa: BLE001 - preserve the exact failure reason
        raise ZooTrainingError(
            "failed to load model "
            f"{model_id!r} (revision={training.get('revision')!r}): "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if training.get("gradient_checkpointing"):
        try:
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False
        except Exception as exc:  # noqa: BLE001
            raise ZooTrainingError(
                f"failed to enable gradient checkpointing: {type(exc).__name__}: {exc}"
            ) from exc
    return model


def _model_metadata(tokenizer, model, training: dict) -> dict:
    model_config = {}
    try:
        raw_config = model.config.to_dict()
        model_config = {
            key: value
            for key, value in raw_config.items()
            if isinstance(value, (str, int, float, bool, list, dict, type(None)))
        }
    except Exception:  # noqa: BLE001 - metadata is best effort
        model_config = {}
    return {
        "model_id": training["model_id"],
        "tokenizer_id": training["tokenizer_id"],
        "revision": training.get("revision"),
        "tokenizer_revision": training.get("tokenizer_revision"),
        "model_commit_hash": getattr(model.config, "_commit_hash", None),
        "tokenizer_class": tokenizer.__class__.__name__,
        "model_class": model.__class__.__name__,
        "model_config": model_config,
    }


def _encode(tokenizer, texts, max_length):
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=int(max_length),
        padding=True,
        return_tensors="pt",
    )


def _predict_arrays(
    model,
    tokenizer,
    texts: list[str],
    training: dict,
    device: str,
) -> np.ndarray:
    import torch

    model.eval()
    max_length = int(training["max_length"])
    batch_size = int(training["eval_batch_size"])
    autocast_kwargs, _ = _autocast_kwargs(training["mixed_precision"], device)
    order = np.argsort([len(text) for text in texts])
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            indices = order[start : start + batch_size]
            enc = _encode(tokenizer, [texts[int(i)] for i in indices], max_length).to(device)
            with torch.autocast(**autocast_kwargs):
                logits = model(**enc).logits
            outputs.append(torch.sigmoid(logits.float()).cpu().numpy())
    probabilities = (
        np.concatenate(outputs) if outputs else np.zeros((0, model.config.num_labels))
    )
    result = np.zeros_like(probabilities)
    result[order] = probabilities
    return result


def predict_texts_zoo(
    model_dir: str | Path,
    texts,
    *,
    max_length: int | None = None,
    batch_size: int = 64,
    training: dict | None = None,
) -> np.ndarray:
    """Load a saved zoo checkpoint and predict.

    Reference-only directories contain metadata but no weights and therefore
    cannot be loaded for offline inference; enable ``save_checkpoints`` when a
    portable model artifact is required.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    meta_path = model_dir / "zoo_checkpoint_meta.json"
    resolved = dict(training or {})
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        resolved = {**meta.get("training_config", {}), **resolved}
    resolved.setdefault("max_length", int(max_length or 256))
    resolved.setdefault("eval_batch_size", int(batch_size))
    resolved.setdefault("mixed_precision", "fp16" if torch.cuda.is_available() else "none")
    device = _device()
    checkpoint = model_dir / "model" if (model_dir / "model").is_dir() else model_dir
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
    return _predict_arrays(model, tokenizer, list(texts), resolved, device)


class ZooTrainer:
    """Trainer implementing the nested protocol's ``Trainer`` interface."""

    def __init__(self, *, save_checkpoints: bool = False) -> None:
        self.save_checkpoints = bool(save_checkpoints)

    def is_epoch_based(self, candidate) -> bool:
        return True

    def _train(
        self,
        candidate,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None,
        *,
        epochs: int,
        output_dir: Path,
    ) -> tuple[Any, Any, np.ndarray | None, int, list[dict], float | None, dict]:
        import torch

        cfg = candidate.config
        training = resolved_training_config(cfg)
        if training["input_format"]:
            from st1.train.loop import build_inputs

            train_texts = build_inputs(train_df, cfg)
            val_texts = None if val_df is None else build_inputs(val_df, cfg)
        else:  # pragma: no cover - validated earlier
            raise ZooTrainingError("candidate has no input format")
        train_y = label_matrix(train_df).to_numpy(dtype=np.float32)
        val_y = (
            None
            if val_df is None
            else label_matrix(val_df).to_numpy(dtype=np.float32)
        )
        groups = train_df["doc_id"].tolist() if "doc_id" in train_df.columns else None

        seed = int(training["seed"])
        _seed_everything(seed)
        device = _device()
        if device == "cpu":
            log.warning("No GPU found - encoder training on CPU will be very slow")
        tokenizer = _load_tokenizer(training)
        model = _load_model(training, train_y.shape[1]).to(device)
        metadata = _model_metadata(tokenizer, model, training)

        pos_weight_tensor = None
        if training["pos_weight"]:
            weights = compute_pos_weight(
                train_y, training["pos_weight_power"], training["pos_weight_max"]
            )
            pos_weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
            log.info(
                "positive-class weights: min=%.3f max=%.3f",
                float(weights.min()),
                float(weights.max()),
            )
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        aux_head = None
        aux_y = None
        aux_loss_fn = torch.nn.BCEWithLogitsLoss()
        if training["doc_aux"]:
            if groups is None:
                raise ZooTrainingError("model.doc_aux requires train_df doc_id values")
            aux_head = torch.nn.Linear(model.config.hidden_size, train_y.shape[1]).to(device)
            aux_y = (
                pd.DataFrame(train_y)
                .groupby(np.asarray(groups))
                .transform("max")
                .to_numpy(dtype=np.float32)
            )

        no_decay = ("bias", "LayerNorm.weight")
        params = []
        for head in (False, True):
            for nd in (False, True):
                ps = [
                    parameter
                    for name, parameter in model.named_parameters()
                    if ("classifier" in name) == head
                    and any(key in name for key in no_decay) == nd
                ]
                if ps:
                    params.append(
                        {
                            "params": ps,
                            "weight_decay": 0.0 if nd else training["weight_decay"],
                            "lr": training["head_lr"] if head else training["lr"],
                        }
                    )
        if aux_head is not None:
            params.append(
                {
                    "params": list(aux_head.parameters()),
                    "weight_decay": 0.0,
                    "lr": training["head_lr"],
                }
            )
        optimizer = torch.optim.AdamW(params, lr=training["lr"])
        steps_per_epoch = math.ceil(
            len(train_texts) / (training["batch_size"] * training["grad_accum"])
        )
        total_steps = max(1, steps_per_epoch * int(epochs))
        warmup_steps = int(training["warmup_ratio"] * total_steps)
        scheduler = _make_scheduler(
            optimizer, training["scheduler"], warmup_steps, total_steps
        )
        autocast_kwargs, scaler_enabled = _autocast_kwargs(
            training["mixed_precision"], device
        )
        scaler = _grad_scaler(scaler_enabled)

        if training["dataloader_num_workers"] > 0:
            from torch.utils.data import DataLoader

            tokenizer_collate = lambda indices: _encode(  # noqa: E731
                tokenizer, [train_texts[int(i)] for i in indices], training["max_length"]
            )

            class _IndexRows:
                def __len__(self) -> int:
                    return len(train_texts)

                def __getitem__(self, index: int) -> int:
                    return int(index)

            dataset = _IndexRows()
        else:
            dataset = None
            tokenizer_collate = None

        rng = np.random.default_rng(seed)
        history: list[dict] = []
        best_probs: np.ndarray | None = None
        best_epoch = int(epochs)
        bad = 0
        best_ap: float | None = None
        best_loss = math.inf

        for epoch in range(1, int(epochs) + 1):
            model.train()
            permutation = rng.permutation(len(train_texts))
            batches = [
                permutation[start : start + training["batch_size"]]
                for start in range(0, len(permutation), training["batch_size"])
            ]
            running = 0.0
            batch_count = 0
            if dataset is not None:
                loader = DataLoader(
                    dataset,
                    batch_sampler=batches,
                    num_workers=int(training["dataloader_num_workers"]),
                    collate_fn=tokenizer_collate,
                    pin_memory=device == "cuda",
                    persistent_workers=False,
                )
                iterator = iter(loader)
            else:
                iterator = None
            for batch_index in range(len(batches)):
                if iterator is not None:
                    enc = next(iterator)
                    indices = np.asarray(batches[batch_index], dtype=np.int64)
                else:
                    indices = np.asarray(batches[batch_index], dtype=np.int64)
                    enc = _encode(
                        tokenizer,
                        [train_texts[int(i)] for i in indices],
                        training["max_length"],
                    )
                enc = enc.to(device)
                y = torch.tensor(train_y[indices], dtype=torch.float32, device=device)
                with torch.autocast(**autocast_kwargs):
                    out = model(**enc, output_hidden_states=aux_head is not None)
                    logits = out.logits
                loss = loss_fn(logits.float(), y)
                if aux_head is not None:
                    cls = out.hidden_states[-1][:, 0].float()
                    ya = torch.tensor(aux_y[indices], dtype=torch.float32, device=device)
                    loss = loss + training["doc_aux_weight"] * aux_loss_fn(
                        aux_head(cls), ya
                    )
                loss = loss / training["grad_accum"]
                scaler.scale(loss).backward()
                running += float(loss.item()) * training["grad_accum"]
                batch_count += 1
                if (batch_index + 1) % training["grad_accum"] == 0 or batch_index + 1 == len(
                    batches
                ):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters())
                        + (list(aux_head.parameters()) if aux_head is not None else []),
                        training["max_grad_norm"],
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
            train_loss = running / max(1, batch_count)
            record: dict[str, Any] = {"epoch": epoch, "train_loss": float(train_loss)}
            if val_texts is not None and val_y is not None:
                probabilities = _predict_arrays(model, tokenizer, val_texts, training, device)
                ap, f1 = _validation_scores(val_y, probabilities)
                record["val_ap"] = None if ap is None else float(ap)
                record["val_best_micro_f1"] = float(f1)
                if ap is None:
                    improved = train_loss < best_loss - 1e-12
                    record["selection"] = "train_loss"
                else:
                    improved = ap > (best_ap if best_ap is not None else -math.inf)
                    record["selection"] = "val_ap"
                if improved:
                    best_loss = float(train_loss)
                    best_probs = probabilities
                    best_epoch = epoch
                    bad = 0
                    if ap is not None:
                        best_ap = float(ap)
                else:
                    bad += 1
                record["is_best"] = bool(improved)
                history.append(record)
                if epoch >= training["min_epochs"] and bad >= training["early_stopping_patience"]:
                    break
            else:
                best_loss = min(best_loss, float(train_loss))
                record["is_best"] = False
                history.append(record)
        return model, tokenizer, best_probs, best_epoch, history, best_ap, metadata

    def train_inner(self, candidate, train_df, val_df, output_dir):
        from st1.train.nested import InnerTrainingOutput

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        training = resolved_training_config(candidate.config)
        model, tokenizer, probabilities, best_epoch, history, best_ap, metadata = self._train(
            candidate,
            train_df,
            val_df,
            epochs=int(training["epochs"]),
            output_dir=output_dir,
        )
        if probabilities is None:
            raise ZooTrainingError("inner training produced no validation probabilities")
        write_json_atomic(
            output_dir / "best_epoch.json",
            {
                "best_epoch": int(best_epoch),
                "history": history,
                "training_config": training,
                "model_metadata": metadata,
            },
        )
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        return InnerTrainingOutput(
            probabilities=probabilities,
            best_epoch=int(best_epoch),
            history=tuple(history),
            ap_metric=best_ap,
        )

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        training = resolved_training_config(candidate.config)
        model, tokenizer, _, _, history, _, metadata = self._train(
            candidate,
            train_df,
            None,
            epochs=int(epochs),
            output_dir=output_dir,
        )
        reference_meta = {
            "schema_version": "st1.zoo.model_reference.v1",
            "saved_checkpoint": bool(self.save_checkpoints),
            "training_config": training,
            "model": metadata,
            "epochs": int(epochs),
            "label_order": list(LABELS),
            "reference_id": sha256_json(
                {"training_config": training, "model": metadata, "epochs": int(epochs)}
            ),
        }
        write_json_atomic(output_dir / "fit_history.json", {
            "epochs": int(epochs),
            "history": history,
            "training_config": training,
            "model": metadata,
        })
        if self.save_checkpoints:
            checkpoint_dir = output_dir / "model"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            write_json_atomic(
                checkpoint_dir / "zoo_checkpoint_meta.json",
                reference_meta,
            )
            path = checkpoint_dir
            kind = "encoder_checkpoint"
        else:
            # References-only mode persists metadata (never weights); the
            # in-memory model is used for this run's outer prediction.
            reference_dir = output_dir / "model_reference"
            reference_dir.mkdir(parents=True, exist_ok=True)
            write_json_atomic(
                reference_dir / "zoo_checkpoint_meta.json",
                reference_meta,
            )
            path = reference_dir
            kind = "encoder_reference"
        handle = ZooModelHandle(
            path=path,
            kind=kind,
            candidate=candidate,
            metadata=reference_meta,
            model=model,
            tokenizer=tokenizer,
            saved_checkpoint=bool(self.save_checkpoints),
        )
        return handle

    def predict_proba(self, handle, df) -> np.ndarray:
        from st1.models.context import build_texts

        cfg = handle.candidate.config
        context = cfg.get("context", {})
        texts = build_texts(
            df,
            mode=context.get("mode", "paragraph"),
            window=int(context.get("window", 1)),
        )
        training = resolved_training_config(cfg)
        if getattr(handle, "model", None) is not None and getattr(handle, "tokenizer", None) is not None:
            device = _device()
            handle.model.to(device)
            return _predict_arrays(handle.model, handle.tokenizer, texts, training, device)
        path = Path(handle.path)
        if path.is_file():
            path = path.parent
        return predict_texts_zoo(
            path,
            texts,
            max_length=int(training["max_length"]),
            batch_size=int(training["eval_batch_size"]),
            training=training,
        )


__all__ = ["ZooModelHandle", "ZooTrainer", "ZooTrainingError", "predict_texts_zoo"]
