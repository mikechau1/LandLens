"""Training/evaluation loops, classification metrics, best-model selection, checkpoint I/O."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from tqdm import tqdm

from src.data import CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES
from src.models import build_model


# ------------------------------------------------------------------------ metrics
def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy and macro-averaged F1 (primary), precision and recall."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def is_improvement(score: float, best: float | None, min_delta: float = 0.0) -> bool:
    """True if `score` beats the best validation macro-F1 so far."""
    return best is None or score > best + min_delta


# -------------------------------------------------------------------------- loops
def _autocast(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def train_one_epoch(model: nn.Module, loader, criterion, optimizer, device: torch.device,
                    scaler: torch.amp.GradScaler | None = None, use_amp: bool = False,
                    max_batches: int | None = None) -> dict:
    """One pass over the training loader. Returns mean loss and accuracy."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for i, (x, y) in enumerate(tqdm(loader, desc="train", leave=False)):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": total_loss / n, "accuracy": correct / n}


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device, use_amp: bool = False,
            max_batches: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits [N, C] float32 on CPU, labels [N]) for a loader."""
    model.eval()
    all_logits, all_labels = [], []
    for i, (x, y) in enumerate(tqdm(loader, desc="eval", leave=False)):
        if max_batches is not None and i >= max_batches:
            break
        with _autocast(device, use_amp):
            logits = model(x.to(device, non_blocking=True))
        all_logits.append(logits.float().cpu())
        all_labels.append(torch.as_tensor(y))
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate(model: nn.Module, loader, criterion, device: torch.device, use_amp: bool = False,
             max_batches: int | None = None) -> dict:
    """Loss + classification metrics on a loader (no augmentation, no gradients)."""
    logits, labels = predict(model, loader, device, use_amp, max_batches)
    metrics = compute_metrics(labels.numpy(), logits.argmax(1).numpy())
    metrics["loss"] = float(criterion(logits, labels).item())
    return metrics


# --------------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, model: nn.Module, model_name: str, epoch: int,
                    val_metrics: dict, config: dict, preprocessing: dict) -> None:
    """Save weights (on CPU) plus everything needed to rebuild and preprocess for the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": model_name,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "num_classes": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "class_to_idx": dict(CLASS_TO_IDX),
        "best_epoch": epoch,
        "best_val_macro_f1": val_metrics["macro_f1"],
        "val_metrics": val_metrics,
        "config": config,
        "preprocessing": preprocessing,
        "torch_version": str(torch.__version__),
    }, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint. Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_name"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
