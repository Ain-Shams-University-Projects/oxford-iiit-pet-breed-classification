"""Explicit training and evaluation loops for single-label classifiers."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import random
import torch
from torch import nn


def seed_everything(seed=480, *, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    result = torch.device(device)
    if result.type not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu, cuda, or auto")
    if result.type == "cuda" and (
        not torch.cuda.is_available() or
        (result.index is not None and result.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"Device is unavailable: {result}")
    return result


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    accuracy: float
    macro_f1: float
    seconds: float
    samples: int


def classification_scores(confusion):
    """Rows are true classes. Classes with undefined F1 contribute zero."""
    matrix = confusion.to(torch.float64)
    total = matrix.sum().item()
    if not total:
        raise ValueError("Cannot score an empty dataset")
    true_positives = matrix.diag()
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positives / denominator.clamp_min(1)
    return true_positives.sum().item() / total, f1.mean().item()


def _epoch(model, loader, device, num_classes, optimizer=None):
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    samples = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape != (labels.numel(), num_classes):
                raise ValueError("Expected one logit per class per image")
            loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite classification loss")
            if training:
                loss.backward()
                optimizer.step()
            predictions = logits.detach().argmax(dim=1)
            indices = (labels * num_classes + predictions).cpu()
            confusion += torch.bincount(indices, minlength=num_classes**2).reshape_as(confusion)
            loss_sum += loss.item() * labels.numel()
            samples += labels.numel()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    accuracy, macro_f1 = classification_scores(confusion)
    return EpochMetrics(loss_sum / samples, accuracy, macro_f1, elapsed, samples)


def train_epoch(model, loader, optimizer, device, num_classes=37):
    if getattr(loader.dataset, "split", None) != "train":
        raise ValueError("Training requires a TRAIN loader")
    return _epoch(model, loader, torch.device(device), num_classes, optimizer)


def evaluate(model, loader, device, num_classes=37):
    return _epoch(model, loader, torch.device(device), num_classes)

