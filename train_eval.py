"""Training and evaluation utilities for a single fold."""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    EPOCHS,
    GRAD_CLIP,
    LR,
    TRIPLET_LAMBDA,
    TRIPLET_MARGIN,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from dataset import (
    SkeletonDataset,
    collate_variable_sequences,
    compute_train_stats,
    split_subjects,
)
from losses import QMotionLoss
from models import QMotionSignModel


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(
    model: QMotionSignModel,
    loader: DataLoader,
    criterion: QMotionLoss,
    device: torch.device,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, lengths, labels, subjects in loader:
            x = x.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            subjects = subjects.to(device, non_blocking=True)

            logits, features = model(x, lengths)
            loss = criterion(logits, features, labels, subjects)
            total_loss += loss.item() * x.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    avg_loss = total_loss / max(1, len(y_true))
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    return avg_loss, acc, macro_f1, y_true, y_pred


def train_one_fold(
    classifier_name: str,
    fold_idx: int,
    seed: int,
    samples: List[dict],
    num_subjects: int,
    num_joints: int,
    num_classes: int,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    train_subj, val_subj, test_subj = split_subjects(num_subjects, seed)
    mean, std = compute_train_stats(samples, train_subj)

    train_ds = SkeletonDataset(samples, train_subj, mean, std)
    val_ds = SkeletonDataset(samples, val_subj, mean, std)
    test_ds = SkeletonDataset(samples, test_subj, mean, std)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_variable_sequences,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_variable_sequences,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_variable_sequences,
        pin_memory=device.type == "cuda",
    )

    model = QMotionSignModel(classifier_name, num_joints, num_classes).to(device)
    criterion = QMotionLoss(num_joints, margin=TRIPLET_MARGIN, lam=TRIPLET_LAMBDA)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def lr_lambda(epoch: int) -> float:
        if epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        total_n = 0

        for x, lengths, labels, subjects in train_loader:
            x = x.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            subjects = subjects.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, features = model(x, lengths)
            loss = criterion(logits, features, labels, subjects)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            total_n += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, total_n)
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
        ):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    _, test_acc, test_f1, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return {
        "fold": fold_idx,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "cm": cm,
        "history": history,
    }
