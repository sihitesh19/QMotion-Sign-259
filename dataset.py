"""Dataset loading, preprocessing, and signer-disjoint 60/10/30 splitting."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import SMOOTHING_WINDOW, TRAIN_RATIO, VAL_RATIO
from step1_audit import SUPPORTED_EXTS, infer_subject_and_class, load_sequence


def remove_zero_padding(seq: np.ndarray) -> np.ndarray:
    """Remove leading and trailing all-zero frames."""
    norms = np.linalg.norm(seq.reshape(seq.shape[0], -1), axis=1)
    valid = np.where(norms > 1e-6)[0]
    if len(valid) == 0:
        return seq
    return seq[valid[0] : valid[-1] + 1]


def moving_average(seq: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Apply temporal moving average along frame axis."""
    if window <= 1 or seq.shape[0] < window:
        return seq
    pad = window // 2
    padded = np.pad(seq, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    cumsum = np.cumsum(padded, axis=0)
    out = (cumsum[window:] - cumsum[:-window]) / float(window)
    # Fallback exact convolution if shape differs
    if out.shape[0] != seq.shape[0]:
        kernel = np.ones(window, dtype=np.float32) / window
        out = np.apply_along_axis(
            lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=seq
        )
    return out.astype(np.float32)


def discover_dataset(data_dir: Path) -> Tuple[List[dict], List[str], List[str], int]:
    """Scan data_dir and return sample metadata, class list, subject list, num_joints."""
    files = sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No supported files found in {data_dir}")

    raw_items = []
    classes_set = set()
    subjects_set = set()
    num_joints = None

    for f in files:
        cls_name, subj_id = infer_subject_and_class(f, data_dir)
        arr = load_sequence(f)
        if arr.ndim == 2:
            if arr.shape[1] % 3 != 0:
                raise ValueError(f"Expected 3D joints in {f}, got shape {arr.shape}")
            arr = arr.reshape(arr.shape[0], arr.shape[1] // 3, 3)
        if num_joints is None:
            num_joints = arr.shape[1]
        classes_set.add(cls_name)
        subjects_set.add(subj_id)
        raw_items.append({"path": f, "class_name": cls_name, "subject_name": subj_id})

    classes = sorted(classes_set)
    subjects = sorted(subjects_set)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    subj_to_idx = {s: i for i, s in enumerate(subjects)}

    samples = []
    for item in raw_items:
        samples.append({
            "path": item["path"],
            "label": cls_to_idx[item["class_name"]],
            "subject": subj_to_idx[item["subject_name"]],
        })
    return samples, classes, subjects, num_joints


def split_subjects(
    num_subjects: int, seed: int
) -> Tuple[set, set, set]:
    """Randomly partition subjects into 60% train, 10% val, 30% test."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_subjects)
    n_train = max(1, int(round(num_subjects * TRAIN_RATIO)))
    n_val = max(1, int(round(num_subjects * VAL_RATIO)))
    if n_train + n_val >= num_subjects:
        n_train = max(1, num_subjects - 2)
        n_val = 1
    train_subj = set(perm[:n_train].tolist())
    val_subj = set(perm[n_train : n_train + n_val].tolist())
    test_subj = set(perm[n_train + n_val :].tolist())
    return train_subj, val_subj, test_subj


def compute_train_stats(
    samples: List[dict], train_subjects: set
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-axis (x, y, z) mean and std on training subjects only."""
    sum_xyz = np.zeros(3, dtype=np.float64)
    sq_xyz = np.zeros(3, dtype=np.float64)
    count = 0

    for s in samples:
        if s["subject"] not in train_subjects:
            continue
        arr = load_sequence(s["path"])
        if arr.ndim == 2:
            arr = arr.reshape(arr.shape[0], arr.shape[1] // 3, 3)
        arr = moving_average(remove_zero_padding(arr))
        flat = arr.reshape(-1, 3).astype(np.float64)
        sum_xyz += flat.sum(axis=0)
        sq_xyz += (flat ** 2).sum(axis=0)
        count += flat.shape[0]

    mean = (sum_xyz / max(1, count)).astype(np.float32)
    var = (sq_xyz / max(1, count)) - (mean.astype(np.float64) ** 2)
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
    return mean, std


class SkeletonDataset(Dataset):
    """Variable-length 3D skeleton dataset with Z-score normalization."""

    def __init__(
        self,
        samples: List[dict],
        allowed_subjects: set,
        mean: np.ndarray,
        std: np.ndarray,
    ):
        self.items = [s for s in samples if s["subject"] in allowed_subjects]
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        s = self.items[idx]
        arr = load_sequence(s["path"])
        if arr.ndim == 2:
            arr = arr.reshape(arr.shape[0], arr.shape[1] // 3, 3)
        arr = moving_average(remove_zero_padding(arr))
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr), s["label"], s["subject"]


def collate_variable_sequences(
    batch: List[Tuple[torch.Tensor, int, int]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences to max T in batch and return lengths."""
    seqs, labels, subjects = zip(*batch)
    lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    max_t = int(lengths.max().item())
    num_joints = seqs[0].shape[1]
    padded = torch.zeros(len(seqs), max_t, num_joints, 3, dtype=torch.float32)
    for i, s in enumerate(seqs):
        padded[i, : s.shape[0]] = s
    return (
        padded,
        lengths,
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(subjects, dtype=torch.long),
    )
