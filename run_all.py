"""Step 2: Sequential 5-Fold Benchmark of all 5 QMotion-Sign Classifiers.

Runs ANN, MLP, ResMLP, 1D-ResNet, and 1D-Transformer one by one across 5
signer-disjoint folds (60/10/30 split), resets GPU memory between models,
and saves confusion matrices, training curves, comparison plots, and tables.

Usage:
    python run_all.py --data-dir "E:\\hitesh\\through rose"
"""

import argparse
import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from config import (
    CLASSIFIER_NAMES,
    DEFAULT_DATA_DIR,
    NUM_FOLDS,
    RESULTS_DIR,
    SEED_BASE,
)
from dataset import discover_dataset
from train_eval import train_one_fold


def reset_gpu() -> None:
    """Release GPU memory between models."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def save_confusion_matrix(cm: np.ndarray, model_name: str, out_dir: Path) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, cmap="Blues", cbar=True)
    plt.title(f"{model_name} — Aggregated 5-Fold Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.savefig(out_dir / f"cm_{model_name}.png", dpi=200)
    plt.close()


def save_training_curves(histories: list, model_name: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, h in enumerate(histories):
        axes[0].plot(h["train_loss"], alpha=0.6, label=f"Fold {i+1} Train")
        axes[0].plot(h["val_loss"], linestyle="--", alpha=0.6, label=f"Fold {i+1} Val")
        axes[1].plot(h["val_acc"], alpha=0.8, label=f"Fold {i+1}")
    axes[0].set_title(f"{model_name} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title(f"{model_name} — Validation Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"curves_{model_name}.png", dpi=200)
    plt.close()


def save_comparison_plot(df: pd.DataFrame, out_dir: Path) -> None:
    x = np.arange(len(df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        x - width / 2,
        df["acc_mean"],
        width,
        yerr=df["acc_std"],
        capsize=4,
        label="Top-1 Accuracy (%)",
        color="#2b6cb0",
    )
    ax.bar(
        x + width / 2,
        df["f1_mean"],
        width,
        yerr=df["f1_std"],
        capsize=4,
        label="Macro-F1 (%)",
        color="#38a169",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["Classifier"])
    ax.set_ylabel("Score (%)")
    ax.set_title("QMotion-Sign 5-Fold Signer-Disjoint Benchmark")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_bar.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-fold QMotion-Sign benchmark")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    samples, classes, subjects, num_joints = discover_dataset(args.data_dir)
    num_classes = len(classes)
    num_subjects = len(subjects)
    print(
        f"Discovered {len(samples)} recordings | {num_classes} classes | "
        f"{num_subjects} subjects | {num_joints} joints"
    )

    summary_rows = []
    all_results = {}

    for clf_name in CLASSIFIER_NAMES:
        print(f"\n=== Training {clf_name} ({NUM_FOLDS} folds) ===")
        accs, f1s, histories = [], [], []
        agg_cm = np.zeros((num_classes, num_classes), dtype=np.int64)

        for fold_idx in range(NUM_FOLDS):
            seed = SEED_BASE + fold_idx
            res = train_one_fold(
                classifier_name=clf_name,
                fold_idx=fold_idx,
                seed=seed,
                samples=samples,
                num_subjects=num_subjects,
                num_joints=num_joints,
                num_classes=num_classes,
                device=device,
            )
            accs.append(res["test_acc"])
            f1s.append(res["test_f1"])
            agg_cm += res["cm"]
            histories.append(res["history"])
            print(
                f"  Fold {fold_idx+1}/{NUM_FOLDS}: "
                f"Top-1 Acc = {res['test_acc']:.2f}%, Macro-F1 = {res['test_f1']:.2f}%"
            )

        save_confusion_matrix(agg_cm, clf_name, args.out_dir)
        save_training_curves(histories, clf_name, args.out_dir)

        acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
        f1_mean, f1_std = float(np.mean(f1s)), float(np.std(f1s))
        summary_rows.append({
            "Classifier": clf_name,
            "Top-1 Accuracy (%)": f"{acc_mean:.2f} ± {acc_std:.2f}",
            "Macro-F1 (%)": f"{f1_mean:.2f} ± {f1_std:.2f}",
            "acc_mean": acc_mean,
            "acc_std": acc_std,
            "f1_mean": f1_mean,
            "f1_std": f1_std,
        })
        all_results[clf_name] = {"accs": accs, "f1s": f1s}

        # Reset GPU memory before next classifier
        reset_gpu()

    df = pd.DataFrame(summary_rows)
    df[["Classifier", "Top-1 Accuracy (%)", "Macro-F1 (%)"]].to_csv(
        args.out_dir / "summary_table.csv", index=False
    )
    (args.out_dir / "summary_table.md").write_text(
        df[["Classifier", "Top-1 Accuracy (%)", "Macro-F1 (%)"]].to_markdown(index=False),
        encoding="utf-8",
    )
    (args.out_dir / "raw_fold_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    save_comparison_plot(df, args.out_dir)

    print("\n=== FINAL BENCHMARK SUMMARY ===")
    print(df[["Classifier", "Top-1 Accuracy (%)", "Macro-F1 (%)"]].to_string(index=False))


if __name__ == "__main__":
    main()
