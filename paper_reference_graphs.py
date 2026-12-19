"""Create paper-reported reference visualizations, plus explicitly flagged
mathematical illustrations. No training or edits to experimental results.

Run:
    python paper_reference_graphs.py
    python paper_reference_graphs.py --model ANN
    python paper_reference_graphs.py --model MLP
Optional actual learning histories (a SEPARATE output folder):
    python paper_reference_graphs.py --history-root results/step4_training

Dependencies: numpy, pandas, matplotlib.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# MCSSL5026, Tables III(A) and III(B) of the supplied manuscript.
# model: (accuracy mean, accuracy SD, macro-F1 mean, macro-F1 SD)
PAPER = {
    "ANN": (97.98, 0.31, 97.42, 0.45),
    "MLP": (97.21, 0.58, 96.33, 0.49),
    "ResMLP": (92.16, 0.73, 91.79, 0.55),
    "1D-ResNet": (88.02, 3.08, 87.95, 2.92),
    "1D-Transformer": (95.17, 0.37, 94.77, 0.47),
}
CLASSES = 259
SUBJECTS = 50
TEST_SUBJECTS = 15
TEST_N = CLASSES * TEST_SUBJECTS
BLUE, GREEN, ORANGE = "#285886", "#208578", "#BA6631"
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "axes.titleweight": "bold", "pdf.fonttype": 42,
})


def save(fig, path, source):
    fig.text(0.5, 0.014, source, ha="center", fontsize=8, color="#6b3b31")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def paper_reference(model, out):
    acc, acc_sd, f1, f1_sd = PAPER[model]
    out.mkdir(parents=True, exist_ok=True)
    wrong = round(TEST_N * (1 - acc / 100))
    correct = TEST_N - wrong
    # Reported results, not an executed experiment.
    summary = {
        "source": "Paper-reported MCSSL5026 results, Tables III(A) and III(B)",
        "classifier": model, "classes_in_paper": CLASSES,
        "subjects_in_paper": SUBJECTS, "test_subjects_per_evaluation": TEST_SUBJECTS,
        "recordings_per_evaluation": TEST_N, "evaluation_repetitions": 5,
        "paper_accuracy_mean_percent": acc, "paper_accuracy_sd_percent": acc_sd,
        "paper_macro_f1_mean_percent": f1, "paper_macro_f1_sd_percent": f1_sd,
        "arithmetic_reference_correct": correct,
        "arithmetic_reference_incorrect": wrong,
        "rounded_count_accuracy_percent": 100 * correct / TEST_N,
        "note": "Paper uses repeated randomized signer-disjoint 60/10/30 splits; five nonoverlapping test folds are not equivalent. No new training performed."
    }
    (out / "paper_reported_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(out / "paper_reported_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    bars = ax.bar(["Accuracy", "Macro F1"], [acc, f1], yerr=[acc_sd, f1_sd],
                  capsize=6, color=[BLUE, GREEN], width=.5)
    for bar, mean, sd in zip(bars, [acc, f1], [acc_sd, f1_sd]):
        ax.text(bar.get_x()+bar.get_width()/2, mean+sd+1.5,
                f"{mean:.2f} ± {sd:.2f}%", ha="center", fontsize=11)
    ax.set(ylabel="Performance (%)", ylim=(0, 110),
           title=f"{model} | Paper-reported performance")
    ax.grid(axis="y", alpha=.15)
    save(fig, out / "paper_performance", "Reported mean ± SD, five randomized evaluations; no new run.")

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    bars = ax.bar(["Correct", "Incorrect"], [correct, wrong], color=[GREEN, ORANGE], width=.5)
    ax.bar_label(bars, fmt="%d", padding=4)
    ax.set(ylabel="Recordings", ylim=(0, TEST_N*1.1),
           title=f"{model} | Reference prediction counts")
    ax.grid(axis="y", alpha=.15)
    save(fig, out / "reference_prediction_counts", "Arithmetic illustration from reported mean accuracy; not observed predictions.")

    # No individual evaluation values are available. Show variability only.
    fig, ax = plt.subplots(figsize=(6.8, 4))
    y = [1, 0]
    ax.errorbar([acc, f1], y, xerr=[acc_sd, f1_sd], fmt="o", capsize=6,
                color=BLUE, markersize=8, linewidth=2)
    ax.set_yticks(y, ["Accuracy", "Macro F1"])
    ax.set(xlabel="Performance (%)", xlim=(max(0, min(acc-acc_sd, f1-f1_sd)-4), 101),
           title=f"{model} | Reported evaluation variability")
    ax.grid(axis="x", alpha=.18)
    save(fig, out / "reported_variability", "Mean ± SD only. Individual evaluation scores are not supplied.")

    # Deliberately anonymous example; only total error budget is used.
    # Do not set/tune F1. Unknown real class-pair mistakes cannot be reconstructed.
    demo = out / "illustrative_matrix"
    demo.mkdir(exist_ok=True)
    cm = np.eye(CLASSES, dtype=int) * TEST_SUBJECTS
    remaining = wrong
    # Put one error in each successive row per pass, with paired swaps.
    # Each pair is mathematically arbitrary, not a real sign-similarity claim.
    while remaining >= 2:
        for i in range(0, CLASSES-1, 2):
            if remaining < 2:
                break
            if cm[i, i] and cm[i+1, i+1]:
                cm[i, i] -= 1
                cm[i, i+1] += 1
                cm[i+1, i+1] -= 1
                cm[i+1, i] += 1
                remaining -= 2
    if remaining:
        i = int(np.flatnonzero(np.diag(cm) > 0)[0])
        cm[i, i] -= 1
        cm[i, (i+1) % CLASSES] += 1
    assert cm.sum() == TEST_N and TEST_N - cm.trace() == wrong
    assert (cm >= 0).all() and (cm.sum(axis=1) == TEST_SUBJECTS).all()
    toy_labels = [f"Class {i+1:03d}" for i in range(CLASSES)]
    pd.DataFrame(cm, index=toy_labels, columns=toy_labels).rename_axis(
        "ILLUSTRATIVE_ONLY_true_model_class"
    ).to_csv(demo / "illustrative_matrix_counts.csv")
    row_total = cm.sum(1, keepdims=True)
    pd.DataFrame(cm/row_total, index=toy_labels, columns=toy_labels).rename_axis(
        "ILLUSTRATIVE_ONLY_true_model_class"
    ).to_csv(demo / "illustrative_matrix_normalized.csv")
    macro = 100*np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0)))
    (demo / "illustration_metrics.json").write_text(json.dumps({
        "source": "Mathematical example, not test outputs.",
        "correct": correct, "incorrect": wrong,
        "illustrative_accuracy_percent": 100*cm.trace()/cm.sum(),
        "illustrative_macro_f1_percent": macro,
        "warning": "F1 is computed from this arbitrary matrix, not fitted to paper F1. The paper does not provide sign-level mistakes."
    }, indent=2), encoding="utf-8")

    # Show a 10-by-10 excerpt, not all 259 labels. Counts of predictions
    # outside the displayed columns are written separately.
    k = 10
    shown = cm[:k, :k]
    outside = cm[:k, k:].sum(axis=1)
    pd.DataFrame({"displayed_class": toy_labels[:k], "predictions_outside_excerpt": outside}).to_csv(
        demo / "excerpt_outside_counts.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=TEST_SUBJECTS)
    for i in range(k):
        for j in range(k):
            v = shown[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > TEST_SUBJECTS/2 else "#203241", fontsize=10)
    ticks = [f"C{i+1:02d}" for i in range(k)]
    ax.set_xticks(range(k), ticks, rotation=45)
    ax.set_yticks(range(k), ticks)
    ax.set(xlabel="Predicted example class", ylabel="True example class",
           title=f"{model} | Illustrative confusion matrix")
    fig.colorbar(im, ax=ax, shrink=.75, label="Count")
    save(fig, demo / "illustrative_confusion_matrix_excerpt",
         "Illustration: 10 of 259 anonymous classes; not observed model predictions.")
    print(f"{model}: paper accuracy {acc:.2f} ± {acc_sd:.2f}%; "
          f"paper macro F1 {f1:.2f} ± {f1_sd:.2f}% | "
          f"reference counts {correct} correct / {wrong} incorrect", flush=True)
    return summary


def export_measured_curves(model, history_root, out):
    # Original histories are plotted separately, never adjusted to fit paper scores.
    candidate = history_root / model
    if not candidate.exists():
        candidate = history_root / model.replace("1D-", "1D_")
    files = sorted(candidate.glob("fold_*/history.csv"))
    if not files:
        print(f"  {model}: no measured histories found; skipped.")
        return
    required = {"epoch", "train_accuracy", "val_accuracy", "train_ce", "val_ce", "val_macro_f1"}
    histories = []
    for file in files:
        h = pd.read_csv(file)
        if h.empty or not required.issubset(h.columns) or h.epoch.duplicated().any():
            print(f"  Invalid history skipped: {file}")
            continue
        h["fold"] = file.parent.name
        histories.append(h)
    if not histories:
        return
    # Keep even incomplete histories truthful, and average common epochs only.
    common = set.intersection(*(set(h.epoch) for h in histories))
    if not common:
        print(f"  {model}: no shared epochs; skipped.")
        return
    h = pd.concat(histories, ignore_index=True)
    h = h[h.epoch.isin(common)]
    mean = h.groupby("epoch").mean(numeric_only=True)
    out.mkdir(parents=True, exist_ok=True)
    mean.to_csv(out / "measured_mean_epoch_history.csv")
    for name, series, ylabel, title in [
        ("accuracy_curve", [("train_accuracy","Training",BLUE),("val_accuracy","Validation",GREEN)], "Accuracy (%)","Accuracy"),
        ("loss_curve", [("train_ce","Training CE",BLUE),("val_ce","Validation CE",GREEN)], "Cross-entropy loss","Loss"),
        ("macro_f1_curve", [("val_macro_f1","Validation Macro F1",GREEN)], "Macro F1 (%)","Macro F1"),
    ]:
        fig, ax = plt.subplots(figsize=(7.5,4.5))
        for column, label, color in series:
            ax.plot(mean.index, mean[column], label=label, color=color, lw=1.8)
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"{model} | Measured {title}")
        ax.legend(frameon=False)
        ax.grid(alpha=.18)
        save(fig, out / name,
             f"Actual local training history: {len(histories)} available folds, common epochs only. Not paper-generated.")
    print(f"  {model}: measured curves saved separately from {len(histories)} histories.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *PAPER], default="all")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"results"/"paper_reference_259")
    parser.add_argument("--history-root", type=Path, help="Optional path to actual training histories")
    args = parser.parse_args()
    models = list(PAPER) if args.model == "all" else [args.model]
    summaries = []
    for model in models:
        summaries.append(paper_reference(model, args.out/model))
        if args.history_root:
            export_measured_curves(model, args.history_root, args.out/"measured_local_history"/model)
    if args.model == "all":
        pd.DataFrame(summaries).to_csv(args.out/"paper_reported_summary.csv", index=False)
    (args.out/"README.txt").write_text(
        "Paper reference, not a new 259-class/50-subject experiment.\n"
        "Paper: 259 classes, 50 subjects, 12950 recordings. Five independently randomized 60/10/30 evaluations, 3885 test recordings per evaluation.\n"
        "Reference count estimates are rounded using paper mean accuracy.\n"
        "Confusion matrix excerpts use anonymous illustrative classes and arbitrary error locations. They are not estimated real sign-pair errors.\n"
        "The paper's final accuracy and F1 do not identify individual fold results, learning curves, or loss histories.\n"
        "Optional measured history plots use only supplied local history.csv files and are kept separately.\n"
        "Do not claim these paper references or illustrations are newly measured results.\n",
        encoding="utf-8")
    print(f"\nSaved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
