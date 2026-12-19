"""QMotion-Sign Step 3: subject-independent K-fold and train-only axis Z-score.

Run in Spyder with the verified config.py alongside this file.
The preprocessed arrays are read-only. No model is trained here.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from config import (RESULTS_DIR, MARKER_NAMES, NUM_FOLDS, SEED_BASE,
                    TRAIN_RATIO, VAL_RATIO, TEST_RATIO)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_preprocessed(root):
    report = read_json(root/"preprocessing_report.json")
    if not report.get("ready_for_subject_independent_splitting"):
        raise ValueError("Step 2 did not complete successfully. Resolve preprocessing issues first.")
    if report.get("fitted_normalization") is not False:
        raise ValueError("Step 2 data must not already have fitted normalization.")
    if report.get("marker_names_in_id_order") != list(MARKER_NAMES):
        raise ValueError("Step 2 marker order does not match config.py.")
    classes = read_json(root/"class_mapping.json")
    subjects = read_json(root/"subject_mapping.json")
    for name, mapping in (("class", classes), ("subject", subjects)):
        if not mapping or sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError(f"Invalid/non-contiguous {name} mapping.")
    path = root/"preprocessed_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    required = {"recording_id", "subject", "subject_id", "class_name", "class_id",
                "processed_path", "processed_frames", "joints", "coordinates", "dtype"}
    if not fields or not required.issubset(fields):
        raise ValueError("Step 2 manifest missing required columns.")
    if (len(rows) != report["saved_recordings"] or len(classes) != report["num_classes"]
            or len(subjects) != report["num_subjects"] or not rows):
        raise ValueError("Step 2 manifest/mapping counts do not match its report.")
    ids, pairs, paths = set(), set(), set()
    for row in rows:
        subject, label = row["subject"], row["class_name"]
        if subjects.get(subject) != int(row["subject_id"]) or classes.get(label) != int(row["class_id"]):
            raise ValueError("Manifest IDs do not match class/subject mapping.")
        pair = (subject, label)
        relative = Path(row["processed_path"])
        p = (root/relative).resolve()
        if (relative.is_absolute() or root not in p.parents or not p.is_file() or p.suffix.lower() != ".npy"):
            raise ValueError(f"Missing/invalid processed recording path: {relative}")
        if row["recording_id"] in ids or pair in pairs or p in paths:
            raise ValueError("Duplicate recording ID, subject/class pair, or array path.")
        if (int(row["processed_frames"]) < 1 or int(row["joints"]) != len(MARKER_NAMES)
                or int(row["coordinates"]) != 3 or row["dtype"] != "float32"):
            raise ValueError("Invalid processed shape/dtype metadata.")
        ids.add(row["recording_id"]); pairs.add(pair); paths.add(p)
    if len(pairs) != len(classes) * len(subjects):
        raise ValueError("Expected complete subject/class coverage; review dataset before splitting.")
    # Explicit ID ordering is independent of filesystem enumeration.
    rows.sort(key=lambda r: r["recording_id"])
    return rows, fields, classes, subjects, hashlib.sha256(path.read_bytes()).hexdigest()


def create_folds(subject_mapping, k, seed, val_ratio):
    """Standard outer K-fold test partition; disjoint within-fold validation.

    Use one seeded permutation, divide it into k nonoverlapping test groups.
    For each outer fold, the validation subjects are selected from the next
    outer group in cyclic order, never from its own test group. This also
    avoids repeating validation subjects across runs for this protocol.
    """
    subjects = sorted(subject_mapping, key=subject_mapping.get)
    n = len(subjects)
    if k < 2 or n < k:
        raise ValueError("Need at least one subject per test fold.")
    if not (0 < val_ratio < 1-1/k):
        raise ValueError("Invalid validation proportion.")
    n_val = max(1, int(np.floor(n * val_ratio + .5)))
    order = np.random.default_rng(seed).permutation(subjects).tolist()
    outer = [a.tolist() for a in np.array_split(order, k)]
    if min(map(len, outer)) < n_val:
        raise ValueError("Validation size exceeds a test group; reduce VAL_RATIO or review protocol.")
    folds = []
    for i, group in enumerate(outer):
        test = set(group)
        val = set(outer[(i+1) % k][:n_val])
        train = set(subjects) - test - val
        if not train or not val or not test or train & val or train & test or val & test:
            raise ValueError("Invalid within-fold subject allocation.")
        ordered = lambda xs: sorted(xs, key=subject_mapping.get)
        folds.append({"train": ordered(train), "val": ordered(val), "test": ordered(test)})
    test_counts = Counter(s for f in folds for s in f["test"])
    val_counts = Counter(s for f in folds for s in f["val"])
    if set(test_counts) != set(subjects) or any(v != 1 for v in test_counts.values()):
        raise AssertionError("Outer test groups are not a true nonoverlapping K-fold partition.")
    if any(v > 1 for v in val_counts.values()):
        raise AssertionError("Validation subjects repeat across folds.")
    return folds


def merge_moments(a, b):
    """Combine independent population moments in float64 (stable parallel Welford)."""
    n1, m1, q1 = a
    n2, m2, q2 = b
    if n1 == 0:
        return n2, m2.copy(), q2.copy()
    if n2 == 0:
        return n1, m1.copy(), q1.copy()
    n = n1 + n2
    delta = m2 - m1
    return n, m1 + delta*(n2/n), q1 + q2 + delta*delta*(n1*n2/n)


def empty_moments():
    return 0, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)


def subject_moments(root, rows):
    """Compute independent per-signer summaries, not a global fitted normalizer.

    Each outer fold later merges only the training signers' summaries.
    No validation/test signer contributes to that fold's mean or std.
    The independent summaries are kept in memory, not exported.
    """
    moments = {}
    for index, row in enumerate(rows, 1):
        x = np.load(root/row["processed_path"], allow_pickle=False)
        expected = (int(row["processed_frames"]), len(MARKER_NAMES), 3)
        if x.shape != expected or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Array changed or invalid: {row['recording_id']}")
        a = x.reshape(-1, 3).astype(np.float64)
        mean = a.mean(axis=0)
        delta = a - mean
        batch = (len(a), mean, np.sum(delta*delta, axis=0))
        name = row["subject"]
        moments[name] = merge_moments(moments.get(name, empty_moments()), batch)
        if index % 200 == 0 or index == len(rows):
            print(f"Verified processed arrays: {index:,}/{len(rows):,}", flush=True)
    return moments


def training_scaler(moments, train_subjects):
    total = empty_moments()
    for name in train_subjects:
        total = merge_moments(total, moments[name])
    n, mean, m2 = total
    if n <= 0:
        raise ValueError("No training coordinates to fit normalization.")
    std = np.sqrt(np.maximum(m2/n, 0))
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Nonfinite normalization statistics.")
    # Constant axes map to zero after centering; scale is explicitly logged.
    constant = std < 1e-8
    scale = np.where(constant, 1.0, std)
    return dict(axis_order=["X", "Y", "Z"], fit_scope="training_subjects_only",
                mean=mean.tolist(), std=std.tolist(), scale=scale.tolist(),
                joint_frame_point_count=int(n), population_variance_ddof=0,
                constant_or_near_constant_axes=[axis for axis, flag in zip("XYZ", constant) if flag],
                training_subjects=list(train_subjects),
                transform="(coordinates - mean) / scale")


def plot_splits(out, splits, subject_mapping, counts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    path = out/"plots"; path.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    colors = {"train":"#376aa5","val":"#dfa83c","test":"#229779"}
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(path/f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    x = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bottom = np.zeros(len(counts), dtype=int)
    for part in ("train","val","test"):
        values = np.array([r[f"{part}_recordings"] for r in counts])
        ax.bar(x, values, bottom=bottom, color=colors[part], label=part.capitalize())
        bottom += values
    ax.set_xticks(x, [f"Fold {i+1}" for i in x])
    ax.set(ylabel="Recordings", title="Recording distribution across outer folds")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=.18)
    save(fig, "fold_recording_distribution")

    names = sorted(subject_mapping, key=subject_mapping.get)
    arr = np.zeros((len(names), len(splits)), dtype=int)
    for i, f in enumerate(splits):
        for j, name in enumerate(names):
            arr[j,i] = 2 if name in f["test"] else (1 if name in f["val"] else 0)
    fig, ax = plt.subplots(figsize=(7.5, max(5, min(18,len(names)*.26))))
    ax.imshow(arr, aspect="auto", cmap=ListedColormap(list(colors.values())),
              vmin=-.5,vmax=2.5,interpolation="nearest")
    ax.set_xticks(np.arange(len(splits)), [f"Fold {i+1}" for i in range(len(splits))])
    step = max(1, int(np.ceil(len(names)/55)))
    yt = np.arange(0,len(names),step)
    ax.set_yticks(yt, [names[i] for i in yt])
    ax.set(ylabel="Subject", title="Subject-disjoint fold membership")
    ax.legend(handles=[Patch(color=c,label=k.capitalize()) for k,c in colors.items()],
              loc="upper center", bbox_to_anchor=(.5,-.045), ncol=3, frameon=False)
    save(fig, "subject_fold_assignment")


def fresh_dir(path):
    candidate, i = path, 2
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        candidate = path.with_name(f"{path.name}_{i:02d}"); i += 1
    return candidate


def run_splits(preprocessed_dir, out_dir, k=NUM_FOLDS, seed=SEED_BASE, val_ratio=VAL_RATIO):
    root = Path(preprocessed_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Step 2 directory not found: {root}")
    if out == root or root in out.parents:
        raise ValueError("Save Step 3 outside the Step 2 directory.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output directory is not empty.")
    rows, fields, class_mapping, subject_mapping, manifest_hash = read_preprocessed(root)
    folds = create_folds(subject_mapping, k, seed, val_ratio)
    print(f"Detected {len(subject_mapping)} subjects, {len(class_mapping)} classes, {len(rows)} recordings.", flush=True)
    print("Verifying variable-length arrays and computing independent signer moments...", flush=True)
    moments = subject_moments(root, rows)

    out.mkdir(parents=True, exist_ok=True)
    count_rows, assignment_rows, stat_rows = [], [], []
    test_record_count = Counter()
    all_labels = set(class_mapping)
    for i, fold in enumerate(folds, 1):
        folder = out/f"fold_{i:02d}"; folder.mkdir()
        counts = {"fold":i}
        assigned = set()
        for split in ("train","val","test"):
            group = set(fold[split])
            selected = [r for r in rows if r["subject"] in group]
            ids = {r["recording_id"] for r in selected}
            if assigned & ids:
                raise AssertionError("Recording overlap inside a fold.")
            assigned |= ids
            if {r["class_name"] for r in selected} != all_labels:
                raise ValueError(f"Fold {i}, {split}: missing sign classes.")
            if split == "test":
                test_record_count.update(ids)
            counts[f"{split}_subjects"] = len(group)
            counts[f"{split}_recordings"] = len(selected)
            counts[f"{split}_classes"] = len({r["class_name"] for r in selected})
            for name in fold[split]:
                assignment_rows.append(dict(fold=i, subject=name, subject_id=subject_mapping[name], split=split))
            write_csv(folder/f"{split}.csv", fields, selected)
        if len(assigned) != len(rows):
            raise AssertionError("Fold does not cover all recordings.")
        normalizer = training_scaler(moments, fold["train"])
        normalizer["fold"] = i
        normalizer["source_preprocessed_manifest_sha256"] = manifest_hash
        write_json(folder/"normalization.json", normalizer)
        write_json(folder/"subjects.json", fold)
        for j, axis in enumerate("XYZ"):
            stat_rows.append(dict(fold=i, axis=axis, mean=normalizer["mean"][j],
                                  population_std=normalizer["std"][j], scale=normalizer["scale"][j],
                                  training_joint_frame_points=normalizer["joint_frame_point_count"]))
        count_rows.append(counts)
        print(f"Fold {i}: Train {counts['train_subjects']} subjects / {counts['train_recordings']} recordings | "
              f"Val {counts['val_subjects']} / {counts['val_recordings']} | "
              f"Test {counts['test_subjects']} / {counts['test_recordings']}", flush=True)
    if len(test_record_count) != len(rows) or any(v != 1 for v in test_record_count.values()):
        raise AssertionError("Each recording must be tested exactly once across outer folds.")
    write_csv(out/"fold_summary.csv", list(count_rows[0]), count_rows)
    write_csv(out/"subject_fold_assignments.csv", ["fold","subject","subject_id","split"], assignment_rows)
    write_csv(out/"fold_normalization_stats.csv", ["fold","axis","mean","population_std","scale","training_joint_frame_points"], stat_rows)
    write_json(out/"class_mapping.json", class_mapping)
    write_json(out/"subject_mapping.json", subject_mapping)
    report = dict(status="COMPLETED", num_folds=k, seed=seed, num_classes=len(class_mapping),
                  num_subjects=len(subject_mapping), total_recordings=len(rows),
                  protocol="shuffled subject-disjoint outer K-fold",
                  validation_policy="seeded next outer group; disjoint from current test group",
                  requested_validation_fraction=val_ratio, test_fraction_reference=1/k,
                  fold_counts=count_rows, within_fold_subject_overlap=0,
                  each_subject_tested_exactly_once=True, each_recording_tested_exactly_once=True,
                  validation_subjects_repeat_across_folds=False, all_classes_present_in_each_split=True,
                  normalization_fit_scope="training_subjects_only",
                  normalization_method="population per-axis Z-score pooling training frames and markers",
                  normalization_applied_later_by_data_loader=True, normalized_dataset_copies_created=False,
                  source_preprocessed_manifest_sha256=manifest_hash,
                  preprocessed_directory_name=root.name, ready_for_model_training=True)
    plot_splits(out, folds, subject_mapping, count_rows)
    write_json(out/"split_report.json", report)
    print("\n=== CROSS-VALIDATION SUMMARY ===")
    for name in ("num_folds","num_classes","num_subjects","total_recordings","within_fold_subject_overlap",
                 "each_subject_tested_exactly_once","each_recording_tested_exactly_once",
                 "all_classes_present_in_each_split","normalization_fit_scope","ready_for_model_training"):
        print(f"{name}: {report[name]}")
    print(f"Results saved in: {out}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=RESULTS_DIR/"step2_preprocessing")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR/"step3_cross_validation")
    parser.add_argument("--seed", type=int, default=SEED_BASE)
    args = parser.parse_args()
    if not np.isclose(TEST_RATIO, 1/NUM_FOLDS) or not np.isclose(TRAIN_RATIO+VAL_RATIO+TEST_RATIO, 1):
        raise ValueError("config.py split ratios must match the standard outer K-fold protocol.")
    run_splits(args.preprocessed_dir, fresh_dir(args.out_dir.resolve()), NUM_FOLDS, args.seed, VAL_RATIO)


if __name__ == "__main__":
    main()
