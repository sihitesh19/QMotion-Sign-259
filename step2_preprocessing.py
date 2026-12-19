"""QMotion-Sign Step 2: recording-local preprocessing (paper Table II-B).

Works with the verified-marker-schema config.py and audit output.
No data splits, fitted normalization, model training, or resampling here.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

from config import DEFAULT_DATA_DIR, RESULTS_DIR, MARKER_NAMES, SMOOTHING_WINDOW

MARKER = re.compile(r"(\d+)_(.+)\.npy", re.IGNORECASE)
SCHEMA = dict(enumerate(MARKER_NAMES, 1))
JOINTS = len(SCHEMA)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_audit(audit_dir):
    report = json.loads((audit_dir / "audit_report.json").read_text(encoding="utf-8"))
    if not report.get("ready_for_preprocessing"):
        raise ValueError("Audit is not ready for preprocessing. Resolve Step 1 issues first.")
    if report.get("marker_names_in_id_order") != list(MARKER_NAMES):
        raise ValueError("Audit marker order does not match config.py.")
    if report.get("value_scan") != "all_coordinates":
        raise ValueError("Run the full audit, not a headers-only audit.")
    path = audit_dir / "recording_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != report["structurally_valid_recordings"]:
        raise ValueError("Audit report and recording manifest are inconsistent.")
    if any(r["structurally_valid"].casefold() != "true" for r in rows):
        raise ValueError("Audit manifest contains an invalid recording.")
    pairs = {(r["subject"], r["class_name"]) for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("Expected just one recording per subject/sign folder.")
    subjects = sorted({r["subject"] for r in rows})
    labels = sorted({r["class_name"] for r in rows})
    if (len(subjects), len(labels)) != (report["num_subjects"], report["num_classes"]):
        raise ValueError("Manifest subject/class counts disagree with audit report.")
    if len(pairs) != len(subjects) * len(labels):
        raise ValueError("Subject-class coverage differs from the completed balanced audit.")
    return rows, subjects, labels, hashlib.sha256(path.read_bytes()).hexdigest()


def load_recording(root, row):
    """Revalidate the marker schema and stack all trajectories in numeric ID order."""
    relative = Path(row["relative_folder"])
    if relative.is_absolute() or relative.parts != (row["subject"], row["class_name"]):
        raise ValueError("Unexpected recording-relative path")
    folder = (root / relative).resolve()
    if root not in folder.parents or not folder.is_dir():
        raise ValueError("Recording folder missing or outside dataset root")
    files = {}
    for file in folder.iterdir():
        if file.is_dir():
            raise ValueError("Unexpected nested directory in recording")
        if file.suffix.casefold() != ".npy":
            continue
        m = MARKER.fullmatch(file.name)
        if not m:
            raise ValueError(f"Unrecognized marker filename: {file.name}")
        marker_id = int(m.group(1))
        if marker_id not in SCHEMA or SCHEMA[marker_id].casefold() != m.group(2).casefold():
            raise ValueError(f"Unexpected marker ID/name: {file.name}")
        if marker_id in files:
            raise ValueError(f"Duplicate marker ID {marker_id}")
        files[marker_id] = file
    if set(files) != set(SCHEMA):
        raise ValueError(f"Missing marker IDs: {sorted(set(SCHEMA)-set(files))}")
    frames = int(row["frames"])
    if frames <= 0:
        raise ValueError("Invalid audited frame count")
    x = np.empty((frames, JOINTS, 3), dtype=np.float32)
    for i in SCHEMA:
        a = np.load(files[i], allow_pickle=False)
        if a.ndim == 3 and a.shape[1:] == (1, 3):
            a = a[:, 0, :]
        elif a.ndim == 1 and a.shape == (3,):
            a = a.reshape(1, 3)
        if a.shape != (frames, 3) or a.dtype.kind not in "iuf":
            raise ValueError(f"Marker {i} has changed shape or dtype since audit")
        with np.errstate(over="ignore", invalid="ignore"):
            x[:, i-1, :] = a
        if not np.isfinite(x[:, i-1, :]).all():
            raise ValueError(f"Marker {i} contains nonfinite values after float32 conversion")
    return x


def clean_sequence(x, window):
    """Trim whole-skeleton zero padding and apply a centered moving average.

    A complete all-zero skeleton at the start/end is interpreted as padding.
    Interior all-zero skeleton frames are flagged, never silently interpolated.
    Zero individual marker coordinates alone are not assumed to be padding.
    """
    if x.ndim != 3 or x.shape[1:] != (JOINTS, 3) or len(x) == 0:
        raise ValueError(f"Unexpected combined shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Unexpected nonfinite coordinates")
    if not isinstance(window, int) or window < 1 or window % 2 == 0:
        raise ValueError("Moving-average window must be a positive odd integer")
    good = np.any(x != 0, axis=(1, 2))
    valid = np.flatnonzero(good)
    if not len(valid):
        raise ValueError("All frames have an all-zero skeleton")
    start, stop = int(valid[0]), int(valid[-1]) + 1
    trimmed = x[start:stop]
    interior = int(np.count_nonzero(~good[start:stop]))
    if interior:
        raise ValueError(f"{interior} interior all-zero skeleton frames; manual review required")
    # Replicate boundary values only to evaluate the centered filter.
    # No padded/resampled frames are added to the saved sequence.
    pad = window // 2
    padded = np.pad(trimmed, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    smooth = np.zeros(trimmed.shape, dtype=np.float64)
    for offset in range(window):
        smooth += padded[offset:offset+len(trimmed)]
    smooth = np.ascontiguousarray(smooth / window, dtype=np.float32)
    if smooth.shape != trimmed.shape or not np.isfinite(smooth).all():
        raise ValueError("Invalid filtered sequence")
    partial_zeros = int(np.count_nonzero(np.all(trimmed == 0, axis=2)))
    return smooth, trimmed, start, len(x)-stop, partial_zeros


def plot_results(out, rows, example):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_dir = out / "plots"
    plot_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(plot_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    if rows:
        before = np.array([r["original_frames"] for r in rows])
        after = np.array([r["processed_frames"] for r in rows])
        removed = before - after
        fig, ax = plt.subplots(figsize=(8, 4.5))
        lo, hi = int(min(after.min(), before.min())), int(max(after.max(), before.max()))
        bins = np.linspace(lo-.5, hi+.5, min(35, max(2, hi-lo+2)))
        ax.hist(before, bins, histtype="step", linewidth=2, label="Original", color="#49566b")
        ax.hist(after, bins, alpha=.55, label="After trimming and smoothing", color="#218b87")
        ax.set(xlabel="Frames per recording", ylabel="Recordings",
               title="Sequence lengths before and after preprocessing")
        ax.legend(frameon=False)
        save(fig, "sequence_length_before_after")

        fig, ax = plt.subplots(figsize=(7, 4.5))
        values, counts = np.unique(removed, return_counts=True)
        ax.bar(["No trimming", "Trimmed"],
               [int(counts[values == 0].sum()), int(counts[values > 0].sum())],
               color=["#3266a8", "#218b87"])
        ax.set(ylabel="Recordings", title="Boundary-padding removal")
        save(fig, "padding_removal_summary")

    if example is not None:
        raw, smooth, name, subject, label = example
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        for i, ax in enumerate(axes):
            ax.plot(raw[:, i], color="#8492a6", alpha=.8, linewidth=1, label="Before smoothing")
            ax.plot(smooth[:, i], color="#126e73", linewidth=1.3, label="After smoothing")
            ax.set_ylabel("XYZ"[i] + " coordinate")
        axes[0].legend(frameon=False)
        axes[-1].set_xlabel("Frame (after boundary trimming)")
        fig.suptitle(f"Example marker smoothing: {name} — {label} ({subject})")
        save(fig, "example_marker_smoothing")
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(*raw.T, color="#8492a6", alpha=.65, label="Before smoothing")
        ax.plot(*smooth.T, color="#126e73", label="After smoothing")
        ax.set(xlabel="X", ylabel="Y", zlabel="Z", title=f"Example 3D trajectory: {name}")
        ax.legend(frameon=False)
        save(fig, "example_3d_trajectory")


def fresh_dir(path):
    p, i = path, 2
    while p.exists() and (not p.is_dir() or any(p.iterdir())):
        p = path.with_name(f"{path.name}_{i:02d}")
        i += 1
    return p


def run_preprocessing(data_dir, audit_dir, out_dir, window=SMOOTHING_WINDOW):
    root = Path(data_dir).expanduser().resolve()
    audit_dir = Path(audit_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if out == root or root in out.parents:
        raise ValueError("Output directory must be outside the raw dataset")
    if out == audit_dir or audit_dir in out.parents:
        raise ValueError("Choose a separate output directory, outside audit results")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output directory already has files")
    rows, subjects, labels, source_hash = read_audit(audit_dir)
    out.mkdir(parents=True, exist_ok=True)
    estimated_bytes = sum(int(r["frames"]) for r in rows) * JOINTS * 3 * 4
    if shutil.disk_usage(out).free < estimated_bytes + 50 * 1024 * 1024:
        raise OSError(f"Not enough disk space: need approximately {estimated_bytes/1e9:.2f} GB plus output overhead")
    label_ids = {name: i for i, name in enumerate(labels)}
    subject_ids = {name: i for i, name in enumerate(subjects)}
    example = None
    manifest, errors = [], []
    for i, row in enumerate(rows, 1):
        try:
            x = load_recording(root, row)
            smooth, trimmed, lead, tail, zero_markers = clean_sequence(x, window)
            # Generated stable numeric filename; class/subject labels live in manifest.
            relative_output = Path("sequences") / f"recording_{i:06d}.npy"
            dest = out / relative_output
            dest.parent.mkdir(exist_ok=True)
            np.save(dest, smooth, allow_pickle=False)
            manifest.append(dict(recording_id=f"recording_{i:06d}", subject=row["subject"],
                                 subject_id=subject_ids[row["subject"]], class_name=row["class_name"],
                                 class_id=label_ids[row["class_name"]],
                                 source_folder=row["relative_folder"],
                                 processed_path=relative_output.as_posix(),
                                 original_frames=len(x), processed_frames=len(smooth),
                                 leading_padding_removed=lead, trailing_padding_removed=tail,
                                 zero_marker_frames=zero_markers, joints=JOINTS, coordinates=3,
                                 dtype="float32"))
            # First successful recording; choose most-moving marker for a reproducible example.
            if example is None:
                movement = np.linalg.norm(np.diff(trimmed.astype(np.float64), axis=0), axis=2).sum(axis=0)
                j = int(np.argmax(movement))
                example = (trimmed[:, j, :].copy(), smooth[:, j, :].copy(),
                           SCHEMA[j+1], row["subject"], row["class_name"])
        except (ValueError, OSError, KeyError) as exc:
            errors.append(dict(subject=row["subject"], class_name=row["class_name"],
                               source_folder=row["relative_folder"],
                               issue=str(exc).replace(str(root), "<DATA_ROOT>")))
        if i % 100 == 0 or i == len(rows):
            print(f"Preprocessing: {i:,}/{len(rows):,} | saved: {len(manifest):,} | issues: {len(errors):,}", flush=True)

    ready = len(manifest) == len(rows) and not errors
    lengths = [r["processed_frames"] for r in manifest]
    stats = {} if not lengths else dict(minimum=min(lengths), maximum=max(lengths),
                                        mean=float(np.mean(lengths)), median=float(np.median(lengths)),
                                        std=float(np.std(lengths)))
    summary = dict(preprocessing_status="COMPLETED" if ready else "REVIEW_REQUIRED",
                   input_recordings=len(rows), saved_recordings=len(manifest), failed_recordings=len(errors),
                   num_classes=len(labels), num_subjects=len(subjects), marker_count=JOINTS,
                   coordinate_dimensions=3, feature_dimensions_after_future_encoder=JOINTS*3,
                   smoothing_window=window, smoothing_boundary_policy="centered mean with edge replication",
                   trimming_policy="only leading/trailing all-zero complete skeleton frames",
                   interior_invalid_policy="flag recording; never silently interpolate/drop frames",
                   recordings_with_boundary_trim=sum(r["leading_padding_removed"]+r["trailing_padding_removed"]>0 for r in manifest),
                   total_leading_frames_removed=sum(r["leading_padding_removed"] for r in manifest),
                   total_trailing_frames_removed=sum(r["trailing_padding_removed"] for r in manifest),
                   zero_marker_frames_after_boundary_trim=sum(r["zero_marker_frames"] for r in manifest),
                   processed_frame_statistics=stats, total_processed_frames=sum(lengths),
                   saved_coordinate_bytes=sum(lengths)*JOINTS*3*4,
                   temporal_resampling=False, fitted_normalization=False,
                   normalization_plan="Fit per-axis Z-score exclusively on training subjects within each fold.",
                   source_audit_manifest_sha256=source_hash, marker_names_in_id_order=list(MARKER_NAMES),
                   ready_for_subject_independent_splitting=ready)
    write_csv(out/"preprocessed_manifest.csv",
              ["recording_id","subject","subject_id","class_name","class_id","source_folder","processed_path",
               "original_frames","processed_frames","leading_padding_removed","trailing_padding_removed",
               "zero_marker_frames","joints","coordinates","dtype"], manifest)
    write_csv(out/"preprocessing_issues.csv", ["subject","class_name","source_folder","issue"], errors)
    write_json(out/"class_mapping.json", label_ids)
    write_json(out/"subject_mapping.json", subject_ids)
    write_json(out/"preprocessing_report.json", summary)
    plot_results(out, manifest, example)
    print("\n=== PREPROCESSING SUMMARY ===")
    for name in ("input_recordings","saved_recordings","failed_recordings","num_classes","num_subjects",
                 "marker_count","recordings_with_boundary_trim","total_leading_frames_removed",
                 "total_trailing_frames_removed","zero_marker_frames_after_boundary_trim",
                 "processed_frame_statistics","ready_for_subject_independent_splitting"):
        print(f"{name}: {summary[name]}")
    print(f"Results saved in: {out}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--audit-dir", type=Path, default=RESULTS_DIR/"step1_audit_verified_schema")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR/"step2_preprocessing")
    args = parser.parse_args()
    out = fresh_dir(args.out_dir.expanduser().resolve())
    run_preprocessing(args.data_dir, args.audit_dir, out)


if __name__ == "__main__":
    main()
