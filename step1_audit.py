"""Step 1: Read-only audit of per-marker NumPy sign-motion recordings.

Expected layout: dataset/PersonN/sign_name/ID_marker_name.npy.
Each subject/sign folder is ONE candidate recording, with one file per
marker ID. The leading numeric ID orders the markers; it is not a trial ID.
Run with F5 in Spyder, with config.py in the same directory.
Command line overrides: --data-dir, --out-dir, --expected-markers.
Only recognized .npy trajectories are candidates for training.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import DEFAULT_DATA_DIR, RESULTS_DIR, EXPECTED_MARKERS, MARKER_NAMES

PERSON = re.compile(r"Person\s*(\d+)", re.IGNORECASE)
MARKER = re.compile(r"(\d+)_(.+)\.npy", re.IGNORECASE)


def sort_key(value):
    return tuple((1, int(x)) if x.isdigit() else (0, x.casefold())
                 for x in re.split(r"(\d+)", str(value)))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scan_marker(path, headers_only):
    """Validate the shape and optionally all coordinate values."""
    a = np.load(path, mmap_mode="r" if headers_only else None, allow_pickle=False)
    if a.dtype.kind not in "iuf":
        raise ValueError(f"unsupported dtype {a.dtype}")
    shape = str(a.shape)
    if a.ndim == 2 and a.shape[1] == 3:
        xyz = a
    elif a.ndim == 3 and a.shape[1:] == (1, 3):
        xyz = a[:, 0, :]
    elif a.ndim == 1 and a.shape == (3,):
        xyz = a.reshape(1, 3)
    else:
        raise ValueError(f"unexpected shape {shape}; expected (T,3) or (T,1,3)")
    frames = len(xyz)
    if not frames:
        raise ValueError("empty trajectory")
    bad = zero = nan_count = inf_count = None
    if not headers_only:
        bad, zero, nan_count, inf_count = 0, 0, 0, 0
        # Bounded memory; even long recordings are read in small chunks.
        for i in range(0, frames, 65536):
            block = xyz[i:i + 65536]
            nan_count += int(np.count_nonzero(np.isnan(block)))
            inf_count += int(np.count_nonzero(np.isinf(block)))
            bad = nan_count + inf_count
            zero += int(np.count_nonzero(np.all(block == 0, axis=1)))
    return frames, shape, str(a.dtype), bad, zero, nan_count, inf_count


def make_plots(out, subjects, classes, usable_pairs, lengths, observed):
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

    def bar(names, counts, name, label):
        if not names:
            return
        fig, ax = plt.subplots(figsize=(max(9, min(18, len(names) * .13)), 4.5))
        x = np.arange(len(names))
        ax.bar(x, counts, color="#3266a8", width=.82)
        step = max(1, int(np.ceil(len(names) / 25)))
        ticks = x[::step]
        ax.set_xticks(ticks, [names[i] for i in ticks], rotation=65, ha="right")
        ax.set(xlabel=label, ylabel="Structurally valid recordings",
               title=f"Recording distribution by {label.lower()}")
        ax.grid(axis="y", alpha=.2)
        save(fig, name)

    bar(classes, [sum(usable_pairs[s, c] for s in subjects) for c in classes],
        "class_distribution", "Sign class")
    bar(subjects, [sum(usable_pairs[s, c] for c in classes) for s in subjects],
        "subject_distribution", "Subject")

    if lengths:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(lengths, bins=min(35, max(1, int(np.sqrt(len(lengths))))),
                color="#3266a8", edgecolor="white")
        ax.set(xlabel="Frames per recording", ylabel="Number of recordings",
               title="Temporal length distribution")
        ax.grid(axis="y", alpha=.2)
        save(fig, "frame_length_distribution")

    if subjects and classes:
        matrix = np.array([[usable_pairs[s, c] for c in classes] for s in subjects])
        fig, ax = plt.subplots(figsize=(max(10, min(20, len(classes)*.12)),
                                       max(4, min(12, len(subjects)*.22))))
        im = ax.imshow(matrix, aspect="auto", interpolation="nearest",
                       cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
        xt = np.arange(0, len(classes), max(1, int(np.ceil(len(classes)/24))))
        yt = np.arange(0, len(subjects), max(1, int(np.ceil(len(subjects)/25))))
        ax.set_xticks(xt, [classes[i] for i in xt], rotation=65, ha="right")
        ax.set_yticks(yt, [subjects[i] for i in yt])
        ax.set(xlabel="Sign class", ylabel="Subject", title="Subject × class coverage")
        fig.colorbar(im, ax=ax, label="Structurally valid recordings")
        save(fig, "subject_class_coverage")

    if observed:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        keys = sorted(observed)
        ax.bar([str(k) for k in keys], [observed[k] for k in keys], color="#3266a8")
        ax.set(xlabel="Distinct marker IDs per candidate recording",
               ylabel="Number of candidate recordings", title="Marker-count distribution")
        save(fig, "marker_count_distribution")


def audit(root, out, expected_markers, headers_only):
    if not root.is_dir():
        raise ValueError("Dataset root does not exist. Check --data-root.")
    if out == root or root in out.parents:
        raise ValueError("Output directory must be outside the raw dataset.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty; choose a fresh --out directory.")
    out.mkdir(parents=True, exist_ok=True)

    subjects = sorted((p for p in root.iterdir()
                       if p.is_dir() and PERSON.fullmatch(p.name)),
                      key=lambda p: sort_key(p.name))
    if not subjects:
        raise ValueError("No Person<number> folders found. Check the dataset root and layout.")
    subject_names = [p.name for p in subjects]
    duplicate_ids = sorted(k for k, v in Counter(
        int(PERSON.fullmatch(p.name).group(1)) for p in subjects).items() if v > 1)
    groups = {}
    class_folders = set()
    issues = []
    extensions = Counter()
    group_issues = defaultdict(set)
    expected_names = dict(enumerate(MARKER_NAMES, 1))
    expected = set(expected_names)
    if expected_markers != len(expected_names):
        raise ValueError("The expected marker count must match MARKER_NAMES in config.py.")
    marker_source = "verified ID-to-marker-name schema from config.py" 

    def issue(subject="", label="", recording="", file="", kind="", detail=""):
        issues.append(dict(subject=subject, class_name=label, recording=recording,
                           relative_file=file, issue=kind, detail=detail))

    for p in root.iterdir():
        if p.is_dir() and not PERSON.fullmatch(p.name):
            issue(file=p.name, kind="UNRECOGNIZED_ROOT_FOLDER")
        elif p.is_file() and p.suffix.casefold() == ".npy":
            issue(file=p.name, kind="NPY_OUTSIDE_EXPECTED_LAYOUT")
    for person_id in duplicate_ids:
        issue(kind="DUPLICATE_NUMERIC_SUBJECT_ID", detail=str(person_id))

    # A sign folder is a recording; the numeric filename prefix identifies
    # the marker, never the recording. Validate names as well as numeric IDs.
    for p in subjects:
        for d in sorted(p.iterdir(), key=lambda q: sort_key(q.name)):
            if not d.is_dir():
                if d.suffix.casefold() == ".npy":
                    issue(p.name, file=d.relative_to(root).as_posix(),
                          kind="NPY_OUTSIDE_EXPECTED_LAYOUT")
                continue
            class_folders.add((p.name, d.name))
            rec = "01"  # Folder is the recording; a constant local trial label.
            key = (p.name, d.name, rec)
            markers = defaultdict(list)
            for f in d.iterdir():
                relative = f.relative_to(root).as_posix()
                if f.is_dir():
                    issue(p.name, d.name, rec, relative, "NESTED_FOLDER_NOT_SCANNED",
                          "Expected one recording directly inside each sign folder")
                    group_issues[key].add("NESTED_FOLDER_NOT_SCANNED")
                    continue
                extensions[f.suffix.lower() or "(no extension)"] += 1
                if f.suffix.lower() != ".npy":
                    continue
                m = MARKER.fullmatch(f.name)
                if not m:
                    issue(p.name, d.name, rec, relative, "UNRECOGNIZED_NPY_FILENAME",
                          "Expected numeric marker ID followed by underscore and marker name")
                    group_issues[key].add("UNRECOGNIZED_NPY_FILENAME")
                    continue
                j, marker_label = int(m.group(1)), m.group(2)
                markers[j].append(f)
                if j in expected_names and marker_label.casefold() != expected_names[j].casefold():
                    issue(p.name, d.name, rec, relative, "MARKER_NAME_MISMATCH",
                          f"Marker ID {j}: expected {expected_names[j]}, found {marker_label}")
                    group_issues[key].add("MARKER_NAME_MISMATCH")
            if not markers:
                issue(p.name, d.name, rec, kind="NO_RECOGNIZED_MARKERS")
                group_issues[key].add("NO_RECOGNIZED_MARKERS")
            groups[key] = dict(markers)
        print(f"Inventory: {p.name} | candidate recordings: {len(groups):,}", flush=True)

    classes = sorted({c for _, c in class_folders}, key=sort_key)
    label_variants = defaultdict(set)
    for label in classes:
        label_variants[label.casefold().strip()].add(label)
    for variants in label_variants.values():
        if len(variants) > 1:
            issue(kind="POSSIBLE_DUPLICATE_CLASS_LABEL", detail=" | ".join(sorted(variants)))

    candidates, usable_pairs = Counter(), Counter()
    count_dist, shape_dist, dtype_dist = Counter(), Counter(), Counter()
    manifest, lengths = [], []
    full_finite_checked, checked_files = 0, 0
    nan_file_count = inf_file_count = empty_file_count = read_error_file_count = 0
    for idx, ((subject, label, rec), markers) in enumerate(
        sorted(groups.items(), key=lambda kv: tuple(sort_key(x) for x in kv[0])), 1
    ):
        candidates[subject, label] += 1
        present = set(markers)
        count_dist[len(present)] += 1
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        duplicate = sorted(j for j, paths in markers.items() if len(paths) > 1)
        problems = sorted(group_issues[subject, label, rec])
        for ids, kind in [(missing, "MISSING_MARKERS"), (extra, "EXTRA_MARKERS"),
                          (duplicate, "DUPLICATE_MARKERS")]:
            if ids:
                problems.append(kind)
                issue(subject, label, rec, kind=kind, detail=" ".join(map(str, ids)))

        frame_set = set()
        bad_total = zero_total = 0
        failed = False
        for j, paths in sorted(markers.items()):
            for file in paths:
                relative = file.relative_to(root).as_posix()
                checked_files += 1
                try:
                    frames, shape, dtype, bad, zero, nan_count, inf_count = scan_marker(file, headers_only)
                    frame_set.add(frames)
                    shape_dist[shape] += 1
                    dtype_dist[dtype] += 1
                    if not headers_only:
                        full_finite_checked += 1
                        bad_total += bad
                        zero_total += zero
                        nan_file_count += int(nan_count > 0)
                        inf_file_count += int(inf_count > 0)
                        if bad:
                            issue(subject, label, rec, relative, "NONFINITE_COORDINATES",
                                  f"{bad} NaN/Inf coordinate values")
                except Exception as exc:
                    failed = True
                    if str(exc) == "empty trajectory":
                        empty_file_count += 1
                    else:
                        read_error_file_count += 1
                    # Do not store machine-specific absolute paths in reports.
                    msg = str(exc).replace(str(root), "<DATA_ROOT>").replace(str(file), relative)
                    issue(subject, label, rec, relative, "ARRAY_READ_OR_SHAPE_ERROR",
                          f"{type(exc).__name__}: {msg}")
        if failed:
            problems.append("ARRAY_READ_OR_SHAPE_ERROR")
        if bad_total:
            problems.append("NONFINITE_COORDINATES")
        if len(frame_set) > 1:
            problems.append("UNEQUAL_FRAME_LENGTHS")
            issue(subject, label, rec, kind="UNEQUAL_FRAME_LENGTHS",
                  detail=" ".join(map(str, sorted(frame_set))))
        frames = next(iter(frame_set)) if len(frame_set) == 1 and not failed else None
        valid = not problems and frames is not None
        if valid:
            usable_pairs[subject, label] += 1
            lengths.append(frames)
        manifest.append(dict(subject=subject, class_name=label, recording=rec,
                             relative_folder=f"{subject}/{label}", marker_count=len(present),
                             marker_file_count=sum(map(len, markers.values())),
                             frames=frames if frames is not None else "",
                             missing_markers=" ".join(map(str, missing)),
                             extra_markers=" ".join(map(str, extra)),
                             duplicate_markers=" ".join(map(str, duplicate)),
                             nonfinite_coordinates="" if headers_only else bad_total,
                             all_zero_marker_frames="" if headers_only else zero_total,
                             structurally_valid=valid, quality_status=";".join(problems) or "OK"))
        if idx % 100 == 0 or idx == len(groups):
            print(f"Audit: {idx:,}/{len(groups):,} recordings", flush=True)

    coverage = [dict(subject=s, class_name=c, class_folder_present=(s,c) in class_folders,
                     candidate_recordings=candidates[s,c], valid_recordings=usable_pairs[s,c])
                for s in subject_names for c in classes]
    class_rows = [dict(class_name=c, subject_folders=sum((s,c) in class_folders for s in subject_names),
                       subjects_with_valid_recordings=sum(usable_pairs[s,c]>0 for s in subject_names),
                       candidate_recordings=sum(candidates[s,c] for s in subject_names),
                       valid_recordings=sum(usable_pairs[s,c] for s in subject_names)) for c in classes]
    subject_rows = [dict(subject=s, class_folders=sum((s,c) in class_folders for c in classes),
                         classes_with_valid_recordings=sum(usable_pairs[s,c]>0 for c in classes),
                         candidate_recordings=sum(candidates[s,c] for c in classes),
                         valid_recordings=sum(usable_pairs[s,c] for c in classes)) for s in subject_names]

    summary = dict(
        audit_status="COMPLETED",
        value_scan="headers_only" if headers_only else "all_coordinates",
        num_subjects=len(subject_names), num_classes=len(classes),
        sample_subjects=subject_names[:10], sample_classes=classes[:10],
        subjects_detected=len(subject_names), classes_detected=len(classes),
        total_files=extensions[".npy"],
        min_subjects_per_class=min((r["subjects_with_valid_recordings"] for r in class_rows), default=0),
        max_subjects_per_class=max((r["subjects_with_valid_recordings"] for r in class_rows), default=0),
        nan_file_count=None if headers_only else nan_file_count,
        inf_file_count=None if headers_only else inf_file_count,
        empty_file_count=empty_file_count,
        array_read_or_shape_error_file_count=read_error_file_count,
        observed_subject_class_pairs=len(class_folders),
        possible_subject_class_pairs=len(subject_names)*len(classes),
        pairs_with_valid_recordings=sum(r["valid_recordings"]>0 for r in coverage),
        pairs_without_valid_recordings=sum(r["valid_recordings"]==0 for r in coverage),
        pairs_with_multiple_valid_recordings=sum(r["valid_recordings"]>1 for r in coverage),
        npy_files_in_class_folders=extensions[".npy"],
        source_file_extensions=dict(extensions), candidate_recordings=len(groups),
        structurally_valid_recordings=len(lengths),
        invalid_recordings=len(groups)-len(lengths),
        marker_count_reference=len(expected), marker_id_reference=sorted(expected),
        marker_reference_source=marker_source,
        recording_grouping="one subject/sign folder per recording",
        marker_names_in_id_order=list(MARKER_NAMES),
        marker_count_distribution=dict(sorted(count_dist.items())),
        marker_files_checked=checked_files, marker_files_fully_value_checked=full_finite_checked,
        array_shape_distribution=dict(shape_dist), dtype_distribution=dict(dtype_dist),
        nonfinite_coordinate_count=None if headers_only else sum(r["nonfinite_coordinates"] for r in manifest),
        all_zero_marker_frames=None if headers_only else sum(r["all_zero_marker_frames"] for r in manifest),
        frame_statistics=None if not lengths else dict(
            minimum=min(lengths), maximum=max(lengths), mean=float(np.mean(lengths)),
            median=float(np.median(lengths)), std=float(np.std(lengths))),
        issue_counts=dict(Counter(r["issue"] for r in issues)),
        classes_with_valid_recordings=sum(r["valid_recordings"]>0 for r in class_rows),
        subjects_with_valid_recordings=sum(r["valid_recordings"]>0 for r in subject_rows),
        clean_structural_audit=bool(groups) and not issues and all(r["valid_recordings"]>0 for r in coverage),
        ready_for_preprocessing=bool(groups) and not headers_only and not issues
        and full_finite_checked == checked_files and all(r["valid_recordings"]>0 for r in coverage)
        and bool(expected_markers),
        note="Zero XYZ marker frames are counted, not automatically rejected. Structural checks do not establish label correctness or signer identity."
    )

    write_csv(out/"marker_schema.csv", ["marker_id","marker_name","expected_filename"],
              [dict(marker_id=i, marker_name=name, expected_filename=f"{i:02d}_{name}.npy")
               for i, name in expected_names.items()])
    write_csv(out/"recording_manifest.csv",
              ["subject","class_name","recording","relative_folder","marker_count","marker_file_count",
               "frames","missing_markers","extra_markers","duplicate_markers","nonfinite_coordinates",
               "all_zero_marker_frames","structurally_valid","quality_status"], manifest)
    write_csv(out/"data_issues.csv", ["subject","class_name","recording","relative_file","issue","detail"], issues)
    write_csv(out/"class_summary.csv", ["class_name","subject_folders","subjects_with_valid_recordings",
                                      "candidate_recordings","valid_recordings"], class_rows)
    write_csv(out/"subject_summary.csv", ["subject","class_folders","classes_with_valid_recordings",
                                        "candidate_recordings","valid_recordings"], subject_rows)
    write_csv(out/"subject_class_coverage.csv", ["subject","class_name","class_folder_present",
                                               "candidate_recordings","valid_recordings"], coverage)
    (out/"audit_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    make_plots(out, subject_names, classes, usable_pairs, lengths, count_dist)
    print("\nDATA AUDIT SUMMARY")
    for field in ("num_classes", "num_subjects", "total_files", "candidate_recordings",
                  "structurally_valid_recordings", "invalid_recordings", "marker_count_reference",
                  "min_subjects_per_class", "max_subjects_per_class", "pairs_without_valid_recordings",
                  "pairs_with_multiple_valid_recordings", "marker_files_checked", "nan_file_count",
                  "inf_file_count", "empty_file_count", "array_read_or_shape_error_file_count",
                  "frame_statistics", "issue_counts", "ready_for_preprocessing"):
        print(f"{field}: {summary[field]}")
    print(f"Reports saved in: {out}")
    if not groups:
        print("No subject/sign folders found. Review data_issues.csv and the dataset path.")
    return summary


def run_audit(data_dir, out_dir, expected_markers=EXPECTED_MARKERS, headers_only=False):
    """API usable directly from Spyder or another Python script."""
    return audit(Path(data_dir).expanduser().resolve(), Path(out_dir).expanduser().resolve(),
                 expected_markers, headers_only)


def fresh_output_dir(path):
    """Preserve previous audit results when F5 is pressed again."""
    path = Path(path)
    candidate = path
    index = 2
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        candidate = path.with_name(f"{path.name}_{index:02d}")
        index += 1
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--data-root", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", "--out", type=Path, default=RESULTS_DIR / "step1_audit_verified_schema")
    parser.add_argument("--expected-markers", type=int, default=EXPECTED_MARKERS,
                        help="Must equal the configured marker schema size")
    parser.add_argument("--headers-only", action="store_true", help="Skip coordinate value scans")
    args = parser.parse_args()
    if args.expected_markers != EXPECTED_MARKERS:
        parser.error("--expected-markers must equal the schema size in config.py")
    data_dir = args.data_dir.expanduser().resolve()
    print(f"Reading dataset: {data_dir}", flush=True)
    out = fresh_output_dir(args.out_dir.expanduser().resolve())
    return run_audit(data_dir, out, args.expected_markers, args.headers_only)


if __name__ == "__main__":
    main()
