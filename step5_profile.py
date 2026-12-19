"""Batch-1 FP32 computational profiling. No training, no fabricated metrics.

Copy to the existing QMotion project folder (next to qmotion_models.py).
External baselines require actual implementation adapters; see README.
"""
from __future__ import annotations
import argparse
import csv
import gc
import importlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASELINES = (
    "Joint Transformer", "LieNet", "ST-GCN", "BlockGCN",
    "ProtoGCN", "SkateFormer", "Siformer",
)
HEADS = ("ANN", "MLP", "ResMLP", "1D-ResNet", "1D-Transformer")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pre", type=Path, default=ROOT / "results/step2_preprocessing")
    p.add_argument("--splits", type=Path, default=ROOT / "results/step3_cross_validation")
    p.add_argument("--training", type=Path, default=ROOT / "results/step4_training")
    p.add_argument("--out", type=Path, default=ROOT / "results/step5_profile")
    p.add_argument("--group", choices=["table", "heads", "baselines"], default="table")
    p.add_argument("--classes", type=int, help="Override inferred class count for architecture-only profiling")
    p.add_argument("--sample", type=Path, help="Optional actual preprocessed T x J x 3 .npy file")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--frames", type=int, default=64, help="Sampled frames for external baselines")
    return p.parse_args()


def select_sample(a):
    fold = a.splits / "fold_01"
    if a.sample:
        path = a.sample.resolve()
    else:
        manifest = fold / "test.csv"
        if not manifest.exists():
            manifest = a.pre / "preprocessed_manifest.csv"
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: (int(r["processed_frames"]), r["recording_id"]))
        path = a.pre / rows[len(rows)//2]["processed_path"]
    x = np.load(path, allow_pickle=False).astype(np.float32)
    if x.ndim != 3 or x.shape[-1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Sample must be finite T x J x 3.")
    norm = fold / "normalization.json"
    if norm.exists():
        n = read_json(norm)
        x = (x - np.asarray(n["mean"], dtype=np.float32)) / np.asarray(n["scale"], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite normalized input")
    return torch.from_numpy(np.ascontiguousarray(x)), str(path), str(norm) if norm.exists() else "none"


def build_qmotion(name, classes, x, a, dataset_classes):
    from qmotion_models import QMotionModel
    model = QMotionModel(name, int(x.shape[1]), classes, chunk=1)
    checkpoint = a.training / name.replace("1D-", "1D_") / "fold_01/best_model.pt"
    if not checkpoint.exists():
        checkpoint = a.training / name / "fold_01/best_model.pt"
    # Only load checkpoint from the user's own trusted local training run.
    if checkpoint.exists() and classes == dataset_classes:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if len(state["class_names"]) != classes:
            raise ValueError("Checkpoint class count mismatch")
        model.load_state_dict(state["model"], strict=True)
        source = str(checkpoint)
    else:
        source = "randomly initialized architecture; no accuracy claim"
    return model, ([x],), source, "native length"


def build_external(name, classes, x, a):
    # Deliberately do NOT substitute invented networks for named baselines.
    try:
        adapters = importlib.import_module("baseline_adapters")
    except ModuleNotFoundError as e:
        if e.name == "baseline_adapters":
            raise FileNotFoundError("Missing baseline_adapters.py and actual implementation") from e
        raise
    if name not in adapters.FACTORIES:
        raise FileNotFoundError("Actual implementation not registered: " + name)
    ids = torch.linspace(0, len(x)-1, a.frames).round().long()
    sampled = x.index_select(0, ids)
    # Factory returns model, input tuple, source/config description.
    model, inputs, source = adapters.FACTORIES[name](classes, sampled)
    if not isinstance(model, torch.nn.Module) or not isinstance(inputs, tuple) or not source:
        raise TypeError("Factory must return (nn.Module, tuple of forward arguments, source description)")
    return model, inputs, str(source), f"{a.frames} sampled frames"


def transfer(obj):
    if isinstance(obj, torch.Tensor):
        return obj.to("cuda", dtype=torch.float32 if obj.is_floating_point() else obj.dtype)
    if isinstance(obj, tuple):
        return tuple(transfer(v) for v in obj)
    if isinstance(obj, list):
        return [transfer(v) for v in obj]
    if isinstance(obj, dict):
        return {k: transfer(v) for k,v in obj.items()}
    return obj


def count_flops(model, inputs):
    # PyTorch's registered FLOP formulas. Unregistered ops are NOT counted.
    # Do not present this number as total FLOPs without verifying full operator coverage.
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(*inputs)
        count = int(counter.get_total_flops())
        return (count / 1e9 if count else None, "PyTorch registered FLOPs only; verify operator coverage")
    except Exception as e:
        return None, f"FLOP counting unavailable: {type(e).__name__}: {e}"


def profile(model, inputs, classes, warmup, repeats):
    model = model.float().cuda().eval()
    inputs = transfer(inputs)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    torch.cuda.synchronize()
    with torch.inference_mode():
        result = model(*inputs)
        logits = result[0] if isinstance(result, (list, tuple)) else result
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, classes):
            raise ValueError("Expected one sequence of logits with shape (1, num_classes); adapt model output")
        if not torch.isfinite(logits).all().item():
            raise ValueError("Nonfinite logits")
        del result, logits
        for _ in range(warmup):
            model(*inputs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline_bytes = torch.cuda.memory_allocated()
        durations = []
        for _ in range(repeats):
            # Synchronized wall latency includes Python/dispatch; excludes disk I/O
            # and transfer of input tensors, but includes internal model transfers.
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(*inputs)
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - t) * 1000)
        peak = torch.cuda.max_memory_allocated()
    flop_value, flop_note = count_flops(model, inputs)
    torch.cuda.synchronize()
    return {
        "Params_M": round(params/1e6, 6),
        "trainable_params": trainable,
        "GFLOPs_counted_per_seq": flop_value,
        "FLOPs_note": flop_note,
        "Latency_ms_mean": round(statistics.mean(durations), 6),
        "Latency_ms_median": round(statistics.median(durations), 6),
        "Latency_ms_p95": round(float(np.percentile(durations, 95)), 6),
        "Peak_allocated_MiB": round(peak/1048576, 6),
        "Forward_extra_MiB": round((peak-baseline_bytes)/1048576, 6),
        "Parameter_memory_MiB": round(weights/1048576, 6),
    }


def save_outputs(a, rows, protocol):
    a.out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (a.out / "complexity_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (a.out / "profiling_report.json").write_text(
        json.dumps({"protocol": protocol, "results": rows}, indent=2), encoding="utf-8"
    )


def main():
    a = args_parser()
    if a.warmup < 1 or a.repeats < 1 or a.frames < 1:
        raise ValueError("Positive warmup, repetitions and frames required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in this Python environment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(2026)
    mapping = a.pre / "class_mapping.json"
    dataset_classes = len(read_json(mapping)) if mapping.exists() else None
    classes = a.classes if a.classes is not None else dataset_classes
    if classes is None or classes < 2:
        raise ValueError("No class map found; pass --classes for architecture profiling")
    x, sample_path, normalizer = select_sample(a)
    if a.group == "heads":
        names = HEADS
    elif a.group == "baselines":
        names = BASELINES
    else:
        names = ("ANN",) + BASELINES
    protocol = dict(gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                    cuda_version=str(torch.version.cuda), precision="FP32; TF32 disabled",
                    classes=classes, dataset_class_count=dataset_classes,
                    native_frames=int(x.shape[0]), joints=int(x.shape[1]), sample=sample_path,
                    normalization=normalizer, batch_size=1, warmup=a.warmup, repeats=a.repeats,
                    memory_scope="PyTorch CUDA peak allocated bytes; not total driver memory",
                    flops_scope="Registered operations only; not guaranteed complete",
                    purpose="Inference profiling only; never trains or measures recognition accuracy")
    print(json.dumps(protocol, indent=2), flush=True)
    rows = []
    for name in names:
        print("\nProfiling:", name, flush=True)
        row = {"Method": "QMotion-Sign ("+name+")" if name in HEADS else name,
               "Status": "pending"}
        model = inputs = None
        try:
            torch.cuda.empty_cache()
            if name in HEADS:
                model, inputs, source, temporal = build_qmotion(name, classes, x, a, dataset_classes)
            else:
                model, inputs, source, temporal = build_external(name, classes, x, a)
            row.update(Model_source=source, Temporal_input=temporal, Output_classes=classes)
            row.update(profile(model, inputs, classes, a.warmup, a.repeats))
            row["Status"] = "profiled; FLOP coverage needs validation"
            print(row, flush=True)
        except Exception as e:
            row.update(Status="not profiled", Error=f"{type(e).__name__}: {e}")
            print(row["Error"], flush=True)
        finally:
            del model, inputs
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)
        save_outputs(a, rows, protocol)
    print("\nSaved:", a.out.resolve())
    if any(r["Status"] == "not profiled" for r in rows):
        print("Some methods were not profiled. See Error column; missing models are not assigned values.")
    return 0


if __name__ == "__main__":
    main()
