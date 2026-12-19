# QMotion-Sign: 5-Classifier Signer-Disjoint Benchmark

PyTorch implementation of **QMotion-Sign** (Joint-Wise Learnable Recurrent Quantum Rotations for Skeleton-Based Sign Language Recognition), supporting dynamic dataset discovery (no hardcoded class or subject counts) and sequential 5-fold signer-disjoint evaluation (60% train / 10% val / 30% test).

## Setup
```powershell
pip install -r requirements.txt
```

## Step 1: Data Audit
```powershell
python step1_audit.py --data-dir "E:\hitesh\through rose"
```
Outputs `results/audit_report.json` and `results/audit_seq_lengths.png`.

## Step 2: Run 5-Fold Benchmark (All 5 Classifiers)
```powershell
python run_all.py --data-dir "E:\hitesh\through rose"
```
Runs `ANN`, `MLP`, `ResMLP`, `1D-ResNet`, and `1D-Transformer` sequentially, resets GPU memory between models, and saves:
- `results/summary_table.csv` & `results/summary_table.md`
- `results/cm_<model>.png` (5-fold aggregated confusion matrices)
- `results/curves_<model>.png` (loss and validation accuracy curves)
- `results/comparison_bar.png` (Top-1 Accuracy & Macro-F1 comparison)
