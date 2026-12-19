"""Configuration for QMotion-Sign training and evaluation.

Class and subject counts are discovered from the dataset. Marker IDs and labels use the provided schema.
"""

import os
from pathlib import Path

# Default dataset root (override via --data-dir CLI argument)
# Local Spyder setting; use QMOTION_DATA_DIR or --data-dir to override.
DEFAULT_DATA_DIR = Path(os.environ.get("QMOTION_DATA_DIR", r"D:\project\through rose_npy"))
RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Verified marker order from the provided filenames.
# Tuple index + 1 is the marker ID; this is not a recording ID.
MARKER_NAMES = (
    "Face1",  # 01
    "Face2",  # 02
    "Face3",  # 03
    "Face4",  # 04
    "Face5",  # 05
    "Face6",  # 06
    "Face7",  # 07
    "Face8",  # 08
    "Face9",  # 09
    "Face10",  # 10
    "Face11",  # 11
    "Face12",  # 12
    "Face13",  # 13
    "Face14",  # 14
    "Face15",  # 15
    "Face16",  # 16
    "Shoulders1",  # 17
    "Shoulders2",  # 18
    "Shoulders3",  # 19
    "LeftUpperArm1",  # 20
    "RightUpperArm1",  # 21
    "LeftForeArm1",  # 22
    "LeftForeArm2",  # 23
    "RightForeArm1",  # 24
    "RightForeArm2",  # 25
    "LeftHand1",  # 26
    "LeftHand2",  # 27
    "LeftHand3",  # 28
    "LeftHand4",  # 29
    "LeftHand5",  # 30
    "LeftHand6",  # 31
    "RightHand1",  # 32
    "RightHand2",  # 33
    "RightHand3",  # 34
    "RightHand4",  # 35
    "RightHand5",  # 36
    "RightHand6",  # 37
    "LeftThumb1",  # 38
    "LeftThumb2",  # 39
    "LeftFinA1",  # 40
    "LeftFinA2",  # 41
    "LeftFinB1",  # 42
    "LeftFinB2",  # 43
    "LeftFinC1",  # 44
    "LeftFinC2",  # 45
    "LeftFinD1",  # 46
    "LeftFinD2",  # 47
    "RightThumb1",  # 48
    "RightThumb2",  # 49
    "RightFinA1",  # 50
    "RightFinA2",  # 51
    "RightFinB1",  # 52
    "RightFinB2",  # 53
    "RightFinC1",  # 54
    "RightFinC2",  # 55
    "RightFinD1",  # 56
    "RightFinD2",  # 57
    "RightUpperArm3",  # 58
    "RightForeArm4",  # 59
)
EXPECTED_MARKERS = len(MARKER_NAMES)

# Standard subject-disjoint five-fold outer evaluation.
# Each subject is held out for testing once (one fifth of subjects).
# Validation is selected from the four non-test folds.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

# Evaluation protocol (Table II-B)
NUM_FOLDS = 5
SEED_BASE = 2026

# Training hyperparameters (Table II-B)
BATCH_SIZE = 100
EPOCHS = 150
WARMUP_EPOCHS = 5
LR = 2e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
TRIPLET_MARGIN = 0.05
TRIPLET_LAMBDA = 1.0
SMOOTHING_WINDOW = 5

# Classifiers to benchmark sequentially (Table II-A & Table III)
CLASSIFIER_NAMES = ["ANN", "MLP", "ResMLP", "1D-ResNet", "1D-Transformer"]
