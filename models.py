"""QMotion-Sign recurrent Bloch-state encoder and 5 classifier backbones."""

import torch
import torch.nn as nn


def euler_zyx_matrices(angles: torch.Tensor) -> torch.Tensor:
    """Build Rz(z) @ Ry(y) @ Rx(x) rotation matrices for arbitrary batch dims.

    Args:
        angles: Tensor of shape (..., 3) with [rx, ry, rz].
    Returns:
        Rotation matrices of shape (..., 3, 3).
    """
    rx, ry, rz = angles[..., 0], angles[..., 1], angles[..., 2]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx

    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx

    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class QuantumBlochEncoder(nn.Module):
    """Joint-wise displacement-driven recurrent Bloch-state encoder."""

    def __init__(self, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        eye = torch.eye(3).unsqueeze(0).repeat(num_joints, 1, 1)
        self.B = nn.Parameter(eye.clone())
        self.c = nn.Parameter(torch.zeros(num_joints, 3))
        self.A = nn.Parameter(eye.clone())

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode (B, T, J, 3) into terminal Bloch readout (B, 3*J)."""
        bsz, max_t, j_cnt, _ = x.shape

        # Initial Bloch state from frame 0
        p0 = x[:, 0]  # (B, J, 3)
        phi0 = torch.einsum("jkl,bjl->bjk", self.B, p0) + self.c.unsqueeze(0)
        R0 = euler_zyx_matrices(phi0)  # (B, J, 3, 3)
        ez = torch.tensor([0.0, 0.0, 1.0], device=x.device, dtype=x.dtype)
        r = torch.einsum("bjkl,l->bjk", R0, ez)  # (B, J, 3)

        if max_t > 1:
            disp = x[:, 1:] - x[:, :-1]  # (B, T-1, J, 3)
            theta = torch.einsum("jkl,btjl->btjk", self.A, disp)
            R_seq = euler_zyx_matrices(theta)  # (B, T-1, J, 3, 3)

            for t in range(max_t - 1):
                active = (lengths > (t + 1)).view(bsz, 1, 1)
                r_next = torch.einsum("bjkl,bjl->bjk", R_seq[:, t], r)
                r = torch.where(active, r_next, r)

        return r.reshape(bsz, j_cnt * 3)


class ANNClassifier(nn.Module):
    def __init__(self, num_joints: int, num_classes: int):
        super().__init__()
        in_dim = num_joints * 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f)


class MLPClassifier(nn.Module):
    def __init__(self, num_joints: int, num_classes: int):
        super().__init__()
        in_dim = num_joints * 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 1024, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResMLPClassifier(nn.Module):
    def __init__(self, num_joints: int, num_classes: int):
        super().__init__()
        self.proj = nn.Linear(num_joints * 3, 512)
        self.blocks = nn.Sequential(
            ResMLPBlock(512, 1024, 0.2),
            ResMLPBlock(512, 1024, 0.2),
            ResMLPBlock(512, 1024, 0.2),
        )
        self.head = nn.Linear(512, num_classes)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.proj(f)))


class ResNet1DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet1DClassifier(nn.Module):
    def __init__(self, num_joints: int, num_classes: int):
        super().__init__()
        self.num_joints = num_joints
        self.stem = nn.Sequential(
            nn.Conv1d(3, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResNet1DBlock(128, 128, 0.3),
            ResNet1DBlock(128, 128, 0.3),
            ResNet1DBlock(128, 256, 0.3),
            ResNet1DBlock(256, 256, 0.3),
        )
        self.head = nn.Linear(256, num_classes)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        x = f.view(f.shape[0], self.num_joints, 3).transpose(1, 2)  # (B, 3, J)
        x = self.blocks(self.stem(x))
        x = x.mean(dim=-1)
        return self.head(x)


class Transformer1DClassifier(nn.Module):
    def __init__(self, num_joints: int, num_classes: int):
        super().__init__()
        self.num_joints = num_joints
        self.proj = nn.Linear(3, 64)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64, num_classes)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        x = f.view(f.shape[0], self.num_joints, 3)  # (B, J, 3)
        x = self.proj(x)
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))
        return self.head(x)


class QMotionSignModel(nn.Module):
    """Full QMotion-Sign model: QuantumBlochEncoder + selected classifier."""

    def __init__(self, classifier_name: str, num_joints: int, num_classes: int):
        super().__init__()
        self.encoder = QuantumBlochEncoder(num_joints)
        builders = {
            "ANN": ANNClassifier,
            "MLP": MLPClassifier,
            "ResMLP": ResMLPClassifier,
            "1D-ResNet": ResNet1DClassifier,
            "1D-Transformer": Transformer1DClassifier,
        }
        if classifier_name not in builders:
            raise ValueError(f"Unknown classifier: {classifier_name}")
        self.classifier = builders[classifier_name](num_joints, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        features = self.encoder(x, lengths)
        logits = self.classifier(features)
        return logits, features
