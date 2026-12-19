"""Cross-entropy + batch-hard state-infidelity triplet loss (Eq. 17-20)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QMotionLoss(nn.Module):
    def __init__(self, num_joints: int, margin: float = 0.05, lam: float = 1.0):
        super().__init__()
        self.num_joints = num_joints
        self.margin = margin
        self.lam = lam
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        labels: torch.Tensor,
        subjects: torch.Tensor,
    ) -> torch.Tensor:
        l_ce = self.ce(logits, labels)
        if self.lam <= 0.0:
            return l_ce

        # Pairwise state infidelity: d_F(n1, n2) = ||f1 - f2||^2 / (4 * J)
        dist_sq = torch.cdist(features, features, p=2.0) ** 2
        d_f = dist_sq / (4.0 * self.num_joints)

        same_cls = labels.unsqueeze(1) == labels.unsqueeze(0)
        diff_subj = subjects.unsqueeze(1) != subjects.unsqueeze(0)
        pos_mask = same_cls & diff_subj
        neg_mask = ~same_cls

        # Batch-hard positive (max d_F) and negative (min d_F)
        valid_anchors = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not valid_anchors.any():
            return l_ce

        pos_dist = d_f.masked_fill(~pos_mask, -1.0).max(dim=1).values
        neg_dist = d_f.masked_fill(~neg_mask, 1e9).min(dim=1).values

        triplet = F.relu(pos_dist[valid_anchors] - neg_dist[valid_anchors] + self.margin)
        return l_ce + self.lam * triplet.mean()
