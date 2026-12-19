import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassBalancedFocalLoss(nn.Module):
    """Compute effective class counts from the labeled center genes in each batch."""

    def __init__(self, gamma=2.0, beta=0.999, no_of_classes=2):
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.no_of_classes = no_of_classes

    def forward(self, logits, targets):
        targets = targets.long()

        class_counts = torch.bincount(targets, minlength=self.no_of_classes).float()
        effective_num = 1.0 - torch.pow(self.beta, class_counts)
        weights = (1.0 - self.beta) / effective_num.clamp(min=1e-6)
        weights = weights / weights.sum() * self.no_of_classes

        p = torch.sigmoid(logits)

        focal_pt = torch.where(targets == 1, (1 - p) ** self.gamma, p**self.gamma)

        ce_loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        focal_loss = focal_pt * ce_loss

        weighted_loss = focal_loss * weights[targets]
        return weighted_loss.mean()
