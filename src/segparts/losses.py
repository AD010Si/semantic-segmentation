"""Cross-entropy + soft Dice loss."""
import torch.nn.functional as F

from .config import N_CLASSES


def soft_dice_loss(logits, target, eps: float = 1e-6):
    probs = F.softmax(logits, dim=1)
    onehot = F.one_hot(target, N_CLASSES).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def combined_loss(logits, target, dice_weight: float = 0.5):
    return (1 - dice_weight) * F.cross_entropy(logits, target) + dice_weight * soft_dice_loss(logits, target)
