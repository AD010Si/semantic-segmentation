"""U-Net semantic segmentation of mechanical parts."""
from .config import CLASSES, CLASS_ID, N_CLASSES, SIZE
from .model import UNet

__all__ = ["CLASSES", "CLASS_ID", "N_CLASSES", "SIZE", "UNet"]
