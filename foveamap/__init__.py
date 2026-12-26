"""FoveaMap: foveated 2.5D LiDAR semantic mapping."""

from .data import CLASS_COLORS, CLASS_NAMES, NUM_CLASSES, Drive, Frame
from .grid import FoveatedGrid, GridConfig
from .model import FoveaNet

__all__ = [
    "CLASS_COLORS",
    "CLASS_NAMES",
    "NUM_CLASSES",
    "Drive",
    "Frame",
    "FoveatedGrid",
    "GridConfig",
    "FoveaNet",
]
__version__ = "1.0.0"
