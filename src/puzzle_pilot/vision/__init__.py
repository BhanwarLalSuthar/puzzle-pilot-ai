"""Pixel-only Play geometry. No browser, application or dataset dependencies."""

from .geometry import Cell, Rect, Scale, subdivide
from .localization import Detection, Settings, Status, detect

__all__ = ["Cell", "Detection", "Rect", "Scale", "Settings", "Status", "detect", "subdivide"]
