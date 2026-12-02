"""MeshMender3D: Hole detection, filling, and color restoration for 3D meshes and point clouds."""

from .detect import HoleDetectionResult, HoleInfo, detect_holes
from .pipeline import MenderConfig, MenderReport, run_mesh_mender

__all__ = [
    "HoleDetectionResult",
    "HoleInfo",
    "MenderConfig",
    "MenderReport",
    "detect_holes",
    "run_mesh_mender",
]
