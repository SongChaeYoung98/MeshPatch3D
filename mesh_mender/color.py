"""Vertex color interpolation and optional OpenMVS TextureMesh integration."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import open3d as o3d

from .detect import extract_boundary_edges
from .io_utils import resolve_texture_mesh_executable


def _knn_idw_color(
    tree: o3d.geometry.KDTreeFlann,
    ref_colors: np.ndarray,
    pt: np.ndarray,
    k: int,
) -> np.ndarray:
    """Compute k-NN inverse-distance weighted RGB color from a reference KD-Tree."""
    found, nn_indices, sq_dists = tree.search_knn_vector_3d(pt, k)
    if found == 0:
        return np.array([0.5, 0.5, 0.5], dtype=np.float64)

    dists = np.sqrt(np.maximum(np.asarray(sq_dists, dtype=np.float64), 0.0))
    if dists[0] <= 1e-8:
        return ref_colors[int(nn_indices[0])]

    weights = 1.0 / (dists + 1e-8)
    weights /= weights.sum()
    neighbor_cols = ref_colors[np.asarray(nn_indices, dtype=np.int64)]
    return np.clip((neighbor_cols * weights[:, None]).sum(axis=0), 0.0, 1.0)


def interpolate_vertex_colors(
    mesh: o3d.geometry.TriangleMesh,
    source_points: np.ndarray,
    source_colors: np.ndarray | None,
    k_neighbors: int = 4,
    color_pcd_points: np.ndarray | None = None,
    color_pcd_colors: np.ndarray | None = None,
    preserve_source_colors: bool = True,
    max_reference_distance: float | None = None,
) -> tuple[o3d.geometry.TriangleMesh, bool]:
    """Interpolate RGB vertex colors onto newly created vertices via KD-Tree k-NN.

    Original vertices within numerical tolerance retain their exact source color.
    When a reference color point cloud is provided, newly created vertices are colored
    from it instead of the original mesh vertices.
    """
    has_source_colors = (
        source_colors is not None
        and len(source_points) > 0
        and len(source_colors) == len(source_points)
    )
    has_ref_colors = (
        color_pcd_points is not None
        and color_pcd_colors is not None
        and len(color_pcd_points) > 0
        and len(color_pcd_colors) == len(color_pcd_points)
    )
    if not has_source_colors and not has_ref_colors:
        return mesh, False

    target_verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(target_verts) == 0:
        return mesh, False

    source_tree: o3d.geometry.KDTreeFlann | None = None
    if len(source_points) > 0 and has_source_colors:
        source_pcd = o3d.geometry.PointCloud()
        source_pcd.points = o3d.utility.Vector3dVector(np.asarray(source_points, dtype=np.float64))
        source_tree = o3d.geometry.KDTreeFlann(source_pcd)

    ref_tree: o3d.geometry.KDTreeFlann | None = None
    if has_ref_colors:
        ref_pcd = o3d.geometry.PointCloud()
        ref_pcd.points = o3d.utility.Vector3dVector(np.asarray(color_pcd_points, dtype=np.float64))
        ref_tree = o3d.geometry.KDTreeFlann(ref_pcd)

    out_colors = np.empty((len(target_verts), 3), dtype=np.float64)
    k_source = max(1, min(k_neighbors, len(source_points))) if has_source_colors else 1
    k_ref = max(1, min(k_neighbors, len(color_pcd_points))) if has_ref_colors and color_pcd_points is not None else 1

    for idx, pt in enumerate(target_verts):
        if preserve_source_colors and source_tree is not None and source_colors is not None:
            found, nn_indices, sq_dists = source_tree.search_knn_vector_3d(pt, 1)
            if found > 0 and sq_dists[0] <= 1e-16:
                out_colors[idx] = source_colors[int(nn_indices[0])]
                continue

        if ref_tree is not None and color_pcd_colors is not None:
            found, _, sq_dists = ref_tree.search_knn_vector_3d(pt, 1)
            if found and max_reference_distance is not None and np.sqrt(sq_dists[0]) > max_reference_distance:
                out_colors[idx] = np.array([0.5, 0.5, 0.5], dtype=np.float64)
            else:
                out_colors[idx] = _knn_idw_color(ref_tree, color_pcd_colors, pt, k_ref)
        elif source_tree is not None and source_colors is not None:
            out_colors[idx] = _knn_idw_color(source_tree, source_colors, pt, k_source)
        else:
            out_colors[idx] = np.array([0.5, 0.5, 0.5], dtype=np.float64)

    out_mesh = o3d.geometry.TriangleMesh(mesh)
    out_mesh.vertex_colors = o3d.utility.Vector3dVector(out_colors)
    return out_mesh, True


def retexture_with_openmvs(
    mended_mesh_path: Path,
    mvs_path: Path | None,
    texture_mesh_exe: Path | None,
    output_dir: Path,
    resolution_level: int = 1,
) -> tuple[Path | None, list[str]]:
    """Optionally invoke OpenMVS TextureMesh to regenerate UV texture on the mended mesh.

    If TextureMesh or the .mvs scene file is missing, returns (None, warnings) without raising.
    """
    warnings: list[str] = []
    exe = resolve_texture_mesh_executable(texture_mesh_exe)
    if exe is None:
        warnings.append(
            "OpenMVS TextureMesh executable not found; skipping --retexture step."
        )
        return None, warnings

    if mvs_path is None:
        warnings.append(
            "No --mvs-path provided for OpenMVS TextureMesh; skipping --retexture step."
        )
        return None, warnings

    resolved_mvs = mvs_path.expanduser()
    if not resolved_mvs.exists() or not resolved_mvs.is_file():
        warnings.append(
            f"OpenMVS scene file not found ({resolved_mvs}); skipping --retexture step."
        )
        return None, warnings

    output_dir.mkdir(parents=True, exist_ok=True)
    output_mvs = output_dir / f"{mended_mesh_path.stem}_texture.mvs"
    expected_obj = output_dir / f"{mended_mesh_path.stem}_texture.obj"

    cmd = [
        str(exe),
        str(resolved_mvs.resolve()),
        "--mesh-file",
        str(mended_mesh_path.resolve()),
        "-o",
        str(output_mvs.resolve()),
        "--resolution-level",
        str(resolution_level),
        "--export-type",
        "obj",
    ]
    result = subprocess.run(
        cmd,
        cwd=str(output_dir.resolve()),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr_tail = (result.stderr or result.stdout or "").strip()[-400:]
        warnings.append(
            f"OpenMVS TextureMesh exited with code {result.returncode}; skipped texture output. Details: {stderr_tail}"
        )
        return None, warnings

    return (expected_obj if expected_obj.exists() else output_mvs), warnings


def build_debug_holes_mesh(
    mended_mesh: o3d.geometry.TriangleMesh,
    orig_points: np.ndarray,
    small_fill_points: np.ndarray | None = None,
    large_fill_points: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Colorize vertices of `mended_mesh` by repair role for visual debugging.

    Color legend (RGB):
      - Original intact surface: gray [0.70, 0.70, 0.70]
      - Small-hole fill vertices: green [0.20, 0.85, 0.30]
      - Large-hole Poisson patch vertices: blue [0.20, 0.50, 1.00]
      - Remaining skipped/open original boundary vertices: orange [1.00, 0.65, 0.00]
      - Remaining unstitched patch boundary vertices: red [1.00, 0.15, 0.15]
    """
    verts = np.asarray(mended_mesh.vertices, dtype=np.float64)
    colors = np.tile(np.array([[0.70, 0.70, 0.70]], dtype=np.float64), (len(verts), 1))
    is_orig = np.zeros(len(verts), dtype=bool)

    def _match_mask(ref_pts: np.ndarray | None) -> np.ndarray:
        mask = np.zeros(len(verts), dtype=bool)
        if ref_pts is None or len(ref_pts) == 0 or len(verts) == 0:
            return mask
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref_pts))
        tree = o3d.geometry.KDTreeFlann(pcd)
        for idx, pt in enumerate(verts):
            found, _, sq_d = tree.search_knn_vector_3d(pt, 1)
            if found > 0 and sq_d[0] <= 1e-16:
                mask[idx] = True
        return mask

    is_orig = _match_mask(orig_points)
    is_small = (~is_orig) & _match_mask(small_fill_points)
    is_large = (~is_orig) & (~is_small) & _match_mask(large_fill_points)
    # Any remaining non-original vertices (for example, full point-cloud Poisson output)
    is_other_new = (~is_orig) & (~is_small) & (~is_large)

    colors[is_small] = np.array([0.20, 0.85, 0.30], dtype=np.float64)
    colors[is_large | is_other_new] = np.array([0.20, 0.50, 1.00], dtype=np.float64)

    boundary_edges, _ = extract_boundary_edges(mended_mesh)
    for u, v in boundary_edges:
        iu, iv = int(u), int(v)
        if is_orig[iu] and is_orig[iv]:
            colors[iu] = np.array([1.00, 0.65, 0.00], dtype=np.float64)
            colors[iv] = np.array([1.00, 0.65, 0.00], dtype=np.float64)
        else:
            colors[iu] = np.array([1.00, 0.15, 0.15], dtype=np.float64)
            colors[iv] = np.array([1.00, 0.15, 0.15], dtype=np.float64)

    debug_mesh = o3d.geometry.TriangleMesh(mended_mesh)
    debug_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    return debug_mesh
