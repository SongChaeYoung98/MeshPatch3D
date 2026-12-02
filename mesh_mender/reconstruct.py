from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from .io_utils import _ply_header_has_rgb, save_mesh


@dataclass
class ReconstructionConfig:
    lidar_path: Path
    color_path: Path
    region_mesh_path: Path
    output_path: Path = Path("out/reconstructed.ply")
    report_path: Path = Path("out/reconstruct_report.json")
    crop_margin: float = 0.05
    voxel: float = 0.003
    sor_neighbors: int = 30
    sor_std: float = 2.0
    poisson_depth: int = 10
    density_trim_quantile: float = 0.08
    max_extrapolation: float | None = None
    min_component_ratio: float = 0.01
    color_max_dist_factor: float = 5.0
    smooth: bool = False
    mls_radius: float | None = None
    taubin_iters: int = 20
    target_triangles: int = 500000


def _read_crop(path: Path, lower: np.ndarray, upper: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points)
    keep = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
    cropped = cloud.select_by_index(keep.tolist())
    del cloud, points, keep
    return cropped


def _mean_spacing(cloud: o3d.geometry.PointCloud) -> float:
    points = np.asarray(cloud.points)
    if len(points) < 2:
        return 0.0
    rng = np.random.default_rng(0)
    ids = rng.choice(len(points), min(len(points), 10000), replace=False)
    sample = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[ids]))
    tree = o3d.geometry.KDTreeFlann(sample)
    distances = []
    for point in np.asarray(sample.points):
        count, _, sq = tree.search_knn_vector_3d(point, 2)
        if count == 2:
            distances.append(np.sqrt(sq[1]))
    return float(np.mean(distances)) if distances else 0.0


def _mls_project(cloud: o3d.geometry.PointCloud, radius: float) -> o3d.geometry.PointCloud:
    points = np.asarray(cloud.points, dtype=np.float64)
    tree = o3d.geometry.KDTreeFlann(cloud)
    projected = points.copy()
    for idx, point in enumerate(points):
        count, neighbors, _ = tree.search_radius_vector_3d(point, radius)
        if count >= 3:
            local = points[np.asarray(neighbors, dtype=np.int64)]
            center = local.mean(axis=0)
            _, _, vectors = np.linalg.svd(local - center, full_matrices=False)
            normal = vectors[-1]
            projected[idx] = point - np.dot(point - center, normal) * normal
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(projected)
    if cloud.has_colors():
        out.colors = cloud.colors
    return out


def reconstruct(config: ReconstructionConfig) -> dict[str, Any]:
    started = time.perf_counter()
    timings: dict[str, float] = {}
    counts: dict[str, int] = {}
    warnings: list[str] = []
    region = o3d.io.read_triangle_mesh(str(config.region_mesh_path))
    bounds = region.get_axis_aligned_bounding_box()
    lower = np.asarray(bounds.min_bound) - config.crop_margin
    upper = np.asarray(bounds.max_bound) + config.crop_margin
    del region

    tick = time.perf_counter()
    lidar = _read_crop(config.lidar_path, lower, upper)
    counts["lidar_cropped"] = len(lidar.points)
    color_cloud = _read_crop(config.color_path, lower, upper)
    counts["color_cropped"] = len(color_cloud.points)
    timings["crop"] = time.perf_counter() - tick
    if not color_cloud.has_colors():
        raise ValueError("Color PCD has no RGB colors")
    lidar_points_before = len(lidar.points)

    tick = time.perf_counter()
    lidar = lidar.voxel_down_sample(config.voxel)
    counts["lidar_downsampled"] = len(lidar.points)
    mls_radius = config.mls_radius if config.mls_radius is not None else 3.0 * config.voxel
    if config.smooth:
        lidar = _mls_project(lidar, mls_radius)
        counts["lidar_after_mls"] = len(lidar.points)
    lidar, _ = lidar.remove_statistical_outlier(nb_neighbors=config.sor_neighbors, std_ratio=config.sor_std)
    counts["lidar_after_sor"] = len(lidar.points)
    spacing = _mean_spacing(lidar)
    timings["downsample_sor_spacing"] = time.perf_counter() - tick

    tick = time.perf_counter()
    radius = 4.0 * config.voxel
    lidar.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=50))
    normals_oriented = True
    try:
        lidar.orient_normals_consistent_tangent_plane(k=30)
    except Exception as exc:
        normals_oriented = False
        warnings.append(f"Consistent tangent-plane normal orientation failed: {exc}")
        center = np.mean(np.asarray(lidar.points), axis=0)
        try:
            lidar.orient_normals_towards_camera_location(center)
        except Exception as fallback_exc:
            warnings.append(f"Camera-center normal orientation fallback failed: {fallback_exc}")
    timings["normals"] = time.perf_counter() - tick

    tick = time.perf_counter()
    poisson, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(lidar, depth=config.poisson_depth)
    counts["poisson_vertices"] = len(poisson.vertices)
    counts["poisson_triangles"] = len(poisson.triangles)
    density_values = np.asarray(densities)
    density_cut = float(np.quantile(density_values, config.density_trim_quantile))
    poisson.remove_vertices_by_mask(density_values < density_cut)
    point_tree = o3d.geometry.KDTreeFlann(lidar)
    max_extrapolation = config.max_extrapolation if config.max_extrapolation is not None else max(8.0 * spacing, config.voxel * 8)
    vertices = np.asarray(poisson.vertices)
    triangles = np.asarray(poisson.triangles)
    keep_tri = np.ones(len(triangles), dtype=bool)
    for idx, tri in enumerate(triangles):
        center_pt = vertices[tri].mean(axis=0)
        _, _, sq = point_tree.search_knn_vector_3d(center_pt, 1)
        keep_tri[idx] = bool(sq and np.sqrt(sq[0]) < max_extrapolation)
    poisson.remove_triangles_by_mask((~keep_tri).tolist())
    poisson.remove_degenerate_triangles()
    poisson.remove_duplicated_triangles()
    poisson.remove_unreferenced_vertices()
    timings["poisson_trim"] = time.perf_counter() - tick

    tick = time.perf_counter()
    triangle_clusters, cluster_n_triangles, _ = poisson.cluster_connected_triangles()
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    if len(cluster_n_triangles):
        keep_clusters = np.flatnonzero(cluster_n_triangles >= max(1, int(cluster_n_triangles.max() * config.min_component_ratio)))
        poisson.remove_triangles_by_mask((~np.isin(np.asarray(triangle_clusters), keep_clusters)).tolist())
    poisson.remove_degenerate_triangles()
    poisson.remove_duplicated_triangles()
    poisson.remove_unreferenced_vertices()
    poisson.compute_vertex_normals()
    tick_smooth = time.perf_counter()
    if config.smooth:
        poisson = poisson.filter_smooth_taubin(number_of_iterations=config.taubin_iters)
    timings["taubin_smoothing"] = time.perf_counter() - tick_smooth
    counts["triangles_before_decimation"] = len(poisson.triangles)
    if config.smooth and config.target_triangles > 0 and len(poisson.triangles) > config.target_triangles:
        poisson = poisson.simplify_quadric_decimation(target_number_of_triangles=config.target_triangles)
        poisson.compute_vertex_normals()
    counts["triangles_after_decimation"] = len(poisson.triangles)
    timings["component_cleanup"] = time.perf_counter() - tick

    tick = time.perf_counter()
    color_points = np.asarray(color_cloud.points)
    color_values = np.asarray(color_cloud.colors)
    color_tree_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(color_points))
    color_tree = o3d.geometry.KDTreeFlann(color_tree_cloud)
    colors = np.full((len(poisson.vertices), 3), 0.5)
    threshold = config.color_max_dist_factor * config.voxel
    for idx, point in enumerate(np.asarray(poisson.vertices)):
        found, nn, sq = color_tree.search_knn_vector_3d(point, 5)
        if found and np.sqrt(sq[0]) <= threshold:
            distances = np.sqrt(np.maximum(np.asarray(sq), 0.0))
            weights = 1.0 / np.maximum(distances, 1e-8)
            weights /= weights.sum()
            colors[idx] = weights @ color_values[np.asarray(nn)]
    poisson.vertex_colors = o3d.utility.Vector3dVector(colors)
    colored_ratio = float(np.mean(np.any(colors != 0.5, axis=1))) if len(colors) else 0.0
    timings["color"] = time.perf_counter() - tick

    output = save_mesh(poisson, config.output_path)
    if not _ply_header_has_rgb(output):
        raise RuntimeError(f"Saved PLY missing RGB properties: {output}")
    boundary = len(poisson.get_non_manifold_edges(allow_boundary_edges=True))
    report = {
        "parameters": {**config.__dict__, "max_extrapolation_used": max_extrapolation, "normal_radius": radius, "mls_radius_used": mls_radius},
        "point_counts": {"lidar_crop": counts["lidar_cropped"], "lidar_downsampled": counts["lidar_downsampled"], "lidar_after_mls": counts.get("lidar_after_mls", counts["lidar_downsampled"]), "lidar_after_sor": counts["lidar_after_sor"], "color_crop": counts["color_cropped"]},
        "poisson": {"vertices": counts["poisson_vertices"], "triangles": counts["poisson_triangles"], "trimmed_triangle_ratio": 1.0 - len(poisson.triangles) / max(counts["poisson_triangles"], 1)},
        "final": {"vertices": len(poisson.vertices), "triangles": len(poisson.triangles), "components": len(np.unique(np.asarray(poisson.cluster_connected_triangles()[0]))), "boundary_edge_count": boundary, "colored_vertex_ratio": colored_ratio},
        "normals_oriented": normals_oriented,
        "timings_seconds": {**timings, "total": time.perf_counter() - started},
        "warnings": warnings,
        "output_path": str(output),
    }
    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    config.report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
