"""End-to-end orchestration and JSON report generation for MeshMender3D."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import open3d as o3d

from .color import build_debug_holes_mesh, interpolate_vertex_colors, retexture_with_openmvs
from .detect import HoleDetectionResult, detect_holes
from .fill import mend_mesh_holes, reconstruct_point_cloud_poisson
from .io_utils import (
    crop_point_cloud_to_aabb,
    load_align_transform,
    load_geometry,
    load_point_cloud,
    save_mesh,
    save_report,
    summarize_markers_json,
)


@dataclass
class MenderConfig:
    """Configuration options for running the MeshMender3D pipeline."""

    input_path: Path
    output_path: Path | None = None
    report_path: Path | None = None
    small_hole_factor: float = 30.0
    small_hole_backend: Literal["auto", "open3d", "pymeshlab"] = "auto"
    poisson_depth: int = 8
    density_trim_quantile: float = 0.02
    interpolate_colors: bool = True
    color_neighbors: int = 4
    retexture: bool = False
    mvs_path: Path | None = None
    texture_mesh_exe: Path | None = None
    texture_resolution_level: int = 1
    detect_only: bool = False
    lidar_pcd: Path | None = None
    color_pcd: Path | None = None
    markers_json: Path | None = None
    align_transform: Path | None = None
    lidar_radius: float | None = None
    fill_open_boundaries: bool = False
    patch_gap_factor: float = 1.5
    debug_holes_path: Path | None = None


@dataclass
class MenderReport:
    """Structured pipeline execution result and JSON-serializable report."""

    input_path: str
    input_type: Literal["mesh", "point_cloud"]
    output_mesh_path: str | None
    report_path: str
    retextured_output_path: str | None
    before: dict[str, Any]
    after: dict[str, Any]
    processing: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return {
            "input_path": self.input_path,
            "input_type": self.input_type,
            "output_mesh_path": self.output_mesh_path,
            "report_path": self.report_path,
            "retextured_output_path": self.retextured_output_path,
            "before": self.before,
            "after": self.after,
            "processing": self.processing,
            "warnings": self.warnings,
        }


def _resolve_output_paths(config: MenderConfig) -> tuple[Path, Path]:
    default_mesh_path = config.input_path.with_name(f"{config.input_path.stem}_mended.ply")
    mesh_out = config.output_path if config.output_path is not None else default_mesh_path
    if mesh_out.suffix.lower() != ".ply":
        mesh_out = mesh_out.with_suffix(".ply")

    default_report_path = mesh_out.with_name(f"{mesh_out.stem}_report.json")
    report_out = config.report_path if config.report_path is not None else default_report_path
    return mesh_out, report_out


def run_mesh_mender(config: MenderConfig) -> MenderReport:
    """Run hole detection, mending, color restoration, and report generation."""
    loaded = load_geometry(config.input_path)
    warnings: list[str] = list(loaded.warnings)
    output_mesh_path, report_path = _resolve_output_paths(config)

    if loaded.geometry_type == "point_cloud":
        assert loaded.point_cloud is not None
        source_points = np.asarray(loaded.point_cloud.points, dtype=np.float64)
        source_colors = (
            np.asarray(loaded.point_cloud.colors, dtype=np.float64)
            if loaded.has_vertex_colors
            else None
        )
    else:
        assert loaded.mesh is not None
        source_points = np.asarray(loaded.mesh.vertices, dtype=np.float64)
        source_colors = (
            np.asarray(loaded.mesh.vertex_colors, dtype=np.float64)
            if loaded.has_vertex_colors
            else None
        )

    bbox_min = source_points.min(axis=0)
    bbox_max = source_points.max(axis=0)

    align_matrix: np.ndarray | None = None
    if config.align_transform is not None:
        align_matrix = load_align_transform(config.align_transform)

    lidar_pcd_obj: o3d.geometry.PointCloud | None = None
    if config.lidar_pcd is not None:
        lidar_pcd_obj = load_point_cloud(config.lidar_pcd)
        if align_matrix is not None:
            lidar_pcd_obj.transform(align_matrix)

    color_pcd_points: np.ndarray | None = None
    color_pcd_colors: np.ndarray | None = None
    color_pcd_point_count = 0
    if config.color_pcd is not None:
        color_pcd_obj = load_point_cloud(config.color_pcd)
        if align_matrix is not None:
            color_pcd_obj.transform(align_matrix)
        color_pcd_point_count = len(color_pcd_obj.points)
        if not color_pcd_obj.has_colors():
            warnings.append(
                f"Reference color point cloud has no RGB colors ({config.color_pcd}); ignoring --color-pcd."
            )
        else:
            cropped_color = crop_point_cloud_to_aabb(color_pcd_obj, bbox_min, bbox_max, margin=0.25)
            if len(cropped_color.points) > 0:
                color_pcd_points = np.asarray(cropped_color.points, dtype=np.float64)
                color_pcd_colors = np.asarray(cropped_color.colors, dtype=np.float64)
            else:
                warnings.append(
                    "No points in --color-pcd overlap the target mesh bounding box; falling back to input colors."
                )

    markers_summary: dict[str, Any] | None = None
    if config.markers_json is not None:
        markers_summary, marker_warnings = summarize_markers_json(
            config.markers_json,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            has_align_transform=align_matrix is not None,
        )
        warnings.extend(marker_warnings)

    references_info: dict[str, Any] = {
        "lidar_pcd": str(config.lidar_pcd) if config.lidar_pcd else None,
        "lidar_total_points": len(lidar_pcd_obj.points) if lidar_pcd_obj is not None else 0,
        "color_pcd": str(config.color_pcd) if config.color_pcd else None,
        "color_total_points": color_pcd_point_count,
        "color_cropped_points": len(color_pcd_points) if color_pcd_points is not None else 0,
        "align_transform_applied": align_matrix is not None,
        "markers": markers_summary,
    }

    if loaded.geometry_type == "point_cloud":
        assert loaded.point_cloud is not None
        before_summary: dict[str, Any] = {
            "vertex_count": len(source_points),
            "triangle_count": 0,
            "mean_edge_length": 0.0,
            "boundary_edge_count": 0,
            "hole_count": 0,
            "small_hole_count": 0,
            "large_hole_count": 0,
            "holes": [],
        }

        if config.detect_only:
            warnings.append("Input is a point cloud; --detect-only skipped surface reconstruction.")
            report = MenderReport(
                input_path=str(loaded.path),
                input_type=loaded.geometry_type,
                output_mesh_path=None,
                report_path=str(report_path),
                retextured_output_path=None,
                before=before_summary,
                after=before_summary,
                processing={
                    "detect_only": True,
                    "small_hole_factor": config.small_hole_factor,
                    "small_hole_backend": config.small_hole_backend,
                    "poisson_depth": config.poisson_depth,
                    "fill_open_boundaries": config.fill_open_boundaries,
                    "methods_used": [],
                    "hole_actions": [],
                    "color_interpolated": False,
                    "color_source": "none",
                    "retexture_requested": config.retexture,
                    "retextured": False,
                    "references": references_info,
                },
                warnings=warnings,
            )
            save_report(report.to_dict(), report_path)
            return report

        fill_res = reconstruct_point_cloud_poisson(
            loaded.point_cloud,
            poisson_depth=config.poisson_depth,
            density_trim_quantile=config.density_trim_quantile,
        )
        warnings.extend(fill_res.warnings)
        mended_mesh = fill_res.mesh
    else:
        assert loaded.mesh is not None
        before_det: HoleDetectionResult = detect_holes(
            loaded.mesh, small_hole_factor=config.small_hole_factor
        )
        before_summary = before_det.to_dict()

        if config.detect_only:
            report = MenderReport(
                input_path=str(loaded.path),
                input_type=loaded.geometry_type,
                output_mesh_path=None,
                report_path=str(report_path),
                retextured_output_path=None,
                before=before_summary,
                after=before_summary,
                processing={
                    "detect_only": True,
                    "small_hole_factor": config.small_hole_factor,
                    "small_hole_backend": config.small_hole_backend,
                    "poisson_depth": config.poisson_depth,
                    "fill_open_boundaries": config.fill_open_boundaries,
                    "methods_used": [],
                    "hole_actions": [],
                    "color_interpolated": False,
                    "color_source": "none",
                    "retexture_requested": config.retexture,
                    "retextured": False,
                    "references": references_info,
                },
                warnings=warnings,
            )
            save_report(report.to_dict(), report_path)
            return report

        fill_res = mend_mesh_holes(
            loaded.mesh,
            before_det,
            small_hole_backend=config.small_hole_backend,
            poisson_depth=config.poisson_depth,
            patch_gap_factor=config.patch_gap_factor,
            fill_open_boundaries=config.fill_open_boundaries,
            lidar_pcd=lidar_pcd_obj,
            lidar_radius=config.lidar_radius,
        )
        warnings.extend(fill_res.warnings)
        mended_mesh = fill_res.mesh

    color_interpolated = False
    color_source = "none"
    if config.interpolate_colors:
        mended_mesh, color_interpolated = interpolate_vertex_colors(
            mended_mesh,
            source_points=source_points,
            source_colors=source_colors,
            k_neighbors=config.color_neighbors,
            color_pcd_points=color_pcd_points,
            color_pcd_colors=color_pcd_colors,
        )
        if color_interpolated:
            color_source = "color_pcd" if color_pcd_points is not None else "input_mesh"

    saved_mesh_path = save_mesh(mended_mesh, output_mesh_path)

    saved_debug_holes_path: Path | None = None
    if config.debug_holes_path is not None:
        debug_mesh = build_debug_holes_mesh(
            mended_mesh,
            orig_points=source_points,
            small_fill_points=fill_res.small_fill_points,
            large_fill_points=fill_res.large_fill_points,
        )
        saved_debug_holes_path = save_mesh(debug_mesh, config.debug_holes_path)

    retextured_path: Path | None = None
    if config.retexture:
        retextured_path, retex_warnings = retexture_with_openmvs(
            mended_mesh_path=saved_mesh_path,
            mvs_path=config.mvs_path,
            texture_mesh_exe=config.texture_mesh_exe,
            output_dir=saved_mesh_path.parent,
            resolution_level=config.texture_resolution_level,
        )
        warnings.extend(retex_warnings)

    after_det = detect_holes(mended_mesh, small_hole_factor=config.small_hole_factor)
    report = MenderReport(
        input_path=str(loaded.path),
        input_type=loaded.geometry_type,
        output_mesh_path=str(saved_mesh_path),
        report_path=str(report_path),
        retextured_output_path=str(retextured_path) if retextured_path else None,
        before=before_summary,
        after=after_det.to_dict(),
        processing={
            "detect_only": False,
            "small_hole_factor": config.small_hole_factor,
            "small_hole_backend": config.small_hole_backend,
            "poisson_depth": config.poisson_depth,
            "patch_gap_factor": config.patch_gap_factor,
            "fill_open_boundaries": config.fill_open_boundaries,
            "methods_used": fill_res.methods_used,
            "hole_actions": fill_res.hole_actions,
            "discarded_fragments": fill_res.discarded_fragments,
            "total_lidar_points_used": sum(int(a.get("lidar_points_used", 0)) for a in fill_res.hole_actions),
            "color_interpolated": color_interpolated,
            "color_source": color_source,
            "debug_holes_path": str(saved_debug_holes_path) if saved_debug_holes_path else None,
            "retexture_requested": config.retexture,
            "retextured": retextured_path is not None,
            "references": references_info,
        },
        warnings=warnings,
    )
    save_report(report.to_dict(), report_path)
    return report
