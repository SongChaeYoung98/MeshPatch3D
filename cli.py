"""Command-line interface for MeshMender3D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from mesh_mender.pipeline import MenderConfig, run_mesh_mender
from mesh_mender.reconstruct import ReconstructionConfig, reconstruct


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for MeshMender3D."""
    parser = argparse.ArgumentParser(
        prog="mesh-mender",
        description=(
            "MeshMender3D: Detect and mend holes in 3D meshes and point clouds "
            "(companion post-processing tool for FrameForge3D)."
        ),
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input .ply mesh/point cloud (or read-only .obj mesh).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output mended .ply mesh path (default: <input_stem>_mended.ply).",
    )
    parser.add_argument(
        "-r",
        "--report",
        type=Path,
        default=None,
        help="Output JSON report path (default: <output_stem>_report.json).",
    )
    parser.add_argument(
        "--small-hole-factor",
        type=float,
        default=30.0,
        help=(
            "Hole perimeter threshold as a multiple of mesh mean edge length. "
            "Holes <= factor * mean_edge_length use hole filling; larger holes use "
            "Poisson reconstruction + merge (default: 30.0)."
        ),
    )
    parser.add_argument(
        "--small-hole-backend",
        choices=["auto", "open3d", "pymeshlab"],
        default="auto",
        help="Backend for small-hole filling (default: auto).",
    )
    parser.add_argument(
        "--poisson-depth",
        type=int,
        default=8,
        help="Octree depth for Open3D Poisson surface reconstruction (default: 8).",
    )
    parser.add_argument(
        "--density-trim-quantile",
        type=float,
        default=0.02,
        help="Low-density quantile trimmed on point-cloud Poisson reconstruction (default: 0.02).",
    )
    parser.add_argument(
        "--no-color-interpolation",
        action="store_true",
        help="Disable KD-Tree vertex color interpolation onto newly generated vertices.",
    )
    parser.add_argument(
        "--color-neighbors",
        type=int,
        default=4,
        help="Number of nearest neighbors for KD-Tree vertex color interpolation (default: 4).",
    )
    parser.add_argument("--color-max-dist-factor", type=float, default=5.0,
                        help="Maximum color-PCD nearest distance in mean-edge-length units (default: 5.0).")
    parser.add_argument(
        "--retexture",
        action="store_true",
        help="Invoke OpenMVS TextureMesh to regenerate UV texture on the mended mesh.",
    )
    parser.add_argument(
        "--mvs-path",
        type=Path,
        default=None,
        help="FrameForge3D/OpenMVS .mvs scene file used when --retexture is enabled.",
    )
    parser.add_argument(
        "--texturemesh-exe",
        type=Path,
        default=None,
        help="Path to OpenMVS TextureMesh(.exe) binary or directory containing it.",
    )
    parser.add_argument(
        "--texture-resolution-level",
        type=int,
        default=1,
        help="Resolution level passed to OpenMVS TextureMesh (default: 1).",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Only detect holes and write the JSON report without modifying the mesh.",
    )
    parser.add_argument(
        "--lidar-pcd",
        type=Path,
        default=None,
        help="Optional reference LiDAR point cloud (.pcd/.ply) used to guide large-hole Poisson reconstruction.",
    )
    parser.add_argument(
        "--color-pcd",
        type=Path,
        default=None,
        help="Optional reference color point cloud (.pcd/.ply) used for k-NN RGB interpolation onto filled vertices.",
    )
    parser.add_argument(
        "--markers-json",
        type=Path,
        default=None,
        help="Optional tracked markers JSON file recorded in report metadata.",
    )
    parser.add_argument(
        "--align-transform",
        type=Path,
        default=None,
        help="Optional JSON file with a 4x4 alignment matrix applied to reference PCDs into the mesh frame.",
    )
    parser.add_argument(
        "--lidar-radius",
        type=float,
        default=None,
        help="Optional fixed ROI radius (in mesh units) for extracting LiDAR points around each large hole.",
    )
    parser.add_argument(
        "--fill-open-boundaries",
        action="store_true",
        help="Also run Poisson merge on non-closed open-boundary loops (default: closed holes only).",
    )
    parser.add_argument(
        "--patch-gap-factor",
        type=float,
        default=1.5,
        help=(
            "Minimum distance from original mesh surface (as a multiple of mean edge length) "
            "required for all 3 vertices of a selected Poisson patch triangle (default: 1.5)."
        ),
    )
    parser.add_argument(
        "--debug-holes",
        type=Path,
        default=None,
        help="Optional output .ply path with vertex colors highlighting fills and remaining boundaries.",
    )
    parser.add_argument("--stitch-tol-factor", type=float, default=3.5,
                        help="Bidirectional 90% patch/rim stitch tolerance in mean-edge-length units (default: 3.5).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    effective_argv = list(argv) if argv is not None else sys.argv[1:]
    if effective_argv and effective_argv[0] == "reconstruct":
        parser = argparse.ArgumentParser(prog="mesh-mender reconstruct")
        parser.add_argument("--lidar", type=Path, required=True)
        parser.add_argument("--color", type=Path, required=True)
        parser.add_argument("--region-mesh", type=Path, required=True)
        parser.add_argument("-o", "--output", type=Path, default=Path("out/reconstructed.ply"))
        parser.add_argument("-r", "--report", type=Path, default=Path("out/reconstruct_report.json"))
        parser.add_argument("--crop-margin", type=float, default=0.05)
        parser.add_argument("--voxel", type=float, default=0.003)
        parser.add_argument("--sor-neighbors", type=int, default=30)
        parser.add_argument("--sor-std", type=float, default=2.0)
        parser.add_argument("--poisson-depth", type=int, default=10)
        parser.add_argument("--density-trim-quantile", type=float, default=0.08)
        parser.add_argument("--max-extrapolation", type=float, default=None)
        parser.add_argument("--min-component-ratio", type=float, default=0.01)
        parser.add_argument("--color-max-dist-factor", type=float, default=5.0)
        parser.add_argument("--smooth", action="store_true", help="Enable the smoothing preset.")
        parser.add_argument("--mls-radius", type=float, default=None)
        parser.add_argument("--taubin-iters", type=int, default=20)
        parser.add_argument("--target-triangles", type=int, default=500000)
        args = parser.parse_args(effective_argv[1:])
        if args.smooth:
            args.voxel = 0.005
            args.poisson_depth = 8
            args.sor_std = 1.5
        config = ReconstructionConfig(args.lidar, args.color, args.region_mesh, args.output, args.report,
                                      args.crop_margin, args.voxel, args.sor_neighbors, args.sor_std,
                                      args.poisson_depth, args.density_trim_quantile, args.max_extrapolation,
                                      args.min_component_ratio, args.color_max_dist_factor,
                                      args.smooth, args.mls_radius, args.taubin_iters, args.target_triangles)
        try:
            result = reconstruct(config)
            print(json.dumps(result, indent=2, default=str))
            return 0
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    parser = build_parser()
    args = parser.parse_args(effective_argv)

    config = MenderConfig(
        input_path=args.input,
        output_path=args.output,
        report_path=args.report,
        small_hole_factor=args.small_hole_factor,
        small_hole_backend=args.small_hole_backend,
        poisson_depth=args.poisson_depth,
        density_trim_quantile=args.density_trim_quantile,
        interpolate_colors=not args.no_color_interpolation,
        color_neighbors=args.color_neighbors,
        color_max_dist_factor=args.color_max_dist_factor,
        retexture=args.retexture,
        mvs_path=args.mvs_path,
        texture_mesh_exe=args.texturemesh_exe,
        texture_resolution_level=args.texture_resolution_level,
        detect_only=args.detect_only,
        lidar_pcd=args.lidar_pcd,
        color_pcd=args.color_pcd,
        markers_json=args.markers_json,
        align_transform=args.align_transform,
        lidar_radius=args.lidar_radius,
        fill_open_boundaries=args.fill_open_boundaries,
        patch_gap_factor=args.patch_gap_factor,
        stitch_tol_factor=args.stitch_tol_factor,
        debug_holes_path=args.debug_holes,
    )

    try:
        report = run_mesh_mender(config)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    before = report.before
    after = report.after
    print("==> MeshMender3D Summary")
    print(f"Input ({report.input_type}): {report.input_path}")
    print(
        f"Before: vertices={before['vertex_count']}, triangles={before['triangle_count']}, "
        f"boundary_edges={before['boundary_edge_count']}, holes={before['hole_count']} "
        f"(small={before['small_hole_count']}, large={before['large_hole_count']})"
    )
    print(
        f"After:  vertices={after['vertex_count']}, triangles={after['triangle_count']}, "
        f"boundary_edges={after['boundary_edge_count']}, holes={after['hole_count']}"
    )
    print(f"Methods used: {report.processing['methods_used']}")
    if report.processing.get("total_lidar_points_used"):
        print(f"LiDAR points used: {report.processing['total_lidar_points_used']}")
    if report.processing.get("color_interpolated"):
        print(f"Color interpolation source: {report.processing.get('color_source')}")
    if report.output_mesh_path:
        print(f"Output mesh: {report.output_mesh_path}")
    if report.processing.get("debug_holes_path"):
        print(f"Debug holes mesh: {report.processing['debug_holes_path']}")
    if report.retextured_output_path:
        print(f"Retextured output: {report.retextured_output_path}")
    print(f"JSON report: {report.report_path}")

    for warning in report.warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
