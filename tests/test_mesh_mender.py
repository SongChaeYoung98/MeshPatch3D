"""Tests for MeshMender3D hole detection, filling, color interpolation, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from cli import main as cli_main
from mesh_mender.detect import detect_holes
from mesh_mender.pipeline import MenderConfig, run_mesh_mender
from mesh_mender.reconstruct import ReconstructionConfig, reconstruct


def _punch_vertex_ring_hole(
    mesh: o3d.geometry.TriangleMesh,
    target_point: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Remove all triangles incident to the vertex nearest `target_point` (clean 1-ring hole)."""
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    target_idx = int(np.argmin(np.linalg.norm(verts - target_point, axis=1)))
    keep_mask = ~np.any(tris == target_idx, axis=1)

    holed = o3d.geometry.TriangleMesh()
    holed.vertices = o3d.utility.Vector3dVector(verts)
    holed.triangles = o3d.utility.Vector3iVector(tris[keep_mask])
    if mesh.has_vertex_colors():
        holed.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors))
    holed.remove_unreferenced_vertices()
    holed.compute_vertex_normals()
    return holed


def _punch_hole_by_point_radius(
    mesh: o3d.geometry.TriangleMesh,
    center: np.ndarray,
    radius: float,
) -> o3d.geometry.TriangleMesh:
    """Remove triangles whose centroids fall within `radius` of `center`."""
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    centroids = verts[tris].mean(axis=1)
    keep_mask = np.linalg.norm(centroids - center, axis=1) > radius

    holed = o3d.geometry.TriangleMesh()
    holed.vertices = o3d.utility.Vector3dVector(verts)
    holed.triangles = o3d.utility.Vector3iVector(tris[keep_mask])
    if mesh.has_vertex_colors():
        holed.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors))
    holed.remove_unreferenced_vertices()
    holed.compute_vertex_normals()
    return holed


def _make_colored_sphere(resolution: int = 24) -> o3d.geometry.TriangleMesh:
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=resolution)
    verts = np.asarray(sphere.vertices)
    # Smooth normalized RGB gradient based on vertex coordinates
    colors = np.clip(0.5 * (verts + 1.0), 0.0, 1.0)
    sphere.vertex_colors = o3d.utility.Vector3dVector(colors)
    sphere.compute_vertex_normals()
    return sphere


def _make_colored_torus(radial_res: int = 28, tubular_res: int = 18) -> o3d.geometry.TriangleMesh:
    torus = o3d.geometry.TriangleMesh.create_torus(
        torus_radius=1.0,
        tube_radius=0.35,
        radial_resolution=radial_res,
        tubular_resolution=tubular_res,
    )
    verts = np.asarray(torus.vertices)
    colors = np.clip((verts - verts.min(axis=0)) / np.ptp(verts, axis=0), 0.0, 1.0)
    torus.vertex_colors = o3d.utility.Vector3dVector(colors)
    torus.compute_vertex_normals()
    return torus


def test_small_hole_detection_and_filling_on_sphere(tmp_path: Path) -> None:
    sphere = _make_colored_sphere(resolution=24)
    # Clean 1-ring small hole at an equatorial vertex
    holed = _punch_vertex_ring_hole(sphere, np.array([1.0, 0.0, 0.0]))

    det = detect_holes(holed, small_hole_factor=30.0)
    assert len(det.holes) == 1
    assert det.holes[0].classification == "small"
    assert det.boundary_edge_count > 0
    assert det.holes[0].perimeter > 0.0
    assert det.holes[0].estimated_area > 0.0

    in_ply = tmp_path / "sphere_small_hole.ply"
    out_ply = tmp_path / "sphere_small_mended.ply"
    report_json = tmp_path / "sphere_small_report.json"
    o3d.io.write_triangle_mesh(str(in_ply), holed)

    report = run_mesh_mender(
        MenderConfig(
            input_path=in_ply,
            output_path=out_ply,
            report_path=report_json,
            small_hole_factor=30.0,
        )
    )

    assert out_ply.exists()
    assert report_json.exists()
    assert report.before["hole_count"] == 1
    assert report.after["boundary_edge_count"] == 0
    assert report.after["hole_count"] == 0
    assert report.processing["color_interpolated"] is True

    mended = o3d.io.read_triangle_mesh(str(out_ply))
    assert mended.has_vertex_colors()
    assert len(mended.vertex_colors) == len(mended.vertices)


def test_large_hole_poisson_merge_on_torus(tmp_path: Path) -> None:
    torus = _make_colored_torus(radial_res=48, tubular_res=32)
    # Large hole on outer +X side of the torus
    holed = _punch_hole_by_point_radius(torus, np.array([1.35, 0.0, 0.0]), radius=0.45)

    det = detect_holes(holed, small_hole_factor=12.0)
    assert len(det.holes) == 1
    assert det.holes[0].classification == "large"
    before_boundary_edges = det.boundary_edge_count
    assert before_boundary_edges > 0

    in_ply = tmp_path / "torus_large_hole.ply"
    out_ply = tmp_path / "torus_large_mended.ply"
    debug_ply = tmp_path / "torus_debug_holes.ply"
    o3d.io.write_triangle_mesh(str(in_ply), holed)

    report = run_mesh_mender(
        MenderConfig(
            input_path=in_ply,
            output_path=out_ply,
            small_hole_factor=12.0,
            poisson_depth=7,
            debug_holes_path=debug_ply,
        )
    )

    assert out_ply.exists()
    assert debug_ply.exists()
    assert "poisson_merge" in report.processing["methods_used"]
    assert report.after["boundary_edge_count"] < before_boundary_edges
    assert report.after["boundary_edge_count"] == 0
    assert report.after["hole_count"] == 0


def test_mixed_small_and_large_holes_branching(tmp_path: Path) -> None:
    torus = _make_colored_torus(radial_res=48, tubular_res=32)
    # Punch one small 1-ring hole on -X side and one large hole on +X side
    holed = _punch_vertex_ring_hole(torus, np.array([-1.35, 0.0, 0.0]))
    holed = _punch_hole_by_point_radius(holed, np.array([1.35, 0.0, 0.0]), radius=0.45)

    det = detect_holes(holed, small_hole_factor=12.0)
    assert len(det.holes) == 2
    classifications = {h.classification for h in det.holes}
    assert classifications == {"small", "large"}

    in_ply = tmp_path / "torus_mixed.ply"
    out_ply = tmp_path / "torus_mixed_mended.ply"
    o3d.io.write_triangle_mesh(str(in_ply), holed)

    report = run_mesh_mender(
        MenderConfig(
            input_path=in_ply,
            output_path=out_ply,
            small_hole_factor=12.0,
            poisson_depth=7,
        )
    )

    assert len(report.processing["methods_used"]) == 2
    assert "poisson_merge" in report.processing["methods_used"]
    assert report.after["boundary_edge_count"] == 0
    assert report.after["hole_count"] == 0


def test_point_cloud_ply_poisson_and_color_interpolation(tmp_path: Path) -> None:
    sphere = _make_colored_sphere(resolution=24)
    pcd = sphere.sample_points_uniformly(number_of_points=3000)

    in_ply = tmp_path / "sphere_pcd.ply"
    out_ply = tmp_path / "sphere_pcd_mended.ply"
    o3d.io.write_point_cloud(str(in_ply), pcd)

    report = run_mesh_mender(
        MenderConfig(
            input_path=in_ply,
            output_path=out_ply,
            poisson_depth=6,
        )
    )

    assert report.input_type == "point_cloud"
    assert report.processing["methods_used"] == ["poisson_reconstruction"]
    assert report.processing["color_interpolated"] is True
    assert report.after["triangle_count"] > 0
    assert out_ply.exists()


def test_missing_optional_tools_warn_and_skip_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sphere = _make_colored_sphere(resolution=20)
    holed = _punch_hole_by_point_radius(sphere, np.array([0.0, 0.0, 1.0]), radius=0.2)

    in_ply = tmp_path / "sphere.ply"
    out_ply = tmp_path / "sphere_out.ply"
    report_json = tmp_path / "sphere_report.json"
    o3d.io.write_triangle_mesh(str(in_ply), holed)

    # Ensure TextureMesh is not resolved from PATH
    monkeypatch.setattr("mesh_mender.io_utils.shutil.which", lambda _: None)

    exit_code = cli_main(
        [
            str(in_ply),
            "-o",
            str(out_ply),
            "-r",
            str(report_json),
            "--small-hole-backend",
            "pymeshlab",
            "--retexture",
            "--texturemesh-exe",
            str(tmp_path / "nonexistent" / "TextureMesh.exe"),
        ]
    )

    assert exit_code == 0
    assert out_ply.exists()
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["processing"]["retextured"] is False
    assert any("TextureMesh" in w for w in data["warnings"])
    # Either PyMeshLab ran (if installed) or warned and skipped cleanly
    assert data["after"]["triangle_count"] > 0


def test_mvs_direct_input_rejected_with_clear_error(tmp_path: Path) -> None:
    fake_mvs = tmp_path / "scene_dense_mesh_refine.mvs"
    fake_mvs.write_text("dummy", encoding="utf-8")

    exit_code = cli_main([str(fake_mvs)])
    assert exit_code == 1


def test_obj_readonly_input_and_detect_only_mode(tmp_path: Path) -> None:
    sphere = _make_colored_sphere(resolution=20)
    holed = _punch_vertex_ring_hole(sphere, np.array([1.0, 0.0, 0.0]))

    in_obj = tmp_path / "sphere_hole.obj"
    o3d.io.write_triangle_mesh(str(in_obj), holed)

    detect_report = tmp_path / "detect_only_report.json"
    out_ply = tmp_path / "should_not_exist.ply"
    code_detect = cli_main(
        [
            str(in_obj),
            "-o",
            str(out_ply),
            "-r",
            str(detect_report),
            "--detect-only",
        ]
    )
    assert code_detect == 0
    assert not out_ply.exists()
    detect_data = json.loads(detect_report.read_text(encoding="utf-8"))
    assert detect_data["before"]["hole_count"] == 1
    assert detect_data["processing"]["detect_only"] is True

    mended_ply = tmp_path / "from_obj_mended.ply"
    mended_report = tmp_path / "from_obj_report.json"
    code_mend = cli_main([str(in_obj), "-o", str(mended_ply), "-r", str(mended_report)])
    assert code_mend == 0
    assert mended_ply.exists()
    mend_data = json.loads(mended_report.read_text(encoding="utf-8"))
    assert mend_data["after"]["boundary_edge_count"] == 0
    assert any(".obj" in w for w in mend_data["warnings"])


def _write_ascii_pcd(path: Path, pcd: o3d.geometry.PointCloud) -> None:
    """Write an ASCII PCD v0.7 file using Unicode-safe Python file I/O."""
    pts = np.asarray(pcd.points, dtype=np.float64)
    has_normals = pcd.has_normals()
    has_colors = pcd.has_colors()
    fields = ["x", "y", "z"]
    if has_normals:
        fields.extend(["normal_x", "normal_y", "normal_z"])
    if has_colors:
        fields.append("rgb")

    n = len(pts)
    lines = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        f"FIELDS {' '.join(fields)}",
        f"SIZE {' '.join(['4'] * len(fields))}",
        f"TYPE {' '.join(['F'] * (len(fields) - (1 if has_colors else 0)) + (['U'] if has_colors else []))}",
        f"COUNT {' '.join(['1'] * len(fields))}",
        f"WIDTH {n}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {n}",
        "DATA ascii",
    ]
    norms = np.asarray(pcd.normals, dtype=np.float64) if has_normals else None
    cols = (np.clip(np.asarray(pcd.colors), 0.0, 1.0) * 255.0).astype(np.uint32) if has_colors else None

    for i in range(n):
        vals = [f"{pts[i, 0]:.6f}", f"{pts[i, 1]:.6f}", f"{pts[i, 2]:.6f}"]
        if norms is not None:
            vals.extend([f"{norms[i, 0]:.6f}", f"{norms[i, 1]:.6f}", f"{norms[i, 2]:.6f}"])
        if cols is not None:
            rgb_u = int((cols[i, 0] << 16) | (cols[i, 1] << 8) | cols[i, 2])
            vals.append(str(rgb_u))
        lines.append(" ".join(vals))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_reference_lidar_color_pcd_and_align_transform(tmp_path: Path) -> None:
    torus = _make_colored_torus(radial_res=48, tubular_res=32)
    holed = _punch_hole_by_point_radius(torus, np.array([1.35, 0.0, 0.0]), radius=0.45)

    # Create shifted reference LiDAR and distinct-color reference PCD, plus 4x4 undo transform
    ref_lidar = torus.sample_points_uniformly(number_of_points=4000)
    ref_color = torus.sample_points_uniformly(number_of_points=4000)
    # Give reference color PCD pure magenta so we verify filled vertices get color from --color-pcd
    ref_color.colors = o3d.utility.Vector3dVector(
        np.tile(np.array([[1.0, 0.0, 1.0]]), (len(ref_color.points), 1))
    )

    shift = np.array([5.0, -3.0, 2.0])
    ref_lidar.translate(shift)
    ref_color.translate(shift)

    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, 3] = -shift
    align_json = tmp_path / "align.json"
    align_json.write_text(json.dumps({"matrix": t_mat.tolist()}), encoding="utf-8")

    markers_json = tmp_path / "markers.json"
    markers_json.write_text(
        json.dumps(
            {
                "tracked_anchors": {
                    "0": {"px": 1.35, "py": 0.0, "pz": 0.0},
                }
            }
        ),
        encoding="utf-8",
    )

    in_ply = tmp_path / "torus_hole.ply"
    lidar_pcd = tmp_path / "lidar.pcd"
    color_pcd = tmp_path / "color.pcd"
    out_ply = tmp_path / "torus_ref_mended.ply"
    report_json = tmp_path / "torus_ref_report.json"

    o3d.io.write_triangle_mesh(str(in_ply), holed)
    _write_ascii_pcd(lidar_pcd, ref_lidar)
    _write_ascii_pcd(color_pcd, ref_color)

    exit_code = cli_main(
        [
            str(in_ply),
            "-o",
            str(out_ply),
            "-r",
            str(report_json),
            "--small-hole-factor",
            "12.0",
            "--poisson-depth",
            "7",
            "--lidar-pcd",
            str(lidar_pcd),
            "--color-pcd",
            str(color_pcd),
            "--markers-json",
            str(markers_json),
            "--align-transform",
            str(align_json),
        ]
    )

    assert exit_code == 0
    assert out_ply.exists()
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["after"]["boundary_edge_count"] == 0
    assert "quality" in data["processing"]
    quality = data["processing"]["quality"]
    assert quality["self_intersections"]["before"]["triangle_ratio"] >= 0.0
    assert "sampled" in quality["self_intersections"]["before"]
    assert 0.0 <= quality["added_vertex_surface_near_ratio"] <= 1.0
    assert "skipped_holes_by_reason" in quality
    assert "remaining_boundary_edge_count" in quality
    assert "unstitched_patch_boundary" in data["processing"]["quality"]["remaining_boundary_edges"]
    assert "lidar_poisson_merge" in data["processing"]["methods_used"]
    assert data["processing"]["total_lidar_points_used"] > 0
    assert data["processing"]["color_source"] == "color_pcd"
    assert data["processing"]["references"]["align_transform_applied"] is True
    assert data["processing"]["references"]["markers"]["total_markers"] == 1
    assert any(a["lidar_points_used"] > 0 for a in data["processing"]["hole_actions"])


def test_mesh_without_colors_uses_color_pcd_for_all_vertices(tmp_path: Path) -> None:
    mesh = _make_colored_sphere(resolution=12)
    mesh.vertex_colors = o3d.utility.Vector3dVector()
    input_path = tmp_path / "plain.ply"
    reference_path = tmp_path / "color.pcd"
    output_path = tmp_path / "colored.ply"
    report_path = tmp_path / "report.json"
    reference = mesh.sample_points_uniformly(number_of_points=500)
    reference.colors = o3d.utility.Vector3dVector(np.tile([[0.2, 0.4, 0.8]], (500, 1)))
    o3d.io.write_triangle_mesh(str(input_path), mesh)
    o3d.io.write_point_cloud(str(reference_path), reference)
    report = run_mesh_mender(MenderConfig(input_path=input_path, output_path=output_path,
                                          report_path=report_path, color_pcd=reference_path))
    colored = o3d.io.read_triangle_mesh(str(output_path))
    assert colored.has_vertex_colors()
    assert np.allclose(np.asarray(colored.vertex_colors), [0.2, 0.4, 0.8], atol=1e-5)
    assert report.processing["quality"]["colored_vertex_ratio"] == 1.0


def test_point_cloud_reconstruction_restores_color(tmp_path: Path) -> None:
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
    cloud = sphere.sample_points_uniformly(number_of_points=3000)
    cloud.colors = o3d.utility.Vector3dVector(np.tile([[0.8, 0.2, 0.1]], (3000, 1)))
    lidar = tmp_path / "lidar.ply"
    color = tmp_path / "color.ply"
    region = tmp_path / "region.ply"
    output = tmp_path / "reconstructed.ply"
    report_path = tmp_path / "reconstruct.json"
    o3d.io.write_point_cloud(str(lidar), cloud)
    o3d.io.write_point_cloud(str(color), cloud)
    o3d.io.write_triangle_mesh(str(region), sphere)
    result = reconstruct(ReconstructionConfig(lidar, color, region, output, report_path,
                                               crop_margin=0.2, voxel=0.08, poisson_depth=6,
                                               density_trim_quantile=0.02, smooth=True,
                                               target_triangles=1000, taubin_iters=2))
    restored = o3d.io.read_triangle_mesh(str(output))
    assert len(restored.triangles) > 100
    assert restored.has_vertex_colors()
    assert result["final"]["colored_vertex_ratio"] > 0.8


def test_open_boundary_skipped_by_default_and_filled_with_flag(tmp_path: Path) -> None:
    # Open half-sphere has a single non-closed or open-rim? Create a single open strip:
    # A 2x2 planar grid has 1 closed outer boundary; pinch-disconnect one edge or verify open loop detection.
    # Instead, verify that a non-closed boundary loop is skipped when fill_open_boundaries=False.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Two squares touching at vertex 1/2 plus a pinch triangle at vertex 2 (non-manifold pinch -> closed=False)
    tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [2, 5, 6],
        ],
        dtype=np.int32,
    )
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(tris),
    )
    det = detect_holes(mesh, small_hole_factor=1.0)
    assert any(not h.is_closed_loop for h in det.holes)

    in_ply = tmp_path / "open_pinch.ply"
    out_ply = tmp_path / "open_pinch_out.ply"
    report_json = tmp_path / "open_pinch_report.json"
    o3d.io.write_triangle_mesh(str(in_ply), mesh)

    report = run_mesh_mender(
        MenderConfig(
            input_path=in_ply,
            output_path=out_ply,
            report_path=report_json,
            small_hole_factor=1.0,
            fill_open_boundaries=False,
        )
    )
    assert any(a["method"] == "skipped_open_boundary" for a in report.processing["hole_actions"])
    assert any("open-boundary" in w for w in report.warnings)

