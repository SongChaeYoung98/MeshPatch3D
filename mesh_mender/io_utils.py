"""I/O utilities and external tool resolution for MeshMender3D."""

from __future__ import annotations

import json
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import open3d as o3d

SUPPORTED_INPUT_EXTENSIONS = {".ply", ".obj"}
SUPPORTED_POINT_CLOUD_EXTENSIONS = {".pcd", ".ply"}


@dataclass
class LoadedGeometry:
    """Container for a loaded 3D mesh or point cloud."""

    path: Path
    geometry_type: Literal["mesh", "point_cloud"]
    mesh: o3d.geometry.TriangleMesh | None = None
    point_cloud: o3d.geometry.PointCloud | None = None
    has_vertex_colors: bool = False
    warnings: list[str] = field(default_factory=list)


def _read_obj_fallback(obj_path: Path) -> o3d.geometry.TriangleMesh:
    """Pure-Python OBJ reader fallback for non-ASCII Windows paths where tinyobjloader fails."""
    vertices: list[list[float]] = []
    colors: list[list[float]] = []
    triangles: list[list[int]] = []

    with obj_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) >= 7:
                    colors.append([float(parts[4]), float(parts[5]), float(parts[6])])
            elif parts[0] == "f" and len(parts) >= 4:
                face_verts: list[int] = []
                n_verts = len(vertices)
                for token in parts[1:]:
                    v_str = token.split("/")[0]
                    if not v_str:
                        continue
                    idx = int(v_str)
                    face_verts.append(idx - 1 if idx > 0 else n_verts + idx)
                for i in range(1, len(face_verts) - 1):
                    triangles.append([face_verts[0], face_verts[i], face_verts[i + 1]])

    mesh = o3d.geometry.TriangleMesh()
    if vertices:
        mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    if triangles:
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
    if colors and len(colors) == len(vertices):
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return mesh


def load_geometry(input_path: Path) -> LoadedGeometry:
    """Load a .ply mesh/point cloud or read-only .obj mesh into Open3D structures."""
    resolved = input_path.expanduser()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Input file does not exist: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix == ".mvs":
        raise ValueError(
            "Direct .mvs parsing is not supported. Pass the .ply mesh exported by "
            "FrameForge3D/OpenMVS (for example, scene_dense_mesh_refine.ply), and "
            "optionally provide the .mvs file via --mvs-path for --retexture."
        )
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(
            f"Unsupported input format '{suffix}'. Supported formats: {sorted(SUPPORTED_INPUT_EXTENSIONS)}"
        )

    warnings: list[str] = []
    if suffix == ".obj":
        warnings.append(
            "Loaded .obj as read-only input; output will be written in .ply format."
        )

    try:
        mesh = o3d.io.read_triangle_mesh(str(resolved))
    except UnicodeDecodeError:
        if suffix == ".obj":
            mesh = _read_obj_fallback(resolved)
        else:
            raise
    if suffix == ".obj" and len(mesh.triangles) == 0:
        mesh = _read_obj_fallback(resolved)

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    header_colors = _ply_header_has_rgb(resolved) if suffix == ".ply" else False
    if len(triangles) > 0 and len(vertices) > 0:
        has_colors = mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(vertices)
        if suffix == ".ply":
            has_colors = header_colors and has_colors
        return LoadedGeometry(
            path=resolved,
            geometry_type="mesh",
            mesh=mesh,
            has_vertex_colors=has_colors,
            warnings=warnings,
        )

    if suffix == ".ply":
        pcd = o3d.io.read_point_cloud(str(resolved))
        points = np.asarray(pcd.points)
        if len(points) == 0:
            raise ValueError(f"Input .ply file contains no vertices or points: {resolved}")
        has_colors = pcd.has_colors() and len(pcd.colors) == len(points)
        return LoadedGeometry(
            path=resolved,
            geometry_type="point_cloud",
            point_cloud=pcd,
            has_vertex_colors=has_colors,
            warnings=warnings,
        )

    raise ValueError(f"Input mesh contains no valid triangles: {resolved}")


def _ply_header_has_rgb(path: Path) -> bool:
    with path.open("rb") as stream:
        header = []
        for raw_line in stream:
            line = raw_line.decode("ascii", errors="ignore").strip().lower()
            if line == "end_header":
                break
            header.append(line)
    names = {line.split()[-1] for line in header if line.startswith("property") and len(line.split()) >= 3}
    return {"red", "green", "blue"}.issubset(names)


def save_mesh(mesh: o3d.geometry.TriangleMesh, output_path: Path) -> Path:
    """Save a TriangleMesh to a .ply file."""
    target = output_path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() != ".ply":
        target = target.with_suffix(".ply")

    ok = o3d.io.write_triangle_mesh(str(target), mesh, write_ascii=False)
    if not ok:
        raise RuntimeError(f"Failed to write output mesh: {target}")
    return target


def save_report(report_data: dict[str, Any], report_path: Path) -> Path:
    """Write processing report dictionary as formatted UTF-8 JSON."""
    target = report_path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def resolve_texture_mesh_executable(explicit_path: Path | None = None) -> Path | None:
    """Resolve OpenMVS TextureMesh executable from an explicit path/dir or system PATH."""
    exe_name = "TextureMesh.exe" if platform.system() == "Windows" else "TextureMesh"

    if explicit_path is not None:
        candidate = explicit_path.expanduser()
        if candidate.is_dir():
            candidate = candidate / exe_name
        if candidate.exists() and candidate.is_file():
            return candidate
        return None

    found = shutil.which(exe_name) or shutil.which("TextureMesh")
    return Path(found) if found else None


def _read_pcd_fallback(pcd_path: Path) -> o3d.geometry.PointCloud:
    """Pure-Python PCD v0.7 reader fallback for non-ASCII Windows paths."""
    header: dict[str, list[str]] = {}
    with pcd_path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            key = tokens[0].upper()
            header[key] = tokens[1:]
            if key == "DATA":
                break

        data_mode = header.get("DATA", ["ascii"])[0].lower()
        fields = header.get("FIELDS", [])
        sizes = [int(s) for s in header.get("SIZE", [])]
        types = header.get("TYPE", [])
        n_points = int(header.get("POINTS", ["0"])[0])

        if data_mode == "binary":
            type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 4): "<u4", ("I", 4): "<i4", ("U", 1): "u1"}
            dtype = np.dtype([(name, type_map[(t, sz)]) for name, t, sz in zip(fields, types, sizes)])
            arr = np.fromfile(f, dtype=dtype, count=n_points)
            pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
            norms = (
                np.column_stack([arr["normal_x"], arr["normal_y"], arr["normal_z"]]).astype(np.float64)
                if {"normal_x", "normal_y", "normal_z"}.issubset(fields)
                else None
            )
            rgb_raw = arr["rgb"].view(np.uint32) if "rgb" in fields else None
        elif data_mode == "ascii":
            rows = np.loadtxt(f, dtype=np.float64, max_rows=n_points)
            if rows.ndim == 1:
                rows = rows.reshape(1, -1)
            col_idx = {name: i for i, name in enumerate(fields)}
            pts = rows[:, [col_idx["x"], col_idx["y"], col_idx["z"]]]
            norms = (
                rows[:, [col_idx["normal_x"], col_idx["normal_y"], col_idx["normal_z"]]]
                if {"normal_x", "normal_y", "normal_z"}.issubset(col_idx)
                else None
            )
            rgb_raw = rows[:, col_idx["rgb"]].astype(np.uint32) if "rgb" in col_idx else None
        else:
            raise ValueError(f"Unsupported PCD DATA mode '{data_mode}' in {pcd_path}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if norms is not None:
        pcd.normals = o3d.utility.Vector3dVector(norms)
    if rgb_raw is not None:
        r = ((rgb_raw >> 16) & 0xFF).astype(np.float64) / 255.0
        g = ((rgb_raw >> 8) & 0xFF).astype(np.float64) / 255.0
        b = (rgb_raw & 0xFF).astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(np.column_stack([r, g, b]))
    return pcd


def load_point_cloud(pcd_path: Path) -> o3d.geometry.PointCloud:
    """Load a reference .pcd or .ply point cloud file."""
    resolved = pcd_path.expanduser()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Reference point cloud does not exist: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix not in SUPPORTED_POINT_CLOUD_EXTENSIONS:
        raise ValueError(
            f"Unsupported point cloud format '{suffix}'. Supported: {sorted(SUPPORTED_POINT_CLOUD_EXTENSIONS)}"
        )

    try:
        pcd = o3d.io.read_point_cloud(str(resolved))
    except UnicodeDecodeError:
        if suffix == ".pcd":
            pcd = _read_pcd_fallback(resolved)
        else:
            raise

    if len(pcd.points) == 0 and suffix == ".pcd":
        pcd = _read_pcd_fallback(resolved)

    if len(pcd.points) == 0:
        raise ValueError(f"Reference point cloud contains no points: {resolved}")
    return pcd


def load_align_transform(transform_path: Path) -> np.ndarray:
    """Load a 4x4 alignment transformation matrix from a JSON file."""
    resolved = transform_path.expanduser()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Alignment transform JSON does not exist: {resolved}")

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("matrix", "transform", "T"):
            if key in raw:
                raw = raw[key]
                break

    mat = np.asarray(raw, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"Alignment transform must be a finite 4x4 matrix: {resolved}")
    return mat


def crop_point_cloud_to_aabb(
    pcd: o3d.geometry.PointCloud,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    margin: float = 0.25,
) -> o3d.geometry.PointCloud:
    """Return a subset of `pcd` within [bbox_min - margin, bbox_max + margin]."""
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return o3d.geometry.PointCloud()

    lo = bbox_min - margin
    hi = bbox_max + margin
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(indices)


def summarize_markers_json(
    markers_path: Path,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    margin: float = 0.3,
    has_align_transform: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Parse tracked_markers.json metadata and check spatial overlap with the target mesh."""
    resolved = markers_path.expanduser()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Markers JSON file does not exist: {resolved}")

    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Markers JSON must be a JSON object: {resolved}")

    warnings: list[str] = []
    group_counts: dict[str, int] = {}
    all_positions: list[list[float]] = []
    near_mesh_count = 0

    lo = bbox_min - margin
    hi = bbox_max + margin
    for group_name, group_val in data.items():
        if not isinstance(group_val, dict):
            continue
        items = [v for v in group_val.values() if isinstance(v, dict) and {"px", "py", "pz"}.issubset(v)]
        group_counts[group_name] = len(items)
        for item in items:
            pos = [float(item["px"]), float(item["py"]), float(item["pz"])]
            all_positions.append(pos)
            pos_arr = np.asarray(pos, dtype=np.float64)
            if np.all((pos_arr >= lo) & (pos_arr <= hi)):
                near_mesh_count += 1

    if not has_align_transform:
        warnings.append(
            "Markers JSON contains position/scale fields only (no orientation or mesh correspondence pairs); "
            "skipping automatic marker-based alignment (use --align-transform if manual alignment is needed)."
        )

    summary: dict[str, Any] = {
        "path": str(resolved),
        "groups": group_counts,
        "total_markers": len(all_positions),
        "markers_near_mesh": near_mesh_count,
    }
    if all_positions:
        pos_mat = np.asarray(all_positions, dtype=np.float64)
        summary["bbox_min"] = [round(float(x), 6) for x in pos_mat.min(axis=0)]
        summary["bbox_max"] = [round(float(x), 6) for x in pos_mat.max(axis=0)]
    return summary, warnings
