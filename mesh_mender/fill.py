"""Hole filling and Poisson surface reconstruction + merge utilities."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import open3d as o3d

from .detect import HoleDetectionResult, HoleInfo, extract_boundary_edges, trace_boundary_loops


@dataclass
class FillResult:
    """Output mesh and per-hole / stage processing metadata."""

    mesh: o3d.geometry.TriangleMesh
    hole_actions: list[dict[str, object]] = field(default_factory=list)
    methods_used: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    discarded_fragments: int = 0
    small_fill_points: np.ndarray | None = None
    large_fill_points: np.ndarray | None = None


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _has_pymeshlab() -> bool:
    try:
        import pymeshlab  # noqa: F401
        return True
    except ImportError:
        return False


def _fill_small_holes_pymeshlab(
    mesh: o3d.geometry.TriangleMesh,
    small_holes: list[HoleInfo],
) -> tuple[o3d.geometry.TriangleMesh, list[dict[str, object]]]:
    """Fill small holes using PyMeshLab's meshing_close_holes filter."""
    import pymeshlab

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int32)
    colors = np.asarray(mesh.vertex_colors, dtype=np.float64) if mesh.has_vertex_colors() else None

    ms = pymeshlab.MeshSet()
    if colors is not None and len(colors) == len(vertices):
        rgba = np.column_stack([colors, np.ones(len(vertices), dtype=np.float64)])
        pm_mesh = pymeshlab.Mesh(
            vertex_matrix=vertices,
            face_matrix=triangles,
            v_color_matrix=rgba,
        )
    else:
        pm_mesh = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=triangles)
    ms.add_mesh(pm_mesh, "input_mesh")

    max_edges = max(hole.edge_count for hole in small_holes)
    ms.meshing_close_holes(maxholesize=max_edges, newfaceselected=False)
    out_pm = ms.current_mesh()

    out_mesh = o3d.geometry.TriangleMesh()
    out_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(out_pm.vertex_matrix(), dtype=np.float64))
    out_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(out_pm.face_matrix(), dtype=np.int32))
    if out_pm.has_vertex_color():
        rgba_out = np.asarray(out_pm.vertex_color_matrix(), dtype=np.float64)
        out_mesh.vertex_colors = o3d.utility.Vector3dVector(rgba_out[:, :3])

    actions = [
        {
            "hole_id": h.hole_id,
            "classification": h.classification,
            "method": "pymeshlab_close_holes",
            "status": "filled",
            "lidar_points_used": 0,
        }
        for h in small_holes
    ]
    return out_mesh, actions


def _fill_small_holes_local(
    mesh: o3d.geometry.TriangleMesh,
    small_holes: list[HoleInfo],
    warnings: list[str],
) -> tuple[o3d.geometry.TriangleMesh, list[dict[str, object]]]:
    """Fill simple closed small holes by local boundary-loop triangulation."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64).tolist()
    triangles = np.asarray(mesh.triangles, dtype=np.int32).tolist()
    has_colors = mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(vertices)
    colors = np.asarray(mesh.vertex_colors, dtype=np.float64).tolist() if has_colors else None

    boundary_half_edges, _ = extract_boundary_edges(mesh)
    raw_loops = trace_boundary_loops(boundary_half_edges)

    # Match traced closed loops by vertex set so we use exact boundary half-edge orientation
    loop_by_vset: dict[frozenset[int], list[tuple[int, int]]] = {}
    for comp_edges, is_closed in raw_loops:
        if is_closed:
            vset = frozenset(u for u, _ in comp_edges)
            loop_by_vset[vset] = comp_edges

    actions: list[dict[str, object]] = []
    for hole in small_holes:
        vset = frozenset(hole.vertex_indices)
        comp_edges = loop_by_vset.get(vset)
        if not hole.is_closed_loop or comp_edges is None or len(comp_edges) < 3:
            _append_unique(
                warnings,
                f"Skipped small hole #{hole.hole_id} (non-manifold or open boundary; install pymeshlab for advanced closing).",
            )
            actions.append(
                {
                    "hole_id": hole.hole_id,
                    "classification": hole.classification,
                    "method": "open3d_local_triangulation",
                    "status": "skipped",
                    "lidar_points_used": 0,
                }
            )
            continue

        if len(comp_edges) == 3:
            # 3-edge loop closes directly with one triangle in opposite winding
            v0, v1 = comp_edges[0]
            _, v2 = comp_edges[1]
            triangles.append([v2, v1, v0])
        else:
            loop_verts = [u for u, _ in comp_edges]
            vert_coords = np.asarray([vertices[idx] for idx in loop_verts], dtype=np.float64)
            center_idx = len(vertices)
            vertices.append(vert_coords.mean(axis=0).tolist())
            if colors is not None:
                loop_cols = np.asarray([colors[idx] for idx in loop_verts], dtype=np.float64)
                colors.append(loop_cols.mean(axis=0).tolist())

            for u, v in comp_edges:
                # Reversing boundary half-edge u -> v to v -> u matches adjacent triangle winding
                triangles.append([v, u, center_idx])

        actions.append(
            {
                "hole_id": hole.hole_id,
                "classification": hole.classification,
                "method": "open3d_local_triangulation",
                "status": "filled",
                "lidar_points_used": 0,
            }
        )

    out_mesh = o3d.geometry.TriangleMesh()
    out_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    out_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
    if colors is not None:
        out_mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return out_mesh, actions


def fill_small_holes(
    mesh: o3d.geometry.TriangleMesh,
    small_holes: list[HoleInfo],
    backend: Literal["auto", "open3d", "pymeshlab"] = "auto",
) -> FillResult:
    """Fill detected small holes using PyMeshLab (optional) or Open3D local triangulation."""
    warnings: list[str] = []
    if not small_holes:
        return FillResult(mesh=mesh)

    pymeshlab_available = _has_pymeshlab()
    if backend == "pymeshlab":
        if not pymeshlab_available:
            warnings.append(
                "PyMeshLab is not installed; skipping small-hole filling as requested."
            )
            actions = [
                {
                    "hole_id": h.hole_id,
                    "classification": h.classification,
                    "method": "pymeshlab_close_holes",
                    "status": "skipped",
                    "lidar_points_used": 0,
                }
                for h in small_holes
            ]
            return FillResult(mesh=mesh, hole_actions=actions, warnings=warnings)

        out_mesh, actions = _fill_small_holes_pymeshlab(mesh, small_holes)
        return FillResult(
            mesh=out_mesh,
            hole_actions=actions,
            methods_used=["pymeshlab_close_holes"],
            warnings=warnings,
        )

    if backend == "auto" and pymeshlab_available:
        out_mesh, actions = _fill_small_holes_pymeshlab(mesh, small_holes)
        return FillResult(
            mesh=out_mesh,
            hole_actions=actions,
            methods_used=["pymeshlab_close_holes"],
            warnings=warnings,
        )

    out_mesh, actions = _fill_small_holes_local(mesh, small_holes, warnings)
    used = ["open3d_local_triangulation"] if any(a["status"] == "filled" for a in actions) else []
    return FillResult(
        mesh=out_mesh,
        hole_actions=actions,
        methods_used=used,
        warnings=warnings,
    )


def _compute_surface_distances(
    mesh: o3d.geometry.TriangleMesh,
    query_points: np.ndarray,
) -> np.ndarray:
    """Compute unsigned Euclidean distances from query_points to a mesh surface."""
    if len(query_points) == 0:
        return np.empty(0, dtype=np.float64)

    if hasattr(o3d.t.geometry, "RaycastingScene"):
        scene = o3d.t.geometry.RaycastingScene()
        t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene.add_triangles(t_mesh)
        pts_f32 = o3d.core.Tensor(query_points.astype(np.float32))
        dists = scene.compute_distance(pts_f32).numpy().astype(np.float64)
        return dists

    # Fallback: sample dense surface points and compute NN distance via KDTreeFlann
    sample_count = max(20000, len(mesh.triangles) * 4)
    sampled = mesh.sample_points_uniformly(number_of_points=sample_count)
    kdtree = o3d.geometry.KDTreeFlann(sampled)
    dists = np.empty(len(query_points), dtype=np.float64)
    for i, pt in enumerate(query_points):
        _, _, sq_d = kdtree.search_knn_vector_3d(pt, 1)
        dists[i] = float(np.sqrt(sq_d[0]))
    return dists


def _build_oriented_sample_cloud(
    mesh: o3d.geometry.TriangleMesh,
    min_samples: int = 20000,
) -> o3d.geometry.PointCloud:
    """Build a dense oriented point cloud combining mesh vertices and surface samples."""
    work_mesh = o3d.geometry.TriangleMesh(mesh)
    work_mesh.compute_vertex_normals()

    verts = np.asarray(work_mesh.vertices)
    v_norms = np.asarray(work_mesh.vertex_normals)
    n_samples = max(min_samples, len(work_mesh.triangles) * 4)
    sampled = work_mesh.sample_points_uniformly(number_of_points=n_samples)

    all_pts = np.vstack([verts, np.asarray(sampled.points)])
    all_norms = np.vstack([v_norms, np.asarray(sampled.normals)])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    pcd.normals = o3d.utility.Vector3dVector(all_norms)
    return pcd


def _close_mask_pinholes(triangles: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill isolated false triangles in a triangle selection mask using edge adjacency."""
    if not np.any(mask):
        return mask

    # Build triangle adjacency via shared undirected edges
    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    for tri_idx, tri in enumerate(triangles):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(key, []).append(tri_idx)

    updated = mask.copy()
    for _ in range(2):
        to_enable: list[int] = []
        for tri_idx in np.flatnonzero(~updated):
            tri = triangles[tri_idx]
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            selected_neighbors = 0
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                neighbors = edge_to_tris.get(key, [])
                if any(nb != tri_idx and updated[nb] for nb in neighbors):
                    selected_neighbors += 1
            if selected_neighbors >= 2:
                to_enable.append(int(tri_idx))
        if not to_enable:
            break
        updated[to_enable] = True
    return updated


def _extract_triangle_components(triangles: np.ndarray) -> list[list[int]]:
    """Group triangle indices into vertex-connected mesh components."""
    if len(triangles) == 0:
        return []

    vert_to_tris: dict[int, list[int]] = {}
    for tri_idx, tri in enumerate(triangles):
        for v in tri:
            vert_to_tris.setdefault(int(v), []).append(tri_idx)

    visited = [False] * len(triangles)
    components: list[list[int]] = []
    for start in range(len(triangles)):
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([start])
        comp: list[int] = []
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for v in triangles[curr]:
                for nb in vert_to_tris.get(int(v), []):
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
        components.append(comp)
    return components


def _bridge_closed_loops(
    verts_a: np.ndarray,
    loop_a: list[tuple[int, int]],
    verts_b: np.ndarray,
    loop_b: list[tuple[int, int]],
    b_index_offset: int,
) -> list[list[int]]:
    """Zip two nearby closed boundary loops into watertight bridge triangles.

    loop_a is oriented along mesh A's boundary half-edges (u -> v).
    loop_b is oriented along patch B's boundary half-edges (u -> v).
    """
    ring_a = [u for u, _ in loop_a]
    ring_b = [u for u, _ in loop_b]
    m = len(ring_a)
    n = len(ring_b)
    if m < 3 or n < 3:
        return []

    pts_a = verts_a[ring_a]
    pts_b = verts_b[ring_b]

    # Pick closest starting pair (0, j0)
    dists_to_a0 = np.linalg.norm(pts_b - pts_a[0], axis=1)
    j0 = int(np.argmin(dists_to_a0))

    ring_b = ring_b[j0:] + ring_b[:j0]
    pts_b = np.roll(pts_b, -j0, axis=0)

    # Determine traversal orientation: bridge triangles need loop_b reversed relative to loop_a
    # if both loops currently walk in the same spatial direction around the hole.
    tan_a = pts_a[1 % m] - pts_a[0]
    tan_b_fwd = pts_b[1 % n] - pts_b[0]
    tan_b_rev = pts_b[-1] - pts_b[0]
    # Because loop_b comes from patch B interior half-edges, opposite traversal gives matching
    # outward normals when tangents align in the same spatial direction.
    if float(np.dot(tan_a, tan_b_fwd)) < float(np.dot(tan_a, tan_b_rev)):
        ring_b = [ring_b[0]] + list(reversed(ring_b[1:]))
        pts_b = np.vstack([pts_b[0:1], pts_b[:0:-1]])

    bridge_tris: list[list[int]] = []
    i = 0
    j = 0
    while i < m or j < n:
        a_curr = ring_a[i % m]
        a_next = ring_a[(i + 1) % m]
        b_curr = ring_b[j % n] + b_index_offset
        b_next = ring_b[(j + 1) % n] + b_index_offset

        if i == m:
            bridge_tris.append([a_curr, b_curr, b_next])
            j += 1
        elif j == n:
            bridge_tris.append([a_next, a_curr, b_curr])
            i += 1
        else:
            d_adv_a = float(np.linalg.norm(pts_a[(i + 1) % m] - pts_b[j % n]))
            d_adv_b = float(np.linalg.norm(pts_a[i % m] - pts_b[(j + 1) % n]))
            if d_adv_a <= d_adv_b:
                bridge_tris.append([a_next, a_curr, b_curr])
                i += 1
            else:
                bridge_tris.append([a_curr, b_curr, b_next])
                j += 1

    return bridge_tris


def reconstruct_point_cloud_poisson(
    pcd: o3d.geometry.PointCloud,
    poisson_depth: int = 8,
    density_trim_quantile: float = 0.02,
) -> FillResult:
    """Reconstruct a watertight/trimmed triangle mesh from a point cloud using Poisson."""
    warnings: list[str] = []
    work_pcd = o3d.geometry.PointCloud(pcd)
    if not work_pcd.has_normals():
        pts = np.asarray(work_pcd.points)
        bbox = work_pcd.get_axis_aligned_bounding_box()
        extent = float(np.linalg.norm(bbox.get_extent()))
        radius = max(extent * 0.05, 1e-3)
        work_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
        )
        if len(pts) >= 10:
            try:
                work_pcd.orient_normals_consistent_tangent_plane(k=min(15, len(pts) - 1))
            except RuntimeError:
                warnings.append(
                    "Consistent tangent-plane normal orientation failed; using default estimated normals."
                )

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        work_pcd, depth=poisson_depth
    )
    densities_arr = np.asarray(densities)
    if len(densities_arr) > 0 and density_trim_quantile > 0.0:
        kdtree = o3d.geometry.KDTreeFlann(work_pcd)
        mesh_verts = np.asarray(mesh.vertices)
        nn_dists = np.empty(len(mesh_verts), dtype=np.float64)
        for idx, pt in enumerate(mesh_verts):
            _, _, sq_d = kdtree.search_knn_vector_3d(pt, 1)
            nn_dists[idx] = float(np.sqrt(sq_d[0]))

        # Trim only vertices that have both low Poisson density and large distance to input points
        density_thresh = float(np.quantile(densities_arr, density_trim_quantile))
        dist_thresh = float(np.quantile(nn_dists, 0.95)) * 1.5
        remove_mask = (densities_arr < density_thresh) & (nn_dists > max(dist_thresh, 1e-6))
        if np.any(remove_mask):
            mesh.remove_vertices_by_mask(remove_mask)

    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return FillResult(
        mesh=mesh,
        hole_actions=[
            {
                "hole_id": 0,
                "classification": "point_cloud",
                "method": "poisson_reconstruction",
                "status": "reconstructed",
            }
        ],
        methods_used=["poisson_reconstruction"],
        warnings=warnings,
    )


@dataclass
class HoleRoi:
    """Loop-aligned 3D + projected-2D region of interest for a target hole."""

    hole_id: int
    loop_pts: np.ndarray
    center: np.ndarray
    basis_2d: np.ndarray
    plane_normal: np.ndarray
    poly_2d: np.ndarray
    max_r: float
    plane_limit: float

    def contains(
        self,
        points: np.ndarray,
        border_margin: float,
    ) -> np.ndarray:
        """Return boolean mask of points inside the hole polygon/border and near its plane."""
        if len(points) == 0:
            return np.zeros(0, dtype=bool)

        rel = points - self.center
        plane_off = np.abs(rel @ self.plane_normal)
        in_plane_idx = np.flatnonzero(plane_off <= self.plane_limit)
        if len(in_plane_idx) == 0:
            return np.zeros(len(points), dtype=bool)

        sub_pts = points[in_plane_idx]
        # Coarse radial bound around loop center to keep 2D/3D checks fast
        coarse_ok = np.linalg.norm(sub_pts - self.center, axis=1) <= (self.max_r + border_margin)
        cand_idx = in_plane_idx[coarse_ok]
        if len(cand_idx) == 0:
            return np.zeros(len(points), dtype=bool)

        cand_pts = points[cand_idx]
        pts_2d = (cand_pts - self.center) @ self.basis_2d
        inside = _points_in_polygon_2d(pts_2d, self.poly_2d)

        # Points outside the 2D loop polygon are only kept if within border_margin of the 3D loop
        out_sub = np.flatnonzero(~inside)
        if len(out_sub) > 0 and border_margin > 0.0:
            near_border = _min_dist_to_points_chunked(cand_pts[out_sub], self.loop_pts) <= border_margin
            inside[out_sub] = near_border

        mask = np.zeros(len(points), dtype=bool)
        mask[cand_idx[inside]] = True
        return mask


def _points_in_polygon_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test in 2D."""
    n = len(poly)
    if n < 3 or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)

    px = pts[:, 0]
    py = pts[:, 1]
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    inside = np.zeros(len(pts), dtype=bool)
    for i in range(n):
        cond_y = (y1[i] > py) != (y2[i] > py)
        if not np.any(cond_y):
            continue
        denom = (y2[i] - y1[i]) if abs(y2[i] - y1[i]) > 1e-12 else 1e-12
        x_inter = (x2[i] - x1[i]) * (py[cond_y] - y1[i]) / denom + x1[i]
        crossings = px[cond_y] < x_inter
        inside[cond_y] ^= crossings
    return inside


def _min_dist_to_points_chunked(
    queries: np.ndarray,
    ref_pts: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Compute minimum Euclidean distance from each query point to ref_pts in chunks."""
    out = np.empty(len(queries), dtype=np.float64)
    for start in range(0, len(queries), chunk_size):
        block = queries[start : start + chunk_size]
        diff = block[:, None, :] - ref_pts[None, :, :]
        out[start : start + len(block)] = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    return out


def _build_hole_rois(
    mesh: o3d.geometry.TriangleMesh,
    target_holes: list[HoleInfo],
    mean_edge_length: float,
) -> dict[int, HoleRoi]:
    """Build loop-aligned ROIs (boundary loop + fitted interior plane) for target holes."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    boundary_edges, _ = extract_boundary_edges(mesh)
    traced_loops = trace_boundary_loops(boundary_edges)

    loop_points_by_centroid: list[tuple[np.ndarray, np.ndarray]] = []
    for comp_edges, _ in traced_loops:
        v_ids = np.asarray([u for u, _ in comp_edges], dtype=np.int64)
        if len(v_ids) == 0:
            continue
        pts = verts[v_ids]
        loop_points_by_centroid.append((pts.mean(axis=0), pts))

    rois: dict[int, HoleRoi] = {}
    for hole in target_holes:
        center = np.asarray(hole.centroid, dtype=np.float64)
        if loop_points_by_centroid:
            loop_pts = min(
                loop_points_by_centroid,
                key=lambda item: float(np.linalg.norm(item[0] - center)),
            )[1]
        else:
            loop_pts = center.reshape(1, 3)

        l_center = loop_pts.mean(axis=0)
        rel = loop_pts - l_center
        if len(loop_pts) >= 3:
            _, _, vt = np.linalg.svd(rel, full_matrices=False)
            basis_2d = np.column_stack([vt[0], vt[1]])
            plane_normal = vt[2]
        else:
            basis_2d = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
            plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        poly_2d = rel @ basis_2d
        max_r = max(float(np.linalg.norm(rel, axis=1).max()), hole.perimeter / (2.0 * np.pi))
        plane_thickness = float(np.abs(rel @ plane_normal).max()) if len(loop_pts) >= 3 else 0.0
        plane_limit = max(plane_thickness + 0.25 * max_r, 6.0 * mean_edge_length)

        rois[hole.hole_id] = HoleRoi(
            hole_id=hole.hole_id,
            loop_pts=loop_pts,
            center=l_center,
            basis_2d=basis_2d,
            plane_normal=plane_normal,
            poly_2d=poly_2d,
            max_r=max_r,
            plane_limit=plane_limit,
        )
    return rois


def extract_lidar_points_for_holes(
    mesh: o3d.geometry.TriangleMesh,
    lidar_pcd: o3d.geometry.PointCloud,
    target_holes: list[HoleInfo],
    hole_rois: dict[int, HoleRoi],
    mean_edge_length: float,
    lidar_radius: float | None = None,
    bbox_margin: float = 0.05,
) -> tuple[o3d.geometry.PointCloud, dict[int, int]]:
    """Extract reference LiDAR points inside target hole ROIs (loop + plane) and mesh AABB."""
    per_hole_counts: dict[int, int] = {h.hole_id: 0 for h in target_holes}
    if not target_holes or len(lidar_pcd.points) == 0:
        return o3d.geometry.PointCloud(), per_hole_counts

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    effective_margin = max(bbox_margin, 4.0 * mean_edge_length)
    lo = verts.min(axis=0) - effective_margin
    hi = verts.max(axis=0) + effective_margin

    l_pts = np.asarray(lidar_pcd.points, dtype=np.float64)
    aabb_indices = np.flatnonzero(np.all((l_pts >= lo) & (l_pts <= hi), axis=1))
    if len(aabb_indices) == 0:
        return o3d.geometry.PointCloud(), per_hole_counts

    cropped = lidar_pcd.select_by_index(aabb_indices)
    cropped_pts = np.asarray(cropped.points, dtype=np.float64)

    # Check if existing normals are missing, non-finite, or zero-length (some PCD exporters write 0 normals)
    needs_normals = not cropped.has_normals()
    if not needs_normals:
        c_norms = np.asarray(cropped.normals, dtype=np.float64)
        valid_norms = np.isfinite(c_norms).all(axis=1) & (np.linalg.norm(c_norms, axis=1) > 1e-8)
        if not np.all(valid_norms):
            needs_normals = True

    # Downsample overly dense clouds (>150k points in AABB) before normal estimation & Poisson
    if len(cropped_pts) > 150000 and mean_edge_length > 0.0:
        voxel_size = max(0.35 * mean_edge_length, 1e-4)
        cropped = cropped.voxel_down_sample(voxel_size=voxel_size)
        cropped_pts = np.asarray(cropped.points, dtype=np.float64)

    if needs_normals and len(cropped_pts) > 0:
        search_radius = max(4.0 * mean_edge_length, 0.05)
        cropped.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=search_radius, max_nn=30)
        )

    border_margin = (
        float(lidar_radius)
        if lidar_radius is not None
        else max(0.04, 3.0 * mean_edge_length)
    )

    combined_mask = np.zeros(len(cropped_pts), dtype=bool)
    for hole in target_holes:
        roi = hole_rois[hole.hole_id]
        hole_mask = roi.contains(cropped_pts, border_margin=border_margin)
        per_hole_counts[hole.hole_id] = int(hole_mask.sum())
        combined_mask |= hole_mask

    selected_indices = np.flatnonzero(combined_mask)
    if len(selected_indices) == 0:
        return o3d.geometry.PointCloud(), per_hole_counts

    roi_pcd = cropped.select_by_index(selected_indices)

    # Orient each LiDAR normal to agree with its nearest mesh vertex normal
    work_mesh = o3d.geometry.TriangleMesh(mesh)
    work_mesh.compute_vertex_normals()
    mesh_pcd = o3d.geometry.PointCloud()
    mesh_pcd.points = work_mesh.vertices
    mesh_tree = o3d.geometry.KDTreeFlann(mesh_pcd)
    m_norms = np.asarray(work_mesh.vertex_normals, dtype=np.float64)
    r_pts = np.asarray(roi_pcd.points, dtype=np.float64)
    r_norms = np.asarray(roi_pcd.normals, dtype=np.float64).copy()

    # Drop any degenerate zero normals that could remain on isolated points
    valid_mask = np.isfinite(r_norms).all(axis=1) & (np.linalg.norm(r_norms, axis=1) > 1e-8)
    if not np.all(valid_mask):
        roi_pcd = roi_pcd.select_by_index(np.flatnonzero(valid_mask))
        r_pts = np.asarray(roi_pcd.points, dtype=np.float64)
        r_norms = np.asarray(roi_pcd.normals, dtype=np.float64).copy()

    for idx in range(len(r_pts)):
        _, nn_idx, _ = mesh_tree.search_knn_vector_3d(r_pts[idx], 1)
        if float(np.dot(r_norms[idx], m_norms[nn_idx[0]])) < 0.0:
            r_norms[idx] = -r_norms[idx]
    roi_pcd.normals = o3d.utility.Vector3dVector(r_norms)

    return roi_pcd, per_hole_counts


def fill_large_holes_poisson_merge(
    mesh: o3d.geometry.TriangleMesh,
    large_holes: list[HoleInfo],
    mean_edge_length: float,
    poisson_depth: int = 8,
    patch_gap_factor: float = 1.5,
    stitch_tol_factor: float = 3.5,
    fill_open_boundaries: bool = False,
    lidar_pcd: o3d.geometry.PointCloud | None = None,
    lidar_radius: float | None = None,
) -> FillResult:
    """Reconstruct surface via Poisson and merge only safe, stitched patches per hole."""
    warnings: list[str] = []
    if not large_holes:
        return FillResult(mesh=mesh)

    if mean_edge_length <= 0.0:
        warnings.append("Mesh mean edge length is zero; skipping Poisson merge.")
        return FillResult(mesh=mesh, warnings=warnings)

    target_holes = [h for h in large_holes if h.is_closed_loop or fill_open_boundaries]
    skipped_open = [h for h in large_holes if not h.is_closed_loop and not fill_open_boundaries]

    skipped_actions = [
        {
            "hole_id": h.hole_id,
            "classification": h.classification,
            "method": "skipped_open_boundary",
            "status": "skipped",
            "reason": "open_boundary",
            "lidar_points_used": 0,
            "discarded_fragments": 0,
        }
        for h in skipped_open
    ]
    if skipped_open:
        warnings.append(
            f"Skipped {len(skipped_open)} open-boundary large loop(s) (pass --fill-open-boundaries to include them)."
        )

    if not target_holes:
        return FillResult(mesh=mesh, hole_actions=skipped_actions, warnings=warnings)

    hole_rois = _build_hole_rois(mesh, target_holes, mean_edge_length=mean_edge_length)

    sample_pcd = _build_oriented_sample_cloud(mesh)
    per_hole_lidar_counts: dict[int, int] = {h.hole_id: 0 for h in target_holes}
    used_lidar_points = False

    if lidar_pcd is not None and len(lidar_pcd.points) > 0:
        roi_lidar_pcd, per_hole_lidar_counts = extract_lidar_points_for_holes(
            mesh,
            lidar_pcd,
            target_holes,
            hole_rois=hole_rois,
            mean_edge_length=mean_edge_length,
            lidar_radius=lidar_radius,
        )
        if len(roi_lidar_pcd.points) > 0:
            used_lidar_points = True
            combined_pts = np.vstack([np.asarray(sample_pcd.points), np.asarray(roi_lidar_pcd.points)])
            combined_norms = np.vstack([np.asarray(sample_pcd.normals), np.asarray(roi_lidar_pcd.normals)])
            sample_pcd = o3d.geometry.PointCloud()
            sample_pcd.points = o3d.utility.Vector3dVector(combined_pts)
            sample_pcd.normals = o3d.utility.Vector3dVector(combined_norms)
        else:
            warnings.append("No reference LiDAR points fell inside target large-hole ROIs.")

    poisson_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        sample_pcd, depth=poisson_depth
    )

    p_verts = np.asarray(poisson_mesh.vertices, dtype=np.float64)
    p_tris = np.asarray(poisson_mesh.triangles, dtype=np.int32)
    method_name = "lidar_poisson_merge" if used_lidar_points else "poisson_merge"

    if len(p_tris) == 0:
        warnings.append("Poisson reconstruction produced an empty mesh; keeping original mesh.")
        actions = skipped_actions + [
            {
                "hole_id": h.hole_id,
                "classification": h.classification,
                "method": method_name,
                "status": "skipped",
                "reason": "empty_poisson_output",
                "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                "discarded_fragments": 0,
            }
            for h in target_holes
        ]
        return FillResult(mesh=mesh, hole_actions=actions, warnings=warnings)

    orig_verts = np.asarray(mesh.vertices, dtype=np.float64)
    aabb_margin = max(0.05, 4.0 * mean_edge_length)
    aabb_lo = orig_verts.min(axis=0) - aabb_margin
    aabb_hi = orig_verts.max(axis=0) + aabb_margin

    # Check ALL 3 vertices of each Poisson triangle against the original mesh surface
    vert_dists = _compute_surface_distances(mesh, p_verts)
    tri_min_vert_dist = vert_dists[p_tris].min(axis=1)
    tri_max_vert_dist = vert_dists[p_tris].max(axis=1)

    gap_threshold = patch_gap_factor * mean_edge_length
    max_hole_span = max(h.perimeter for h in target_holes)
    extrapolation_limit = max(max_hole_span * 0.6, 8.0 * mean_edge_length)

    tri_centroids = p_verts[p_tris].mean(axis=1)
    in_aabb = np.all((tri_centroids >= aabb_lo) & (tri_centroids <= aabb_hi), axis=1)

    # Check loop + plane ROI membership per target hole
    patch_border_margin = 1.5 * mean_edge_length
    in_target_roi = np.zeros(len(tri_centroids), dtype=bool)
    for h in target_holes:
        in_target_roi |= hole_rois[h.hole_id].contains(
            tri_centroids, border_margin=patch_border_margin
        )

    patch_tri_mask = (
        in_aabb
        & in_target_roi
        & (tri_min_vert_dist > gap_threshold)
        & (tri_max_vert_dist <= extrapolation_limit)
    )
    patch_tri_mask = _close_mask_pinholes(p_tris, patch_tri_mask)
    selected_tris = p_tris[patch_tri_mask]

    if len(selected_tris) == 0:
        warnings.append(
            "No Poisson triangles satisfied gap-threshold and hole-ROI criteria; keeping original mesh."
        )
        actions = skipped_actions + [
            {
                "hole_id": h.hole_id,
                "classification": h.classification,
                "method": method_name,
                "status": "skipped",
                "reason": "no_patch_beyond_gap_threshold",
                "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                "discarded_fragments": 0,
            }
            for h in target_holes
        ]
        return FillResult(mesh=mesh, hole_actions=actions, methods_used=[], warnings=warnings)

    patch_components = _extract_triangle_components(selected_tris)
    orig_tris = np.asarray(mesh.triangles, dtype=np.int32)

    boundary_edges, _ = extract_boundary_edges(mesh)
    orig_loops = trace_boundary_loops(boundary_edges)
    closed_orig_loops: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    for comp_edges, is_closed in orig_loops:
        if is_closed:
            loop_pts = orig_verts[[u for u, _ in comp_edges]]
            closed_orig_loops.append((loop_pts.mean(axis=0), comp_edges))

    # Group candidate patch components by their nearest matching target hole
    hole_centroids = np.asarray([h.centroid for h in target_holes], dtype=np.float64)
    components_by_hole: dict[int, list[list[int]]] = {h.hole_id: [] for h in target_holes}
    for comp_tri_indices in patch_components:
        comp_tris = selected_tris[comp_tri_indices]
        comp_center = p_verts[comp_tris].mean(axis=(0, 1))
        nearest_idx = int(np.argmin(np.linalg.norm(hole_centroids - comp_center, axis=1)))
        components_by_hole[target_holes[nearest_idx].hole_id].append(comp_tri_indices)

    combined_verts = orig_verts.tolist()
    combined_tris = orig_tris.tolist()
    has_colors = mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(orig_verts)
    combined_colors = np.asarray(mesh.vertex_colors, dtype=np.float64).tolist() if has_colors else None

    large_fill_pts_list: list[np.ndarray] = []
    total_discarded_fragments = 0
    actions = list(skipped_actions)
    filled_any = False

    double_surface_dist = 2.0 * mean_edge_length

    for h in target_holes:
        candidates = sorted(components_by_hole[h.hole_id], key=len, reverse=True)
        if not candidates:
            actions.append(
                {
                    "hole_id": h.hole_id,
                    "classification": h.classification,
                    "method": method_name,
                    "status": "skipped",
                    "reason": "no_patch_component",
                    "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                    "discarded_fragments": 0,
                }
            )
            continue

        orig_loop: list[tuple[int, int]] | None = None
        if closed_orig_loops and h.is_closed_loop:
            target_center = np.asarray(h.centroid, dtype=np.float64)
            best_idx = min(
                range(len(closed_orig_loops)),
                key=lambda idx: float(np.linalg.norm(closed_orig_loops[idx][0] - target_center)),
            )
            roi = hole_rois[h.hole_id]
            if float(np.linalg.norm(closed_orig_loops[best_idx][0] - target_center)) <= (
                roi.max_r + max(0.05, 4.0 * mean_edge_length)
            ):
                orig_loop = closed_orig_loops[best_idx][1]

        chosen_patch: tuple[np.ndarray, np.ndarray, list[list[int]]] | None = None
        last_reject_reason = "no_valid_patch"
        discarded_here = 0

        for comp_tri_indices in candidates:
            if chosen_patch is not None:
                discarded_here += 1
                continue
            if len(comp_tri_indices) < 2:
                discarded_here += 1
                last_reject_reason = "fragment_too_small"
                continue

            comp_tris = selected_tris[comp_tri_indices]
            used_p_verts, inverse = np.unique(comp_tris.ravel(), return_inverse=True)
            local_verts = p_verts[used_p_verts]
            local_tris = inverse.reshape(-1, 3)

            local_mesh = o3d.geometry.TriangleMesh()
            local_mesh.vertices = o3d.utility.Vector3dVector(local_verts)
            local_mesh.triangles = o3d.utility.Vector3iVector(local_tris)

            patch_boundary_edges, _ = extract_boundary_edges(local_mesh)
            patch_loops = trace_boundary_loops(patch_boundary_edges)
            closed_patch_loops = [edges for edges, is_closed in patch_loops if is_closed]

            if len(closed_patch_loops) > 1:
                def _loop_perim(edges: list[tuple[int, int]]) -> float:
                    arr = np.asarray(edges, dtype=np.int64)
                    return float(np.linalg.norm(local_verts[arr[:, 1]] - local_verts[arr[:, 0]], axis=1).sum())

                closed_patch_loops.sort(key=_loop_perim, reverse=True)
                inner_holes = [
                    HoleInfo(
                        hole_id=idx,
                        vertex_indices=[u for u, _ in edges],
                        edge_count=len(edges),
                        perimeter=_loop_perim(edges),
                        estimated_area=0.0,
                        centroid=[0.0, 0.0, 0.0],
                        is_closed_loop=True,
                        classification="small",
                    )
                    for idx, edges in enumerate(closed_patch_loops[1:], start=1)
                ]
                local_mesh, _ = _fill_small_holes_local(local_mesh, inner_holes, warnings)
                local_verts = np.asarray(local_mesh.vertices, dtype=np.float64)
                local_tris = np.asarray(local_mesh.triangles, dtype=np.int32)
                patch_boundary_edges, _ = extract_boundary_edges(local_mesh)
                patch_loops = trace_boundary_loops(patch_boundary_edges)
                closed_patch_loops = [edges for edges, is_closed in patch_loops if is_closed]

            # Safety check 1: Must stitch 1-to-1 with original hole rim without extra open edges
            if (
                orig_loop is None
                or len(closed_patch_loops) != 1
                or len(patch_boundary_edges) != len(closed_patch_loops[0])
            ):
                discarded_here += 1
                last_reject_reason = "stitching_failed"
                continue

            patch_loop_points = local_verts[[u for u, _ in closed_patch_loops[0]]]
            rim_points = orig_verts[[u for u, _ in orig_loop]]
            patch_to_rim = _min_dist_to_points_chunked(patch_loop_points, rim_points)
            rim_to_patch = _min_dist_to_points_chunked(rim_points, patch_loop_points)
            stitch_tolerance = max(stitch_tol_factor * mean_edge_length, 1e-8)
            if np.mean(patch_to_rim <= stitch_tolerance) < 0.9 or np.mean(rim_to_patch <= stitch_tolerance) < 0.9:
                discarded_here += 1
                last_reject_reason = "stitching_failed"
                continue

            # Safety check 2: Reject patches where most vertices overlap close to original surface
            local_surf_dists = _compute_surface_distances(mesh, local_verts)
            near_orig_frac = float(np.mean(local_surf_dists <= double_surface_dist))
            if near_orig_frac > 0.65:
                discarded_here += 1
                last_reject_reason = "double_surface_risk"
                continue

            chosen_patch = (local_verts, local_tris, [])
            # Store loop for bridging right after computing vert_offset
            chosen_loop = closed_patch_loops[0]

        total_discarded_fragments += discarded_here

        if chosen_patch is None:
            _append_unique(
                warnings,
                f"Skipped large hole #{h.hole_id} ({last_reject_reason}; discarded {discarded_here} fragment(s)).",
            )
            actions.append(
                {
                    "hole_id": h.hole_id,
                    "classification": h.classification,
                    "method": method_name,
                    "status": "skipped",
                    "reason": last_reject_reason,
                    "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                    "discarded_fragments": discarded_here,
                }
            )
            continue

        local_verts, local_tris, _ = chosen_patch
        vert_offset = len(combined_verts)
        combined_verts.extend(local_verts.tolist())
        large_fill_pts_list.append(local_verts)
        if combined_colors is not None:
            combined_colors.extend([[0.0, 0.0, 0.0]] * len(local_verts))

        for tri in local_tris:
            combined_tris.append(
                [int(tri[0] + vert_offset), int(tri[1] + vert_offset), int(tri[2] + vert_offset)]
            )

        bridge_tris = _bridge_closed_loops(
            orig_verts,
            orig_loop,  # type: ignore[arg-type]
            local_verts,
            chosen_loop,
            vert_offset,
        )
        if not bridge_tris:
            actions.append({"hole_id": h.hole_id, "classification": h.classification, "method": method_name,
                            "status": "skipped", "reason": "stitching_failed", "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                            "discarded_fragments": discarded_here})
            continue
        rim_edge_set = {tuple(sorted((int(u), int(v)))) for u, v in orig_loop}
        bridge_incidence: dict[tuple[int, int], int] = {}
        for tri in bridge_tris:
            for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edge = tuple(sorted((int(u), int(v))))
                if edge[0] < vert_offset and edge[1] < vert_offset:
                    bridge_incidence[edge] = bridge_incidence.get(edge, 0) + 1
        if not all(bridge_incidence.get(edge, 0) >= 1 for edge in rim_edge_set):
            actions.append({"hole_id": h.hole_id, "classification": h.classification, "method": method_name,
                            "status": "skipped", "reason": "rim_edges_not_stitched", "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                            "discarded_fragments": discarded_here})
            continue
        combined_tris.extend(bridge_tris)
        filled_any = True

        actions.append(
            {
                "hole_id": h.hole_id,
                "classification": h.classification,
                "method": method_name,
                "status": "filled",
                "lidar_points_used": per_hole_lidar_counts[h.hole_id],
                "discarded_fragments": discarded_here,
            }
        )

    merged_mesh = o3d.geometry.TriangleMesh()
    merged_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(combined_verts, dtype=np.float64))
    merged_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(combined_tris, dtype=np.int32))
    if combined_colors is not None:
        merged_mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(combined_colors, dtype=np.float64))

    merged_mesh.remove_degenerate_triangles()
    merged_mesh.remove_duplicated_triangles()
    merged_mesh.remove_unreferenced_vertices()
    merged_mesh.compute_vertex_normals()

    large_fill_pts = (
        np.vstack(large_fill_pts_list) if large_fill_pts_list else None
    )

    return FillResult(
        mesh=merged_mesh,
        hole_actions=actions,
        methods_used=[method_name] if filled_any else [],
        warnings=warnings,
        discarded_fragments=total_discarded_fragments,
        large_fill_points=large_fill_pts,
    )


def mend_mesh_holes(
    mesh: o3d.geometry.TriangleMesh,
    detection: HoleDetectionResult,
    small_hole_backend: Literal["auto", "open3d", "pymeshlab"] = "auto",
    poisson_depth: int = 8,
    patch_gap_factor: float = 1.5,
    stitch_tol_factor: float = 3.5,
    fill_open_boundaries: bool = False,
    lidar_pcd: o3d.geometry.PointCloud | None = None,
    lidar_radius: float | None = None,
) -> FillResult:
    """Fill small and large holes on a mesh according to threshold classification."""
    if not detection.holes:
        return FillResult(mesh=o3d.geometry.TriangleMesh(mesh))

    small_holes = [h for h in detection.holes if h.classification == "small"]
    large_holes = [h for h in detection.holes if h.classification == "large"]

    all_actions: list[dict[str, object]] = []
    methods_used: list[str] = []
    warnings: list[str] = []
    discarded_fragments = 0
    small_fill_pts: np.ndarray | None = None
    large_fill_pts: np.ndarray | None = None

    current_mesh = o3d.geometry.TriangleMesh(mesh)

    if small_holes:
        orig_v_count = len(current_mesh.vertices)
        small_res = fill_small_holes(current_mesh, small_holes, backend=small_hole_backend)
        current_mesh = small_res.mesh
        all_actions.extend(small_res.hole_actions)
        for m in small_res.methods_used:
            _append_unique(methods_used, m)
        for w in small_res.warnings:
            _append_unique(warnings, w)
        if len(current_mesh.vertices) > orig_v_count:
            small_fill_pts = np.asarray(current_mesh.vertices, dtype=np.float64)[orig_v_count:].copy()

    if large_holes:
        large_res = fill_large_holes_poisson_merge(
            current_mesh,
            large_holes,
            mean_edge_length=detection.mean_edge_length,
            poisson_depth=poisson_depth,
            patch_gap_factor=patch_gap_factor,
            stitch_tol_factor=stitch_tol_factor,
            fill_open_boundaries=fill_open_boundaries,
            lidar_pcd=lidar_pcd,
            lidar_radius=lidar_radius,
        )
        current_mesh = large_res.mesh
        all_actions.extend(large_res.hole_actions)
        discarded_fragments = large_res.discarded_fragments
        large_fill_pts = large_res.large_fill_points
        for m in large_res.methods_used:
            _append_unique(methods_used, m)
        for w in large_res.warnings:
            _append_unique(warnings, w)

    return FillResult(
        mesh=current_mesh,
        hole_actions=all_actions,
        methods_used=methods_used,
        warnings=warnings,
        discarded_fragments=discarded_fragments,
        small_fill_points=small_fill_pts,
        large_fill_points=large_fill_pts,
    )
