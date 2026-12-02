"""Boundary edge and hole loop detection for triangle meshes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import open3d as o3d


@dataclass
class HoleInfo:
    """Metrics and classification for a single detected boundary hole loop."""

    hole_id: int
    vertex_indices: list[int]
    edge_count: int
    perimeter: float
    estimated_area: float
    centroid: list[float]
    is_closed_loop: bool
    classification: Literal["small", "large"]

    def to_dict(self) -> dict[str, Any]:
        """Serialize hole metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class HoleDetectionResult:
    """Summary of boundary edge analysis and detected hole loops."""

    vertex_count: int
    triangle_count: int
    mean_edge_length: float
    boundary_edge_count: int
    small_hole_factor: float
    small_hole_threshold_perimeter: float
    holes: list[HoleInfo]

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection summary and holes to a JSON-compatible dictionary."""
        return {
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "mean_edge_length": round(self.mean_edge_length, 6),
            "boundary_edge_count": self.boundary_edge_count,
            "small_hole_factor": self.small_hole_factor,
            "small_hole_threshold_perimeter": round(self.small_hole_threshold_perimeter, 6),
            "hole_count": len(self.holes),
            "small_hole_count": sum(1 for h in self.holes if h.classification == "small"),
            "large_hole_count": sum(1 for h in self.holes if h.classification == "large"),
            "holes": [h.to_dict() for h in self.holes],
        }


def extract_boundary_edges(
    mesh: o3d.geometry.TriangleMesh,
) -> tuple[np.ndarray, float]:
    """Return directed boundary half-edges (u, v) and mesh mean edge length.

    Each returned row (u, v) belongs to exactly one triangle in the order u -> v
    along that triangle's winding.
    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if len(vertices) == 0 or len(triangles) == 0:
        return np.empty((0, 2), dtype=np.int64), 0.0

    # Directed half-edges from each triangle (3 per triangle)
    directed = np.vstack(
        [
            triangles[:, [0, 1]],
            triangles[:, [1, 2]],
            triangles[:, [2, 0]],
        ]
    )
    undirected = np.sort(directed, axis=1)

    unique_edges, inverse_idx, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    edge_vectors = vertices[unique_edges[:, 1]] - vertices[unique_edges[:, 0]]
    mean_edge_length = float(np.linalg.norm(edge_vectors, axis=1).mean()) if len(unique_edges) > 0 else 0.0

    boundary_edge_mask = counts[inverse_idx] == 1
    boundary_half_edges = directed[boundary_edge_mask]
    return boundary_half_edges, mean_edge_length


def trace_boundary_loops(
    boundary_half_edges: np.ndarray,
) -> list[tuple[list[tuple[int, int]], bool]]:
    """Group boundary half-edges into connected ordered loops/components."""
    if len(boundary_half_edges) == 0:
        return []

    adj_undirected: dict[int, list[int]] = defaultdict(list)
    directed_edges: list[tuple[int, int]] = []
    outgoing_map: dict[int, list[int]] = defaultdict(list)

    for idx, (u_np, v_np) in enumerate(boundary_half_edges):
        u = int(u_np)
        v = int(v_np)
        directed_edges.append((u, v))
        outgoing_map[u].append(idx)
        adj_undirected[u].append(v)
        adj_undirected[v].append(u)

    # First extract clean directed cycles when vertices are manifold (1-in, 1-out)
    used_edge = [False] * len(directed_edges)
    components: list[tuple[list[tuple[int, int]], bool]] = []

    for start_edge_idx, (start_u, _) in enumerate(directed_edges):
        if used_edge[start_edge_idx]:
            continue

        # Check if this whole connected component can be traced cleanly as a directed cycle
        # or general connected edge group.
        comp_edges: list[tuple[int, int]] = []
        curr_edge_idx: int | None = start_edge_idx
        while curr_edge_idx is not None and not used_edge[curr_edge_idx]:
            used_edge[curr_edge_idx] = True
            u, v = directed_edges[curr_edge_idx]
            comp_edges.append((u, v))

            next_candidates = [ei for ei in outgoing_map.get(v, []) if not used_edge[ei]]
            # Prefer continuing cleanly only if unique outgoing edge
            curr_edge_idx = next_candidates[0] if len(next_candidates) == 1 else None

        is_closed = len(comp_edges) >= 3 and comp_edges[0][0] == comp_edges[-1][1]

        # If trace stopped at a branch/pinch vertex or open boundary, absorb remaining
        # connected boundary edges into the same component so no edge is orphaned.
        if not is_closed:
            queue = [v for edge in comp_edges for v in edge]
            visited_verts = set(queue)
            edge_by_vert: dict[int, list[int]] = defaultdict(list)
            for ei, (eu, ev) in enumerate(directed_edges):
                if not used_edge[ei]:
                    edge_by_vert[eu].append(ei)
                    edge_by_vert[ev].append(ei)

            while queue:
                vert = queue.pop()
                for ei in edge_by_vert.get(vert, []):
                    if used_edge[ei]:
                        continue
                    used_edge[ei] = True
                    eu, ev = directed_edges[ei]
                    comp_edges.append((eu, ev))
                    if eu not in visited_verts:
                        visited_verts.add(eu)
                        queue.append(eu)
                    if ev not in visited_verts:
                        visited_verts.add(ev)
                        queue.append(ev)

        components.append((comp_edges, is_closed))

    return components


def _compute_loop_metrics(
    vertices: np.ndarray,
    edges: list[tuple[int, int]],
    is_closed: bool,
) -> tuple[list[int], float, float, list[float]]:
    """Compute ordered vertices, perimeter, centroid, and centroid-fan area estimate."""
    if is_closed:
        ordered_verts = [u for u, _ in edges]
    else:
        seen: set[int] = set()
        ordered_verts = []
        for u, v in edges:
            if u not in seen:
                seen.add(u)
                ordered_verts.append(u)
            if v not in seen:
                seen.add(v)
                ordered_verts.append(v)

    coords = vertices[ordered_verts]
    centroid = coords.mean(axis=0)

    edge_arr = np.asarray(edges, dtype=np.int64)
    p0 = vertices[edge_arr[:, 0]]
    p1 = vertices[edge_arr[:, 1]]
    perimeter = float(np.linalg.norm(p1 - p0, axis=1).sum())

    # Fan-triangle area estimate relative to the loop centroid
    cross = np.cross(p0 - centroid, p1 - centroid)
    estimated_area = float(0.5 * np.linalg.norm(cross, axis=1).sum())

    return ordered_verts, perimeter, estimated_area, [float(x) for x in centroid]


def detect_holes(
    mesh: o3d.geometry.TriangleMesh,
    small_hole_factor: float = 30.0,
) -> HoleDetectionResult:
    """Detect boundary edge loops and classify them into small vs large holes.

    A hole is classified as 'small' when:
        perimeter <= small_hole_factor * mean_edge_length
    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    boundary_half_edges, mean_edge_length = extract_boundary_edges(mesh)
    threshold_perimeter = small_hole_factor * mean_edge_length
    raw_components = trace_boundary_loops(boundary_half_edges)

    raw_metrics: list[tuple[list[int], int, float, float, list[float], bool]] = []
    for comp_edges, is_closed in raw_components:
        ordered_verts, perimeter, area, centroid = _compute_loop_metrics(
            vertices, comp_edges, is_closed
        )
        raw_metrics.append(
            (ordered_verts, len(comp_edges), perimeter, area, centroid, is_closed)
        )

    # Sort descending by perimeter so largest holes appear first deterministically
    raw_metrics.sort(key=lambda item: item[2], reverse=True)

    holes: list[HoleInfo] = []
    for idx, (ordered_verts, edge_count, perimeter, area, centroid, is_closed) in enumerate(
        raw_metrics, start=1
    ):
        classification: Literal["small", "large"] = (
            "small"
            if (mean_edge_length > 0.0 and perimeter <= threshold_perimeter)
            else "large"
        )
        holes.append(
            HoleInfo(
                hole_id=idx,
                vertex_indices=ordered_verts,
                edge_count=edge_count,
                perimeter=round(perimeter, 6),
                estimated_area=round(area, 6),
                centroid=[round(c, 6) for c in centroid],
                is_closed_loop=is_closed,
                classification=classification,
            )
        )

    return HoleDetectionResult(
        vertex_count=len(vertices),
        triangle_count=len(triangles),
        mean_edge_length=mean_edge_length,
        boundary_edge_count=len(boundary_half_edges),
        small_hole_factor=small_hole_factor,
        small_hole_threshold_perimeter=threshold_perimeter,
        holes=holes,
    )
