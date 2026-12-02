# MeshMender3D

A Python post-processing tool for detecting and repairing holes in 3D meshes and point clouds. Designed as a companion step after **FrameForge3D** (COLMAP + OpenMVS reconstruction), `MeshMender3D` inspects boundary edge loops, chooses between local hole filling and Poisson surface reconstruction + merge based on hole size, restores vertex colors (or optionally re-runs OpenMVS `TextureMesh`), and exports a structured JSON report.

## Features

- **Input formats**:
  - Primary: `.ply` triangle meshes and `.ply` point clouds (for example, `scene_dense_mesh_refine.ply` exported from OpenMVS/FrameForge3D).
  - Read-only fallback: `.obj` triangle meshes (output is always written as `.ply`).
- **Boundary & hole loop detection**:
  - Finds boundary half-edges (edges belonging to a single triangle), groups them into connected loops, and measures vertex count, perimeter, centroid, and estimated area.
- **Threshold-based automatic hole repair**:
  - **Small holes** (`perimeter <= small_hole_factor * mean_edge_length`): closed locally via Open3D/NumPy boundary-loop triangulation, or via **PyMeshLab** (`meshing_close_holes`) when installed.
  - **Large holes** (`perimeter > small_hole_factor * mean_edge_length`): reconstructed using Open3D **Poisson surface reconstruction** and merged/stitched back onto the original mesh so intact geometry is preserved.
  - **Point clouds**: reconstructed into a triangle mesh via Poisson surface reconstruction with outlier/low-density trimming.
- **Color restoration**:
  - **Vertex color interpolation (enabled by default)**: preserves original vertex colors and interpolates RGB values onto newly generated vertices using KD-Tree inverse-distance weighting.
  - **OpenMVS `TextureMesh` re-texturing (optional, `--retexture`)**: invokes `TextureMesh(.exe)` when both `--mvs-path` and `--texturemesh-exe` (or `TextureMesh` on `PATH`) are available. If missing, the step is skipped with a warning instead of failing.
- **Structured JSON report**:
  - Records before/after vertex, triangle, and boundary-edge counts, per-hole metrics and classification, methods used, and warnings.
- **Cross-platform paths**:
  - Built with `pathlib.Path` and `argparse` with zero hardcoded paths (runs on Windows and Linux).

## Project Structure

```text
MeshPatch3D/
├── mesh_mender/
│   ├── __init__.py
│   ├── color.py       # KD-Tree vertex color interpolation & optional TextureMesh call
│   ├── detect.py      # Boundary edge extraction, loop grouping, size estimation
│   ├── fill.py        # Small-hole filling & Poisson reconstruction + mesh merge
│   ├── io_utils.py    # .ply/.obj loading, .ply/JSON saving, TextureMesh lookup
│   └── pipeline.py    # End-to-end orchestration and report generation
├── tests/
│   └── test_mesh_mender.py
├── cli.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Optional dependencies

- **PyMeshLab** (for advanced small-hole closing on complex/non-manifold loops):
  ```bash
  pip install pymeshlab
  ```
- **OpenMVS `TextureMesh`** (only required when using `--retexture`):
  Provide the executable or its folder via `--texturemesh-exe`, or place it on your `PATH`.

## Usage

### Basic mesh mending (`.ply`)

```bash
python cli.py path/to/scene_dense_mesh_refine.ply -o output/mended.ply -r output/report.json
```

### Adjust hole-size threshold (`--small-hole-factor`)

The threshold is defined as `small_hole_factor * mean_edge_length` (default `30.0`):

- Lower values (e.g. `--small-hole-factor 10`) route more holes to Poisson reconstruction + merge.
- Higher values (e.g. `--small-hole-factor 60`) route more holes to local hole filling.

```bash
python cli.py input_mesh.ply --small-hole-factor 15 --poisson-depth 9
```

### Point cloud reconstruction

```bash
python cli.py dense_points.ply -o reconstructed.ply --poisson-depth 8
```

### Inspect holes without modifying the mesh (`--detect-only`)

```bash
python cli.py input_mesh.ply --detect-only -r holes_report.json
```

### CLI Options Reference

| Argument | Default | Description |
| --- | --- | --- |
| `input` | required | Input `.ply` mesh/point cloud (or read-only `.obj` mesh) |
| `-o, --output` | `<input_stem>_mended.ply` | Output `.ply` mesh path |
| `-r, --report` | `<output_stem>_report.json` | Output JSON report path |
| `--small-hole-factor` | `30.0` | Perimeter threshold multiplier relative to mean edge length |
| `--small-hole-backend` | `auto` | Small-hole filler backend (`auto`, `open3d`, `pymeshlab`) |
| `--poisson-depth` | `8` | Octree depth for Open3D Poisson reconstruction |
| `--density-trim-quantile` | `0.02` | Low-density trim quantile for point-cloud Poisson output |
| `--no-color-interpolation` | `False` | Disable KD-Tree vertex color interpolation |
| `--color-neighbors` | `4` | Nearest neighbors used for vertex color interpolation |
| `--retexture` | `False` | Run OpenMVS `TextureMesh` on the mended mesh |
| `--mvs-path` | `None` | `.mvs` scene file passed to `TextureMesh` |
| `--texturemesh-exe` | `None` | Path to `TextureMesh(.exe)` or its containing directory |
| `--texture-resolution-level` | `1` | Resolution level passed to `TextureMesh` |
| `--detect-only` | `False` | Only detect holes and save the JSON report |
| `--lidar-pcd` | `None` | Reference LiDAR point cloud (`.pcd`/`.ply`) for large-hole Poisson guidance |
| `--color-pcd` | `None` | Reference color point cloud (`.pcd`/`.ply`) for k-NN RGB restoration |
| `--markers-json` | `None` | Tracked markers JSON file recorded in report metadata |
| `--align-transform` | `None` | JSON file containing a 4x4 matrix applied to reference PCDs |
| `--lidar-radius` | `None` | Fixed ROI radius for extracting LiDAR points around each large hole |
| `--fill-open-boundaries` | `False` | Also apply Poisson merge to non-closed open-boundary loops |
| `--patch-gap-factor` | `1.5` | Min distance from original surface (in mean edge lengths) for all 3 patch triangle vertices |
| `--debug-holes` | `None` | Optional output `.ply` colored by fill type and remaining boundaries |

## Connecting with FrameForge3D

`FrameForge3D` (`init_3d_reconstruction.py`) runs COLMAP followed by OpenMVS (`DensifyPointCloud`, `ReconstructMesh`, `RefineMesh`, `TextureMesh`) inside its working directory (such as `test/`), generating:

- `scene_dense_mesh_refine.mvs`
- `scene_dense_mesh_refine_texture.mvs`
- `scene_dense_mesh_refine_texture.obj` / `scene_dense_mesh_refine_texture.png`

To mend a FrameForge3D reconstruction:

1. **Recommended (`.ply` export from OpenMVS)**:
   If your OpenMVS step exports `.ply` (for example, using `--export-type all` or `--export-type ply` on `RefineMesh` / `TextureMesh` to produce `scene_dense_mesh_refine.ply`), run:

   ```powershell
   python cli.py C:\path\to\FrameForge3D\test\scene_dense_mesh_refine.ply `
     -o C:\path\to\FrameForge3D\test\scene_dense_mesh_mended.ply `
     -r C:\path\to\FrameForge3D\test\mender_report.json
   ```

2. **Re-texturing the mended mesh with OpenMVS `TextureMesh` (Windows example)**:

   ```powershell
   python cli.py C:\path\to\FrameForge3D\test\scene_dense_mesh_refine.ply `
     -o C:\path\to\FrameForge3D\test\scene_dense_mesh_mended.ply `
     --retexture `
     --mvs-path C:\path\to\FrameForge3D\test\scene_dense_mesh_refine.mvs `
     --texturemesh-exe C:\path\to\FrameForge3D\vcpkg\installed\x64-windows\tools\openmvs\TextureMesh.exe
   ```

3. **Using FrameForge3D's `.obj` output directly**:
   You can also pass `scene_dense_mesh_refine_texture.obj` directly as a read-only input mesh; `MeshMender3D` will output the repaired geometry as `.ply`.

## Running Tests

```bash
pytest -v
```
