# teaser_python_raycasting - Specification Document

## Overview

This example demonstrates point cloud generation via ray casting from virtual cameras positioned around a 3D mesh. It serves as a foundation for future TEASER++ point cloud registration demonstrations.

## Purpose

Generate synthetic point cloud data from a known mesh (Utah Teapot) by simulating depth sensor acquisition from multiple viewpoints. The resulting point cloud can later be used for registration experiments.

---

## Architecture

### File Structure

```
teaser_python_raycasting/
├── teaser_python_raycasting.py   # Main entry point
├── viewer.py                      # 3D visualization module
├── geometry_data.py               # Mesh loading utilities
└── render_option.json             # Open3D render settings
```

### Module Dependencies

```
teaser_python_raycasting.py
    ├── viewer.Viewer
    └── geometry_data.load_teapot

viewer.py
    └── open3d (visualization)

geometry_data.py
    └── open3d (I/O, geometry)
```

---

## Module Specifications

### 1. teaser_python_raycasting.py

**Purpose:** Main script that orchestrates mesh loading, ray casting, and visualization.

#### Configuration Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `POINT_CLOUD_COLOR` | `[0.04, 0.78, 0.85]` | Cyan - generated point cloud |
| `MESH_COLOR` | `[0.95, 0.45, 0.18]` | Orange - source mesh |
| `CAMERA_COLOR` | `[0.9, 0.2, 0.6]` | Magenta - camera frustums |
| `NUM_RAYS` | `5000` | Total rays cast across all cameras |
| `CAMERA_DISTANCE` | `0.5` | Base distance from object center |
| `CAMERA_POSITIONS_COUNT` | `6` | Number of virtual cameras |

#### Functions

##### `generate_camera_positions(center, distance, count) -> (positions, directions)`

Generates camera positions distributed uniformly around an object using **Fibonacci sphere sampling**.

- **Input:**
  - `center`: 3D point (object center)
  - `distance`: Radius from center
  - `count`: Number of cameras
- **Output:**
  - `positions`: `ndarray[count, 3]` - camera world positions
  - `directions`: `ndarray[count, 3]` - normalized look directions (toward center)

##### `cast_rays_at_mesh(mesh, camera_pos, look_dir, num_rays, fov_degrees=60) -> (hit_points, hit_normals)`

Casts random rays from a virtual pinhole camera and returns intersection points.

- **Input:**
  - `mesh`: Open3D TriangleMesh
  - `camera_pos`: 3D camera position
  - `look_dir`: Normalized view direction
  - `num_rays`: Number of rays to cast
  - `fov_degrees`: Field of view cone angle
- **Output:**
  - `hit_points`: `ndarray[N, 3]` - 3D intersection points
  - `hit_normals`: `ndarray[N, 3]` - Surface normals at hits
- **Algorithm:**
  1. Build orthonormal camera basis (right, up, forward)
  2. Generate random ray directions within FOV cone
  3. Use Open3D's `RaycastingScene.cast_rays()`
  4. Filter valid hits (finite t_hit values)
  5. Compute hit positions: `origin + direction * t`

##### `generate_point_cloud_from_mesh(mesh, num_total_rays, num_cameras, camera_distance) -> (point_cloud, positions, directions)`

High-level function combining camera generation and ray casting.

- **Process:**
  1. Compute mesh bounding box and center
  2. Adjust camera distance based on mesh extent
  3. Generate camera positions (Fibonacci sphere)
  4. Cast `num_total_rays / num_cameras` rays per camera
  5. Combine all hit points into single point cloud
  6. Apply voxel downsampling (0.001 voxel size) for deduplication
- **Output:**
  - `point_cloud`: Open3D PointCloud with points and normals
  - `positions`: Camera position array
  - `directions`: Camera direction array

##### `create_camera_frustum(position, direction, scale, fov_degrees) -> LineSet`

Creates a wireframe frustum visualization for a camera.

- **Geometry:** 9 vertices, 16 line segments
  - Apex at camera position
  - Near plane (4 corners)
  - Far plane (4 corners)

##### `create_camera_marker(position, direction, scale) -> [TriangleMesh, LineSet]`

Creates a sphere marker and direction indicator line.

##### `main()`

Execution flow:
1. Load Utah Teapot mesh
2. Generate point cloud via ray casting
3. Create camera visualizations (frustums + markers)
4. Configure Viewer with geometries and toggle groups
5. Launch interactive visualization

---

### 2. viewer.py

**Purpose:** Abstraction layer for Open3D visualization with dual-backend support.

#### Environment Variables

| Variable | Effect |
|----------|--------|
| `OPEN3D_CPU_RENDERING=1` | Force CPU rendering |
| `OPEN3D_FORCE_LEGACY=1` | Force legacy OpenGL visualizer |
| `WAYLAND_DISPLAY` | Auto-detected; influences backend choice |

#### Classes

##### `SceneObject` (dataclass)

```python
@dataclass
class SceneObject:
    name: str                           # Unique identifier
    geometry: o3d.geometry.Geometry3D   # Point cloud, mesh, or line set
    color: Optional[List[float]]        # RGB [0-1]
    group: Optional[str]                # Toggle group name
    visible: bool = True                # Initial visibility
```

##### `RenderSettings` (dataclass)

```python
@dataclass
class RenderSettings:
    background_color: List[float]  # Default: [0.08, 0.08, 0.12]
    point_size: float              # Default: 8.0
    line_width: float              # Default: 3.0
```

- **`from_json(path)`**: Load from JSON file
- **`to_dict()`**: Serialize to dictionary

##### `Viewer`

Main visualization class with method chaining API.

**Constructor:**
```python
Viewer(
    title: str = "3D Viewer",
    width: int = 1280,
    height: int = 960,
    render_settings: Optional[RenderSettings] = None,
    render_option_path: Optional[str] = None,
)
```

**Methods:**

| Method | Description |
|--------|-------------|
| `add(name, geometry, color, group, visible)` | Add single geometry |
| `add_many(geometries, prefix, color, group, visible)` | Add multiple geometries |
| `add_toggle(key, group)` | Register keyboard toggle |
| `show()` | Display window (blocking) |

**Backend Selection Logic:**
```
if modern_visualizer_available() and not FORCE_LEGACY:
    try modern (O3DVisualizer with Filament)
    on failure → fallback to legacy
else:
    try legacy (VisualizerWithKeyCallback)
    on failure → try modern as last resort
```

**Modern Visualizer Features:**
- Filament-based rendering
- Built-in settings panel (`show_settings = True`)
- Material support (shaders, point size, line width)

**Legacy Visualizer Features:**
- OpenGL-based rendering
- Keyboard callbacks for toggles
- JSON-based render options

---

### 3. geometry_data.py

**Purpose:** Mesh loading with auto-download and caching.

#### Configuration

| Constant | Value |
|----------|-------|
| `_DATA_DIR` | `../example_data/` (relative to script) |

#### Mesh Sources

| Mesh | URL | Filename | Default Scale |
|------|-----|----------|---------------|
| Teapot | Stanford CS148 | `teapot.obj` | 0.15 |
| Bunny | (local only) | `bun_zipper_res3.ply` | 0.15 |

#### Functions

##### `load_teapot(scale=None, center=True) -> TriangleMesh`

1. Check if `teapot.obj` exists in data directory
2. If missing, download from Stanford URL
3. Load mesh and compute normals
4. Normalize: center at origin, scale to target size
5. On failure, return torus fallback mesh

##### `load_bunny(scale=None, center=True) -> TriangleMesh`

1. Search data directory and test data paths
2. Support `.ply` and `.pcd` formats
3. For `.pcd`: convert via ball-pivoting reconstruction
4. On failure, return torus fallback mesh

##### `_normalize_mesh(mesh, target_scale)`

- Translate center to origin
- Scale uniformly so max extent equals `target_scale`

---

### 4. render_option.json

Open3D legacy visualizer configuration.

**Key Settings:**

| Setting | Value | Purpose |
|---------|-------|---------|
| `background_color` | `[0.08, 0.08, 0.12]` | Dark blue-gray background |
| `point_size` | `8` | Large points for visibility |
| `line_width` | `3` | Thick lines for camera frustums |
| `light_on` | `true` | Enable scene lighting |
| `mesh_shade_option` | `0` | Smooth shading |

---

## User Interaction

### Keyboard Controls (Legacy Mode)

| Key | Action |
|-----|--------|
| `M` | Toggle mesh visibility |
| `C` | Toggle camera visibility |
| `Q` / `ESC` | Quit |

### Mouse Controls

| Action | Effect |
|--------|--------|
| Left drag | Rotate view |
| Scroll | Zoom |
| Middle drag / Shift+Left drag | Pan |

---

## Output

### Console Output

```
============================================================
  TEAPOT RAY CASTING - Point Cloud Generation
============================================================

[1/4] Loading Utah Teapot mesh...
  Mesh vertices: 3644
  Mesh triangles: 6320

[2/4] Generating point cloud via ray casting...
Generating point cloud from 6 camera positions...
Rays per camera: 833
  Camera 1: 523 hits
  Camera 2: 498 hits
  ...
Total points generated: 3012
Points after deduplication: 607

[3/4] Creating camera visualizations...

[4/4] Preparing visualization...
  Point cloud points: 607

==================================================
  KEYBOARD CONTROLS
==================================================
  [M] Toggle mesh visibility
  [C] Toggle cameras visibility
  [Q] or [ESC] Quit
==================================================

============================================================
  VISUALIZATION
============================================================
  Use mouse to orbit, zoom, and pan
============================================================
```

### Visual Output

- **Point Cloud:** Cyan points on teapot surface
- **Mesh:** Orange semi-transparent teapot (toggleable)
- **Cameras:** Magenta frustums with sphere markers (toggleable)

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `open3d` | ≥0.11.0 | 3D visualization, ray casting |
| `numpy` | Any | Numerical operations |

---

## Known Limitations

1. **WSL/Wayland:** Modern visualizer may fail; auto-fallback to legacy
2. **`o3d.visualization.rendering`:** Not available in all Open3D builds
3. **Ray casting coverage:** Depends on camera count and FOV; some surface areas may be under-sampled
4. **Voxel downsampling:** Fixed 0.001 voxel size may be too aggressive/conservative for different mesh scales

---

## Future Integration

This example is designed to integrate with TEASER++ registration:

1. Generate two point clouds from different camera configurations
2. Add noise/outliers to simulate real sensor data
3. Use TEASER++ to estimate transformation between clouds
4. Visualize registration result with ground truth comparison


