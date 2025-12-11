# teaser_python_raycasting - Specification Document

## Overview

This example demonstrates point cloud generation via ray casting from a virtual pinhole camera positioned in front of a 3D mesh. It serves as a foundation for future TEASER++ point cloud registration demonstrations.

## Purpose

Generate synthetic point cloud data from a known mesh (Utah Teapot) by simulating depth sensor acquisition. The resulting point cloud can later be used for registration experiments.

---

## Architecture

### File Structure

```
teaser_python_raycasting/
├── main.py                      # Entry point - orchestration
├── config.py                    # Constants and settings
├── geometry_data.py             # Mesh loading utilities
├── render_option.json           # Open3D render settings
│
├── camera/
│   ├── __init__.py
│   └── pinhole.py               # PinholeCamera class
│
├── raycasting/
│   ├── __init__.py
│   └── raycaster.py             # MeshRaycaster class
│
├── model/
│   ├── __init__.py
│   ├── observable.py            # Observable base class
│   ├── scene_state.py           # SceneState model
│   └── accumulator_state.py     # AccumulatorState model
│
├── view/
│   ├── __init__.py
│   ├── base_view.py             # BaseView abstract class
│   ├── scene_view.py            # SceneView - main viewport
│   ├── camera_preview_view.py   # CameraPreviewView - camera POV
│   └── accumulator_view.py      # AccumulatorView - snapshots
│
├── controller/
│   ├── __init__.py
│   ├── app_controller.py        # AppController - main orchestrator
│   ├── input_handler.py         # InputHandler - key bindings
│   ├── commands/                # Command classes
│   └── sync/                    # Sync handlers
│
├── registration/
│   ├── __init__.py
│   ├── downsampling.py          # Downsampling utilities
│   └── teaser.py                # TEASER++ registration
│
└── visualization/
    ├── __init__.py
    ├── camera_geometry.py       # Camera frustum/marker creation
    └── accumulator_display.py   # Accumulator display helpers
```

### Module Dependencies

```
main.py
    ├── config (constants)
    ├── geometry_data (load_teapot, load_bunny)
    ├── camera.PinholeCamera
    ├── raycasting.MeshRaycaster
    ├── visualization.create_camera_geometries
    └── controller.AppController

camera/pinhole.py
    ├── config.DEFAULT_FOV_DEGREES
    └── open3d (camera parameters)

raycasting/raycaster.py
    ├── camera.PinholeCamera
    ├── config.DEBUG
    └── open3d (RaycastingScene)

model/scene_state.py
    └── model.Observable

model/accumulator_state.py
    ├── model.Observable
    ├── config (TEASER settings)
    └── registration (downsampling, teaser)

controller/app_controller.py
    ├── model (SceneState, AccumulatorState)
    ├── view (SceneView, CameraPreviewView, AccumulatorView)
    ├── config (viewport settings)
    └── raycasting.MeshRaycaster

visualization/camera_geometry.py
    ├── camera.PinholeCamera
    ├── config.CAMERA_COLOR
    └── open3d (geometry primitives)
```

---

## Module Specifications

### 1. config.py

**Purpose:** Centralized configuration constants.

#### Colors

| Constant | Value | Description |
|----------|-------|-------------|
| `POINT_CLOUD_COLOR` | `[0.04, 0.78, 0.85]` | Cyan - generated point cloud |
| `MESH_COLOR` | `[0.95, 0.45, 0.18]` | Orange - source mesh |
| `CAMERA_COLOR` | `[0.9, 0.2, 0.6]` | Magenta - camera visualization |
| `BACKGROUND_COLOR` | `[0.08, 0.08, 0.12]` | Dark gray background |

#### Raycasting Defaults

| Constant | Value | Description |
|----------|-------|-------------|
| `TARGET_NUM_POINTS` | `5000` | Target number of intersection points |
| `DEFAULT_FOV_DEGREES` | `60` | Camera field of view |
| `RAYCASTING_STRATEGY` | `"viewport"` | Strategy: "viewport" or "starburst" |
| `STARBURST_SEED` | `42` | RNG seed for starburst ray distribution |
| `RAYCASTING_CAMERA_POSITION` | `[0.5, -0.5, 0.1]` | Camera position |
| `RAYCASTING_CAMERA_TARGET` | `[0.0, 0.0, 0.0]` | Camera look-at target |

#### Visualization

| Constant | Value | Description |
|----------|-------|-------------|
| `MAIN_WINDOW_WIDTH` | `1280` | Main view window width |
| `MAIN_WINDOW_HEIGHT` | `960` | Main view window height |
| `CAMERA_VIEW_SCALE` | `8` | Scale factor for camera view window |
| `POINT_SIZE` | `8.0` | Point size in main view |
| `LINE_WIDTH` | `3.0` | Line width for frustums |

#### Debug

| Constant | Value | Description |
|----------|-------|-------------|
| `DEBUG` | `False` | Enable verbose debug output |

---

### 2. camera/pinhole.py

**Purpose:** Encapsulates pinhole camera model with convention handling.

#### Class: `PinholeCamera`

Handles the complexity of different coordinate conventions used by Open3D's raycasting (+Z = look) vs viewport (-Z = look, OpenGL convention).

**Constructor:**
```python
PinholeCamera(
    position,           # Camera position in world coordinates (3,)
    look_at,            # Point the camera is looking at (3,)
    resolution=(640, 480),  # (width, height) in pixels
    fov_degrees=60,     # Horizontal field of view
    up_hint=None        # Up direction hint (default: [0, 1, 0])
)
```

**Properties - Basic:**

| Property | Type | Description |
|----------|------|-------------|
| `position` | `ndarray[3]` | Camera position in world |
| `look_at` | `ndarray[3]` | Target point |
| `look_direction` | `ndarray[3]` | Unit look vector |
| `right` | `ndarray[3]` | Camera X axis in world |
| `up` | `ndarray[3]` | Camera Y axis in world |
| `width`, `height` | `int` | Image dimensions |
| `resolution` | `tuple` | (width, height) |
| `fov_degrees`, `fov_radians` | `float` | Field of view |

**Properties - Intrinsics:**

| Property | Type | Description |
|----------|------|-------------|
| `focal_length` | `float` | Focal length in pixels |
| `intrinsic_matrix` | `ndarray[3,3]` | Camera matrix K |
| `intrinsic` | `PinholeCameraIntrinsic` | Open3D intrinsic object |

**Properties - Extrinsics:**

| Property | Type | Description |
|----------|------|-------------|
| `extrinsic_for_raycasting` | `ndarray[4,4]` | World-to-camera (+Z = look) |
| `extrinsic_for_viewport` | `ndarray[4,4]` | World-to-camera (-Z = look) |

**Methods:**

| Method | Description |
|--------|-------------|
| `to_open3d_params(for_viewport=False)` | Create `PinholeCameraParameters` |
| `scaled(scale)` | Create camera with scaled resolution |
| `debug_info()` | Return detailed debug string |

---

### 3. raycasting/raycaster.py

**Purpose:** Casts rays from pinhole camera onto triangle mesh using selectable strategies.

#### Class: `MeshRaycaster`

Builds raycasting scene once and reuses for efficiency. Supports multiple raycasting strategies.

**Constructor:**
```python
MeshRaycaster(mesh: o3d.geometry.TriangleMesh)
```

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `mesh` | `TriangleMesh` | The mesh being raycasted |
| `mesh_center` | `ndarray[3]` | Bounding box center |
| `mesh_extent` | `ndarray[3]` | Bounding box extent |

**Methods:**

##### `cast_from_camera(camera, *, strategy=None, starburst_seed=None, return_ray_info=False)`

Cast rays and return hit data using the specified strategy.

- **Input:**
  - `camera`: `PinholeCamera` reference (used for transform in starburst mode)
  - `strategy`: `"viewport"` or `"starburst"` (None uses config default)
  - `starburst_seed`: Random seed for starburst (None uses `STARBURST_SEED` config)
  - `return_ray_info`: If True, also return ray origins/directions
- **Output:**
  - `hit_points`: `ndarray[N, 3]` - Intersection points
  - `hit_normals`: `ndarray[N, 3]` - Surface normals
  - (optional) `ray_origins`, `ray_directions`

**Raycasting Strategies:**

| Strategy | Description |
|----------|-------------|
| `"viewport"` | Traditional pinhole camera grid (original behavior) |
| `"starburst"` | Spherical rays from mesh center, uniformly distributed |

**Starburst Strategy Details:**
- Rays originate from the mesh bounding box center
- Rays are bidirectional (infinite lines through the origin)
- All mesh surfaces are double-sided
- Multiple intersections per ray are collected
- Uses uniform spherical sampling (inverse CDF method) to avoid pole concentration
- Seed can be varied per-call for different patterns (e.g., `STARBURST_SEED + snapshot_index`)
- Stops when `TARGET_NUM_POINTS` intersections are reached

##### `generate_point_cloud(camera, *, strategy=None, starburst_seed=None, voxel_size=0.001, verbose=True)`

Generate point cloud from camera raycasting.

- **Input:**
  - `camera`: `PinholeCamera`
  - `strategy`: `"viewport"` or `"starburst"` (None uses config default)
  - `starburst_seed`: Random seed for starburst (None uses `STARBURST_SEED` config)
  - `voxel_size`: Downsampling voxel size (None to skip)
  - `verbose`: Print progress
- **Output:**
  - `point_cloud`: Open3D PointCloud with normals

---

### 4. visualization/camera_geometry.py

**Purpose:** Create 3D visualization geometries for cameras.

#### Functions

##### `create_camera_frustum(camera, scale=0.03, color=None) -> LineSet`

Creates wireframe frustum visualization.

- **Geometry:** 9 vertices, 16 line segments
  - Apex at camera position
  - Near plane (4 corners at `scale` distance)
  - Far plane (4 corners at `scale * 3` distance)

##### `create_camera_marker(camera, scale=0.015, color=None) -> [TriangleMesh, LineSet]`

Creates sphere marker at position with direction line.

##### `create_camera_geometries(cameras, frustum_scale, marker_scale, color=None) -> List[Geometry3D]`

Batch creation for multiple cameras.

---

### 5. View Layer (view/)

**Purpose:** MVC View components for Open3D visualization.

#### Class: `BaseView`

Abstract base class providing common Open3D visualizer functionality.

#### Class: `SceneView` (extends BaseView)

Main viewport showing the scene from an external perspective.

- Displays mesh, point cloud, and camera visualization geometries
- Supports initial camera positioning

#### Class: `CameraPreviewView` (extends BaseView)

Shows the scene from the raycasting camera's perspective.

- Supports camera pose extraction for sync
- Scaled window size for better visibility

#### Class: `AccumulatorView` (extends BaseView)

Displays accumulated point cloud snapshots.

- Supports dynamic add/remove of clouds
- Zoom-to-fit functionality

---

### 6. geometry_data.py

**Purpose:** Mesh loading with auto-download and caching.

#### Configuration

| Constant | Value |
|----------|-------|
| `_DATA_DIR` | `../example_data/` (relative to script) |

#### Functions

##### `load_teapot(scale=None, center=True) -> TriangleMesh`

1. Check if `teapot.obj` exists in data directory
2. If missing, download from Stanford URL
3. Load mesh and compute normals
4. Normalize: center at origin, scale to target size
5. On failure, return torus fallback mesh

##### `load_bunny(scale=None, center=True) -> TriangleMesh`

Similar to teapot, for Stanford bunny mesh.

---

### 7. main.py

**Purpose:** Entry point orchestrating all modules.

#### Execution Flow

1. Load Utah Teapot mesh via `geometry_data.load_teapot()`
2. Create `MeshRaycaster` and get mesh bounds
3. Create `PinholeCamera` positioned on +X axis looking at mesh center
4. Generate point cloud via `raycaster.generate_point_cloud(camera)`
5. Create camera visualization geometries
6. Configure `MultiViewer` with three windows
7. Run visualization

---

### 8. render_option.json

Open3D legacy visualizer configuration.

**Key Settings:**

| Setting | Value | Purpose |
|---------|-------|---------|
| `background_color` | `[0.08, 0.08, 0.12]` | Dark blue-gray background |
| `point_size` | `8` | Large points for visibility |
| `line_width` | `3` | Thick lines for camera frustums |
| `light_on` | `true` | Enable scene lighting |

---

## User Interaction

### Keyboard Controls (All Views)

| Key | Action |
|-----|--------|
| `M` | Toggle mesh visibility |
| `C` | Toggle camera visibility |
| `V` | Toggle point cloud visibility |
| `F` | Forward to next model (carousel) |
| `SPACE` | Take snapshot at 4x resolution |
| `DEL` | Delete last snapshot |
| `X` | Toggle full/downsampled display |
| `G` | Global registration (TEASER++) |
| `Z` | Zoom to fit (accumulator view) |
| `Q` | Quit |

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
  Mesh vertices: 3241
  Mesh triangles: 6320

[2/4] Setting up camera...
  Resolution: 71x71
  Distance from center: 0.654

[3/4] Generating point cloud via ray casting...

Generating point cloud...
  Resolution: 71x71 (5041 rays)
  Hits: 49
  Points after deduplication: 49

[4/4] Preparing visualization...
  Point cloud points: 49

============================================================
  VISUALIZATION
============================================================
  Two windows are open:
    1. Camera View - what the raycasting camera sees
    2. Main View - external view of the scene
------------------------------------------------------------
  Main View Controls:
    [C] Toggle C visibility
    [M] Toggle M visibility
------------------------------------------------------------
  Close either window to exit
============================================================
```

### Visual Output

- **Main View:** External perspective showing:
  - Cyan point cloud on teapot surface
  - Orange teapot mesh (toggleable with M)
  - Magenta camera frustum and marker (toggleable with C)

- **Camera View:** What the raycasting camera sees:
  - Teapot and point cloud from camera's perspective
  - Scaled up from raycasting resolution for visibility

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `open3d` | ≥0.11.0 | 3D visualization, ray casting |
| `numpy` | Any | Numerical operations |
| `scipy` | Any | KD-tree for feature matching |
| `teaserpp_python` | Any | TEASER++ registration solver |

---

## TEASER++ Registration

### Overview

The application supports TEASER++ point cloud registration on accumulated snapshots. Press `G` in any view to register all accumulated point cloud snapshots.

### Registration Workflow

1. **Capture snapshots**: Move the camera view and press `SPACE` to capture high-resolution point cloud snapshots from different viewpoints
2. **Accumulate snapshots**: Each snapshot is added to the "Accumulated Snapshots" window with a unique color
3. **Register**: Press `G` to perform TEASER++ registration, aligning all snapshots to the first one

### Registration Algorithm

1. **FPFH Feature Extraction**: Fast Point Feature Histograms (FPFH) are computed for each point cloud after voxel downsampling
2. **Correspondence Matching**: Mutual nearest neighbors in FPFH feature space establish putative correspondences
3. **TEASER++ Solving**: The robust TEASER++ solver estimates the rigid transformation (rotation + translation) while rejecting outlier correspondences
4. **Transformation**: Each subsequent cloud is transformed to align with the reference (first) cloud

### Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Voxel size | 0.01 | Downsampling size for FPFH computation |
| Noise bound | voxel_size | Expected correspondence noise bound |
| Scaling | Disabled | Only rigid transformation estimated |
| Algorithm | GNC-TLS | Graduated Non-Convexity with Truncated Least Squares |

---

## Known Limitations

1. **WSL/Wayland:** Dual window visualization may have issues
2. **Single camera:** Current implementation uses one camera; limited surface coverage
3. **Voxel downsampling:** Fixed 0.001 voxel size may need adjustment for different mesh scales
4. **Registration minimum:** At least 2 snapshots required for TEASER++ registration

---

## TEASER++ Integration

This example now integrates with TEASER++ registration:

1. ✅ Generate point clouds from different camera positions (use `SPACE` to capture)
2. ✅ Point clouds are centered and aligned to camera direction for canonical patches
3. ✅ Use TEASER++ to estimate transformation between clouds (press `R`)
4. ✅ Visualize registration result in the Accumulated Snapshots window

### Potential Enhancements

- Add noise/outliers simulation for robustness testing
- Display ground truth vs estimated transformation comparison
- ICP refinement after TEASER++ coarse registration
