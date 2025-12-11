"""
Point Cloud Generation via Ray Casting

This example demonstrates:
1. Loading 3D meshes (teapot, bunny) with carousel switching
2. Generating a point cloud by casting rays from a virtual camera
3. Visualizing the result with dual windows (external view + camera view)
4. Toggle visibility of source mesh and virtual camera (press 'M' for mesh, 'C' for camera, 'V' for points)
5. Switch between models with 'F' (forward to next model)
6. Take snapshots with SPACE and run TEASER++ registration with 'G'

Key bindings avoid conflicts with Open3D defaults (R=reset view, N=normals, P=screenshot).
"""

import numpy as np

from config import (
    POINT_CLOUD_COLOR, MESH_COLOR,
    DEFAULT_NUM_RAYS,
    RAYCASTING_CAMERA_POSITION, RAYCASTING_CAMERA_TARGET, RAYCASTING_CAMERA_UP,
    VIEWPORT_CAMERA_POSITION, VIEWPORT_CAMERA_TARGET, VIEWPORT_CAMERA_UP
)
from geometry_data import load_teapot, load_bunny
from camera import PinholeCamera
from raycasting import MeshRaycaster
from visualization import create_camera_geometries, MultiViewer


def main():
    print("=" * 60)
    print("  RAY CASTING - Point Cloud Generation")
    print("=" * 60)
    
    # -------------------------------------------------------------------------
    # 1. Load meshes (carousel of models)
    # -------------------------------------------------------------------------
    print("\n[1/4] Loading meshes...")
    
    # Define available models as (name, loader_function) pairs
    model_loaders = [
        ("Utah Teapot", load_teapot),
        ("Stanford Bunny", load_bunny),
    ]
    
    # Load all models
    models = []
    for name, loader in model_loaders:
        print(f"  Loading {name}...")
        mesh = loader()
        mesh.paint_uniform_color(MESH_COLOR)
        models.append((name, mesh))
        print(f"    Vertices: {len(mesh.vertices)}, Triangles: {len(mesh.triangles)}")
    
    print(f"  Loaded {len(models)} models (press 'F' to cycle)")
    
    # Start with the first model
    current_name, current_mesh = models[0]
    print(f"  Current model: {current_name}")
    
    # -------------------------------------------------------------------------
    # 2. Create camera and raycaster
    # -------------------------------------------------------------------------
    print("\n[2/4] Setting up camera...")
    
    raycaster = MeshRaycaster(current_mesh)
    resolution = int(np.ceil(np.sqrt(DEFAULT_NUM_RAYS)))
    
    # Create raycasting camera from config
    camera = PinholeCamera(
        position=RAYCASTING_CAMERA_POSITION,
        look_at=RAYCASTING_CAMERA_TARGET,
        resolution=(resolution, resolution),
        up_hint=RAYCASTING_CAMERA_UP
    )
    
    print(f"  Position: {RAYCASTING_CAMERA_POSITION}")
    print(f"  Target: {RAYCASTING_CAMERA_TARGET}")
    print(f"  Resolution: {resolution}x{resolution}")
    
    # -------------------------------------------------------------------------
    # 3. Generate point cloud
    # -------------------------------------------------------------------------
    print("\n[3/4] Generating point cloud via ray casting...")
    point_cloud = raycaster.generate_point_cloud(camera)
    point_cloud.paint_uniform_color(POINT_CLOUD_COLOR)
    
    # -------------------------------------------------------------------------
    # 4. Visualize
    # -------------------------------------------------------------------------
    print("\n[4/4] Preparing visualization...")
    print(f"  Point cloud points: {len(point_cloud.points)}")
    
    # Create camera visualization geometries
    camera_geoms = create_camera_geometries([camera], frustum_scale=0.02, marker_scale=0.015)
    
    # Set up dual viewer
    viewer = MultiViewer()
    
    # Main view: all geometries with toggles (start with current mesh only)
    all_geometries = [point_cloud, current_mesh] + camera_geoms
    viewer.set_main_view(
        geometries=all_geometries,
        toggles={
            'M': [current_mesh],
            'C': camera_geoms,
            'V': [point_cloud]  # V for Visibility (avoids conflict with Open3D's P=screenshot)
        },
        title="Ray Casting - Main View",
        camera_position=VIEWPORT_CAMERA_POSITION,
        look_at=VIEWPORT_CAMERA_TARGET,
        up_hint=VIEWPORT_CAMERA_UP
    )
    
    # Register camera geometries for syncing with camera view
    viewer.set_camera_geometries(camera_geoms, frustum_scale=0.02, marker_scale=0.015)
    
    # Register raycaster for live point cloud updates
    viewer.set_raycaster(raycaster, point_cloud)
    
    # Register model carousel (enables 'N' key to cycle through models)
    viewer.set_model_carousel(models, current_index=0)
    
    # Camera view: scene from raycasting camera's perspective
    viewer.set_camera_view(
        camera=camera,
        geometries=[current_mesh, point_cloud],
        title="Raycasting Camera View"
    )
    
    # Run visualization
    viewer.run()
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()

