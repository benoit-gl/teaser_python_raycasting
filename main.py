"""
Point Cloud Generation via Ray Casting

This example demonstrates:
1. Loading 3D meshes (teapot, bunny) with carousel switching
2. Generating a point cloud by casting rays from a virtual camera
3. Visualizing the result with three synchronized windows:
   - Main View: External perspective of the scene
   - Camera View: What the raycasting camera sees
   - Accumulated Snapshots: Captured point cloud snapshots
4. Toggle visibility of source mesh (M), virtual camera (C), and points (V)
5. Switch between models with 'F' (forward to next model)
6. Take snapshots with SPACE and run TEASER++ registration with 'G'

Architecture:
    This application uses a Model-View-Controller (MVC) architecture:
    - Model: SceneState, AccumulatorState (model/)
    - View: SceneView, CameraPreviewView, AccumulatorView (view/)
    - Controller: AppController with InputHandler and Commands (controller/)

Key bindings avoid conflicts with Open3D defaults (R=reset view, N=normals, P=screenshot).

Usage:
    python main.py
"""

import numpy as np

from config import (
    MESH_COLOR,
    TARGET_NUM_POINTS,
    RAYCASTING_CAMERA_POSITION, RAYCASTING_CAMERA_TARGET, RAYCASTING_CAMERA_UP,
)
from geometry_data import load_teapot, load_bunny
from camera import PinholeCamera
from raycasting import MeshRaycaster
from visualization import create_single_camera_geometries
from controller import AppController


def main():
    print("=" * 60)
    print("  RAY CASTING - Point Cloud Generation")
    print("=" * 60)
    
    # -------------------------------------------------------------------------
    # 1. Load meshes (carousel of models)
    # -------------------------------------------------------------------------
    print("\n[1/4] Loading meshes...")
    
    model_loaders = [
        ("Utah Teapot", load_teapot),
        ("Stanford Bunny", load_bunny),
    ]
    
    models = []
    for name, loader in model_loaders:
        print(f"  Loading {name}...")
        mesh = loader()
        mesh.paint_uniform_color(MESH_COLOR)
        models.append((name, mesh))
        print(f"    Vertices: {len(mesh.vertices)}, Triangles: {len(mesh.triangles)}")
    
    print(f"  Loaded {len(models)} models (press 'F' to cycle)")
    
    current_name, current_mesh = models[0]
    print(f"  Current model: {current_name}")
    
    # -------------------------------------------------------------------------
    # 2. Create camera and raycaster
    # -------------------------------------------------------------------------
    print("\n[2/4] Setting up camera...")
    
    raycaster = MeshRaycaster(current_mesh)
    resolution = int(np.ceil(np.sqrt(TARGET_NUM_POINTS)))
    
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
    # Note: Color will be set by controller based on accumulator preview color
    
    # -------------------------------------------------------------------------
    # 4. Create camera geometries and run controller
    # -------------------------------------------------------------------------
    print("\n[4/4] Preparing visualization...")
    print(f"  Point cloud points: {len(point_cloud.points)}")
    
    # Create camera visualization geometries
    camera_geoms = create_single_camera_geometries(camera, frustum_scale=0.02, marker_scale=0.015)
    
    # Create and initialize controller
    controller = AppController()
    controller.initialize(
        models=models,
        initial_camera=camera,
        initial_point_cloud=point_cloud,
        camera_geometries=camera_geoms,
        frustum_scale=0.02,
        marker_scale=0.015
    )
    
    # Run the application
    controller.run()
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
