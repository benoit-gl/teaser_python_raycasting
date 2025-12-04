"""
Teapot Point Cloud Generation via Ray Casting

This example demonstrates:
1. Loading the Utah teapot mesh
2. Generating a point cloud by casting rays from a virtual camera
3. Visualizing the result with dual windows (external view + camera view)
4. Toggle visibility of source mesh and virtual camera (press 'M' for mesh, 'C' for camera)

This will later integrate with TEASER++ for point cloud registration.
"""

import numpy as np

from config import (
    POINT_CLOUD_COLOR, MESH_COLOR,
    DEFAULT_NUM_RAYS,
    RAYCASTING_CAMERA_POSITION, RAYCASTING_CAMERA_TARGET, RAYCASTING_CAMERA_UP,
    VIEWPORT_CAMERA_POSITION, VIEWPORT_CAMERA_TARGET, VIEWPORT_CAMERA_UP
)
from geometry_data import load_teapot
from camera import PinholeCamera
from raycasting import MeshRaycaster
from visualization import create_camera_geometries, DualViewer


def main():
    print("=" * 60)
    print("  TEAPOT RAY CASTING - Point Cloud Generation")
    print("=" * 60)
    
    # -------------------------------------------------------------------------
    # 1. Load mesh
    # -------------------------------------------------------------------------
    print("\n[1/4] Loading Utah Teapot mesh...")
    teapot_mesh = load_teapot()
    teapot_mesh.paint_uniform_color(MESH_COLOR)
    print(f"  Mesh vertices: {len(teapot_mesh.vertices)}")
    print(f"  Mesh triangles: {len(teapot_mesh.triangles)}")
    
    # -------------------------------------------------------------------------
    # 2. Create camera and raycaster
    # -------------------------------------------------------------------------
    print("\n[2/4] Setting up camera...")
    
    raycaster = MeshRaycaster(teapot_mesh)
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
    viewer = DualViewer()
    
    # Main view: all geometries with toggles
    all_geometries = [point_cloud, teapot_mesh] + camera_geoms
    viewer.set_main_view(
        geometries=all_geometries,
        toggles={
            'M': [teapot_mesh],
            'C': camera_geoms,
            'P': [point_cloud]
        },
        title="Teapot Ray Casting - Main View",
        camera_position=VIEWPORT_CAMERA_POSITION,
        look_at=VIEWPORT_CAMERA_TARGET,
        up_hint=VIEWPORT_CAMERA_UP
    )
    
    # Register camera geometries for syncing with camera view
    viewer.set_camera_geometries(camera_geoms, frustum_scale=0.02, marker_scale=0.015)
    
    # Register raycaster for live point cloud updates
    viewer.set_raycaster(raycaster, point_cloud)
    
    # Camera view: scene from raycasting camera's perspective
    viewer.set_camera_view(
        camera=camera,
        geometries=[teapot_mesh, point_cloud],
        title="Raycasting Camera View"
    )
    
    # Run visualization
    viewer.run()
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()

