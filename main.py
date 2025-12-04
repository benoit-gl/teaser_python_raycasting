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
    DEFAULT_NUM_RAYS, DEFAULT_CAMERA_DISTANCE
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
    
    # Get mesh info for camera placement
    raycaster = MeshRaycaster(teapot_mesh)
    mesh_center = raycaster.mesh_center
    mesh_extent = raycaster.mesh_extent
    
    # Calculate camera distance and resolution
    max_extent = np.max(mesh_extent)
    camera_distance = DEFAULT_CAMERA_DISTANCE + max_extent
    resolution = int(np.ceil(np.sqrt(DEFAULT_NUM_RAYS)))
    
    # Position camera on +X axis looking at mesh center
    camera_position = mesh_center + np.array([camera_distance, 0, 0])
    
    camera = PinholeCamera(
        position=camera_position,
        look_at=mesh_center,
        resolution=(resolution, resolution)
    )
    
    print(f"  Resolution: {resolution}x{resolution}")
    print(f"  Distance from center: {camera_distance:.3f}")
    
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
            'C': camera_geoms
        },
        title="Teapot Ray Casting - Main View"
    )
    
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

