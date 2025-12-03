"""
Teapot Point Cloud Generation via Ray Casting

This example demonstrates:
1. Loading the Utah teapot mesh
2. Generating a point cloud by casting rays from a virtual camera
3. Visualizing the result with mouse orbit controls
4. Toggle visibility of source mesh and virtual camera (press 'M' for mesh, 'C' for camera)

This will later integrate with TEASER++ for point cloud registration.
"""

import os
import numpy as np
import open3d as o3d

from viewer import Viewer
from geometry_data import load_teapot

# ============================================================================
# Configuration
# ============================================================================

# Colors - vibrant palette
POINT_CLOUD_COLOR = [0.04, 0.78, 0.85]   # Cyan
MESH_COLOR = [0.95, 0.45, 0.18]          # Orange
CAMERA_COLOR = [0.9, 0.2, 0.6]           # Magenta

# Ray casting parameters
NUM_RAYS = 5000
CAMERA_DISTANCE = 0.5
CAMERA_POSITIONS_COUNT = 6


# ============================================================================
# Ray Casting
# ============================================================================

def generate_camera_positions(center, distance, count):
    """Generate camera positions in a Fibonacci sphere pattern around the object"""
    positions = []
    directions = []
    golden_ratio = (1 + np.sqrt(5)) / 2
    
    for i in range(count):
        theta = 2 * np.pi * i / golden_ratio
        phi = np.arccos(1 - 2 * (i + 0.5) / count)
        
        x = distance * np.sin(phi) * np.cos(theta)
        y = distance * np.sin(phi) * np.sin(theta)
        z = distance * np.cos(phi)
        
        pos = np.array([x, y, z]) + center
        direction = center - pos
        direction = direction / np.linalg.norm(direction)
        
        positions.append(pos)
        directions.append(direction)
    
    return np.array(positions), np.array(directions)


def cast_rays_at_mesh(mesh, camera_pos, look_dir, num_rays, fov_degrees=60):
    """
    Cast random rays from a virtual camera towards the mesh and collect hit points
    
    Returns:
        hit_points: numpy array of 3D points where rays hit the mesh
        hit_normals: numpy array of normals at hit points
    """
    scene = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)
    
    # Build orthonormal basis for camera
    look_dir = look_dir / np.linalg.norm(look_dir)
    up_hint = np.array([0, 1, 0])
    if abs(np.dot(look_dir, up_hint)) > 0.9:
        up_hint = np.array([1, 0, 0])
    
    right = np.cross(look_dir, up_hint)
    right = right / np.linalg.norm(right)
    up = np.cross(right, look_dir)
    up = up / np.linalg.norm(up)
    
    # Generate random ray directions within FOV cone
    fov_rad = np.radians(fov_degrees)
    max_angle = fov_rad / 2
    
    theta = np.random.uniform(0, 2 * np.pi, num_rays)
    phi = np.random.uniform(0, max_angle, num_rays)
    
    local_x = np.sin(phi) * np.cos(theta)
    local_y = np.sin(phi) * np.sin(theta)
    local_z = np.cos(phi)
    
    # Transform to world coordinates
    ray_dirs = np.zeros((num_rays, 3))
    for i in range(num_rays):
        ray_dirs[i] = local_x[i] * right + local_y[i] * up + local_z[i] * look_dir
        ray_dirs[i] = ray_dirs[i] / np.linalg.norm(ray_dirs[i])
    
    ray_origins = np.tile(camera_pos, (num_rays, 1))
    
    # Cast rays
    rays = np.concatenate([ray_origins, ray_dirs], axis=1).astype(np.float32)
    rays_tensor = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
    result = scene.cast_rays(rays_tensor)
    
    # Filter valid hits
    t_hit = result['t_hit'].numpy()
    valid_mask = np.isfinite(t_hit)
    valid_t = t_hit[valid_mask]
    valid_origins = ray_origins[valid_mask]
    valid_dirs = ray_dirs[valid_mask]
    
    hit_points = valid_origins + valid_dirs * valid_t[:, np.newaxis]
    hit_normals = result['primitive_normals'].numpy()[valid_mask]
    
    return hit_points, hit_normals


def generate_point_cloud_from_mesh(mesh, num_total_rays=NUM_RAYS, 
                                   num_cameras=CAMERA_POSITIONS_COUNT,
                                   camera_distance=CAMERA_DISTANCE):
    """Generate a point cloud by casting rays from multiple virtual camera positions"""
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_extent()
    max_extent = np.max(extent)
    actual_distance = camera_distance + max_extent
    
    camera_positions, camera_directions = generate_camera_positions(
        center, actual_distance, num_cameras
    )
    
    rays_per_camera = num_total_rays // num_cameras
    all_points = []
    all_normals = []
    
    print(f"\nGenerating point cloud from {num_cameras} camera positions...")
    print(f"Rays per camera: {rays_per_camera}")
    
    for i, (cam_pos, cam_dir) in enumerate(zip(camera_positions, camera_directions)):
        hit_points, hit_normals = cast_rays_at_mesh(mesh, cam_pos, cam_dir, rays_per_camera)
        all_points.append(hit_points)
        all_normals.append(hit_normals)
        print(f"  Camera {i+1}: {len(hit_points)} hits")
    
    combined_points = np.vstack(all_points)
    combined_normals = np.vstack(all_normals)
    
    print(f"Total points generated: {len(combined_points)}")
    
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(combined_points)
    point_cloud.normals = o3d.utility.Vector3dVector(combined_normals)
    point_cloud = point_cloud.voxel_down_sample(voxel_size=0.001)
    
    print(f"Points after deduplication: {len(point_cloud.points)}")
    
    return point_cloud, camera_positions, camera_directions


# ============================================================================
# Camera Visualization Helpers
# ============================================================================

def create_camera_frustum(position, direction, scale=0.03, fov_degrees=60):
    """Create a wireframe frustum showing the camera's field of view"""
    look_dir = direction / np.linalg.norm(direction)
    up_hint = np.array([0, 1, 0])
    if abs(np.dot(look_dir, up_hint)) > 0.9:
        up_hint = np.array([1, 0, 0])
    
    right = np.cross(look_dir, up_hint)
    right = right / np.linalg.norm(right)
    up = np.cross(right, look_dir)
    
    fov_rad = np.radians(fov_degrees)
    near = scale
    far = scale * 3
    
    half_width_near = near * np.tan(fov_rad / 2)
    half_width_far = far * np.tan(fov_rad / 2)
    
    near_center = position + look_dir * near
    n_tl = near_center + up * half_width_near - right * half_width_near
    n_tr = near_center + up * half_width_near + right * half_width_near
    n_bl = near_center - up * half_width_near - right * half_width_near
    n_br = near_center - up * half_width_near + right * half_width_near
    
    far_center = position + look_dir * far
    f_tl = far_center + up * half_width_far - right * half_width_far
    f_tr = far_center + up * half_width_far + right * half_width_far
    f_bl = far_center - up * half_width_far - right * half_width_far
    f_br = far_center - up * half_width_far + right * half_width_far
    
    points = [position, n_tl, n_tr, n_bl, n_br, f_tl, f_tr, f_bl, f_br]
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 4], [4, 3], [3, 1],
        [5, 6], [6, 8], [8, 7], [7, 5],
        [1, 5], [2, 6], [3, 7], [4, 8],
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.paint_uniform_color(CAMERA_COLOR)
    
    return line_set


def create_camera_marker(position, direction, scale=0.015):
    """Create a small sphere and direction line at camera position"""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=scale * 0.5)
    sphere.translate(position)
    sphere.paint_uniform_color(CAMERA_COLOR)
    sphere.compute_vertex_normals()
    
    end_point = position + direction * scale * 3
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector([position, end_point])
    line_set.lines = o3d.utility.Vector2iVector([[0, 1]])
    line_set.colors = o3d.utility.Vector3dVector([CAMERA_COLOR])
    
    return [sphere, line_set]


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 60)
    print("  TEAPOT RAY CASTING - Point Cloud Generation")
    print("=" * 60)
    
    # 1. Load mesh
    print("\n[1/4] Loading Utah Teapot mesh...")
    teapot_mesh = load_teapot()
    teapot_mesh.paint_uniform_color(MESH_COLOR)
    print(f"  Mesh vertices: {len(teapot_mesh.vertices)}")
    print(f"  Mesh triangles: {len(teapot_mesh.triangles)}")
    
    # 2. Generate point cloud
    print("\n[2/4] Generating point cloud via ray casting...")
    point_cloud, camera_positions, camera_directions = generate_point_cloud_from_mesh(
        teapot_mesh,
        num_total_rays=NUM_RAYS,
        num_cameras=CAMERA_POSITIONS_COUNT,
        camera_distance=CAMERA_DISTANCE
    )
    point_cloud.paint_uniform_color(POINT_CLOUD_COLOR)
    
    # 3. Create camera visualizations
    print("\n[3/4] Creating camera visualizations...")
    camera_geoms = []
    for pos, dir in zip(camera_positions, camera_directions):
        camera_geoms.append(create_camera_frustum(pos, dir, scale=0.02))
        camera_geoms.extend(create_camera_marker(pos, dir, scale=0.015))
    
    # 4. Set up viewer
    print("\n[4/4] Preparing visualization...")
    print(f"  Point cloud points: {len(point_cloud.points)}")
    
    # Get render options path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    render_option_path = os.path.join(script_dir, "render_option.json")
    
    # Create viewer and add geometries
    viewer = Viewer(
        title="Teapot Ray Casting - Point Cloud Viewer",
        width=1280,
        height=960,
        render_option_path=render_option_path,
    )
    
    # Add point cloud (always visible)
    viewer.add("point_cloud", point_cloud, color=POINT_CLOUD_COLOR)
    
    # Add mesh (toggleable with 'M')
    viewer.add("teapot_mesh", teapot_mesh, color=MESH_COLOR, group="mesh")
    
    # Add camera geometries (toggleable with 'C')
    viewer.add_many(camera_geoms, prefix="camera", group="cameras")
    
    # Register toggle keys
    viewer.add_toggle('M', "mesh")
    viewer.add_toggle('C', "cameras")
    
    print("\n" + "=" * 60)
    print("  VISUALIZATION")
    print("=" * 60)
    print("  Use mouse to orbit, zoom, and pan")
    print("=" * 60)
    
    viewer.show()
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
