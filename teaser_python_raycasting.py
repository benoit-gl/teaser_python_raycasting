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

# Note: viewer.py's Viewer class not used - using dual Visualizer windows directly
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
CAMERA_POSITIONS_COUNT = 1  # DEBUG: Using single camera

DEBUG = True  # Enable debug output


# ============================================================================
# Camera Model
# ============================================================================

def create_camera_intrinsic(width, height, fov_degrees=60):
    """
    Create pinhole camera intrinsic parameters.
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        fov_degrees: Horizontal field of view in degrees
    
    Returns:
        PinholeCameraIntrinsic object
    """
    fov_rad = np.radians(fov_degrees)
    fx = width / (2 * np.tan(fov_rad / 2))
    fy = fx  # Square pixels
    cx = width / 2
    cy = height / 2
    
    return o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)


def create_extrinsic_matrix(position, look_direction):
    """
    Create a 4x4 extrinsic matrix (world-to-camera) from position and look direction.
    
    Args:
        position: Camera position in world coordinates (3,)
        look_direction: Direction the camera is looking (3,)
    
    Returns:
        4x4 world-to-camera transform
    """
    # Normalize look direction
    look = look_direction / np.linalg.norm(look_direction)
    
    # Choose up hint that isn't parallel to look direction
    up_hint = np.array([0, 1, 0])
    if abs(np.dot(look, up_hint)) > 0.9:
        up_hint = np.array([1, 0, 0])
    
    # Build orthonormal basis (camera axes in world coordinates)
    right = np.cross(look, up_hint)
    right = right / np.linalg.norm(right)
    up = np.cross(right, look)
    up = up / np.linalg.norm(up)
    
    # Camera-to-world rotation: columns are right, up, look
    # Note: Open3D's create_rays_pinhole shoots rays down +Z (not -Z like OpenGL)
    # So the camera's Z axis should point in the look direction
    R_cam_to_world = np.column_stack([right, up, look])
    
    # World-to-camera: R^T and translation = -R^T @ position
    R_world_to_cam = R_cam_to_world.T
    t = -R_world_to_cam @ position
    
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R_world_to_cam
    extrinsic[:3, 3] = t
    
    return extrinsic


def create_camera_parameters(position, look_direction, width, height, fov_degrees=60):
    """
    Create complete pinhole camera parameters (intrinsic + extrinsic).
    
    Args:
        position: Camera position in world coordinates
        look_direction: Direction the camera is looking
        width: Image width in pixels
        height: Image height in pixels
        fov_degrees: Horizontal field of view
    
    Returns:
        PinholeCameraParameters object
    """
    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = create_camera_intrinsic(width, height, fov_degrees)
    params.extrinsic = create_extrinsic_matrix(position, look_direction)
    return params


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


def cast_rays_at_mesh(mesh, camera_params, scene=None):
    """
    Cast rays from a pinhole camera towards the mesh and collect hit points.
    
    Args:
        mesh: Open3D TriangleMesh
        camera_params: PinholeCameraParameters with intrinsic and extrinsic
        scene: Optional pre-built RaycastingScene (created if not provided)
    
    Returns:
        hit_points: numpy array of 3D points where rays hit the mesh
        hit_normals: numpy array of normals at hit points
    """
    # Create raycasting scene if not provided
    if scene is None:
        scene = o3d.t.geometry.RaycastingScene()
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene.add_triangles(mesh_t)
    
    # Extract camera parameters
    intrinsic = camera_params.intrinsic
    extrinsic = camera_params.extrinsic
    width = intrinsic.width
    height = intrinsic.height
    
    if DEBUG:
        print(f"\n  [DEBUG] Intrinsic matrix:\n{intrinsic.intrinsic_matrix}")
        print(f"  [DEBUG] Extrinsic matrix:\n{extrinsic}")
        print(f"  [DEBUG] Image size: {width}x{height}")
        
        # Extract and show camera pose
        position = extrinsic[:3, 3]
        R = extrinsic[:3, :3]
        look_dir = -R[:, 2]  # Camera looks down -Z
        print(f"  [DEBUG] Camera position: {position}")
        print(f"  [DEBUG] Look direction: {look_dir}")
        
        # Show mesh bounds
        bbox = mesh.get_axis_aligned_bounding_box()
        print(f"  [DEBUG] Mesh bbox min: {bbox.min_bound}")
        print(f"  [DEBUG] Mesh bbox max: {bbox.max_bound}")
        print(f"  [DEBUG] Mesh center: {bbox.get_center()}")
    
    # Create rays using pinhole camera model
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        intrinsic_matrix=intrinsic.intrinsic_matrix,
        extrinsic_matrix=extrinsic,
        width_px=width,
        height_px=height
    )
    
    # Extract ray origins and directions for hit point computation
    rays_np = rays.numpy().reshape(-1, 6)
    ray_origins = rays_np[:, :3]
    ray_dirs = rays_np[:, 3:]
    
    if DEBUG:
        print(f"  [DEBUG] Total rays: {len(ray_origins)}")
        print(f"  [DEBUG] Ray origin (first): {ray_origins[0]}")
        print(f"  [DEBUG] Ray direction (first): {ray_dirs[0]}")
        # Check center ray
        center_idx = len(ray_origins) // 2
        print(f"  [DEBUG] Ray origin (center): {ray_origins[center_idx]}")
        print(f"  [DEBUG] Ray direction (center): {ray_dirs[center_idx]}")
    
    # Cast rays
    result = scene.cast_rays(rays)
    
    # Filter valid hits
    t_hit = result['t_hit'].numpy().flatten()
    valid_mask = np.isfinite(t_hit)
    
    if DEBUG:
        print(f"  [DEBUG] Valid hits: {np.sum(valid_mask)} / {len(t_hit)}")
        if np.any(valid_mask):
            print(f"  [DEBUG] t_hit range: {np.min(t_hit[valid_mask]):.4f} to {np.max(t_hit[valid_mask]):.4f}")
        else:
            print(f"  [DEBUG] t_hit sample (first 5): {t_hit[:5]}")
    
    valid_t = t_hit[valid_mask]
    valid_origins = ray_origins[valid_mask]
    valid_dirs = ray_dirs[valid_mask]
    
    hit_points = valid_origins + valid_dirs * valid_t[:, np.newaxis]
    hit_normals = result['primitive_normals'].numpy().reshape(-1, 3)[valid_mask]
    
    return hit_points, hit_normals


def generate_point_cloud_from_mesh(mesh, num_total_rays=NUM_RAYS, 
                                   num_cameras=CAMERA_POSITIONS_COUNT,
                                   camera_distance=CAMERA_DISTANCE,
                                   fov_degrees=60):
    """
    Generate a point cloud by casting rays from multiple virtual camera positions.
    
    Uses PinholeCameraParameters for a proper camera model with intrinsic/extrinsic matrices.
    """
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_extent()
    max_extent = np.max(extent)
    actual_distance = camera_distance + max_extent
    
    # Generate camera positions and directions
    camera_positions, camera_directions = generate_camera_positions(
        center, actual_distance, num_cameras
    )
    
    # Compute image resolution to achieve desired ray count per camera
    rays_per_camera = num_total_rays // num_cameras
    resolution = int(np.ceil(np.sqrt(rays_per_camera)))
    actual_rays_per_camera = resolution * resolution
    
    print(f"\nGenerating point cloud from {num_cameras} camera positions...")
    print(f"Image resolution: {resolution}x{resolution} ({actual_rays_per_camera} rays per camera)")
    
    # Pre-build raycasting scene (reused for all cameras)
    scene = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)
    
    # Create camera parameters and cast rays
    all_points = []
    all_normals = []
    camera_params_list = []
    
    for i, (cam_pos, cam_dir) in enumerate(zip(camera_positions, camera_directions)):
        # Create pinhole camera parameters
        camera_params = create_camera_parameters(
            position=cam_pos,
            look_direction=cam_dir,
            width=resolution,
            height=resolution,
            fov_degrees=fov_degrees
        )
        camera_params_list.append(camera_params)
        
        # Cast rays using the camera model
        hit_points, hit_normals = cast_rays_at_mesh(mesh, camera_params, scene)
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
    
    return point_cloud, camera_params_list


# ============================================================================
# Camera Visualization Helpers
# ============================================================================

def get_camera_pose(camera_params):
    """
    Extract camera position and look direction from PinholeCameraParameters.
    
    Args:
        camera_params: PinholeCameraParameters object
    
    Returns:
        position: Camera position in world coordinates (3,)
        look_direction: Direction the camera is looking (3,)
    """
    extrinsic = camera_params.extrinsic
    
    # Extrinsic is world-to-camera: [R | t] where t = -R @ position
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    
    # Camera position in world coordinates: position = -R^T @ t
    position = -R.T @ t
    
    # Look direction is +Z axis of camera in world coordinates
    # R^T columns are camera axes in world coords
    look_direction = R.T[:, 2]
    
    return position, look_direction


def create_camera_frustum_from_params(camera_params, scale=0.03):
    """Create a wireframe frustum from PinholeCameraParameters"""
    position, look_dir = get_camera_pose(camera_params)
    intrinsic = camera_params.intrinsic
    
    # Compute FOV from intrinsics
    fx = intrinsic.intrinsic_matrix[0, 0]
    width = intrinsic.width
    fov_rad = 2 * np.arctan(width / (2 * fx))
    
    # Get camera axes from extrinsic (world-to-camera, so R^T columns are axes)
    R = camera_params.extrinsic[:3, :3]
    right = R.T[:, 0]   # X axis in world coords
    up = R.T[:, 1]      # Y axis in world coords
    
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


def create_camera_marker_from_params(camera_params, scale=0.015):
    """Create a small sphere and direction line from PinholeCameraParameters"""
    position, direction = get_camera_pose(camera_params)
    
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
# Camera View Window
# ============================================================================

def create_camera_view_window(camera_params, geometries, title="Camera View", scale=2):
    """
    Create a second visualizer window showing the scene from the raycasting camera's viewpoint.
    
    Args:
        camera_params: PinholeCameraParameters used for raycasting
        geometries: List of geometries to display
        title: Window title
        scale: Scale factor for window size (raycasting uses low resolution)
    
    Returns:
        The Visualizer object (call vis.run() to display)
    """
    intrinsic = camera_params.intrinsic
    extrinsic = camera_params.extrinsic
    
    # Scale up window size (raycasting resolution is low)
    window_width = intrinsic.width * scale
    window_height = intrinsic.height * scale
    
    # Create scaled intrinsic for the larger window
    scaled_intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=window_width,
        height=window_height,
        fx=intrinsic.intrinsic_matrix[0, 0] * scale,
        fy=intrinsic.intrinsic_matrix[1, 1] * scale,
        cx=intrinsic.intrinsic_matrix[0, 2] * scale,
        cy=intrinsic.intrinsic_matrix[1, 2] * scale,
    )
    
    # Convert extrinsic from our convention (+Z = look) to Open3D's (-Z = look)
    # This requires flipping the Z axis: multiply R by diag(1, 1, -1) on the right
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    
    # Flip Z axis of rotation (third column)
    R_flipped = R.copy()
    R_flipped[:, 2] = -R_flipped[:, 2]
    
    extrinsic_opengl = np.eye(4)
    extrinsic_opengl[:3, :3] = R_flipped
    extrinsic_opengl[:3, 3] = t
    
    # Create camera parameters for the viewport
    view_params = o3d.camera.PinholeCameraParameters()
    view_params.intrinsic = scaled_intrinsic
    view_params.extrinsic = extrinsic_opengl
    
    # Create visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=title,
        width=window_width,
        height=window_height,
    )
    
    # Add geometries
    for geom in geometries:
        vis.add_geometry(geom)
    
    # Set camera parameters
    ctr = vis.get_view_control()
    ctr.convert_from_pinhole_camera_parameters(view_params, allow_arbitrary=True)
    
    # Configure render options
    render_opt = vis.get_render_option()
    render_opt.background_color = np.array([0.08, 0.08, 0.12])
    render_opt.point_size = 5.0
    
    return vis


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
    point_cloud, camera_params_list = generate_point_cloud_from_mesh(
        teapot_mesh,
        num_total_rays=NUM_RAYS,
        num_cameras=CAMERA_POSITIONS_COUNT,
        camera_distance=CAMERA_DISTANCE
    )
    point_cloud.paint_uniform_color(POINT_CLOUD_COLOR)
    
    # 3. Create camera visualizations
    print("\n[3/4] Creating camera visualizations...")
    camera_geoms = []
    for camera_params in camera_params_list:
        camera_geoms.append(create_camera_frustum_from_params(camera_params, scale=0.02))
        camera_geoms.extend(create_camera_marker_from_params(camera_params, scale=0.015))
    
    # 4. Set up viewers
    print("\n[4/4] Preparing visualization...")
    print(f"  Point cloud points: {len(point_cloud.points)}")
    
    # Create camera view window (shows what the raycasting camera sees)
    print("\n  Creating camera view window...")
    camera_view_geometries = [teapot_mesh, point_cloud]
    camera_view = create_camera_view_window(
        camera_params=camera_params_list[0],  # Use first camera
        geometries=camera_view_geometries,
        title="Raycasting Camera View",
        scale=8,  # Scale up from 71x71 to 568x568
    )
    
    # Create main viewer window with keyboard callbacks
    print("  Creating main view window...")
    main_view = o3d.visualization.VisualizerWithKeyCallback()
    main_view.create_window(
        window_name="Teapot Ray Casting - Main View",
        width=1280,
        height=960,
    )
    
    # Add geometries to main view
    main_view.add_geometry(point_cloud)
    main_view.add_geometry(teapot_mesh)
    for geom in camera_geoms:
        main_view.add_geometry(geom)
    
    # Configure main view render options
    main_render_opt = main_view.get_render_option()
    main_render_opt.background_color = np.array([0.08, 0.08, 0.12])
    main_render_opt.point_size = 8.0
    main_render_opt.line_width = 3.0
    
    # Toggle state tracking
    mesh_visible = True
    cameras_visible = True
    
    # Register keyboard callbacks for toggles
    def toggle_mesh(vis):
        nonlocal mesh_visible
        mesh_visible = not mesh_visible
        if mesh_visible:
            vis.add_geometry(teapot_mesh, reset_bounding_box=False)
        else:
            vis.remove_geometry(teapot_mesh, reset_bounding_box=False)
        vis.update_renderer()
        print(f"[Toggle] mesh: {'ON' if mesh_visible else 'OFF'}")
        return False
    
    def toggle_cameras(vis):
        nonlocal cameras_visible
        cameras_visible = not cameras_visible
        for geom in camera_geoms:
            if cameras_visible:
                vis.add_geometry(geom, reset_bounding_box=False)
            else:
                vis.remove_geometry(geom, reset_bounding_box=False)
        vis.update_renderer()
        print(f"[Toggle] cameras: {'ON' if cameras_visible else 'OFF'}")
        return False
    
    main_view.register_key_callback(ord('M'), toggle_mesh)
    main_view.register_key_callback(ord('C'), toggle_cameras)
    
    print("\n" + "=" * 60)
    print("  VISUALIZATION")
    print("=" * 60)
    print("  Two windows are open:")
    print("    1. Camera View - what the raycasting camera sees")
    print("    2. Main View - external view of the scene")
    print("-" * 60)
    print("  Main View Controls:")
    print("    [M] Toggle mesh visibility")
    print("    [C] Toggle camera visibility")
    print("-" * 60)
    print("  Close either window to exit")
    print("=" * 60)
    
    # Run both windows simultaneously using poll_events loop
    running = True
    while running:
        # Poll and update both visualizers
        if not camera_view.poll_events():
            running = False
        camera_view.update_renderer()
        
        if not main_view.poll_events():
            running = False
        main_view.update_renderer()
    
    # Clean up
    camera_view.destroy_window()
    main_view.destroy_window()
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
