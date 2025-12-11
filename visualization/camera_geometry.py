"""
Camera visualization geometry - creates 3D representations of cameras.
"""

from typing import List, Optional
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import CAMERA_COLOR


def create_camera_frustum(
    camera: PinholeCamera,
    scale: float = 0.03,
    color: Optional[List[float]] = None
) -> o3d.geometry.LineSet:
    """
    Create a wireframe frustum showing the camera's field of view.
    
    Args:
        camera: PinholeCamera to visualize
        scale: Size of the frustum (near plane distance)
        color: RGB color (default: CAMERA_COLOR from config)
    
    Returns:
        LineSet geometry representing the frustum
    """
    if color is None:
        color = CAMERA_COLOR
    
    position = camera.position
    look_dir = camera.look_direction
    right = camera.right
    up = camera.up
    fov_rad = camera.fov_radians
    
    near = scale
    far = scale * 3
    
    half_width_near = near * np.tan(fov_rad / 2)
    half_width_far = far * np.tan(fov_rad / 2)
    
    # Near plane corners
    near_center = position + look_dir * near
    n_tl = near_center + up * half_width_near - right * half_width_near
    n_tr = near_center + up * half_width_near + right * half_width_near
    n_bl = near_center - up * half_width_near - right * half_width_near
    n_br = near_center - up * half_width_near + right * half_width_near
    
    # Far plane corners
    far_center = position + look_dir * far
    f_tl = far_center + up * half_width_far - right * half_width_far
    f_tr = far_center + up * half_width_far + right * half_width_far
    f_bl = far_center - up * half_width_far - right * half_width_far
    f_br = far_center - up * half_width_far + right * half_width_far
    
    points = [position, n_tl, n_tr, n_bl, n_br, f_tl, f_tr, f_bl, f_br]
    lines = [
        # Rays from camera origin to near plane
        [0, 1], [0, 2], [0, 3], [0, 4],
        # Near plane rectangle
        [1, 2], [2, 4], [4, 3], [3, 1],
        # Far plane rectangle
        [5, 6], [6, 8], [8, 7], [7, 5],
        # Connecting near to far
        [1, 5], [2, 6], [3, 7], [4, 8],
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.paint_uniform_color(color)
    
    return line_set


def create_camera_marker(
    camera: PinholeCamera,
    scale: float = 0.015,
    color: Optional[List[float]] = None
) -> List[o3d.geometry.Geometry3D]:
    """
    Create a small sphere and direction line at camera position.
    
    Args:
        camera: PinholeCamera to visualize
        scale: Size of the marker
        color: RGB color (default: CAMERA_COLOR from config)
    
    Returns:
        List of geometries [sphere, line]
    """
    if color is None:
        color = CAMERA_COLOR
    
    position = camera.position
    direction = camera.look_direction
    
    # Sphere at camera position
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=scale * 0.5)
    sphere.translate(position)
    sphere.paint_uniform_color(color)
    sphere.compute_vertex_normals()
    
    # Line showing look direction
    end_point = position + direction * scale * 3
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector([position, end_point])
    line_set.lines = o3d.utility.Vector2iVector([[0, 1]])
    line_set.colors = o3d.utility.Vector3dVector([color])
    
    return [sphere, line_set]


def create_camera_geometries(
    cameras: List[PinholeCamera],
    frustum_scale: float = 0.02,
    marker_scale: float = 0.015,
    color: Optional[List[float]] = None
) -> List[o3d.geometry.Geometry3D]:
    """
    Create visualization geometries for multiple cameras.
    
    Args:
        cameras: List of PinholeCamera objects
        frustum_scale: Size of frustum visualization
        marker_scale: Size of marker visualization
        color: RGB color (default: CAMERA_COLOR from config)
    
    Returns:
        List of all geometry objects (frustums + markers)
    """
    geometries = []
    
    for camera in cameras:
        geometries.append(create_camera_frustum(camera, frustum_scale, color))
        geometries.extend(create_camera_marker(camera, marker_scale, color))
    
    return geometries

