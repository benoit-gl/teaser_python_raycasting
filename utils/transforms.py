"""
Coordinate transformation utilities.

Functions for transforming points and normals between coordinate frames.
"""

from typing import Tuple
import numpy as np


def transform_to_camera_frame(
    points: np.ndarray,
    normals: np.ndarray,
    extrinsic: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform points and normals from world frame to camera local frame.
    
    In the camera local frame:
    - Camera is at the origin
    - Camera looks along +Z axis (raycasting convention)
    - Camera up is +Y axis
    - Camera right is +X axis
    
    Args:
        points: Nx3 array of point coordinates in world frame
        normals: Nx3 array of normal vectors in world frame
        extrinsic: 4x4 world-to-camera transformation matrix
        
    Returns:
        Tuple of (transformed_points, transformed_normals) in camera frame
    """
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    
    # Transform points: p_cam = R @ p_world + t
    transformed_points = (R @ points.T).T + t
    
    # Normals are direction vectors: only rotate, don't translate
    transformed_normals = (R @ normals.T).T
    
    return transformed_points, transformed_normals

