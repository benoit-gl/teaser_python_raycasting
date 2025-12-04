"""
PinholeCamera class - encapsulates camera intrinsics, extrinsics, and convention handling.

This class hides the complexity of different coordinate conventions:
- Open3D's raycasting uses +Z as the look direction
- Open3D's viewport uses -Z as the look direction (OpenGL convention)
"""

import numpy as np
import open3d as o3d

from config import DEFAULT_FOV_DEGREES


class PinholeCamera:
    """
    A pinhole camera with position, orientation, and projection parameters.
    
    Internally stores the camera pose and provides extrinsic matrices in
    different conventions as needed by Open3D's various subsystems.
    
    Example:
        camera = PinholeCamera(
            position=[1, 0, 0],
            look_at=[0, 0, 0],
            resolution=(640, 480),
            fov_degrees=60
        )
        
        # For raycasting
        rays = RaycastingScene.create_rays_pinhole(
            intrinsic_matrix=camera.intrinsic_matrix,
            extrinsic_matrix=camera.extrinsic_for_raycasting,
            ...
        )
        
        # For viewport
        view_control.convert_from_pinhole_camera_parameters(
            camera.to_open3d_params(for_viewport=True)
        )
    """
    
    def __init__(
        self,
        position,
        look_at,
        resolution=(640, 480),
        fov_degrees=DEFAULT_FOV_DEGREES,
        up_hint=None
    ):
        """
        Create a pinhole camera.
        
        Args:
            position: Camera position in world coordinates (3,)
            look_at: Point the camera is looking at (3,)
            resolution: (width, height) in pixels
            fov_degrees: Horizontal field of view
            up_hint: Up direction hint (default: [0, 1, 0])
        """
        self._position = np.asarray(position, dtype=np.float64)
        self._look_at = np.asarray(look_at, dtype=np.float64)
        self._width, self._height = resolution
        self._fov_degrees = fov_degrees
        self._up_hint = np.asarray(up_hint if up_hint is not None else [0, 1, 0], dtype=np.float64)
        
        # Compute and cache the camera basis
        self._compute_basis()
        
    def _compute_basis(self):
        """Compute orthonormal camera basis vectors.
        
        Creates a right-handed coordinate system where right × up = forward.
        This ensures det(R) = +1 for proper rotation matrices.
        """
        # Look direction (from camera to target)
        self._look_dir = self._look_at - self._position
        self._look_dir = self._look_dir / np.linalg.norm(self._look_dir)
        
        # Handle case where look direction is parallel to up hint
        up_hint = self._up_hint
        if abs(np.dot(self._look_dir, up_hint)) > 0.9:
            up_hint = np.array([1, 0, 0])
        
        # Right vector (X axis): right = up_hint × forward
        # This order ensures right-handedness: right × up = forward
        self._right = np.cross(up_hint, self._look_dir)
        self._right = self._right / np.linalg.norm(self._right)
        
        # Up vector (Y axis): up = forward × right  
        # This ensures orthogonality and right-handedness
        self._up = np.cross(self._look_dir, self._right)
        self._up = self._up / np.linalg.norm(self._up)
    
    # =========================================================================
    # Properties - Basic
    # =========================================================================
    
    @property
    def position(self) -> np.ndarray:
        """Camera position in world coordinates."""
        return self._position.copy()
    
    @property
    def look_at(self) -> np.ndarray:
        """Point the camera is looking at."""
        return self._look_at.copy()
    
    @property
    def look_direction(self) -> np.ndarray:
        """Unit vector in the direction the camera is looking."""
        return self._look_dir.copy()
    
    @property
    def right(self) -> np.ndarray:
        """Camera's right vector (X axis) in world coordinates."""
        return self._right.copy()
    
    @property
    def up(self) -> np.ndarray:
        """Camera's up vector (Y axis) in world coordinates."""
        return self._up.copy()
    
    @property
    def width(self) -> int:
        """Image width in pixels."""
        return self._width
    
    @property
    def height(self) -> int:
        """Image height in pixels."""
        return self._height
    
    @property
    def resolution(self) -> tuple:
        """Image resolution as (width, height)."""
        return (self._width, self._height)
    
    @property
    def fov_degrees(self) -> float:
        """Horizontal field of view in degrees."""
        return self._fov_degrees
    
    @property
    def fov_radians(self) -> float:
        """Horizontal field of view in radians."""
        return np.radians(self._fov_degrees)
    
    # =========================================================================
    # Properties - Intrinsics
    # =========================================================================
    
    @property
    def focal_length(self) -> float:
        """Focal length in pixels (assumes square pixels)."""
        return self._width / (2 * np.tan(self.fov_radians / 2))
    
    @property
    def intrinsic_matrix(self) -> np.ndarray:
        """3x3 camera intrinsic matrix K."""
        fx = fy = self.focal_length
        cx = self._width / 2
        cy = self._height / 2
        
        return np.array([
            [fx,  0, cx],
            [ 0, fy, cy],
            [ 0,  0,  1]
        ], dtype=np.float64)
    
    @property
    def intrinsic(self) -> o3d.camera.PinholeCameraIntrinsic:
        """Open3D PinholeCameraIntrinsic object."""
        fx = fy = self.focal_length
        cx = self._width / 2
        cy = self._height / 2
        return o3d.camera.PinholeCameraIntrinsic(
            self._width, self._height, fx, fy, cx, cy
        )
    
    # =========================================================================
    # Properties - Extrinsics (Convention-Specific)
    # =========================================================================
    
    @property
    def extrinsic_for_raycasting(self) -> np.ndarray:
        """
        4x4 world-to-camera matrix for Open3D's raycasting.
        
        Convention: Camera looks down +Z axis.
        """
        # Camera-to-world: columns are [right, up, look]
        R_cam_to_world = np.column_stack([self._right, self._up, self._look_dir])
        
        # World-to-camera: R^T and t = -R^T @ position
        R = R_cam_to_world.T
        t = -R @ self._position
        
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = R
        extrinsic[:3, 3] = t
        return extrinsic
    
    @property
    def extrinsic_for_viewport(self) -> np.ndarray:
        """
        4x4 world-to-camera matrix for Open3D's viewport (OpenGL convention).
        
        Convention: Camera looks down -Z axis.
        
        This uses the standard OpenGL look-at construction where the camera's
        Z axis points backward (opposite of look direction).
        """
        # OpenGL convention: camera Z axis = -look_direction (backward)
        backward = -self._look_dir
        
        # Build rotation matrix with camera axes as rows
        # (rows of R transform world coords to camera coords)
        R = np.vstack([self._right, self._up, backward])
        
        # Translation: camera position expressed in camera coordinates
        t = -R @ self._position
        
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = R
        extrinsic[:3, 3] = t
        return extrinsic
    
    # =========================================================================
    # Methods - Open3D Integration
    # =========================================================================
    
    def to_open3d_params(self, for_viewport=False) -> o3d.camera.PinholeCameraParameters:
        """
        Create Open3D PinholeCameraParameters.
        
        Args:
            for_viewport: If True, use OpenGL convention (-Z = look).
                         If False, use raycasting convention (+Z = look).
        
        Returns:
            PinholeCameraParameters object
        """
        params = o3d.camera.PinholeCameraParameters()
        params.intrinsic = self.intrinsic
        params.extrinsic = self.extrinsic_for_viewport if for_viewport else self.extrinsic_for_raycasting
        return params
    
    def scaled(self, scale: int) -> 'PinholeCamera':
        """
        Create a new camera with scaled resolution (same FOV and pose).
        
        Useful for creating a higher-resolution viewport from a low-resolution
        raycasting camera.
        
        Args:
            scale: Integer scale factor
        
        Returns:
            New PinholeCamera with scaled resolution
        """
        return PinholeCamera(
            position=self._position,
            look_at=self._look_at,
            resolution=(self._width * scale, self._height * scale),
            fov_degrees=self._fov_degrees,
            up_hint=self._up_hint
        )
    
    # =========================================================================
    # Debug / String Representation
    # =========================================================================
    
    def __repr__(self):
        return (
            f"PinholeCamera(position={self._position}, "
            f"look_at={self._look_at}, "
            f"resolution={self.resolution}, "
            f"fov={self._fov_degrees}°)"
        )
    
    def debug_info(self) -> str:
        """Return detailed debug information about the camera."""
        lines = [
            f"PinholeCamera Debug Info:",
            f"  Position: {self._position}",
            f"  Look at: {self._look_at}",
            f"  Look direction: {self._look_dir}",
            f"  Right: {self._right}",
            f"  Up: {self._up}",
            f"  Resolution: {self._width}x{self._height}",
            f"  FOV: {self._fov_degrees}° ({self.fov_radians:.4f} rad)",
            f"  Focal length: {self.focal_length:.4f}",
            f"  Intrinsic matrix:\n{self.intrinsic_matrix}",
        ]
        return "\n".join(lines)

