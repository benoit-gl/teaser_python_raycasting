"""
CameraPreviewView - Shows the scene from the raycasting camera's perspective.

This view displays what the virtual raycasting camera "sees", allowing
users to manipulate the camera pose interactively.
"""

from typing import Optional
import numpy as np
import open3d as o3d

from view.base_view import BaseView
from config import CAMERA_VIEW_SCALE, CAMERA_VIEW_POINT_SIZE, CAMERA_POSE_TOLERANCE
from camera import PinholeCamera


class CameraPreviewView(BaseView):
    """
    View showing the scene from the raycasting camera's perspective.
    
    Features:
    - Displays the scene as the virtual camera sees it
    - Supports camera pose extraction for syncing
    - Scaled window size for better visibility
    
    Example:
        camera = PinholeCamera(position=[1, 0, 0], look_at=[0, 0, 0], ...)
        view = CameraPreviewView(camera)
        view.add_geometry("mesh", mesh)
        view.add_geometry("points", point_cloud)
        
        # In event loop:
        pose = view.get_current_camera_pose()
        if pose is not None:
            position, look_at, up = pose
            # Camera moved - update other views
    """
    
    def __init__(
        self,
        camera: PinholeCamera,
        title: str = "Camera View",
        scale: int = CAMERA_VIEW_SCALE,
        point_size: float = CAMERA_VIEW_POINT_SIZE
    ):
        """
        Create the camera preview view.
        
        Args:
            camera: PinholeCamera to use as the viewpoint
            title: Window title
            scale: Scale factor for window size (camera resolution is often low)
            point_size: Point rendering size
        
        Note:
            Call apply_camera_pose() after adding geometries to set the correct
            camera viewpoint. Open3D requires geometries to be present before
            camera pose can be reliably set.
        """
        # Scale the camera resolution for the window
        scaled_camera = camera.scaled(scale)
        
        super().__init__(
            title=title,
            width=scaled_camera.width,
            height=scaled_camera.height,
            point_size=point_size
        )
        
        # Store reference camera
        self._reference_camera = camera
        self._last_extrinsic: Optional[np.ndarray] = None
        
        # Note: Camera pose is NOT set here because geometries must be added first.
        # Call apply_camera_pose() after adding geometries.
    
    def apply_camera_pose(self):
        """
        Apply the reference camera's pose to the viewport.
        
        This method MUST be called after adding geometries to the view.
        Open3D requires geometries to be present for camera positioning to work correctly.
        """
        camera = self._reference_camera
        
        # front = direction FROM target TO camera (opposite of look direction)
        front = -camera.look_direction
        
        ctr = self._vis.get_view_control()
        ctr.set_lookat(camera.look_at)
        ctr.set_front(front)
        ctr.set_up(camera.up)
        
        # Store initial extrinsic for change detection
        self._last_extrinsic = camera.extrinsic_for_viewport.copy()
    
    @property
    def reference_camera(self) -> PinholeCamera:
        """Get the reference PinholeCamera used to initialize this view."""
        return self._reference_camera
    
    def get_current_camera_pose(
        self,
        check_changed: bool = True
    ) -> Optional[tuple]:
        """
        Extract current camera pose from the viewport.
        
        Args:
            check_changed: If True, only return pose if it changed since last call.
                          If False, always return the current pose.
        
        Returns:
            Tuple of (position, look_at, up) or None if extraction fails
            or (if check_changed=True) the pose hasn't changed.
        """
        try:
            params = self.get_camera_parameters()
            extrinsic = params.extrinsic
            
            # Check if extrinsic has changed (with tolerance)
            if check_changed and self._last_extrinsic is not None:
                if np.allclose(extrinsic, self._last_extrinsic, atol=CAMERA_POSE_TOLERANCE):
                    return None  # No change
            
            self._last_extrinsic = extrinsic.copy()
            
            # Extract rotation and translation from extrinsic (world-to-camera)
            R = extrinsic[:3, :3]
            t = extrinsic[:3, 3]
            
            # Camera position in world coords: -R^T @ t
            position = -R.T @ t
            
            # Camera axes from rotation matrix rows
            # Open3D viewport: row 1 = up, row 2 = backward (forward from viewport extrinsic)
            up = R[1, :]
            look_dir = R[2, :]  # Forward direction
            
            # Compute look_at point (1 unit in front of camera)
            look_at = position + look_dir
            
            return position, look_at, up
            
        except Exception:
            return None
    
    def has_camera_changed(self) -> bool:
        """
        Check if the camera pose has changed since the last check.
        
        Returns:
            True if camera moved, False otherwise
        """
        return self.get_current_camera_pose(check_changed=True) is not None
    
    def create_camera_at_current_pose(
        self,
        resolution: Optional[tuple] = None,
        fov_degrees: Optional[float] = None
    ) -> Optional[PinholeCamera]:
        """
        Create a new PinholeCamera at the current viewport pose.
        
        Args:
            resolution: Resolution for the new camera, defaults to reference camera
            fov_degrees: FOV for the new camera, defaults to reference camera
            
        Returns:
            New PinholeCamera at the current pose, or None if extraction fails
        """
        pose = self.get_current_camera_pose(check_changed=False)
        if pose is None:
            return None
        
        position, look_at, up = pose
        
        return PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=resolution or self._reference_camera.resolution,
            fov_degrees=fov_degrees or self._reference_camera.fov_degrees,
            up_hint=up
        )


