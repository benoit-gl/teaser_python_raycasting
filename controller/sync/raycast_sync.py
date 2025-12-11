"""
RaycastSyncHandler - Re-raycasts point cloud when camera moves.

When the user moves the camera in the camera preview view, this handler
re-raycasts the point cloud to show what the camera would see at that pose.
"""

from typing import TYPE_CHECKING, Optional
import numpy as np
import open3d as o3d

from camera import PinholeCamera

if TYPE_CHECKING:
    from controller.app_controller import AppController


class RaycastSyncHandler:
    """
    Handles re-raycasting of point cloud when camera moves.
    
    When the camera pose changes, this handler:
    1. Creates a new camera at the updated pose
    2. Raycasts from that position to generate new hit points
    3. Updates the point cloud geometry with the new points
    4. Applies the current preview color
    5. Notifies both scene and camera views of the geometry change
    
    Example:
        handler = RaycastSyncHandler(controller)
        
        # In event loop:
        if camera_moved:
            handler.update(position, look_at, up)
        
        # Or update without explicit pose (uses camera view's current pose):
        handler.update()
    """
    
    def __init__(self, controller: 'AppController'):
        """
        Initialize the raycast sync handler.
        
        Args:
            controller: The application controller
        """
        self._controller = controller
    
    @property
    def controller(self) -> 'AppController':
        """Get the controller reference."""
        return self._controller
    
    def can_update(self) -> bool:
        """Check if the handler can perform updates."""
        return (
            self._controller._raycaster is not None and
            self._controller._point_cloud is not None and
            self._controller._scene_view is not None and
            self._controller._camera_view is not None and
            self._controller._raycasting_camera is not None
        )
    
    def update(
        self,
        position: Optional[np.ndarray] = None,
        look_at: Optional[np.ndarray] = None,
        up: Optional[np.ndarray] = None
    ) -> None:
        """
        Re-raycast point cloud from the specified or current camera pose.
        
        If position/look_at/up are not provided, extracts the current pose
        from the camera view.
        
        Args:
            position: Camera position (optional)
            look_at: Look-at point (optional)
            up: Up direction (optional)
        """
        if not self.can_update():
            return
        
        ctrl = self._controller
        
        # Get pose if not provided
        if position is None:
            pose = ctrl._camera_view.get_current_camera_pose(check_changed=False)
            if pose is not None:
                position, look_at, up = pose
            else:
                position = ctrl._raycasting_camera.position
                look_at = ctrl._raycasting_camera.look_at
                up = ctrl._raycasting_camera.up
        
        # Create camera with current pose
        new_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=ctrl._raycasting_camera.resolution,
            fov_degrees=ctrl._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Raycast
        hit_points, hit_normals = ctrl._raycaster.cast_from_camera(new_camera)
        
        if len(hit_points) > 0:
            # Update point cloud data
            ctrl._point_cloud.points = o3d.utility.Vector3dVector(hit_points)
            ctrl._point_cloud.normals = o3d.utility.Vector3dVector(hit_normals)
            ctrl._point_cloud.paint_uniform_color(
                ctrl._accumulator_state.get_current_preview_color()
            )
            
            # Notify views of geometry change
            ctrl._scene_view.update_geometry_direct(ctrl._point_cloud)
            ctrl._camera_view.update_geometry_direct(ctrl._point_cloud)
    
    def update_color_only(self) -> None:
        """
        Update only the point cloud color without re-raycasting.
        
        Called when the preview color changes (after spawn/delete).
        """
        ctrl = self._controller
        
        if ctrl._point_cloud is not None:
            ctrl._point_cloud.paint_uniform_color(
                ctrl._accumulator_state.get_current_preview_color()
            )
            
            if ctrl._scene_view is not None:
                ctrl._scene_view.update_geometry_direct(ctrl._point_cloud)
            if ctrl._camera_view is not None:
                ctrl._camera_view.update_geometry_direct(ctrl._point_cloud)

