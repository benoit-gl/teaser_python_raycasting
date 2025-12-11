"""
CameraSyncHandler - Synchronizes camera visualization geometries.

When the user moves the camera in the camera preview view, this handler
updates the camera frustum and marker in the main scene view to match.
"""

from typing import TYPE_CHECKING, List, Optional
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from visualization.camera_geometry import create_camera_frustum, create_camera_marker

if TYPE_CHECKING:
    from controller.app_controller import AppController


class CameraSyncHandler:
    """
    Handles synchronization of camera visualization geometries.
    
    When the camera pose changes in the camera preview view, this handler:
    1. Creates new frustum and marker geometries at the new pose
    2. Removes old geometries from the scene view
    3. Adds new geometries to the scene view
    4. Updates toggle group references
    
    Example:
        handler = CameraSyncHandler(controller)
        
        # In event loop:
        if camera_moved:
            handler.update(position, look_at, up)
    """
    
    def __init__(self, controller: 'AppController'):
        """
        Initialize the camera sync handler.
        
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
            self._controller._camera_geometries and
            self._controller._scene_view is not None and
            self._controller._raycasting_camera is not None
        )
    
    def update(
        self,
        position: np.ndarray,
        look_at: np.ndarray,
        up: np.ndarray
    ) -> None:
        """
        Update camera visualization geometries to match a new pose.
        
        Args:
            position: New camera position in world coordinates
            look_at: New look-at point
            up: New up direction
        """
        if not self.can_update():
            return
        
        ctrl = self._controller
        camera_visible = ctrl._scene_state.camera_visible
        
        # Create temporary camera with new pose
        temp_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=ctrl._raycasting_camera.resolution,
            fov_degrees=ctrl._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Create new geometries
        new_frustum = create_camera_frustum(temp_camera, ctrl._frustum_scale)
        new_markers = create_camera_marker(temp_camera, ctrl._marker_scale)
        
        # Remove old geometries (only if visible)
        if camera_visible:
            for geom in ctrl._camera_geometries:
                ctrl._scene_view.visualizer.remove_geometry(geom, reset_bounding_box=False)
        
        # Update stored geometries
        if len(ctrl._camera_geometries) >= 3:
            ctrl._camera_geometries[0] = new_frustum
            ctrl._camera_geometries[1] = new_markers[0]  # sphere
            ctrl._camera_geometries[2] = new_markers[1]  # line
        
        # Add new geometries (only if visible)
        if camera_visible:
            for geom in ctrl._camera_geometries:
                ctrl._scene_view.visualizer.add_geometry(geom, reset_bounding_box=False)
        
        # Update toggle reference
        ctrl._toggle_geometries['C'] = ctrl._camera_geometries

