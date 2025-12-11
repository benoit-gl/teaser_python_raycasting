"""
CameraSyncHandler - Synchronizes camera visualization geometries.

When the user moves the camera in the camera preview view, this handler
updates the camera frustum and marker in the main scene view to match.
"""

from typing import TYPE_CHECKING
import numpy as np

from camera import PinholeCamera
from visualization import CameraGeometries, create_single_camera_geometries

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
            self._controller.camera_geometries and
            self._controller.scene_view is not None and
            self._controller.raycasting_camera is not None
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
        camera_visible = ctrl.scene_state.camera_visible
        camera_geoms = ctrl.camera_geometries
        scene_view = ctrl.scene_view
        raycasting_camera = ctrl.raycasting_camera
        
        # Create temporary camera with new pose
        temp_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=raycasting_camera.resolution,
            fov_degrees=raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Create new geometries using named structure
        new_geoms = create_single_camera_geometries(
            temp_camera, ctrl.frustum_scale, ctrl.marker_scale
        )
        
        # Remove old geometries (only if visible)
        if camera_visible:
            for geom in camera_geoms:
                scene_view.visualizer.remove_geometry(geom, reset_bounding_box=False)
        
        # Update stored geometries using named access
        camera_geoms.frustum = new_geoms.frustum
        camera_geoms.sphere = new_geoms.sphere
        camera_geoms.direction_line = new_geoms.direction_line
        
        # Add new geometries (only if visible)
        if camera_visible:
            for geom in camera_geoms:
                scene_view.visualizer.add_geometry(geom, reset_bounding_box=False)
        
        # Update toggle reference
        ctrl.toggle_geometries['C'] = camera_geoms.as_list()

