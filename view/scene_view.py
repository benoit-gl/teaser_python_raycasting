"""
SceneView - Main 3D viewport for external scene visualization.

Displays the mesh, point cloud, and camera geometries from an external viewpoint.
Extends BaseView with scene-specific configuration.

Note: Visibility toggle management is handled by the AppController, which maintains
the authoritative mapping of toggle keys to geometry objects. This view focuses
on rendering and camera control.
"""

from typing import List, Optional
import numpy as np
import open3d as o3d

from view.base_view import BaseView
from config import MAIN_WINDOW_WIDTH, MAIN_WINDOW_HEIGHT, POINT_SIZE, LINE_WIDTH, VECTOR_NORM_TOLERANCE


class SceneView(BaseView):
    """
    Main viewport showing the scene from an external perspective.
    
    Features:
    - Displays mesh, point cloud, and camera visualization geometries
    - Configurable initial camera pose
    - Geometry replacement for model switching
    
    Note: Visibility toggles are managed by the controller, not this view.
    
    Example:
        view = SceneView()
        view.add_geometry("mesh", mesh)
        view.add_geometry("points", point_cloud)
        view.add_geometry("camera_frustum", frustum)
        
        view.set_initial_camera(
            position=[0.3, 0.3, 0.5],
            look_at=[0, 0, 0]
        )
    """
    
    def __init__(
        self,
        title: str = "Main View",
        width: int = MAIN_WINDOW_WIDTH,
        height: int = MAIN_WINDOW_HEIGHT,
        point_size: float = POINT_SIZE,
        line_width: float = LINE_WIDTH
    ):
        """
        Create the main scene view.
        
        Args:
            title: Window title
            width: Window width in pixels
            height: Window height in pixels
            point_size: Point rendering size
            line_width: Line rendering width
        """
        super().__init__(
            title=title,
            width=width,
            height=height,
            point_size=point_size,
            line_width=line_width
        )
    
    def set_initial_camera(
        self,
        position: np.ndarray,
        look_at: np.ndarray,
        up: Optional[np.ndarray] = None
    ):
        """
        Set the initial camera pose for this view.
        
        Args:
            position: Camera position in world coordinates
            look_at: Point the camera looks at
            up: Camera up direction (default: [0, 1, 0])
        """
        position = np.asarray(position, dtype=np.float64)
        look_at = np.asarray(look_at, dtype=np.float64)
        up = np.asarray(up if up is not None else [0, 1, 0], dtype=np.float64)
        
        # front = direction FROM target TO camera (opposite of look direction)
        front = position - look_at
        norm = np.linalg.norm(front)
        if norm > VECTOR_NORM_TOLERANCE:
            front = front / norm
        
        self.set_camera_pose(look_at, front, up)
    
    def replace_geometry(
        self,
        name: str,
        new_geometry: o3d.geometry.Geometry3D,
        visible: bool = True
    ) -> bool:
        """
        Replace a geometry with a new one.
        
        Useful for updating meshes when switching models.
        
        Args:
            name: Name of the geometry to replace
            new_geometry: The new geometry
            visible: Whether to add the new geometry as visible
            
        Returns:
            True if replacement was successful
        """
        # Remove old geometry if it exists
        if name in self._geometries:
            old_geom = self._geometries[name]
            self._vis.remove_geometry(old_geom, reset_bounding_box=False)
        
        # Store new geometry
        self._geometries[name] = new_geometry
        
        # Add to visualizer if visible
        if visible:
            return self._vis.add_geometry(new_geometry, reset_bounding_box=False)
        return True


