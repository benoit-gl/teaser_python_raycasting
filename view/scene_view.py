"""
SceneView - Main 3D viewport for external scene visualization.

Displays the mesh, point cloud, and camera geometries from an external viewpoint.
Extends BaseView with scene-specific configuration.
"""

from typing import List, Optional, Dict
import numpy as np
import open3d as o3d

from view.base_view import BaseView
from config import MAIN_WINDOW_WIDTH, MAIN_WINDOW_HEIGHT, POINT_SIZE, LINE_WIDTH


class SceneView(BaseView):
    """
    Main viewport showing the scene from an external perspective.
    
    Features:
    - Displays mesh, point cloud, and camera visualization geometries
    - Supports visibility toggles for different geometry groups
    - Configurable initial camera pose
    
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
        
        # Track geometry groups for toggle operations
        self._toggle_groups: Dict[str, List[str]] = {}
    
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
        if norm > 1e-8:
            front = front / norm
        
        self.set_camera_pose(look_at, front, up)
    
    def add_toggle_group(self, group_key: str, geometry_names: List[str]):
        """
        Register a group of geometries that can be toggled together.
        
        Args:
            group_key: Key identifier for the group (e.g., 'M' for mesh)
            geometry_names: List of geometry names in this group
        """
        self._toggle_groups[group_key.upper()] = geometry_names
    
    def get_toggle_group(self, group_key: str) -> List[str]:
        """Get geometry names in a toggle group."""
        return self._toggle_groups.get(group_key.upper(), [])
    
    def set_group_visibility(self, group_key: str, visible: bool):
        """
        Set visibility for all geometries in a toggle group.
        
        Args:
            group_key: Key identifier for the group
            visible: Whether the group should be visible
        """
        group_key = group_key.upper()
        if group_key not in self._toggle_groups:
            return
        
        for name in self._toggle_groups[group_key]:
            geom = self.get_geometry(name)
            if geom is not None:
                if visible:
                    self._vis.add_geometry(geom, reset_bounding_box=False)
                else:
                    self._vis.remove_geometry(geom, reset_bounding_box=False)
    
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


