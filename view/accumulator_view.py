"""
AccumulatorView - Displays accumulated point cloud snapshots.

Shows all captured snapshots overlapping in a common reference frame,
with support for downsampled display mode and zoom-to-fit functionality.
"""

from typing import List, Optional, Union
import numpy as np
import open3d as o3d

from view.base_view import BaseView
from config import MAIN_WINDOW_WIDTH, MAIN_WINDOW_HEIGHT, POINT_SIZE, PARALLEL_DIRECTION_THRESHOLD


class AccumulatorView(BaseView):
    """
    View showing accumulated point cloud snapshots.
    
    Features:
    - Displays multiple point clouds overlapping
    - Supports dynamic add/remove of clouds
    - Zoom-to-fit functionality to frame all clouds
    - Refresh display based on accumulator state
    
    Example:
        view = AccumulatorView()
        
        # Add a snapshot cloud
        view.add_display_cloud(transformed_cloud)
        
        # Refresh entire display
        view.refresh_display(display_clouds)
        
        # Zoom to fit all clouds
        view.zoom_to_fit(all_points)
    """
    
    def __init__(
        self,
        title: str = "Accumulated Snapshots",
        width: int = MAIN_WINDOW_WIDTH,
        height: int = MAIN_WINDOW_HEIGHT,
        point_size: Optional[float] = None
    ):
        """
        Create the accumulator view.
        
        Args:
            title: Window title
            width: Window width in pixels
            height: Window height in pixels
            point_size: Point rendering size (default: POINT_SIZE / 2)
        """
        super().__init__(
            title=title,
            width=width,
            height=height,
            point_size=point_size if point_size is not None else POINT_SIZE / 2
        )
        
        # Track display geometries separately from named geometries
        # Can be PointCloud or TriangleMesh
        self._display_geometries: List[Union[o3d.geometry.PointCloud, o3d.geometry.TriangleMesh]] = []
    
    @property
    def display_cloud_count(self) -> int:
        """Get the number of display geometries currently shown."""
        return len(self._display_geometries)
    
    def add_display_geometry(
        self,
        geometry: Union[o3d.geometry.PointCloud, o3d.geometry.TriangleMesh],
        reset_bounding_box: bool = False
    ):
        """
        Add a geometry (point cloud or mesh) to the display.
        
        Args:
            geometry: Point cloud or triangle mesh to add
            reset_bounding_box: Whether to reset the view bounding box
        """
        self._display_geometries.append(geometry)
        self._vis.add_geometry(geometry, reset_bounding_box=reset_bounding_box)
    
    def add_display_cloud(
        self,
        cloud: o3d.geometry.PointCloud,
        reset_bounding_box: bool = False
    ):
        """
        Add a point cloud to the display (backward compatibility).
        
        Args:
            cloud: Point cloud to add
            reset_bounding_box: Whether to reset the view bounding box
        """
        self.add_display_geometry(cloud, reset_bounding_box)
    
    def clear_display_geometries(self):
        """Remove all display geometries from the view."""
        for geom in self._display_geometries:
            self._vis.remove_geometry(geom, reset_bounding_box=False)
        self._display_geometries.clear()
    
    def clear_display_clouds(self):
        """Remove all display clouds from the view (backward compatibility)."""
        self.clear_display_geometries()
    
    def refresh_display(
        self,
        geometries: List[Union[o3d.geometry.PointCloud, o3d.geometry.TriangleMesh]]
    ):
        """
        Replace all display geometries with new ones.
        
        Args:
            geometries: List of point clouds or meshes to display
        """
        # Remove old geometries
        self.clear_display_geometries()
        
        # Add new geometries
        for geom in geometries:
            self.add_display_geometry(geom, reset_bounding_box=False)
    
    def zoom_to_fit(self, all_points: np.ndarray):
        """
        Zoom to fit all points in the view.
        
        Adjusts camera orientation to look at the centroid and
        moves camera to fit all points within the viewport.
        
        Args:
            all_points: Nx3 array of all points to fit
        """
        if len(all_points) == 0:
            return
        
        # Get current camera parameters
        ctr = self._vis.get_view_control()
        params = ctr.convert_to_pinhole_camera_parameters()
        extrinsic = params.extrinsic
        intrinsic = params.intrinsic
        
        # Extract current camera position
        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        camera_position = -R.T @ t
        
        # Compute centroid of all points
        center = np.mean(all_points, axis=0)
        
        # Compute new look direction from current position to centroid
        new_look_dir = center - camera_position
        distance_to_center = np.linalg.norm(new_look_dir)
        if distance_to_center < 1e-8:
            return
        new_look_dir = new_look_dir / distance_to_center
        
        # Use Open3D's default up direction as stable reference
        world_up = np.array([0.0, -1.0, 0.0])
        
        # Handle case where look direction is parallel to world up
        up_hint = world_up
        if abs(np.dot(new_look_dir, up_hint)) > PARALLEL_DIRECTION_THRESHOLD:
            up_hint = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(new_look_dir, up_hint)) > PARALLEL_DIRECTION_THRESHOLD:
                up_hint = np.array([1.0, 0.0, 0.0])
        
        # Construct orthonormal basis
        new_right = np.cross(new_look_dir, up_hint)
        new_right = new_right / np.linalg.norm(new_right)
        new_up = np.cross(new_right, new_look_dir)
        new_up = new_up / np.linalg.norm(new_up)
        
        # Ensure new_up is in the same hemisphere as world_up
        if np.dot(new_up, world_up) < 0:
            new_up = -new_up
            new_right = -new_right
        
        # Get viewport dimensions and compute FOV with margin
        width = intrinsic.width
        height = intrinsic.height
        fx = intrinsic.intrinsic_matrix[0, 0]
        fy = intrinsic.intrinsic_matrix[1, 1]
        
        margin_factor = 0.90  # Use 90% of FOV
        fov_h = 2 * np.arctan(width / (2 * fx)) * margin_factor
        fov_v = 2 * np.arctan(height / (2 * fy)) * margin_factor
        
        # Transform points relative to centroid
        new_backward = -new_look_dir
        new_R = np.vstack([new_right, new_up, new_backward])
        points_rel_center = all_points - center
        points_in_look_frame = (new_R @ points_rel_center.T).T
        
        # Compute required distance
        tan_h = np.tan(fov_h / 2)
        tan_v = np.tan(fov_v / 2)
        
        x_coords = points_in_look_frame[:, 0]
        y_coords = points_in_look_frame[:, 1]
        z_coords = points_in_look_frame[:, 2]
        
        required_d_h = z_coords + np.abs(x_coords) / tan_h
        required_d_v = z_coords + np.abs(y_coords) / tan_v
        
        distance = max(np.max(required_d_h), np.max(required_d_v), 0.1)
        
        # Apply camera pose
        front = -new_look_dir
        
        # Reset to establish geometry-based defaults
        self._vis.reset_view_point(True)
        
        # Get default distance after reset
        params_default = ctr.convert_to_pinhole_camera_parameters()
        R_default = params_default.extrinsic[:3, :3]
        t_default = params_default.extrinsic[:3, 3]
        cam_default = -R_default.T @ t_default
        default_distance = np.linalg.norm(cam_default - center)
        
        # Apply orientation
        ctr.set_lookat(center)
        ctr.set_front(front)
        ctr.set_up(new_up)
        
        # Compute and apply zoom
        if default_distance > 1e-8:
            zoom = default_distance / distance
            zoom = np.clip(zoom, 0.01, 2.0)
        else:
            zoom = 0.7
        
        ctr.set_zoom(zoom)


