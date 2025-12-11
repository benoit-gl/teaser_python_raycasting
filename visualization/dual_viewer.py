"""
DualViewer - synchronized dual-window visualization.

Provides a main view (external perspective) and a camera view (from the
raycasting camera's perspective), running simultaneously.
"""

from typing import List, Dict, Callable, Optional
import time
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import (
    BACKGROUND_COLOR,
    MAIN_WINDOW_WIDTH, MAIN_WINDOW_HEIGHT,
    CAMERA_VIEW_SCALE,
    POINT_SIZE, LINE_WIDTH, CAMERA_VIEW_POINT_SIZE
)
from visualization.camera_geometry import create_camera_frustum, create_camera_marker
from registration import register_point_clouds, downsample_point_cloud, DownsampleMethod
from raycasting import MeshRaycaster


class DualViewer:
    """
    Dual-window viewer with synchronized event loop.
    
    Shows two windows simultaneously:
    1. Main View - external perspective of the scene
    2. Camera View - what the raycasting camera sees
    
    Example:
        viewer = DualViewer()
        viewer.set_main_view(
            geometries=[mesh, point_cloud, *camera_geoms],
            toggles={'M': [mesh], 'C': camera_geoms}
        )
        viewer.set_camera_view(camera, [mesh, point_cloud])
        viewer.run()
    """
    
    def __init__(self):
        self._main_view: Optional[o3d.visualization.VisualizerWithKeyCallback] = None
        self._camera_view: Optional[o3d.visualization.VisualizerWithKeyCallback] = None
        self._toggle_states: Dict[str, bool] = {}
        self._toggle_geometries: Dict[str, List] = {}
        self._quit_requested: bool = False
        
        # Camera sync state
        self._raycasting_camera: Optional[PinholeCamera] = None
        self._camera_geometries: List[o3d.geometry.Geometry3D] = []
        self._last_camera_extrinsic: Optional[np.ndarray] = None
        self._frustum_scale: float = 0.02
        self._marker_scale: float = 0.015
        
        # Raycasting state
        self._raycaster: Optional[MeshRaycaster] = None
        self._point_cloud: Optional[o3d.geometry.PointCloud] = None
        
        # Accumulator view - shows all snapshots overlapping
        self._accumulator_view: Optional[o3d.visualization.VisualizerWithKeyCallback] = None
        # Original clouds stored in camera local frame (immutable after creation)
        self._original_clouds: List[o3d.geometry.PointCloud] = []
        # Display clouds (transformed versions shown in visualizer)
        self._display_clouds: List[o3d.geometry.PointCloud] = []
        # Transformation matrices: T[i] transforms cloud i to reference frame (identity for i=0)
        self._cloud_transforms: List[np.ndarray] = []
        self._spawn_counter: int = 0
        
        # Color cycle for snapshot point clouds (skip blue - invisible on dark background)
        self._spawn_colors: List[tuple] = [
            (0.0, 1.0, 1.0),    # Cyan
            (1.0, 0.0, 1.0),    # Magenta
            (1.0, 1.0, 0.0),    # Yellow
            (1.0, 0.0, 0.0),    # Red
            (0.0, 1.0, 0.0),    # Green
        ]
        self._color_names: List[str] = ['Cyan', 'Magenta', 'Yellow', 'Red', 'Green']
        
        # TEASER++ registration voxel size for FPFH features
        self._teaser_voxel_size: float = 0.01
        
        # Downsampled display toggle
        self._show_downsampled: bool = False
        self._downsample_n_samples: int = 2000
        self._current_display_geoms: List[o3d.geometry.PointCloud] = []  # What's currently in visualizer
        
        # Model carousel state
        self._models: List[tuple] = []  # List of (name, mesh) tuples
        self._current_model_index: int = 0
    
    def _get_current_preview_color(self) -> tuple:
        """Get the color that will be used for the next spawn (and shown in live preview)."""
        return self._spawn_colors[self._spawn_counter % len(self._spawn_colors)]
    
    def _get_current_color_name(self) -> str:
        """Get the name of the current preview color."""
        return self._color_names[self._spawn_counter % len(self._color_names)]
    
    def _transform_to_camera_frame(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        camera: PinholeCamera
    ) -> tuple:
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
            camera: PinholeCamera whose frame to transform into
            
        Returns:
            Tuple of (transformed_points, transformed_normals) in camera frame
        """
        # Get world-to-camera transform (4x4 matrix)
        extrinsic = camera.extrinsic_for_raycasting
        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        
        # Transform points: p_cam = R @ p_world + t
        transformed_points = (R @ points.T).T + t
        
        # Normals are direction vectors: only rotate, don't translate
        transformed_normals = (R @ normals.T).T
        
        return transformed_points, transformed_normals
    
    def _apply_transform_to_cloud(
        self,
        original_cloud: o3d.geometry.PointCloud,
        transform: np.ndarray
    ) -> o3d.geometry.PointCloud:
        """
        Apply a 4x4 transformation matrix to create a transformed copy of a point cloud.
        
        Args:
            original_cloud: Source point cloud (not modified)
            transform: 4x4 transformation matrix
            
        Returns:
            New point cloud with transformed points and normals
        """
        result = o3d.geometry.PointCloud(original_cloud)
        result.transform(transform)
        return result
    
    def _update_display_cloud(self, index: int):
        """
        Update a display cloud from its original + transformation matrix.
        
        Args:
            index: Index of the cloud to update
        """
        if index >= len(self._original_clouds):
            return
        
        original = self._original_clouds[index]
        transform = self._cloud_transforms[index]
        display = self._display_clouds[index]
        
        # Get transformed points and normals
        points = np.asarray(original.points)
        normals = np.asarray(original.normals)
        colors = np.asarray(original.colors)
        
        # Apply transformation
        R = transform[:3, :3]
        t = transform[:3, 3]
        transformed_points = (R @ points.T).T + t
        transformed_normals = (R @ normals.T).T
        
        # Update display cloud
        display.points = o3d.utility.Vector3dVector(transformed_points)
        display.normals = o3d.utility.Vector3dVector(transformed_normals)
        display.colors = o3d.utility.Vector3dVector(colors)
        
        # Update visualizer
        if self._accumulator_view is not None:
            # If in downsampled mode, refresh the entire display (merged clouds may have changed)
            if self._show_downsampled:
                # Remove all current geometries
                for geom in self._current_display_geoms:
                    self._accumulator_view.remove_geometry(geom, reset_bounding_box=False)
                self._current_display_geoms.clear()
                
                # Rebuild downsampled display
                n_clouds = len(self._display_clouds)
                if n_clouds == 1:
                    geom = downsample_point_cloud(self._display_clouds[0], self._downsample_n_samples, DownsampleMethod.FPS)
                    self._accumulator_view.add_geometry(geom, reset_bounding_box=False)
                    self._current_display_geoms.append(geom)
                else:
                    # Merge previous clouds (0 to n-2)
                    merged_previous = self._merge_clouds(0, n_clouds - 1)
                    if len(merged_previous.points) > 0:
                        merged_decimated = downsample_point_cloud(merged_previous, self._downsample_n_samples, DownsampleMethod.FPS)
                        merged_decimated.paint_uniform_color((1.0, 1.0, 1.0))  # White
                        self._accumulator_view.add_geometry(merged_decimated, reset_bounding_box=False)
                        self._current_display_geoms.append(merged_decimated)
                    
                    # Add latest cloud (n-1) in its original color
                    latest_cloud = self._display_clouds[n_clouds - 1]
                    self._accumulator_view.add_geometry(latest_cloud, reset_bounding_box=False)
                    self._current_display_geoms.append(latest_cloud)
            else:
                # Full mode: update individual cloud
                if index < len(self._current_display_geoms):
                    old_geom = self._current_display_geoms[index]
                    self._accumulator_view.remove_geometry(old_geom, reset_bounding_box=False)
                    self._accumulator_view.add_geometry(display, reset_bounding_box=False)
                    self._current_display_geoms[index] = display
    
    def set_main_view(
        self,
        geometries: List[o3d.geometry.Geometry3D],
        toggles: Optional[Dict[str, List[o3d.geometry.Geometry3D]]] = None,
        title: str = "Main View",
        width: int = MAIN_WINDOW_WIDTH,
        height: int = MAIN_WINDOW_HEIGHT,
        camera_position: Optional[np.ndarray] = None,
        look_at: Optional[np.ndarray] = None,
        up_hint: Optional[np.ndarray] = None
    ):
        """
        Configure the main view window.
        
        Args:
            geometries: List of all geometries to display
            toggles: Dict mapping key characters to lists of geometries to toggle
                     e.g., {'M': [mesh], 'C': [frustum, marker1, marker2]}
            title: Window title
            width: Window width
            height: Window height
            camera_position: Initial camera position
            look_at: Point for camera to look at
            up_hint: Camera up direction
        """
        self._main_view = o3d.visualization.VisualizerWithKeyCallback()
        self._main_view.create_window(
            window_name=title,
            width=width,
            height=height
        )
        
        # Add all geometries
        for geom in geometries:
            self._main_view.add_geometry(geom)
        
        # Configure render options
        render_opt = self._main_view.get_render_option()
        render_opt.background_color = np.array(BACKGROUND_COLOR)
        render_opt.point_size = POINT_SIZE
        render_opt.line_width = LINE_WIDTH
        
        # Set initial viewport camera position if specified
        if camera_position is not None and look_at is not None:
            self._set_viewport_camera(camera_position, look_at, width, height, up_hint)
        
        # Store toggle configuration (will be registered globally on all windows)
        if toggles:
            for key, geom_list in toggles.items():
                self._setup_toggle(key, geom_list)
        
        # Register all global key callbacks on main view
        self._register_global_callbacks(self._main_view)
    
    def _set_viewport_camera(
        self,
        position: np.ndarray,
        look_at: np.ndarray,
        width: int,
        height: int,
        up_hint: Optional[np.ndarray] = None
    ):
        """Set the main view's camera position and orientation."""
        position = np.asarray(position, dtype=np.float64)
        look_at = np.asarray(look_at, dtype=np.float64)
        up = np.asarray(up_hint if up_hint is not None else [0, 1, 0], dtype=np.float64)
        
        # front = direction FROM target TO camera (opposite of look direction)
        front = position - look_at
        front = front / np.linalg.norm(front)
        
        ctr = self._main_view.get_view_control()
        ctr.set_lookat(look_at)
        ctr.set_front(front)
        ctr.set_up(up)
    
    def _setup_toggle(self, key: str, geometries: List[o3d.geometry.Geometry3D]):
        """Store toggle configuration (actual registration happens in _register_global_callbacks)."""
        group_name = key.upper()
        self._toggle_states[group_name] = True
        self._toggle_geometries[group_name] = geometries
    
    def _spawn_point_cloud_window(self):
        """Re-raycast at 4x resolution and add to accumulator."""
        if self._raycaster is None or self._raycasting_camera is None:
            print("[Spawn] No raycaster or camera available")
            return
        
        # Get current camera pose from camera view (always get current, not just on change)
        pose = self._extract_camera_pose_from_view(check_changed=False)
        if pose is not None:
            position, look_at, up = pose
        else:
            # Fallback to original camera pose if extraction fails
            position = self._raycasting_camera.position
            look_at = self._raycasting_camera.look_at
            up = self._raycasting_camera.up
        
        # Create high-resolution camera (4x resolution = 16x more points)
        original_width, original_height = self._raycasting_camera.resolution
        new_width, new_height = int(original_width * 4), int(original_height * 4)
        
        highres_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=(new_width, new_height),
            fov_degrees=self._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Raycast at high resolution
        print(f"[Spawn] Raycasting at 4x resolution: {original_width}x{original_height} -> {new_width}x{new_height} ({new_width * new_height} rays)...")
        print(f"[Spawn] Camera verification: width={highres_camera.width}, height={highres_camera.height}")
        hit_points, hit_normals = self._raycaster.cast_from_camera(highres_camera)
        
        print(f"[Spawn] Raycast hits: {len(hit_points)}")
        if len(hit_points) == 0:
            print("[Spawn] No hits from raycasting")
            return
        
        # Transform points to camera local frame
        # In camera frame: camera at origin, looking along +Z, up is +Y
        local_points, local_normals = self._transform_to_camera_frame(
            hit_points, hit_normals, highres_camera
        )
        
        print(f"[Spawn] Points stored in camera local frame (camera at origin, +Z forward)")
        
        # Create point cloud with data in camera local frame (this is the immutable original)
        original_cloud = o3d.geometry.PointCloud()
        original_cloud.points = o3d.utility.Vector3dVector(local_points)
        original_cloud.normals = o3d.utility.Vector3dVector(local_normals)
        
        # Apply cycled color
        color = self._get_current_preview_color()
        color_name = self._get_current_color_name()
        original_cloud.paint_uniform_color(color)
        
        self._spawn_counter += 1
        
        # Add to accumulator view (shows all snapshots overlapping)
        self._add_to_accumulator(original_cloud)
        
        original_count = len(self._point_cloud.points) if self._point_cloud is not None else 0
        print(f"[Snapshot] #{self._spawn_counter} ({color_name}): {len(original_cloud.points)} points (original: {original_count}, ratio: {len(original_cloud.points)/max(1, original_count):.1f}x)")
        
        # Update live point cloud to show the NEW next color
        if self._point_cloud is not None:
            self._point_cloud.paint_uniform_color(self._get_current_preview_color())
            if self._main_view is not None:
                self._main_view.update_geometry(self._point_cloud)
            if self._camera_view is not None:
                self._camera_view.update_geometry(self._point_cloud)
    
    def set_camera_geometries(
        self,
        geometries: List[o3d.geometry.Geometry3D],
        frustum_scale: float = 0.02,
        marker_scale: float = 0.015
    ):
        """
        Register camera geometries for syncing with camera view.
        
        When the camera moves in the camera view, these geometries will be
        updated to reflect the new camera pose.
        
        Args:
            geometries: List of camera geometries (frustum + marker)
            frustum_scale: Scale used for frustum creation
            marker_scale: Scale used for marker creation
        """
        self._camera_geometries = geometries
        self._frustum_scale = frustum_scale
        self._marker_scale = marker_scale
    
    def set_raycaster(
        self,
        raycaster: MeshRaycaster,
        point_cloud: o3d.geometry.PointCloud
    ):
        """
        Register raycaster and point cloud for live updates.
        
        When the camera moves in the camera view, the point cloud will be
        re-generated by raycasting from the new camera position.
        
        Args:
            raycaster: MeshRaycaster to use for raycasting
            point_cloud: The point cloud geometry to update
        """
        self._raycaster = raycaster
        self._point_cloud = point_cloud
        
        # Apply the initial preview color
        point_cloud.paint_uniform_color(self._get_current_preview_color())
    
    def set_model_carousel(
        self,
        models: List[tuple],
        current_index: int = 0
    ):
        """
        Register a carousel of models that can be cycled with 'N' key.
        
        Args:
            models: List of (name, mesh) tuples
            current_index: Starting index in the carousel
        """
        self._models = models
        self._current_model_index = current_index
        # Note: F key for model switching is registered via _register_global_callbacks
    
    def _switch_to_next_model(self):
        """Switch to the next model in the carousel."""
        if len(self._models) < 2:
            print("[Model] No carousel configured or only one model available")
            return
        
        # Get current and next model
        old_index = self._current_model_index
        new_index = (old_index + 1) % len(self._models)
        
        old_name, old_mesh = self._models[old_index]
        new_name, new_mesh = self._models[new_index]
        
        self._current_model_index = new_index
        
        # Check if mesh is currently visible
        mesh_visible = self._toggle_states.get('M', True)
        
        # Update main view: remove old mesh, add new mesh
        if self._main_view is not None:
            if mesh_visible:
                self._main_view.remove_geometry(old_mesh, reset_bounding_box=False)
                self._main_view.add_geometry(new_mesh, reset_bounding_box=False)
        
        # Update toggle geometry reference
        if 'M' in self._toggle_geometries:
            self._toggle_geometries['M'] = [new_mesh]
        
        # Update camera view: remove old mesh, add new mesh
        if self._camera_view is not None:
            self._camera_view.remove_geometry(old_mesh, reset_bounding_box=False)
            self._camera_view.add_geometry(new_mesh, reset_bounding_box=False)
        
        # Create new raycaster for the new mesh
        new_raycaster = MeshRaycaster(new_mesh)
        self._raycaster = new_raycaster
        
        # Re-raycast point cloud from current camera pose
        if self._raycasting_camera is not None and self._point_cloud is not None:
            # Get current camera pose
            pose = self._extract_camera_pose_from_view(check_changed=False)
            if pose is not None:
                position, look_at, up = pose
            else:
                position = self._raycasting_camera.position
                look_at = self._raycasting_camera.look_at
                up = self._raycasting_camera.up
            
            # Create camera with current pose
            temp_camera = PinholeCamera(
                position=position,
                look_at=look_at,
                resolution=self._raycasting_camera.resolution,
                fov_degrees=self._raycasting_camera.fov_degrees,
                up_hint=up
            )
            
            # Raycast from current position onto new mesh
            hit_points, hit_normals = new_raycaster.cast_from_camera(temp_camera)
            
            if len(hit_points) > 0:
                self._point_cloud.points = o3d.utility.Vector3dVector(hit_points)
                self._point_cloud.normals = o3d.utility.Vector3dVector(hit_normals)
                self._point_cloud.paint_uniform_color(self._get_current_preview_color())
                
                # Notify visualizers
                if self._main_view is not None:
                    self._main_view.update_geometry(self._point_cloud)
                if self._camera_view is not None:
                    self._camera_view.update_geometry(self._point_cloud)
        
        print(f"[Model] Switched: {old_name} -> {new_name} ({new_index + 1}/{len(self._models)})")

    def set_camera_view(
        self,
        camera: PinholeCamera,
        geometries: List[o3d.geometry.Geometry3D],
        title: str = "Camera View",
        scale: int = CAMERA_VIEW_SCALE
    ):
        """
        Configure the camera view window.
        
        Args:
            camera: PinholeCamera whose viewpoint to use
            geometries: List of geometries to display
            title: Window title
            scale: Scale factor for window size (camera resolution is often low)
        """
        # Create scaled camera for larger window
        scaled_camera = camera.scaled(scale)
        
        # Use VisualizerWithKeyCallback to enable shared key bindings
        self._camera_view = o3d.visualization.VisualizerWithKeyCallback()
        self._camera_view.create_window(
            window_name=title,
            width=scaled_camera.width,
            height=scaled_camera.height
        )
        
        # Add geometries
        for geom in geometries:
            self._camera_view.add_geometry(geom)
        
        # Set camera using lookat/front/up (more reliable than extrinsic matrix)
        # front = direction FROM target TO camera (opposite of look direction)
        front = -camera.look_direction
        
        ctr = self._camera_view.get_view_control()
        ctr.set_lookat(camera.look_at)
        ctr.set_front(front)
        ctr.set_up(camera.up)
        
        # Configure render options
        render_opt = self._camera_view.get_render_option()
        render_opt.background_color = np.array(BACKGROUND_COLOR)
        render_opt.point_size = CAMERA_VIEW_POINT_SIZE
        
        # Store camera for syncing
        self._raycasting_camera = camera
        self._last_camera_extrinsic = camera.extrinsic_for_viewport
        
        # Register global key callbacks (SPACE, F, G work in all windows)
        self._register_global_callbacks(self._camera_view)
    
    def _extract_camera_pose_from_view(self, check_changed: bool = True) -> Optional[tuple]:
        """
        Extract camera position, look_at, and up from the camera view's current pose.
        
        Args:
            check_changed: If True, only return pose if it changed since last call.
                          If False, always return the current pose.
        
        Returns:
            Tuple of (position, look_at, up) or None if extraction fails
        """
        if self._camera_view is None:
            return None
        
        try:
            ctr = self._camera_view.get_view_control()
            params = ctr.convert_to_pinhole_camera_parameters()
            extrinsic = params.extrinsic
            
            # Check if extrinsic has changed (with tolerance)
            if check_changed and self._last_camera_extrinsic is not None:
                if np.allclose(extrinsic, self._last_camera_extrinsic, atol=1e-6):
                    return None  # No change
            
            self._last_camera_extrinsic = extrinsic.copy()
            
            # Extract rotation and translation from extrinsic (world-to-camera)
            R = extrinsic[:3, :3]
            t = extrinsic[:3, 3]
            
            # Camera position in world coords: -R^T @ t
            position = -R.T @ t
            
            # Camera axes from rotation matrix rows
            # Open3D viewport stores the third row as the direction the camera is facing
            # (opposite of standard OpenGL convention where -Z is forward)
            up = R[1, :]
            look_dir = R[2, :]  # Forward direction from viewport extrinsic
            
            # Compute look_at point (1 unit in front of camera)
            look_at = position + look_dir
            
            return position, look_at, up
            
        except Exception as e:
            return None
    
    def _update_camera_geometries(self, position: np.ndarray, look_at: np.ndarray, up: np.ndarray):
        """
        Update the camera placeholder geometries to match a new camera pose.
        
        Args:
            position: New camera position
            look_at: New look-at point
            up: New up direction
        """
        if not self._camera_geometries or self._main_view is None:
            return
        
        # Check if camera geometries are currently visible
        camera_visible = self._toggle_states.get('C', True)
        
        # Create a temporary camera with the new pose
        temp_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=self._raycasting_camera.resolution,
            fov_degrees=self._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Create new geometries
        new_frustum = create_camera_frustum(temp_camera, self._frustum_scale)
        new_markers = create_camera_marker(temp_camera, self._marker_scale)
        
        # Remove old geometries (only if visible)
        if camera_visible:
            for geom in self._camera_geometries:
                self._main_view.remove_geometry(geom, reset_bounding_box=False)
        
        # Update stored geometries
        # Assuming order is: frustum, sphere, line
        if len(self._camera_geometries) >= 3:
            self._camera_geometries[0] = new_frustum
            self._camera_geometries[1] = new_markers[0]  # sphere
            self._camera_geometries[2] = new_markers[1]  # line
        
        # Add new geometries (only if visible)
        if camera_visible:
            for geom in self._camera_geometries:
                self._main_view.add_geometry(geom, reset_bounding_box=False)
        
        # Update toggle group reference
        if 'C' in self._toggle_geometries:
            self._toggle_geometries['C'] = self._camera_geometries
    
    def _update_point_cloud(self, position: np.ndarray, look_at: np.ndarray, up: np.ndarray):
        """
        Re-raycast and update the point cloud from a new camera pose.
        
        Args:
            position: New camera position
            look_at: New look-at point
            up: New up direction
        """
        if self._raycaster is None or self._point_cloud is None:
            return
        if self._main_view is None or self._raycasting_camera is None:
            return
        
        # Create camera with new pose
        new_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=self._raycasting_camera.resolution,
            fov_degrees=self._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Raycast from new position
        hit_points, hit_normals = self._raycaster.cast_from_camera(new_camera)
        
        if len(hit_points) > 0:
            # Update point cloud in-place
            self._point_cloud.points = o3d.utility.Vector3dVector(hit_points)
            self._point_cloud.normals = o3d.utility.Vector3dVector(hit_normals)
            # Use the current preview color (shows what next spawn will be)
            self._point_cloud.paint_uniform_color(self._get_current_preview_color())
            
            # Notify visualizers that geometry changed
            self._main_view.update_geometry(self._point_cloud)
            if self._camera_view is not None:
                self._camera_view.update_geometry(self._point_cloud)
    
    def _create_accumulator_view(self):
        """Create the accumulator viewport that shows all snapshots overlapping."""
        # Use VisualizerWithKeyCallback to enable shared key bindings
        self._accumulator_view = o3d.visualization.VisualizerWithKeyCallback()
        self._accumulator_view.create_window(
            window_name="Accumulated Snapshots",
            width=MAIN_WINDOW_WIDTH,
            height=MAIN_WINDOW_HEIGHT
        )
        
        # Configure render options
        render_opt = self._accumulator_view.get_render_option()
        render_opt.background_color = np.array(BACKGROUND_COLOR)
        render_opt.point_size = POINT_SIZE / 2
        
        # Register global key callbacks (SPACE, F, G work in all windows)
        self._register_global_callbacks(self._accumulator_view)
        
        print("[Accumulator] Viewport created - snapshots will appear here")
    
    def _add_to_accumulator(self, point_cloud: o3d.geometry.PointCloud):
        """
        Add a point cloud to the accumulator view.
        
        Stores:
        - Original cloud (immutable, in camera local frame)
        - Display cloud (transformed copy shown in visualizer)
        - Transformation matrix (initialized to identity)
        """
        if self._accumulator_view is None:
            return
        
        # Store the original cloud (immutable)
        original = o3d.geometry.PointCloud(point_cloud)
        self._original_clouds.append(original)
        
        # Create display cloud (initially same as original, will be transformed)
        display = o3d.geometry.PointCloud(point_cloud)
        self._display_clouds.append(display)
        
        # Initialize transformation matrix to identity
        transform = np.eye(4)
        self._cloud_transforms.append(transform)
        
        # Add to visualizer
        if self._show_downsampled:
            # In downsampled mode, refresh entire display (merged previous + latest)
            # Remove all current geometries
            for geom in self._current_display_geoms:
                self._accumulator_view.remove_geometry(geom, reset_bounding_box=False)
            self._current_display_geoms.clear()
            
            # Rebuild downsampled display
            n_clouds = len(self._display_clouds)
            if n_clouds == 1:
                geom = downsample_point_cloud(self._display_clouds[0], self._downsample_n_samples, DownsampleMethod.FPS)
                self._accumulator_view.add_geometry(geom, reset_bounding_box=False)
                self._current_display_geoms.append(geom)
            else:
                # Merge previous clouds (0 to n-2)
                merged_previous = self._merge_clouds(0, n_clouds - 1)
                if len(merged_previous.points) > 0:
                    merged_decimated = downsample_point_cloud(merged_previous, self._downsample_n_samples, DownsampleMethod.FPS)
                    merged_decimated.paint_uniform_color((1.0, 1.0, 1.0))  # White
                    self._accumulator_view.add_geometry(merged_decimated, reset_bounding_box=False)
                    self._current_display_geoms.append(merged_decimated)
                
                # Add latest cloud (n-1) in its original color
                latest_cloud = self._display_clouds[n_clouds - 1]
                self._accumulator_view.add_geometry(latest_cloud, reset_bounding_box=False)
                self._current_display_geoms.append(latest_cloud)
        else:
            # Full mode: add individual cloud
            self._accumulator_view.add_geometry(display, reset_bounding_box=False)
            self._current_display_geoms.append(display)
        
        # On first addition, auto-zoom to fit the cloud
        if len(self._original_clouds) == 1:
            self._zoom_to_fit_accumulator()
        
        print(f"[Accumulator] Added snapshot #{len(self._original_clouds)} ({len(original.points)} points)")
    
    def _zoom_to_fit_accumulator(self):
        """
        Zoom to fit: re-frame and re-center the cloud points in the accumulator view.
        
        - Without translating the camera, computes centroid of the cloud points;
        - applies 'lookAt' for the viewport camera to the centroid, using the minimal azimuth and elevation changes required to put the camera's forward direction towards the centroid;
        - computes a "virtual" frustum of the camera, based on the current camera viewport dimensions, aspect ratio and FOV, removing 10% of the field of view as margin (5% on each side);
        - moves the camera forward/backward along its view axis until all points fit exactly within the virtual frustum.

        Note: the function does not change the camera's zoom (aperture angle) or roll (tilt angle) - only the elevation and azimuth are adjusted, then its position.
        
        Note: this function is stable; calling it repeatedly will not cause the camera to jitter or drift.
        """
        if self._accumulator_view is None:
            print("[Zoom] Accumulator view not available")
            return
        
        if len(self._display_clouds) == 0:
            print("[Zoom] No snapshots to frame")
            return
        
        # Collect all points from all display clouds
        all_points = []
        for cloud in self._display_clouds:
            points = np.asarray(cloud.points)
            if len(points) > 0:
                all_points.append(points)
        
        if not all_points:
            print("[Zoom] No points in clouds")
            return
        
        all_points = np.vstack(all_points)
        
        # Get current camera parameters from the accumulator view
        ctr = self._accumulator_view.get_view_control()
        params = ctr.convert_to_pinhole_camera_parameters()
        extrinsic = params.extrinsic
        intrinsic = params.intrinsic
        
        # Extract current camera position and orientation
        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        camera_position = -R.T @ t
        
        # Current camera axes (from extrinsic rows)
        # In Open3D viewport convention: row 0 = right, row 1 = up, row 2 = backward (-look_dir)
        current_up = R[1, :]
        current_look_dir = -R[2, :]  # Forward = -backward
        
        print(f"[Zoom DEBUG] === BEFORE ===")
        print(f"[Zoom DEBUG] Camera position: {camera_position}")
        print(f"[Zoom DEBUG] Camera look_dir: {current_look_dir}")
        print(f"[Zoom DEBUG] Camera up: {current_up}")
        print(f"[Zoom DEBUG] Extrinsic R:\n{R}")
        print(f"[Zoom DEBUG] Extrinsic t: {t}")
        
        # Compute centroid of all points - this is where we want to look
        center = np.mean(all_points, axis=0)
        print(f"[Zoom DEBUG] Centroid (lookat target): {center}")
        
        # Step 1: Compute new look direction from current position to centroid
        # This adjusts elevation and azimuth while keeping camera position fixed
        new_look_dir = center - camera_position
        distance_to_center = np.linalg.norm(new_look_dir)
        if distance_to_center < 1e-8:
            print("[Zoom] Camera too close to centroid")
            return
        new_look_dir = new_look_dir / distance_to_center
        
        # Step 2: Compute new camera basis using a fixed world up reference
        # Use Open3D's default up direction [0, -1, 0] as stable reference to prevent flipping
        world_up = np.array([0.0, -1.0, 0.0])
        
        # Handle case where look direction is parallel to world up
        up_hint = world_up
        if abs(np.dot(new_look_dir, up_hint)) > 0.99:
            # Fallback to world Z if look direction is nearly parallel to world up
            up_hint = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(new_look_dir, up_hint)) > 0.99:
                up_hint = np.array([1.0, 0.0, 0.0])
        
        # Construct orthonormal basis: right = look_dir × up_hint, then recompute up
        new_right = np.cross(new_look_dir, up_hint)
        new_right = new_right / np.linalg.norm(new_right)
        new_up = np.cross(new_right, new_look_dir)
        new_up = new_up / np.linalg.norm(new_up)
        
        # Ensure new_up is in the same hemisphere as world_up to prevent view flipping
        if np.dot(new_up, world_up) < 0:
            new_up = -new_up
            new_right = -new_right
        
        print(f"[Zoom DEBUG] New look_dir: {new_look_dir}")
        print(f"[Zoom DEBUG] New up: {new_up}")
        print(f"[Zoom DEBUG] New right: {new_right}")
        
        # Step 3: Get viewport dimensions and compute FOV
        width = intrinsic.width
        height = intrinsic.height
        fx = intrinsic.intrinsic_matrix[0, 0]
        fy = intrinsic.intrinsic_matrix[1, 1]
        
        # Compute field of view (horizontal and vertical) with 10% margin (5% on each side)
        margin_factor = 0.90  # Use only 90% of FOV
        fov_h = 2 * np.arctan(width / (2 * fx)) * margin_factor
        fov_v = 2 * np.arctan(height / (2 * fy)) * margin_factor
        
        print(f"[Zoom DEBUG] Viewport: {width}x{height}, fx={fx:.2f}, fy={fy:.2f}")
        print(f"[Zoom DEBUG] FOV (with margin): h={np.degrees(fov_h):.2f}°, v={np.degrees(fov_v):.2f}°")
        
        # Step 4: Transform all points to camera frame (with new orientation)
        # New extrinsic rotation (backward = -look_dir for OpenGL convention)
        new_backward = -new_look_dir
        new_R = np.vstack([new_right, new_up, new_backward])
        
        # Transform points to camera frame centered at camera position
        points_cam_frame = (new_R @ (all_points - camera_position).T).T
        # points_cam_frame: x = right, y = up, z = backward (negative z = forward)
        
        # Step 5: Compute required distance to fit all points in the virtual frustum
        # Points are at -z (forward is negative z in OpenGL convention)
        # For each point, compute the minimum distance the camera needs to be
        # so that the point fits within the frustum
        
        # Half-angles for frustum planes
        half_fov_h = fov_h / 2
        half_fov_v = fov_v / 2
        tan_h = np.tan(half_fov_h)
        tan_v = np.tan(half_fov_v)
        
        # For each point, compute how far back camera needs to be
        # Point at (x, y, z) in camera frame fits in frustum if:
        #   |x| <= |z| * tan_h  and  |y| <= |z| * tan_v
        # where z < 0 (point is in front of camera)
        # 
        # We need to find camera position along the look direction such that
        # all points fit. Let d be the distance from camera to centroid.
        # Points in camera frame: p_cam = R @ (p_world - cam_pos)
        # where cam_pos = centroid - d * look_dir
        
        # Transform points relative to centroid
        points_rel_center = all_points - center
        points_in_look_frame = (new_R @ points_rel_center.T).T
        # Now points_in_look_frame are relative to centroid, in camera orientation
        # Camera will be at distance d behind centroid (in +z direction in this frame)
        
        # For a point at (x, y, z_rel) relative to center, when camera is at distance d:
        # The point's z in camera frame is: z_rel - d (since camera is at +d on z axis)
        # We need: z_rel - d < 0 (point in front) and |x| <= -(z_rel - d) * tan and |y| <= -(z_rel - d) * tan
        # 
        # Rearranging: d > z_rel + |x|/tan_h  and  d > z_rel + |y|/tan_v
        
        x_coords = points_in_look_frame[:, 0]
        y_coords = points_in_look_frame[:, 1]
        z_coords = points_in_look_frame[:, 2]
        
        # Required distance from centroid for each point to fit
        required_d_h = z_coords + np.abs(x_coords) / tan_h
        required_d_v = z_coords + np.abs(y_coords) / tan_v
        
        # Take maximum to ensure all points fit
        distance = max(np.max(required_d_h), np.max(required_d_v))
        
        print(f"[Zoom DEBUG] Points in look frame - x: [{x_coords.min():.3f}, {x_coords.max():.3f}], y: [{y_coords.min():.3f}, {y_coords.max():.3f}], z: [{z_coords.min():.3f}, {z_coords.max():.3f}]")
        print(f"[Zoom DEBUG] tan_h={tan_h:.4f}, tan_v={tan_v:.4f}")
        print(f"[Zoom DEBUG] max(required_d_h)={np.max(required_d_h):.3f}, max(required_d_v)={np.max(required_d_v):.3f}")
        
        # Ensure minimum distance for numerical stability
        distance = max(distance, 0.1)
        
        print(f"[Zoom DEBUG] Computed distance: {distance:.6f}")
        
        # Step 6: Apply camera pose using ViewControl methods (more reliable than pinhole params)
        # Front is the direction FROM target TO camera (opposite of look direction)
        front = -new_look_dir
        
        print(f"[Zoom DEBUG] === APPLYING VIEW ===")
        print(f"[Zoom DEBUG] set_lookat: {center}")
        print(f"[Zoom DEBUG] set_front: {front}")
        print(f"[Zoom DEBUG] set_up: {new_up}")
        
        # First reset to establish geometry-based defaults
        self._accumulator_view.reset_view_point(True)
        
        # Get default distance after reset (Open3D computes this based on bounding box)
        params_default = ctr.convert_to_pinhole_camera_parameters()
        R_default = params_default.extrinsic[:3, :3]
        t_default = params_default.extrinsic[:3, 3]
        cam_default = -R_default.T @ t_default
        default_distance = np.linalg.norm(cam_default - center)
        
        print(f"[Zoom DEBUG] Default camera pos after reset: {cam_default}")
        print(f"[Zoom DEBUG] Default distance to centroid: {default_distance:.6f}")
        
        # Apply orientation
        ctr.set_lookat(center)
        ctr.set_front(front)
        ctr.set_up(new_up)
        
        # Compute zoom: Open3D's zoom is inversely related to distance
        # zoom=1.0 corresponds to some default distance, zoom<1 = farther, zoom>1 = closer
        # We want camera at 'distance' from center, default is at 'default_distance'
        # Approximate relationship: zoom ≈ default_distance / desired_distance
        if default_distance > 1e-8:
            zoom = default_distance / distance
            zoom = np.clip(zoom, 0.01, 2.0)  # Clamp to reasonable range
        else:
            zoom = 0.7  # Fallback
        
        print(f"[Zoom DEBUG] Computed zoom: {zoom:.4f} (default_dist={default_distance:.4f}, desired_dist={distance:.4f})")
        ctr.set_zoom(zoom)
        
        # Verify final state
        params_after = ctr.convert_to_pinhole_camera_parameters()
        R_after = params_after.extrinsic[:3, :3]
        t_after = params_after.extrinsic[:3, 3]
        cam_after = -R_after.T @ t_after
        final_distance = np.linalg.norm(cam_after - center)
        
        print(f"[Zoom DEBUG] === AFTER (verification) ===")
        print(f"[Zoom DEBUG] Camera position after: {cam_after}")
        print(f"[Zoom DEBUG] Final distance to centroid: {final_distance:.6f}")
        print(f"[Zoom DEBUG] Look direction after: {-R_after[2, :]}")
        
        print(f"[Zoom] Fitted {len(self._display_clouds)} snapshots (center={center}, distance={distance:.3f})")
    
    def _remove_last_snapshot(self):
        """
        Remove the last captured snapshot from the accumulator.
        
        Removes from:
        - Original clouds list
        - Display clouds list  
        - Transformation matrices list
        - Accumulator visualizer
        """
        if len(self._original_clouds) == 0:
            print("[Delete] No snapshots to remove")
            return
        
        # Remove from all lists first
        removed_original = self._original_clouds.pop()
        self._display_clouds.pop()
        self._cloud_transforms.pop()
        
        # Refresh visualizer display
        if self._accumulator_view is not None:
            # Remove all current geometries
            for geom in self._current_display_geoms:
                self._accumulator_view.remove_geometry(geom, reset_bounding_box=False)
            self._current_display_geoms.clear()
            
            # Rebuild display based on current mode
            if self._show_downsampled:
                # Downsampled mode: merge previous clouds, decimate in white, keep latest in original color
                n_clouds = len(self._display_clouds)
                if n_clouds == 0:
                    # No clouds left
                    pass
                elif n_clouds == 1:
                    # Only one cloud: just decimate it
                    geom = downsample_point_cloud(self._display_clouds[0], self._downsample_n_samples, DownsampleMethod.FPS)
                    self._accumulator_view.add_geometry(geom, reset_bounding_box=False)
                    self._current_display_geoms.append(geom)
                else:
                    # Merge previous clouds (0 to n-2)
                    merged_previous = self._merge_clouds(0, n_clouds - 1)
                    if len(merged_previous.points) > 0:
                        merged_decimated = downsample_point_cloud(merged_previous, self._downsample_n_samples, DownsampleMethod.FPS)
                        merged_decimated.paint_uniform_color((1.0, 1.0, 1.0))  # White
                        self._accumulator_view.add_geometry(merged_decimated, reset_bounding_box=False)
                        self._current_display_geoms.append(merged_decimated)
                    
                    # Add latest cloud (n-1) in its original color
                    latest_cloud = self._display_clouds[n_clouds - 1]
                    self._accumulator_view.add_geometry(latest_cloud, reset_bounding_box=False)
                    self._current_display_geoms.append(latest_cloud)
            else:
                # Full mode: add all clouds individually
                for display in self._display_clouds:
                    self._accumulator_view.add_geometry(display, reset_bounding_box=False)
                    self._current_display_geoms.append(display)
        
        # Decrement spawn counter to keep color cycle in sync
        self._spawn_counter = max(0, self._spawn_counter - 1)
        
        # Update live preview color
        if self._point_cloud is not None:
            self._point_cloud.paint_uniform_color(self._get_current_preview_color())
            if self._main_view is not None:
                self._main_view.update_geometry(self._point_cloud)
            if self._camera_view is not None:
                self._camera_view.update_geometry(self._point_cloud)
        
        print(f"[Delete] Removed snapshot #{len(self._original_clouds) + 1} ({len(removed_original.points)} points), {len(self._original_clouds)} remaining")
    
    def _toggle_downsampled_display(self):
        """
        Toggle between full and downsampled point cloud display in the accumulator view.
        
        When downsampled mode is enabled:
        - Merges all previous clouds (0 to n-2) into a single cloud
        - Decimates the merged cloud and displays it in white
        - Keeps the latest cloud (n-1) in its original color
        """
        if self._accumulator_view is None:
            print("[Display] Accumulator view not available")
            return
        
        if len(self._display_clouds) == 0:
            print("[Display] No snapshots to toggle")
            return
        
        # Remove all current geometries
        for geom in self._current_display_geoms:
            self._accumulator_view.remove_geometry(geom, reset_bounding_box=False)
        self._current_display_geoms.clear()
        
        # Toggle the flag
        self._show_downsampled = not self._show_downsampled
        
        if self._show_downsampled:
            # Downsampled mode: merge previous clouds, decimate in white, keep latest in original color
            n_clouds = len(self._display_clouds)
            merged_cloud = self._merge_clouds(0, n_clouds - 1)
            latest_cloud = self._display_clouds[n_clouds - 1]

            if (len(merged_cloud.points) > 0):
                merged_cloud = downsample_point_cloud(merged_cloud, self._downsample_n_samples, DownsampleMethod.FPS)
                merged_cloud.paint_uniform_color((1.0, 1.0, 1.0))  # White
                self._accumulator_view.add_geometry(merged_cloud, reset_bounding_box=False)
                self._current_display_geoms.append(merged_cloud)

            if (len(latest_cloud.points) > 0):
                latest_cloud = downsample_point_cloud(latest_cloud, self._downsample_n_samples, DownsampleMethod.FPS)
                self._accumulator_view.add_geometry(latest_cloud, reset_bounding_box=False)
                self._current_display_geoms.append(latest_cloud)
                        
            total_pts = sum(len(g.points) for g in self._current_display_geoms)
            print(f"[Display] DOWNSAMPLED mode ({total_pts:,} total points)")
        else:
            # Full mode: display all clouds normally
            for display in self._display_clouds:
                self._accumulator_view.add_geometry(display, reset_bounding_box=False)
                self._current_display_geoms.append(display)
            
            total_pts = sum(len(c.points) for c in self._display_clouds)
            print(f"[Display] FULL mode ({total_pts:,} total points)")
    
    def _get_transformed_cloud(self, index: int) -> o3d.geometry.PointCloud:
        """
        Get a point cloud with current transformation applied (for registration).
        
        Args:
            index: Index of the cloud
            
        Returns:
            New point cloud with transformation applied
        """
        original = self._original_clouds[index]
        transform = self._cloud_transforms[index]
        
        result = o3d.geometry.PointCloud(original)
        result.transform(transform)
        return result
    
    def _merge_clouds(self, start_idx: int, end_idx: int) -> o3d.geometry.PointCloud:
        """
        Merge multiple point clouds by combining their transformed points.
        
        Args:
            start_idx: Starting index (inclusive)
            end_idx: Ending index (exclusive)
            
        Returns:
            Merged point cloud containing all points from the specified range
        """
        if start_idx >= end_idx or start_idx < 0 or end_idx > len(self._original_clouds):
            return o3d.geometry.PointCloud()
        
        merged = o3d.geometry.PointCloud()
        all_points = []
        all_normals = []
        all_colors = []
        
        for i in range(start_idx, end_idx):
            transformed = self._get_transformed_cloud(i)
            points = np.asarray(transformed.points)
            normals = np.asarray(transformed.normals)
            colors = np.asarray(transformed.colors)
            
            if len(points) > 0:
                all_points.append(points)
                if len(normals) > 0:
                    all_normals.append(normals)
                if len(colors) > 0:
                    all_colors.append(colors)
        
        if len(all_points) == 0:
            return merged
        
        merged.points = o3d.utility.Vector3dVector(np.vstack(all_points))
        if len(all_normals) > 0 and len(all_normals) == len(all_points):
            merged.normals = o3d.utility.Vector3dVector(np.vstack(all_normals))
        if len(all_colors) > 0 and len(all_colors) == len(all_points):
            merged.colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
        
        return merged
    
    def _perform_teaser_registration(self):
        """
        Perform TEASER++ registration on accumulated point cloud snapshots.
        
        Requires at least 2 snapshots. Registers each new cloud against all
        previously accumulated clouds merged together. Original clouds remain unchanged.
        
        If called multiple times, transformation matrices are updated incrementally:
        T_new = dT @ T_old, where dT is the incremental transform from TEASER++.
        
        Uses the registration module for the actual TEASER++ computation.
        """
        if len(self._original_clouds) < 2:
            print(f"[TEASER++] Need at least 2 snapshots for registration (have {len(self._original_clouds)})")
            return
        
        print("=" * 60)
        print("  TEASER++ REGISTRATION")
        print("=" * 60)
        print(f"[TEASER++] Registering {len(self._original_clouds)} point cloud snapshots...")
        
        voxel_size = self._teaser_voxel_size
        n_samples = 2000
        downsample_method = DownsampleMethod.FPS
        total_time_ms = 0
        
        # Register each cloud (starting from index 1) against all previous clouds merged
        for i in range(1, len(self._original_clouds)):
            original_color = np.asarray(self._original_clouds[i].colors)[0] if len(self._original_clouds[i].colors) > 0 else None
            
            # Merge all previous clouds (0 to i-1) as reference
            ref_cloud = self._merge_clouds(0, i)
            
            if len(ref_cloud.points) == 0:
                print(f"[TEASER++] Warning: No points in merged reference cloud, skipping cloud #{i+1}")
                continue
            
            # Get source cloud with current transformation applied
            src_cloud = self._get_transformed_cloud(i)
            
            print(f"\n[TEASER++] Registering cloud #{i+1} against merged clouds 1-{i} ({len(ref_cloud.points)} reference points)...")
            
            try:
                # Use the registration module
                result = register_point_clouds(
                    ref_cloud=ref_cloud,
                    src_cloud=src_cloud,
                    voxel_size=voxel_size,
                    n_samples=n_samples,
                    downsample_method=downsample_method,
                    verbose=True
                )
                
                total_time_ms += result.solve_time_ms
                
                # Update the transformation matrix: T_new = dT @ T_old
                self._cloud_transforms[i] = result.transform @ self._cloud_transforms[i]
                
                # Update the display cloud from original + new transform
                self._update_display_cloud(i)
                
                # Restore original color
                if original_color is not None:
                    self._display_clouds[i].paint_uniform_color(original_color)
                    if self._accumulator_view is not None:
                        self._accumulator_view.update_geometry(self._display_clouds[i])
                
                print(f"[TEASER++] Cloud #{i+1} registered successfully")
                
            except ValueError as e:
                print(f"[TEASER++] Warning: {e}, skipping cloud #{i+1}")
                continue
        
        print("=" * 60)
        print(f"[TEASER++] Registration complete!")
        print(f"           Total TEASER++ solve time: {total_time_ms:.2f} ms")
        print(f"           Check 'Accumulated Snapshots' window.")
        print("=" * 60)
    
    def _register_global_callbacks(self, vis: o3d.visualization.VisualizerWithKeyCallback):
        """
        Register global key callbacks that work in any window.
        
        All custom callbacks are registered on every visualizer window so the user
        can trigger them from whichever window has focus. Toggle keys (C, M, V)
        affect Main View geometries regardless of which window catches the keypress.
        
        Args:
            vis: The visualizer to register callbacks on
        """
        SPACEBAR_KEY = 32
        Q_KEY = ord('Q')
        X_KEY = ord('X')  # eXchange display mode (full/downsampled)
        F_KEY = ord('F')
        G_KEY = ord('G')
        Z_KEY = ord('Z')
        DELETE_KEY = 261  # GLFW key code for DELETE
        
        # Quit callback - closes all windows gracefully
        def quit_callback(v):
            print("[Quit] Closing all windows...")
            self._quit_requested = True
            return False
        
        # Action callbacks
        def spawn_callback(v):
            self._spawn_point_cloud_window()
            return False
        
        def switch_callback(v):
            self._switch_to_next_model()
            return False
        
        def registration_callback(v):
            self._perform_teaser_registration()
            return False
        
        def delete_callback(v):
            self._remove_last_snapshot()
            return False
        
        def zoom_fit_callback(v):
            self._zoom_to_fit_accumulator()
            return False
        
        def toggle_downsampled_callback(v):
            self._toggle_downsampled_display()
            return False
        
        vis.register_key_callback(Q_KEY, quit_callback)
        vis.register_key_callback(SPACEBAR_KEY, spawn_callback)
        vis.register_key_callback(X_KEY, toggle_downsampled_callback)
        vis.register_key_callback(F_KEY, switch_callback)
        vis.register_key_callback(G_KEY, registration_callback)
        vis.register_key_callback(Z_KEY, zoom_fit_callback)
        vis.register_key_callback(DELETE_KEY, delete_callback)
        
        # Toggle callbacks - always operate on main view geometries
        for key, geom_list in self._toggle_geometries.items():
            key_code = ord(key.upper())
            
            def make_toggle_callback(name, geometries):
                def callback(v):
                    if self._main_view is None:
                        return False
                    self._toggle_states[name] = not self._toggle_states[name]
                    visible = self._toggle_states[name]
                    
                    for geom in geometries:
                        if visible:
                            self._main_view.add_geometry(geom, reset_bounding_box=False)
                        else:
                            self._main_view.remove_geometry(geom, reset_bounding_box=False)
                    
                    self._main_view.update_renderer()
                    print(f"[Toggle] {name}: {'ON' if visible else 'OFF'}")
                    return False
                return callback
            
            vis.register_key_callback(key_code, make_toggle_callback(key, geom_list))
    
    def run(self):
        """
        Run the dual-window visualization.
        
        Both windows are updated in a shared event loop. Closing either
        window will exit.
        """
        if self._main_view is None and self._camera_view is None:
            print("Warning: No views configured")
            return
        
        # Create accumulator view at launch
        self._create_accumulator_view()
        
        self._print_controls()
        
        running = True
        while running and not self._quit_requested:
            # Update camera view
            if self._camera_view is not None:
                if not self._camera_view.poll_events():
                    running = False
                self._camera_view.update_renderer()
                
                # Sync camera geometries and point cloud if camera moved
                if self._raycasting_camera is not None:
                    pose = self._extract_camera_pose_from_view()
                    if pose is not None:
                        position, look_at, up = pose
                        if self._camera_geometries:
                            self._update_camera_geometries(position, look_at, up)
                        if self._raycaster is not None:
                            self._update_point_cloud(position, look_at, up)
            
            # Update main view
            if self._main_view is not None:
                if not self._main_view.poll_events():
                    running = False
                self._main_view.update_renderer()
            
            # Update accumulator view
            if self._accumulator_view is not None:
                if not self._accumulator_view.poll_events():
                    running = False
                self._accumulator_view.update_renderer()
        
        # Clean up
        if self._camera_view is not None:
            self._camera_view.destroy_window()
        if self._main_view is not None:
            self._main_view.destroy_window()
        if self._accumulator_view is not None:
            self._accumulator_view.destroy_window()
            self._original_clouds.clear()
            self._display_clouds.clear()
            self._cloud_transforms.clear()
    
    def _print_controls(self):
        """Print keyboard controls to console."""
        print("\n" + "=" * 60)
        print("  VISUALIZATION")
        print("=" * 60)
        
        if self._camera_view and self._main_view:
            print("  Windows open:")
            print("    1. Camera View - what the raycasting camera sees")
            print("    2. Main View - external view of the scene")
            print("    3. Accumulated Snapshots - all snapshots overlapping (centered+aligned)")
        
        print("-" * 60)
        print("  Controls (work in any window):")
        
        # Toggle controls (affect Main View)
        if self._toggle_states:
            key_labels = {'C': 'camera', 'M': 'mesh', 'V': 'point cloud'}
            for key in sorted(self._toggle_states.keys()):
                label = key_labels.get(key, key.lower())
                print(f"    [{key}] Toggle {label} visibility (Main View)")
        
        # Model switching
        if len(self._models) > 1:
            model_names = [name for name, _ in self._models]
            current_name = self._models[self._current_model_index][0]
            print(f"    [F] Forward to next model (current: {current_name})")
            print(f"        Available: {', '.join(model_names)}")
        
        # Snapshot and registration
        print(f"    [SPACE] Take snapshot (4x resolution, added to accumulator)")
        print(f"    [DEL] Delete last snapshot from accumulator")
        print(f"    [X] eXchange display - toggle full/downsampled clouds in accumulator")
        print(f"    [G] Global registration (TEASER++) on accumulated snapshots")
        print(f"    [Z] Zoom to fit - re-center accumulator view to show all clouds")
        
        # Quit and help
        print("-" * 60)
        print(f"    [Q] Quit (closes all windows)")
        print(f"    [H] Show Open3D built-in hotkeys (in terminal)")
        print("=" * 60)

