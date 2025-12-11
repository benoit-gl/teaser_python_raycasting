"""
AppController - Main application controller.

Orchestrates the MVC components:
- Initializes and manages models (SceneState, AccumulatorState)
- Initializes and manages views (SceneView, CameraPreviewView, AccumulatorView)
- Runs the event loop
- Handles user input via InputHandler and Commands
- Synchronizes camera state between views
"""

from typing import List, Tuple, Optional, Dict
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import (
    VIEWPORT_CAMERA_POSITION, VIEWPORT_CAMERA_TARGET, VIEWPORT_CAMERA_UP
)
from model import SceneState, AccumulatorState
from view import SceneView, CameraPreviewView, AccumulatorView
from visualization.camera_geometry import create_camera_frustum, create_camera_marker
from visualization.accumulator_display import get_downsampled_display, get_full_display
from raycasting import MeshRaycaster


class AppController:
    """
    Main application controller orchestrating MVC components.
    
    Responsibilities:
    - Initialize and wire models and views
    - Run the synchronized multi-window event loop
    - Handle keyboard input via InputHandler and Commands
    - Synchronize camera state between camera view and main view
    - Coordinate raycasting updates when camera moves
    
    Example:
        controller = AppController()
        controller.initialize(
            models=[("Teapot", teapot_mesh), ("Bunny", bunny_mesh)],
            initial_camera=camera,
            initial_point_cloud=point_cloud
        )
        controller.run()
    """
    
    def __init__(self):
        """Create the controller."""
        # Models
        self._scene_state: SceneState = SceneState()
        self._accumulator_state: AccumulatorState = AccumulatorState()
        
        # Views (created during initialize)
        self._scene_view: Optional[SceneView] = None
        self._camera_view: Optional[CameraPreviewView] = None
        self._accumulator_view: Optional[AccumulatorView] = None
        
        # Input handler (created during initialize, needs views)
        self._input_handler = None
        
        # Runtime state
        self._running: bool = False
        self._quit_requested: bool = False
        
        # Raycasting components
        self._raycaster: Optional[MeshRaycaster] = None
        self._raycasting_camera: Optional[PinholeCamera] = None
        self._point_cloud: Optional[o3d.geometry.PointCloud] = None
        
        # Camera visualization geometries (for syncing)
        self._camera_geometries: List[o3d.geometry.Geometry3D] = []
        self._frustum_scale: float = 0.02
        self._marker_scale: float = 0.015
        
        # Geometry references for toggles
        self._toggle_geometries: Dict[str, List[o3d.geometry.Geometry3D]] = {}
        
        # Display clouds currently in accumulator view
        self._current_display_clouds: List[o3d.geometry.PointCloud] = []
    
    # =========================================================================
    # Initialization
    # =========================================================================
    
    def initialize(
        self,
        models: List[Tuple[str, o3d.geometry.TriangleMesh]],
        initial_camera: PinholeCamera,
        initial_point_cloud: o3d.geometry.PointCloud,
        camera_geometries: List[o3d.geometry.Geometry3D],
        frustum_scale: float = 0.02,
        marker_scale: float = 0.015
    ):
        """
        Initialize the application with models and create views.
        
        Args:
            models: List of (name, mesh) tuples for the model carousel
            initial_camera: PinholeCamera for raycasting
            initial_point_cloud: Initial point cloud from raycasting
            camera_geometries: Camera visualization geometries (frustum + markers)
            frustum_scale: Scale for camera frustum visualization
            marker_scale: Scale for camera marker visualization
        """
        # Set up models
        self._scene_state.set_models(models, current_index=0)
        
        # Store raycasting components
        current_mesh = self._scene_state.current_mesh
        self._raycaster = MeshRaycaster(current_mesh)
        self._raycasting_camera = initial_camera
        self._point_cloud = initial_point_cloud
        self._camera_geometries = camera_geometries
        self._frustum_scale = frustum_scale
        self._marker_scale = marker_scale
        
        # Apply initial preview color to point cloud
        self._point_cloud.paint_uniform_color(
            self._accumulator_state.get_current_preview_color()
        )
        
        # Create views
        self._create_views(current_mesh, camera_geometries)
        
        # Create input handler and register callbacks on all views
        from controller.input_handler import InputHandler
        self._input_handler = InputHandler(self)
        self._register_input_handlers()
        
        # Listen to model changes
        self._scene_state.add_listener(self._on_scene_state_changed)
        self._accumulator_state.add_listener(self._on_accumulator_state_changed)
    
    def _create_views(
        self,
        mesh: o3d.geometry.TriangleMesh,
        camera_geometries: List[o3d.geometry.Geometry3D]
    ):
        """Create and configure the three views."""
        # 1. Main Scene View
        self._scene_view = SceneView(title="Ray Casting - Main View")
        
        # Add geometries
        self._scene_view.add_geometry("mesh", mesh, reset_bounding_box=True)
        self._scene_view.add_geometry("point_cloud", self._point_cloud, reset_bounding_box=False)
        
        # Add camera geometries
        for i, geom in enumerate(camera_geometries):
            self._scene_view.add_geometry(f"camera_{i}", geom, reset_bounding_box=False)
        
        # Set up toggle groups
        self._toggle_geometries['M'] = [mesh]
        self._toggle_geometries['C'] = camera_geometries
        self._toggle_geometries['V'] = [self._point_cloud]
        
        self._scene_view.add_toggle_group('M', ['mesh'])
        self._scene_view.add_toggle_group('V', ['point_cloud'])
        self._scene_view.add_toggle_group('C', [f"camera_{i}" for i in range(len(camera_geometries))])
        
        # Set initial camera position
        self._scene_view.set_initial_camera(
            position=VIEWPORT_CAMERA_POSITION,
            look_at=VIEWPORT_CAMERA_TARGET,
            up=VIEWPORT_CAMERA_UP
        )
        
        # 2. Camera Preview View
        self._camera_view = CameraPreviewView(
            camera=self._raycasting_camera,
            title="Raycasting Camera View"
        )
        self._camera_view.add_geometry("mesh", mesh, reset_bounding_box=True)
        self._camera_view.add_geometry("point_cloud", self._point_cloud, reset_bounding_box=False)
        # Apply camera pose AFTER geometries are added (required by Open3D)
        self._camera_view.apply_camera_pose()
        
        # 3. Accumulator View
        self._accumulator_view = AccumulatorView(title="Accumulated Snapshots")
    
    # =========================================================================
    # Input Handler Registration
    # =========================================================================
    
    def _register_input_handlers(self):
        """Register input handler on all views."""
        views = [self._scene_view, self._camera_view, self._accumulator_view]
        
        for view in views:
            if view is not None:
                self._input_handler.register_on_view(view)
    
    # =========================================================================
    # Model Event Listeners
    # =========================================================================
    
    def _on_scene_state_changed(self, event_type: str, **data):
        """Handle scene state changes."""
        if event_type == 'model_changed':
            self._handle_model_changed(data['old_model'], data['new_model'])
        elif event_type == 'visibility_changed':
            self._handle_visibility_changed(data['key'], data['visible'])
    
    def _on_accumulator_state_changed(self, event_type: str, **data):
        """Handle accumulator state changes."""
        if event_type == 'cloud_added':
            self._handle_cloud_added(data['index'], data['cloud'])
        elif event_type == 'cloud_removed':
            self._handle_cloud_removed()
        elif event_type == 'display_mode_changed':
            self._handle_display_mode_changed(data['show_downsampled'])
        elif event_type == 'registration_complete':
            self._refresh_accumulator_display()
        elif event_type == 'cleared':
            self._refresh_accumulator_display()
    
    def _handle_model_changed(self, old_model, new_model):
        """Handle model switch."""
        if old_model is None or new_model is None:
            return
        
        old_name, old_mesh = old_model
        new_name, new_mesh = new_model
        
        mesh_visible = self._scene_state.mesh_visible
        
        # Update main view
        if mesh_visible:
            self._scene_view.visualizer.remove_geometry(old_mesh, reset_bounding_box=False)
            self._scene_view.visualizer.add_geometry(new_mesh, reset_bounding_box=False)
        self._scene_view._geometries['mesh'] = new_mesh
        self._toggle_geometries['M'] = [new_mesh]
        
        # Update camera view
        self._camera_view.visualizer.remove_geometry(old_mesh, reset_bounding_box=False)
        self._camera_view.visualizer.add_geometry(new_mesh, reset_bounding_box=False)
        
        # Create new raycaster
        self._raycaster = MeshRaycaster(new_mesh)
        
        # Re-raycast point cloud
        self._update_point_cloud_from_camera()
        
        print(f"[Model] Switched: {old_name} -> {new_name}")
    
    def _handle_visibility_changed(self, key: str, visible: bool):
        """Handle visibility toggle."""
        if key not in self._toggle_geometries:
            return
        
        for geom in self._toggle_geometries[key]:
            if visible:
                self._scene_view.visualizer.add_geometry(geom, reset_bounding_box=False)
            else:
                self._scene_view.visualizer.remove_geometry(geom, reset_bounding_box=False)
        
        self._scene_view.visualizer.update_renderer()
    
    def _handle_cloud_added(self, index: int, cloud: o3d.geometry.PointCloud):
        """Handle new cloud added to accumulator."""
        if self._accumulator_state.show_downsampled:
            self._refresh_accumulator_display()
        else:
            display = self._accumulator_state.get_transformed_cloud(index)
            self._accumulator_view.add_display_cloud(display, reset_bounding_box=False)
            self._current_display_clouds.append(display)
        
        # Auto-zoom on first cloud
        if self._accumulator_state.num_clouds == 1:
            all_points = self._accumulator_state.get_all_points()
            if len(all_points) > 0:
                self._accumulator_view.zoom_to_fit(all_points)
    
    def _handle_cloud_removed(self):
        """Handle cloud removed from accumulator."""
        self._refresh_accumulator_display()
    
    def _handle_display_mode_changed(self, show_downsampled: bool):
        """Handle display mode toggle."""
        self._refresh_accumulator_display()
        
        total_pts = sum(len(c.points) for c in self._current_display_clouds)
        mode = "DOWNSAMPLED" if show_downsampled else "FULL"
        print(f"[Display] {mode} mode ({total_pts:,} total points)")
    
    def _refresh_accumulator_display(self):
        """Refresh the accumulator view with current clouds."""
        if self._accumulator_state.show_downsampled:
            clouds = get_downsampled_display(self._accumulator_state)
        else:
            clouds = get_full_display(self._accumulator_state)
        
        self._accumulator_view.refresh_display(clouds)
        self._current_display_clouds = clouds
    
    # =========================================================================
    # Camera Synchronization
    # =========================================================================
    
    def _sync_camera(self):
        """Sync camera state between camera view and main view."""
        if self._camera_view is None or self._raycasting_camera is None:
            return
        
        # Check if camera moved
        pose = self._camera_view.get_current_camera_pose(check_changed=True)
        if pose is None:
            return  # No change
        
        position, look_at, up = pose
        
        # Update camera geometries in main view
        self._update_camera_geometries(position, look_at, up)
        
        # Update point cloud from new camera position
        self._update_point_cloud_from_camera(position, look_at, up)
    
    def _update_camera_geometries(
        self,
        position: np.ndarray,
        look_at: np.ndarray,
        up: np.ndarray
    ):
        """Update camera visualization geometries in main view."""
        if not self._camera_geometries or self._scene_view is None:
            return
        
        camera_visible = self._scene_state.camera_visible
        
        # Create temporary camera with new pose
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
        
        # Remove old geometries
        if camera_visible:
            for geom in self._camera_geometries:
                self._scene_view.visualizer.remove_geometry(geom, reset_bounding_box=False)
        
        # Update stored geometries
        if len(self._camera_geometries) >= 3:
            self._camera_geometries[0] = new_frustum
            self._camera_geometries[1] = new_markers[0]  # sphere
            self._camera_geometries[2] = new_markers[1]  # line
        
        # Add new geometries
        if camera_visible:
            for geom in self._camera_geometries:
                self._scene_view.visualizer.add_geometry(geom, reset_bounding_box=False)
        
        # Update toggle reference
        self._toggle_geometries['C'] = self._camera_geometries
    
    def _update_point_cloud_from_camera(
        self,
        position: Optional[np.ndarray] = None,
        look_at: Optional[np.ndarray] = None,
        up: Optional[np.ndarray] = None
    ):
        """Re-raycast point cloud from camera position."""
        if self._raycaster is None or self._point_cloud is None:
            return
        
        # Get pose if not provided
        if position is None:
            pose = self._camera_view.get_current_camera_pose(check_changed=False)
            if pose is not None:
                position, look_at, up = pose
            else:
                position = self._raycasting_camera.position
                look_at = self._raycasting_camera.look_at
                up = self._raycasting_camera.up
        
        # Create camera with current pose
        new_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=self._raycasting_camera.resolution,
            fov_degrees=self._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Raycast
        hit_points, hit_normals = self._raycaster.cast_from_camera(new_camera)
        
        if len(hit_points) > 0:
            self._point_cloud.points = o3d.utility.Vector3dVector(hit_points)
            self._point_cloud.normals = o3d.utility.Vector3dVector(hit_normals)
            self._point_cloud.paint_uniform_color(
                self._accumulator_state.get_current_preview_color()
            )
            
            # Update views
            self._scene_view.update_geometry_direct(self._point_cloud)
            self._camera_view.update_geometry_direct(self._point_cloud)
    
    def _update_preview_color(self):
        """Update the live point cloud preview color."""
        if self._point_cloud is not None:
            self._point_cloud.paint_uniform_color(
                self._accumulator_state.get_current_preview_color()
            )
            self._scene_view.update_geometry_direct(self._point_cloud)
            self._camera_view.update_geometry_direct(self._point_cloud)
    
    # =========================================================================
    # Event Loop
    # =========================================================================
    
    def run(self):
        """
        Run the application event loop.
        
        Polls events on all three views, synchronizes camera state,
        and updates renderers each frame.
        """
        if self._scene_view is None:
            print("Warning: Views not initialized. Call initialize() first.")
            return
        
        self._print_controls()
        
        self._running = True
        self._quit_requested = False
        
        while self._running and not self._quit_requested:
            # Poll events on all views
            if not self._camera_view.poll_events():
                self._running = False
            self._camera_view.update_renderer()
            
            if not self._scene_view.poll_events():
                self._running = False
            self._scene_view.update_renderer()
            
            if not self._accumulator_view.poll_events():
                self._running = False
            self._accumulator_view.update_renderer()
            
            # Sync camera state
            self._sync_camera()
        
        # Cleanup
        self._cleanup()
    
    def _cleanup(self):
        """Clean up resources."""
        if self._scene_view is not None:
            self._scene_view.destroy()
        if self._camera_view is not None:
            self._camera_view.destroy()
        if self._accumulator_view is not None:
            self._accumulator_view.destroy()
        
        self._accumulator_state.clear()
    
    def _print_controls(self):
        """Print keyboard controls to console."""
        from controller.input_handler import InputHandler
        
        print("\n" + "=" * 60)
        print("  VISUALIZATION (MVC Controller)")
        print("=" * 60)
        print("  Windows open:")
        print("    1. Camera View - what the raycasting camera sees")
        print("    2. Main View - external view of the scene")
        print("    3. Accumulated Snapshots - all snapshots overlapping")
        print("-" * 60)
        print("  Controls (work in any window):")
        
        # Get key help from InputHandler
        key_help = InputHandler.get_key_help()
        
        # Group controls for better display
        toggle_keys = ['M', 'C', 'V']
        action_keys = ['SPACE', 'DEL', 'X', 'G', 'Z']
        nav_keys = ['F']
        system_keys = ['Q']
        
        # Print toggle controls
        for key in toggle_keys:
            if key in key_help:
                print(f"    [{key}] {key_help[key]}")
        
        # Print navigation (model switch)
        if self._scene_state.model_count > 1:
            names = [name for name, _ in self._scene_state.models]
            current = self._scene_state.current_model_name
            print(f"    [F] Forward to next model (current: {current})")
            print(f"        Available: {', '.join(names)}")
        
        # Print action controls
        for key in action_keys:
            if key in key_help:
                print(f"    [{key}] {key_help[key]}")
        
        print("-" * 60)
        
        # Print system controls
        for key in system_keys:
            if key in key_help:
                print(f"    [{key}] {key_help[key]}")
        
        print("=" * 60)


