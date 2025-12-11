"""
AppController - Main application controller.

Orchestrates the MVC components:
- Initializes and manages models (SceneState, AccumulatorState)
- Initializes and manages views (SceneView, CameraPreviewView, AccumulatorView)
- Runs the event loop
- Handles user input via InputHandler and Commands
- Synchronizes camera state between views
- Creates and manages services (RegistrationService)
"""

from typing import List, Tuple, Optional, Dict, Union
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import (
    VIEWPORT_CAMERA_POSITION, VIEWPORT_CAMERA_TARGET, VIEWPORT_CAMERA_UP,
    TEASER_VOXEL_SIZE, TEASER_DOWNSAMPLE_SAMPLES,
    RAYCASTING_STRATEGY
)
from model import SceneState, AccumulatorState, DisplayMode
from view import SceneView, CameraPreviewView, AccumulatorView
from visualization import CameraGeometries, get_downsampled_display, get_full_display, get_hybrid_display, get_mesh_display
from raycasting import MeshRaycaster
from controller.services import RegistrationService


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
        
        # Services (created here, used by commands)
        self._registration_service: RegistrationService = RegistrationService(
            voxel_size=TEASER_VOXEL_SIZE,
            n_samples=TEASER_DOWNSAMPLE_SAMPLES
        )
        
        # Views (created during initialize)
        self._scene_view: Optional[SceneView] = None
        self._camera_view: Optional[CameraPreviewView] = None
        self._accumulator_view: Optional[AccumulatorView] = None
        
        # Input handler (created during initialize, needs views)
        self._input_handler = None
        
        # Sync handlers (created during initialize)
        self._camera_sync = None
        self._raycast_sync = None
        
        # Runtime state
        self._running: bool = False
        self._quit_requested: bool = False
        
        # Raycasting components
        self._raycaster: Optional[MeshRaycaster] = None
        self._raycasting_camera: Optional[PinholeCamera] = None
        self._point_cloud: Optional[o3d.geometry.PointCloud] = None
        
        # Camera visualization geometries (for syncing)
        self._camera_geometries: Optional[CameraGeometries] = None
        self._frustum_scale: float = 0.02
        self._marker_scale: float = 0.015
        
        # Toggle geometry management (single source of truth)
        # Maps toggle keys ('M', 'C', 'V') to lists of geometry objects
        # The controller owns this mapping and handles all visibility changes
        self._toggle_geometries: Dict[str, List[o3d.geometry.Geometry3D]] = {}
        
        # Display geometries currently in accumulator view (can be clouds or meshes)
        self._current_display_geometries: List[Union[o3d.geometry.PointCloud, o3d.geometry.TriangleMesh]] = []
        
        # Raycasting strategy (initialized from config, can be changed at runtime)
        self._raycasting_strategy: str = RAYCASTING_STRATEGY
    
    # =========================================================================
    # Public Properties (Accessors)
    # =========================================================================
    
    @property
    def scene_state(self) -> SceneState:
        """Get the scene state model."""
        return self._scene_state
    
    @property
    def accumulator_state(self) -> AccumulatorState:
        """Get the accumulator state model."""
        return self._accumulator_state
    
    @property
    def scene_view(self) -> Optional[SceneView]:
        """Get the main scene view."""
        return self._scene_view
    
    @property
    def camera_view(self) -> Optional[CameraPreviewView]:
        """Get the camera preview view."""
        return self._camera_view
    
    @property
    def accumulator_view(self) -> Optional[AccumulatorView]:
        """Get the accumulator view."""
        return self._accumulator_view
    
    @property
    def raycaster(self) -> Optional[MeshRaycaster]:
        """Get the mesh raycaster."""
        return self._raycaster
    
    @property
    def raycasting_camera(self) -> Optional[PinholeCamera]:
        """Get the raycasting camera."""
        return self._raycasting_camera
    
    @property
    def point_cloud(self) -> Optional[o3d.geometry.PointCloud]:
        """Get the current point cloud."""
        return self._point_cloud
    
    @property
    def camera_geometries(self) -> Optional[CameraGeometries]:
        """Get the camera visualization geometries."""
        return self._camera_geometries
    
    @property
    def frustum_scale(self) -> float:
        """Get the frustum visualization scale."""
        return self._frustum_scale
    
    @property
    def marker_scale(self) -> float:
        """Get the marker visualization scale."""
        return self._marker_scale
    
    @property
    def toggle_geometries(self) -> Dict[str, List[o3d.geometry.Geometry3D]]:
        """Get the toggle geometries dictionary."""
        return self._toggle_geometries
    
    @property
    def registration_service(self) -> RegistrationService:
        """Get the registration service."""
        return self._registration_service
    
    @property
    def quit_requested(self) -> bool:
        """Check if quit has been requested."""
        return self._quit_requested
    
    @quit_requested.setter
    def quit_requested(self, value: bool):
        """Set the quit requested flag."""
        self._quit_requested = value
    
    @property
    def raycasting_strategy(self) -> str:
        """Get the current raycasting strategy ('viewport' or 'starburst')."""
        return self._raycasting_strategy
    
    @raycasting_strategy.setter
    def raycasting_strategy(self, value: str):
        """Set the raycasting strategy."""
        self._raycasting_strategy = value
    
    def update_preview_color(self):
        """Update the live point cloud preview color. Public interface for commands."""
        self._update_preview_color()
    
    # =========================================================================
    # Initialization
    # =========================================================================
    
    def initialize(
        self,
        models: List[Tuple[str, o3d.geometry.TriangleMesh]],
        initial_camera: PinholeCamera,
        initial_point_cloud: o3d.geometry.PointCloud,
        camera_geometries: CameraGeometries,
        frustum_scale: float = 0.02,
        marker_scale: float = 0.015
    ):
        """
        Initialize the application with models and create views.
        
        Args:
            models: List of (name, mesh) tuples for the model carousel
            initial_camera: PinholeCamera for raycasting
            initial_point_cloud: Initial point cloud from raycasting
            camera_geometries: Camera visualization geometries (named structure)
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
            self._accumulator_state.preview_color
        )
        
        # Create views
        self._create_views(current_mesh, camera_geometries)
        
        # Create input handler and register callbacks on all views
        from controller.input_handler import InputHandler
        self._input_handler = InputHandler(self, self._registration_service)
        self._register_input_handlers()
        
        # Create sync handlers
        from controller.sync import CameraSyncHandler, RaycastSyncHandler
        self._camera_sync = CameraSyncHandler(self)
        self._raycast_sync = RaycastSyncHandler(self)
        
        # Listen to model changes
        self._scene_state.add_listener(self._on_scene_state_changed)
        self._accumulator_state.add_listener(self._on_accumulator_state_changed)
    
    def _create_views(
        self,
        mesh: o3d.geometry.TriangleMesh,
        camera_geometries: CameraGeometries
    ):
        """Create and configure the three views."""
        # 1. Main Scene View
        self._scene_view = SceneView(title="Ray Casting - Main View")
        
        # Add geometries
        self._scene_view.add_geometry("mesh", mesh, reset_bounding_box=True)
        self._scene_view.add_geometry("point_cloud", self._point_cloud, reset_bounding_box=False)
        
        # Add camera geometries using named access
        self._scene_view.add_geometry("camera_frustum", camera_geometries.frustum, reset_bounding_box=False)
        self._scene_view.add_geometry("camera_sphere", camera_geometries.sphere, reset_bounding_box=False)
        self._scene_view.add_geometry("camera_line", camera_geometries.direction_line, reset_bounding_box=False)
        
        # Set up toggle groups (controller owns toggle management)
        # 'M' = mesh, 'C' = camera geometries, 'V' = point cloud
        self._toggle_geometries['M'] = [mesh]
        self._toggle_geometries['C'] = list(camera_geometries)
        self._toggle_geometries['V'] = [self._point_cloud]
        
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
            # Support both old format (is_downsampled_mode) and new format (display_mode)
            if 'display_mode' in data:
                self._handle_display_mode_changed(data['display_mode'])
            elif 'is_downsampled_mode' in data:
                # Backward compatibility
                mode = DisplayMode.DOWNSAMPLED if data['is_downsampled_mode'] else DisplayMode.FULL
                self._handle_display_mode_changed(mode)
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
            self._scene_view.remove_geometry_direct(old_mesh, reset_bounding_box=False)
            self._scene_view.add_geometry_direct(new_mesh, reset_bounding_box=False)
        self._scene_view.set_geometry_reference('mesh', new_mesh)
        self._toggle_geometries['M'] = [new_mesh]
        
        # Update camera view
        self._camera_view.remove_geometry_direct(old_mesh, reset_bounding_box=False)
        self._camera_view.add_geometry_direct(new_mesh, reset_bounding_box=False)
        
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
                self._scene_view.add_geometry_direct(geom, reset_bounding_box=False)
            else:
                self._scene_view.remove_geometry_direct(geom, reset_bounding_box=False)
        
        self._scene_view.update_renderer()
    
    def _handle_cloud_added(self, index: int, cloud: o3d.geometry.PointCloud):
        """Handle new cloud added to accumulator."""
        # If in downsampled or mesh mode, refresh entire display
        if self._accumulator_state.display_mode != DisplayMode.FULL:
            self._refresh_accumulator_display()
        else:
            display = self._accumulator_state.get_transformed_cloud(index)
            self._accumulator_view.add_display_geometry(display, reset_bounding_box=False)
            self._current_display_geometries.append(display)
        
        # Auto-zoom on first cloud
        if self._accumulator_state.num_clouds == 1:
            all_points = self._accumulator_state.get_all_points()
            if len(all_points) > 0:
                self._accumulator_view.zoom_to_fit(all_points)
    
    def _handle_cloud_removed(self):
        """Handle cloud removed from accumulator."""
        self._refresh_accumulator_display()
    
    def _handle_display_mode_changed(self, display_mode: DisplayMode):
        """Handle display mode change."""
        self._refresh_accumulator_display()
        
        mode_name = display_mode.value.upper()
        if display_mode == DisplayMode.MESH:
            total_faces = sum(len(m.triangles) for m in self._current_display_geometries if isinstance(m, o3d.geometry.TriangleMesh))
            print(f"[Display] {mode_name} mode ({total_faces:,} total faces)")
        elif display_mode == DisplayMode.HYBRID:
            total_faces = sum(len(m.triangles) for m in self._current_display_geometries if isinstance(m, o3d.geometry.TriangleMesh))
            total_pts = sum(len(c.points) for c in self._current_display_geometries if isinstance(c, o3d.geometry.PointCloud))
            if total_faces > 0 and total_pts > 0:
                print(f"[Display] {mode_name} mode ({total_faces:,} faces, {total_pts:,} points)")
            elif total_faces > 0:
                print(f"[Display] {mode_name} mode ({total_faces:,} faces)")
            else:
                print(f"[Display] {mode_name} mode ({total_pts:,} points)")
        else:
            total_pts = sum(len(c.points) for c in self._current_display_geometries if isinstance(c, o3d.geometry.PointCloud))
            print(f"[Display] {mode_name} mode ({total_pts:,} total points)")
    
    def _refresh_accumulator_display(self):
        """Refresh the accumulator view with current display mode."""
        display_mode = self._accumulator_state.display_mode
        reference_mesh = self._scene_state.current_mesh
        
        if display_mode == DisplayMode.MESH:
            # Get current model mesh to copy its appearance
            geometries = get_mesh_display(self._accumulator_state, reference_mesh=reference_mesh)
        elif display_mode == DisplayMode.HYBRID:
            # Hybrid: mesh of all except last, plus last as point cloud
            geometries = get_hybrid_display(self._accumulator_state, reference_mesh=reference_mesh)
        elif display_mode == DisplayMode.DOWNSAMPLED:
            geometries = get_downsampled_display(self._accumulator_state)
        else:  # DisplayMode.FULL
            geometries = get_full_display(self._accumulator_state)
        
        self._accumulator_view.refresh_display(geometries)
        self._current_display_geometries = geometries
    
    # =========================================================================
    # Camera Synchronization (delegated to sync handlers)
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
        
        # Delegate to sync handlers
        if self._camera_sync is not None:
            self._camera_sync.update(position, look_at, up)
        if self._raycast_sync is not None:
            self._raycast_sync.update(position, look_at, up)
    
    def _update_point_cloud_from_camera(
        self,
        position: Optional[np.ndarray] = None,
        look_at: Optional[np.ndarray] = None,
        up: Optional[np.ndarray] = None
    ):
        """Re-raycast point cloud from camera position. Delegates to RaycastSyncHandler."""
        if self._raycast_sync is not None:
            self._raycast_sync.update(position, look_at, up)
    
    def _update_preview_color(self):
        """Update the live point cloud preview color. Delegates to RaycastSyncHandler."""
        if self._raycast_sync is not None:
            self._raycast_sync.update_color_only()
    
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
        action_keys = ['SPACE', 'DEL', 'X', 'A', 'G', 'Z']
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


