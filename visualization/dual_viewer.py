"""
DualViewer - synchronized dual-window visualization.

Provides a main view (external perspective) and a camera view (from the
raycasting camera's perspective), running simultaneously.
"""

from typing import List, Dict, Callable, Optional
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import (
    BACKGROUND_COLOR,
    MAIN_WINDOW_WIDTH, MAIN_WINDOW_HEIGHT,
    CAMERA_VIEW_SCALE,
    POINT_SIZE, LINE_WIDTH, CAMERA_VIEW_POINT_SIZE
)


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
        self._camera_view: Optional[o3d.visualization.Visualizer] = None
        self._toggle_states: Dict[str, bool] = {}
        self._toggle_geometries: Dict[str, List] = {}
    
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
        
        # Set up toggles
        if toggles:
            for key, geom_list in toggles.items():
                self._setup_toggle(key, geom_list)
    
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
        """Register a keyboard toggle for a group of geometries."""
        key_code = ord(key.upper())
        group_name = key.upper()
        
        self._toggle_states[group_name] = True
        self._toggle_geometries[group_name] = geometries
        
        def make_callback(name, geom_list):
            def callback(vis):
                self._toggle_states[name] = not self._toggle_states[name]
                visible = self._toggle_states[name]
                
                for geom in geom_list:
                    if visible:
                        vis.add_geometry(geom, reset_bounding_box=False)
                    else:
                        vis.remove_geometry(geom, reset_bounding_box=False)
                
                vis.update_renderer()
                print(f"[Toggle] {name}: {'ON' if visible else 'OFF'}")
                return False
            return callback
        
        self._main_view.register_key_callback(key_code, make_callback(group_name, geometries))
    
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
        
        self._camera_view = o3d.visualization.Visualizer()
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
    
    def run(self):
        """
        Run the dual-window visualization.
        
        Both windows are updated in a shared event loop. Closing either
        window will exit.
        """
        if self._main_view is None and self._camera_view is None:
            print("Warning: No views configured")
            return
        
        self._print_controls()
        
        running = True
        while running:
            # Update camera view
            if self._camera_view is not None:
                if not self._camera_view.poll_events():
                    running = False
                self._camera_view.update_renderer()
            
            # Update main view
            if self._main_view is not None:
                if not self._main_view.poll_events():
                    running = False
                self._main_view.update_renderer()
        
        # Clean up
        if self._camera_view is not None:
            self._camera_view.destroy_window()
        if self._main_view is not None:
            self._main_view.destroy_window()
    
    def _print_controls(self):
        """Print keyboard controls to console."""
        print("\n" + "=" * 60)
        print("  VISUALIZATION")
        print("=" * 60)
        
        if self._camera_view and self._main_view:
            print("  Two windows are open:")
            print("    1. Camera View - what the raycasting camera sees")
            print("    2. Main View - external view of the scene")
        
        if self._toggle_states:
            print("-" * 60)
            print("  Main View Controls:")
            for key in sorted(self._toggle_states.keys()):
                print(f"    [{key}] Toggle {key.lower()} visibility")
        
        print("-" * 60)
        print("  Close either window to exit")
        print("=" * 60)

