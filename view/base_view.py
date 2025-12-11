"""
BaseView - Abstract base class for Open3D visualization windows.

Provides common functionality for creating and managing Open3D visualizer
windows with key callbacks, geometry management, and render options.
"""

from typing import List, Dict, Optional, Callable, Any
import numpy as np
import open3d as o3d

from config import BACKGROUND_COLOR, POINT_SIZE, LINE_WIDTH


class BaseView:
    """
    Base class for Open3D visualization windows.
    
    Encapsulates common view functionality:
    - Window creation and configuration
    - Render options (background color, point size, etc.)
    - Geometry management (add, remove, update)
    - Key callback registration
    - Event loop integration (poll_events, update_renderer)
    
    Subclasses can override methods to customize behavior for specific views.
    
    Example:
        class SceneView(BaseView):
            def __init__(self):
                super().__init__(
                    title="Scene View",
                    width=1280,
                    height=960,
                    point_size=8.0
                )
                self.add_geometry("mesh", mesh)
                self.add_geometry("points", point_cloud)
    """
    
    def __init__(
        self,
        title: str = "View",
        width: int = 1280,
        height: int = 960,
        background_color: Optional[List[float]] = None,
        point_size: float = POINT_SIZE,
        line_width: float = LINE_WIDTH
    ):
        """
        Initialize and create the view window.
        
        Args:
            title: Window title
            width: Window width in pixels
            height: Window height in pixels
            background_color: RGB background color (0-1 range), defaults to config
            point_size: Point rendering size
            line_width: Line rendering width
        """
        self._title = title
        self._width = width
        self._height = height
        
        # Create the visualizer
        self._vis: o3d.visualization.VisualizerWithKeyCallback = (
            o3d.visualization.VisualizerWithKeyCallback()
        )
        self._vis.create_window(
            window_name=title,
            width=width,
            height=height
        )
        
        # Configure render options
        self._configure_render_options(
            background_color or BACKGROUND_COLOR,
            point_size,
            line_width
        )
        
        # Track geometries by name for easy access
        self._geometries: Dict[str, o3d.geometry.Geometry3D] = {}
        
        # Track whether view is active
        self._active = True
    
    def _configure_render_options(
        self,
        background_color: List[float],
        point_size: float,
        line_width: float
    ):
        """Configure the render options for this view."""
        render_opt = self._vis.get_render_option()
        render_opt.background_color = np.array(background_color)
        render_opt.point_size = point_size
        render_opt.line_width = line_width
    
    # =========================================================================
    # Properties
    # =========================================================================
    
    @property
    def title(self) -> str:
        """Get the window title."""
        return self._title
    
    @property
    def width(self) -> int:
        """Get the window width."""
        return self._width
    
    @property
    def height(self) -> int:
        """Get the window height."""
        return self._height
    
    @property
    def is_active(self) -> bool:
        """Check if the view is still active (window not closed)."""
        return self._active
    
    @property
    def visualizer(self) -> o3d.visualization.VisualizerWithKeyCallback:
        """Get the underlying Open3D visualizer (for advanced usage)."""
        return self._vis
    
    @property
    def view_control(self) -> o3d.visualization.ViewControl:
        """Get the view control for camera manipulation."""
        return self._vis.get_view_control()
    
    @property
    def render_option(self) -> o3d.visualization.RenderOption:
        """Get the render option for display settings."""
        return self._vis.get_render_option()
    
    # =========================================================================
    # Geometry Management
    # =========================================================================
    
    def add_geometry(
        self,
        name: str,
        geometry: o3d.geometry.Geometry3D,
        reset_bounding_box: bool = True
    ) -> bool:
        """
        Add a named geometry to the view.
        
        Args:
            name: Unique name for the geometry
            geometry: The Open3D geometry to add
            reset_bounding_box: Whether to reset the view bounding box
            
        Returns:
            True if successfully added
        """
        self._geometries[name] = geometry
        return self._vis.add_geometry(geometry, reset_bounding_box=reset_bounding_box)
    
    def remove_geometry(
        self,
        name: str,
        reset_bounding_box: bool = False
    ) -> bool:
        """
        Remove a named geometry from the view.
        
        Args:
            name: Name of the geometry to remove
            reset_bounding_box: Whether to reset the view bounding box
            
        Returns:
            True if successfully removed
        """
        if name in self._geometries:
            geometry = self._geometries.pop(name)
            return self._vis.remove_geometry(geometry, reset_bounding_box=reset_bounding_box)
        return False
    
    def update_geometry(self, name: str) -> bool:
        """
        Notify the view that a geometry has been modified.
        
        Call this after modifying a geometry's points, colors, etc.
        
        Args:
            name: Name of the modified geometry
            
        Returns:
            True if successfully updated
        """
        if name in self._geometries:
            return self._vis.update_geometry(self._geometries[name])
        return False
    
    def get_geometry(self, name: str) -> Optional[o3d.geometry.Geometry3D]:
        """
        Get a geometry by name.
        
        Args:
            name: Name of the geometry
            
        Returns:
            The geometry, or None if not found
        """
        return self._geometries.get(name)
    
    def has_geometry(self, name: str) -> bool:
        """Check if a geometry with the given name exists."""
        return name in self._geometries
    
    def geometry_names(self) -> List[str]:
        """Get list of all geometry names."""
        return list(self._geometries.keys())
    
    def add_geometry_direct(
        self,
        geometry: o3d.geometry.Geometry3D,
        reset_bounding_box: bool = False
    ) -> bool:
        """
        Add a geometry without tracking by name.
        
        Use this for temporary geometries that don't need to be referenced later.
        
        Args:
            geometry: The Open3D geometry to add
            reset_bounding_box: Whether to reset the view bounding box
            
        Returns:
            True if successfully added
        """
        return self._vis.add_geometry(geometry, reset_bounding_box=reset_bounding_box)
    
    def remove_geometry_direct(
        self,
        geometry: o3d.geometry.Geometry3D,
        reset_bounding_box: bool = False
    ) -> bool:
        """
        Remove a geometry directly without using name lookup.
        
        Args:
            geometry: The Open3D geometry to remove
            reset_bounding_box: Whether to reset the view bounding box
            
        Returns:
            True if successfully removed
        """
        return self._vis.remove_geometry(geometry, reset_bounding_box=reset_bounding_box)
    
    def update_geometry_direct(self, geometry: o3d.geometry.Geometry3D) -> bool:
        """
        Update a geometry directly without using name lookup.
        
        Args:
            geometry: The modified geometry
            
        Returns:
            True if successfully updated
        """
        return self._vis.update_geometry(geometry)
    
    def set_geometry_reference(self, name: str, geometry: o3d.geometry.Geometry3D) -> None:
        """
        Update the internal reference for a named geometry without modifying the visualizer.
        
        Use this when you've already updated the visualizer directly and need to
        keep the internal tracking in sync.
        
        Args:
            name: Name of the geometry to update
            geometry: The new geometry object
        """
        self._geometries[name] = geometry
    
    def clear_geometries(self):
        """Remove all tracked geometries from the view."""
        for name in list(self._geometries.keys()):
            self.remove_geometry(name)
    
    # =========================================================================
    # Key Callbacks
    # =========================================================================
    
    def register_key_callback(
        self,
        key: int,
        callback: Callable[[o3d.visualization.VisualizerWithKeyCallback], bool]
    ):
        """
        Register a keyboard callback.
        
        Args:
            key: Key code (e.g., ord('G') for 'G' key, or GLFW key code)
            callback: Function called when key is pressed.
                     Receives the visualizer, returns False to continue event loop.
        """
        self._vis.register_key_callback(key, callback)
    
    def register_key_callbacks(
        self,
        callbacks: Dict[int, Callable[[o3d.visualization.VisualizerWithKeyCallback], bool]]
    ):
        """
        Register multiple keyboard callbacks at once.
        
        Args:
            callbacks: Dict mapping key codes to callback functions
        """
        for key, callback in callbacks.items():
            self._vis.register_key_callback(key, callback)
    
    # =========================================================================
    # Camera Control
    # =========================================================================
    
    def set_camera_pose(
        self,
        look_at: np.ndarray,
        front: np.ndarray,
        up: np.ndarray
    ):
        """
        Set the camera pose using look-at parameters.
        
        Args:
            look_at: Point the camera looks at
            front: Direction FROM target TO camera (opposite of look direction)
            up: Camera up direction
        """
        ctr = self._vis.get_view_control()
        ctr.set_lookat(look_at)
        ctr.set_front(front)
        ctr.set_up(up)
    
    def set_zoom(self, zoom: float):
        """
        Set the camera zoom level.
        
        Args:
            zoom: Zoom level (1.0 is default, <1 is farther, >1 is closer)
        """
        self._vis.get_view_control().set_zoom(zoom)
    
    def reset_view(self, reset_bounding_box: bool = True):
        """Reset the view to show all geometries."""
        self._vis.reset_view_point(reset_bounding_box)
    
    def get_camera_parameters(self) -> o3d.camera.PinholeCameraParameters:
        """Get the current camera parameters."""
        return self._vis.get_view_control().convert_to_pinhole_camera_parameters()
    
    # =========================================================================
    # Event Loop
    # =========================================================================
    
    def poll_events(self) -> bool:
        """
        Poll for window events.
        
        Returns:
            True if window is still open, False if closed
        """
        result = self._vis.poll_events()
        if not result:
            self._active = False
        return result
    
    def update_renderer(self):
        """Update the renderer to reflect geometry changes."""
        self._vis.update_renderer()
    
    def update(self) -> bool:
        """
        Poll events and update renderer in a single call.
        
        This convenience method combines poll_events() and update_renderer().
        It is provided as a public API for simple single-window applications
        or external callers. The main application uses separate poll_events()
        and update_renderer() calls for finer control over multi-window sync.
        
        Returns:
            True if window is still open, False if closed
        """
        if not self.poll_events():
            return False
        self.update_renderer()
        return True
    
    # =========================================================================
    # Lifecycle
    # =========================================================================
    
    def destroy(self):
        """Destroy the window and clean up resources."""
        self._vis.destroy_window()
        self._active = False
        self._geometries.clear()
    
    def __del__(self):
        """Destructor - ensures window is destroyed."""
        if self._active:
            try:
                self.destroy()
            except Exception:
                pass  # Window may already be destroyed

