"""
Open3D Viewer Module

A clean interface for 3D visualization with Open3D, supporting:
- Modern (Filament) and legacy visualizer backends
- Keyboard toggles for geometry groups
- Mouse orbit controls
- Customizable render settings

Usage:
    from viewer import Viewer, SceneObject

    viewer = Viewer(title="My Scene", width=1280, height=960)
    viewer.add("point_cloud", my_pcd, color=[0.1, 0.8, 0.9])
    viewer.add("mesh", my_mesh, color=[0.9, 0.5, 0.2], group="mesh")
    viewer.add_toggle('M', "mesh")  # Press M to toggle mesh group
    viewer.show()
"""

import os
import json
import numpy as np
import open3d as o3d
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Union

# ============================================================================
# Module Configuration
# ============================================================================

_GUI_APP_INITIALIZED = False

CPU_RENDERING_REQUESTED = os.environ.get("OPEN3D_CPU_RENDERING", "").lower() in {
    "1", "true", "yes",
}
FORCE_LEGACY = os.environ.get("OPEN3D_FORCE_LEGACY", "").lower() in {
    "1", "true", "yes",
}
WAYLAND_SESSION = bool(os.environ.get("WAYLAND_DISPLAY"))

try:
    import open3d.visualization.gui as o3d_gui
except ImportError:
    o3d_gui = None

# Check if the modern rendering module is available
try:
    _rendering_module = o3d.visualization.rendering
    _HAS_RENDERING = True
except AttributeError:
    _rendering_module = None
    _HAS_RENDERING = False


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class SceneObject:
    """Represents a geometry object in the scene"""
    name: str
    geometry: o3d.geometry.Geometry3D
    color: Optional[List[float]] = None
    group: Optional[str] = None
    visible: bool = True


# Default render settings values
_DEFAULT_BACKGROUND_COLOR = [0.08, 0.08, 0.12]
_DEFAULT_POINT_SIZE = 8.0
_DEFAULT_LINE_WIDTH = 3.0


@dataclass
class RenderSettings:
    """Rendering configuration"""
    background_color: List[float] = field(default_factory=lambda: _DEFAULT_BACKGROUND_COLOR.copy())
    point_size: float = _DEFAULT_POINT_SIZE
    line_width: float = _DEFAULT_LINE_WIDTH
    
    @classmethod
    def from_json(cls, path: str) -> 'RenderSettings':
        """Load settings from a JSON file"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls(
                background_color=data.get("background_color", _DEFAULT_BACKGROUND_COLOR),
                point_size=data.get("point_size", _DEFAULT_POINT_SIZE),
                line_width=data.get("line_width", _DEFAULT_LINE_WIDTH),
            )
        except (FileNotFoundError, json.JSONDecodeError):
            return cls()
    
    def to_dict(self) -> dict:
        return {
            "background_color": self.background_color,
            "point_size": self.point_size,
            "line_width": self.line_width,
        }


# ============================================================================
# Viewer Class
# ============================================================================

class Viewer:
    """
    3D Scene Viewer with Open3D backend
    
    Example:
        viewer = Viewer("My Scene")
        viewer.add("cloud", point_cloud, color=[0, 1, 1])
        viewer.add("mesh", mesh, color=[1, 0.5, 0], group="toggleable")
        viewer.add_toggle('T', "toggleable")
        viewer.show()
    """
    
    def __init__(
        self,
        title: str = "3D Viewer",
        width: int = 1280,
        height: int = 960,
        render_settings: Optional[RenderSettings] = None,
        render_option_path: Optional[str] = None,
    ):
        self.title = title
        self.width = width
        self.height = height
        
        # Load render settings
        if render_settings:
            self.settings = render_settings
        elif render_option_path and os.path.exists(render_option_path):
            self.settings = RenderSettings.from_json(render_option_path)
        else:
            self.settings = RenderSettings()
        
        self._render_option_path = render_option_path
        
        # Scene objects
        self._objects: List[SceneObject] = []
        self._groups: Dict[str, List[int]] = {}  # group_name -> list of object indices
        
        # Keyboard toggles: key_code -> group_name
        self._toggles: Dict[int, str] = {}
    
    def add(
        self,
        name: str,
        geometry: o3d.geometry.Geometry3D,
        color: Optional[List[float]] = None,
        group: Optional[str] = None,
        visible: bool = True,
    ) -> 'Viewer':
        """
        Add a geometry to the scene
        
        Args:
            name: Unique identifier for this geometry
            geometry: Open3D geometry (PointCloud, TriangleMesh, LineSet, etc.)
            color: RGB color [0-1, 0-1, 0-1] to paint the geometry
            group: Optional group name for toggle support
            visible: Initial visibility state
        
        Returns:
            self (for method chaining)
        """
        # Apply color if specified
        if color is not None:
            if hasattr(geometry, 'paint_uniform_color'):
                geometry.paint_uniform_color(color)
        
        obj = SceneObject(
            name=name,
            geometry=geometry,
            color=color,
            group=group,
            visible=visible,
        )
        
        idx = len(self._objects)
        self._objects.append(obj)
        
        # Track group membership
        if group:
            if group not in self._groups:
                self._groups[group] = []
            self._groups[group].append(idx)
        
        return self
    
    def add_many(
        self,
        geometries: List[o3d.geometry.Geometry3D],
        prefix: str = "geom",
        color: Optional[List[float]] = None,
        group: Optional[str] = None,
        visible: bool = True,
    ) -> 'Viewer':
        """
        Add multiple geometries at once
        
        Args:
            geometries: List of Open3D geometries
            prefix: Name prefix (will be numbered: prefix_0, prefix_1, ...)
            color: RGB color to apply to all
            group: Optional group name for toggle support
            visible: Initial visibility state
        
        Returns:
            self (for method chaining)
        """
        for i, geom in enumerate(geometries):
            self.add(f"{prefix}_{i}", geom, color=color, group=group, visible=visible)
        return self
    
    def add_toggle(self, key: Union[str, int], group: str) -> 'Viewer':
        """
        Register a keyboard toggle for a group
        
        Args:
            key: Single character ('M', 'C', etc.) or ASCII code
            group: Group name to toggle
        
        Returns:
            self (for method chaining)
        """
        if isinstance(key, str):
            key_code = ord(key.upper())
        else:
            key_code = key
        
        self._toggles[key_code] = group
        return self
    
    def show(self) -> None:
        """Display the scene in a window"""
        if not self._objects:
            print("Warning: No geometries to display")
            return
        
        self._print_controls()
        
        # Determine which visualizer to use
        modern_available = self._modern_visualizer_available()
        prefer_modern = modern_available and not FORCE_LEGACY
        
        if CPU_RENDERING_REQUESTED or WAYLAND_SESSION:
            prefer_modern = modern_available
        
        # Try modern visualizer first if preferred
        if prefer_modern:
            try:
                if self._show_modern():
                    return
            except Exception as e:
                print(f"Modern visualizer failed: {e}")
                print("Falling back to legacy visualizer...")
        
        # Fall back to legacy
        try:
            self._show_legacy()
        except Exception as e:
            # Last resort: try modern if we haven't yet
            if not prefer_modern and modern_available:
                print(f"Legacy visualizer failed: {e}")
                print("Retrying with modern visualizer...")
                self._show_modern()
            else:
                raise
    
    def _print_controls(self) -> None:
        """Print keyboard controls to console"""
        if self._toggles:
            print("\n" + "=" * 50)
            print("  KEYBOARD CONTROLS")
            print("=" * 50)
            for key_code, group in self._toggles.items():
                print(f"  [{chr(key_code)}] Toggle {group} visibility")
            print("  [Q] or [ESC] Quit")
            print("=" * 50 + "\n")
    
    def _modern_visualizer_available(self) -> bool:
        """Check if modern Filament visualizer is available"""
        return (
            o3d_gui is not None
            and _HAS_RENDERING
            and getattr(o3d.visualization, "O3DVisualizer", None) is not None
        )
    
    def _material_for_geometry(self, geometry):
        """Create appropriate material for geometry type"""
        if not _HAS_RENDERING:
            return None
        material = _rendering_module.MaterialRecord()
        
        if isinstance(geometry, o3d.geometry.PointCloud):
            material.shader = "defaultUnlit"
            material.point_size = float(self.settings.point_size)
        elif isinstance(geometry, o3d.geometry.LineSet):
            material.shader = "unlitLine"
            material.line_width = float(self.settings.line_width)
        else:
            material.shader = "defaultLit"
        
        return material
    
    def _show_modern(self) -> bool:
        """Show scene with modern Filament-based visualizer"""
        global _GUI_APP_INITIALIZED
        
        if not self._modern_visualizer_available():
            return False
        
        app = o3d_gui.Application.instance
        if not _GUI_APP_INITIALIZED:
            app.initialize()
            _GUI_APP_INITIALIZED = True
        
        window = o3d.visualization.O3DVisualizer(self.title, self.width, self.height)
        window.show_settings = True
        
        # Set background
        bg = self.settings.background_color
        try:
            window.set_background(bg[:3] + [1.0] if len(bg) == 3 else bg[:4], None)
        except Exception:
            pass
        
        # Add geometries
        for obj in self._objects:
            try:
                material = self._material_for_geometry(obj.geometry)
            except Exception:
                material = None
            
            window.add_geometry(obj.name, obj.geometry, material)
            window.show_geometry(obj.name, obj.visible)
        
        try:
            window.reset_camera_to_default()
        except Exception:
            pass
        
        try:
            app.add_window(window)
        except RuntimeError:
            pass
        
        app.run()
        return True
    
    def _show_legacy(self) -> None:
        """Show scene with legacy OpenGL visualizer"""
        vis = o3d.visualization.VisualizerWithKeyCallback()
        
        if not vis.create_window(width=self.width, height=self.height, window_name=self.title):
            raise RuntimeError("Failed to create OpenGL window")
        
        # Track visibility state per group
        visibility_state = {group: True for group in self._groups}
        
        # Get all geometries
        geometries = [obj.geometry for obj in self._objects]
        
        # Add all geometries
        for obj in self._objects:
            if obj.visible:
                vis.add_geometry(obj.geometry)
        
        # Configure render options
        render_option = vis.get_render_option()
        if render_option is None:
            vis.destroy_window()
            raise RuntimeError("Failed to get render options (OpenGL error)")
        
        # Try loading from file first
        if self._render_option_path:
            try:
                render_option.load_from_json(self._render_option_path)
            except Exception:
                pass
        else:
            # Apply our settings
            render_option.background_color = np.array(self.settings.background_color)
            render_option.point_size = self.settings.point_size
            render_option.line_width = self.settings.line_width
        
        # Register toggle callbacks
        for key_code, group in self._toggles.items():
            if group not in self._groups:
                continue
            
            indices = self._groups[group]
            
            def make_toggle_callback(grp, idxs):
                def callback(vis_cb):
                    visibility_state[grp] = not visibility_state[grp]
                    for idx in idxs:
                        geom = self._objects[idx].geometry
                        if visibility_state[grp]:
                            vis_cb.add_geometry(geom, reset_bounding_box=False)
                        else:
                            vis_cb.remove_geometry(geom, reset_bounding_box=False)
                    vis_cb.update_renderer()
                    status = "ON" if visibility_state[grp] else "OFF"
                    print(f"[Toggle] {grp}: {status}")
                    return False
                return callback
            
            vis.register_key_callback(key_code, make_toggle_callback(group, indices))
        
        vis.run()
        vis.destroy_window()


# ============================================================================
# Convenience Functions
# ============================================================================

def quick_view(
    *geometries: o3d.geometry.Geometry3D,
    title: str = "Quick View",
    colors: Optional[List[List[float]]] = None,
) -> None:
    """
    Quick visualization of one or more geometries
    
    Args:
        *geometries: Open3D geometry objects
        title: Window title
        colors: Optional list of RGB colors for each geometry
    """
    viewer = Viewer(title=title)
    
    for i, geom in enumerate(geometries):
        color = colors[i] if colors and i < len(colors) else None
        viewer.add(f"geom_{i}", geom, color=color)
    
    viewer.show()


def load_render_settings(path: str) -> RenderSettings:
    """Load render settings from a JSON file"""
    return RenderSettings.from_json(path)

