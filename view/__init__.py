"""
View layer for MVC architecture.

Provides view classes that handle rendering and window management,
separated from model state and controller logic.

Classes:
    BaseView: Abstract base class with common Open3D visualizer functionality
    SceneView: Main 3D viewport for external scene visualization
    CameraPreviewView: Shows the scene from the raycasting camera's perspective
    AccumulatorView: Displays accumulated point cloud snapshots
"""

from view.base_view import BaseView
from view.scene_view import SceneView
from view.camera_preview_view import CameraPreviewView
from view.accumulator_view import AccumulatorView

__all__ = [
    'BaseView',
    'SceneView',
    'CameraPreviewView',
    'AccumulatorView',
]

