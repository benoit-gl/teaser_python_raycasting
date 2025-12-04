"""
Configuration constants for the raycasting project.

Centralizes all magic numbers, colors, and feature flags.
"""

# =============================================================================
# Colors (RGB, 0-1 range)
# =============================================================================

POINT_CLOUD_COLOR = [0.04, 0.78, 0.85]   # Cyan
MESH_COLOR = [0.95, 0.45, 0.18]          # Orange
CAMERA_COLOR = [0.9, 0.2, 0.6]           # Magenta
BACKGROUND_COLOR = [0.08, 0.08, 0.12]    # Dark gray


# =============================================================================
# Raycasting Defaults
# =============================================================================

DEFAULT_NUM_RAYS = 5000
DEFAULT_CAMERA_DISTANCE = 0.5
DEFAULT_FOV_DEGREES = 60


# =============================================================================
# Visualization
# =============================================================================

MAIN_WINDOW_WIDTH = 1280
MAIN_WINDOW_HEIGHT = 960
CAMERA_VIEW_SCALE = 8  # Scale factor for camera view window

POINT_SIZE = 8.0
LINE_WIDTH = 3.0
CAMERA_VIEW_POINT_SIZE = 5.0


# =============================================================================
# Debug
# =============================================================================

DEBUG = False

