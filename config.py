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
BACKGROUND_COLOR = [0.08, 0.08, 0.12]    # Dark blue-gray


# =============================================================================
# Raycasting
# =============================================================================

TARGET_NUM_POINTS = 5000
DEFAULT_FOV_DEGREES = 60

# Raycasting strategy: "viewport" (pinhole camera grid) or "starburst" (spherical rays)
RAYCASTING_STRATEGY = "starburst"

# Starburst-specific settings
STARBURST_SEED = 42  # Deterministic random seed for ray distribution

# Raycasting pinhole camera setup
RAYCASTING_CAMERA_POSITION = [0.5, -0.5, 0.1]  # Location of pinhole camera
RAYCASTING_CAMERA_TARGET = [0.0, 0.0, 0.0]    # Looking at origin
RAYCASTING_CAMERA_UP = [0.0, 1.0, 0.0]        # "Up" vector


# =============================================================================
# Viewport Camera (Main View)
# =============================================================================

# External viewport camera setup
VIEWPORT_CAMERA_POSITION = [0.3, 0.3, 0.5]    # Location of viewport camera
VIEWPORT_CAMERA_TARGET = [0.0, 0.0, 0.0]      # Looking at origin
VIEWPORT_CAMERA_UP = [0.0, 1.0, 0.0]          # "Up" vector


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
# Registration (TEASER++)
# =============================================================================

TEASER_VOXEL_SIZE = 0.01           # Voxel size for FPFH feature computation
TEASER_DOWNSAMPLE_SAMPLES = 2000   # Number of samples for downsampling in registration
SPAWN_RESOLUTION_MULTIPLIER = 4    # Resolution multiplier for high-res snapshots

# TEASER++ solver parameters
TEASER_CBAR2 = 1.0                       # cbar^2 for truncated least squares
TEASER_ROTATION_GNC_FACTOR = 1.4         # GNC factor for rotation estimation
TEASER_ROTATION_MAX_ITERATIONS = 10000   # Max iterations for rotation solver
TEASER_ROTATION_COST_THRESHOLD = 1e-16   # Convergence threshold for rotation

# FPFH feature extraction
FPFH_NORMAL_RADIUS_MULTIPLIER = 2    # Normal estimation radius = voxel_size * this
FPFH_NORMAL_MAX_NN = 30              # Max neighbors for normal estimation
FPFH_FEATURE_RADIUS_MULTIPLIER = 5   # Feature radius = voxel_size * this
FPFH_FEATURE_MAX_NN = 100            # Max neighbors for feature computation

# ICP refinement parameters
ICP_DISTANCE_MULTIPLIER = 3.0   # Max correspondence distance = voxel_size * this
ICP_MAX_ITERATIONS = 30         # Maximum ICP iterations
ICP_MIN_FITNESS = 0.3           # Minimum fitness to accept ICP (else keep TEASER++)


# =============================================================================
# Tolerances
# =============================================================================

# Tolerance for comparing camera extrinsic matrices (pose change detection)
CAMERA_POSE_TOLERANCE = 1e-6

# Tolerance for near-zero vector norm checks
VECTOR_NORM_TOLERANCE = 1e-8

# Threshold for detecting parallel directions (dot product close to 1.0)
PARALLEL_DIRECTION_THRESHOLD = 0.99


# =============================================================================
# Debug
# =============================================================================

DEBUG = False

