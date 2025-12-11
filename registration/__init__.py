"""
Registration utilities for point cloud alignment.

This package provides utilities for point cloud registration including
downsampling, feature extraction, and transformation estimation.

Note: Point cloud accumulation is now handled by model.AccumulatorState.
"""

from registration.downsampling import downsample_point_cloud, DownsampleMethod
from registration.teaser import (
    register_point_clouds,
    RegistrationResult,
    extract_fpfh_features,
    find_correspondences,
    create_teaser_solver
)

__all__ = [
    # Downsampling
    'downsample_point_cloud',
    'DownsampleMethod',
    # TEASER++ registration
    'register_point_clouds',
    'RegistrationResult',
    'extract_fpfh_features',
    'find_correspondences',
    'create_teaser_solver',
]

