"""
Point cloud downsampling utilities.

This module provides various downsampling methods for Open3D point clouds,
with a unified interface for easy method selection.
"""

from enum import Enum
from typing import Optional

import numpy as np
import open3d as o3d


class DownsampleMethod(Enum):
    """Available downsampling methods."""
    FPS = "fps"           # Farthest Point Sampling - preserves local detail, deterministic
    UNIFORM = "uniform"   # Every k-th point - fast, deterministic, poor detail preservation
    VOXEL = "voxel"       # Voxel grid centroids - fast, non-deterministic
    RANDOM = "random"     # Random selection - fast, non-deterministic


def downsample_point_cloud(
    pcd: o3d.geometry.PointCloud,
    n_samples: int,
    method: DownsampleMethod = DownsampleMethod.FPS,
    voxel_size: Optional[float] = None
) -> o3d.geometry.PointCloud:
    """
    Downsample a point cloud using the specified method.
    
    Args:
        pcd: Input Open3D point cloud
        n_samples: Target number of points (approximate for voxel method)
        method: Downsampling method to use
        voxel_size: Voxel size for VOXEL method (required if method is VOXEL)
        
    Returns:
        Downsampled point cloud
        
    Raises:
        ValueError: If invalid method or missing required parameters
    """
    if method == DownsampleMethod.FPS:
        return _fps_downsample(pcd, n_samples)
    elif method == DownsampleMethod.UNIFORM:
        return _uniform_downsample(pcd, n_samples)
    elif method == DownsampleMethod.VOXEL:
        if voxel_size is None:
            raise ValueError("voxel_size is required for VOXEL downsampling method")
        return _voxel_downsample(pcd, voxel_size)
    elif method == DownsampleMethod.RANDOM:
        return _random_downsample(pcd, n_samples)
    else:
        raise ValueError(f"Unknown downsampling method: {method}")


def _fps_downsample(pcd: o3d.geometry.PointCloud, n_samples: int) -> o3d.geometry.PointCloud:
    """
    Downsample using Farthest Point Sampling (FPS).
    
    FPS iteratively selects the point farthest from all already-selected points,
    ensuring uniform spatial coverage that preserves local geometric detail.
    
    Properties:
        - DETERMINISTIC: Always produces the same result for same input
        - Preserves local detail: Uniform spatial coverage
        - Complexity: O(n × k) where n is input size, k is n_samples
    
    Args:
        pcd: Input point cloud
        n_samples: Number of points to sample
        
    Returns:
        Downsampled point cloud with n_samples points
    """
    points = np.asarray(pcd.points)
    n_points = len(points)
    
    if n_samples >= n_points:
        return o3d.geometry.PointCloud(pcd)
    
    # Start from the point closest to centroid (deterministic seed)
    centroid = points.mean(axis=0)
    dists_to_centroid = np.linalg.norm(points - centroid, axis=1)
    first_idx = np.argmin(dists_to_centroid)
    
    # Track selected indices and minimum distances to selected set
    selected_indices = [first_idx]
    min_dists = np.linalg.norm(points - points[first_idx], axis=1)
    
    # Iteratively select farthest point
    for _ in range(n_samples - 1):
        # Select point with maximum distance to selected set
        farthest_idx = np.argmax(min_dists)
        selected_indices.append(farthest_idx)
        
        # Update minimum distances
        new_dists = np.linalg.norm(points - points[farthest_idx], axis=1)
        min_dists = np.minimum(min_dists, new_dists)
    
    # Create downsampled point cloud
    return pcd.select_by_index(selected_indices)


def _uniform_downsample(pcd: o3d.geometry.PointCloud, n_samples: int) -> o3d.geometry.PointCloud:
    """
    Downsample by selecting every k-th point.
    
    Properties:
        - DETERMINISTIC: Always produces the same result for same input
        - Fast: O(n) complexity
        - Poor detail preservation: Ignores geometry
    
    Args:
        pcd: Input point cloud
        n_samples: Target number of points
        
    Returns:
        Downsampled point cloud
    """
    n_points = len(pcd.points)
    if n_samples >= n_points:
        return o3d.geometry.PointCloud(pcd)
    
    every_k = max(1, n_points // n_samples)
    return pcd.uniform_down_sample(every_k_points=every_k)


def _voxel_downsample(pcd: o3d.geometry.PointCloud, voxel_size: float) -> o3d.geometry.PointCloud:
    """
    Downsample using voxel grid (centroids).
    
    Properties:
        - NON-DETERMINISTIC: May vary slightly between runs
        - Fast: O(n) complexity
        - Good detail preservation: Spatial coverage based on voxel grid
    
    Args:
        pcd: Input point cloud
        voxel_size: Size of voxel grid cells
        
    Returns:
        Downsampled point cloud with centroid points
    """
    return pcd.voxel_down_sample(voxel_size=voxel_size)


def _random_downsample(pcd: o3d.geometry.PointCloud, n_samples: int) -> o3d.geometry.PointCloud:
    """
    Downsample by random selection.
    
    Properties:
        - NON-DETERMINISTIC: Different result each run (unless seeded externally)
        - Fast: O(n) complexity
        - Statistical preservation: Maintains density distribution
    
    Args:
        pcd: Input point cloud
        n_samples: Target number of points
        
    Returns:
        Downsampled point cloud
    """
    n_points = len(pcd.points)
    if n_samples >= n_points:
        return o3d.geometry.PointCloud(pcd)
    
    ratio = n_samples / n_points
    return pcd.random_down_sample(sampling_ratio=ratio)

