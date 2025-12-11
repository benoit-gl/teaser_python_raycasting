"""
Display helpers for AccumulatorState.

This module provides functions to generate display geometries from
AccumulatorState. These are view-layer concerns separated from the model.
"""

from typing import List, TYPE_CHECKING
import open3d as o3d

from registration.downsampling import downsample_point_cloud, DownsampleMethod

if TYPE_CHECKING:
    from model import AccumulatorState


def get_downsampled_display(accumulator: 'AccumulatorState') -> List[o3d.geometry.PointCloud]:
    """
    Get point clouds for downsampled display mode.
    
    In downsampled mode:
    - Merges all previous clouds (0 to n-2) into a single cloud
    - Decimates the merged cloud and displays it in white
    - Keeps the latest cloud (n-1) in its original color
    
    Args:
        accumulator: The AccumulatorState containing the clouds
        
    Returns:
        List of point clouds for display
    """
    result = []
    n_clouds = accumulator.num_clouds
    
    if n_clouds == 0:
        return result
    
    n_samples = accumulator.downsample_n_samples
    
    if n_clouds == 1:
        display = accumulator.get_transformed_cloud(0)
        geom = downsample_point_cloud(
            display,
            n_samples,
            DownsampleMethod.FPS
        )
        result.append(geom)
    else:
        # Merge previous clouds (0 to n-2)
        merged_previous = accumulator.merge_clouds(0, n_clouds - 1)
        if len(merged_previous.points) > 0:
            merged_decimated = downsample_point_cloud(
                merged_previous,
                n_samples,
                DownsampleMethod.FPS
            )
            merged_decimated.paint_uniform_color((1.0, 1.0, 1.0))  # White
            result.append(merged_decimated)
        
        # Add latest cloud (n-1) - optionally downsampled, keep original color
        latest_cloud = accumulator.get_transformed_cloud(n_clouds - 1)
        latest_decimated = downsample_point_cloud(
            latest_cloud,
            n_samples,
            DownsampleMethod.FPS
        )
        result.append(latest_decimated)
    
    return result


def get_full_display(accumulator: 'AccumulatorState') -> List[o3d.geometry.PointCloud]:
    """
    Get point clouds for full (non-downsampled) display mode.
    
    Args:
        accumulator: The AccumulatorState containing the clouds
        
    Returns:
        List of all transformed point clouds
    """
    return accumulator.get_all_transformed_clouds()


def get_display_for_mode(accumulator: 'AccumulatorState') -> List[o3d.geometry.PointCloud]:
    """
    Get display clouds based on the current display mode.
    
    Convenience function that checks accumulator.show_downsampled and
    returns the appropriate display.
    
    Args:
        accumulator: The AccumulatorState containing the clouds
        
    Returns:
        List of point clouds for the current display mode
    """
    if accumulator.show_downsampled:
        return get_downsampled_display(accumulator)
    else:
        return get_full_display(accumulator)

