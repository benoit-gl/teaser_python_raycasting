"""
Display helpers for AccumulatorState.

This module provides functions to generate display geometries from
AccumulatorState. These are view-layer concerns separated from the model.
"""

from typing import List, Optional, TYPE_CHECKING
import numpy as np
import open3d as o3d

from registration.downsampling import downsample_point_cloud, DownsampleMethod
from config import MESH_COLOR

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


def _extract_mesh_color(reference_mesh: o3d.geometry.TriangleMesh) -> Optional[np.ndarray]:
    """
    Extract color from a reference mesh.
    
    Checks for vertex colors and returns the color (average if varying, or direct if uniform).
    
    Args:
        reference_mesh: The reference mesh to extract colors from
        
    Returns:
        RGB color array [r, g, b] in range [0, 1], or None if no colors found
    """
    # Check for vertex colors
    if reference_mesh.has_vertex_colors():
        vertex_colors = np.asarray(reference_mesh.vertex_colors)
        if len(vertex_colors) > 0:
            # Check if all colors are the same (uniform color)
            if len(vertex_colors) == 1:
                return vertex_colors[0]
            
            # Check if all vertex colors are approximately the same
            color_std = np.std(vertex_colors, axis=0)
            if np.all(color_std < 0.01):  # Very small variation = uniform color
                return vertex_colors[0]  # Return first color (all are the same)
            
            # Varying colors - return average
            return np.mean(vertex_colors, axis=0)
    
    # If no colors found, return None (will use default)
    return None


def get_mesh_display(
    accumulator: 'AccumulatorState',
    reference_mesh: Optional[o3d.geometry.TriangleMesh] = None
) -> List[o3d.geometry.TriangleMesh]:
    """
    Get mesh reconstruction from accumulated point clouds.
    
    Merges all point clouds and reconstructs a mesh using Poisson surface
    reconstruction. The mesh appearance matches the reference mesh if provided.
    
    Args:
        accumulator: The AccumulatorState containing the clouds
        reference_mesh: Optional reference mesh to copy appearance from.
                       If provided, the reconstructed mesh will have the same
                       color/material properties as this mesh.
        
    Returns:
        List containing a single TriangleMesh, or empty list if no clouds
    """
    n_clouds = accumulator.num_clouds
    
    if n_clouds == 0:
        return []
    
    # Merge all transformed point clouds
    merged_cloud = accumulator.merge_clouds(0, n_clouds)
    
    if len(merged_cloud.points) == 0:
        return []
    
    # Estimate normals if not present (required for Poisson reconstruction)
    if not merged_cloud.has_normals():
        merged_cloud.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        merged_cloud.orient_normals_consistent_tangent_plane(100)
    
    # Perform Poisson surface reconstruction
    # depth controls the resolution of the octree used for reconstruction
    # higher depth = more detail but slower
    depth = 9  # Good balance between quality and performance
    
    try:
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            merged_cloud,
            depth=depth
        )
        
        # Remove low density vertices (artifacts from Poisson reconstruction)
        # This helps clean up the mesh
        vertices_to_remove = mesh.get_non_manifold_vertices()
        if len(vertices_to_remove) > 0:
            mesh.remove_vertices_by_index(vertices_to_remove)
        
        # Compute normals for proper shading (required for Open3D rendering)
        # This is essential for the mesh to display with proper lighting/shading
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        
        # Apply color from reference mesh if provided
        if reference_mesh is not None:
            color = _extract_mesh_color(reference_mesh)
            if color is not None:
                mesh.paint_uniform_color(color)
            else:
                # If reference mesh has no colors, use default mesh color from config
                mesh.paint_uniform_color(MESH_COLOR)
        else:
            # No reference mesh, use white
            mesh.paint_uniform_color((1.0, 1.0, 1.0))
        
        return [mesh]
    except Exception as e:
        # If reconstruction fails, return empty list
        print(f"[Mesh] Reconstruction failed: {e}")
        return []


