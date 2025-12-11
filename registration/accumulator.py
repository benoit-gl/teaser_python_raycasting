"""
Point cloud accumulator for managing multiple snapshots.

This module provides the PointCloudAccumulator class which manages collections
of point clouds captured from different camera poses, storing them in camera
local frame and applying transformations for display and registration.
"""

from typing import List, Optional, Tuple
import numpy as np
import open3d as o3d

from registration.downsampling import downsample_point_cloud, DownsampleMethod
from registration.teaser import register_point_clouds


class PointCloudAccumulator:
    """
    Manages accumulated point cloud snapshots with transformations.
    
    Stores only the original point clouds in camera local frame (immutable) along with
    transformation matrices that map each cloud to a common reference frame.
    Display clouds are computed on demand to minimize memory usage.
    
    Attributes:
        original_clouds: List of point clouds in camera local frame (immutable)
        cloud_transforms: List of 4x4 transformation matrices
        spawn_counter: Counter for tracking number of snapshots taken
    """
    
    # Color cycle for snapshot point clouds (skip blue - invisible on dark background)
    SPAWN_COLORS: List[Tuple[float, float, float]] = [
        (0.0, 1.0, 1.0),    # Cyan
        (1.0, 0.0, 1.0),    # Magenta
        (1.0, 1.0, 0.0),    # Yellow
        (1.0, 0.0, 0.0),    # Red
        (0.0, 1.0, 0.0),    # Green
    ]
    COLOR_NAMES: List[str] = ['Cyan', 'Magenta', 'Yellow', 'Red', 'Green']
    
    def __init__(
        self,
        teaser_voxel_size: float = 0.01,
        downsample_n_samples: int = 2000
    ):
        """
        Initialize the accumulator.
        
        Args:
            teaser_voxel_size: Voxel size for TEASER++ FPFH features
            downsample_n_samples: Number of samples for downsampled display mode
        """
        # Original clouds stored in camera local frame (immutable after creation)
        self._original_clouds: List[o3d.geometry.PointCloud] = []
        # Transformation matrices: T[i] transforms cloud i to reference frame (identity for i=0)
        self._cloud_transforms: List[np.ndarray] = []
        self._spawn_counter: int = 0
        
        # TEASER++ registration voxel size for FPFH features
        self._teaser_voxel_size: float = teaser_voxel_size
        
        # Downsampled display settings
        self._show_downsampled: bool = False
        self._downsample_n_samples: int = downsample_n_samples
    
    @property
    def original_clouds(self) -> List[o3d.geometry.PointCloud]:
        """Get the list of original (immutable) point clouds."""
        return self._original_clouds
    
    @property
    def cloud_transforms(self) -> List[np.ndarray]:
        """Get the list of transformation matrices."""
        return self._cloud_transforms
    
    @property
    def spawn_counter(self) -> int:
        """Get the current spawn counter."""
        return self._spawn_counter
    
    @property
    def show_downsampled(self) -> bool:
        """Get whether downsampled display mode is enabled."""
        return self._show_downsampled
    
    @show_downsampled.setter
    def show_downsampled(self, value: bool):
        """Set the downsampled display mode."""
        self._show_downsampled = value
    
    @property
    def teaser_voxel_size(self) -> float:
        """Get the TEASER++ voxel size."""
        return self._teaser_voxel_size
    
    @teaser_voxel_size.setter
    def teaser_voxel_size(self, value: float):
        """Set the TEASER++ voxel size."""
        self._teaser_voxel_size = value
    
    @property
    def downsample_n_samples(self) -> int:
        """Get the number of samples for downsampling."""
        return self._downsample_n_samples
    
    @downsample_n_samples.setter
    def downsample_n_samples(self, value: int):
        """Set the number of samples for downsampling."""
        self._downsample_n_samples = value
    
    @property
    def num_clouds(self) -> int:
        """Get the number of accumulated clouds."""
        return len(self._original_clouds)
    
    def get_current_preview_color(self) -> Tuple[float, float, float]:
        """Get the color that will be used for the next spawn (and shown in live preview)."""
        return self.SPAWN_COLORS[self._spawn_counter % len(self.SPAWN_COLORS)]
    
    def get_current_color_name(self) -> str:
        """Get the name of the current preview color."""
        return self.COLOR_NAMES[self._spawn_counter % len(self.COLOR_NAMES)]
    
    @staticmethod
    def transform_to_camera_frame(
        points: np.ndarray,
        normals: np.ndarray,
        extrinsic: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform points and normals from world frame to camera local frame.
        
        In the camera local frame:
        - Camera is at the origin
        - Camera looks along +Z axis (raycasting convention)
        - Camera up is +Y axis
        - Camera right is +X axis
        
        Args:
            points: Nx3 array of point coordinates in world frame
            normals: Nx3 array of normal vectors in world frame
            extrinsic: 4x4 world-to-camera transformation matrix
            
        Returns:
            Tuple of (transformed_points, transformed_normals) in camera frame
        """
        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        
        # Transform points: p_cam = R @ p_world + t
        transformed_points = (R @ points.T).T + t
        
        # Normals are direction vectors: only rotate, don't translate
        transformed_normals = (R @ normals.T).T
        
        return transformed_points, transformed_normals
    
    def add_cloud(self, point_cloud: o3d.geometry.PointCloud) -> int:
        """
        Add a point cloud to the accumulator.
        
        The cloud should already be in camera local frame. This method stores
        the original (immutable) and initializes the transformation to identity.
        
        Args:
            point_cloud: Point cloud to add (in camera local frame)
            
        Returns:
            Index of the added cloud
        """
        # Store the original cloud (immutable copy)
        original = o3d.geometry.PointCloud(point_cloud)
        self._original_clouds.append(original)
        
        # Initialize transformation matrix to identity
        transform = np.eye(4)
        self._cloud_transforms.append(transform)
        
        return len(self._original_clouds) - 1
    
    def increment_spawn_counter(self):
        """Increment the spawn counter after a successful spawn."""
        self._spawn_counter += 1
    
    def decrement_spawn_counter(self):
        """Decrement the spawn counter (used when removing snapshots)."""
        self._spawn_counter = max(0, self._spawn_counter - 1)
    
    def remove_last(self) -> Optional[o3d.geometry.PointCloud]:
        """
        Remove the last captured snapshot from the accumulator.
        
        Returns:
            The removed original point cloud, or None if no clouds exist
        """
        if len(self._original_clouds) == 0:
            return None
        
        removed_original = self._original_clouds.pop()
        self._cloud_transforms.pop()
        self.decrement_spawn_counter()
        
        return removed_original
    
    def get_display_cloud(self, index: int) -> o3d.geometry.PointCloud:
        """
        Get a display cloud (transformed copy) for a given index.
        
        Computes the transformed point cloud on demand from the original
        and its transformation matrix.
        
        Args:
            index: Index of the cloud
            
        Returns:
            New point cloud with transformation applied
        """
        if index < 0 or index >= len(self._original_clouds):
            return o3d.geometry.PointCloud()
        
        original = self._original_clouds[index]
        transform = self._cloud_transforms[index]
        
        result = o3d.geometry.PointCloud(original)
        result.transform(transform)
        return result
    
    def get_all_display_clouds(self) -> List[o3d.geometry.PointCloud]:
        """
        Get all display clouds (transformed copies) computed on demand.
        
        Returns:
            List of transformed point clouds
        """
        return [self.get_display_cloud(i) for i in range(len(self._original_clouds))]
    
    def merge_clouds(self, start_idx: int, end_idx: int) -> o3d.geometry.PointCloud:
        """
        Merge multiple point clouds by combining their transformed points.
        
        Args:
            start_idx: Starting index (inclusive)
            end_idx: Ending index (exclusive)
            
        Returns:
            Merged point cloud containing all points from the specified range
        """
        if start_idx >= end_idx or start_idx < 0 or end_idx > len(self._original_clouds):
            return o3d.geometry.PointCloud()
        
        merged = o3d.geometry.PointCloud()
        all_points = []
        all_normals = []
        all_colors = []
        
        for i in range(start_idx, end_idx):
            transformed = self.get_display_cloud(i)
            points = np.asarray(transformed.points)
            normals = np.asarray(transformed.normals)
            colors = np.asarray(transformed.colors)
            
            if len(points) > 0:
                all_points.append(points)
                if len(normals) > 0:
                    all_normals.append(normals)
                if len(colors) > 0:
                    all_colors.append(colors)
        
        if len(all_points) == 0:
            return merged
        
        merged.points = o3d.utility.Vector3dVector(np.vstack(all_points))
        if len(all_normals) > 0 and len(all_normals) == len(all_points):
            merged.normals = o3d.utility.Vector3dVector(np.vstack(all_normals))
        if len(all_colors) > 0 and len(all_colors) == len(all_points):
            merged.colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
        
        return merged
    
    def get_all_points(self) -> np.ndarray:
        """
        Collect all points from all clouds (transformed).
        
        Returns:
            Nx3 array of all points, or empty array if no clouds
        """
        all_points = []
        for i in range(len(self._original_clouds)):
            cloud = self.get_display_cloud(i)
            points = np.asarray(cloud.points)
            if len(points) > 0:
                all_points.append(points)
        
        if not all_points:
            return np.array([]).reshape(0, 3)
        
        return np.vstack(all_points)
    
    def toggle_downsampled_mode(self) -> bool:
        """
        Toggle between full and downsampled display mode.
        
        Returns:
            The new state of show_downsampled
        """
        self._show_downsampled = not self._show_downsampled
        return self._show_downsampled
    
    def get_downsampled_display(self) -> List[o3d.geometry.PointCloud]:
        """
        Get point clouds for downsampled display mode.
        
        In downsampled mode:
        - Merges all previous clouds (0 to n-2) into a single cloud
        - Decimates the merged cloud and displays it in white
        - Keeps the latest cloud (n-1) in its original color
        
        Returns:
            List of point clouds for display
        """
        result = []
        n_clouds = len(self._original_clouds)
        
        if n_clouds == 0:
            return result
        
        if n_clouds == 1:
            display = self.get_display_cloud(0)
            geom = downsample_point_cloud(
                display,
                self._downsample_n_samples,
                DownsampleMethod.FPS
            )
            result.append(geom)
        else:
            # Merge previous clouds (0 to n-2)
            merged_previous = self.merge_clouds(0, n_clouds - 1)
            if len(merged_previous.points) > 0:
                merged_decimated = downsample_point_cloud(
                    merged_previous,
                    self._downsample_n_samples,
                    DownsampleMethod.FPS
                )
                merged_decimated.paint_uniform_color((1.0, 1.0, 1.0))  # White
                result.append(merged_decimated)
            
            # Add latest cloud (n-1) - optionally downsampled, keep original color
            latest_cloud = self.get_display_cloud(n_clouds - 1)
            latest_decimated = downsample_point_cloud(
                latest_cloud,
                self._downsample_n_samples,
                DownsampleMethod.FPS
            )
            result.append(latest_decimated)
        
        return result
    
    def get_full_display(self) -> List[o3d.geometry.PointCloud]:
        """
        Get point clouds for full (non-downsampled) display mode.
        
        Returns:
            List of all transformed point clouds
        """
        return self.get_all_display_clouds()
    
    def perform_registration(self, verbose: bool = True) -> float:
        """
        Perform TEASER++ registration on accumulated point cloud snapshots.
        
        Requires at least 2 snapshots. Registers each new cloud against all
        previously accumulated clouds merged together. Original clouds remain unchanged;
        only transformation matrices are updated.
        
        Transformation matrices are updated incrementally:
        T_new = dT @ T_old, where dT is the incremental transform from TEASER++.
        
        Args:
            verbose: If True, print progress information
            
        Returns:
            Total TEASER++ solve time in milliseconds
            
        Raises:
            ValueError: If fewer than 2 snapshots are available
        """
        if len(self._original_clouds) < 2:
            raise ValueError(
                f"Need at least 2 snapshots for registration (have {len(self._original_clouds)})"
            )
        
        if verbose:
            print("=" * 60)
            print("  TEASER++ REGISTRATION")
            print("=" * 60)
            print(f"[TEASER++] Registering {len(self._original_clouds)} point cloud snapshots...")
        
        voxel_size = self._teaser_voxel_size
        n_samples = 2000
        downsample_method = DownsampleMethod.FPS
        total_time_ms = 0.0
        
        # Register each cloud (starting from index 1) against all previous clouds merged
        for i in range(1, len(self._original_clouds)):
            # Merge all previous clouds (0 to i-1) as reference
            ref_cloud = self.merge_clouds(0, i)
            
            if len(ref_cloud.points) == 0:
                if verbose:
                    print(f"[TEASER++] Warning: No points in merged reference cloud, skipping cloud #{i+1}")
                continue
            
            # Get source cloud with current transformation applied
            src_cloud = self.get_display_cloud(i)
            
            if verbose:
                print(f"\n[TEASER++] Registering cloud #{i+1} against merged clouds 1-{i} ({len(ref_cloud.points)} reference points)...")
            
            try:
                # Use the registration module
                result = register_point_clouds(
                    ref_cloud=ref_cloud,
                    src_cloud=src_cloud,
                    voxel_size=voxel_size,
                    n_samples=n_samples,
                    downsample_method=downsample_method,
                    verbose=verbose
                )
                
                total_time_ms += result.solve_time_ms
                
                # Update the transformation matrix: T_new = dT @ T_old
                self._cloud_transforms[i] = result.transform @ self._cloud_transforms[i]
                
                if verbose:
                    print(f"[TEASER++] Cloud #{i+1} registered successfully")
                
            except ValueError as e:
                if verbose:
                    print(f"[TEASER++] Warning: {e}, skipping cloud #{i+1}")
                continue
        
        if verbose:
            print("=" * 60)
            print(f"[TEASER++] Registration complete!")
            print(f"           Total TEASER++ solve time: {total_time_ms:.2f} ms")
            print("=" * 60)
        
        return total_time_ms
    
    def clear(self):
        """Clear all accumulated clouds and reset state."""
        self._original_clouds.clear()
        self._cloud_transforms.clear()
        self._spawn_counter = 0
        self._show_downsampled = False
