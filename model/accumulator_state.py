"""
AccumulatorState - State management for accumulated point cloud snapshots.

Pure model class that manages point cloud storage, transformations, and
registration. Display logic is handled separately in the view layer.
"""

from typing import List, Optional, Tuple
import numpy as np
import open3d as o3d

from config import TEASER_VOXEL_SIZE, TEASER_DOWNSAMPLE_SAMPLES
from model.observable import Observable
from registration.downsampling import downsample_point_cloud, DownsampleMethod
from registration.teaser import register_point_clouds


class AccumulatorState(Observable):
    """
    Manages accumulated point cloud snapshots with transformations.
    
    This is a pure model class that:
    - Stores original point clouds in camera local frame (immutable)
    - Maintains transformation matrices for each cloud
    - Provides methods to add/remove/transform clouds
    - Performs registration to align clouds
    - Notifies listeners of state changes
    
    Display logic (how to render the clouds) is NOT part of this class.
    
    Events emitted:
        'cloud_added': When a new cloud is added (index, cloud)
        'cloud_removed': When the last cloud is removed (index, cloud)
        'registration_complete': When registration finishes (total_time_ms)
        'display_mode_changed': When downsampled mode is toggled (show_downsampled)
        'cleared': When all clouds are cleared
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
        teaser_voxel_size: float = TEASER_VOXEL_SIZE,
        downsample_n_samples: int = TEASER_DOWNSAMPLE_SAMPLES
    ):
        """
        Initialize the accumulator state.
        
        Args:
            teaser_voxel_size: Voxel size for TEASER++ FPFH features
            downsample_n_samples: Number of samples for downsampled display mode
        """
        super().__init__()
        
        # Original clouds stored in camera local frame (immutable after creation)
        self._original_clouds: List[o3d.geometry.PointCloud] = []
        # Transformation matrices: T[i] transforms cloud i to reference frame (identity for i=0)
        self._cloud_transforms: List[np.ndarray] = []
        self._spawn_counter: int = 0
        
        # TEASER++ registration voxel size for FPFH features
        self._teaser_voxel_size: float = teaser_voxel_size
        
        # Display mode state (used by view layer to decide how to render)
        self._show_downsampled: bool = False
        self._downsample_n_samples: int = downsample_n_samples
    
    # =========================================================================
    # Properties - Basic State
    # =========================================================================
    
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
    def num_clouds(self) -> int:
        """Get the number of accumulated clouds."""
        return len(self._original_clouds)
    
    # =========================================================================
    # Properties - Display Mode (state only, rendering is in view layer)
    # =========================================================================
    
    @property
    def show_downsampled(self) -> bool:
        """Get whether downsampled display mode is enabled."""
        return self._show_downsampled
    
    @show_downsampled.setter
    def show_downsampled(self, value: bool):
        """Set the downsampled display mode."""
        self._show_downsampled = value
    
    @property
    def downsample_n_samples(self) -> int:
        """Get the number of samples for downsampling."""
        return self._downsample_n_samples
    
    @downsample_n_samples.setter
    def downsample_n_samples(self, value: int):
        """Set the number of samples for downsampling."""
        self._downsample_n_samples = value
    
    # =========================================================================
    # Properties - Registration Parameters
    # =========================================================================
    
    @property
    def teaser_voxel_size(self) -> float:
        """Get the TEASER++ voxel size."""
        return self._teaser_voxel_size
    
    @teaser_voxel_size.setter
    def teaser_voxel_size(self, value: float):
        """Set the TEASER++ voxel size."""
        self._teaser_voxel_size = value
    
    # =========================================================================
    # Color Management
    # =========================================================================
    
    @property
    def preview_color(self) -> Tuple[float, float, float]:
        """The color that will be used for the next spawn (and shown in live preview)."""
        return self.SPAWN_COLORS[self._spawn_counter % len(self.SPAWN_COLORS)]
    
    @property
    def preview_color_name(self) -> str:
        """The name of the current preview color."""
        return self.COLOR_NAMES[self._spawn_counter % len(self.COLOR_NAMES)]
    
    def increment_spawn_counter(self):
        """Increment the spawn counter after a successful spawn."""
        self._spawn_counter += 1
    
    def decrement_spawn_counter(self):
        """Decrement the spawn counter (used when removing snapshots)."""
        self._spawn_counter = max(0, self._spawn_counter - 1)
    
    # =========================================================================
    # Static Utilities
    # =========================================================================
    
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
    
    # =========================================================================
    # Cloud Management
    # =========================================================================
    
    def add_cloud(self, point_cloud: o3d.geometry.PointCloud) -> int:
        """
        Add a point cloud to the accumulator.
        
        The cloud should already be in camera local frame. This method stores
        the original (immutable) and initializes the transformation to identity.
        
        Args:
            point_cloud: Point cloud to add (in camera local frame)
            
        Returns:
            Index of the added cloud
            
        Notifies:
            'cloud_added' with index and cloud
        """
        # Store the original cloud (immutable copy)
        original = o3d.geometry.PointCloud(point_cloud)
        self._original_clouds.append(original)
        
        # Initialize transformation matrix to identity
        transform = np.eye(4)
        self._cloud_transforms.append(transform)
        
        index = len(self._original_clouds) - 1
        self.notify('cloud_added', index=index, cloud=original)
        
        return index
    
    def remove_last(self) -> Optional[o3d.geometry.PointCloud]:
        """
        Remove the last captured snapshot from the accumulator.
        
        Returns:
            The removed original point cloud, or None if no clouds exist
            
        Notifies:
            'cloud_removed' with index and cloud
        """
        if len(self._original_clouds) == 0:
            return None
        
        index = len(self._original_clouds) - 1
        removed_original = self._original_clouds.pop()
        self._cloud_transforms.pop()
        self.decrement_spawn_counter()
        
        self.notify('cloud_removed', index=index, cloud=removed_original)
        
        return removed_original
    
    def get_transformed_cloud(self, index: int) -> o3d.geometry.PointCloud:
        """
        Get a transformed copy of a cloud for a given index.
        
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
    
    def get_all_transformed_clouds(self) -> List[o3d.geometry.PointCloud]:
        """
        Get all clouds with transformations applied.
        
        Returns:
            List of transformed point clouds
        """
        return [self.get_transformed_cloud(i) for i in range(len(self._original_clouds))]
    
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
            transformed = self.get_transformed_cloud(i)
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
            cloud = self.get_transformed_cloud(i)
            points = np.asarray(cloud.points)
            if len(points) > 0:
                all_points.append(points)
        
        if not all_points:
            return np.array([]).reshape(0, 3)
        
        return np.vstack(all_points)
    
    # =========================================================================
    # Display Mode Toggle
    # =========================================================================
    
    def toggle_downsampled_mode(self) -> bool:
        """
        Toggle between full and downsampled display mode.
        
        Returns:
            The new state of show_downsampled
            
        Notifies:
            'display_mode_changed' with show_downsampled
        """
        self._show_downsampled = not self._show_downsampled
        self.notify('display_mode_changed', show_downsampled=self._show_downsampled)
        return self._show_downsampled
    
    # =========================================================================
    # Registration
    # =========================================================================
    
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
            
        Notifies:
            'registration_complete' with total_time_ms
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
        n_samples = self._downsample_n_samples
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
            src_cloud = self.get_transformed_cloud(i)
            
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
        
        self.notify('registration_complete', total_time_ms=total_time_ms)
        
        return total_time_ms
    
    # =========================================================================
    # Cleanup
    # =========================================================================
    
    def clear(self):
        """
        Clear all accumulated clouds and reset state.
        
        Notifies:
            'cleared'
        """
        self._original_clouds.clear()
        self._cloud_transforms.clear()
        self._spawn_counter = 0
        self._show_downsampled = False
        self.notify('cleared')

