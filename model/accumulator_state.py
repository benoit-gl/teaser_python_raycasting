"""
AccumulatorState - State management for accumulated point cloud snapshots.

Pure model class that manages point cloud storage and transformations.
Display logic is handled in the view layer; registration is handled by
RegistrationService in the controller layer.
"""

from enum import Enum
from typing import List, Optional, Tuple
import numpy as np
import open3d as o3d

from config import TEASER_VOXEL_SIZE, TEASER_DOWNSAMPLE_SAMPLES
from model.observable import Observable


class DisplayMode(Enum):
    """Display modes for the accumulator view."""
    FULL = "full"
    DOWNSAMPLED = "downsampled"
    HYBRID = "hybrid"
    MESH = "mesh"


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
        'display_mode_changed': When display mode is changed (display_mode)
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
        self._display_mode: DisplayMode = DisplayMode.FULL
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
    def display_mode(self) -> DisplayMode:
        """Get the current display mode."""
        return self._display_mode
    
    @display_mode.setter
    def display_mode(self, value: DisplayMode):
        """Set the display mode."""
        self._display_mode = value
    
    @property
    def is_downsampled_mode(self) -> bool:
        """Check whether downsampled display mode is enabled (for backward compatibility)."""
        return self._display_mode == DisplayMode.DOWNSAMPLED
    
    @is_downsampled_mode.setter
    def is_downsampled_mode(self, value: bool):
        """Set the downsampled display mode (for backward compatibility)."""
        self._display_mode = DisplayMode.DOWNSAMPLED if value else DisplayMode.FULL
    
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
    
    def cycle_display_mode(self) -> DisplayMode:
        """
        Cycle through display modes.
        
        With multiple clouds: FULL -> DOWNSAMPLED -> HYBRID -> MESH -> FULL
        With single cloud: FULL -> DOWNSAMPLED -> HYBRID -> FULL (skips MESH)
        
        Returns:
            The new display mode
            
        Notifies:
            'display_mode_changed' with display_mode
        """
        # Define all possible modes
        all_modes = [DisplayMode.FULL, DisplayMode.DOWNSAMPLED, DisplayMode.HYBRID, DisplayMode.MESH]
        
        # If only one cloud, skip MESH mode
        if self.num_clouds == 1:
            modes = [DisplayMode.FULL, DisplayMode.DOWNSAMPLED, DisplayMode.HYBRID]
        else:
            modes = all_modes
        
        # Find current mode index (handle case where current mode might not be in filtered list)
        try:
            current_idx = modes.index(self._display_mode)
        except ValueError:
            # Current mode not in filtered list (e.g., MESH when only 1 cloud), reset to first
            current_idx = 0
            self._display_mode = modes[0]
        
        # Cycle to next mode
        next_idx = (current_idx + 1) % len(modes)
        self._display_mode = modes[next_idx]
        self.notify('display_mode_changed', display_mode=self._display_mode)
        return self._display_mode
    
    def toggle_downsampled_mode(self) -> bool:
        """
        Toggle between full and downsampled display mode (for backward compatibility).
        
        Returns:
            The new state of is_downsampled_mode
            
        Notifies:
            'display_mode_changed' with display_mode
        """
        if self._display_mode == DisplayMode.DOWNSAMPLED:
            self._display_mode = DisplayMode.FULL
        else:
            self._display_mode = DisplayMode.DOWNSAMPLED
        self.notify('display_mode_changed', display_mode=self._display_mode)
        return self.is_downsampled_mode
    
    # =========================================================================
    # Transform Management (for use by RegistrationService)
    # =========================================================================
    
    def set_cloud_transform(self, index: int, transform: np.ndarray) -> None:
        """
        Set the transformation matrix for a specific cloud.
        
        This method is intended for use by RegistrationService after computing
        new transforms. It does not notify listeners; use notify_registration_complete()
        after all transforms are updated.
        
        Args:
            index: Index of the cloud to update
            transform: 4x4 transformation matrix
            
        Raises:
            IndexError: If index is out of range
        """
        if index < 0 or index >= len(self._cloud_transforms):
            raise IndexError(f"Cloud index {index} out of range (have {len(self._cloud_transforms)} clouds)")
        self._cloud_transforms[index] = transform.copy()
    
    def notify_registration_complete(self, total_time_ms: float) -> None:
        """
        Notify listeners that registration has completed.
        
        This method is intended for use by RegistrationService after updating
        all transformation matrices.
        
        Args:
            total_time_ms: Total time taken by the registration solver
            
        Notifies:
            'registration_complete' with total_time_ms
        """
        self.notify('registration_complete', total_time_ms=total_time_ms)
    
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
        self._display_mode = DisplayMode.FULL
        self.notify('cleared')

