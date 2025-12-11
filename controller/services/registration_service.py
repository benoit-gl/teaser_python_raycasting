"""
RegistrationService - Orchestrates TEASER++ point cloud registration.

This service encapsulates the registration workflow, keeping business logic
out of the model layer. The model (AccumulatorState) stores state; this
service performs operations on that state.
"""

from typing import TYPE_CHECKING, List, Tuple
import numpy as np

import config
from registration.downsampling import DownsampleMethod
from registration.teaser import register_point_clouds

if TYPE_CHECKING:
    from model import AccumulatorState


class RegistrationService:
    """
    Service for performing TEASER++ registration on accumulated point clouds.
    
    This service orchestrates the registration workflow:
    1. Validates preconditions (minimum cloud count)
    2. Iterates through clouds, registering each against previous ones
    3. Computes transformation matrices
    4. Updates the accumulator state with results
    
    By separating this logic from AccumulatorState, we maintain clean
    separation of concerns: models store state, services perform operations.
    
    Example:
        service = RegistrationService()
        
        try:
            total_time = service.register(accumulator, verbose=True)
            print(f"Registration completed in {total_time:.2f} ms")
        except ValueError as e:
            print(f"Registration failed: {e}")
    """
    
    def __init__(
        self,
        voxel_size: float = config.TEASER_VOXEL_SIZE,
        n_samples: int = config.TEASER_DOWNSAMPLE_SAMPLES,
        downsample_method: DownsampleMethod = DownsampleMethod.FPS
    ):
        """
        Initialize the registration service.
        
        Args:
            voxel_size: Voxel size for TEASER++ FPFH feature computation
            n_samples: Number of samples for downsampling during registration
            downsample_method: Method for downsampling point clouds
        """
        self._voxel_size = voxel_size
        self._n_samples = n_samples
        self._downsample_method = downsample_method
    
    @property
    def voxel_size(self) -> float:
        """Get the voxel size for FPFH features."""
        return self._voxel_size
    
    @voxel_size.setter
    def voxel_size(self, value: float):
        """Set the voxel size for FPFH features."""
        self._voxel_size = value
    
    @property
    def n_samples(self) -> int:
        """Get the number of samples for downsampling."""
        return self._n_samples
    
    @n_samples.setter
    def n_samples(self, value: int):
        """Set the number of samples for downsampling."""
        self._n_samples = value
    
    @property
    def downsample_method(self) -> DownsampleMethod:
        """Get the downsampling method."""
        return self._downsample_method
    
    @downsample_method.setter
    def downsample_method(self, value: DownsampleMethod):
        """Set the downsampling method."""
        self._downsample_method = value
    
    def can_register(self, accumulator: 'AccumulatorState') -> bool:
        """
        Check if registration can be performed.
        
        Args:
            accumulator: The accumulator state to check
            
        Returns:
            True if at least 2 clouds are available for registration
        """
        return accumulator.num_clouds >= 2
    
    def register(
        self,
        accumulator: 'AccumulatorState',
        verbose: bool = True
    ) -> float:
        """
        Perform TEASER++ registration on accumulated point cloud snapshots.
        
        Registers each cloud (starting from index 1) against all previously
        accumulated clouds merged together. Updates the accumulator's
        transformation matrices in place.
        
        Args:
            accumulator: The AccumulatorState containing clouds to register
            verbose: If True, print progress information
            
        Returns:
            Total TEASER++ solve time in milliseconds
            
        Raises:
            ValueError: If fewer than 2 snapshots are available
        """
        if not self.can_register(accumulator):
            raise ValueError(
                f"Need at least 2 snapshots for registration "
                f"(have {accumulator.num_clouds})"
            )
        
        if verbose:
            print("=" * 60)
            print("  TEASER++ REGISTRATION")
            print("=" * 60)
            print(f"[TEASER++] Registering {accumulator.num_clouds} point cloud snapshots...")
        
        total_time_ms = 0.0
        new_transforms: List[Tuple[int, np.ndarray]] = []
        
        # Register each cloud (starting from index 1) against all previous clouds merged
        for i in range(1, accumulator.num_clouds):
            # Merge all previous clouds (0 to i-1) as reference
            ref_cloud = accumulator.merge_clouds(0, i)
            
            if len(ref_cloud.points) == 0:
                if verbose:
                    print(f"[TEASER++] Warning: No points in merged reference cloud, skipping cloud #{i+1}")
                continue
            
            # Get source cloud with current transformation applied
            src_cloud = accumulator.get_transformed_cloud(i)
            
            if verbose:
                print(f"\n[TEASER++] Registering cloud #{i+1} against merged clouds 1-{i} "
                      f"({len(ref_cloud.points)} reference points)...")
            
            try:
                # Perform registration
                result = register_point_clouds(
                    ref_cloud=ref_cloud,
                    src_cloud=src_cloud,
                    voxel_size=self._voxel_size,
                    n_samples=self._n_samples,
                    downsample_method=self._downsample_method,
                    verbose=verbose
                )
                
                total_time_ms += result.solve_time_ms
                
                # Compute new transform: T_new = dT @ T_old
                current_transform = accumulator.cloud_transforms[i]
                new_transform = result.transform @ current_transform
                new_transforms.append((i, new_transform))
                
                if verbose:
                    print(f"[TEASER++] Cloud #{i+1} registered successfully")
                
            except ValueError as e:
                if verbose:
                    print(f"[TEASER++] Warning: {e}, skipping cloud #{i+1}")
                continue
        
        # Apply all computed transforms to the accumulator
        for index, transform in new_transforms:
            accumulator.set_cloud_transform(index, transform)
        
        # Notify completion
        accumulator.notify_registration_complete(total_time_ms)
        
        if verbose:
            print("=" * 60)
            print(f"[TEASER++] Registration complete!")
            print(f"           Total TEASER++ solve time: {total_time_ms:.2f} ms")
            print("=" * 60)
        
        return total_time_ms

