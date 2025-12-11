"""
MeshRaycaster - casts rays from pinhole cameras onto triangle meshes.

Supports multiple raycasting strategies:
- "viewport": Traditional pinhole camera grid (original behavior)
- "starburst": Spherical rays from mesh center (all directions)
"""

from typing import Tuple, Optional
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import DEBUG, RAYCASTING_STRATEGY, STARBURST_SEED, TARGET_NUM_POINTS


class MeshRaycaster:
    """
    Casts rays from a pinhole camera onto a triangle mesh.
    
    Example:
        raycaster = MeshRaycaster(mesh)
        
        # Get raw hit data (uses default strategy from config)
        points, normals = raycaster.cast_from_camera(camera)
        
        # Or use a specific strategy
        points, normals = raycaster.cast_from_camera(camera, strategy="starburst")
        
        # Or generate a point cloud directly
        point_cloud = raycaster.generate_point_cloud(camera)
    """
    
    def __init__(self, mesh: o3d.geometry.TriangleMesh):
        """
        Initialize raycaster with a mesh.
        
        Args:
            mesh: Open3D TriangleMesh to cast rays against
        """
        self._mesh = mesh
        self._scene = o3d.t.geometry.RaycastingScene()
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        self._scene.add_triangles(mesh_t)
        
        # Cache mesh info for debugging and starburst origin
        bbox = mesh.get_axis_aligned_bounding_box()
        self._mesh_center = np.asarray(bbox.get_center())
        self._mesh_extent = np.asarray(bbox.get_extent())
    
    @property
    def mesh(self) -> o3d.geometry.TriangleMesh:
        """The mesh being raycasted against."""
        return self._mesh
    
    @property
    def mesh_center(self) -> np.ndarray:
        """Center of the mesh's bounding box."""
        return self._mesh_center
    
    @property
    def mesh_extent(self) -> np.ndarray:
        """Extent of the mesh's bounding box."""
        return self._mesh_extent
    
    def cast_from_camera(
        self,
        camera: PinholeCamera,
        *,
        strategy: Optional[str] = None,
        starburst_seed: Optional[int] = None,
        return_ray_info: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cast rays from a pinhole camera and collect hit points.
        
        Args:
            camera: PinholeCamera to cast rays from (used for transform in starburst)
            strategy: Raycasting strategy ("viewport" or "starburst"). 
                     If None, uses RAYCASTING_STRATEGY from config.
            starburst_seed: Random seed for starburst ray distribution.
                           If None, uses STARBURST_SEED from config.
            return_ray_info: If True, also return (ray_origins, ray_directions)
        
        Returns:
            hit_points: (N, 3) array of 3D points where rays hit the mesh
            hit_normals: (N, 3) array of surface normals at hit points
            
            If return_ray_info is True, additionally returns:
            ray_origins: (M, 3) array of all ray origins
            ray_directions: (M, 3) array of all ray directions
        """
        if strategy is None:
            strategy = RAYCASTING_STRATEGY
        
        if DEBUG:
            print(f"  [DEBUG] Raycasting strategy: {strategy}")
        
        if strategy == "viewport":
            return self._viewport_raycast(camera, return_ray_info)
        elif strategy == "starburst":
            return self._starburst_raycast(camera, starburst_seed, return_ray_info)
        else:
            raise ValueError(f"Unknown raycasting strategy: {strategy}")
    
    def _viewport_raycast(
        self,
        camera: PinholeCamera,
        return_ray_info: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cast rays using traditional pinhole camera grid.
        
        Args:
            camera: PinholeCamera to cast rays from
            return_ray_info: If True, also return (ray_origins, ray_directions)
        
        Returns:
            hit_points: (N, 3) array of 3D points where rays hit the mesh
            hit_normals: (N, 3) array of surface normals at hit points
            
            If return_ray_info is True, additionally returns:
            ray_origins: (M, 3) array of all ray origins
            ray_directions: (M, 3) array of all ray directions
        """
        if DEBUG:
            self._print_debug_info(camera)
        
        # Create rays using pinhole camera model
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            intrinsic_matrix=camera.intrinsic_matrix,
            extrinsic_matrix=camera.extrinsic_for_raycasting,
            width_px=camera.width,
            height_px=camera.height
        )
        
        # Extract ray data
        rays_np = rays.numpy().reshape(-1, 6)
        ray_origins = rays_np[:, :3]
        ray_dirs = rays_np[:, 3:]
        
        if DEBUG:
            self._print_ray_debug(ray_origins, ray_dirs)
        
        # Cast rays
        result = self._scene.cast_rays(rays)
        
        # Filter valid hits
        t_hit = result['t_hit'].numpy().flatten()
        valid_mask = np.isfinite(t_hit)
        
        if DEBUG:
            self._print_hit_debug(t_hit, valid_mask)
        
        valid_t = t_hit[valid_mask]
        valid_origins = ray_origins[valid_mask]
        valid_dirs = ray_dirs[valid_mask]
        
        hit_points = valid_origins + valid_dirs * valid_t[:, np.newaxis]
        hit_normals = result['primitive_normals'].numpy().reshape(-1, 3)[valid_mask]
        
        if return_ray_info:
            return hit_points, hit_normals, ray_origins, ray_dirs
        return hit_points, hit_normals
    
    def _starburst_raycast(
        self,
        camera: PinholeCamera,
        seed: Optional[int] = None,
        return_ray_info: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cast rays from mesh center in all directions (starburst pattern).
        
        Rays are uniformly distributed over a unit sphere using proper spherical
        sampling (inverse CDF method) to avoid concentration at poles.
        
        Each ray is bidirectional (infinite line through origin), and can create
        multiple intersection points as it pierces through surfaces.
        
        Args:
            camera: PinholeCamera (used for transform reference, not ray origin)
            seed: Random seed for ray distribution. If None, uses STARBURST_SEED.
            return_ray_info: If True, also return (ray_origins, ray_directions)
        
        Returns:
            hit_points: (N, 3) array of 3D points where rays hit the mesh
            hit_normals: (N, 3) array of surface normals at hit points
            
            If return_ray_info is True, additionally returns:
            ray_origins: (M, 3) array of all ray origins
            ray_directions: (M, 3) array of all ray directions
        """
        # Use provided seed or fall back to config default
        actual_seed = seed if seed is not None else STARBURST_SEED
        
        if DEBUG:
            print(f"  [DEBUG] Starburst raycast from mesh center: {self._mesh_center}")
            print(f"  [DEBUG] Starburst seed: {actual_seed}")
        
        # Initialize RNG with deterministic seed
        rng = np.random.default_rng(actual_seed)
        
        # We'll collect all hits and rays
        all_hit_points = []
        all_hit_normals = []
        all_ray_origins = []
        all_ray_dirs = []
        
        # Calculate maximum ray distance (diagonal of bounding box * safety factor)
        max_extent = np.linalg.norm(self._mesh_extent) * 2.0
        
        # Cast rays in batches until we have enough points
        batch_size = 100  # Rays per batch
        total_points = 0
        rays_cast = 0
        
        while total_points < TARGET_NUM_POINTS:
            # Generate uniform random directions on unit sphere
            # Using inverse CDF method: theta = 2*pi*u1, phi = arccos(2*u2 - 1)
            u1 = rng.random(batch_size)
            u2 = rng.random(batch_size)
            
            theta = 2.0 * np.pi * u1  # Azimuth [0, 2*pi]
            phi = np.arccos(2.0 * u2 - 1.0)  # Polar [0, pi], uniform on sphere
            
            # Convert to Cartesian directions
            sin_phi = np.sin(phi)
            directions = np.column_stack([
                sin_phi * np.cos(theta),
                sin_phi * np.sin(theta),
                np.cos(phi)
            ])
            
            # For bidirectional rays, we cast in both +dir and -dir
            # We do this by creating rays from origin - max_extent*dir to origin + max_extent*dir
            # Using Open3D's cast_rays, we need origin and direction
            
            # Cast rays in positive direction
            for i, direction in enumerate(directions):
                # Positive direction: start far behind, shoot through center
                origin_pos = self._mesh_center - direction * max_extent
                
                ray_tensor = o3d.core.Tensor(
                    [[*origin_pos, *direction]],
                    dtype=o3d.core.Dtype.Float32
                )
                result = self._scene.cast_rays(ray_tensor)
                
                # Get ALL hits along this ray (cast_rays returns only first hit per ray)
                # We need to use count_intersections and handle multiple hits
                hits_pos = self._cast_ray_all_hits(origin_pos, direction, max_extent * 2.0)
                
                for hit_point, hit_normal in hits_pos:
                    all_hit_points.append(hit_point)
                    all_hit_normals.append(hit_normal)
                    total_points += 1
                
                if return_ray_info:
                    all_ray_origins.append(origin_pos)
                    all_ray_dirs.append(direction)
                
                rays_cast += 1
                
                # Check if we have enough points
                if total_points >= TARGET_NUM_POINTS:
                    break
            
            if DEBUG and rays_cast % 500 == 0:
                print(f"  [DEBUG] Rays cast: {rays_cast}, Total points: {total_points}")
        
        if DEBUG:
            print(f"  [DEBUG] Starburst complete: {rays_cast} rays, {total_points} hit points")
        
        hit_points = np.array(all_hit_points) if all_hit_points else np.zeros((0, 3))
        hit_normals = np.array(all_hit_normals) if all_hit_normals else np.zeros((0, 3))
        
        if return_ray_info:
            ray_origins = np.array(all_ray_origins) if all_ray_origins else np.zeros((0, 3))
            ray_dirs = np.array(all_ray_dirs) if all_ray_dirs else np.zeros((0, 3))
            return hit_points, hit_normals, ray_origins, ray_dirs
        return hit_points, hit_normals
    
    def _cast_ray_all_hits(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        max_distance: float
    ) -> list:
        """
        Cast a ray and collect ALL intersection points along it.
        
        Open3D's cast_rays only returns the first hit. This method iteratively
        advances past each hit to find subsequent intersections.
        
        Both front and back faces are detected (double-sided meshes).
        
        Args:
            origin: Ray origin (3,)
            direction: Ray direction (3,), should be normalized
            max_distance: Maximum ray travel distance
        
        Returns:
            List of (hit_point, hit_normal) tuples
        """
        hits = []
        current_origin = np.array(origin, dtype=np.float64)
        direction = np.array(direction, dtype=np.float64)
        direction = direction / np.linalg.norm(direction)  # Ensure normalized
        
        remaining_distance = max_distance
        epsilon = 1e-6  # Small offset to advance past each hit
        
        while remaining_distance > epsilon:
            ray_tensor = o3d.core.Tensor(
                [[*current_origin, *direction]],
                dtype=o3d.core.Dtype.Float32
            )
            result = self._scene.cast_rays(ray_tensor)
            
            t_hit = result['t_hit'].numpy().flatten()[0]
            
            if not np.isfinite(t_hit) or t_hit > remaining_distance:
                break
            
            # Calculate hit point
            hit_point = current_origin + direction * t_hit
            hit_normal = result['primitive_normals'].numpy().reshape(-1, 3)[0]
            
            hits.append((hit_point.copy(), hit_normal.copy()))
            
            # Advance origin past the hit point
            advance = t_hit + epsilon
            current_origin = current_origin + direction * advance
            remaining_distance -= advance
        
        return hits
    
    def generate_point_cloud(
        self,
        camera: PinholeCamera,
        *,
        strategy: Optional[str] = None,
        starburst_seed: Optional[int] = None,
        voxel_size: Optional[float] = 0.001,
        verbose: bool = True
    ) -> o3d.geometry.PointCloud:
        """
        Generate a point cloud by raycasting from a camera.
        
        Args:
            camera: PinholeCamera to cast rays from
            strategy: Raycasting strategy ("viewport" or "starburst").
                     If None, uses RAYCASTING_STRATEGY from config.
            starburst_seed: Random seed for starburst ray distribution.
                           If None, uses STARBURST_SEED from config.
            voxel_size: Voxel size for downsampling (None to skip)
            verbose: Print progress information
        
        Returns:
            point_cloud: Point cloud with normals
        """
        if strategy is None:
            strategy = RAYCASTING_STRATEGY
        
        if verbose:
            print(f"\nGenerating point cloud (strategy: {strategy})...")
            if strategy == "viewport":
                print(f"  Resolution: {camera.width}x{camera.height} "
                      f"({camera.width * camera.height} rays)")
            else:
                print(f"  Target points: {TARGET_NUM_POINTS}")
                if starburst_seed is not None:
                    print(f"  Seed: {starburst_seed}")
        
        hit_points, hit_normals = self.cast_from_camera(
            camera, strategy=strategy, starburst_seed=starburst_seed
        )
        
        if verbose:
            print(f"  Hits: {len(hit_points)}")
        
        # Create point cloud
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(hit_points)
        point_cloud.normals = o3d.utility.Vector3dVector(hit_normals)
        
        # Downsample to remove duplicates
        if voxel_size is not None and len(hit_points) > 0:
            point_cloud = point_cloud.voxel_down_sample(voxel_size=voxel_size)
            if verbose:
                print(f"  Points after deduplication: {len(point_cloud.points)}")
        
        return point_cloud
    
    # =========================================================================
    # Debug Helpers
    # =========================================================================
    
    def _print_debug_info(self, camera: PinholeCamera):
        """Print debug information about camera and mesh."""
        print(f"\n  [DEBUG] Camera: {camera}")
        print(f"  [DEBUG] Intrinsic matrix:\n{camera.intrinsic_matrix}")
        print(f"  [DEBUG] Extrinsic (raycasting):\n{camera.extrinsic_for_raycasting}")
        print(f"  [DEBUG] Mesh center: {self._mesh_center}")
        print(f"  [DEBUG] Mesh extent: {self._mesh_extent}")
    
    def _print_ray_debug(self, ray_origins: np.ndarray, ray_dirs: np.ndarray):
        """Print debug information about generated rays."""
        print(f"  [DEBUG] Total rays: {len(ray_origins)}")
        print(f"  [DEBUG] Ray origin (first): {ray_origins[0]}")
        print(f"  [DEBUG] Ray direction (first): {ray_dirs[0]}")
        center_idx = len(ray_origins) // 2
        print(f"  [DEBUG] Ray origin (center): {ray_origins[center_idx]}")
        print(f"  [DEBUG] Ray direction (center): {ray_dirs[center_idx]}")
    
    def _print_hit_debug(self, t_hit: np.ndarray, valid_mask: np.ndarray):
        """Print debug information about ray hits."""
        num_valid = np.sum(valid_mask)
        print(f"  [DEBUG] Valid hits: {num_valid} / {len(t_hit)}")
        if num_valid > 0:
            valid_t = t_hit[valid_mask]
            print(f"  [DEBUG] t_hit range: {np.min(valid_t):.4f} to {np.max(valid_t):.4f}")
        else:
            print(f"  [DEBUG] t_hit sample (first 5): {t_hit[:5]}")
