"""
MeshRaycaster - casts rays from pinhole cameras onto triangle meshes.
"""

from typing import Tuple, Optional
import numpy as np
import open3d as o3d

from camera import PinholeCamera
from config import DEBUG


class MeshRaycaster:
    """
    Casts rays from a pinhole camera onto a triangle mesh.
    
    Example:
        raycaster = MeshRaycaster(mesh)
        
        # Get raw hit data
        points, normals = raycaster.cast_from_camera(camera)
        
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
        
        # Cache mesh info for debugging
        bbox = mesh.get_axis_aligned_bounding_box()
        self._mesh_center = bbox.get_center()
        self._mesh_extent = bbox.get_extent()
    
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
        return_ray_info: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cast rays from a pinhole camera and collect hit points.
        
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
    
    def generate_point_cloud(
        self,
        camera: PinholeCamera,
        voxel_size: Optional[float] = 0.001,
        verbose: bool = True
    ) -> o3d.geometry.PointCloud:
        """
        Generate a point cloud by raycasting from a camera.
        
        Args:
            camera: PinholeCamera to cast rays from
            voxel_size: Voxel size for downsampling (None to skip)
            verbose: Print progress information
        
        Returns:
            point_cloud: Point cloud with normals
        """
        if verbose:
            print(f"\nGenerating point cloud...")
            print(f"  Resolution: {camera.width}x{camera.height} "
                  f"({camera.width * camera.height} rays)")
        
        hit_points, hit_normals = self.cast_from_camera(camera)
        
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

