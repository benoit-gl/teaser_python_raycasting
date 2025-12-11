"""
TEASER++ point cloud registration utilities.

This module provides functions for registering point clouds using TEASER++,
including feature extraction, correspondence finding, and robust transformation estimation.
"""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import teaserpp_python

from registration.downsampling import downsample_point_cloud, DownsampleMethod
import config


@dataclass
class RegistrationResult:
    """Result of a TEASER++ registration."""
    transform: np.ndarray           # 4x4 transformation matrix
    rotation: np.ndarray            # 3x3 rotation matrix
    translation: np.ndarray         # 3-element translation vector
    valid: bool                     # Whether the solution is valid
    solve_time_ms: float            # Time taken by TEASER++ solver
    num_correspondences: int        # Number of putative correspondences
    num_inliers_max_clique: int     # Inliers from max clique stage
    num_inliers_rotation: int       # Inliers from rotation estimation
    num_inliers_translation: int    # Inliers from translation estimation
    icp_fitness: Optional[float] = None   # Fitness from ICP refinement
    icp_rmse: Optional[float] = None      # RMSE from ICP refinement


def extract_fpfh_features(pcd: o3d.geometry.PointCloud, voxel_size: float) -> np.ndarray:
    """
    Extract FPFH features from a point cloud.
    
    Args:
        pcd: Open3D point cloud (will be modified - normals estimated if missing)
        voxel_size: Voxel size for radius computation
        
    Returns:
        FPFH features as Nx33 numpy array
    """
    radius_normal = voxel_size * config.FPFH_NORMAL_RADIUS_MULTIPLIER
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal, max_nn=config.FPFH_NORMAL_MAX_NN))
    
    radius_feature = voxel_size * config.FPFH_FEATURE_RADIUS_MULTIPLIER
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_feature, max_nn=config.FPFH_FEATURE_MAX_NN))
    return np.array(fpfh.data).T


def find_correspondences(
    feats_ref: np.ndarray,
    feats_src: np.ndarray,
    mutual_filter: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find point correspondences based on FPFH feature similarity.
    
    Args:
        feats_ref: FPFH features from reference point cloud (Nx33)
        feats_src: FPFH features from source point cloud (Mx33)
        mutual_filter: If True, only keep mutually nearest neighbors
        
    Returns:
        Tuple of (indices_in_ref, indices_in_src)
    """
    # Find nearest neighbors from ref to src
    tree_src = cKDTree(feats_src)
    _, nns_ref_to_src = tree_src.query(feats_ref, k=1, workers=-1)
    corres_ref_idx = np.arange(len(nns_ref_to_src))
    corres_src_idx = nns_ref_to_src
    
    if not mutual_filter:
        return corres_ref_idx, corres_src_idx
    
    # Find nearest neighbors from src to ref
    tree_ref = cKDTree(feats_ref)
    _, nns_src_to_ref = tree_ref.query(feats_src, k=1, workers=-1)
    
    # Keep only mutual correspondences
    mutual_mask = (nns_src_to_ref[corres_src_idx] == corres_ref_idx)
    corres_ref_idx = corres_ref_idx[mutual_mask]
    corres_src_idx = corres_src_idx[mutual_mask]
    
    return corres_ref_idx, corres_src_idx


def create_teaser_solver(noise_bound: float) -> teaserpp_python.RobustRegistrationSolver:
    """
    Create and configure a TEASER++ solver.
    
    Args:
        noise_bound: Expected noise bound for the registration
        
    Returns:
        Configured TEASER++ solver
    """
    solver_params = teaserpp_python.RobustRegistrationSolver.Params()
    solver_params.cbar2 = config.TEASER_CBAR2
    solver_params.noise_bound = noise_bound
    solver_params.estimate_scaling = False
    solver_params.inlier_selection_mode = \
        teaserpp_python.RobustRegistrationSolver.INLIER_SELECTION_MODE.PMC_EXACT
    solver_params.rotation_tim_graph = \
        teaserpp_python.RobustRegistrationSolver.INLIER_GRAPH_FORMULATION.CHAIN
    solver_params.rotation_estimation_algorithm = \
        teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    solver_params.rotation_gnc_factor = config.TEASER_ROTATION_GNC_FACTOR
    solver_params.rotation_max_iterations = config.TEASER_ROTATION_MAX_ITERATIONS
    solver_params.rotation_cost_threshold = config.TEASER_ROTATION_COST_THRESHOLD
    return teaserpp_python.RobustRegistrationSolver(solver_params)


def _get_solver_metrics(solver, num_correspondences: int) -> Tuple[int, int, int]:
    """
    Extract inlier counts from TEASER++ solver.
    
    These metrics are optional and may not be available depending on the solver
    configuration or TEASER++ version. Missing metrics default to 0.
    
    Returns:
        Tuple of (max_clique_inliers, rotation_inliers, translation_inliers)
    """
    # Get max clique inliers (may fail on some TEASER++ versions/configs)
    try:
        max_clique_inliers = solver.getInlierMaxClique()
        num_max_clique = len(max_clique_inliers) if max_clique_inliers is not None else 0
    except (AttributeError, TypeError) as e:
        num_max_clique = 0
    
    # Get rotation inliers (may fail on some TEASER++ versions/configs)
    try:
        rotation_inliers = solver.getRotationInliers()
        num_rotation_inliers = len(rotation_inliers) if rotation_inliers is not None else 0
    except (AttributeError, TypeError) as e:
        num_rotation_inliers = 0
    
    # Get translation inliers (may fail on some TEASER++ versions/configs)
    try:
        translation_inliers = list(solver.translation_inliers) if hasattr(solver, 'translation_inliers') else []
        num_translation_inliers = len(translation_inliers)
    except (AttributeError, TypeError) as e:
        num_translation_inliers = 0
    
    return num_max_clique, num_rotation_inliers, num_translation_inliers


def register_point_clouds(
    ref_cloud: o3d.geometry.PointCloud,
    src_cloud: o3d.geometry.PointCloud,
    voxel_size: float = config.TEASER_VOXEL_SIZE,
    n_samples: int = config.TEASER_DOWNSAMPLE_SAMPLES,
    downsample_method: DownsampleMethod = DownsampleMethod.FPS,
    noise_bound: Optional[float] = None,
    icp_refine: bool = True,
    icp_distance_multiplier: float = config.ICP_DISTANCE_MULTIPLIER,
    icp_max_iteration: int = config.ICP_MAX_ITERATIONS,
    icp_min_fitness: float = config.ICP_MIN_FITNESS,
    verbose: bool = True
) -> RegistrationResult:
    """
    Register a source point cloud to a reference point cloud using TEASER++.
    
    This function performs the complete registration pipeline:
    1. Downsample both point clouds
    2. Extract FPFH features
    3. Find correspondences via mutual nearest neighbors
    4. Run TEASER++ robust registration
    5. (Optional) Refine with robust point-to-plane ICP using TEASER++ as initialization
    
    The ICP refinement uses a TukeyLoss robust kernel to down-weight outliers,
    making it more discriminating when point clouds have partial overlap (e.g., <75%).
    Points that don't have good correspondences in the other cloud are automatically
    given less influence on the final transformation.
    
    Args:
        ref_cloud: Reference point cloud (target)
        src_cloud: Source point cloud (to be transformed)
        voxel_size: Voxel size for FPFH feature computation radius
        n_samples: Target number of points after downsampling
        downsample_method: Method for downsampling (default: FPS for determinism)
        noise_bound: Expected noise bound for TEASER++ (default: voxel_size)
        icp_refine: If True, refine TEASER++ result with robust ICP
        icp_distance_multiplier: Multiplier for max correspondence distance (default: 3.0)
        icp_max_iteration: Maximum ICP iterations (default: 30)
        icp_min_fitness: Minimum fitness to accept ICP result (default: 0.3).
            If ICP fitness is below this threshold, the TEASER++ result is kept instead.
            This prevents bad ICP convergence from overriding good TEASER++ estimates.
        verbose: If True, print progress and metrics
        
    Returns:
        RegistrationResult containing the transformation and metrics
        
    Raises:
        ValueError: If fewer than 3 correspondences are found
    """
    if noise_bound is None:
        noise_bound = voxel_size
    
    # Downsample point clouds
    ref_down = downsample_point_cloud(ref_cloud, n_samples, method=downsample_method)
    src_down = downsample_point_cloud(src_cloud, n_samples, method=downsample_method)
    
    if verbose:
        print(f"[TEASER++] Reference: {len(ref_cloud.points)} pts -> {len(ref_down.points)} ({downsample_method.value})")
        print(f"[TEASER++] Source: {len(src_cloud.points)} pts -> {len(src_down.points)} ({downsample_method.value})")
    
    # Extract FPFH features
    ref_feats = extract_fpfh_features(ref_down, voxel_size)
    src_feats = extract_fpfh_features(src_down, voxel_size)
    
    # Get point coordinates in 3xN format for TEASER++
    ref_xyz = np.asarray(ref_down.points).T
    src_xyz = np.asarray(src_down.points).T
    
    # Find correspondences
    corrs_ref, corrs_src = find_correspondences(ref_feats, src_feats, mutual_filter=True)
    num_correspondences = len(corrs_ref)
    
    if verbose:
        print(f"[TEASER++] Found {num_correspondences} putative correspondences")
    
    if num_correspondences < 3:
        raise ValueError(f"Insufficient correspondences: {num_correspondences} (need at least 3)")
    
    # Extract corresponding points
    ref_corr = ref_xyz[:, corrs_ref]  # 3xK
    src_corr = src_xyz[:, corrs_src]  # 3xK
    
    # Run TEASER++ registration (coarse)
    solver = create_teaser_solver(noise_bound)
    
    start_time = time.perf_counter()
    solver.solve(src_corr, ref_corr)
    solve_time_ms = (time.perf_counter() - start_time) * 1000
    
    solution = solver.getSolution()
    
    # Get metrics
    num_max_clique, num_rotation, num_translation = _get_solver_metrics(solver, num_correspondences)
    
    # Build transformation matrix from TEASER++ output
    transform = np.eye(4)
    transform[:3, :3] = solution.rotation
    transform[:3, 3] = solution.translation
    
    # Optional fine alignment with robust point-to-plane ICP
    # Uses TukeyLoss kernel to down-weight outliers from non-overlapping regions
    icp_fitness = None
    icp_rmse = None
    icp_accepted = False
    if icp_refine:
        distance_threshold = icp_distance_multiplier * voxel_size
        icp_criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=icp_max_iteration
        )
        
        # Use TukeyLoss robust kernel to handle partial overlap and outliers
        # The kernel sigma is set to voxel_size - points with residuals much larger
        # than this will have their influence reduced
        robust_kernel = o3d.pipelines.registration.TukeyLoss(k=voxel_size)
        icp_method = o3d.pipelines.registration.TransformationEstimationPointToPlane(robust_kernel)
        
        icp_result = o3d.pipelines.registration.registration_icp(
            source=src_down,
            target=ref_down,
            max_correspondence_distance=distance_threshold,
            init=transform,
            estimation_method=icp_method,
            criteria=icp_criteria
        )

        icp_fitness = icp_result.fitness
        icp_rmse = icp_result.inlier_rmse
        
        # Only adopt ICP refinement if fitness exceeds threshold
        # Low fitness indicates poor overlap or bad convergence - keep TEASER++ result
        if icp_fitness >= icp_min_fitness:
            transform = icp_result.transformation
            solution.rotation = transform[:3, :3]
            solution.translation = transform[:3, 3]
            icp_accepted = True

    # Check validity (TEASER++ exposes .valid; keep True as fallback)
    is_valid = getattr(solution, 'valid', True)
    
    if verbose:
        print(f"[TEASER++] Solve time: {solve_time_ms:.2f} ms")
        print(f"[TEASER++] Inliers - Max clique: {num_max_clique}, Rotation: {num_rotation}, Translation: {num_translation}")
        print(f"[TEASER++] Rotation (deg):")
        print(f"{solution.rotation}")
        print(f"[TEASER++] Translation: {solution.translation}")
        if icp_refine:
            status = "ACCEPTED" if icp_accepted else f"REJECTED (fitness < {icp_min_fitness})"
            print(f"[ICP] Robust (TukeyLoss k={voxel_size:.4f}), "
                  f"dist_thresh: {distance_threshold:.4f}, max_iter: {icp_max_iteration}")
            print(f"[ICP] fitness: {icp_fitness:.4f}, rmse: {icp_rmse:.6f} -> {status}")
    
    return RegistrationResult(
        transform=transform,
        rotation=solution.rotation,
        translation=solution.translation,
        valid=is_valid,
        solve_time_ms=solve_time_ms,
        num_correspondences=num_correspondences,
        num_inliers_max_clique=num_max_clique,
        num_inliers_rotation=num_rotation,
        num_inliers_translation=num_translation,
        icp_fitness=icp_fitness,
        icp_rmse=icp_rmse
    )

