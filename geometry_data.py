"""
Geometry Data Module

Provides functions to load common 3D meshes for testing and examples.
Meshes are automatically downloaded and cached in the example_data directory.

Usage:
    from geometry_data import load_teapot, load_bunny

    teapot = load_teapot()
    bunny = load_bunny()
"""

import os
import tarfile
import urllib.request
import open3d as o3d

# ============================================================================
# Configuration
# ============================================================================

# Base directory for cached mesh data
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "example_data"))

# Mesh sources
_MESH_SOURCES = {
    "teapot": {
        "url": "https://graphics.stanford.edu/courses/cs148-10-summer/as3/code/as3/teapot.obj",
        "filename": "teapot.obj",
        "default_scale": 0.15,
    },
    "bunny": {
        "url": "http://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz",
        "archive": "bunny.tar.gz",
        "filename": "bunny/reconstruction/bun_zipper_res3.ply",
        "default_scale": 0.15,
    },
}


# ============================================================================
# Internal Helpers
# ============================================================================

def _ensure_data_dir():
    """Create the data directory if it doesn't exist"""
    os.makedirs(_DATA_DIR, exist_ok=True)


def _download_file(url: str, target_path: str) -> bool:
    """Download a file from URL to target path"""
    print(f"Downloading from {url}...")
    try:
        urllib.request.urlretrieve(url, target_path)
        print(f"  Saved to: {target_path}")
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def _create_fallback_mesh():
    """Create a fallback torus mesh when loading fails"""
    print("Creating fallback mesh (torus)...")
    mesh = o3d.geometry.TriangleMesh.create_torus(torus_radius=1.0, tube_radius=0.4)
    mesh.compute_vertex_normals()
    return mesh


def _normalize_mesh(mesh, target_scale: float = 0.15):
    """Center mesh at origin and scale to target size"""
    mesh.translate(-mesh.get_center())
    
    bbox = mesh.get_axis_aligned_bounding_box()
    max_extent = max(bbox.get_extent())
    if max_extent > 0:
        mesh.scale(target_scale / max_extent, center=[0, 0, 0])
    
    return mesh


def _load_mesh_file(path: str) -> o3d.geometry.TriangleMesh:
    """Load a mesh from file, handling different formats"""
    if path.endswith('.ply'):
        mesh = o3d.io.read_triangle_mesh(path)
    elif path.endswith('.obj'):
        mesh = o3d.io.read_triangle_mesh(path)
    elif path.endswith('.pcd'):
        # Convert point cloud to mesh via ball pivoting
        pcd = o3d.io.read_point_cloud(path)
        pcd.estimate_normals()
        radii = [0.005, 0.01, 0.02, 0.04]
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd, o3d.utility.DoubleVector(radii)
        )
    else:
        mesh = o3d.io.read_triangle_mesh(path)
    
    return mesh


# ============================================================================
# Public API
# ============================================================================

def load_teapot(scale: float = None, center: bool = True) -> o3d.geometry.TriangleMesh:
    """
    Load the Utah teapot mesh
    
    Downloads the mesh from Stanford's graphics course repository if not cached.
    
    Args:
        scale: Target scale (max extent). If None, uses default (0.15)
        center: If True, center mesh at origin
    
    Returns:
        Open3D TriangleMesh of the Utah teapot
    """
    config = _MESH_SOURCES["teapot"]
    mesh_path = os.path.join(_DATA_DIR, config["filename"])
    target_scale = scale if scale is not None else config["default_scale"]
    
    # Download if not present
    if not os.path.exists(mesh_path):
        _ensure_data_dir()
        if not _download_file(config["url"], mesh_path):
            mesh = _create_fallback_mesh()
            return _normalize_mesh(mesh, target_scale) if center else mesh
    
    print(f"Loading teapot from: {mesh_path}")
    mesh = _load_mesh_file(mesh_path)
    
    if not mesh.has_triangles():
        print("Warning: Mesh has no triangles, using fallback...")
        mesh = _create_fallback_mesh()
    
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    
    if center:
        mesh = _normalize_mesh(mesh, target_scale)
    
    return mesh


def _extract_from_tarball(archive_path: str, member_path: str, output_dir: str) -> str:
    """Extract a specific file from a tar.gz archive"""
    print(f"Extracting {member_path} from archive...")
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            # Extract the specific member
            tar.extract(member_path, path=output_dir)
            extracted_path = os.path.join(output_dir, member_path)
            print(f"  Extracted to: {extracted_path}")
            return extracted_path
    except Exception as e:
        print(f"  Extraction failed: {e}")
        return None


def load_bunny(scale: float = None, center: bool = True) -> o3d.geometry.TriangleMesh:
    """
    Load the Stanford bunny mesh
    
    Downloads the mesh from Stanford's 3D Scanning Repository if not cached.
    
    Args:
        scale: Target scale (max extent). If None, uses default (0.15)
        center: If True, center mesh at origin
    
    Returns:
        Open3D TriangleMesh of the Stanford bunny
    """
    config = _MESH_SOURCES["bunny"]
    mesh_path = os.path.join(_DATA_DIR, config["filename"])
    archive_path = os.path.join(_DATA_DIR, config["archive"])
    target_scale = scale if scale is not None else config["default_scale"]
    
    # Download and extract if not present
    if not os.path.exists(mesh_path):
        _ensure_data_dir()
        
        # Download the archive if needed
        if not os.path.exists(archive_path):
            if not _download_file(config["url"], archive_path):
                print("Download failed, using fallback...")
                mesh = _create_fallback_mesh()
                return _normalize_mesh(mesh, target_scale) if center else mesh
        
        # Extract the PLY file from the archive
        extracted = _extract_from_tarball(archive_path, config["filename"], _DATA_DIR)
        if extracted is None:
            print("Extraction failed, using fallback...")
            mesh = _create_fallback_mesh()
            return _normalize_mesh(mesh, target_scale) if center else mesh
    
    print(f"Loading bunny from: {mesh_path}")
    mesh = _load_mesh_file(mesh_path)
    
    if not mesh.has_triangles():
        print("Warning: Mesh has no triangles, using fallback...")
        mesh = _create_fallback_mesh()
    
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    
    if center:
        mesh = _normalize_mesh(mesh, target_scale)
    
    return mesh


def get_data_directory() -> str:
    """Return the path to the example data directory"""
    return _DATA_DIR


def list_available_meshes() -> list:
    """Return list of available mesh names"""
    return list(_MESH_SOURCES.keys())

