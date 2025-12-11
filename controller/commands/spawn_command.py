"""
SpawnCommand - Take a high-resolution snapshot.

Captures the current view at configurable resolution and adds it to the accumulator.
"""

import open3d as o3d

from controller.commands.base import Command
from camera import PinholeCamera
from config import SPAWN_RESOLUTION_MULTIPLIER, STARBURST_SEED
from utils import transform_to_camera_frame


class SpawnCommand(Command):
    """
    Command to take a snapshot at high resolution.
    
    Workflow:
    1. Get current camera pose from camera view
    2. Create high-resolution camera (configurable multiplier)
    3. Raycast to generate point cloud
    4. Transform to camera local frame
    5. Add to accumulator with current color
    6. Update live preview color
    """
    
    def can_execute(self) -> bool:
        """Check if raycaster and camera are available."""
        return (
            self.controller.raycaster is not None and
            self.controller.raycasting_camera is not None
        )
    
    def execute(self) -> None:
        """Execute the spawn command."""
        if not self.can_execute():
            print("[Spawn] No raycaster or camera available")
            return
        
        ctrl = self.controller
        
        # Get current camera pose from camera view
        camera_view = ctrl.camera_view
        raycasting_camera = ctrl.raycasting_camera
        
        pose = camera_view.get_current_camera_pose(check_changed=False) if camera_view else None
        if pose is not None:
            position, look_at, up = pose
        else:
            position = raycasting_camera.position
            look_at = raycasting_camera.look_at
            up = raycasting_camera.up
        
        # Create high-resolution camera (configurable multiplier)
        multiplier = SPAWN_RESOLUTION_MULTIPLIER
        original_width, original_height = raycasting_camera.resolution
        new_width, new_height = int(original_width * multiplier), int(original_height * multiplier)
        
        highres_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=(new_width, new_height),
            fov_degrees=raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Raycast at high resolution
        # Use dynamic seed for starburst: base seed + current accumulator size
        # This ensures each snapshot gets a unique ray pattern
        accumulator = ctrl.accumulator_state
        dynamic_seed = STARBURST_SEED + accumulator.num_clouds
        
        print(f"[Spawn] Raycasting at {multiplier}x resolution: {original_width}x{original_height} -> {new_width}x{new_height}")
        hit_points, hit_normals = ctrl.raycaster.cast_from_camera(
            highres_camera,
            strategy=ctrl.raycasting_strategy,
            starburst_seed=dynamic_seed
        )
        
        if len(hit_points) == 0:
            print("[Spawn] No hits from raycasting")
            return
        
        # Transform to camera local frame
        local_points, local_normals = transform_to_camera_frame(
            hit_points, hit_normals, highres_camera.extrinsic_for_raycasting
        )
        
        # Create point cloud
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(local_points)
        cloud.normals = o3d.utility.Vector3dVector(local_normals)
        
        # Apply color (get color BEFORE incrementing counter)
        color = accumulator.preview_color
        color_name = accumulator.preview_color_name
        cloud.paint_uniform_color(color)
        
        # Add to accumulator (this triggers 'cloud_added' event)
        index = accumulator.add_cloud(cloud)
        
        # Only increment counter AFTER successful add
        accumulator.increment_spawn_counter()
        
        print(f"[Snapshot] #{accumulator.spawn_counter} ({color_name}): {len(cloud.points)} points")
        
        # Update live preview color
        ctrl.update_preview_color()

