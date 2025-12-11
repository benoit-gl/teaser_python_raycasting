"""
SpawnCommand - Take a high-resolution snapshot.

Captures the current view at 4x resolution and adds it to the accumulator.
"""

import open3d as o3d

from controller.commands.base import Command
from camera import PinholeCamera
from model import AccumulatorState


class SpawnCommand(Command):
    """
    Command to take a snapshot at 4x resolution.
    
    Workflow:
    1. Get current camera pose from camera view
    2. Create high-resolution camera (4x original)
    3. Raycast to generate point cloud
    4. Transform to camera local frame
    5. Add to accumulator with current color
    6. Update live preview color
    """
    
    def can_execute(self) -> bool:
        """Check if raycaster and camera are available."""
        return (
            self.controller._raycaster is not None and
            self.controller._raycasting_camera is not None
        )
    
    def execute(self) -> None:
        """Execute the spawn command."""
        if not self.can_execute():
            print("[Spawn] No raycaster or camera available")
            return
        
        ctrl = self.controller
        
        # Get current camera pose from camera view
        pose = ctrl._camera_view.get_current_camera_pose(check_changed=False)
        if pose is not None:
            position, look_at, up = pose
        else:
            position = ctrl._raycasting_camera.position
            look_at = ctrl._raycasting_camera.look_at
            up = ctrl._raycasting_camera.up
        
        # Create high-resolution camera (4x)
        original_width, original_height = ctrl._raycasting_camera.resolution
        new_width, new_height = int(original_width * 4), int(original_height * 4)
        
        highres_camera = PinholeCamera(
            position=position,
            look_at=look_at,
            resolution=(new_width, new_height),
            fov_degrees=ctrl._raycasting_camera.fov_degrees,
            up_hint=up
        )
        
        # Raycast at high resolution
        print(f"[Spawn] Raycasting at 4x resolution: {original_width}x{original_height} -> {new_width}x{new_height}")
        hit_points, hit_normals = ctrl._raycaster.cast_from_camera(highres_camera)
        
        if len(hit_points) == 0:
            print("[Spawn] No hits from raycasting")
            return
        
        # Transform to camera local frame
        local_points, local_normals = AccumulatorState.transform_to_camera_frame(
            hit_points, hit_normals, highres_camera.extrinsic_for_raycasting
        )
        
        # Create point cloud
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(local_points)
        cloud.normals = o3d.utility.Vector3dVector(local_normals)
        
        # Apply color
        color = ctrl._accumulator_state.get_current_preview_color()
        color_name = ctrl._accumulator_state.get_current_color_name()
        cloud.paint_uniform_color(color)
        
        ctrl._accumulator_state.increment_spawn_counter()
        
        # Add to accumulator (this triggers 'cloud_added' event)
        index = ctrl._accumulator_state.add_cloud(cloud)
        
        print(f"[Snapshot] #{ctrl._accumulator_state.spawn_counter} ({color_name}): {len(cloud.points)} points")
        
        # Update live preview color
        ctrl._update_preview_color()

