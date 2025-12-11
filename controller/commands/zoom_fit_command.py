"""
ZoomFitCommand - Zoom the accumulator view to fit all snapshots.

Recenters and zooms the accumulator view to show all captured clouds.
"""

from controller.commands.base import Command


class ZoomFitCommand(Command):
    """
    Command to zoom the accumulator view to fit all snapshots.
    
    Calculates the bounding box of all points and adjusts the camera
    to frame them properly.
    """
    
    def can_execute(self) -> bool:
        """Check if there are snapshots to frame."""
        return self.controller._accumulator_state.num_clouds > 0
    
    def execute(self) -> None:
        """Execute the zoom to fit command."""
        if not self.can_execute():
            print("[Zoom] No snapshots to frame")
            return
        
        ctrl = self.controller
        all_points = ctrl._accumulator_state.get_all_points()
        
        if len(all_points) > 0:
            ctrl._accumulator_view.zoom_to_fit(all_points)
            print(f"[Zoom] Fitted {ctrl._accumulator_state.num_clouds} snapshots")

