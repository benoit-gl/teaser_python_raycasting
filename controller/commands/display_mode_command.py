"""
ToggleDisplayModeCommand - Toggle between full and downsampled display.

Switches the accumulator view between showing full point clouds
and downsampled versions for better performance.
"""

from controller.commands.base import Command


class ToggleDisplayModeCommand(Command):
    """
    Command to toggle between full and downsampled display mode.
    
    In downsampled mode:
    - Previous clouds are merged and decimated (shown in white)
    - Latest cloud keeps its original color
    
    This improves performance when many snapshots are accumulated.
    """
    
    def can_execute(self) -> bool:
        """Check if there are snapshots to toggle display for."""
        return self.controller._accumulator_state.num_clouds > 0
    
    def execute(self) -> None:
        """Execute the toggle display mode command."""
        if not self.can_execute():
            print("[Display] No snapshots to toggle")
            return
        
        # Toggle mode - the listener will handle the view refresh
        self.controller._accumulator_state.toggle_downsampled_mode()

