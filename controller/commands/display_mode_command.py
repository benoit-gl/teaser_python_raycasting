"""
ToggleDisplayModeCommand - Cycle through display modes.

Switches the accumulator view between:
- Full point clouds
- Downsampled point clouds
- Mesh reconstruction
"""

from controller.commands.base import Command
from model import DisplayMode


class ToggleDisplayModeCommand(Command):
    """
    Command to cycle through display modes: FULL -> DOWNSAMPLED -> MESH -> FULL.
    
    Modes:
    - FULL: All point clouds shown with original colors
    - DOWNSAMPLED: Previous clouds merged and decimated (white), latest keeps color
    - MESH: Poisson surface reconstruction from all merged point clouds
    """
    
    def can_execute(self) -> bool:
        """Check if there are snapshots to cycle display for."""
        return self.controller.accumulator_state.num_clouds > 0
    
    def execute(self) -> None:
        """Execute the cycle display mode command."""
        if not self.can_execute():
            print("[Display] No snapshots to cycle")
            return
        
        # Cycle mode - the listener will handle the view refresh
        new_mode = self.controller.accumulator_state.cycle_display_mode()
        mode_name = new_mode.value.upper()
        print(f"[Display] Mode: {mode_name}")

