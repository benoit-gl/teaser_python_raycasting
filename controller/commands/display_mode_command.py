"""
ToggleDisplayModeCommand - Cycle through display modes.

Switches the accumulator view between:
- Full point clouds
- Downsampled point clouds
- Hybrid (mesh of all except last + last as point cloud)
- Mesh reconstruction
"""

from controller.commands.base import Command
from model import DisplayMode


class ToggleDisplayModeCommand(Command):
    """
    Command to cycle through display modes.
    
    With multiple clouds: FULL -> DOWNSAMPLED -> HYBRID -> MESH -> FULL
    With single cloud: FULL -> DOWNSAMPLED -> HYBRID -> FULL (skips MESH)
    
    Modes:
    - FULL: All point clouds shown with original colors
    - DOWNSAMPLED: Previous clouds merged and decimated (white), latest keeps color
    - HYBRID: Mesh of all clouds except last, plus last cloud as point cloud
              (If only one cloud, displays it as mesh)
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

