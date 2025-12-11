"""
RegisterCommand - Perform TEASER++ registration.

Registers accumulated point cloud snapshots using TEASER++.
"""

from controller.commands.base import Command


class RegisterCommand(Command):
    """
    Command to perform TEASER++ registration on accumulated snapshots.
    
    Requires at least 2 snapshots. The registration aligns each cloud
    against all previously accumulated clouds.
    """
    
    def can_execute(self) -> bool:
        """Check if we have enough clouds for registration."""
        return self.controller._accumulator_state.num_clouds >= 2
    
    def execute(self) -> None:
        """Execute the registration command."""
        accumulator = self.controller._accumulator_state
        
        if not self.can_execute():
            print(f"[TEASER++] Need at least 2 snapshots (have {accumulator.num_clouds})")
            return
        
        try:
            total_time_ms = accumulator.perform_registration(verbose=True)
            # The listener will handle the view refresh
            print(f"           Check 'Accumulated Snapshots' window.")
        except ValueError as e:
            print(f"[TEASER++] {e}")

