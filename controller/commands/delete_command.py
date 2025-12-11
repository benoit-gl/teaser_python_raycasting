"""
DeleteLastCommand - Delete the last captured snapshot.

Removes the most recent snapshot from the accumulator.
"""

from controller.commands.base import Command


class DeleteLastCommand(Command):
    """
    Command to delete the last snapshot from the accumulator.
    
    Removes the snapshot and updates the preview color for the next spawn.
    """
    
    def can_execute(self) -> bool:
        """Check if there are snapshots to delete."""
        return self.controller.accumulator_state.num_clouds > 0
    
    def execute(self) -> None:
        """Execute the delete command."""
        if not self.can_execute():
            print("[Delete] No snapshots to remove")
            return
        
        ctrl = self.controller
        accumulator = ctrl.accumulator_state
        removed = accumulator.remove_last()
        # The listener will handle the view refresh
        
        if removed is not None:
            print(f"[Delete] Removed snapshot, {accumulator.num_clouds} remaining")
            ctrl.update_preview_color()

