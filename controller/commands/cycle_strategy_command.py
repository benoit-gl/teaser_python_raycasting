"""
CycleStrategyCommand - Cycle through raycasting strategies.

Toggles between 'viewport' and 'starburst' raycasting modes.
"""

from controller.commands.base import Command


# Available strategies in cycle order
STRATEGIES = ["viewport", "starburst"]


class CycleStrategyCommand(Command):
    """
    Command to cycle through raycasting strategies.
    
    Updates the controller's raycasting_strategy and triggers
    a re-raycast to show the new strategy immediately.
    """
    
    def can_execute(self) -> bool:
        """Always executable."""
        return True
    
    def execute(self) -> None:
        """Execute the cycle strategy command."""
        ctrl = self.controller
        
        # Get current strategy index
        current = ctrl.raycasting_strategy
        try:
            current_idx = STRATEGIES.index(current)
        except ValueError:
            current_idx = 0
        
        # Cycle to next strategy
        next_idx = (current_idx + 1) % len(STRATEGIES)
        new_strategy = STRATEGIES[next_idx]
        
        # Update controller state
        ctrl.raycasting_strategy = new_strategy
        
        print(f"[Strategy] Switched to: {new_strategy}")
        
        # Trigger re-raycast to show change immediately
        if ctrl.raycaster is not None and ctrl.raycasting_camera is not None:
            ctrl._raycast_sync.update()

