"""
ModelSwitchCommand - Switch to the next model in the carousel.

Cycles through available models (e.g., Teapot -> Bunny -> Teapot...).
"""

from controller.commands.base import Command


class ModelSwitchCommand(Command):
    """
    Command to switch to the next model in the carousel.
    
    The model switch triggers:
    - View updates (old mesh removed, new mesh added)
    - Raycaster recreation for the new mesh
    - Point cloud re-raycasting
    """
    
    def can_execute(self) -> bool:
        """Check if there are multiple models to switch between."""
        return self.controller._scene_state.model_count >= 2
    
    def execute(self) -> None:
        """Execute the model switch command."""
        if not self.can_execute():
            print("[Model] No carousel configured or only one model available")
            return
        
        # Switch model - the listener will handle view updates
        old_model, new_model = self.controller._scene_state.switch_to_next_model()

