"""
ToggleVisibilityCommand - Toggle visibility of geometry groups.

Toggles the visibility of mesh (M), camera (C), or points (V) in the scene view.
"""

from typing import TYPE_CHECKING

from controller.commands.base import Command

if TYPE_CHECKING:
    from controller.app_controller import AppController


class ToggleVisibilityCommand(Command):
    """
    Command to toggle visibility of a geometry group.
    
    Supports the standard toggle keys:
    - 'M': Mesh visibility
    - 'C': Camera geometries visibility
    - 'V': Point cloud visibility
    """
    
    def __init__(self, controller: 'AppController', key: str):
        """
        Initialize the toggle command.
        
        Args:
            controller: The application controller
            key: The toggle key ('M', 'C', or 'V')
        """
        super().__init__(controller)
        self._key = key.upper()
    
    @property
    def key(self) -> str:
        """Get the toggle key."""
        return self._key
    
    def execute(self) -> None:
        """Execute the toggle command."""
        visible = self.controller.scene_state.toggle_visibility(self._key)
        # The listener will handle the view updates
        
        labels = {'M': 'mesh', 'C': 'camera', 'V': 'point cloud'}
        print(f"[Toggle] {labels.get(self._key, self._key)}: {'ON' if visible else 'OFF'}")


def create_toggle_commands(controller: 'AppController') -> dict:
    """
    Create toggle commands for all standard keys.
    
    Args:
        controller: The application controller
        
    Returns:
        Dict mapping key characters to commands
    """
    return {
        'M': ToggleVisibilityCommand(controller, 'M'),
        'C': ToggleVisibilityCommand(controller, 'C'),
        'V': ToggleVisibilityCommand(controller, 'V'),
    }

