"""
InputHandler - Maps keyboard input to commands.

Centralizes key binding definitions and routes input to the appropriate
command objects. This decouples input handling from business logic.
"""

from typing import Dict, Callable, Optional, TYPE_CHECKING
import open3d as o3d

from config import SPAWN_RESOLUTION_MULTIPLIER
from controller.commands import (
    Command,
    SpawnCommand,
    RegisterCommand,
    ToggleVisibilityCommand,
    ModelSwitchCommand,
    DeleteLastCommand,
    ZoomFitCommand,
    ToggleDisplayModeCommand,
    QuitCommand,
    CycleStrategyCommand,
)

if TYPE_CHECKING:
    from controller.app_controller import AppController
    from controller.services import RegistrationService


class InputHandler:
    """
    Handles keyboard input and routes to commands.
    
    Key bindings are defined in KEY_BINDINGS class variable.
    Commands are created once and reused for efficiency.
    
    Example:
        handler = InputHandler(controller)
        
        # Register callbacks on a view
        handler.register_on_view(scene_view)
        
        # Or get the callback dict for manual registration
        callbacks = handler.get_callbacks()
    """
    
    # Key code constants
    KEY_SPACE = 32
    KEY_Q = ord('Q')
    KEY_X = ord('X')
    KEY_F = ord('F')
    KEY_G = ord('G')
    KEY_Z = ord('Z')
    KEY_M = ord('M')
    KEY_C = ord('C')
    KEY_V = ord('V')
    KEY_A = ord('A')
    KEY_DELETE = 261  # GLFW key code for DELETE
    
    # Map of key codes to action names
    KEY_BINDINGS: Dict[int, str] = {
        KEY_SPACE: 'spawn',
        KEY_Q: 'quit',
        KEY_X: 'toggle_display_mode',
        KEY_F: 'switch_model',
        KEY_G: 'register',
        KEY_Z: 'zoom_fit',
        KEY_M: 'toggle_mesh',
        KEY_C: 'toggle_camera',
        KEY_V: 'toggle_points',
        KEY_A: 'cycle_strategy',
        KEY_DELETE: 'delete_last',
    }
    
    def __init__(
        self,
        controller: 'AppController',
        registration_service: Optional['RegistrationService'] = None
    ):
        """
        Initialize the input handler.
        
        Args:
            controller: The application controller to route commands to
            registration_service: Service for TEASER++ registration (optional,
                                  will be created with defaults if not provided)
        """
        self._controller = controller
        self._registration_service = registration_service
        self._commands = self._create_commands()
    
    def _create_commands(self) -> Dict[str, Command]:
        """
        Create all command objects.
        
        Returns:
            Dict mapping action names to Command instances
        """
        ctrl = self._controller
        
        # Create registration service if not provided
        if self._registration_service is None:
            from controller.services import RegistrationService
            self._registration_service = RegistrationService()
        
        return {
            'spawn': SpawnCommand(ctrl),
            'quit': QuitCommand(ctrl),
            'toggle_display_mode': ToggleDisplayModeCommand(ctrl),
            'switch_model': ModelSwitchCommand(ctrl),
            'register': RegisterCommand(ctrl, self._registration_service),
            'zoom_fit': ZoomFitCommand(ctrl),
            'toggle_mesh': ToggleVisibilityCommand(ctrl, 'M'),
            'toggle_camera': ToggleVisibilityCommand(ctrl, 'C'),
            'toggle_points': ToggleVisibilityCommand(ctrl, 'V'),
            'cycle_strategy': CycleStrategyCommand(ctrl),
            'delete_last': DeleteLastCommand(ctrl),
        }
    
    def get_command(self, action: str) -> Command:
        """
        Get a command by action name.
        
        This method is provided as a public API for external callers and testing.
        
        Args:
            action: The action name (e.g., 'spawn', 'quit')
            
        Returns:
            The command instance, or None if not found
        """
        return self._commands.get(action)
    
    def handle_key(self, key: int) -> bool:
        """
        Handle a key press programmatically.
        
        This method is provided as a public API for external callers and testing.
        Internal event handling uses get_callbacks() to register directly with Open3D.
        
        Args:
            key: The key code (e.g., ord('G'), KEY_SPACE)
            
        Returns:
            True if the key was handled, False otherwise
        """
        action = self.KEY_BINDINGS.get(key)
        if action is None:
            return False
        
        command = self._commands.get(action)
        if command is None:
            return False
        
        command.execute()
        return True
    
    def _make_callback(self, action: str) -> Callable:
        """
        Create an Open3D callback for an action.
        
        Args:
            action: The action name
            
        Returns:
            Callback function with Open3D signature
        """
        command = self._commands.get(action)
        
        def callback(vis: o3d.visualization.VisualizerWithKeyCallback) -> bool:
            if command is not None:
                command.execute()
            return False  # Continue event loop
        
        return callback
    
    def get_callbacks(self) -> Dict[int, Callable]:
        """
        Get all key callbacks for registration.
        
        Returns:
            Dict mapping key codes to callback functions
        """
        callbacks = {}
        for key_code, action in self.KEY_BINDINGS.items():
            callbacks[key_code] = self._make_callback(action)
        return callbacks
    
    def register_on_view(self, view) -> None:
        """
        Register all key callbacks on a view.
        
        Args:
            view: A view with register_key_callbacks method
        """
        view.register_key_callbacks(self.get_callbacks())
    
    @classmethod
    def get_key_help(cls) -> Dict[str, str]:
        """
        Get human-readable key help.
        
        Returns:
            Dict mapping key names to action descriptions
        """
        key_names = {
            cls.KEY_SPACE: 'SPACE',
            cls.KEY_Q: 'Q',
            cls.KEY_X: 'X',
            cls.KEY_F: 'F',
            cls.KEY_G: 'G',
            cls.KEY_Z: 'Z',
            cls.KEY_M: 'M',
            cls.KEY_C: 'C',
            cls.KEY_V: 'V',
            cls.KEY_A: 'A',
            cls.KEY_DELETE: 'DEL',
        }
        
        action_descriptions = {
            'spawn': f'Take snapshot ({SPAWN_RESOLUTION_MULTIPLIER}x resolution)',
            'quit': 'Quit',
            'toggle_display_mode': 'Cycle display mode (full/downsampled/hybrid/mesh)',
            'switch_model': 'Forward to next model',
            'register': 'Global registration (TEASER++)',
            'zoom_fit': 'Zoom to fit (accumulator view)',
            'toggle_mesh': 'Toggle mesh visibility',
            'toggle_camera': 'Toggle camera visibility',
            'toggle_points': 'Toggle point cloud visibility',
            'cycle_strategy': 'Cycle raycasting strategy (viewport/starburst)',
            'delete_last': 'Delete last snapshot',
        }
        
        result = {}
        for key_code, action in cls.KEY_BINDINGS.items():
            key_name = key_names.get(key_code, f'Key({key_code})')
            description = action_descriptions.get(action, action)
            result[key_name] = description
        
        return result

