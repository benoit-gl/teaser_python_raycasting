"""
Base Command interface.

Commands encapsulate actions that can be triggered by user input.
This follows the Command Pattern for clean separation of concerns.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from controller.app_controller import AppController


class Command(ABC):
    """
    Abstract base class for all commands.
    
    Commands encapsulate a single action with its required context.
    Each command receives a reference to the controller to access
    models, views, and other application state.
    
    Example:
        class MyCommand(Command):
            def execute(self) -> None:
                # Access controller state
                self.controller.scene_state.do_something()
    """
    
    def __init__(self, controller: 'AppController'):
        """
        Initialize the command with a controller reference.
        
        Args:
            controller: The application controller providing access to state
        """
        self._controller = controller
    
    @property
    def controller(self) -> 'AppController':
        """Get the controller reference."""
        return self._controller
    
    @abstractmethod
    def execute(self) -> None:
        """
        Execute the command.
        
        Subclasses must implement this method to define the action.
        """
        pass
    
    def can_execute(self) -> bool:
        """
        Check if the command can be executed.
        
        Override in subclasses to add precondition checks.
        
        Returns:
            True if the command can execute, False otherwise
        """
        return True

