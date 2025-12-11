"""
Command classes for the application.

Each command encapsulates a single user action, making the code
testable, extensible, and maintaining clean separation of concerns.
"""

from controller.commands.base import Command
from controller.commands.spawn_command import SpawnCommand
from controller.commands.register_command import RegisterCommand
from controller.commands.toggle_command import ToggleVisibilityCommand
from controller.commands.model_switch_command import ModelSwitchCommand
from controller.commands.delete_command import DeleteLastCommand
from controller.commands.zoom_fit_command import ZoomFitCommand
from controller.commands.display_mode_command import ToggleDisplayModeCommand
from controller.commands.quit_command import QuitCommand
from controller.commands.cycle_strategy_command import CycleStrategyCommand

__all__ = [
    'Command',
    'SpawnCommand',
    'RegisterCommand',
    'ToggleVisibilityCommand',
    'ModelSwitchCommand',
    'DeleteLastCommand',
    'ZoomFitCommand',
    'ToggleDisplayModeCommand',
    'QuitCommand',
    'CycleStrategyCommand',
]

