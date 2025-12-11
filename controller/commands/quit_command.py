"""
QuitCommand - Request application exit.

Signals the controller to close all windows and exit gracefully.
"""

from controller.commands.base import Command


class QuitCommand(Command):
    """
    Command to quit the application.
    
    Sets the quit flag which the event loop checks to exit gracefully.
    """
    
    def execute(self) -> None:
        """Execute the quit command."""
        print("[Quit] Closing all windows...")
        self.controller._quit_requested = True

