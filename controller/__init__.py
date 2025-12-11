"""
Controller layer for MVC architecture.

Provides the main application controller that orchestrates models and views,
handles user input, and manages the event loop.

Components:
- AppController: Main orchestrator
- InputHandler: Maps keyboard input to commands
- commands: Command classes for each action
"""

from controller.app_controller import AppController
from controller.input_handler import InputHandler

__all__ = ['AppController', 'InputHandler']


