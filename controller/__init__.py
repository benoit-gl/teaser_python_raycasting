"""
Controller layer for MVC architecture.

Provides the main application controller that orchestrates models and views,
handles user input, and manages the event loop.

Components:
- AppController: Main orchestrator
- InputHandler: Maps keyboard input to commands
- commands: Command classes for each action
- sync: Sync handlers for camera and raycast updates
- services: Service classes for business logic (e.g., RegistrationService)
"""

from controller.app_controller import AppController
from controller.input_handler import InputHandler
from controller.sync import CameraSyncHandler, RaycastSyncHandler
from controller.services import RegistrationService

__all__ = [
    'AppController',
    'InputHandler',
    'CameraSyncHandler',
    'RaycastSyncHandler',
    'RegistrationService',
]


