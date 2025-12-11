"""
RegisterCommand - Perform TEASER++ registration.

Registers accumulated point cloud snapshots using TEASER++.
Uses RegistrationService to maintain separation of concerns.
"""

from typing import TYPE_CHECKING

from controller.commands.base import Command

if TYPE_CHECKING:
    from controller.app_controller import AppController
    from controller.services import RegistrationService


class RegisterCommand(Command):
    """
    Command to perform TEASER++ registration on accumulated snapshots.
    
    Requires at least 2 snapshots. The registration aligns each cloud
    against all previously accumulated clouds.
    
    Uses RegistrationService for the actual registration logic, keeping
    the model layer free of business logic.
    """
    
    def __init__(self, controller: 'AppController', registration_service: 'RegistrationService'):
        """
        Initialize the register command.
        
        Args:
            controller: The application controller
            registration_service: Service for performing registration
        """
        super().__init__(controller)
        self._registration_service = registration_service
    
    @property
    def registration_service(self) -> 'RegistrationService':
        """Get the registration service."""
        return self._registration_service
    
    def can_execute(self) -> bool:
        """Check if we have enough clouds for registration."""
        return self._registration_service.can_register(self.controller.accumulator_state)
    
    def execute(self) -> None:
        """Execute the registration command."""
        accumulator = self.controller.accumulator_state
        
        if not self.can_execute():
            print(f"[TEASER++] Need at least 2 snapshots (have {accumulator.num_clouds})")
            return
        
        try:
            total_time_ms = self._registration_service.register(accumulator, verbose=True)
            # The listener will handle the view refresh
            print(f"           Check 'Accumulated Snapshots' window.")
        except ValueError as e:
            print(f"[TEASER++] {e}")

