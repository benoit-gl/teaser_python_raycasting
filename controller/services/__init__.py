"""
Service classes for the controller layer.

Services encapsulate business logic that doesn't belong in models or views,
such as registration orchestration.
"""

from .registration_service import RegistrationService

__all__ = ['RegistrationService']

