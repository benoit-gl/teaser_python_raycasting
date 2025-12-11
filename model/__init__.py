"""
Model layer for MVC architecture.

Provides observable state classes that notify listeners when data changes.
"""

from model.observable import Observable
from model.scene_state import SceneState

__all__ = ['Observable', 'SceneState']

