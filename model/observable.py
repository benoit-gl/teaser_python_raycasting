"""
Observable base class for the observer pattern.

Provides a foundation for models that need to notify listeners when their
state changes, enabling loose coupling between models and views.
"""

from typing import Callable, List, Any, Dict


class Observable:
    """
    Base class for observable objects in the MVC pattern.
    
    Subclasses can notify listeners when their state changes, allowing
    views and controllers to react without tight coupling.
    
    Example:
        class SceneState(Observable):
            def __init__(self):
                super().__init__()
                self._current_model = None
            
            def set_model(self, model):
                self._current_model = model
                self.notify('model_changed', model=model)
        
        # Usage:
        scene = SceneState()
        scene.add_listener(lambda event, **data: print(f"Event: {event}"))
        scene.set_model(some_mesh)  # Prints: "Event: model_changed"
    """
    
    def __init__(self):
        self._listeners: List[Callable[[str, Any], None]] = []
    
    def add_listener(self, callback: Callable[[str, Any], None]) -> None:
        """
        Register a listener to be notified of state changes.
        
        Args:
            callback: Function that receives (event_type: str, **data)
        """
        if callback not in self._listeners:
            self._listeners.append(callback)
    
    def remove_listener(self, callback: Callable[[str, Any], None]) -> None:
        """
        Unregister a previously registered listener.
        
        Args:
            callback: The callback to remove
        """
        if callback in self._listeners:
            self._listeners.remove(callback)
    
    def notify(self, event_type: str, **data: Dict[str, Any]) -> None:
        """
        Notify all listeners of a state change.
        
        Args:
            event_type: String identifying the type of change (e.g., 'model_changed')
            **data: Additional data to pass to listeners
        """
        for listener in self._listeners:
            try:
                listener(event_type, **data)
            except Exception as e:
                print(f"Warning: Listener error for '{event_type}': {e}")
    
    def clear_listeners(self) -> None:
        """Remove all registered listeners."""
        self._listeners.clear()
    
    @property
    def listener_count(self) -> int:
        """Return the number of registered listeners."""
        return len(self._listeners)

