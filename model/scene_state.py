"""
SceneState - Central state management for the scene.

Holds the current mesh, model carousel, and visibility states.
Extends Observable to notify listeners when state changes.
"""

from typing import List, Tuple, Dict, Optional
import open3d as o3d

from model.observable import Observable


class SceneState(Observable):
    """
    Central state for the 3D scene.
    
    Manages:
    - Model carousel (list of meshes that can be cycled through)
    - Current model selection
    - Visibility toggle states (mesh, camera, points)
    
    Example:
        state = SceneState()
        state.set_models([("Teapot", teapot_mesh), ("Bunny", bunny_mesh)])
        state.add_listener(lambda e, **d: print(f"Event: {e}"))
        
        state.switch_to_next_model()  # Notifies 'model_changed'
        state.toggle_visibility('M')  # Notifies 'visibility_changed'
    """
    
    # Standard toggle keys
    TOGGLE_MESH = 'M'
    TOGGLE_CAMERA = 'C'
    TOGGLE_POINTS = 'V'
    
    def __init__(self):
        super().__init__()
        
        # Model carousel
        self._models: List[Tuple[str, o3d.geometry.TriangleMesh]] = []
        self._current_model_index: int = 0
        
        # Visibility states (all start visible)
        self._visibility: Dict[str, bool] = {
            self.TOGGLE_MESH: True,
            self.TOGGLE_CAMERA: True,
            self.TOGGLE_POINTS: True,
        }
    
    # =========================================================================
    # Model Carousel
    # =========================================================================
    
    def set_models(
        self,
        models: List[Tuple[str, o3d.geometry.TriangleMesh]],
        current_index: int = 0
    ) -> None:
        """
        Set the available models for the carousel.
        
        Args:
            models: List of (name, mesh) tuples
            current_index: Starting index in the carousel
        """
        self._models = models
        self._current_model_index = current_index if models else 0
    
    @property
    def models(self) -> List[Tuple[str, o3d.geometry.TriangleMesh]]:
        """Get all available models."""
        return self._models
    
    @property
    def model_count(self) -> int:
        """Get the number of available models."""
        return len(self._models)
    
    @property
    def current_model_index(self) -> int:
        """Get the current model index."""
        return self._current_model_index
    
    @property
    def current_model(self) -> Optional[Tuple[str, o3d.geometry.TriangleMesh]]:
        """Get the current (name, mesh) tuple, or None if no models."""
        if not self._models:
            return None
        return self._models[self._current_model_index]
    
    @property
    def current_mesh(self) -> Optional[o3d.geometry.TriangleMesh]:
        """Get the current mesh, or None if no models."""
        model = self.current_model
        return model[1] if model else None
    
    @property
    def current_model_name(self) -> Optional[str]:
        """Get the current model name, or None if no models."""
        model = self.current_model
        return model[0] if model else None
    
    def switch_to_next_model(self) -> Tuple[Optional[Tuple[str, o3d.geometry.TriangleMesh]], 
                                            Optional[Tuple[str, o3d.geometry.TriangleMesh]]]:
        """
        Switch to the next model in the carousel.
        
        Returns:
            Tuple of (old_model, new_model) where each is (name, mesh) or None
            
        Notifies:
            'model_changed' with old_model, new_model, old_index, new_index
        """
        if len(self._models) < 2:
            return (None, None)
        
        old_index = self._current_model_index
        new_index = (old_index + 1) % len(self._models)
        
        old_model = self._models[old_index]
        new_model = self._models[new_index]
        
        self._current_model_index = new_index
        
        self.notify(
            'model_changed',
            old_model=old_model,
            new_model=new_model,
            old_index=old_index,
            new_index=new_index
        )
        
        return (old_model, new_model)
    
    # =========================================================================
    # Visibility Toggles
    # =========================================================================
    
    def is_visible(self, key: str) -> bool:
        """
        Check if a toggle group is currently visible.
        
        Args:
            key: Toggle key ('M', 'C', 'V')
            
        Returns:
            True if visible, False otherwise
        """
        return self._visibility.get(key.upper(), True)
    
    def set_visibility(self, key: str, visible: bool) -> None:
        """
        Set the visibility of a toggle group.
        
        Args:
            key: Toggle key ('M', 'C', 'V')
            visible: New visibility state
            
        Notifies:
            'visibility_changed' with key and visible
        """
        key = key.upper()
        if key in self._visibility:
            old_visible = self._visibility[key]
            if old_visible != visible:
                self._visibility[key] = visible
                self.notify('visibility_changed', key=key, visible=visible)
    
    def toggle_visibility(self, key: str) -> bool:
        """
        Toggle the visibility of a group.
        
        Args:
            key: Toggle key ('M', 'C', 'V')
            
        Returns:
            New visibility state
            
        Raises:
            KeyError: If key is not a valid toggle key
            
        Notifies:
            'visibility_changed' with key and visible
        """
        key = key.upper()
        if key not in self._visibility:
            raise KeyError(f"Unknown toggle key: '{key}'. Valid keys: {list(self._visibility.keys())}")
        new_visible = not self._visibility[key]
        self._visibility[key] = new_visible
        self.notify('visibility_changed', key=key, visible=new_visible)
        return new_visible
    
    def get_all_visibility(self) -> Dict[str, bool]:
        """Get a copy of all visibility states."""
        return self._visibility.copy()
    
    # =========================================================================
    # Convenience Properties
    # =========================================================================
    
    @property
    def mesh_visible(self) -> bool:
        """Check if mesh is visible."""
        return self._visibility[self.TOGGLE_MESH]
    
    @property
    def camera_visible(self) -> bool:
        """Check if camera geometries are visible."""
        return self._visibility[self.TOGGLE_CAMERA]
    
    @property
    def points_visible(self) -> bool:
        """Check if point cloud is visible."""
        return self._visibility[self.TOGGLE_POINTS]

