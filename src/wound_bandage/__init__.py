"""Wound detection and photorealistic band-aid placement on arm photographs."""

from .config import Settings
from .errors import BandageError
from .pipeline import PlacementResult, run_placement

__all__ = ["Settings", "BandageError", "PlacementResult", "run_placement"]
__version__ = "1.0.0"
