"""Errors the CLI reports as one clear line instead of a traceback.

Every failure a user can cause (a missing file, a photo with no wound in it, a
band-aid that will not fit the frame) raises a subclass of :class:`BandageError`.
Anything else is a bug and is allowed to raise its own exception.
"""


class BandageError(Exception):
    """Base class for expected failures with a message meant for the user."""


class ImageReadError(BandageError):
    """The path is missing, unreadable, or not a decodable image."""


class ImageTooSmallError(BandageError):
    """The image is too small to place a band-aid at a sensible scale."""


class NoSkinFoundError(BandageError):
    """No skin-coloured region large enough to look like an arm was found."""


class ModelUnavailableError(BandageError):
    """The pretrained weights or the ONNX runtime could not be used."""


class ImplausibleMaskError(BandageError):
    """The detector's mask is not a plausible single wound inside the frame."""


class NoWoundFoundError(BandageError):
    """Detection ran but found no wound-like region above the thresholds."""


class EmptyMaskError(BandageError):
    """The wound mask was empty after refinement."""


class PlacementOutOfBoundsError(BandageError):
    """The band-aid cannot be fitted inside the frame without leaving it."""
