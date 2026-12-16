"""HW-SSDCL: Split-Space Decoupled Contrastive Graph Learning of Handwriting.

Public API re-exports the classes a user is most likely to touch.
"""
from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("hwssdcl")
except PackageNotFoundError:  # editable install, metadata missing
    __version__ = "1.0.0"

__all__ = ["__version__"]
