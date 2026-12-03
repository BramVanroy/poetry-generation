"""Generating poetry with LLMs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("poetry-gen")
except PackageNotFoundError:
    __version__ = "unknown"


__all__ = ["__version__"]
