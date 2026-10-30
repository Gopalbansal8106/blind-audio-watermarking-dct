"""
audio_watermarking package
DCT-based blind audio watermarking system.
"""
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("audio-watermarking")
except PackageNotFoundError:
    __version__ = "0.1.0"
