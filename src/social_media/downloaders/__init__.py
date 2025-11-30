"""
Media Downloaders

Platform-specific downloaders for extracting audio from social media content.
"""

from .youtube import YouTubeDownloader

__all__ = [
    'YouTubeDownloader',
]