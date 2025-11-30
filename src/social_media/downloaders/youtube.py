"""
YouTube Audio Downloader

Downloads audio from YouTube URLs for transcription and analysis.
Integrated version for the main RAG system.
"""

import os
import subprocess
import tempfile
import logging
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class YouTubeDownloader:
    """Downloads audio from YouTube URLs"""
    
    def __init__(self, temp_dir: Optional[str] = None):
        """
        Initialize YouTube downloader.
        
        Args:
            temp_dir: Directory for temporary files. Uses system temp if None.
        """
        self.temp_dir = temp_dir or tempfile.gettempdir()
        self.yt_dlp_path = self._find_yt_dlp()
    
    def _find_yt_dlp(self) -> str:
        """Find yt-dlp executable path"""
        # Try common locations
        possible_paths = [
            '/mounts/pedro/.local/bin/yt-dlp',  # User install location
            'yt-dlp',  # System PATH
            '/usr/local/bin/yt-dlp',  # System install
        ]
        
        for path in possible_paths:
            try:
                result = subprocess.run([path, '--version'], 
                                      capture_output=True, timeout=5)
                if result.returncode == 0:
                    logger.info(f"Found yt-dlp at: {path}")
                    return path
            except (subprocess.TimeoutExpired, FileNotFoundError):
                continue
        
        # Fallback to system PATH
        logger.warning("yt-dlp not found in common locations, using system PATH")
        return 'yt-dlp'
    
    def is_youtube_url(self, url: str) -> bool:
        """Check if URL is from YouTube"""
        if not url:
            return False
        return 'youtube.com' in url.lower() or 'youtu.be' in url.lower()
    
    def download_audio(self, url: str) -> Dict[str, Any]:
        """
        Download audio from YouTube URL.
        
        Args:
            url: YouTube URL (including shorts)
            
        Returns:
            Dict with audio_path, metadata, and status
        """
        if not self.is_youtube_url(url):
            return {
                'status': 'error',
                'error': 'Not a YouTube URL',
                'url': url
            }
        
        # Generate temp filename
        temp_name = f"youtube_audio_{hash(url) % 10000}"
        output_path = os.path.join(self.temp_dir, f"{temp_name}.wav")
        
        try:
            # Use yt-dlp to download audio only
            # For YouTube Shorts, we need to skip formats that don't have audio
            cmd = [
                self.yt_dlp_path,
                '--extract-audio',
                '--audio-format', 'wav',
                '--audio-quality', '0',  # Best quality
                '--output', output_path.replace('.wav', '.%(ext)s'),
                '--no-playlist',
                '--format', 'bestaudio/best',  # Explicitly request audio
                '--no-check-certificates',  # Skip certificate validation
                # Note: --max-duration not available in all yt-dlp versions
                url
            ]
            
            logger.info(f"Downloading audio from YouTube: {url}")
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=120  # 2 minute timeout for shorts
            )
            
            if result.returncode != 0:
                return {
                    'status': 'error',
                    'error': f'Download failed: {result.stderr}',
                    'url': url
                }
            
            # Find actual output file
            actual_path = self._find_audio_file(output_path)
            if not actual_path:
                return {
                    'status': 'error',
                    'error': 'Audio file not found after download',
                    'url': url
                }
            
            # Get metadata
            metadata = self._get_video_info(url)
            
            return {
                'status': 'success',
                'audio_path': actual_path,
                'url': url,
                'metadata': metadata
            }
            
        except subprocess.TimeoutExpired:
            return {
                'status': 'error',
                'error': 'Download timeout',
                'url': url
            }
        except Exception as e:
            logger.error(f"Error downloading audio: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'url': url
            }
    
    def _find_audio_file(self, expected_path: str) -> Optional[str]:
        """Find the actual output file (yt-dlp might change extension)"""
        base_path = expected_path.replace('.wav', '')
        possible_extensions = ['.wav', '.m4a', '.mp3', '.opus']
        
        for ext in possible_extensions:
            potential_path = base_path + ext
            if os.path.exists(potential_path):
                return potential_path
        return None
    
    def _get_video_info(self, url: str) -> Dict[str, Any]:
        """Get video metadata without downloading"""
        try:
            cmd = [
                self.yt_dlp_path,
                '--dump-json',
                '--no-playlist',
                url
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                import json
                data = json.loads(result.stdout)
                return {
                    'title': data.get('title', 'Unknown'),
                    'uploader': data.get('uploader', 'Unknown'),
                    'duration': data.get('duration', 0),
                    'view_count': data.get('view_count', 0),
                    'upload_date': data.get('upload_date', 'Unknown'),
                    'description': data.get('description', '')[:500] + '...' if data.get('description') else ''
                }
        except Exception as e:
            logger.warning(f"Could not get video info: {e}")
        
        return {
            'title': 'Unknown',
            'uploader': 'Unknown',
            'duration': 0,
            'view_count': 0,
            'upload_date': 'Unknown',
            'description': ''
        }
    
    def cleanup(self, audio_path: str):
        """Remove downloaded audio file"""
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
                logger.info(f"Cleaned up: {audio_path}")
        except Exception as e:
            logger.warning(f"Could not cleanup {audio_path}: {e}")
    
    def get_audio_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds using ffprobe"""
        try:
            cmd = [
                'ffprobe',
                '-v', 'quiet',
                '-show_entries', 'format=duration',
                '-of', 'csv=p=0',
                audio_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                return float(result.stdout.strip())
        except Exception as e:
            logger.warning(f"Could not get audio duration: {e}")
        
        return 0.0