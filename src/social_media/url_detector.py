"""
URL Detection and Classification

Detects and classifies social media URLs in user messages.
"""

import re
import logging
from typing import Optional, Tuple, Dict, List

logger = logging.getLogger(__name__)

class URLDetector:
    """Detect and classify social media URLs in user messages"""
    
    # Platform-specific URL patterns
    PATTERNS = {
        'youtube': [
            r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]+)',
            r'(?:https?://)?(?:www\.)?youtu\.be/([a-zA-Z0-9_-]+)',
            r'(?:https?://)?(?:www\.)?youtube\.com/shorts/([a-zA-Z0-9_-]+)',
            r'(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]+)',
            r'(?:https?://)?(?:m\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]+)',
        ],
        'instagram': [
            r'(?:https?://)?(?:www\.)?instagram\.com/p/([a-zA-Z0-9_-]+)',
            r'(?:https?://)?(?:www\.)?instagram\.com/reel/([a-zA-Z0-9_-]+)',
            r'(?:https?://)?(?:www\.)?instagram\.com/tv/([a-zA-Z0-9_-]+)',
        ],
        # Future platform support
        'tiktok': [
            r'(?:https?://)?(?:www\.)?tiktok\.com/@[\w\.-]+/video/(\d+)',
            r'(?:https?://)?vm\.tiktok\.com/([a-zA-Z0-9]+)',
        ],
        'twitter': [
            r'(?:https?://)?(?:www\.)?twitter\.com/\w+/status/(\d+)',
            r'(?:https?://)?(?:www\.)?x\.com/\w+/status/(\d+)',
        ]
    }
    
    def __init__(self):
        """Initialize the URL detector"""
        self.supported_platforms = ['youtube']  # Only YouTube for now
        logger.info(f"URLDetector initialized. Supported platforms: {self.supported_platforms}")
    
    def detect_url(self, message: str) -> Optional[Tuple[str, str, str]]:
        """
        Detect social media URL in message.
        
        Args:
            message: User message that may contain URLs
            
        Returns:
            Tuple of (platform, full_url, video_id) or None if no URL found
        """
        if not message or not isinstance(message, str):
            return None
        
        # Check each supported platform
        for platform in self.supported_platforms:
            if platform not in self.PATTERNS:
                continue
                
            for pattern in self.PATTERNS[platform]:
                match = re.search(pattern, message, re.IGNORECASE)
                if match:
                    video_id = match.group(1)
                    full_url = self._reconstruct_url(platform, video_id, match.group(0))
                    
                    logger.info(f"Detected {platform} URL: {full_url}")
                    return platform, full_url, video_id
        
        return None
    
    def _reconstruct_url(self, platform: str, video_id: str, original_match: str) -> str:
        """
        Reconstruct a clean, canonical URL for the platform.
        
        Args:
            platform: Platform name (youtube, instagram, etc.)
            video_id: Extracted video ID
            original_match: Original matched URL string
            
        Returns:
            Clean, canonical URL
        """
        if platform == 'youtube':
            # Always use standard youtube.com/watch format for consistency
            return f"https://www.youtube.com/watch?v={video_id}"
        elif platform == 'instagram':
            # Determine if it's a post, reel, or TV
            if '/reel/' in original_match:
                return f"https://www.instagram.com/reel/{video_id}"
            elif '/tv/' in original_match:
                return f"https://www.instagram.com/tv/{video_id}"
            else:
                return f"https://www.instagram.com/p/{video_id}"
        else:
            # For unsupported platforms, return original
            return original_match
    
    def extract_all_urls(self, message: str) -> List[Tuple[str, str, str]]:
        """
        Extract all social media URLs from a message.
        
        Args:
            message: User message
            
        Returns:
            List of tuples (platform, full_url, video_id)
        """
        urls = []
        
        for platform in self.supported_platforms:
            if platform not in self.PATTERNS:
                continue
                
            for pattern in self.PATTERNS[platform]:
                matches = re.finditer(pattern, message, re.IGNORECASE)
                for match in matches:
                    video_id = match.group(1)
                    full_url = self._reconstruct_url(platform, video_id, match.group(0))
                    urls.append((platform, full_url, video_id))
        
        return urls
    
    def is_supported_platform(self, url: str) -> bool:
        """
        Check if URL is from a supported platform.
        
        Args:
            url: URL to check
            
        Returns:
            True if supported, False otherwise
        """
        detection = self.detect_url(url)
        return detection is not None
    
    def get_supported_platforms(self) -> List[str]:
        """Get list of supported platforms"""
        return self.supported_platforms.copy()
    
    def add_platform_support(self, platform: str):
        """
        Add support for a platform (must have patterns defined).
        
        Args:
            platform: Platform name to add support for
        """
        if platform in self.PATTERNS and platform not in self.supported_platforms:
            self.supported_platforms.append(platform)
            logger.info(f"Added support for platform: {platform}")
        else:
            logger.warning(f"Cannot add support for {platform}: patterns not defined or already supported")


def test_url_detector():
    """Test the URL detector with various URL formats"""
    detector = URLDetector()
    
    test_cases = [
        "Check this video: https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "Short link: https://youtu.be/dQw4w9WgXcQ", 
        "YouTube short: https://www.youtube.com/shorts/abc123",
        "No URL in this message",
        "Instagram reel: https://www.instagram.com/reel/ABC123 (not supported yet)",
        "Multiple URLs: https://youtu.be/video1 and https://youtube.com/watch?v=video2",
    ]
    
    print("Testing URL Detector:")
    print("=" * 50)
    
    for i, message in enumerate(test_cases, 1):
        print(f"\nTest {i}: {message}")
        result = detector.detect_url(message)
        if result:
            platform, url, video_id = result
            print(f"  ✅ Detected: {platform} | {video_id} | {url}")
        else:
            print(f"  ❌ No supported URL detected")
        
        # Test extract_all_urls
        all_urls = detector.extract_all_urls(message)
        if all_urls and len(all_urls) > 1:
            print(f"  📝 Multiple URLs found: {len(all_urls)}")


if __name__ == "__main__":
    test_url_detector()