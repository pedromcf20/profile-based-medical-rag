"""
Social Media Content Processor

Main coordinator for processing social media content:
1. Download audio from URLs
2. Transcribe audio to text
3. Extract medical claims
4. Prepare content for RAG system integration

Integrated version for the main RAG system.
"""

import os
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from .url_detector import URLDetector
from .downloaders.youtube import YouTubeDownloader
from .transcriber import WhisperTranscriber, TranscriptionProcessor
from .claim_extractor import MedicalClaimExtractor, MedicalClaim

logger = logging.getLogger(__name__)

@dataclass
class ProcessedContent:
    """Result of processing social media content"""
    url: str
    platform: str
    status: str  # 'success', 'error', 'no_claims'
    transcription: str = ""
    claims: List[MedicalClaim] = None
    metadata: Dict[str, Any] = None
    error_message: str = ""
    
    def __post_init__(self):
        if self.claims is None:
            self.claims = []
        if self.metadata is None:
            self.metadata = {}

class MediaProcessor:
    """Main processor for social media content analysis"""
    
    def __init__(self, 
                 whisper_model: str = "base",
                 temp_dir: Optional[str] = None,
                 cleanup_files: bool = True):
        """
        Initialize the media processor.
        
        Args:
            whisper_model: Whisper model size to use
            temp_dir: Directory for temporary files
            cleanup_files: Whether to cleanup temporary files after processing
        """
        self.cleanup_files = cleanup_files
        
        # Initialize components
        self.url_detector = URLDetector()
        self.transcriber = WhisperTranscriber(model_size=whisper_model)
        self.claim_extractor = MedicalClaimExtractor()
        
        # Initialize downloaders
        self.downloaders = {
            'youtube': YouTubeDownloader(temp_dir=temp_dir)
        }
        
        logger.info("MediaProcessor initialized successfully")
    
    def process_url(self, url: str, expected_platform: Optional[str] = None) -> ProcessedContent:
        """
        Process a social media URL end-to-end.
        
        Args:
            url: Social media URL to process
            expected_platform: Expected platform (optional, for validation)
            
        Returns:
            ProcessedContent with results
        """
        logger.info(f"Processing URL: {url}")
        
        try:
            # Step 1: Detect and validate URL
            detection = self.url_detector.detect_url(url)
            if not detection:
                return ProcessedContent(
                    url=url,
                    platform="unknown",
                    status="error",
                    error_message="URL not supported or not detected"
                )
            
            platform, clean_url, video_id = detection
            
            # Validate expected platform if provided
            if expected_platform and platform != expected_platform:
                return ProcessedContent(
                    url=url,
                    platform=platform,
                    status="error",
                    error_message=f"Expected {expected_platform}, detected {platform}"
                )
            
            # Step 2: Download audio
            download_result = self._download_audio(clean_url, platform)
            if download_result["status"] != "success":
                return ProcessedContent(
                    url=url,
                    platform=platform,
                    status="error",
                    error_message=download_result.get("error", "Download failed")
                )
            
            audio_path = download_result["audio_path"]
            metadata = download_result.get("metadata", {})
            
            try:
                # Step 3: Transcribe audio
                transcription_result = self._transcribe_audio(audio_path)
                if transcription_result["status"] != "success":
                    return ProcessedContent(
                        url=url,
                        platform=platform,
                        status="error",
                        error_message=transcription_result.get("error", "Transcription failed"),
                        metadata=metadata
                    )
                
                # Step 4: Process transcription
                raw_text = transcription_result["text"]
                clean_text = TranscriptionProcessor.clean_text(raw_text)
                
                # Step 5: Extract medical claims
                # Note: We let the LLM-based claim extractor determine if there are medical claims
                # rather than using a simple keyword check
                segments = transcription_result.get("segments", [])
                claims = self.claim_extractor.extract_claims(clean_text, segments)
                
                if not claims:
                    return ProcessedContent(
                        url=url,
                        platform=platform,
                        status="no_claims",
                        transcription=clean_text,
                        metadata={
                            **metadata,
                            **transcription_result,
                            'content_summary': TranscriptionProcessor.get_content_summary(clean_text)
                        }
                    )
                
                # Step 6: Success - return processed content
                logger.info(f"Successfully processed {url}: found {len(claims)} claims")
                
                return ProcessedContent(
                    url=url,
                    platform=platform,
                    status="success",
                    transcription=clean_text,
                    claims=claims,
                    metadata={
                        **metadata,
                        **transcription_result,
                        'content_summary': TranscriptionProcessor.get_content_summary(clean_text),
                        'claims_summary': self.claim_extractor.summarize_claims(claims)
                    }
                )
                
            finally:
                # Cleanup audio file
                if self.cleanup_files and audio_path:
                    try:
                        if platform == "youtube":
                            self.downloaders["youtube"].cleanup(audio_path)
                    except Exception as e:
                        logger.warning(f"Cleanup failed for {audio_path}: {e}")
        
        except Exception as e:
            logger.error(f"Error processing URL {url}: {e}", exc_info=True)
            return ProcessedContent(
                url=url,
                platform=detection[0] if detection else "unknown",
                status="error",
                error_message=str(e)
            )
    
    def _download_audio(self, url: str, platform: str) -> Dict[str, Any]:
        """Download audio from the specified platform"""
        if platform not in self.downloaders:
            return {
                "status": "error",
                "error": f"Platform {platform} not supported for download"
            }
        
        downloader = self.downloaders[platform]
        return downloader.download_audio(url)
    
    def _transcribe_audio(self, audio_path: str) -> Dict[str, Any]:
        """Transcribe audio file to text"""
        return self.transcriber.transcribe_with_timestamps(audio_path)
    
    def prepare_for_rag(self, processed_content: ProcessedContent) -> Dict[str, Any]:
        """
        Prepare processed content for integration with RAG system.
        
        Args:
            processed_content: ProcessedContent instance
            
        Returns:
            Dict formatted for RAG system consumption
        """
        if processed_content.status != "success":
            return {
                "status": "error",
                "error": processed_content.error_message,
                "url": processed_content.url
            }
        
        # Format claims for RAG system queries
        claim_queries = []
        for claim in processed_content.claims:
            # Convert claim to a fact-checking query
            query = f"Medical fact-check: {claim.text}"
            claim_queries.append({
                "query": query,
                "claim_type": claim.claim_type,
                "confidence": claim.confidence,
                "original_claim": claim.text
            })
        
        return {
            "status": "success",
            "url": processed_content.url,
            "platform": processed_content.platform,
            "transcription": processed_content.transcription,
            "original_content": {
                "title": processed_content.metadata.get("title", "Unknown"),
                "uploader": processed_content.metadata.get("uploader", "Unknown"),
                "duration": processed_content.metadata.get("duration", 0)
            },
            "claims": claim_queries,
            "claim_count": len(claim_queries),
            "summary": processed_content.metadata.get("claims_summary", {}),
            "context_for_rag": self._create_rag_context(processed_content)
        }
    
    def _create_rag_context(self, processed_content: ProcessedContent) -> str:
        """Create context string for RAG system"""
        context_parts = [
            f"Social media content analysis from {processed_content.platform}:",
            f"Video: {processed_content.metadata.get('title', 'Unknown title')}",
            f"Creator: {processed_content.metadata.get('uploader', 'Unknown creator')}",
            f"Transcription: {processed_content.transcription[:200]}..." if len(processed_content.transcription) > 200 else f"Transcription: {processed_content.transcription}",
            f"Medical claims detected: {len(processed_content.claims)}"
        ]
        
        return "\n".join(context_parts)
    
    def get_supported_platforms(self) -> List[str]:
        """Get list of supported platforms"""
        return self.url_detector.get_supported_platforms()
    
    def add_platform_support(self, platform: str, downloader):
        """
        Add support for a new platform.
        
        Args:
            platform: Platform name
            downloader: Downloader instance for the platform
        """
        self.downloaders[platform] = downloader
        self.url_detector.add_platform_support(platform)
        logger.info(f"Added support for platform: {platform}")