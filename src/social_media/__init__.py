"""
Social Media Content Analysis Module

This module provides functionality for analyzing social media content (YouTube, Instagram, etc.)
for medical claims verification. It integrates with the existing RAG system for fact-checking.

Components:
- URL detection and platform identification
- Media downloading and processing
- Speech-to-text transcription
- Medical claim extraction
- Integration with existing RAG workflow
"""

from .media_processor import MediaProcessor, ProcessedContent
from .url_detector import URLDetector
from .transcriber import WhisperTranscriber, TranscriptionProcessor
from .claim_extractor import MedicalClaimExtractor, MedicalClaim

__all__ = [
    'MediaProcessor',
    'ProcessedContent',
    'URLDetector', 
    'WhisperTranscriber',
    'TranscriptionProcessor',
    'MedicalClaimExtractor',
    'MedicalClaim',
]