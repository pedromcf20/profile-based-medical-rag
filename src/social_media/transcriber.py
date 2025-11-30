"""
Audio Transcription using OpenAI Whisper

Handles transcription of audio files from social media content.
Integrated version for the main RAG system.
"""

import os
import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

class WhisperTranscriber:
    """Transcribes audio using OpenAI Whisper"""
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper transcriber.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
                       - tiny: fastest, lowest accuracy
                       - base: good balance (recommended for shorts)
                       - large: slowest, highest accuracy
        """
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model"""
        try:
            import whisper
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size)
            logger.info("Whisper model loaded successfully")
        except ImportError:
            logger.error("Whisper not installed. Install with: pip install openai-whisper")
            raise
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def transcribe_audio(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
            language: Optional language code (e.g., 'en', 'pt', 'es')
        
        Returns:
            Dict with transcription results
        """
        if not os.path.exists(audio_path):
            return {
                'status': 'error',
                'error': 'Audio file not found',
                'audio_path': audio_path
            }
        
        try:
            logger.info(f"Transcribing audio: {audio_path}")
            
            # Transcribe with Whisper
            options = {}
            if language:
                options['language'] = language
            
            result = self.model.transcribe(audio_path, **options)
            
            # Extract segments with timestamps
            segments = []
            if 'segments' in result:
                for segment in result['segments']:
                    segments.append({
                        'start': segment['start'],
                        'end': segment['end'],
                        'text': segment['text'].strip()
                    })
            
            return {
                'status': 'success',
                'text': result['text'].strip(),
                'language': result.get('language', 'unknown'),
                'segments': segments,
                'audio_path': audio_path
            }
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'audio_path': audio_path
            }
    
    def transcribe_with_timestamps(self, audio_path: str) -> Dict[str, Any]:
        """
        Transcribe with detailed timestamp information.
        Useful for identifying when specific claims are made.
        """
        result = self.transcribe_audio(audio_path)
        
        if result['status'] != 'success':
            return result
        
        # Add more detailed timing information
        if 'segments' in result:
            total_duration = max(seg['end'] for seg in result['segments']) if result['segments'] else 0
            
            result['timing_info'] = {
                'total_duration': total_duration,
                'num_segments': len(result['segments']),
                'avg_segment_length': total_duration / len(result['segments']) if result['segments'] else 0
            }
        
        return result


class TranscriptionProcessor:
    """Helper class to process and clean transcriptions"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize transcribed text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove common transcription artifacts
        artifacts = ['[Music]', '[Applause]', '[Laughter]', '(Music)', '(Applause)']
        for artifact in artifacts:
            text = text.replace(artifact, '')
        
        # Clean up punctuation
        text = text.replace('  ', ' ').strip()
        
        return text
    
    @staticmethod
    def extract_sentences(text: str) -> List[str]:
        """Split text into sentences for claim extraction"""
        import re
        
        # Simple sentence splitting (can be improved)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    @staticmethod
    def is_medical_content(text: str) -> bool:
        """Check if transcription contains medical content"""
        medical_keywords = [
            'health', 'medical', 'doctor', 'treatment', 'medicine', 'disease',
            'symptoms', 'diagnosis', 'therapy', 'cure', 'prevention', 'vaccine',
            'virus', 'bacteria', 'infection', 'immune', 'cancer', 'diabetes',
            'heart', 'blood', 'pressure', 'cholesterol', 'diet', 'nutrition',
            'exercise', 'wellness', 'mental health', 'depression', 'anxiety'
        ]
        
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in medical_keywords)
    
    @staticmethod
    def get_content_summary(text: str) -> Dict[str, Any]:
        """Get summary statistics about the transcribed content"""
        if not text:
            return {
                'word_count': 0,
                'sentence_count': 0,
                'is_medical': False,
                'estimated_reading_time': 0
            }
        
        sentences = TranscriptionProcessor.extract_sentences(text)
        words = text.split()
        
        return {
            'word_count': len(words),
            'sentence_count': len(sentences),
            'is_medical': TranscriptionProcessor.is_medical_content(text),
            'estimated_reading_time': len(words) / 200  # ~200 words per minute
        }