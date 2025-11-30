"""
Medical Claim Extractor for Social Media Content

Uses LLM-based analysis to extract and categorize medical claims from transcribed social media content.
More flexible and context-aware than regex-based approaches.
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class MedicalClaim:
    """Represents a medical claim with metadata"""
    text: str
    claim_type: str
    timestamp: float = 0.0
    context: Optional[str] = None

class MedicalClaimExtractor:
    """Extract medical claims using LLM for better understanding"""
    
    def __init__(self, llm=None):
        """
        Initialize the LLM claim extractor.
        
        Args:
            llm: Language model instance (will use Ollama if not provided)
        """
        self.llm = llm
        if not self.llm:
            self._initialize_default_llm()
        
        logger.info("LLM-based Medical Claim Extractor initialized")
    
    def _initialize_default_llm(self):
        """Initialize default Ollama LLM"""
        try:
            from langchain_ollama import ChatOllama
            import os
            
            model = os.getenv("LLM_MODEL", "gemma3:4b")
            self.llm = ChatOllama(model=model, temperature=0)
            logger.info(f"Using Ollama model for claim extraction: {model}")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            self.llm = None
    
    def extract_claims(self, text: str, segments: List[Dict] = None) -> List[MedicalClaim]:
        """
        Extract medical claims from text using LLM.
        
        Args:
            text: Transcribed text to analyze
            segments: Optional timestamp segments
            
        Returns:
            List of extracted medical claims (empty if LLM fails)
        """
        if not text or not text.strip():
            return []
        
        if not self.llm:
            logger.error("LLM not available for claim extraction - system degraded")
            return []
        
        try:
            # Create a structured prompt for claim extraction
            prompt = self._create_extraction_prompt(text)
            
            # Get LLM response
            response = self.llm.invoke(prompt)
            
            # Parse the response to extract claims
            claims = self._parse_llm_response(response.content, segments)
            
            logger.info(f"Successfully extracted {len(claims)} claims using LLM")
            return claims
            
        except Exception as e:
            logger.error(f"LLM claim extraction failed: {e}")
            # Return empty list - no fallback to avoid masking failures
            return []
    
    def _create_extraction_prompt(self, text: str) -> str:
        """Create a detailed prompt for claim extraction using central templates"""
        from prompts.templates import MEDICAL_CLAIM_EXTRACTION_PROMPT
        return MEDICAL_CLAIM_EXTRACTION_PROMPT.format(text=text)
    
    def _parse_llm_response(self, response: str, segments: List[Dict] = None) -> List[MedicalClaim]:
        """Parse LLM response to extract structured claims"""
        claims = []
        
        if not response or "NO_CLAIMS_FOUND" in response:
            logger.info("LLM determined no medical claims present in content")
            return claims
        
        # Split response into claim blocks
        claim_blocks = response.split("CLAIM_")
        
        for block in claim_blocks[1:]:  # Skip first empty split
            try:
                lines = block.strip().split('\n')
                
                claim_data = {
                    'type': '',
                    'text': ''
                }
                
                for line in lines:
                    line = line.strip()
                    if line.startswith('Type:'):
                        claim_data['type'] = line.replace('Type:', '').strip()
                    elif line.startswith('Text:'):
                        claim_data['text'] = line.replace('Text:', '').strip()
                
                # Create claim if we have the required fields
                if claim_data['text']:
                    # Map claim types to standard types
                    claim_type = self._standardize_claim_type(claim_data['type'])
                    
                    claim = MedicalClaim(
                        text=claim_data['text'],
                        claim_type=claim_type
                    )
                    
                    # Add timestamp if available
                    if segments:
                        self._add_timestamp_to_claim(claim, segments)
                    
                    claims.append(claim)
                    
            except Exception as e:
                logger.warning(f"Error parsing claim block: {e}")
                continue
        
        return claims
    
    def _standardize_claim_type(self, raw_type: str) -> str:
        """Map LLM claim types to standard types"""
        type_mapping = {
            'treatment': 'treatment',
            'harm': 'cause',
            'benefit': 'benefit', 
            'prevention': 'prevention',
            'symptom': 'symptom',
            'mechanism': 'mechanism',
            'recommendation': 'recommendation',
            'comparison': 'comparison',
            'cause': 'cause',
            'cure': 'treatment',
            'remedy': 'treatment',
            'advice': 'recommendation'
        }
        
        raw_type_lower = raw_type.lower()
        for key, value in type_mapping.items():
            if key in raw_type_lower:
                return value
        
        return 'general'
    
    def _add_timestamp_to_claim(self, claim: MedicalClaim, segments: List[Dict]):
        """Add timestamp information to claim if segments are available"""
        # Simple implementation - could be improved with better matching
        claim_words = claim.text.lower().split()[:5]  # First 5 words
        
        for segment in segments:
            segment_text = segment.get('text', '').lower()
            if any(word in segment_text for word in claim_words):
                claim.timestamp = segment.get('start', 0.0)
                break

    def summarize_claims(self, claims: List[MedicalClaim]) -> Dict:
        """Generate a summary of extracted claims"""
        if not claims:
            return {
                'total_claims': 0,
                'by_type': {},
                'summary': 'No medical claims detected.'
            }
        
        by_type = {}
        
        for claim in claims:
            # Count by type
            if claim.claim_type not in by_type:
                by_type[claim.claim_type] = 0
            by_type[claim.claim_type] += 1
        
        return {
            'total_claims': len(claims),
            'by_type': by_type,
            'summary': f"Found {len(claims)} medical claims: {', '.join(f'{count} {type_}' for type_, count in by_type.items())}"
        }