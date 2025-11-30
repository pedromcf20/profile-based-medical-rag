"""
Enhanced document reranking with keyword matching, semantic similarity, and source diversity.
"""

from langchain_core.documents import Document
from typing import List, Dict, Any, Tuple
import logging
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import sys
import re

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config_loader import config

logger = logging.getLogger(__name__)

class Reranker:
    """Document reranker with semantic similarity and diversity constraints."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize the reranker with a sentence transformer model.
        
        Args:
            model_name: Name of the sentence transformer model to use.
                       If None, reads from SENTENCE_TRANSFORMER_MODEL env var.
                       Default is all-MiniLM-L6-v2 (fast and good quality)
        """
        # Get model name from environment or use default
        if model_name is None:
            model_name = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")
        
        try:
            self.encoder = SentenceTransformer(model_name)
            self.use_semantic = True
            logger.info(f"Initialized semantic encoder: {model_name}")
        except Exception as e:
            logger.warning(f"Could not load semantic encoder: {e}. Using keyword matching only.")
            self.encoder = None
            self.use_semantic = False
    
    def calculate_keyword_relevance(self, doc: Document, query: str) -> float:
        """
        Calculate keyword-based relevance score using word boundary matching.

        Args:
            doc: Document to score
            query: Search query

        Returns:
            Relevance score between 0 and 1
        """
        # Extract query terms using word boundaries (avoids substring matches)
        query_terms = set(re.findall(r'\b\w+\b', query.lower()))

        if len(query_terms) == 0:
            return 0.0

        content_lower = doc.page_content.lower()
        title_lower = doc.metadata.get("title", "").lower()

        # Helper function for word boundary matching
        def has_word_match(term: str, text: str) -> bool:
            """Check if term appears as complete word in text."""
            return re.search(rf'\b{re.escape(term)}\b', text) is not None

        # Score based on keyword matches with word boundaries
        content_matches = sum(1 for term in query_terms if has_word_match(term, content_lower))
        title_matches = sum(2 for term in query_terms if has_word_match(term, title_lower))  # Title matches worth more

        # Normalize by query length
        relevance = min((content_matches + title_matches) / (len(query_terms) * 2), 1.0)

        return relevance
    
    def calculate_semantic_similarity(self, doc: Document, query: str, query_embedding: np.ndarray = None) -> float:
        """
        Calculate semantic similarity between document and query.
        
        Args:
            doc: Document to score
            query: Search query
            query_embedding: Pre-computed query embedding (optional)
            
        Returns:
            Similarity score between 0 and 1
        """
        if not self.use_semantic or self.encoder is None:
            return 0.0
        
        try:
            # Use title + first 500 chars of content for efficiency
            doc_text = f"{doc.metadata.get('title', '')} {doc.page_content[:500]}"
            
            # Compute embeddings
            if query_embedding is None:
                query_embedding = self.encoder.encode(query, convert_to_tensor=True)
            doc_embedding = self.encoder.encode(doc_text, convert_to_tensor=True)
            
            # Convert to numpy for calculation (handle CUDA tensors)
            if hasattr(query_embedding, 'cpu'):
                query_embedding_np = query_embedding.cpu().numpy()
            else:
                query_embedding_np = query_embedding
                
            if hasattr(doc_embedding, 'cpu'):
                doc_embedding_np = doc_embedding.cpu().numpy()
            else:
                doc_embedding_np = doc_embedding
            
            # Calculate cosine similarity
            similarity = float(np.dot(query_embedding_np, doc_embedding_np) / 
                             (np.linalg.norm(query_embedding_np) * np.linalg.norm(doc_embedding_np)))
            
            # Normalize to 0-1 range (cosine similarity can be negative)
            return (similarity + 1) / 2
            
        except Exception as e:
            logger.debug(f"Error calculating semantic similarity: {e}")
            return 0.0
    
    def rerank_documents(self, 
                        documents: List[Document], 
                        query: str, 
                        user_profile: Dict[str, Any],
                        max_documents: int = 5,
                        min_relevance: float = 0.3,
                        diversity_penalty: float = 0.2) -> List[Document]:
        """
        Rerank documents with enhanced scoring and diversity constraints.
        
        Args:
            documents: List of retrieved documents
            query: The original user query
            user_profile: User profile with preferences
            max_documents: Maximum number of documents to return
            min_relevance: Minimum relevance threshold (0-1)
            diversity_penalty: Penalty factor for multiple docs from same source
            
        Returns:
            Reranked and filtered list of documents
        """
        if not documents:
            return []
        
        # Pre-compute query embedding once if using semantic similarity
        query_embedding = None
        if self.use_semantic and self.encoder:
            try:
                query_embedding = self.encoder.encode(query, convert_to_tensor=True)
            except Exception as e:
                logger.warning(f"Could not encode query: {e}")
        
        # Step 1: Calculate comprehensive scores for each document
        scored_docs: List[Tuple[Document, float, str]] = []
        
        for doc in documents:
            # Extract source name and normalize to lowercase for consistent matching
            source = doc.metadata.get("source", "").split(":")[0].lower()

            # 1. Calculate keyword relevance (0-1)
            keyword_relevance = self.calculate_keyword_relevance(doc, query)
            
            # 2. Calculate semantic similarity (0-1)
            semantic_similarity = self.calculate_semantic_similarity(doc, query, query_embedding)
            
            # 3. Combine keyword and semantic scores using configured weights
            relevance_config = config.get("reranking.relevance_composition", {})
            keyword_weight = relevance_config.get("keyword_weight", 0.4)
            semantic_weight = relevance_config.get("semantic_weight", 0.6)
            
            if self.use_semantic:
                relevance_score = keyword_weight * keyword_relevance + semantic_weight * semantic_similarity
            else:
                relevance_score = keyword_relevance
            
            # Skip documents below minimum relevance threshold
            if relevance_score < min_relevance:
                logger.debug(f"Skipping document with low relevance: {relevance_score:.2f}")
                continue
            
            # 4. Get source weight from profile
            source_weight = user_profile.get("source_weights", {}).get(source, 1.0)

            # Log warning if source not in profile (helps detect missing configurations)
            if source and source not in user_profile.get("source_weights", {}):
                logger.debug(f"Unknown source '{source}' for profile {user_profile.get('profile_type')}, using default weight 1.0")

            # 5. Length penalty (check flag for flexibility)
            length_penalty = 0.0
            if user_profile.get("apply_length_penalty", False):
                doc_length = len(doc.page_content)
                length_config = config.get("reranking.length_penalty", {})
                threshold = length_config.get("threshold", 2000)
                max_penalty = length_config.get("max_penalty", 0.3)

                if doc_length > threshold:
                    length_penalty = min(0.1 * (doc_length / threshold - 1), max_penalty)

            # Get scoring weights from configuration
            weights = config.get_reranking_weights()

            # Calculate composite score: relevance (70%) + source weight (30%) - length penalty
            composite_score = (
                weights.get("relevance", 0.70) * relevance_score +
                weights.get("source", 0.30) * source_weight -
                length_penalty
            )
            
            scored_docs.append((doc, composite_score, source))
            
            logger.debug(f"Document scored - Source: {source}, "
                        f"Relevance: {relevance_score:.2f} (kw: {keyword_relevance:.2f}, "
                        f"sem: {semantic_similarity:.2f}), "
                        f"Final: {composite_score:.2f}")
        
        # Step 2: Sort by composite score and select top documents
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Step 3: Select top documents based purely on relevance
        filtered_docs = [doc for doc, score, source in scored_docs[:max_documents]]

        # Log final selection with source distribution
        source_counts = {}
        for doc, score, source in scored_docs[:max_documents]:
            source_counts[source] = source_counts.get(source, 0) + 1

        logger.info(f"Reranking complete: {len(documents)} -> {len(filtered_docs)} docs")
        logger.info(f"Source distribution: {source_counts}")

        return filtered_docs

# Create a singleton instance
_reranker = None

def get_reranker() -> Reranker:
    """Get or create the singleton reranker instance."""
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker

def rerank_documents(documents: List[Document], 
                    query: str, 
                    user_profile: Dict[str, Any],
                    max_documents: int = 5) -> List[Document]:
    """
    Main reranking function with enhanced scoring and diversity.
    
    This function uses the singleton reranker instance to avoid
    reloading the sentence transformer model multiple times.
    """
    reranker = get_reranker()
    return reranker.rerank_documents(
        documents=documents,
        query=query,
        user_profile=user_profile,
        max_documents=max_documents,
        min_relevance=0.3,  # Default minimum relevance threshold
        diversity_penalty=0.2  # Default diversity penalty (20% reduction per additional doc)
    )
