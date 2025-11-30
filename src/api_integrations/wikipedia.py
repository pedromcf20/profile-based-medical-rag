"""
Wikipedia Integration for Medical Information Retrieval

Provides access to Wikipedia's medical content for general users.
Lower confidence score than academic sources but more accessible language.
"""

import logging
import requests
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class WikipediaSearch:
    """Wikipedia search integration for medical information"""
    
    # Medical-related Wikipedia categories to prioritize
    MEDICAL_CATEGORIES = [
        'Medicine', 'Diseases', 'Medical_treatments', 'Drugs', 
        'Health', 'Symptoms', 'Medical_conditions', 'Pharmacology',
        'Anatomy', 'Physiology', 'Epidemiology', 'Public_health'
    ]
    
    def __init__(self, use_summary=True):
        """Initialize Wikipedia search
        
        Args:
            use_summary: If True, use Wikipedia's summary API for concise content
        """
        self.base_url = "https://en.wikipedia.org/api/rest_v1"
        self.search_url = "https://en.wikipedia.org/w/api.php"
        self.enabled = True
        self.use_summary = use_summary
        
        # Wikipedia requires a User-Agent header
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; Bot/1.0)'
        }
        
        logger.info(f"✅ Wikipedia retriever initialized (summary mode: {use_summary})")
    
    def search(self, query: str, max_results: int = 5) -> List[Document]:
        """
        Search Wikipedia for medical information.
        
        Args:
            query: Search query
            max_results: Maximum number of results to return
            
        Returns:
            List of Document objects with Wikipedia content
        """
        if not self.enabled:
            return []
        
        try:
            # First, search for relevant pages
            search_params = {
                'action': 'query',
                'list': 'search',
                'srsearch': query,
                'srlimit': max_results * 2,  # Get more to filter
                'format': 'json',
                'srprop': 'snippet|titlesnippet|size'
            }
            
            search_response = requests.get(self.search_url, params=search_params, headers=self.headers, timeout=10)
            search_response.raise_for_status()
            search_data = search_response.json()
            
            if 'query' not in search_data or 'search' not in search_data['query']:
                logger.warning(f"No Wikipedia search results for: {query}")
                return []
            
            documents = []
            
            # Process search results
            for result in search_data['query']['search']:
                page_title = result['title']
                
                if self.use_summary:
                    # Use the REST API summary endpoint for concise content
                    try:
                        summary_url = f"{self.base_url}/page/summary/{page_title.replace(' ', '_')}"
                        summary_response = requests.get(summary_url, headers=self.headers, timeout=10)
                        summary_response.raise_for_status()
                        summary_data = summary_response.json()
                        
                        content = summary_data.get('extract', '')
                        if not content or len(content) < 50:  # Skip very short summaries
                            continue
                        
                        # Simple medical check based on title and extract
                        is_medical = self._is_medical_content_simple(page_title, content)

                        doc = Document(
                            page_content=f"Title: {page_title}\n\nSummary: {content}",
                            metadata={
                                'source': f'wikipedia:{page_title.replace(" ", "_")}',
                                'title': page_title,
                                'url': f"https://en.wikipedia.org/wiki/{page_title.replace(' ', '_')}",
                                'doc_type': 'encyclopedia_summary',
                                'audience': 'general_public',
                                'is_medical': is_medical
                            }
                        )
                        documents.append(doc)
                        
                    except requests.RequestException:
                        # Fallback to regular API if summary fails
                        continue
                else:
                    # Original implementation with full content
                    # Get page content and categories
                    page_params = {
                        'action': 'query',
                        'prop': 'extracts|categories|info',
                        'exintro': True,  # Only get introduction
                        'explaintext': True,  # Plain text
                        'exsectionformat': 'plain',
                        'titles': page_title,
                        'format': 'json',
                        'inprop': 'url',
                        'cllimit': 50  # Get categories to check if medical
                    }
                    
                    page_response = requests.get(self.search_url, params=page_params, headers=self.headers, timeout=10)
                    page_response.raise_for_status()
                    page_data = page_response.json()
                    
                    pages = page_data.get('query', {}).get('pages', {})
                    for page_id, page_info in pages.items():
                        if page_id == '-1':  # Page doesn't exist
                            continue
                        
                        content = page_info.get('extract', '')
                        if not content or len(content) < 100:  # Skip very short articles
                            continue
                        
                        # Check if page is medical-related
                        categories = page_info.get('categories', [])
                        is_medical = self._is_medical_article(categories, page_title, content)

                        # Limit content length
                        if len(content) > 2000:
                            content = content[:2000] + "..."

                        doc = Document(
                            page_content=f"Title: {page_title}\n\nContent: {content}",
                            metadata={
                                'source': f'wikipedia:{page_title.replace(" ", "_")}',
                                'title': page_title,
                                'url': page_info.get('fullurl', ''),
                                'doc_type': 'encyclopedia',
                                'audience': 'general_public',
                                'is_medical': is_medical
                            }
                        )
                        documents.append(doc)
                    
                    if len(documents) >= max_results:
                        break
            
            # Sort by medical relevance
            documents.sort(key=lambda d: d.metadata.get('is_medical', False),
                          reverse=True)
            
            # Return top results
            documents = documents[:max_results]
            
            logger.info(f"Retrieved {len(documents)} Wikipedia documents for: {query}")
            return documents
            
        except requests.RequestException as e:
            logger.error(f"Wikipedia API error: {e}")
            return []
        except Exception as e:
            logger.error(f"Error searching Wikipedia: {e}")
            return []
    
    def _is_medical_article(self, categories: List[Dict], title: str, content: str) -> bool:
        """
        Determine if a Wikipedia article is medical-related.
        
        Args:
            categories: List of categories the article belongs to
            title: Article title
            content: Article content
            
        Returns:
            True if article appears to be medical-related
        """
        # Check categories
        for cat in categories:
            cat_title = cat.get('title', '').replace('Category:', '')
            for medical_cat in self.MEDICAL_CATEGORIES:
                if medical_cat.lower() in cat_title.lower():
                    return True
        
        # Check title for medical terms
        medical_terms = ['disease', 'syndrome', 'disorder', 'medicine', 'medical', 
                        'treatment', 'therapy', 'drug', 'symptom', 'diagnosis']
        title_lower = title.lower()
        if any(term in title_lower for term in medical_terms):
            return True
        
        # Check content for medical context (first 500 chars)
        content_lower = content[:500].lower()
        medical_context_terms = ['patient', 'diagnosis', 'treatment', 'symptoms', 
                                'clinical', 'medical', 'physician', 'therapy']
        medical_term_count = sum(1 for term in medical_context_terms if term in content_lower)
        
        return medical_term_count >= 2  # At least 2 medical terms in intro
    
    def _is_medical_content_simple(self, title: str, content: str) -> bool:
        """
        Simple check if content is medical-related (for summary mode).
        
        Args:
            title: Article title
            content: Article extract/summary
            
        Returns:
            True if content appears to be medical-related
        """
        # Check title and content for medical terms
        medical_terms = ['disease', 'syndrome', 'disorder', 'medicine', 'medical', 
                        'treatment', 'therapy', 'drug', 'symptom', 'diagnosis',
                        'patient', 'clinical', 'physician', 'hospital', 'health',
                        'infection', 'virus', 'bacteria', 'cancer', 'chronic']
        
        text_lower = (title + " " + content).lower()
        medical_term_count = sum(1 for term in medical_terms if term in text_lower)
        
        return medical_term_count >= 2  # At least 2 medical terms