import requests
from langchain_core.documents import Document
import xml.etree.ElementTree as ET
import re
import html
import os

class MedlinePlusSearch:
    """
    MedlinePlus Web Service API integration.
    Uses the official MedlinePlus search API instead of web scraping.
    API documentation: https://medlineplus.gov/about/developers/webservices/
    """

    def __init__(self):
        self.base_url = "https://wsearch.nlm.nih.gov/ws/query"
        # Character limit for content (to handle verbose responses)
        self.max_chars = int(os.getenv("MEDLINEPLUS_MAX_CHARS", "2000"))
        
    def search(self, query, max_results=5):
        """Search MedlinePlus for health information matching the query"""
        try:
            # Construct API parameters
            params = {
                'db': 'healthTopics',
                'term': query,
                'retmax': max_results,
                'retstart': 0
            }
            
            # Execute search
            response = requests.get(self.base_url, params=params, timeout=10)
            if not response.ok:
                return []
            
            # Parse XML response
            documents = self._parse_xml_response(response.text)
            
            return documents[:max_results]
            
        except Exception as e:
            print(f"Error searching MedlinePlus API: {e}")
            return []
    
    def _parse_xml_response(self, xml_content):
        """Parse the XML response from MedlinePlus API"""
        try:
            root = ET.fromstring(xml_content)
            documents = []
            
            # Find all document elements
            for doc_elem in root.findall('.//document'):
                try:
                    # Extract document data
                    url = doc_elem.get('url', '')
                    rank = doc_elem.get('rank', '0')
                    
                    # Extract content fields
                    title = self._extract_content(doc_elem, 'title')
                    full_summary = self._extract_content(doc_elem, 'FullSummary')
                    organization = self._extract_content(doc_elem, 'organizationName')
                    alt_titles = self._extract_all_content(doc_elem, 'altTitle')
                    mesh_terms = self._extract_all_content(doc_elem, 'mesh')
                    group_names = self._extract_all_content(doc_elem, 'groupName')
                    
                    if not title:
                        continue
                    
                    # Clean and format the content
                    title_clean = self._clean_html_content(title)
                    summary_clean = self._clean_html_content(full_summary) if full_summary else ""
                    
                    # Create document content
                    content = f"Title: {title_clean}\n\n"
                    if summary_clean:
                        # Limit summary length for readability (configurable via env)
                        if len(summary_clean) > self.max_chars:
                            summary_clean = summary_clean[:self.max_chars] + "..."
                        content += f"Summary: {summary_clean}\n\n"
                    
                    # Add metadata as content
                    if alt_titles:
                        content += f"Also known as: {', '.join(alt_titles)}\n\n"
                    if mesh_terms:
                        content += f"Medical terms: {', '.join(mesh_terms)}\n\n"
                    if group_names:
                        content += f"Categories: {', '.join(group_names)}\n\n"
                    
                    # Create Document object
                    doc = Document(
                        page_content=content.strip(),
                        metadata={
                            "source": f"medlineplus:{title_clean.replace(' ', '_')}",
                            "url": url,
                            "title": title_clean,
                            "organization": organization or "MedlinePlus",
                            "rank": int(rank) if rank.isdigit() else 0,
                            "alt_titles": alt_titles,
                            "mesh_terms": mesh_terms,
                            "categories": group_names,
                            "doc_type": "patient_education"
                        }
                    )
                    
                    documents.append(doc)
                    
                except Exception as e:
                    print(f"Error processing MedlinePlus document: {e}")
                    continue
            
            # Sort by rank (lower rank = higher relevance)
            documents.sort(key=lambda x: x.metadata.get('rank', 999))
            
            return documents
            
        except Exception as e:
            print(f"Error parsing MedlinePlus XML: {e}")
            return []
    
    def _extract_content(self, doc_elem, content_name):
        """Extract a single content field from document XML"""
        content_elem = doc_elem.find(f'.//content[@name="{content_name}"]')
        if content_elem is not None and content_elem.text:
            return content_elem.text
        return ""
    
    def _extract_all_content(self, doc_elem, content_name):
        """Extract all content fields with the same name from document XML"""
        content_elems = doc_elem.findall(f'.//content[@name="{content_name}"]')
        results = []
        for elem in content_elems:
            if elem.text:
                cleaned = self._clean_html_content(elem.text)
                if cleaned:
                    results.append(cleaned)
        return results
    
    def _clean_html_content(self, content):
        """Clean HTML tags and entities from content"""
        if not content:
            return ""
        
        # Remove HTML tags but keep the text content
        # Handle span tags with highlighting
        content = re.sub(r'<span[^>]*>(.*?)</span>', r'\1', content)
        content = re.sub(r'<[^>]+>', '', content)
        
        # Decode HTML entities
        content = html.unescape(content)
        
        # Clean up whitespace
        content = re.sub(r'\s+', ' ', content).strip()
        
        return content
    
    def search_by_category(self, category, max_results=5):
        """Search MedlinePlus by health topic category"""
        try:
            # Use category as search term
            return self.search(category, max_results)
            
        except Exception as e:
            print(f"Error searching MedlinePlus by category: {e}")
            return []
    
    def get_health_topic_info(self, topic, max_results=3):
        """Get comprehensive information about a specific health topic"""
        try:
            # Search for the topic
            results = self.search(topic, max_results)
            
            # Filter for exact or close matches
            filtered_results = []
            topic_lower = topic.lower()
            
            for result in results:
                title_lower = result.metadata.get('title', '').lower()
                alt_titles = result.metadata.get('alt_titles', [])
                
                # Check for exact matches in title or alt titles
                if (topic_lower in title_lower or 
                    any(topic_lower in alt.lower() for alt in alt_titles)):
                    filtered_results.append(result)
            
            return filtered_results if filtered_results else results[:max_results]
            
        except Exception as e:
            print(f"Error getting health topic info: {e}")
            return []