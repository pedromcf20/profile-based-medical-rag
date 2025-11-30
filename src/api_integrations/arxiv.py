import requests
import xml.etree.ElementTree as ET
from langchain_core.documents import Document

class ArxivSearch:
    def __init__(self):
        self.base_url = "http://export.arxiv.org/api/query"
    
    def search(self, query, max_results=5):
        """Search ArXiv for papers matching the query"""
        # Construct search URL
        search_url = f"{self.base_url}?search_query=all:{query}&start=0&max_results={max_results}"
        
        # Execute search
        response = requests.get(search_url)
        if not response.ok:
            return []
        
        # Parse XML response
        articles = []
        root = ET.fromstring(response.content)
        
        # ArXiv uses a namespace
        namespace = {'arxiv': 'http://www.w3.org/2005/Atom'}
        
        for entry in root.findall('.//arxiv:entry', namespace):
            try:
                # Extract article data
                title_element = entry.find('arxiv:title', namespace)
                title = title_element.text if title_element is not None else "No title available"
                
                summary_element = entry.find('arxiv:summary', namespace)
                summary = summary_element.text if summary_element is not None else "No summary available"
                
                # Authors
                authors = []
                for author in entry.findall('arxiv:author', namespace):
                    name = author.find('arxiv:name', namespace)
                    if name is not None and name.text:
                        authors.append(name.text)
                
                # ArXiv ID and URL
                id_element = entry.find('arxiv:id', namespace)
                arxiv_url = id_element.text if id_element is not None else ""
                arxiv_id = arxiv_url.split('/')[-1] if arxiv_url else "unknown"
                
                # Publication date
                published_element = entry.find('arxiv:published', namespace)
                published = published_element.text[:10] if published_element is not None else "Unknown Date"
                
                # Categories
                categories = []
                for category in entry.findall('arxiv:category', namespace):
                    term = category.get('term')
                    if term:
                        categories.append(term)
                
                # Create document
                doc = Document(
                    page_content=f"Title: {title}\n\nAbstract: {summary}",
                    metadata={
                        "source": f"arxiv:{arxiv_id}",
                        "title": title,
                        "authors": ", ".join(authors),
                        "published": published,
                        "categories": ", ".join(categories),
                        "url": arxiv_url,
                        "doc_type": "research_paper"
                    }
                )
                articles.append(doc)
            except Exception as e:
                print(f"Error processing ArXiv entry: {e}")
                continue
        
        return articles