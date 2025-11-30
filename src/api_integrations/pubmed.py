import requests
import xml.etree.ElementTree as ET
from langchain_core.documents import Document

class PubMedSearch:
    def __init__(self, api_key=None):
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        self.api_key = api_key
    
    def search(self, query, max_results=5):
        """Search PubMed for articles matching the query"""
        # Construct search URL
        search_url = f"{self.base_url}esearch.fcgi?db=pubmed&term={query}&retmax={max_results}&retmode=json"
        if self.api_key:
            search_url += f"&api_key={self.api_key}"
        
        # Execute search to get IDs
        response = requests.get(search_url)
        if not response.ok:
            return []
        
        # Extract article IDs
        data = response.json()
        id_list = data.get("esearchresult", {}).get("idlist", [])
        
        if not id_list:
            return []
        
        # Fetch article details
        return self.fetch_articles(id_list)
    
    def fetch_articles(self, id_list):
        """Fetch article details for a list of PubMed IDs"""
        # Construct fetch URL
        id_string = ",".join(id_list)
        fetch_url = f"{self.base_url}efetch.fcgi?db=pubmed&id={id_string}&retmode=xml"
        if self.api_key:
            fetch_url += f"&api_key={self.api_key}"
        
        # Fetch article details
        response = requests.get(fetch_url)
        if not response.ok:
            return []
        
        # Parse XML response
        articles = []
        root = ET.fromstring(response.content)
        
        for article_element in root.findall(".//PubmedArticle"):
            try:
                # Extract article data
                article_id = article_element.find(".//PMID").text
                
                # Title
                title_element = article_element.find(".//ArticleTitle")
                title = title_element.text if title_element is not None else "No title available"
                
                # Abstract
                abstract_parts = article_element.findall(".//AbstractText")
                abstract = " ".join([part.text for part in abstract_parts if part.text is not None])
                
                # Authors
                author_elements = article_element.findall(".//Author")
                authors = []
                for author in author_elements:
                    last_name = author.find("LastName")
                    fore_name = author.find("ForeName")
                    if last_name is not None and fore_name is not None:
                        authors.append(f"{fore_name.text} {last_name.text}")
                    elif last_name is not None:
                        authors.append(last_name.text)
                
                # Journal and date
                journal_element = article_element.find(".//Journal/Title")
                journal = journal_element.text if journal_element is not None else "Unknown Journal"
                
                year_element = article_element.find(".//PubDate/Year")
                year = year_element.text if year_element is not None else "Unknown Year"
                
                # Create document from article
                doc = Document(
                    page_content=f"Title: {title}\n\nAbstract: {abstract}",
                    metadata={
                        "source": f"pubmed:{article_id}",
                        "title": title,
                        "authors": ", ".join(authors),
                        "journal": journal,
                        "year": year,
                        "doc_type": "research_paper"
                    }
                )
                articles.append(doc)
            except Exception as e:
                print(f"Error processing article: {e}")
                continue
        
        return articles