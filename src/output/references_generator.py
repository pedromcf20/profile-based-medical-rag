from langchain_core.documents import Document
from typing import List, Dict, Any

def generate_references(documents: List[Document]) -> List[Dict[str, Any]]:
    """Generate properly formatted references for sources.
    
    Args:
        documents: List of documents to cite
        
    Returns:
        List of references objects
    """
    references = []
    
    for i, doc in enumerate(documents):
        # Get metadata
        title = doc.metadata.get("title", "Untitled Document")
        authors = doc.metadata.get("authors", "Unknown")
        year = doc.metadata.get("year", doc.metadata.get("published", "n.d."))
        source = doc.metadata.get("source", "")
        journal = doc.metadata.get("journal", "")
        url = doc.metadata.get("url", "")
        
        # Create reference based on source type
        reference = ""
        if "pubmed" in source:
            # Extract PMID and create URL if not provided
            pmid = source.split(':')[1] if ':' in source else ""
            if not url and pmid:
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            reference = f"{authors}. ({year}). {title}. {journal}. PMID: {pmid}"
        elif "arxiv" in source:
            # Extract arXiv ID and create URL if not provided
            arxiv_id = source.split(':')[1] if ':' in source else ""
            if not url and arxiv_id:
                url = f"https://arxiv.org/abs/{arxiv_id}"
            reference = f"{authors}. ({year}). {title}. arXiv preprint arXiv:{arxiv_id}"
        elif "who.int" in source or "cdc.gov" in source:
            # URL should already be in metadata for WHO/CDC
            reference = f"{title}. ({year}). World Health Organization. Retrieved from {url}"
        else:
            # Generic reference format
            reference = f"{title}. ({year}). {authors}. {url or source}"
        
        references.append({
            "index": i + 1,
            "reference": reference,
            "url": url
        })
    
    return references