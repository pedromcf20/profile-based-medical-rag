import logging
from langchain_core.documents import Document
from typing import List, Dict, Any
from output.references_generator import generate_references
from prompts.templates import GENERAL_USER_PROMPT  # Import default prompt

# Set up logger
logger = logging.getLogger(__name__)

class AnswerGenerator:
    """Generates answers with citations and fact-checking."""
    
    def __init__(self, llm):
        """Initialize with an LLM for answer generation."""
        self.llm = llm
    
    def generate_answer(self, query: str, retrieved_docs: List[Document], 
                        user_profile: Dict = None) -> Dict[str, Any]:
        """Generate an answer with inline citations and fact-checking.
        
        Args:
            query: User query
            retrieved_docs: Retrieved documents
            user_profile: User profile containing the prompt_template
            
        Returns:
            Dictionary with answer, citations
        """
        # Get citations
        references = generate_references(retrieved_docs)
        
        # Prepare document content
        doc_content = "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(retrieved_docs)])
        
        # Get prompt template from the user profile or use default
        profile_warning = None
        prompt_template = GENERAL_USER_PROMPT  # Default imported from templates
        
        if user_profile is None:
            profile_warning = "No user profile provided. Using general user prompt template."
            logger.warning(profile_warning)
        elif "prompt_template" not in user_profile:
            profile_type = user_profile.get("profile_type", "unknown")
            profile_warning = f"Profile '{profile_type}' is missing a prompt template. Using general user prompt template."
            logger.warning(profile_warning)
        else:
            prompt_template = user_profile["prompt_template"]
        
        # Fill template with query and context
        prompt = prompt_template.format(query=query, context=doc_content)
        
        # Generate answer with LLM
        response = self.llm.invoke(prompt)
        answer = response.content
        
        # If there was a warning, prepend it to the answer
        if profile_warning:
            answer = f"[Note: {profile_warning}]\n\n{answer}"
        
        # Prepare the final result with citations
        result = {
            "answer": answer,
            "references": references,
        }
        
        return result