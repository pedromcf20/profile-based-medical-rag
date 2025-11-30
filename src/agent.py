import os
from dotenv import load_dotenv
import argparse

# Load components
from user_profiles.profile_manager import UserProfileManager
from output.answer_generator import AnswerGenerator
from graph.nodes import GraphNodes
from graph.builder import build_graph
from observability import get_langfuse_handler, flush_langfuse

# Import API integrations
from api_integrations.pubmed import PubMedSearch
from api_integrations.arxiv import ArxivSearch
from api_integrations.medlineplus import MedlinePlusSearch
from api_integrations.clinical_trials import ClinicalTrialsSearch
from api_integrations.wikipedia import WikipediaSearch

class MedRAGSystem:
    """Main application class for the Medical RAG System."""
    
    def __init__(self):
        """Initialize the system with all components."""
     
        # Load environment variables from .env file
        result = load_dotenv(verbose=True)
        print(f"load_dotenv result: {result}")
        
        # Initialize observability (Langfuse)
        self.langfuse_handler = get_langfuse_handler()
        
        # Initialize LLM
        self.llm = self._setup_llm()
        print("✅ LLM setup successful!")
        
        
        # Initialize web search if available
        self.web_search = self._setup_web_search()
        
        # Initialize specialized retrievers
        self.specialized_retrievers = self._setup_specialized_retrievers()
        
        # Initialize user profile manager
        self.profile_manager = UserProfileManager()
        print("✅ User profile manager initialized")
    
        
        # Initialize answer generator
        self.answer_generator = AnswerGenerator(self.llm)
        print("✅ Answer generator initialized")
        
        # Initialize graph nodes
        self.nodes = GraphNodes(
            llm=self.llm,
            profile_manager=self.profile_manager,
            answer_generator=self.answer_generator,
            pubmed_retriever=self.specialized_retrievers.get("pubmed"),
            arxiv_retriever=self.specialized_retrievers.get("arxiv"),
            medlineplus_retriever=self.specialized_retrievers.get("medlineplus"),
            clinicaltrials_retriever=self.specialized_retrievers.get("clinicaltrials"),
            wikipedia_retriever=self.specialized_retrievers.get("wikipedia"),
            web_search=self.web_search
        )
        
        # Build the graph
        self.graph = build_graph(self.nodes)
        print("✅ RAG graph initialized")
    
    def _setup_llm(self):
        """Set up the language model using Ollama (open source)."""
        from langchain_ollama import ChatOllama
        
        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        model = os.getenv("LLM_MODEL", "gemma3:4b").lower()
        
        if provider != "ollama":
            print(f"⚠️ Provider '{provider}' not supported. Using Ollama for open source models.")
            provider = "ollama"
        
        if not model:
            model = "gemma3:4b"
            print("ℹ️ No model specified. Using default: gemma3:4b")
        
        print(f"Using Ollama with model: {model}")
        
        # Create LLM with optional Langfuse callbacks and increased timeout
        llm = ChatOllama(model=model, temperature=0, timeout=60)
        
        # Add callbacks if Langfuse is configured
        if self.langfuse_handler:
            llm.callbacks = [self.langfuse_handler]
        
        return llm
    
    def _setup_web_search(self):
        """Set up web search."""
        if os.getenv("ENABLE_WEB_SEARCH", "True").lower() != "true":
            print("ℹ️ Web search disabled in configuration")
            return None
        
        try:
            from langchain_community.utilities import SerpAPIWrapper
            
            if not os.getenv("SERPAPI_API_KEY"):
                print("⚠️ SerpAPI key not found. Web search will not be available.")
                print("To enable web search, set SERPAPI_API_KEY in your .env file.")
                return None
            
            search = SerpAPIWrapper()
            print("✅ Web search setup successful!")
            return search
        except Exception as e:
            print(f"❌ Error setting up web search: {e}")
            return None
    
    def _setup_specialized_retrievers(self):
        """Set up specialized retrievers for different sources."""
        retrievers = {}
        
        # Initialize PubMed retriever
        if os.getenv("ENABLE_PUBMED", "True").lower() == "true":
            try:
                retrievers["pubmed"] = PubMedSearch()
                print("✅ PubMed retriever initialized")
            except Exception as e:
                print(f"❌ Error initializing PubMed retriever: {e}")
        
        # Initialize ArXiv retriever
        if os.getenv("ENABLE_ARXIV", "True").lower() == "true":
            try:
                retrievers["arxiv"] = ArxivSearch()
                print("✅ ArXiv retriever initialized")
            except Exception as e:
                print(f"❌ Error initializing ArXiv retriever: {e}")
        
        # Initialize MedlinePlus retriever
        if os.getenv("ENABLE_MEDLINEPLUS", "True").lower() == "true":
            try:
                retrievers["medlineplus"] = MedlinePlusSearch()
                print("✅ MedlinePlus retriever initialized")
            except Exception as e:
                print(f"❌ Error initializing MedlinePlus retriever: {e}")

        # Initialize ClinicalTrials retriever
        if os.getenv("ENABLE_CLINICALTRIALS", "True").lower() == "true":
            try:
                retrievers["clinicaltrials"] = ClinicalTrialsSearch()
                print("✅ ClinicalTrials retriever initialized")
            except Exception as e:
                print(f"❌ Error initializing ClinicalTrials retriever: {e}")

        
        # Initialize Wikipedia retriever with summary mode for general users
        if os.getenv("ENABLE_WIKIPEDIA", "True").lower() == "true":
            try:
                retrievers["wikipedia"] = WikipediaSearch(use_summary=True)
                print("✅ Wikipedia retriever initialized (summary mode)")
            except Exception as e:
                print(f"❌ Error initializing Wikipedia retriever: {e}")
        
        return retrievers
    
    def run(self, query, user_id="default", profile_type=None, return_full_state=False):
        """Run the enhanced RAG system with a query.
        
        Args:
            query: The user query
            user_id: User identifier (default: "default")
            profile_type: Profile type to use (default: None)
            return_full_state: Return full state for evaluation (default: False)
            
        Returns:
            Result dictionary with answer, references, and verified claims
            If return_full_state=True, includes retrieved_docs for evaluation
        """
        # Update user profile if specified
        if profile_type:
            self.profile_manager.update_profile(user_id, profile_type)
        
        # Prepare initial state
        initial_state = {
            "input": query,
            "user_id": user_id
        }
        
        # Track trace_id if using Langfuse for evaluation
        trace_id = None
        
        # Invoke graph with optional Langfuse callbacks
        config = {}
        if self.langfuse_handler:
            config["callbacks"] = [self.langfuse_handler]
            # Get trace_id from handler if available
            if hasattr(self.langfuse_handler, 'get_trace_id'):
                trace_id = self.langfuse_handler.get_trace_id()
        
        result = self.graph.invoke(initial_state, config=config)
        
        # Flush Langfuse events (important for short-lived scripts)
        flush_langfuse()
        
        # Return full state for evaluation or just the answer
        if return_full_state:
            # Add trace_id for evaluation tracking if available
            if trace_id:
                result["trace_id"] = trace_id
            # Ensure we have retrieved_docs for RAGAS evaluation
            if "retrieved_docs" not in result and "raw_documents" in result:
                # Use reranked docs if available, otherwise use raw docs
                result["retrieved_docs"] = result.get("reranked_documents", result["raw_documents"])
            return result
        return result["answer"]
    
    def check_status(self):
        """Check the status of all components."""
        print("\n==== System Status ====")
        
        # Check LLM
        print(f"LLM: {os.getenv('LLM_PROVIDER', 'not set')} / {os.getenv('LLM_MODEL', 'not set')}")
        
        # Vector store removed
        print("Vector Store: Removed (using API integrations only)")
        
        # Check web search
        print(f"Web Search: {'✅ Available' if self.web_search else '❌ Not available'}")
        
        # Check specialized retrievers
        print("Specialized Retrievers:")
        for name, retriever in self.specialized_retrievers.items():
            print(f"  - {name}: {'✅ Available' if retriever else '❌ Not available'}")
        
        print("=======================\n")

def main():
    
    """Main function to run the application."""
    parser = argparse.ArgumentParser(description="Enhanced RAG System")
    parser.add_argument("--query", "-q", type=str, help="Query to run")
    parser.add_argument("--user", "-u", type=str, default="default", help="User ID")
    parser.add_argument("--profile", "-p", type=str, help="Profile type (academic_researcher, health_professional, general_user)")
    parser.add_argument("--status", "-s", action="store_true", help="Check system status")
    
    args = parser.parse_args()
    
    # Initialize the system
    system = MedRAGSystem()
    
    # Check status if requested
    if args.status:
        system.check_status()
        return
    
    # Run query if provided
    if args.query:
        result = system.run(args.query, args.user, args.profile)
        
        # Display answer
        print("\n==== Answer ====")
        print(result["answer"])
        
        # Display references
        if result.get("references"):
            print("\n==== References ====")
            for reference in result["references"]:
                print(f"[{reference['index']}] {reference['reference']}")

    else:
        # If no query provided, print help
        parser.print_help()

if __name__ == "__main__":
    main()