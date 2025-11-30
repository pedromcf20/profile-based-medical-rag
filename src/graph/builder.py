from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableLambda


def build_graph(nodes):
    """Build the LangGraph for the RAG system with social media support.
    
    Args:
        nodes: GraphNodes instance with all node functions
        
    Returns:
        Compiled StateGraph
    """
    # Define state shape
    builder = StateGraph(dict)
    
    # Add nodes - wrap each method in RunnableLambda
    builder.add_node("load_user_profile", RunnableLambda(nodes.load_user_profile))
    builder.add_node("route_query_type", RunnableLambda(nodes.route_query_type))
    builder.add_node("process_social_media", RunnableLambda(nodes.process_social_media))
    builder.add_node("retrieve_documents", RunnableLambda(nodes.retrieve_documents))
    builder.add_node("rerank_documents", RunnableLambda(nodes.rerank_documents))
    builder.add_node("generate_answer", RunnableLambda(nodes.generate_answer))
    builder.add_node("verify_claims", RunnableLambda(nodes.verify_claims))
    
    # Set entry point
    builder.set_entry_point("load_user_profile")
    
    # Define conditional routing
    def should_process_social_media(state):
        """Determine if we should process social media content"""
        return "process_social_media" if state.get("query_type") == "social_media" else "retrieve_documents"
    
    def continue_to_retrieval(state):
        """Always continue to document retrieval after social media processing"""
        return "retrieve_documents"
    
    def route_to_final_answer(state):
        """Route to appropriate answer generation based on query type"""
        return "verify_claims" if state.get("query_type") == "social_media" else "generate_answer"
    
    # Define edges with conditional routing
    builder.add_edge("load_user_profile", "route_query_type")
    builder.add_conditional_edges(
        "route_query_type",
        should_process_social_media,
        {
            "process_social_media": "process_social_media",
            "retrieve_documents": "retrieve_documents"
        }
    )
    builder.add_conditional_edges(
        "process_social_media",
        continue_to_retrieval,
        {
            "retrieve_documents": "retrieve_documents"
        }
    )
    # Retrieved documents always go through reranking
    builder.add_edge("retrieve_documents", "rerank_documents")
    # After reranking, route to appropriate answer generation
    builder.add_conditional_edges(
        "rerank_documents",
        route_to_final_answer,
        {
            "generate_answer": "generate_answer",
            "verify_claims": "verify_claims"
        }
    )
    builder.add_edge("generate_answer", END)
    builder.add_edge("verify_claims", END)
    
    # Compile graph
    return builder.compile()