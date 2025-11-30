
from typing import Dict, Any
from langchain_core.documents import Document

from retrieval.reranking import rerank_documents
from social_media import MediaProcessor, URLDetector

class GraphNodes:
    """Node functions for the LangGraph."""
    
    def __init__(self, 
                 llm, 
                 profile_manager=None,
                 answer_generator=None,
                 pubmed_retriever=None,
                 arxiv_retriever=None,
                 medlineplus_retriever=None,
                 clinicaltrials_retriever=None,
                 wikipedia_retriever=None,
                 web_search=None,
                 enable_social_media=True):
        
        """Initialize with required components."""
        self.llm = llm
        self.profile_manager = profile_manager
        self.answer_generator = answer_generator
        self.pubmed_retriever = pubmed_retriever
        self.arxiv_retriever = arxiv_retriever
        self.medlineplus_retriever = medlineplus_retriever
        self.clinicaltrials_retriever = clinicaltrials_retriever
        self.wikipedia_retriever = wikipedia_retriever
        self.web_search = web_search
        self.enable_social_media = enable_social_media
        
        # Initialize social media components if enabled
        if self.enable_social_media:
            try:
                self.url_detector = URLDetector()
                self.media_processor = MediaProcessor()
                print("✅ Social media processing enabled")
            except Exception as e:
                print(f"⚠️ Social media components unavailable: {e}")
                self.enable_social_media = False
                self.url_detector = None
                self.media_processor = None
    
    def load_user_profile(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Load or initialize user profile."""
        user_id = state.get("user_id", "default")
        
        if self.profile_manager:
            state["profile"] = self.profile_manager.get_profile(user_id)
        else:
            # Default profile if no profile manager
            state["profile"] = {
                "profile_type": "general_user",
                "source_weights": {"general": 1.0},
                "content_preferences": []
            }
        
        return state
    
    def route_query_type(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Route query based on content type - social media URL or regular query."""
        query = state["input"]
        state["query_type"] = "regular"  # Default
        
        # Check if social media processing is enabled and if we have a URL
        if self.enable_social_media and self.url_detector:
            url_detection = self.url_detector.detect_url(query)
            if url_detection:
                platform, url, video_id = url_detection
                state["query_type"] = "social_media"
                state["detected_url"] = {
                    "platform": platform,
                    "url": url,
                    "video_id": video_id
                }
                print(f"[ROUTER] Detected {platform} URL, routing to social media processing")
            else:
                print("[ROUTER] No social media URL detected, using regular RAG flow")
        else:
            print("[ROUTER] Social media processing disabled, using regular RAG flow")
        
        return state
    
    def process_social_media(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Process social media content and extract claims."""
        if not self.enable_social_media or not self.media_processor:
            # Fallback: treat as regular query
            print("[SOCIAL_MEDIA] Processing unavailable, falling back to regular retrieval")
            state["query_type"] = "regular"
            return state

        # Override profile to health_professional for social media claim verification
        # This ensures we prioritize clinical evidence over research preprints
        if self.profile_manager:
            original_profile = state.get("profile", {}).get("profile_type", "unknown")
            # Directly use the health_professional profile template
            state["profile"] = self.profile_manager.profiles["health_professional"].copy()
            print(f"[SOCIAL_MEDIA] Overriding profile from {original_profile} to health_professional for claim verification")

        detected_url = state.get("detected_url", {})
        url = detected_url.get("url")

        if not url:
            print("[SOCIAL_MEDIA] No URL found, falling back to regular retrieval")
            state["query_type"] = "regular"
            return state
        
        try:
            print(f"[SOCIAL_MEDIA] Processing {detected_url['platform']} content...")
            
            # Process the social media URL
            processed_content = self.media_processor.process_url(url)
            
            if hasattr(processed_content, 'status') and processed_content.status in ['success', 'no_claims']:
                # Store processed content
                state["social_media_content"] = {
                    "transcription": processed_content.transcription,
                    "claims": [claim.__dict__ for claim in processed_content.claims],
                    "metadata": processed_content.metadata
                }
                
                # Create a comprehensive query for fact-checking
                claim_texts = [claim.text for claim in processed_content.claims]
                if claim_texts:
                    # Use LLM to extract key medical terms from claims for focused retrieval
                    # This creates API-compatible queries while preserving medical concepts
                    try:
                        claims_summary = "\n".join([f"- {claim}" for claim in claim_texts])
                        query_extraction_prompt = f"""Extract the 3 MOST IMPORTANT medical search terms from these claims for searching PubMed. Choose broad, essential terms that will retrieve relevant medical literature. Focus on:
- Primary medical condition or disease
- Main biological mechanism (if critical)
- Key anatomical term (if critical)

Avoid: overly specific terms, brand names, superlatives, vague modifiers

Claims:
{claims_summary}

Provide ONLY 2-3 search terms separated by spaces (no commas, no explanations, no extra text).
Example format: "alcohol liver disease"

Search terms:"""

                        enhanced_query = self.llm.invoke(query_extraction_prompt).content.strip()

                        # Clean up the query: remove commas, extra punctuation, normalize case
                        enhanced_query = enhanced_query.replace(',', ' ').replace('.', ' ').lower()
                        enhanced_query = ' '.join(enhanced_query.split())  # Normalize whitespace

                        # Fallback if LLM returns empty or very long response
                        if not enhanced_query or len(enhanced_query) > 200:
                            # Use first claim, simplified
                            first_claim_words = claim_texts[0].lower().split()[:10]
                            enhanced_query = ' '.join(first_claim_words)
                            print("[SOCIAL_MEDIA] LLM query extraction failed, using fallback")

                        state["enhanced_query"] = enhanced_query
                        state["original_claims"] = claim_texts  # Store for reference
                        print(f"[SOCIAL_MEDIA] Extracted {len(claim_texts)} claims for verification")
                        print(f"[SOCIAL_MEDIA] LLM-enhanced query: {enhanced_query}")

                    except Exception as e:
                        print(f"[SOCIAL_MEDIA] Error in LLM query extraction: {e}")
                        # Fallback to simple approach
                        enhanced_query = ' '.join(claim_texts[0].lower().split()[:10])
                        state["enhanced_query"] = enhanced_query
                        state["original_claims"] = claim_texts
                        print(f"[SOCIAL_MEDIA] Using fallback query: {enhanced_query}")
                else:
                    # No medical claims found, use transcription as context
                    state["enhanced_query"] = f"Analyze medical content: {processed_content.transcription}"
                    print("[SOCIAL_MEDIA] No specific claims found, using full transcription")
            else:
                # Processing failed, fallback to regular query
                error_msg = getattr(processed_content, 'error', 'Unknown processing error')
                print(f"[SOCIAL_MEDIA] Processing failed: {error_msg}")
                state["query_type"] = "regular"
                state["social_media_error"] = error_msg
                
        except Exception as e:
            print(f"[SOCIAL_MEDIA] Error processing content: {e}")
            state["query_type"] = "regular"
            state["social_media_error"] = str(e)
        
        return state
    
    def retrieve_documents(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieve documents from multiple sources based on query and profile."""
        import time
        start_time = time.time()
        
        # Determine which query to use for retrieval
        if state.get("query_type") == "social_media" and "enhanced_query" in state:
            query = state["enhanced_query"]
            print("[RETRIEVAL] Using enhanced query from social media processing")
        else:
            query = state["input"]
            print("[RETRIEVAL] Using original user query")
            
        profile = state.get("profile", {})
        retrieved_docs = []
        
        try:

            # Add web search results if available
            if self.web_search:
                web_results = self.web_search.run(query)
                # Convert web results to document format
                web_doc = Document(
                    page_content=web_results,
                    metadata={"source": "web_search"}
                )
                retrieved_docs.append(web_doc)
                print("Added web search results")

            if profile.get("profile_type") == "academic_researcher":
                print("[PROFILE] Academic Researcher")
                # Academic researcher profile - retrieve 5 from each source
                if self.pubmed_retriever:
                    pubmed_docs = self.pubmed_retriever.search(query, max_results=5)
                    retrieved_docs.extend(pubmed_docs)
                    print(f"Retrieved {len(pubmed_docs)} PubMed documents")
                if self.arxiv_retriever:
                    arxiv_docs = self.arxiv_retriever.search(query, max_results=5)
                    retrieved_docs.extend(arxiv_docs)
                    print(f"Retrieved {len(arxiv_docs)} ArXiv documents")
                if self.clinicaltrials_retriever:
                    ct_docs = self.clinicaltrials_retriever.search(query, max_results=5)
                    retrieved_docs.extend(ct_docs)
                    print(f"Retrieved {len(ct_docs)} ClinicalTrials.gov documents")

            elif profile.get("profile_type") == "health_professional":
                print("[PROFILE] Healthcare Professional")
                # Healthcare professional profile - retrieve 5 from each source
                if self.pubmed_retriever:
                    pubmed_docs = self.pubmed_retriever.search(query, max_results=5)
                    retrieved_docs.extend(pubmed_docs)
                    print(f"Retrieved {len(pubmed_docs)} PubMed documents")
                if self.clinicaltrials_retriever:
                    ct_docs = self.clinicaltrials_retriever.search(query, max_results=5)
                    retrieved_docs.extend(ct_docs)
                    print(f"Retrieved {len(ct_docs)} ClinicalTrials.gov documents")
                if self.medlineplus_retriever:
                    medlineplus_docs = self.medlineplus_retriever.search(query, max_results=5)
                    retrieved_docs.extend(medlineplus_docs)
                    print(f"Retrieved {len(medlineplus_docs)} MedlinePlus documents")

            else:
                print("[PROFILE] General User")  
                if self.medlineplus_retriever:
                    medlineplus_docs = self.medlineplus_retriever.search(query, max_results=5)
                    retrieved_docs.extend(medlineplus_docs)
                    print(f"Retrieved {len(medlineplus_docs)} MedlinePlus documents")
                if self.wikipedia_retriever:
                    wikipedia_docs = self.wikipedia_retriever.search(query, max_results=5)
                    retrieved_docs.extend(wikipedia_docs)
                    print(f"Retrieved {len(wikipedia_docs)} Wikipedia summaries")
            
        
        except Exception as e:
            print(f"Error in document retrieval: {e}")
            # Provide fallback
            retrieved_docs = []
        
        # Calculate retrieval time
        import time
        retrieval_time = time.time() - start_time if 'start_time' in locals() else 0
        
        # Store raw documents and metadata
        state["raw_documents"] = retrieved_docs
        state["retrieval_query"] = query  # Save the query used for retrieval
        state["retrieval_stats"] = {
            "total_docs_retrieved": len(retrieved_docs),
            "retrieval_time": round(retrieval_time, 2)
        }
        
        print(f"[RETRIEVAL] Complete: {len(retrieved_docs)} documents retrieved")
        return state
    
    def verify_claims(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Specialized node for fact-checking social media claims."""
        try:
            social_media_content = state.get("social_media_content", {})
            retrieved_docs = state.get("retrieved_docs", [])
            detected_url = state.get("detected_url", {})
            
            if not social_media_content:
                state["answer"] = {
                    "answer": "No social media content found to verify.",
                    "verification_results": []
                }
                return state
            
            # Build comprehensive claim verification response
            verification_response = self._build_claim_verification(
                social_media_content, 
                retrieved_docs, 
                detected_url,
                state.get("profile", {})
            )
            
            state["answer"] = verification_response
            
        except Exception as e:
            print(f"Error in claim verification: {e}")
            state["answer"] = {
                "answer": "I encountered an error while verifying the claims in this content. Please try again.",
                "verification_results": [],
                "error": str(e)
            }
        
        return state
    
    def _build_claim_verification(self, social_media_content: Dict, retrieved_docs: list, detected_url: Dict, profile: Dict) -> Dict[str, Any]:
        """Build a comprehensive claim verification response."""
        platform = detected_url.get('platform', 'Unknown')
        video_id = detected_url.get('video_id', 'Unknown')
        claims = social_media_content.get('claims', [])
        transcription = social_media_content.get('transcription', '')
        
        # Header with content analysis
        response = f"**Social Media Content Verification**\n\n"
        response += f"**Platform:** {platform.title()}\n"
        response += f"**Content ID:** {video_id}\n\n"
        
        # Transcription summary
        word_count = len(transcription.split())
        response += f"**Content Summary:**\n"
        response += f"- Transcribed {word_count} words\n"
        response += f"- Identified {len(claims)} medical claims\n\n"
        
        verification_results = []
        
        if not claims:
            response += "**Analysis Result:** No specific medical claims detected in this content.\n\n"
            if transcription:
                response += "**Transcription Content:**\n"
                response += f"_{transcription[:500]}{'...' if len(transcription) > 500 else ''}_\n\n"
                
                # General medical context if available
                if retrieved_docs:
                    response += "**Related Medical Information:**\n"
                    response += self._format_general_medical_context(retrieved_docs[:3])
        else:
            response += "**Claim-by-Claim Verification:**\n\n"
            
            for i, claim in enumerate(claims, 1):
                claim_text = claim.get('text', '')
                claim_type = claim.get('claim_type', 'unknown')

                response += f"**Claim #{i}: {claim_type.replace('_', ' ').title()}**\n"
                response += f"*\"{claim_text}\"*\n\n"

                # Find relevant evidence
                evidence = self._find_relevant_evidence(claim_text, retrieved_docs)

                if evidence:
                    response += f"**Evidence:**\n{evidence}\n\n"
                    verification_status = self._assess_claim_support(claim_text, evidence)
                    response += f"**Verdict:** {verification_status}\n\n"
                else:
                    response += f"**Evidence:** None found.\n\n"
                    response += f"**Verdict:** ⚠️ **Cannot verify** - No relevant sources retrieved.\n\n"
                
                verification_results.append({
                    "claim": claim_text,
                    "type": claim_type,
                    "evidence_found": bool(evidence),
                    "assessment": verification_status if evidence else "insufficient_evidence"
                })
                
                response += "---\n\n"


        return {
            "answer": response,
            "verification_results": verification_results,
            "platform": platform,
            "claims_count": len(claims),
            "evidence_sources": len(retrieved_docs)
        }
    
    def _format_general_medical_context(self, docs: list) -> str:
        """Format general medical context from retrieved documents."""
        context = ""
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get('source', 'Unknown')
            content = doc.page_content[:300] + '...' if len(doc.page_content) > 300 else doc.page_content
            context += f"{i}. **{source}:** {content}\n\n"
        return context
    
    def _find_relevant_evidence(self, claim: str, retrieved_docs: list) -> str:
        """Find evidence relevant to a specific claim."""
        # Simple keyword matching - could be enhanced with semantic similarity
        claim_keywords = set(claim.lower().split())
        relevant_evidence = []

        for doc in retrieved_docs:
            doc_text = doc.page_content.lower()
            # Check if claim keywords appear in document
            if any(keyword in doc_text for keyword in claim_keywords if len(keyword) > 3):
                source = doc.metadata.get('source', 'Medical Source')
                title = doc.metadata.get('title', '')

                # Format evidence concisely
                if title:
                    # Show just the source and title, no full abstract
                    relevant_evidence.append(f"- {source}: *{title[:100]}...*" if len(title) > 100 else f"- {source}: *{title}*")
                else:
                    content = doc.page_content[:150] + '...' if len(doc.page_content) > 150 else doc.page_content
                    relevant_evidence.append(f"- {source}: {content}")

                if len(relevant_evidence) >= 3:  # Show top 3 most relevant sources
                    break

        return "\n\n".join(relevant_evidence) if relevant_evidence else ""
    
    def _assess_claim_support(self, claim: str, evidence: str) -> str:
        """Assess how well evidence supports the claim using LLM analysis."""
        try:
            verification_prompt = f"""Evaluate this medical claim against the evidence. Answer: Is the claim TRUE, PARTIALLY TRUE, or FALSE based on the evidence?

Claim: "{claim}"

Evidence:
{evidence}

Respond in this format:
[Icon] **[TRUE/PARTIALLY TRUE/FALSE]** - [1 sentence explaining why based on evidence]

Use: ✅ for TRUE, ⚠️ for PARTIALLY TRUE, ❌ for FALSE

Example: ✅ **TRUE** - Evidence confirms alcohol metabolism produces acetaldehyde, which damages liver cells."""

            response = self.llm.invoke(verification_prompt).content.strip()
            return response
        except Exception as e:
            print(f"[VERIFICATION] LLM assessment failed: {e}")
            # Fallback to simple message
            return "ℹ️ **Assessment unavailable** - Unable to evaluate claim against evidence"

    def generate_answer(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate final answer with references and fact verification."""
        try:
            if not self.answer_generator:
                # Simple answer generation if no answer generator
                state["answer"] = {
                    "answer": f"Here's what I found:\n\n{state.get('context', 'No information found.')}",
                    "references": [],
                }
                return state
            
            # Generate enhanced answer with references
            result = self.answer_generator.generate_answer(
                query=state["input"],
                retrieved_docs=state.get("retrieved_docs", []),
                user_profile=state.get("profile", {})
            )
            
            # Store in state
            state["answer"] = result
            
        except Exception as e:
            print(f"Error in answer generation: {e}")
            # Fallback answer
            state["answer"] = {
                "answer": "I'm sorry, I encountered an error while generating your answer. Please try again or rephrase your question.",
                "references": [],
            }
            
        return state
    
    def rerank_documents(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Rerank and filter retrieved documents based on user profile."""
        import time
        start_time = time.time()
        
        # Get raw documents from retrieval
        raw_docs = state.get("raw_documents", [])
        profile = state.get("profile", {})
        query = state.get("retrieval_query", state.get("input", ""))
        
        if not raw_docs:
            print("[RERANKING] No documents to rerank")
            state["retrieved_docs"] = []
            state["context"] = "No relevant information found."
            state["reranking_stats"] = {
                "input_docs": 0,
                "output_docs": 0,
                "reranking_time": 0
            }
            return state
        
        print(f"[RERANKING] Processing {len(raw_docs)} documents")
        
        try:
            # Determine max documents based on profile
            profile_type = profile.get("profile_type", "general_user")
            if profile_type == "academic_researcher":
                max_docs = 5  # Academics need comprehensive evidence
            elif profile_type == "health_professional":
                max_docs = 4  # Healthcare professionals need relevant guidelines + evidence
            else:
                max_docs = 3  # General users need concise, relevant info
            
            # Apply enhanced reranking with semantic similarity and diversity
            reranked_docs = rerank_documents(raw_docs, query, profile, max_documents=max_docs)
            
            # Calculate reranking time
            reranking_time = time.time() - start_time
            
            # Save reranked documents and statistics
            state["retrieved_docs"] = reranked_docs
            state["reranking_stats"] = {
                "input_docs": len(raw_docs),
                "output_docs": len(reranked_docs),
                "max_docs_limit": max_docs,
                "reranking_time": round(reranking_time, 2),
                "profile_type": profile_type
            }
            
            # Convert to context text for existing code compatibility
            if reranked_docs:
                context_text = "\n\n".join([
                    f"Source {i+1} ({doc.metadata.get('source', 'unknown')}): {doc.page_content}"
                    for i, doc in enumerate(reranked_docs[:5])  # Limit to top 5
                ])
            else:
                context_text = "No relevant information found."
                
            state["context"] = context_text
            
            print(f"[RERANKING] Complete: {len(raw_docs)} → {len(reranked_docs)} documents (max: {max_docs}) in {reranking_time:.2f}s")
            
        except Exception as e:
            print(f"[RERANKING] Error: {e}")
            # No fallback - make failures visible for debugging
            # This ensures system quality by preventing degraded responses
            state["retrieved_docs"] = []
            state["reranking_stats"] = {
                "error": str(e),
                "failed": True
            }
            state["context"] = "Document ranking failed. Unable to process retrieved documents."
            
            # Log the error details for debugging
            import traceback
            print(f"[RERANKING] Full error trace: {traceback.format_exc()}")
        
        return state