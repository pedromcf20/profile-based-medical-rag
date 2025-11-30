from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Literal
import uvicorn
import argparse
import json
import asyncio
import logging
import re
from datetime import datetime
from uuid import uuid4

from agent import MedRAGSystem

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("rag-api")

# --- Pydantic Models ---

# OpenAI API compatible models
class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str

class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "default"
    messages: List[Message]
    stream: Optional[bool] = False
    user: Optional[str] = "default"
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    max_tokens: Optional[int] = None
    profile: Optional[str] = None  # Custom field for your RAG system

class ChatCompletionResponseChoice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str = "stop"

class ChatCompletionResponseUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: ChatCompletionResponseUsage

# Original RAG system models
class Reference(BaseModel):
    index: int
    reference: str
    url: Optional[str] = None

class QueryRequest(BaseModel):
    query: str
    user: str = "default"
    profile: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    references: List[Reference] = []
    
    def format_for_display(self) -> str:
        """Format the response for human-readable display with improved readability and structure"""
        # Start with the main answer
        result = f"{self.answer}\n\n"
        
        # Add a clear separator before references
        if self.references:
            result += "---\n\n"
            result += "## References\n\n"
            for reference in self.references:
                # Format each reference with clear visual structure and consistent styling
                if reference.url:
                    # Use markdown link format if URL is available
                    result += f"**[{reference.index}]** [{reference.reference}]({reference.url})"
                else:
                    # Otherwise use plain text
                    result += f"**[{reference.index}]** {reference.reference}"

                result += "\n"
            
            result += "\n"
        
        return result

# --- Initialize App ---

# Create FastAPI app
app = FastAPI(
    title="Enhanced RAG System API",
    description="API for querying the Enhanced RAG System",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the RAG system
system = MedRAGSystem()

# --- Helper Functions ---

def extract_last_user_message(messages):
    """Extract the last user message from a list of messages"""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""

async def generate_streaming_response(response_obj, response_content):
    """Generate a streaming response in SSE format with improved chunking"""
    # First, send a simple setup chunk with the role
    yield f"data: {json.dumps({'id': response_obj['id'], 'object': 'chat.completion.chunk', 'created': response_obj['created'], 'model': response_obj['model'], 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
    
    # More intelligent chunking for better streaming experience
    # Split by sections first (## headers), then by paragraphs, then by sentences
    
    # First, split by markdown headers
    sections = []
    current_section = ""
    
    for line in response_content.split('\n'):
        if line.startswith('##'):
            if current_section:
                sections.append(current_section)
            current_section = line + '\n'
        else:
            current_section += line + '\n'
    
    if current_section:
        sections.append(current_section)
    
    # If no sections were found, fall back to paragraph splitting
    if len(sections) <= 1:
        sections = response_content.split('\n\n')
    
    # Process each section
    for i, section in enumerate(sections):
        # For longer sections, split further
        if len(section) > 100:
            # Split by sentences for main content, keep headers intact
            sentences = []
            current = ""
            
            # Simple sentence splitting (not perfect but good enough)
            for char in section:
                current += char
                if char in ['.', '!', '?'] and len(current) > 20:
                    sentences.append(current)
                    current = ""
            
            if current:
                sentences.append(current)
                
            # Send sentences as chunks
            for sentence in sentences:
                chunk_data = {
                    "id": response_obj["id"],
                    "object": "chat.completion.chunk",
                    "created": response_obj["created"],
                    "model": response_obj["model"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": sentence},
                            "finish_reason": None
                        }
                    ]
                }
                yield f"data: {json.dumps(chunk_data)}\n\n"
                await asyncio.sleep(0.01)
        else:
            # Send shorter sections as a single chunk
            chunk_data = {
                "id": response_obj["id"],
                "object": "chat.completion.chunk",
                "created": response_obj["created"],
                "model": response_obj["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": section + "\n\n" if not section.endswith('\n\n') else section},
                        "finish_reason": None if i < len(sections) - 1 else "stop"
                    }
                ]
            }
            yield f"data: {json.dumps(chunk_data)}\n\n"
            await asyncio.sleep(0.01)
    
    # Send [DONE] marker
    yield "data: [DONE]\n\n"

def enhance_answer_structure(answer, query, references=[]):
    """Add better structure to the answer if needed"""
    # Add a title if not present
    if not re.search(r'^#\s', answer, re.MULTILINE):
        query_text = query.strip(' ?!.')
        if len(query_text) > 50:
            # Create a shorter title from the query
            title_text = query_text[:50] + "..."
        else:
            title_text = query_text
            
        title = f"# {title_text.capitalize()}\n\n"
        answer = title + answer
    
    # Ensure consistent section formatting
    answer = re.sub(r'^(\d+)\.\s+(.*?)$', r'## \1. \2', answer, flags=re.MULTILINE)
    
    # Convert reference brackets to links if references with URLs are available
    if references:
        for ref in references:
            if ref.get("url"):
                # Replace reference [index] with markdown link
                pattern = r'\[' + str(ref.get("index")) + r'\]'
                replacement = f'[[{ref.get("index")}]]({ref.get("url")})'
                answer = re.sub(pattern, replacement, answer)
    
    return answer

# --- API Endpoints ---

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Welcome to the Enhanced RAG System API"}

@app.get("/status")
async def check_status():
    """Check the system status"""
    status = system.check_status()
    return {"status": status}

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Original RAG system query endpoint"""
    try:
        result = system.run(request.query, user_id="default", profile_type="academic_researcher")
        
        # Format the response according to the response model
        response = QueryResponse(
            answer=result["answer"],
            references=[Reference(**reference) for reference in result.get("references", [])]
        )

        return response
    except Exception as e:
        logger.error(f"Error in query: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI-compatible chat completions endpoint with enhanced formatting"""
    try:
        # Parse the request body
        body = await request.json()
        stream_mode = body.get("stream", False)
        
        # Extract the last user message as the query
        messages = body.get("messages", [])
        query = extract_last_user_message(messages)
        
        if not query:
            logger.warning("No user message found in request")
            return JSONResponse(
                status_code=400,
                content={"error": "No user message found"}
            )
        
        logger.info(f"Processing query: {query[:50]}...")
        
        # Process the query through the RAG system
        result = system.run(query, profile_type="academic_researcher")
        
        # Log reference count
        reference_count = len(result.get("references", []))
        logger.info(f"Retrieved {reference_count} references")
        
        # Enhance the answer structure if needed
        enhanced_answer = enhance_answer_structure(result.get("answer", ""), query, result.get("references", []))
        
        # Format the complete response including references
        formatted_response = QueryResponse(
            answer=enhanced_answer,
            references=[Reference(**reference) for reference in result.get("references", [])]
        )
        
        # Get the formatted text that includes references
        response_content = formatted_response.format_for_display()
        logger.info(f"Formatted response length: {len(response_content)} characters")
        
        # Create response object
        response_obj = {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion",
            "created": int(datetime.utcnow().timestamp()),
            "model": body.get("model", "default"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_content
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": len(query.split()),
                "completion_tokens": len(response_content.split()),
                "total_tokens": len(query.split()) + len(response_content.split())
            }
        }
        
        # Return streaming or standard response based on request
        if stream_mode:
            logger.info("Returning streaming response")
            return StreamingResponse(
                generate_streaming_response(response_obj, response_content),
                media_type="text/event-stream"
            )
        else:
            logger.info("Returning standard response")
            return JSONResponse(content=response_obj)
            
    except Exception as e:
        logger.error(f"Error in chat_completions: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.get("/v1/models")
async def list_models():
    """OpenAI-compatible models listing endpoint"""
    return JSONResponse(content={
        "object": "list",
        "data": [
            {
                "id": "default",
                "object": "model",
                "created": int(datetime.utcnow().timestamp()),
                "owned_by": "enhanced-rag",
                "permission": [],
            }
        ]
    })

# Add OPTIONS handler for better CORS support
@app.options("/{path:path}")
async def options_route(path: str):
    """Handle OPTIONS requests"""
    return JSONResponse(content={"status": "ok"})

# --- Main Application Entry Point ---

def main():
    """Run the FastAPI application using uvicorn."""
    parser = argparse.ArgumentParser(description="Enhanced RAG System API")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the API on")
    parser.add_argument("--port", type=int, default=8050, help="Port to run the API on")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    
    args = parser.parse_args()
    
    logger.info(f"Starting Enhanced RAG System API on {args.host}:{args.port}")
    uvicorn.run(
        "app:app", 
        host=args.host, 
        port=args.port, 
        reload=args.reload
    )

if __name__ == "__main__":
    main()