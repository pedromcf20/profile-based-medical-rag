"""
Observability module for integrating Langfuse tracing with the medical RAG system.
Langfuse is an open-source LLM observability platform for monitoring, debugging, and optimizing LLM applications.
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_langfuse_handler():
    """
    Initialize and return a Langfuse callback handler for LangChain tracing.
    
    Returns:
        CallbackHandler or None: Langfuse handler if enabled and configured, None otherwise
    """
    # Check if Langfuse is enabled
    if os.getenv("LANGFUSE_ENABLED", "False").lower() != "true":
        print("ℹ️ Langfuse observability is disabled")
        return None
    
    # Check for required credentials
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    
    if not public_key or not secret_key:
        print("⚠️ Langfuse credentials not configured. Please set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env")
        print("   Get your keys at: https://cloud.langfuse.com")
        return None
    
    try:
        from langfuse.callback import CallbackHandler
        import signal
        from contextlib import contextmanager

        @contextmanager
        def timeout(seconds):
            def timeout_handler(signum, frame):
                raise TimeoutError("Langfuse initialization timed out")
            original_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(seconds)
            try:
                yield
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, original_handler)

        # Initialize Langfuse handler with configuration
        handler_config = {
            "public_key": public_key,
            "secret_key": secret_key,
        }

        # Add optional configuration
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        if host:
            handler_config["host"] = host

        project = os.getenv("LANGFUSE_PROJECT", "med_assistant")
        if project:
            handler_config["session_id"] = project

        # Initialize with timeout
        with timeout(5):
            handler = CallbackHandler(**handler_config)
            print(f"✅ Langfuse observability enabled (project: {project})")
            return handler
        
    except ImportError:
        print("⚠️ Langfuse not installed. Run: pip install langfuse")
        return None
    except TimeoutError:
        print("⚠️ Langfuse initialization timed out - continuing without observability")
        return None
    except Exception as e:
        print(f"⚠️ Failed to initialize Langfuse: {e}")
        return None

def flush_langfuse():
    """
    Flush any pending events to Langfuse.
    Important for short-lived scripts to ensure all events are sent.
    """
    try:
        from langfuse import Langfuse
        langfuse = Langfuse()
        langfuse.flush()
    except:
        pass  # Silently fail if not configured