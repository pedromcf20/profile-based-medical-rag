"""
Observability module for the medical RAG system.
Provides integration with various observability and monitoring tools.
"""

from .langfuse_handler import get_langfuse_handler, flush_langfuse

__all__ = ['get_langfuse_handler', 'flush_langfuse']