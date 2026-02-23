"""
rag/
----
LangChain RAG package.

Public surface:
    from rag import RAGPipeline
"""

from rag.pipeline import RAGPipeline # pyright: ignore[reportAttributeAccessIssue]

__all__ = ["RAGPipeline"]