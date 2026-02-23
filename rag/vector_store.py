"""
vector_store.py
---------------
Builds and manages a Chroma vector store.
Compatible with langchain-community >= 0.4.x and chromadb >= 0.5.0
"""

import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

CHROMA_DIR = "chroma_db"


def build_vector_store(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
    persist_dir: str = CHROMA_DIR,
) -> Chroma:
    """
    Build or load a Chroma vector store from document chunks.

    - First run : embeds all chunks and saves to disk in 'chroma_db/'
    - Next runs : loads directly from disk — no re-embedding needed

    Args:
        chunks:      List of chunked Document objects.
        embeddings:  LangChain embeddings object.
        persist_dir: Folder where Chroma stores its data.

    Returns:
        LangChain Chroma vector store.
    """
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print(f"[Chroma] Loading existing store from '{persist_dir}'...")
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )
        print("✓ Chroma store loaded from disk")
    else:
        print(f"[Chroma] Building new store in '{persist_dir}'...")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
        )
        print(f"✓ Chroma store built and saved to '{persist_dir}'")

    return vector_store


def get_retriever(vector_store: Chroma, top_k: int = 5):
    """
    Create a retriever from the Chroma vector store.

    Args:
        vector_store: LangChain Chroma vector store.
        top_k:        Number of chunks to retrieve per query.

    Returns:
        LangChain retriever object.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    print(f"✓ Retriever ready  (top_k={top_k})")
    return retriever