"""
splitter.py
-----------
Splits LangChain Documents into smaller overlapping chunks.
Compatible with langchain-community >= 0.4.x
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(
    docs: list[Document],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[Document]:
    """
    Split a list of Documents into smaller chunks.

    Args:
        docs:       List of LangChain Document objects (from loader).
        chunk_size: Max characters per chunk.
        overlap:    Characters shared between consecutive chunks.

    Returns:
        List of chunked Document objects.
        Each chunk keeps the original metadata (source, page).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    chunks = splitter.split_documents(docs)
    print(f"✓ Split into {len(chunks)} chunks  "
          f"(chunk_size={chunk_size}, overlap={overlap})")
    return chunks