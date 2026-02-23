"""
loader.py
---------
Loads PDF documents using LangChain's PyPDFLoader.
Compatible with langchain-community >= 0.4.x
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(pdf_path: str) -> list[Document]:
    """
    Load a PDF file and return a list of LangChain Document objects.

    Each Document contains:
        - page_content : the text of that page
        - metadata     : { source, page }

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of Document objects, one per page.
    """
    print(f"Loading PDF: '{pdf_path}'...")
    loader = PyPDFLoader(pdf_path)
    docs   = loader.load()
    print(f"✓ Loaded {len(docs)} pages")
    return docs