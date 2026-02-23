"""
embedder.py
-----------
Creates embeddings using LangChain's HuggingFaceEmbeddings wrapper.
Compatible with langchain-huggingface >= 0.0.3
"""

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL = "all-MiniLM-L6-v2"


def get_embeddings(model_name: str = DEFAULT_MODEL) -> HuggingFaceEmbeddings:
    """
    Load and return a LangChain HuggingFaceEmbeddings object.

    Args:
        model_name: HuggingFace model name.

    Returns:
        HuggingFaceEmbeddings instance ready to use.
    """
    print(f"Loading embedding model '{model_name}'...")
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("✓ Embedding model loaded")
    return embeddings