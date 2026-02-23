"""
pipeline.py
-----------
Orchestrates the full LangChain RAG pipeline with conversation memory.

Compatible with:
    langchain          >= 1.2.x
    langchain-community >= 0.4.x
    langchain-core      >= 1.2.x

Flow:
    PDF → Load → Split → Embed → Chroma → ConversationalRetrievalChain
                                               ↑
                                     ConversationBufferMemory
                                     (remembers previous Q&A)
"""

from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory

from rag.loader       import load_pdf
from rag.splitter     import split_documents
from rag.embedder     import get_embeddings
from rag.vector_store import build_vector_store, get_retriever
from rag.llm          import get_llm


class RAGPipeline:
    """
    LangChain-powered RAG pipeline with conversation memory.

    Usage:
        pipeline = RAGPipeline(pdf_path="docs/resume.pdf")
        answer   = pipeline.ask("What are his skills?")
        followup = pipeline.ask("Tell me more about the first one")
        # ↑ remembers previous question automatically
    """

    def __init__(
        self,
        pdf_path: str,
        chunk_size: int = 1000,
        overlap: int = 150,
        top_k: int = 5,
        provider: str = "ollama",
        model: str = "mistral",
        temperature: float = 0.0,
        persist_dir: str = "chroma_db",
    ):
        print("=" * 70)
        print("Initialising LangChain RAG Pipeline")
        print("=" * 70)

        # ── 1. Load PDF ────────────────────────────────────────────────
        print("\n[1/5] Loading PDF...")
        docs = load_pdf(pdf_path)

        # ── 2. Split into chunks ───────────────────────────────────────
        print("\n[2/5] Splitting into chunks...")
        chunks = split_documents(docs, chunk_size=chunk_size, overlap=overlap)

        # ── 3. Load embeddings ─────────────────────────────────────────
        print("\n[3/5] Loading embeddings...")
        embeddings = get_embeddings()

        # ── 4. Build vector store + retriever ─────────────────────────
        print("\n[4/5] Building vector store...")
        vector_store   = build_vector_store(chunks, embeddings, persist_dir)
        self.retriever = get_retriever(vector_store, top_k=top_k)

        # ── 5. Setup LLM + memory + chain ─────────────────────────────
        print("\n[5/5] Setting up LLM and memory...")
        llm = get_llm(provider=provider, model=model, temperature=temperature)

        # ConversationBufferMemory stores all previous Q&A pairs
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            output_key="answer",
            return_messages=True,
        )

        # ConversationalRetrievalChain ties everything together
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=self.retriever,
            memory=self.memory,
            return_source_documents=True,
            verbose=False,
        )

        print("\n✓ Pipeline ready!\n")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, question: str) -> str:
        """Ask a question. Memory is handled automatically."""
        print(f"\n{'=' * 70}")
        print(f"Question: {question}")
        print("=" * 70)

        result  = self.chain.invoke({"question": question})
        answer  = result["answer"]
        sources = result.get("source_documents", [])

        print(f"\nRetrieved {len(sources)} chunks:")
        for i, doc in enumerate(sources):
            page    = doc.metadata.get("page", "?")
            preview = doc.page_content.replace("\n", " ")[:80]
            print(f"  {i + 1}. [Page {page}] {preview}...")

        print(f"\nAnswer:\n{answer}")
        print("=" * 70)

        return answer

    def clear_memory(self) -> None:
        """Reset conversation history."""
        self.memory.clear()
        print("✓ Memory cleared")

    def get_history(self) -> list:
        """Return the full conversation history."""
        return self.memory.chat_memory.messages