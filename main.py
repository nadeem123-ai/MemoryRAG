"""
main.py
-------
Entry point for the LangChain RAG pipeline.
Runs a demo then drops into an interactive Q&A loop with memory.

Usage:
    # Ollama (local)
    python main.py

    # OpenAI (cloud)
    python main.py --provider openai --model gpt-4o-mini

    # Custom PDF
    python main.py --pdf docs/your_file.pdf
"""

import argparse
from rag import RAGPipeline # pyright: ignore[reportAttributeAccessIssue]

# ── Demo questions ─────────────────────────────────────────────────────────────
DEMO_QUESTIONS = [
    "Who is Muhammad Nadeem and what does he do?",
    "What are his technical skills?",
    "Tell me more about his experience with RAG pipelines",  # ← tests memory
]


def run_demo(pipeline: RAGPipeline) -> None:
    """Run demo questions to show memory working across turns."""
    print("\n" + "=" * 70)
    print("DEMO MODE — watch how memory works across questions")
    print("=" * 70)

    for question in DEMO_QUESTIONS:
        pipeline.ask(question)
        input("\nPress Enter for next question...")


def run_interactive(pipeline: RAGPipeline) -> None:
    """Interactive Q&A loop with memory."""
    print("\n" + "=" * 70)
    print("INTERACTIVE MODE — type 'exit' to quit, 'clear' to reset memory")
    print("=" * 70 + "\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        # Clear memory command
        if question.lower() == "clear":
            pipeline.clear_memory()
            print("✓ Conversation memory cleared — starting fresh\n")
            continue

        # Show history command
        if question.lower() == "history":
            history = pipeline.get_history()
            if not history:
                print("No conversation history yet.\n")
            else:
                print(f"\n--- Conversation History ({len(history)} messages) ---")
                for msg in history:
                    role = "You" if msg.type == "human" else "Assistant"
                    print(f"{role}: {str(msg.content)[:100]}...")
                print()
            continue

        try:
            pipeline.ask(question)
        except Exception as e:
            print(f"Error: {e}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangChain RAG Q&A with conversation memory"
    )
    parser.add_argument(
        "--pdf",
        default="docs/Nadeem_Updated_Resume_26.pdf",
        help="Path to the PDF file",
    )
    parser.add_argument(
        "--provider",
        default="ollama",
        choices=["ollama", "openai"],
        help="LLM provider: 'ollama' (local) or 'openai' (cloud)",
    )
    parser.add_argument(
        "--model",
        default="mistral",
        help="Model name (mistral / llama3 for Ollama, gpt-4o-mini for OpenAI)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query",
    )
    parser.add_argument(
        "--no-demo",
        action="store_true",
        help="Skip demo and go straight to interactive mode",
    )
    args = parser.parse_args()

    # Build pipeline
    pipeline = RAGPipeline(
        pdf_path=args.pdf,
        top_k=args.top_k,
        provider=args.provider,
        model=args.model,
    )

    if not args.no_demo:
        run_demo(pipeline)

    run_interactive(pipeline)


if __name__ == "__main__":
    main()