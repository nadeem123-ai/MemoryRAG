"""
llm.py
------
LLM setup supporting both Ollama (local) and OpenAI (cloud).
Compatible with langchain-ollama >= 0.1.0 and langchain-openai >= 0.1.0
"""

import os
from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseLanguageModel
from dotenv import load_dotenv

load_dotenv()


def get_llm(
    provider: str = "ollama",
    model: str = "mistral",
    temperature: float = 0.0,
) -> BaseLanguageModel:
    """
    Return a LangChain LLM based on the chosen provider.

    Args:
        provider:    'ollama' for local inference, 'openai' for cloud.
        model:       Model name.
                     Ollama  → 'mistral', 'llama3', 'gemma3:4b'
                     OpenAI  → 'gpt-4o', 'gpt-4o-mini'
        temperature: 0.0 = deterministic, 1.0 = creative.

    Returns:
        LangChain LLM object (same interface regardless of provider).
    """
    if provider == "ollama":
        print(f"Using Ollama model: '{model}'")
        llm = OllamaLLM(
            model=model,
            temperature=temperature,
        )
        print("✓ Ollama LLM ready")
        return llm

    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found.\n"
                "Create a .env file with:\n"
                "  OPENAI_API_KEY=sk-..."
            )
        print(f"Using OpenAI model: '{model}'")
        llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key, # pyright: ignore[reportArgumentType]
        )
        print("✓ OpenAI LLM ready")
        return llm

    else:
        raise ValueError(
            f"Unknown provider '{provider}'. Use 'ollama' or 'openai'."
        )