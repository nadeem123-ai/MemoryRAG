# 🧠 MemoryRAG — Conversational RAG with Memory

A production-grade RAG (Retrieval-Augmented Generation) pipeline built with **LangChain** that remembers your conversation history. Ask follow-up questions naturally — it knows what you talked about before.

> **Part 2 of the DeepRAG series.**
> [Part 1 — Built from scratch](https://github.com/nadeem123-ai/DeepRAG) | Part 2 — Built with LangChain ← you are here

---

## ✨ What Makes This Special

Most RAG systems treat every question independently. **MemoryRAG remembers.**

```
You:  "What are his technical skills?"
AI:   "He knows Python, LangChain, FAISS..."

You:  "Tell me more about the first one"   ← no context given!
AI:   "Python is used for..."              ← knows "first one" = Python ✅
```

This is powered by `ConversationBufferMemory` — every Q&A is stored and injected into the next question automatically.

---

## 🚀 Features

- 🧠 **Conversation Memory** — remembers all previous Q&A in a session
- 📄 **Smart PDF Loading** — handles any PDF automatically
- ✂️ **Recursive Chunking** — splits at natural boundaries (paragraphs → sentences → words)
- 🔢 **HuggingFace Embeddings** — `all-MiniLM-L6-v2` (384-dim vectors)
- 🗄️ **Chroma DB** — persistent vector store, no re-embedding on restart
- 🤖 **Dual LLM Support** — Ollama (local/free) or OpenAI (cloud)
- 🔄 **One flag switch** — change LLM provider without touching code

---

## 🏗️ Project Structure

```
MemoryRAG/
├── docs/                    ← put your PDF files here
├── rag/
│   ├── __init__.py
│   ├── loader.py            ← PDF loading with pdfplumber
│   ├── splitter.py          ← RecursiveCharacterTextSplitter
│   ├── embedder.py          ← HuggingFaceEmbeddings
│   ├── vector_store.py      ← Chroma DB (persistent)
│   ├── llm.py               ← Ollama + OpenAI unified interface
│   └── pipeline.py          ← ConversationalRetrievalChain + Memory
├── main.py                  ← terminal Q&A with memory
├── .env.example             ← OpenAI API key template
└── requirements.txt
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/MemoryRAG.git
cd MemoryRAG
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Ollama (for local LLM)
Download from: https://ollama.com
```bash
ollama pull mistral
```

### 5. (Optional) OpenAI setup
```bash
cp .env.example .env
# Add your OPENAI_API_KEY inside .env
```

---

## 🖥️ Usage

### Using Ollama (local, free)
```bash
python main.py
python main.py --pdf docs/your_file.pdf
```

### Using OpenAI (cloud)
```bash
python main.py --provider openai --model gpt-4o-mini
```

### Custom settings
```bash
python main.py --pdf docs/your_file.pdf --top-k 8 --no-demo
```

### Interactive Commands
```
clear    → reset conversation memory (start fresh)
history  → show all previous Q&A stored in memory
exit     → quit
```

---

## 🔍 How It Works

```
Your Question
      ↓
ConversationalRetrievalChain
      ↓
  [Memory] injects previous chat history
      ↓
  [Chroma] finds top-k relevant chunks
      ↓
  [LLM] generates answer using chunks + history
      ↓
  [Memory] saves Q&A for next turn
      ↓
Answer
```

---

## 🔄 LangChain vs From Scratch

| Component | From Scratch (DeepRAG) | LangChain (MemoryRAG) |
|-----------|----------------------|----------------------|
| PDF Loading | custom pdfplumber | PyPDFLoader |
| Chunking | fixed character split | RecursiveCharacterTextSplitter |
| Vector Store | FAISS + pickle | Chroma DB (persistent) |
| Retrieval | manual search loop | as_retriever() |
| Generation | manual prompt + Ollama | ConversationalRetrievalChain |
| Memory | ❌ none | ConversationBufferMemory ✅ |
| LLM Switch | code change needed | one CLI flag |
| Code lines | ~300 | ~150 |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain 1.2.x |
| Embeddings | HuggingFace sentence-transformers |
| Vector DB | Chroma DB (persistent) |
| Local LLM | Ollama + Mistral |
| Cloud LLM | OpenAI GPT-4o / GPT-4o-mini |
| Memory | ConversationBufferMemory |
| Chain | ConversationalRetrievalChain |
| PDF | pdfplumber |
| Language | Python 3.10 |

---

## 💡 Key Learnings

**LangChain's unified interface is powerful**
Switching from FAISS to Chroma? Only one file changed.
Switching from Ollama to OpenAI? One CLI flag.
Everything downstream stays identical.

**Chroma DB > FAISS for persistence**
FAISS needs manual pickle caching. Chroma saves automatically and loads instantly on restart.

**RecursiveCharacterTextSplitter > fixed chunking**
Tries to split at paragraph breaks → sentences → words → characters.
Preserves natural context, better retrieval quality.

**Build from scratch first**
I built DeepRAG manually before this. When I used LangChain, I understood every abstraction because I had already implemented it myself.

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙋 Author

**Muhammad Nadeem**
AI / ML Engineer · LangChain · RAG · Generative AI · LLM Systems

⭐ If you found this useful, please give it a star!