# Lab 05: University AI Assistant (Local RAG Pipeline)

A local Retrieval-Augmented Generation (RAG) chatbot built for **PUSL3205 (Large Language Models & Generative AI)** using **LangChain**, **ChromaDB**, **Ollama**, and **Streamlit**. The assistant ingests university PDF documents into a persistent vector store and answers questions strictly from the retrieved context to prevent hallucinations.

---

## Architecture & Tech Stack

| Component | Technology / Model |
| :--- | :--- |
| **LLM (Generation)** | `llama3.2:3b` (via Ollama) |
| **Embedding Model** | `qwen3-embedding:0.6b` (via Ollama) |
| **Vector Database** | ChromaDB (`chroma_db/`) |
| **PDF Loader** | PyMuPDF (`PyMuPDFLoader`) |
| **Orchestration** | LangChain (`langchain`, `langchain-ollama`, `langchain-chroma`) |
| **Web Interface** | Streamlit (`app.py`) |

---

## Project Structure

```text
Lab-05-RAG-Assistant/
├── data/                   # Source university PDFs (e.g., Week 1.pdf)
├── chroma_db/              # Persistent ChromaDB vector store (generated)
├── screenshots/
│   ├── cli_output.png      # Terminal RAG test & anti-hallucination check
│   └── streamlit_app.png   # Streamlit web interface
├── ingest.py               # Loads PDFs, chunks text (1000/200), stores embeddings
├── rag_pipeline.py         # CLI interface for testing retrieval & generation
├── app.py                  # Streamlit chat UI with multi-PDF sidebar upload
├── requirements.txt        # Frozen Python 3.12 dependencies
└── README.md