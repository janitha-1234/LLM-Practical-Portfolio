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

---

## Setup & Usage

### 1. Environment & Models
```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

### 2. Ingest Documents
Place PDF files inside `data/` and run:
```powershell
python ingest.py
```
*Result:* Loaded `data/Week 1.pdf` (38 pages) and stored **36 chunks** in `chroma_db/`.

### 3. Run CLI Pipeline
```powershell
python rag_pipeline.py
```

### 4. Launch Streamlit Web App
```powershell
streamlit run app.py
```
The sidebar also supports uploading additional PDFs on the fly and appending them directly to the ChromaDB knowledge base.

---

## Verification & Results

### CLI Retrieval & Anti-Hallucination Check
Verified accurate answers on in-context technical questions (e.g., *Stemming vs. Lemmatization*, *Limitations of Bag of Words*) and confirmed the guardrail refuses to hallucinate when a query is not matched in the retrieved chunks.

![CLI Output](screenshots/cli_output.png)

### Streamlit Web Interface
![Streamlit App](screenshots/streamlit_app.png)
