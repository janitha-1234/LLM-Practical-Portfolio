# Final Reflection — PUSL3205: Large Language Models & Generative AI

**Author:** Janitha Indumina  
**Degree:** BSc (Hons) Data Science — NSBM Green University (University of Plymouth)  
**Repository:** `LLM-Practical-Portfolio`

---

## 1. Overview & Learning Progression

Completing the six practical laboratories in **PUSL3205** provided a structured, end-to-end progression from classical machine learning to building autonomous, tool-using local AI agents. Rather than treating Large Language Models (LLMs) as black-box APIs, the portfolio moved deliberately through each layer of the modern AI stack:

1. **Foundations & Prompting (Labs 01–02):** Grounded the workflow in classical sentiment analysis and explored how structured prompting unlocks practical productivity in everyday tasks.
2. **Architecture & Adaptation (Labs 03–04):** Demystified how attention and transformer blocks operate under the hood by building a Tiny Transformer, followed by adapting pretrained models efficiently using **LoRA (Low-Rank Adaptation)**.
3. **Knowledge Grounding (Lab 05):** Addressed one of the biggest limitations of LLMs—hallucinations and static training cutoffs—by implementing a fully local **Retrieval-Augmented Generation (RAG)** pipeline over university PDF documents.
4. **Agency, Memory & Integration (Lab 06):** Transformed a passive chatbot into an active **AI Agent** capable of controlling desktop applications, retaining persistent user facts across sessions, querying the university knowledge base, and interacting with external services via the **Google Calendar API**.

---

## 2. Key Technical Takeaways

* **Local-First AI is Practical and Private:** Running `llama3.2:3b` and `qwen3-embedding:0.6b` locally via **Ollama** demonstrated that capable RAG and tool-calling systems can be built without paid cloud inference APIs or exposing private documents to third-party servers.
* **RAG Quality Depends on Ingestion & Guardrails:** Effective RAG is not just about connecting a vector store. Choosing sensible chunking parameters (`chunk_size=1000`, `chunk_overlap=200` with `PyMuPDFLoader`) and instructing the model to answer strictly from retrieved context were critical to preventing fabricated answers.
* **Memory Architecture Matters for Agents:** Separating **short-term conversation history** (recent turns in working memory) from **long-term persistent memory** (facts stored in SQLite via `student_memory.db`) allowed the agent to stay coherent within a chat while still remembering user details across separate runs.
* **Tool Calling Bridges LLMs and Real-World Actions:** Binding structured Python functions to `ChatOllama` via LangChain's `@tool` decorator shifted the LLM from generating text to orchestrating real actions—from desktop automation (`pyautogui`, `pygetwindow`, `psutil`) to live OAuth-authenticated API calls.

---

## 3. Challenges Faced & Solutions

* **Small Model Tool-Argument Parsing:** While testing the multi-tool agent (`Lab 06 - Part A`), `llama3.2:3b` truncated Windows directory paths containing spaces (such as `LLM and GAI`), causing `search_files` to fail. Wrapping paths in quotes and refining tool docstrings/system prompts resolved the argument extraction issue and highlighted the sensitivity of smaller 3B models to prompt formatting.
* **Environment & Dependency Management:** Balancing PyTorch, LangChain, ChromaDB, Streamlit, and Google API libraries required isolated Python 3.12 virtual environments (`rag_env` and `agent_env`) and frozen `requirements.txt` files to ensure reproducibility.
* **OAuth 2.0 Configuration & Secret Hygiene:** Integrating the Google Calendar API (`Lab 06 - Part D`) required configuring Google Cloud Console, enabling the Calendar API, setting up an External OAuth consent screen with explicit test users, and handling local Desktop App credentials (`credentials.json` and `token.json`). Excluding virtual environments, local databases, and OAuth tokens before committing to GitHub reinforced real-world software engineering and security practices.

---

## 4. Ethical, Security & Responsible AI Considerations

* **Hallucination Mitigation:** In academic and institutional settings, confident misinformation is a major risk. Implementing strict context-only prompting in Lab 05 verified that the assistant refuses to answer out-of-scope queries instead of guessing.
* **Least Privilege & Credential Protection:** Giving an AI agent write access to a user's file system, desktop UI, or Google Calendar introduces real operational risk. Keeping OAuth credentials strictly local and limiting the app to verified test users prevents unauthorized access.
* **Data Privacy:** Running embeddings and inference locally via Ollama keeps student notes, personal memory records, and institutional PDFs on the user's machine.

---

## 5. Future Improvements

If extended further, this portfolio could evolve into a full production-ready University Assistant by:
* **Adding Human-in-the-Loop Approval:** Requiring explicit user confirmation before executing side-effecting tools (like creating calendar events, writing files, or sending emails).
* **Expanding into Workflow Automation (n8n):** Connecting the local Ollama agent with visual workflow tools like n8n to automate multi-step tasks across Gmail, Google Docs, and Google Sheets.
* **Evaluating Larger / Specialized Models:** Benchmarking `llama3.2:3b` against larger local tool-calling models (e.g., 7B–8B parameter models) to improve argument reliability on complex multi-step queries.