# Lab 06: Tool-Using AI Agent with Ollama, Memory, RAG & Google Calendar

A progressive multi-tool AI Agent built for **PUSL3205 (Large Language Models & Generative AI)** using **LangChain**, **Ollama (`llama3.2:3b`)**, **SQLite**, **ChromaDB**, and the **Google Calendar API**.

---

## Architecture & Tech Stack

| Component | Technology / Model |
| :--- | :--- |
| **LLM (Tool Calling)** | `llama3.2:3b` (via Ollama) |
| **Embedding Model** | `qwen3-embedding:0.6b` (via Ollama) |
| **Orchestration** | LangChain (`langchain`, `langchain-ollama`, `langchain-chroma`) |
| **Desktop Automation** | `pyautogui`, `pygetwindow`, `psutil` |
| **Long-Term Memory** | SQLite (`student_memory.db`) |
| **Vector Database (RAG)** | ChromaDB (`chroma_db/`) |
| **External API** | Google Calendar API v3 (OAuth 2.0) |

---

## Project Structure

```text
Lab-06-AI-Agent/
├── calculator_agent.py      # Part A: Single-tool Windows Calculator agent
├── multi_tool_agent.py      # Part A Exercise: 6-tool Windows & system agent
├── memory_agent.py          # Part B: Short-term + Long-term SQLite memory agent
├── mem_rag_agent.py         # Part C: RAG-powered agent (Calculator + Memory + ChromaDB)
├── calendar_agent.py        # Part D: Google Calendar OAuth agent (Create & Read events)
├── screenshots/             # Verification outputs for Parts A–D
├── requirements.txt         # Frozen Python 3.12 dependencies
└── README.md
```

---

## Setup & Usage

### 1. Environment & Models
```powershell
py -3.12 -m venv agent_env
.\agent_env\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

### 2. Run Each Part
```powershell
python calculator_agent.py   # Part A
python multi_tool_agent.py   # Part A Exercise
python memory_agent.py       # Part B
python mem_rag_agent.py      # Part C (uses Lab 05 PDF knowledge base)
python calendar_agent.py     # Part D (requires local credentials.json)
```

> **Note:** For Part D, place your Google Cloud OAuth 2.0 Desktop Client JSON as `credentials.json` in this folder. `credentials.json` and `token.json` are excluded from version control for security.

---

## Verification & Results

### Part A: Calculator Agent
![Calculator Agent](screenshots/part_a_calculator.png)

### Part A Exercise: Multi-Tool Agent
![Multi-Tool Agent](screenshots/part_a_multi_tool.png)

### Part B: SQLite Memory Agent
![Memory Agent](screenshots/part_b_memory.png)

### Part C: RAG-Powered University AI Agent
![RAG Agent Retrieval](screenshots/part_c_rag_1.png)
![RAG Agent Response](screenshots/part_c_rag_2.png)

### Part D: Google Calendar AI Agent
![Google Calendar Agent](screenshots/part_d_calendar.png)