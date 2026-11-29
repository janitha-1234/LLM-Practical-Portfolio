import os
import sqlite3
import subprocess
import time
from datetime import datetime
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

DB_PATH = "student_memory.db"
CHROMA_DIR = "chroma_db"
PDF_PATH = os.path.join("..", "Lab-05-RAG-Assistant", "data", "Week 1.pdf")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT UNIQUE,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_memory(fact: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR IGNORE INTO memories (fact, created_at) VALUES (?, ?)",
            (fact.strip(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
    finally:
        conn.close()


embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")


def get_vectorstore():
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    print(f"[RAG SETUP] Building vector store from {PDF_PATH}...")
    loader = PyMuPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    vs = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=CHROMA_DIR
    )
    print(f"[RAG SETUP] Indexed {len(chunks)} chunks into {CHROMA_DIR}/.")
    return vs


vectorstore = get_vectorstore()


@tool
def open_calculator(expression: str) -> str:
    """Opens Windows Calculator and calculates a mathematical expression (e.g., '25*4')."""
    print("\n[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    time.sleep(1.5)
    windows = gw.getWindowsWithTitle("Calculator")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.5)
        except Exception:
            pass
    clean_expr = expression.replace(" ", "").replace("x", "*").replace("X", "*")
    pyautogui.write(clean_expr, interval=0.1)
    pyautogui.press("enter")
    return f"Entered {clean_expr} into Windows Calculator."


@tool
def search_student_memory(query: str) -> str:
    """Searches long-term SQLite memory for stored personal facts about the user."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    words = [w.strip(".,?!").lower() for w in query.split() if len(w.strip(".,?!")) > 2]
    cursor.execute("SELECT fact FROM memories")
    all_rows = [row[0] for row in cursor.fetchall()]
    conn.close()

    if not all_rows:
        return "No matching memories found."

    matched = [fact for fact in all_rows if any(word in fact.lower() for word in words)]
    results = matched if matched else all_rows
    return "Stored memories:\n" + "\n".join(f"- {r}" for r in results)


@tool
def search_university_knowledge(query: str) -> str:
    """Searches the university PDF knowledge base (lecture notes / handbook) for academic or course concepts."""
    print(f"\n[EXECUTING] Searching university knowledge for: '{query}'")
    docs = vectorstore.similarity_search(query, k=3)
    if not docs:
        return "No relevant university documents found."

    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        formatted.append(f"Source: {source}, Page: {page}\n{doc.page_content[:400]}")
    return "\n---\n".join(formatted)


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [open_calculator, search_student_memory, search_university_knowledge]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}

short_term_memory = []


def extract_and_store_memory(user_text: str):
    prompt = (
        "Extract any personal facts about the user from this message "
        "(name, degree, university, hobbies, preferences). "
        "If there is a personal fact, reply with ONLY one short factual sentence. "
        "If there is NO personal fact (e.g., a question or calculation), reply with ONLY: NONE\n\n"
        f"Message: {user_text}"
    )
    resp = llm.invoke([HumanMessage(content=prompt)]).content.strip()
    if resp.upper() != "NONE" and "NONE" not in resp.upper():
        save_memory(resp)
        print(f"\n[NEW MEMORIES DETECTED]\n[SAVED] {resp}")
    else:
        print("\n[MEMORY] No new information to save.")


def run_agent(question: str):
    extract_and_store_memory(question)

    system_msg = SystemMessage(
        content=(
            "You are an Intelligent University AI Agent with 3 tools:\n"
            "1. open_calculator: for math calculations.\n"
            "2. search_student_memory: for personal facts about the user.\n"
            "3. search_university_knowledge: for academic, NLP, LLM, or university course questions.\n"
            "Always call the appropriate tool before answering."
        )
    )

    messages = [system_msg] + short_term_memory[-6:] + [HumanMessage(content=question)]
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_args}")

            result = tool_map[tool_name].invoke(tool_args)
            print(f"[TOOL RESULT]\n{result}")

            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

        final_response = llm_with_tools.invoke(messages)
        answer = final_response.content
    else:
        answer = response.content

    short_term_memory.append(HumanMessage(content=question))
    short_term_memory.append(AIMessage(content=answer))
    print("\n[SHORT-TERM MEMORY] Conversation updated.")
    print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    init_db()
    print("========================================")
    print("PART C: RAG-POWERED UNIVERSITY AI AGENT")
    print("Tools: Calculator | SQLite Memory | RAG")
    print("========================================")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        run_agent(user_input)