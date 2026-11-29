import sqlite3
import subprocess
import time
from datetime import datetime
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

DB_PATH = "student_memory.db"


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


@tool
def open_calculator(expression: str) -> str:
    """Opens Windows Calculator and calculates a mathematical expression (e.g., '15*8')."""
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
    """Searches long-term SQLite memory for stored facts about the user (e.g., name, degree, interests)."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    words = [w.strip(".,?!").lower() for w in query.split() if len(w.strip(".,?!")) > 2]

    cursor.execute("SELECT fact FROM memories")
    all_rows = [row[0] for row in cursor.fetchall()]
    conn.close()

    if not all_rows:
        return "No matching memories found."

    matched = [
        fact for fact in all_rows
        if any(word in fact.lower() for word in words)
    ]
    results = matched if matched else all_rows
    return "Stored memories:\n" + "\n".join(f"- {r}" for r in results)


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [open_calculator, search_student_memory]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}

short_term_memory = []


def extract_and_store_memory(user_text: str):
    """Uses the LLM to detect personal facts worth saving to long-term SQLite memory."""
    prompt = (
        "Extract any personal facts about the user from this message "
        "(such as their name, degree, university, hobbies, or preferences). "
        "If there is a fact, reply with ONLY a short factual sentence (e.g., 'User's name is Alex.'). "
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
            "You are an Intelligent Student AI Agent with short-term conversation memory "
            "and long-term SQLite memory. "
            "When the user asks about themselves or past information, call search_student_memory. "
            "When the user asks to calculate anything, call open_calculator."
        )
    )

    # Working memory = System prompt + recent short-term memory + current question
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
            print(f"[TOOL RESULT] {result}")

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
    print("INTELLIGENT STUDENT AI AGENT")
    print("SHORT-TERM MEMORY")
    print("LONG-TERM SQLITE MEMORY")
    print("WORKING MEMORY")
    print("========================================")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        run_agent(user_input)