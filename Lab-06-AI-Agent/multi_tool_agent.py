import os
import platform
import subprocess
import time
from datetime import datetime
import psutil
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


# 1. Calculator Tool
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


# 2. Date and Time Tool
@tool
def get_current_datetime() -> str:
    """Retrieves the current date and time."""
    now = datetime.now()
    return now.strftime("%A, %B %d, %Y - %I:%M:%S %p")


# 3. Notepad Tool
@tool
def open_notepad_and_write(text: str) -> str:
    """Opens Windows Notepad and types the provided text into it."""
    print("\n[EXECUTING] Opening Windows Notepad...")
    subprocess.Popen("notepad.exe")
    time.sleep(1.5)
    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.5)
        except Exception:
            pass
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: '{text}'"


# 4. File Search Tool
@tool
def search_files(directory: str, keyword_or_extension: str) -> str:
    """Searches for files matching a name or extension (e.g., '.pdf') in a directory."""
    if not os.path.exists(directory):
        return f"Directory not found: {directory}"
    matches = []
    target = keyword_or_extension.lower().strip()
    for root, _, files in os.walk(directory):
        # Skip virtual environments to keep search fast
        if "rag_env" in root or "agent_env" in root:
            continue
        for file in files:
            if target in file.lower():
                matches.append(os.path.join(root, file))
    if not matches:
        return f"No files matching '{keyword_or_extension}' found in {directory}."
    return "Found files:\n" + "\n".join(matches[:20])


# 5. File Creation Tool
@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Creates a text file with the given filename and content inside the specified directory."""
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully created '{filepath}' with content: '{content}'"


# 6. System Information Tool
@tool
def get_system_info() -> str:
    """Retrieves operating system, processor, and memory (RAM) specifications."""
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU Cores: {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical\n"
        f"Total RAM: {ram_gb} GB"
    )


# Bind all 6 tools to Llama 3.2
llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [
    open_calculator,
    get_current_datetime,
    open_notepad_and_write,
    search_files,
    create_text_file,
    get_system_info,
]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}


def run_agent(question: str):
    messages = [
        SystemMessage(
            content=(
                "You are a helpful Windows AI Agent with access to 6 tools: "
                "open_calculator, get_current_datetime, open_notepad_and_write, "
                "search_files, create_text_file, and get_system_info. "
                "Always select and call the appropriate tool for the user's request."
            )
        ),
        HumanMessage(content=question),
    ]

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
        print(f"\nAgent: {final_response.content}\n")
    else:
        print(f"\nAgent: {response.content}\n")


if __name__ == "__main__":
    print("=== Part A Exercise: Multi-Tool AI Agent (type 'exit' to quit) ===")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        run_agent(user_input)