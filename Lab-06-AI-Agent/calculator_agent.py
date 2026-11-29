import subprocess
import time
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


# 1. Define the Calculator Tool
@tool
def open_calculator(expression: str) -> str:
    """Opens Windows Calculator and enters a mathematical expression to calculate it.
    Example expression: '7*4', '25*4', '100+50'.
    """
    print(f"\n[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    time.sleep(1.5)

    # Focus the Calculator window if found
    windows = gw.getWindowsWithTitle("Calculator")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.5)
        except Exception:
            pass

    # Clean expression and type it into Calculator
    clean_expr = expression.replace(" ", "").replace("x", "*").replace("X", "*")
    pyautogui.write(clean_expr, interval=0.1)
    pyautogui.press("enter")

    print(f"[SUCCESS] Expression entered into Calculator.")
    return f"Entered {clean_expr} into Windows Calculator."


# 2. Initialize LLM and bind tool
llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [open_calculator]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}


# 3. Agent Execution Loop
def run_agent(question: str):
    messages = [
        SystemMessage(
            content=(
                "You are a helpful AI assistant. "
                "When the user asks you to calculate anything, you MUST call the open_calculator tool. "
                "Pass the complete mathematical expression (e.g., '7*4') to the tool."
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
            print(f"[TOOL RESULT] {result}")

            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

        final_response = llm_with_tools.invoke(messages)
        print(f"\nAgent: {final_response.content}\n")
    else:
        print(f"\nAgent: {response.content}\n")


if __name__ == "__main__":
    print("=== Part A: Calculator AI Agent (type 'exit' to quit) ===")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        run_agent(user_input)