"""Agentic chatbot: LangChain + OpenAI, with tool use and chat memory.

Unlike chatbot.py (a plain LLM call), this wires the model into a
LangGraph ReAct agent that can decide, per turn, whether to call a tool
before answering, and persists conversation state across turns.
"""
import os
from datetime import datetime

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '12 * (4 + 1)'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Error: only basic arithmetic (+ - * / and parentheses) is allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"Error: {exc}"


@tool
def current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


llm = ChatOpenAI(model=MODEL, temperature=0)
agent = create_agent(
    llm,
    tools=[calculator, current_time],
    system_prompt="You are a helpful assistant. Use tools when they help answer accurately.",
    checkpointer=MemorySaver(),
)


def main() -> None:
    print(f"LangChain + OpenAI agentic chatbot ({MODEL}). Tools: calculator, current_time.")
    print("Type 'exit' to quit.\n")
    config = {"configurable": {"thread_id": "cli-session"}}

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        result = agent.invoke({"messages": [("human", user_input)]}, config=config)
        print(f"Bot: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
