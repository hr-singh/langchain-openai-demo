"""Basic conversational chatbot: LangChain + OpenAI with chat memory."""
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

llm = ChatOpenAI(model=MODEL, temperature=0.7, streaming=True)


def main() -> None:
    print(f"LangChain + OpenAI chatbot ({MODEL}). Type 'exit' to quit.\n")

    history = [SystemMessage("You are a helpful, concise assistant.")]

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        history.append(HumanMessage(user_input))

        print("Bot: ", end="", flush=True)
        reply = ""
        for chunk in llm.stream(history):
            print(chunk.content, end="", flush=True)
            reply += chunk.content
        print("\n")

        history.append(AIMessage(reply))


if __name__ == "__main__":
    main()
