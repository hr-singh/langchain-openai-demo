# LangChain + OpenAI Chatbot Sample

Two small CLI examples showing how to build a chatbot with [LangChain](https://python.langchain.com/) and OpenAI:

- **`chatbot.py`** — a plain conversational chatbot. Streams responses and keeps chat history in memory.
- **`agent.py`** — an *agentic* chatbot built with LangChain's `create_agent`. The model can decide, per turn, whether to call a tool (`calculator`, `current_time`) before answering, and conversation state persists via a `MemorySaver` checkpointer.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```bash
copy .env.example .env
```

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

## Run

```bash
python chatbot.py   # plain chatbot with memory
python agent.py      # agentic chatbot with tools + memory
```

Type `exit` to quit either one.

## Try the agent's tools

Ask `agent.py` things like:
- "What's 23 * 47 + 8?" → uses the `calculator` tool
- "What time is it right now?" → uses the `current_time` tool
- Follow-up questions referencing earlier turns → memory persists per session via `thread_id`

## Notes

- Built against LangChain 1.x (`langchain.agents.create_agent`), the current unified agent API — not the older, now-deprecated `RunnableWithMessageHistory` / `create_tool_calling_agent` patterns.
- The calculator tool restricts input to digits and `+ - * / ( )` before evaluating, so it can't be used to execute arbitrary code.
- To add your own tool: write a function, decorate it with `@tool` from `langchain_core.tools`, give it a docstring (the model reads this to decide when to call it), and add it to the `tools=[...]` list in `agent.py`.
