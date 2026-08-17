# langgraph-conversation-memory

A minimal, runnable LangGraph agent I built to demonstrate conversation
memory as **part of the graph's state**, instead of a separate memory
object bolted onto a chain (the LangChain approach). This is a follow-up
to an earlier LangChain conversation-history exercise I did, now
translated into LangGraph.

## What this covers

| Topic                            | Where it lives in the code                          |
|-----------------------------------|-------------------------------------------------------|
| LangGraph State                  | `AgentState(TypedDict)` with an `add_messages` reducer |
| Message History                  | `state["messages"]`, auto-appended by every node       |
| Thread / Session IDs             | `config = {"configurable": {"thread_id": ...}}`        |
| Persistent Conversation Context  | `MemorySaver` checkpointer (swappable for Sqlite/Postgres) |
| State Across Multiple Nodes      | `agent → tools → agent_after_tool` all share one state |
| Multiple Sessions                | Any number of independent `thread_id`s                 |
| Resettable History               | `reset_history(thread_id)`                              |
| Tool Calling + Memory (bonus)    | `get_weather` tool, result folded back into the thread  |

## How it works

Conversation memory in LangGraph isn't a separate object injected at call
time (like `ConversationBufferMemory` or `RunnableWithMessageHistory` in
LangChain). It's just a field on the graph's state:

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
```

The `add_messages` reducer means nodes don't overwrite the message list —
LangGraph appends whatever a node returns onto what's already there. Every
node in the graph (`agent`, `tools`, `agent_after_tool`) reads and adds to
this same list, so history survives the walk through multiple nodes for
free.

Persistence across separate calls comes from a **checkpointer**:

```python
checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

Every `graph.invoke()` takes a `thread_id`. LangGraph loads that thread's
saved state before running and saves it again after — this is the direct
analog of `session_id` from my LangChain `RunnableWithMessageHistory`
setup. Two different `thread_id`s never see each other's messages.

## Requirements

```bash
pip install langgraph langchain-core
```

I used a small `MockChatModel` so the file runs with **zero API keys** —
swapping in a real model is a one-line change:

```python
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o").bind_tools([get_weather])

# from langchain_anthropic import ChatAnthropic
# llm = ChatAnthropic(model="claude-sonnet-4-6").bind_tools([get_weather])
```

## Run it

```bash
python langgraph_memory_agent.py
```

The demo output walks through: a session remembering a name across turns,
a tool call whose result gets used in the next reply, a second session
that's completely isolated from the first, and a reset that wipes a
session's memory.

## Using it in other code

```python
from langgraph_memory_agent import chat, get_history, reset_history

chat("Hi, I'm Ali.", thread_id="user-123")
chat("What's my name?", thread_id="user-123")   # remembers "Ali"

get_history("user-123")      # inspect the full message list
reset_history("user-123")    # wipe this session's memory
```

## Taking it further (bonus items)

- **Real persistence across restarts** — swap `MemorySaver` for
  `langgraph.checkpoint.sqlite.SqliteSaver` or
  `langgraph.checkpoint.postgres.PostgresSaver`. No other code changes
  needed.
- **LangSmith tracing** — set `LANGCHAIN_TRACING_V2=true` and
  `LANGCHAIN_API_KEY` as environment variables. LangGraph nodes trace
  automatically, no code changes needed.
- **More tools** — add to the `tools=[...]` list passed to `bind_tools`
  and to `tools_by_name`; the `tools` node already handles arbitrary
  tool calls generically.

## File structure

```
.
├── langgraph_memory_agent.py   # the whole implementation, single file
└── README.md
```

## License

MIT
