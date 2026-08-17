"""
LangGraph Conversation Memory Agent
====================================
Covers: LangGraph State, Message History, Thread/Session IDs,
Persistent Conversation Context, State Across Multiple Nodes,
Tool Calling + Memory, and Resettable History.

Earlier I did conversation history in LangChain (RunnableWithMessageHistory /
ConversationBufferMemory). Here I'm doing the same idea in LangGraph, where
memory is a first-class part of the graph's STATE, threaded through every
node instead of living in a separate memory object bolted onto a chain.

I'm using a mock model (`MockChatModel`) so the file runs without an API
key. Swapping in a real model (ChatOpenAI, ChatAnthropic, etc.) is a
one-line change -- everything else stays the same.
"""

from __future__ import annotations

import operator
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# 1. LANGGRAPH STATE
# ---------------------------------------------------------------------------
# In LangChain I stored history in a ChatMessageHistory object that lived
# OUTSIDE the chain and got injected at call time. In LangGraph, history is
# just a field in a TypedDict that IS the graph's state.
#
# `add_messages` is a special reducer: instead of each node's return value
# REPLACING state["messages"], LangGraph calls add_messages(old, new) and
# APPENDS them (it also de-dupes by message id, so I can send an updated
# version of a message and it patches in place instead of duplicating).
# This is what makes message history "just work" across nodes.
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    turn_count: int  # arbitrary extra state, to show state isn't only messages


# ---------------------------------------------------------------------------
# A tiny mock model so this file runs with zero API keys.
# Replace with: from langchain_openai import ChatOpenAI; ChatOpenAI(...)
# or:            from langchain_anthropic import ChatAnthropic; ChatAnthropic(...)
# ---------------------------------------------------------------------------
class MockChatModel:
    """Fake LLM that demonstrates it can see full history + call a tool."""

    def bind_tools(self, tools):
        self._tools = {t.name: t for t in tools}
        return self

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        # if the most recent message is a tool result, answer using it
        # instead of calling a tool again
        if messages and isinstance(messages[-1], ToolMessage):
            return AIMessage(
                content=f"(mock reply) Tool said: {messages[-1].content}"
            )

        last_human = next(
            (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
        )
        text = (last_human.content if last_human else "").lower()

        # crude "tool routing" to prove tool calls happen inside the same
        # stateful graph and their results get folded back into memory
        if "weather" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_weather",
                        "args": {"city": "Lahore"},
                        "id": "call_1",
                    }
                ],
            )

        # prove it's actually using prior turns, not just the latest message
        prior_user_turns = [
            m.content for m in messages if isinstance(m, HumanMessage)
        ]
        return AIMessage(
            content=(
                f"(mock reply) {len(prior_user_turns)} message(s) from the user so far. "
                f"Most recent: '{text}'. Full thread history is visible here."
            )
        )


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's sunny and 32°C in {city} right now."


llm = MockChatModel().bind_tools([get_weather])
tools_by_name = {"get_weather": get_weather}


# ---------------------------------------------------------------------------
# 2. NODES -- STATE FLOWING ACROSS MULTIPLE NODES
# ---------------------------------------------------------------------------
# Every node receives the CURRENT state (including full message history)
# and returns a partial state update. LangGraph merges it in using the
# reducers defined on AgentState. Memory is never re-fetched from some
# external store mid-graph -- it's just... there, in `state`.

def call_model(state: AgentState) -> dict:
    """Node 1: call the LLM with the full conversation so far."""
    system = SystemMessage(
        content="You are a helpful assistant. Use prior conversation context."
    )
    response = llm.invoke([system, *state["messages"]])
    return {
        "messages": [response],
        "turn_count": state.get("turn_count", 0) + 1,
    }


def should_call_tool(state: AgentState) -> str:
    """Conditional edge: does the last AI message request a tool?"""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return END


def call_tools(state: AgentState) -> dict:
    """Node 2: execute any tool calls, append results as ToolMessages."""
    last = state["messages"][-1]
    outputs = []
    for call in last.tool_calls:
        result = tools_by_name[call["name"]].invoke(call["args"])
        outputs.append(
            ToolMessage(content=str(result), tool_call_id=call["id"])
        )
    return {"messages": outputs}


def call_model_after_tool(state: AgentState) -> dict:
    """Node 3: let the model produce a final answer using the tool result,
    still with full history in context."""
    system = SystemMessage(content="You are a helpful assistant.")
    response = llm.invoke([system, *state["messages"]])
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# 3. GRAPH WIRING -- this is where "state across multiple nodes" happens
# ---------------------------------------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", call_tools)
builder.add_node("agent_after_tool", call_model_after_tool)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_call_tool, {"tools": "tools", END: END})
builder.add_edge("tools", "agent_after_tool")
builder.add_edge("agent_after_tool", END)

# ---------------------------------------------------------------------------
# 4. PERSISTENT CONVERSATION CONTEXT + THREAD/SESSION IDS
# ---------------------------------------------------------------------------
# A "checkpointer" is what makes memory PERSIST between separate .invoke()
# calls. Without it, state only lives for a single invocation. With it,
# LangGraph saves the state keyed by `thread_id` after every step, and
# reloads it automatically the next time I invoke with that same
# thread_id -- this is the direct analog of session_id from my LangChain
# RunnableWithMessageHistory setup.
#
# MemorySaver = in-process, non-persistent-across-restarts (good for demos).
# For real persistence across restarts, swap in e.g.:
#   from langgraph.checkpoint.sqlite import SqliteSaver
#   from langgraph.checkpoint.postgres import PostgresSaver
# Same graph code, just a different checkpointer -- that's the whole point.
checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# 5. HELPERS: run a turn, support multiple sessions, reset history
# ---------------------------------------------------------------------------
def chat(user_input: str, thread_id: str) -> str:
    """Send one message in the conversation identified by thread_id.
    LangGraph automatically loads that thread's prior state, appends
    the new HumanMessage, runs the graph, and checkpoints the result."""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(content=user_input)]}, config)
    return result["messages"][-1].content


def get_history(thread_id: str) -> list[BaseMessage]:
    """Inspect the persisted state for a given session."""
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    return state.values.get("messages", []) if state.values else []


def reset_history(thread_id: str) -> None:
    """Reset a session's memory. Cleanest approach: start a new thread_id
    in your app layer. To hard-clear an EXISTING thread_id in place with
    MemorySaver, drop straight to the checkpointer storage, since
    MemorySaver has no public `.delete_thread()`:"""
    ns = checkpointer.storage.get(thread_id)
    if ns is not None:
        ns.clear()


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Session A: remembering context across turns ===")
    print("User: My name is Ali.")
    print("Bot:", chat("My name is Ali.", thread_id="session-a"))
    print("User: What's the weather like?")
    print("Bot:", chat("What's the weather like?", thread_id="session-a"))
    print("User: Nice, thanks!")
    print("Bot:", chat("Nice, thanks!", thread_id="session-a"))

    print("\n=== Session B: a totally separate conversation ===")
    print("User: Hello, this is a new session.")
    print("Bot:", chat("Hello, this is a new session.", thread_id="session-b"))

    print("\n=== Session A history is untouched by Session B ===")
    print(f"Session A turn_count in state, messages so far: {len(get_history('session-a'))}")
    print(f"Session B messages so far: {len(get_history('session-b'))}")

    print("\n=== Resetting Session A ===")
    reset_history("session-a")
    print(f"Session A messages after reset: {len(get_history('session-a'))}")
    print("User: Do you remember my name?")
    print("Bot:", chat("Do you remember my name?", thread_id="session-a"))
