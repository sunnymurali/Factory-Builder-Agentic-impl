import logging
from typing import Any

from langchain.agents import AgentState
from langchain.agents.middleware import before_model
from langchain_core.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.models.chat_models import ConversationTurn

logger = logging.getLogger(__name__)

# Shared checkpointer — one instance for the server process lifetime
memory_saver = InMemorySaver()

MAX_MESSAGES = 20


@before_model
def trim_old_messages(state: AgentState, runtime) -> dict[str, Any] | None:
    """LangGraph pre-model hook that caps conversation history at MAX_MESSAGES.

    Runs automatically before every model call within a thread. When the thread's
    message count exceeds ``MAX_MESSAGES``, the oldest messages are evicted by
    emitting ``RemoveMessage`` instructions — LangGraph applies these to the
    checkpointed state so they are permanently gone from the thread, keeping
    memory usage bounded across long-running sessions.

    If the message count is within the limit the hook returns ``None``, which
    tells LangGraph to leave the state unchanged.

    Args:
        state: Current agent state containing the full message list for the thread.
        runtime: LangGraph runtime context (injected by the framework).

    Returns:
        A state patch with ``RemoveMessage`` entries for the excess messages,
        or ``None`` if no trimming is needed.
    """
    messages = state["messages"]
    if len(messages) <= MAX_MESSAGES:
        return None
    to_remove = messages[:-MAX_MESSAGES]
    logger.debug("trim_old_messages: removing %d old messages from thread", len(to_remove))
    return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}


def extract_history(messages: list) -> list[ConversationTurn]:
    """Build a structured conversation history from a LangGraph message list.

    Scans the message list for consecutive human→AI pairs and converts them
    into ``ConversationTurn`` objects. The current exchange (the last human
    prompt and its AI reply) is excluded — callers receive only the prior
    context, which is useful for surfacing history to the API consumer without
    duplicating the response they just received.

    Non-consecutive or unpaired messages (e.g. tool calls, system messages
    appearing between human/AI turns) are skipped rather than raising an error,
    so the function is safe to call on any message list shape LangGraph may
    produce.

    Args:
        messages: Full message list from the agent state, ordered oldest-first.

    Returns:
        Ordered list of ``ConversationTurn`` (question/answer pairs) from prior
        turns, oldest first. Returns an empty list if there is no prior history.
    """
    pairs: list[ConversationTurn] = []
    history = messages[:-2]  # exclude current human prompt + AI reply
    i = 0
    while i < len(history) - 1:
        msg = history[i]
        next_msg = history[i + 1]
        if msg.type == "human" and next_msg.type == "ai":
            pairs.append(ConversationTurn(question=msg.content, answer=next_msg.content))
            i += 2
        else:
            i += 1
    return pairs
