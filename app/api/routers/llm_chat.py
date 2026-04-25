import logging
import secrets

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.messages import HumanMessage

from app.config.settings import AppConfig
from app.deps import get_chat_service, get_settings
from app.models.chat_models import ChatMemoryRequest, ChatMemoryResponse, ChatRequest, ChatResponse
from app.services.chat_service import ChatService
from app.services.memory_service import extract_history

logger = logging.getLogger(__name__)

router = APIRouter()
bearer_scheme = HTTPBearer()


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

def require_auth(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    settings: AppConfig = Depends(get_settings),
) -> None:
    """FastAPI dependency that validates the Bearer token against the pre-configured secret.

    Raises:
        HTTPException 401: If the token does not match ``API_SECRET_TOKEN``.
    """
    if not secrets.compare_digest(credentials.credentials, settings.api_secret_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# POST /llm-chat  — stateless LangChain agent (JWT bearer secured)
# ---------------------------------------------------------------------------

@router.post("/llm-chat", response_model=ChatResponse, summary="LLM chat via LangChain agent")
async def llm_chat(
    request: ChatRequest,
    settings: AppConfig = Depends(get_settings),
    chat_service: ChatService = Depends(get_chat_service),
    _: None = Depends(require_auth),
):
    """Send a single stateless prompt to the LangChain agent and get a response.

    Each call is independent — no conversation history is retained between
    requests. Use ``/llm-chat-memory`` if you need multi-turn conversations.

    The agent is initialised with an optional system prompt from the request,
    allowing callers to steer model behaviour per-request.

    Raises:
        HTTPException 401: If the bearer token is invalid or expired.
        HTTPException 403: If the ``ENABLE_LLM_CHAT`` feature flag is off.

    Returns:
        ChatResponse containing the model reply, model name, token usage,
        finish reason, and raw provider metadata.
    """
    if not settings.enable_llm_chat:
        raise HTTPException(status_code=403, detail="LLM Chat feature is not allowed.")

    logger.info("llm_chat: prompt='%s'", request.prompt[:80])

    agent = chat_service.get_stateless_agent(request.system_prompt)
    result = await agent.ainvoke({"messages": [HumanMessage(content=request.prompt)]})

    last_message = result["messages"][-1]
    metadata = last_message.response_metadata or {}

    logger.info("llm_chat: response length=%d chars", len(last_message.content))

    return ChatResponse(
        response=last_message.content,
        model=metadata.get("model_name", settings.llm_model),
        usage=last_message.usage_metadata,
        finish_reason=metadata.get("finish_reason"),
        raw_response=metadata,
    )


# ---------------------------------------------------------------------------
# POST /llm-chat-memory  — memory-backed LangChain agent (JWT bearer secured)
# ---------------------------------------------------------------------------

@router.post("/llm-chat-memory", response_model=ChatMemoryResponse, summary="LLM chat with conversation memory")
async def llm_chat_memory(
    request: ChatMemoryRequest,
    settings: AppConfig = Depends(get_settings),
    chat_service: ChatService = Depends(get_chat_service),
    _: None = Depends(require_auth),
):
    """Send a prompt to the LangChain agent within a persistent conversation session.

    Conversation history is scoped to a ``thread_id`` derived from the
    authenticated username and the caller-supplied ``session_id``. This means
    different users always have isolated histories, and a single user can
    maintain multiple parallel sessions by varying ``session_id``.

    If ``session_id`` is omitted in the request, it defaults to ``"default"``,
    giving each user one implicit session.

    Raises:
        HTTPException 401: If the bearer token is invalid or expired.
        HTTPException 403: If the ``ENABLE_LLM_CHAT`` feature flag is off.

    Returns:
        ChatMemoryResponse containing the model reply, model name, token usage,
        finish reason, raw provider metadata, the resolved session ID, and a
        summary of prior turns in the conversation.
    """
    if not settings.enable_llm_chat:
        raise HTTPException(status_code=403, detail="LLM Chat feature is not allowed.")

    session_id = request.session_id or "default"
    thread_id = session_id

    logger.info("llm_chat_memory: session='%s' prompt='%s'", session_id, request.prompt[:80])

    agent = chat_service.get_memory_agent(request.system_prompt)
    config = {"configurable": {"thread_id": thread_id}}
    result = await agent.ainvoke({"messages": [HumanMessage(content=request.prompt)]}, config)

    all_messages = result["messages"]
    last_message = all_messages[-1]
    metadata = last_message.response_metadata or {}

    logger.info("llm_chat_memory: session='%s' response length=%d chars", session_id, len(last_message.content))

    return ChatMemoryResponse(
        response=last_message.content,
        model=metadata.get("model_name", settings.llm_model),
        usage=last_message.usage_metadata,
        finish_reason=metadata.get("finish_reason"),
        raw_response=metadata,
        session_id=session_id,
        previous_query=extract_history(all_messages),
    )
