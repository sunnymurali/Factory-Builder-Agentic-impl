import logging

from langchain.agents import create_agent
from langchain_openai import AzureChatOpenAI

from app.config.settings import AppConfig
from app.services.azure_openai import AzureOpenAIService
from app.services.memory_service import memory_saver, trim_old_messages

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


class ChatService:
    """Holds pre-built LangChain agents for stateless and memory-backed chat.

    Agents are created once at startup and reused across requests.
    A custom system_prompt triggers a one-off agent build for that request only.
    """

    def __init__(self, settings: AppConfig, openai_service: AzureOpenAIService) -> None:
        """Initialise the service and eagerly build both default agents.

        Building agents at startup rather than per-request avoids repeated
        model/graph compilation overhead on the hot path. Requests that supply
        a custom system prompt will still trigger a one-off build, but the
        common case (default prompt) is always served from the cached instances.

        Args:
            settings: Application config supplying Azure endpoint, API key,
                      model deployment name, and other runtime settings.
            openai_service: Pre-configured Azure OpenAI client (currently held
                            for future tool-use extensions; not used directly
                            by the agent builder).
        """
        self._settings = settings
        self._openai_service = openai_service
        self._llm = self._build_llm(settings)
        self._stateless_agent = self._build_agent(with_memory=False)
        self._memory_agent = self._build_agent(with_memory=True)
        logger.info("ChatService initialised — model: %s", settings.llm_model)

    # ------------------------------------------------------------------
    # Public agent accessors
    # ------------------------------------------------------------------

    def get_stateless_agent(self, system_prompt: str | None = None):
        """Return a stateless LangChain agent for single-turn chat.

        The pre-built default agent is reused across requests for efficiency.
        Passing a non-default ``system_prompt`` causes a one-off agent to be
        compiled for that request — useful for per-request persona or instruction
        overrides without polluting the shared instance.

        No conversation history is persisted; each invocation is fully isolated.

        Args:
            system_prompt: Optional instruction string to set the agent's
                           behaviour. Defaults to the standard assistant prompt
                           when ``None`` or equal to the default.

        Returns:
            A compiled LangChain agent ready to ``ainvoke``.
        """
        if system_prompt and system_prompt != _DEFAULT_SYSTEM_PROMPT:
            logger.debug("ChatService: building one-off stateless agent for custom system_prompt")
            return self._build_agent(with_memory=False, system_prompt=system_prompt)
        return self._stateless_agent

    def get_memory_agent(self, system_prompt: str | None = None):
        """Return a memory-backed LangChain agent for multi-turn chat.

        The pre-built default agent is reused across requests. It is backed by
        the shared ``InMemorySaver`` checkpointer, so conversation history is
        keyed by the ``thread_id`` passed in the invocation config — different
        threads are fully isolated from each other.

        Passing a non-default ``system_prompt`` causes a one-off agent to be
        compiled for that request. The one-off agent shares the same
        checkpointer, so history accumulated under a given thread_id is still
        accessible regardless of which agent instance handles the request.

        Args:
            system_prompt: Optional instruction string to set the agent's
                           behaviour. Defaults to the standard assistant prompt
                           when ``None`` or equal to the default.

        Returns:
            A compiled LangChain agent with memory support, ready to ``ainvoke``
            with a ``{"configurable": {"thread_id": ...}}`` config dict.
        """
        if system_prompt and system_prompt != _DEFAULT_SYSTEM_PROMPT:
            logger.debug("ChatService: building one-off memory agent for custom system_prompt")
            return self._build_agent(with_memory=True, system_prompt=system_prompt)
        return self._memory_agent

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_llm(self, settings: AppConfig) -> AzureChatOpenAI:
        """Construct the Azure OpenAI chat model from application settings.

        ``temperature`` is set to ``0`` for deterministic outputs on standard
        models. It is omitted entirely for o-series reasoning models, which do
        not accept that parameter.

        Args:
            settings: Application config containing Azure credentials and the
                      model deployment name.

        Returns:
            A configured ``AzureChatOpenAI`` instance.
        """
        is_o_series = settings.llm_model.startswith("o")
        return AzureChatOpenAI(
            azure_endpoint=settings.azure_endpoint,
            api_key=settings.azure_api_key,
            api_version=settings.azure_api_version,
            azure_deployment=settings.llm_model,
            **({} if is_o_series else {"temperature": 0}),
        )

    def _build_agent(self, with_memory: bool, system_prompt: str = _DEFAULT_SYSTEM_PROMPT):
        """Compile and return a LangChain agent graph.

        When ``with_memory=True``, the shared ``InMemorySaver`` checkpointer
        and the ``trim_old_messages`` middleware are attached. The middleware
        keeps each thread's history within ``MAX_MESSAGES`` by evicting the
        oldest messages before every model call.

        Args:
            with_memory: If ``True``, attach the checkpointer and trimming
                         middleware for persistent multi-turn sessions.
            system_prompt: Instruction string injected as the agent's system
                           message. Defaults to the standard assistant prompt.

        Returns:
            A compiled LangChain agent graph.
        """
        kwargs = dict(
            model=self._llm,
            tools=[],
            system_prompt=system_prompt,
        )
        if with_memory:
            kwargs["checkpointer"] = memory_saver
            kwargs["middleware"] = [trim_old_messages]
        return create_agent(**kwargs)
