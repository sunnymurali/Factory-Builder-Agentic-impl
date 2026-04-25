import logging
from typing import Callable

from app.models.query_state import QueryState

logger = logging.getLogger(__name__)


def dynamic_llm_node_factory(services: dict, node, _metadata: dict) -> Callable:
    """
    LLM node for dynamic (config-driven) workflows.

    node.params["system_prompt"] — defines the output fields (drives response shape)
    node.params["prompt"]        — task instruction combined with user question
    state["prompt"]              — user's question at request time

    The system_prompt fully controls what JSON fields the LLM returns.
    The entire LLM result is written to state["result"] — no hardcoded field names.
    """
    openai_service = services["llm_client"]
    params = node.params or {}
    template_prompt = params.get("prompt", "")
    node_system_prompt = params.get("system_prompt", "")
    temperature = params.get("temperature", 0)
    model = params.get("model")

    async def llm_node(state: dict) -> dict:
        logger.info("dynamic_llm_node: executing node_id=%s", node.id)

        user_prompt = state.get("prompt", "")
        previous_result = state.get("result")

        if previous_result and template_prompt:
            import json as _json
            prev_str = _json.dumps(previous_result, indent=2) if isinstance(previous_result, dict) else str(previous_result)
            combined_prompt = f"{template_prompt}\n\nPrevious step output:\n{prev_str}\n\nOriginal user input: {user_prompt}"
        elif template_prompt:
            combined_prompt = f"{template_prompt}\n\nUser question: {user_prompt}"
        else:
            combined_prompt = user_prompt

        # User-supplied system_prompt overrides the node template's system_prompt
        system_prompt = state.get("system_prompt") or node_system_prompt

        logger.info("dynamic_llm_node: combined_prompt length=%d chars", len(combined_prompt))

        result = await openai_service.generate_response(
            prompt=combined_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            model=model,
        )

        logger.info("dynamic_llm_node: node_id=%s complete, result keys=%s", node.id, list(result.keys()))

        return {
            **state,
            "node_id": node.id,
            "status": "llm_complete",
            "result": result,
        }

    return llm_node


def llm_node_factory(services: dict) -> Callable:
    """
    LLM node — takes prompt + retrieved schema context from state,
    calls generate_sql(), returns sql_query, explanation, tables_used.
    Uses existing generate_sql() method on AzureOpenAIService.
    """
    openai_service = services["llm_client"]

    async def llm_node(state: QueryState) -> dict:
        logger.info("llm_node: generating SQL from prompt and retrieved context")

        logger.info("llm_node: prompt='%s'", state["prompt"])
        logger.info("llm_node: context length=%s chars", len(state["retrieved_context"]))

        result = await openai_service.generate_sql(
            prompt=state["prompt"],
            schema_context=state["retrieved_context"],
            system_prompt=state.get("system_prompt"),
        )

        logger.info("llm_node: SQL generation complete, result=%s", result)

        return {
            **state,
            "sql_query": result.get("sql", ""),
            "explanation": result.get("explanation", ""),
            "tables_used": result.get("tables_used", []),
        }

    return llm_node
