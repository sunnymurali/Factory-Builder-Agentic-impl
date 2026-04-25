from typing import Any, Dict, List, Optional, TypedDict


class DynamicState(TypedDict, total=False):
    """
    Flexible state for dynamic, config-driven workflows.
    All fields are optional (total=False) so any node combination works
    without requiring every field to be present upfront.

    Mirrors Agentic_Orchestrator GraphState but scoped to sql_agent's domain.
    """

    # Input — set at workflow start
    prompt: str
    system_prompt: Optional[str]
    retrieved_context: str

    # LLM output — populated by dynamic_llm_node
    sql_query: str
    explanation: str
    tables_used: List[str]

    # Generic result — populated by dynamic_llm_node, passed through by output node
    result: Optional[Dict[str, Any]]

    # Final formatted response — populated by dynamic_output_node
    response: Optional[Dict[str, Any]]

    # Workflow tracking
    node_id: str
    status: str
    error: Optional[str]
