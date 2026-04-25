from typing import Any, Dict

from pydantic import BaseModel, Field


class WorkflowNode(BaseModel):
    """
    Represents a single node in a workflow configuration.
    Mirrors WorkflowNode in Agentic_Orchestrator (events.py) but
    self-contained for sql_agent — no Kafka or AO-specific fields.
    """
    id: str
    type: str
    params: Dict[str, Any] = Field(default_factory=dict)
