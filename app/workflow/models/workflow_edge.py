from pydantic import BaseModel


class WorkflowEdge(BaseModel):
    """
    Represents a directed edge between two nodes in a workflow.
    source and target must match node ids in wf_configuration.
    """
    source: str
    target: str
