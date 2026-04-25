import logging

from langgraph.constants import END

from app.models.dynamic_state import DynamicState
from app.workflow.builder.workflow_builder import AbstractWorkflowBuilder
from app.workflow.models.workflow_edge import WorkflowEdge
from app.workflow.models.workflow_node import WorkflowNode

logger = logging.getLogger(__name__)


class DynamicWorkflowBuilder(AbstractWorkflowBuilder):
    """
    Builds a LangGraph workflow dynamically from wf_configuration at runtime.
    Mirrors DynamicWorkflowBuilder in Agentic_Orchestrator but self-contained
    for sql_agent — no WebFS, no space_code, no Kafka dependencies.

    Flow is determined entirely by the wf_configuration list in config:
      e.g. LLM → OUTPUT  or  LLM → LLM → OUTPUT
    """

    state_type = DynamicState

    def __init__(self, services: dict, config: dict):
        super().__init__(config)
        self.services = services

    def add_steps(self) -> None:
        for node in self._get_nodes():
            logger.info("DynamicWorkflowBuilder: adding node id=%s type=%s", node.id, node.type)
            handler = self.services["node_registry"].build(self.services, node)
            self.graph.add_node(node.id, handler)

    def configure_routing(self) -> None:
        node_ids = [n.id for n in self._get_nodes()]
        edges = self._get_edges()

        self.graph.set_entry_point(node_ids[0])

        if edges:
            for edge in edges:
                self.graph.add_edge(edge.source, edge.target)
            # any node with no outgoing edge connects to END
            sources = {e.source for e in edges}
            targets = {e.target for e in edges}
            for nid in node_ids:
                if nid not in sources:
                    self.graph.add_edge(nid, END)
        else:
            # fallback: linear chain (backward compatible)
            for i in range(len(node_ids) - 1):
                self.graph.add_edge(node_ids[i], node_ids[i + 1])
            self.graph.add_edge(node_ids[-1], END)

    def _get_nodes(self):
        """Parse wf_configuration into WorkflowNode objects."""
        raw = self.config.get("wf_configuration") or []
        if not raw:
            raise ValueError("wf_configuration is empty — cannot build workflow")

        nodes = []
        for item in raw:
            node = WorkflowNode.model_validate(item) if isinstance(item, dict) else item
            if not node.id or not node.type:
                raise ValueError(f"Invalid node — missing id or type: {item}")
            nodes.append(node)

        return nodes

    def _get_edges(self):
        """Parse wf_edges into WorkflowEdge objects. Returns empty list if not provided."""
        raw = self.config.get("wf_edges") or []
        return [
            WorkflowEdge.model_validate(e) if isinstance(e, dict) else e
            for e in raw
        ]
