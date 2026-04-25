import logging
from langgraph.constants import END

from app.models.query_state import QueryState
from app.services.node_service.handlers.llm_handler import llm_node_factory
from app.services.node_service.handlers.output_handler import output_query_node_factory
from app.workflow.builder.workflow_builder import AbstractWorkflowBuilder

logger = logging.getLogger(__name__)


class InvokeWorkflowBuilder(AbstractWorkflowBuilder):
    """
    Builds the direct invoke workflow — no vector retrieval.
    Flow: LLM → OUTPUT
    """

    state_type = QueryState

    def __init__(self, services: dict, config: dict):
        super().__init__(config)
        self.services = services

    def add_steps(self) -> None:
        logger.info("InvokeWorkflowBuilder: adding nodes")
        self.graph.add_node("llm_node", llm_node_factory(self.services))
        self.graph.add_node("output_node", output_query_node_factory(self.services))

    def configure_routing(self) -> None:
        self.graph.set_entry_point("llm_node")
        self.graph.add_edge("llm_node", "output_node")
        self.graph.add_edge("output_node", END)
