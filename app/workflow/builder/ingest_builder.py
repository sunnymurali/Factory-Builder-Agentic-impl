import logging
from langgraph.constants import END

from app.models.ingest_state import IngestState
from app.services.node_service.handlers.input_handler import input_node_factory
from app.services.node_service.handlers.output_handler import output_ingest_node_factory
from app.services.node_service.handlers.vector_handler import vector_ingest_node_factory
from app.workflow.builder.workflow_builder import AbstractWorkflowBuilder

logger = logging.getLogger(__name__)


class IngestWorkflowBuilder(AbstractWorkflowBuilder):
    """
    Builds the schema ingestion workflow.
    Flow: INPUT → VECTOR(ingest) → OUTPUT
    """

    state_type = IngestState

    def __init__(self, services: dict, config: dict):
        super().__init__(config)
        self.services = services

    def add_steps(self) -> None:
        logger.info("IngestWorkflowBuilder: adding nodes")
        self.graph.add_node("input_node", input_node_factory(self.services))
        self.graph.add_node("vector_node", vector_ingest_node_factory(self.services))
        self.graph.add_node("output_node", output_ingest_node_factory(self.services))

    def configure_routing(self) -> None:
        self.graph.set_entry_point("input_node")
        self.graph.add_edge("input_node", "vector_node")
        self.graph.add_edge("vector_node", "output_node")
        self.graph.add_edge("output_node", END)
