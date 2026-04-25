from abc import ABC, abstractmethod
from typing import Callable, Awaitable, Optional

from langgraph.graph import StateGraph

ValidationFn = Callable[[dict], Awaitable[dict]]


class AbstractWorkflowBuilder(ABC):
    """Base class for all workflow builders. Mirrors Agentic_Orchestrator pattern."""

    state_type = dict

    def __init__(self, config: dict):
        self.config = config
        self._graph = StateGraph(self.state_type)

    @abstractmethod
    def add_steps(self) -> None:
        """Add nodes to the graph."""

    @abstractmethod
    def configure_routing(self) -> None:
        """Set entry point, edges, and conditionals."""

    def build(self):
        self.add_steps()
        self.configure_routing()

        if self.validation_node is not None:
            self._graph.add_node("step0_validate", self.validation_node)

        return self._graph.compile()

    @property
    def graph(self) -> StateGraph:
        return self._graph

    @property
    def validation_node(self) -> Optional[ValidationFn]:
        # Override in subclass to add a pre-flight validation node
        return None
