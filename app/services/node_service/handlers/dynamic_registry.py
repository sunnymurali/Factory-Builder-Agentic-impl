"""
Dynamic node registry for config-driven workflows.

Adapter functions bridge the (services, node, metadata) registry signature
to the existing handler factories. All node logic lives in the handler files.
"""
from typing import Any, Callable, Dict

from app.services.node_service.handlers.input_handler import input_node_factory
from app.services.node_service.handlers.llm_handler import dynamic_llm_node_factory
from app.services.node_service.handlers.output_handler import output_query_node_factory


def dynamic_input_node_factory(services: dict, _node, _metadata: dict) -> Callable:
    """Adapter — delegates to input_node_factory in input_handler.py."""
    return input_node_factory(services)


def dynamic_output_node_factory(services: dict, _node, _metadata: dict) -> Callable:
    """Adapter — delegates to output_query_node_factory in output_handler.py."""
    return output_query_node_factory(services)


NODE_HANDLER_FACTORIES: Dict[str, Any] = {
    "INPUT": dynamic_input_node_factory,
    "LLM": dynamic_llm_node_factory,
    "OUTPUT": dynamic_output_node_factory,
}


class DynamicNodeRegistry:
    """
    Maps node type strings to dynamic factory functions.
    Mirrors NodeRegistry in Agentic_Orchestrator but self-contained for sql_agent.

    To add a new node type: register its factory in NODE_HANDLER_FACTORIES
    and pass an updated dict when constructing this registry.
    """

    def __init__(self, factories: Dict[str, Any]):
        """Initialise the registry with a mapping of node type -> factory function."""
        self._factories = {k.upper(): v for k, v in factories.items()}

    def build(self, services: dict, node, metadata: dict = None) -> Callable:
        """Instantiate and return the handler callable for the given node."""
        node_type = (node.type or "").upper()
        if not node_type:
            raise ValueError("Node type is missing")
        factory = self._factories.get(node_type)
        if not factory:
            raise ValueError(
                f"Unsupported node type: '{node_type}'. "
                f"Registered types: {list(self._factories)}"
            )
        return factory(services, node, metadata or {})

