import logging
from typing import Type

from app.workflow.builder.workflow_builder import AbstractWorkflowBuilder

logger = logging.getLogger(__name__)


class SQLWorkflowFactory:
    """
    Registry mapping workflow names to builder classes.
    Mirrors WorkflowFactory in Agentic_Orchestrator.
    """

    def __init__(self, services: dict):
        self.services = services
        self._registry: dict[str, Type[AbstractWorkflowBuilder]] = {}

    def register(self, name: str, builder_cls: Type[AbstractWorkflowBuilder]) -> None:
        """
        Register a workflow builder class with a given name.
        
        Args:
            name: The name to register the workflow under
            builder_cls: The workflow builder class to register
            
        Returns:
            None
        """
        logger.info("SQLWorkflowFactory: registering workflow '%s'", name)
        self._registry[name] = builder_cls

    def create(self, name: str, config: dict = None):
        """Returns a builder instance — mirrors WorkflowFactory.create() in AO."""
        builder_cls = self._registry.get(name)
        if not builder_cls:
            raise ValueError(f"No workflow registered for '{name}'")
        return builder_cls(self.services, config or {})


class SQLAgentOrchestrator:
    """
    Orchestrates workflow execution via the factory.
    Mirrors WorkflowOrchestrator in Agentic_Orchestrator.
    """

    def __init__(self, factory: SQLWorkflowFactory):
        self.factory = factory

    async def run_sql_agent(self, workflow_name: str, initial_state: dict) -> dict:
        """
        Execute a SQL agent workflow using the registered workflow builder.
        
        Args:
            workflow_name: Name of the workflow to execute
            initial_state: Initial state dictionary containing workflow input data
            
        Returns:
            dict: Final state after workflow execution containing results
            
        Raises:
            ValueError: If the workflow_name is not registered in the factory
        """
        logger.info("SQLAgentOrchestrator: running sql agent workflow '%s'", workflow_name)

        builder = self.factory.create(workflow_name)
        workflow = builder.build()

        logger.info("SQLAgentOrchestrator: initial_state keys=%s", list(initial_state.keys()))
        logger.info("SQLAgentOrchestrator: initial_state=%s", initial_state)


        final_state = await workflow.ainvoke(initial_state)

        logger.info("SQLAgentOrchestrator: final_state keys=%s", list(final_state.keys()))
        logger.info("SQLAgentOrchestrator: final_state=%s", final_state)
        logger.info("SQLAgentOrchestrator: workflow '%s' complete", workflow_name)
        return final_state

    async def on_state(self, state):
        pass

    async def run_dynamic(self, workflow_id: str, prompt: str, system_prompt: str = None) -> dict:
        """
        Execute a predefined dynamic workflow by workflow_id.
        Loads the wf_configuration from PREDEFINED_WORKFLOWS, builds the graph
        at runtime via DynamicWorkflowBuilder, then invokes it with the user prompt.

        Mirrors run_from_event() in Agentic_Orchestrator WorkflowOrchestrator but
        driven by stored templates rather than Kafka events.

        Args:
            workflow_id: Key in PREDEFINED_WORKFLOWS (e.g. "sql")
            prompt:      Natural language question from the user

        Raises:
            ValueError: If workflow_id is not found in PREDEFINED_WORKFLOWS
        """
        from app.workflow.templates.predefined_workflows import PREDEFINED_WORKFLOWS

        template = PREDEFINED_WORKFLOWS.get(workflow_id)
        if not template:
            raise ValueError(
                f"No predefined workflow registered for '{workflow_id}'. "
                f"Available: {list(PREDEFINED_WORKFLOWS)}"
            )

        logger.info("SQLAgentOrchestrator: running dynamic workflow '%s'", workflow_id)

        from app.workflow.models.workflow_node import WorkflowNode
        raw_nodes = template.get("wf_configuration") or []
        parsed_nodes = [
            WorkflowNode.model_validate(n) if isinstance(n, dict) else n
            for n in raw_nodes
        ]
        config = {**template, "workflow_id": workflow_id, "wf_configuration": parsed_nodes}
        builder = self.factory.create("dynamic", config)
        workflow = builder.build()

        initial_state = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "retrieved_context": "",
            "sql_query": "",
            "explanation": "",
            "tables_used": [],
            "result": None,
            "response": None,
            "error": None,
        }

        logger.info("SQLAgentOrchestrator: dynamic initial_state keys=%s", list(initial_state.keys()))

        final_state = await workflow.ainvoke(initial_state)

        logger.info("SQLAgentOrchestrator: dynamic workflow '%s' complete", workflow_id)
        return final_state
