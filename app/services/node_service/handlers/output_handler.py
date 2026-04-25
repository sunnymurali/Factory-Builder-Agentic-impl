import logging
from typing import Callable

from app.models.ingest_state import IngestState
from app.models.dynamic_state import DynamicState

logger = logging.getLogger(__name__)


def output_ingest_node_factory(services: dict) -> Callable:
    """
    OUTPUT node for ingest workflow — formats the final doc_id response.
    """

    async def output_ingest_node(state: IngestState) -> dict:
        logger.info("output_ingest_node: formatting ingest response")

        return {
            **state,
            "response": {
                "doc_id": state.get("doc_id", ""),
                "chunks_indexed": state.get("chunks_indexed", 0),
                "message": (
                    f"Schema indexed successfully with "
                    f"{state.get('chunks_indexed', 0)} chunks."
                ),
            },
        }

    return output_ingest_node


def output_query_node_factory(services: dict) -> Callable:
    """
    OUTPUT node for query workflow — formats the final SQL response.
    """

    async def output_query_node(state: DynamicState) -> dict:
        logger.info("output_query_node: formatting query response")


        return {
            **state,
            "result": state.get("result", {}),
        }

    return output_query_node
