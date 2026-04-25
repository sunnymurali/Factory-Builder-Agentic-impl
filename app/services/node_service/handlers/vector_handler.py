import logging
from typing import Callable

from app.models.ingest_state import IngestState
from app.models.query_state import QueryState

logger = logging.getLogger(__name__)


def vector_ingest_node_factory(services: dict) -> Callable:
    """
    VECTOR node (ingest mode) — embeds chunks, creates collection, upserts vectors.
    """
    openai_service = services["llm_client"]
    vector_client = services["vector_client"]
    vector_size = services["vector_size"]

    async def vector_ingest_node(state: IngestState) -> dict:
        chunks = state["schema_chunks"]
        doc_id = state["doc_id"]

        logger.info("vector_ingest_node: embedding %s chunks", len(chunks))
        embeddings = await openai_service.embed_batch(chunks)

        logger.info("vector_ingest_node: creating collection '%s'", doc_id)
        await vector_client.create_collection(doc_id, vector_size)

        points = [
            {
                "id": i,
                "vector": embedding,
                "payload": {"text": chunk},
            }
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

        count = await vector_client.upsert_points(doc_id, points)
        logger.info("vector_ingest_node: upserted %s vectors into '%s'", count, doc_id)

        return {**state, "chunks_indexed": count}

    return vector_ingest_node


def vector_retrieve_node_factory(services: dict) -> Callable:
    """
    VECTOR node (retrieve mode) — embeds the prompt, searches collection,
    returns retrieved context.
    """
    openai_service = services["llm_client"]
    vector_client = services["vector_client"]

    async def vector_retrieve_node(state: QueryState) -> dict:
        prompt = state["prompt"]
        doc_id = state["doc_id"]
        top_k = state["top_k"]

        logger.info("vector_retrieve_node: embedding prompt and searching '%s'", doc_id)
        prompt_embedding = await openai_service.embed(prompt)

        results = await vector_client.search(doc_id, prompt_embedding, top_k)
        logger.info("vector_retrieve_node: raw search returned %s results", len(results))
        logger.info("vector_retrieve_node: raw results sample: %s", results[:1])

        chunks = [
            r["payload"]["text"]
            for r in results
            if r.get("payload") and r["payload"].get("text")
        ]

        context = "\n\n".join(chunks)
        logger.info("vector_retrieve_node: retrieved %s chunks", len(chunks))
        logger.info("vector_retrieve_node: context preview: %s", context[:200])

        return {**state, "retrieved_context": context}

    return vector_retrieve_node
