import logging
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.deps import get_orchestrator, get_settings, get_vector_client
from app.schemas.sql_agent_schemas import (
    DeleteResponse,
    InvokeRequest,
    QueryRequest,
    QueryResponse,
    SchemaUploadResponse,
)
from app.services.vector_client import VectorServiceUnavailableError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["SQL Agent"])


@router.post("/schema", response_model=SchemaUploadResponse)
async def upload_schema(
    schema_file: UploadFile = File(...),
    orchestrator=Depends(get_orchestrator),
    settings=Depends(get_settings),
):
    if not settings.enable_sql_agent:
        raise HTTPException(status_code=403, detail="SQL Agent feature is not allowed.")
    """
    Phase 1 — Upload and index a DDL schema file.
    Returns a doc_id to be used in subsequent query calls.
    """
    try:
        file_bytes = await schema_file.read()
        doc_id = f"sql_schema_{uuid.uuid4().hex}"

        logger.info("upload_schema: indexing schema as '%s'", doc_id)

        final_state = await orchestrator.run_sql_agent(
            "ingest",
            {
                "file_bytes": file_bytes,
                "doc_id": doc_id,
                "schema_chunks": [],
                "chunks_indexed": 0,
                "response": None,
                "error": None,
            },
        )

        chunks_indexed = final_state.get("chunks_indexed", 0)
        return SchemaUploadResponse(
            doc_id=doc_id,
            chunks_indexed=chunks_indexed,
            message=f"Schema indexed successfully with {chunks_indexed} chunks.",
        )

    except VectorServiceUnavailableError:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "vector_service_unavailable",
                "message": "Vector service is unreachable. Please ensure it is running on localhost:6333.",
            },
        )
    except Exception as e:
        logger.error(f"Schema indexing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": "indexing_failed", "message": str(e)},
        )


@router.post("/query", response_model=QueryResponse)
async def query_schema(
    request: QueryRequest,
    orchestrator=Depends(get_orchestrator),
    vector_client=Depends(get_vector_client),
    settings=Depends(get_settings),
):
    if not settings.enable_sql_agent:
        raise HTTPException(status_code=403, detail="SQL Agent feature is disabled.")
    """
    Phase 2 — Query an indexed schema with a natural language prompt.
    Returns generated SQL, explanation, and tables used.
    """
    # Graceful failure guard — check collection exists before running workflow
    try:
        collection_info = await vector_client.get_collection_info(request.doc_id)
    except VectorServiceUnavailableError:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "vector_service_unavailable",
                "message": "Vector service is unreachable. Please ensure it is running.",
            },
        )

    if collection_info is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "schema_not_found",
                "message": (
                    f"Schema '{request.doc_id}' no longer exists. "
                    "Please re-upload your schema file."
                ),
                "doc_id": request.doc_id,
            },
        )

    if collection_info.get("vectors_count", 0) == 0:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "schema_empty",
                "message": (
                    f"Schema '{request.doc_id}' contains no vectors. "
                    "Please re-upload your schema file."
                ),
                "doc_id": request.doc_id,
            },
        )

    # Run query workflow
    try:
        final_state = await orchestrator.run_sql_agent(
            "query",
            {
                "prompt": request.prompt,
                "doc_id": request.doc_id,
                "top_k": request.top_k,
                "retrieved_context": "",
                "sql_query": "",
                "explanation": "",
                "tables_used": [],
                "response": None,
                "error": None,
            },
        )

        logger.info("query_schema: final_state keys=%s", list(final_state.keys()))
        logger.info("query_schema: sql_query=%s", final_state.get('sql_query'))
        logger.info("query_schema: explanation=%s", final_state.get('explanation'))
        logger.info("query_schema: tables_used=%s", final_state.get('tables_used'))

        return QueryResponse(
            sql=final_state.get("sql_query", ""),
            explanation=final_state.get("explanation", ""),
            tables_used=final_state.get("tables_used", []),
        )

    except VectorServiceUnavailableError:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "vector_service_unavailable",
                "message": "Vector service became unreachable during query execution.",
            },
        )
    except Exception as e:
        logger.error(f"Query execution failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": "query_failed", "message": str(e)},
        )


@router.post("/invoke", response_model=QueryResponse)
async def invoke(
    request: InvokeRequest,
    orchestrator=Depends(get_orchestrator),
    settings=Depends(get_settings),
):
    if not settings.enable_sql_agent:
        raise HTTPException(status_code=403, detail="SQL Agent feature is disabled.")
    """
    Direct invoke — prompt goes straight to the LLM with no vector retrieval.
    Optionally accepts a custom system_prompt to override the default SQL expert prompt.
    """
    try:
        final_state = await orchestrator.run_sql_agent(
            "invoke",
            {
                "prompt": request.prompt,
                "doc_id": None,
                "top_k": None,
                "system_prompt": request.system_prompt,
                "retrieved_context": "",
                "sql_query": "",
                "explanation": "",
                "tables_used": [],
                "response": None,
                "error": None,
            },
        )

        return QueryResponse(
            sql=final_state.get("sql_query", ""),
            explanation=final_state.get("explanation", ""),
            tables_used=final_state.get("tables_used", []),
        )

    except Exception as e:
        logger.error(f"Invoke execution failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": "invoke_failed", "message": str(e)},
        )


@router.delete("/schema/{doc_id}", response_model=DeleteResponse)
async def delete_schema(
    doc_id: str,
    vector_client=Depends(get_vector_client),
):
    """
    Cleanup — Delete an indexed schema collection from the vector service.
    """
    try:
        deleted = await vector_client.delete_collection(doc_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "schema_not_found",
                    "message": f"Schema '{doc_id}' not found.",
                    "doc_id": doc_id,
                },
            )
        return DeleteResponse(doc_id=doc_id, message="Schema deleted successfully.")

    except VectorServiceUnavailableError:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "vector_service_unavailable",
                "message": "Vector service is unreachable.",
            },
        )
