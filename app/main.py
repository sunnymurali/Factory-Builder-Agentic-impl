import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routers import sql_agent
from app.api.routers import llm_chat
from app.api.routers import invoke_v2
from app.config.settings import get_config
from app.services.azure_openai import AzureOpenAIService
from app.services.chat_service import ChatService
from app.services.vector_client import VectorClient
from app.services.node_service.handlers.input_handler import input_node_factory
from app.services.node_service.handlers.vector_handler import (
    vector_ingest_node_factory,
    vector_retrieve_node_factory,
)
from app.services.node_service.handlers.llm_handler import llm_node_factory
from app.services.node_service.handlers.output_handler import (
    output_ingest_node_factory,
    output_query_node_factory,
)
from app.workflow.builder.dynamic_workflow import DynamicWorkflowBuilder
from app.workflow.builder.ingest_builder import IngestWorkflowBuilder
from app.workflow.builder.invoke_builder import InvokeWorkflowBuilder
from app.workflow.builder.query_builder import QueryWorkflowBuilder
from app.services.node_service.handlers.dynamic_registry import DynamicNodeRegistry, NODE_HANDLER_FACTORIES
from app.workflow.orchestrator import SQLAgentOrchestrator, SQLWorkflowFactory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1/sql-agent"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting SQL Agent API")

    settings = get_config()
    openai_service = AzureOpenAIService(settings)
    vector_client = VectorClient(settings.vector_service_url)

    services = {
        "llm_client": openai_service,
        "vector_client": vector_client,
        "vector_size": settings.vector_size,
    }

    node_registry = DynamicNodeRegistry(NODE_HANDLER_FACTORIES)
    services["node_registry"] = node_registry

    factory = SQLWorkflowFactory(services)
    factory.register("ingest", IngestWorkflowBuilder)
    factory.register("query", QueryWorkflowBuilder)
    factory.register("invoke", InvokeWorkflowBuilder)
    factory.register("dynamic", DynamicWorkflowBuilder)

    orchestrator = SQLAgentOrchestrator(factory)

    chat_service = ChatService(settings, openai_service)

    app.state.settings = settings
    app.state.openai_service = openai_service
    app.state.vector_client = vector_client
    app.state.orchestrator = orchestrator
    app.state.chat_service = chat_service

    logger.info(
        "SQL Agent ready — vector_service: %s, embedding: %s, llm: %s",
        settings.vector_service_url,
        settings.embedding_model,
        settings.llm_model,
    )

    yield

    logger.info("SQL Agent API shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="SQL Agent API",
        description="Natural language to SQL via RAG over DDL schemas",
        version="1.0.0",
        lifespan=lifespan,
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request, exc):
        logger.warning("HTTP %s: %s", exc.status_code, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.detail, "status_code": exc.status_code},
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc):
        logger.error("Unhandled exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    app.include_router(sql_agent.router, prefix=API_PREFIX, tags=["SQL Agent"])
    app.include_router(llm_chat.router, prefix=API_PREFIX, tags=["LLM Chat"])
    app.include_router(invoke_v2.router, prefix=API_PREFIX, tags=["Invoke V2"])

    return app


app = create_app()
