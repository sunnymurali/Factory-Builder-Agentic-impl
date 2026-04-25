from fastapi import Request

from app.config.settings import AppConfig
from app.services.azure_openai import AzureOpenAIService
from app.services.chat_service import ChatService
from app.services.vector_client import VectorClient
from app.workflow.orchestrator import SQLAgentOrchestrator


def get_openai_service(request: Request) -> AzureOpenAIService:
    return request.app.state.openai_service


def get_vector_client(request: Request) -> VectorClient:
    return request.app.state.vector_client


def get_settings(request: Request) -> AppConfig:
    return request.app.state.settings


def get_orchestrator(request: Request) -> SQLAgentOrchestrator:
    return request.app.state.orchestrator


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service
