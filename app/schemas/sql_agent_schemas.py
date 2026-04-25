from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class SchemaUploadResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    message: str


class QueryRequest(BaseModel):
    prompt: str
    doc_id: str
    top_k: int = Field(default=5, ge=1, le=20)


class InvokeRequest(BaseModel):
    prompt: str
    system_prompt: Optional[str] = None


class QueryResponse(BaseModel):
    sql: str
    explanation: str
    tables_used: List[str]


class DeleteResponse(BaseModel):
    doc_id: str
    message: str


class ErrorDetail(BaseModel):
    error: str
    message: str
    doc_id: Optional[str] = None


class InvokeV2Request(BaseModel):
    workflow_id: str
    prompt: str
    system_prompt: Optional[str] = None


class InvokeV2Response(BaseModel):
    workflow_id: str
    result: Dict[str, Any]
