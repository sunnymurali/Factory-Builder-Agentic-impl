from typing import List, Optional
from pydantic import BaseModel


class ChatRequest(BaseModel):
    prompt: str
    system_prompt: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    model: str
    usage: Optional[dict] = None
    finish_reason: Optional[str] = None
    raw_response: Optional[dict] = None


class ChatMemoryRequest(BaseModel):
    prompt: str
    system_prompt: Optional[str] = None
    session_id: Optional[str] = "default"


class ConversationTurn(BaseModel):
    question: str
    answer: str


class ChatMemoryResponse(ChatResponse):
    session_id: str
    previous_query: List[ConversationTurn] = []
