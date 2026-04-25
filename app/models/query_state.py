from typing import Dict, List, Optional, TypedDict


class QueryState(TypedDict):
    prompt: str
    doc_id: Optional[str]
    top_k: Optional[int]
    system_prompt: Optional[str]
    retrieved_context: str
    sql_query: str
    explanation: str
    tables_used: List[str]
    response: Optional[Dict]
    error: Optional[str]
