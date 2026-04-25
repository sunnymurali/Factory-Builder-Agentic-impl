from typing import Dict, List, Optional, TypedDict


class IngestState(TypedDict):   
    """
    State for the ingest workflow.
    """
    file_bytes: bytes
    doc_id: str
    schema_chunks: List[str]
    chunks_indexed: int
    response: Optional[Dict]
    error: Optional[str]
