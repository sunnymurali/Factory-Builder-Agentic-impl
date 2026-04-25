import logging
from typing import Callable

import fitz  # PyMuPDF
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models.ingest_state import IngestState

logger = logging.getLogger(__name__)

CHUNK_SIZE = 2500
CHUNK_OVERLAP = 200
SEPARATORS = ["\n\n", "\n", ";", " ", ""]


def input_node_factory(_services: dict) -> Callable:
    """Factory that returns the INPUT node for the ingest workflow.

    The returned node reads raw file bytes from state, extracts text
    (PDF via pymupdf4llm page-by-page, plain text via UTF-8 decode),
    and splits the result into overlapping chunks ready for embedding.

    Args:
        _services: Shared service dependencies (unused by this node,
                   present for interface consistency with other factories).

    Returns:
        An async node function compatible with the LangGraph ingest workflow.
    """

    def _extract_text(file_bytes: bytes) -> str:
        """Extract text from raw file bytes.

        PDFs are opened with PyMuPDF and converted to markdown page-by-page
        using pymupdf4llm, preserving structure across pages. All other files
        are decoded as UTF-8.

        Args:
            file_bytes: Raw bytes of the uploaded file.

        Returns:
            Full extracted text as a single string.
        """
        if file_bytes.startswith(b"%PDF"):
            doc = fitz.Document(stream=file_bytes, filetype="pdf")
            total_pages = len(doc)
            pages = []
            for page_num in range(total_pages):
                page_text = pymupdf4llm.to_markdown(doc, pages=[page_num])
                pages.append(page_text)
                logger.debug("input_node: read page %d / %d", page_num + 1, total_pages)
            logger.info("input_node: extracted %d pages from PDF", total_pages)
            return "\n\n".join(pages)

        return file_bytes.decode("utf-8")

    def _split_text(text: str) -> list[str]:
        """Split extracted text into overlapping chunks for embedding.

        Uses recursive character splitting with SQL-aware separators so that
        DDL statements are kept together where possible.

        Args:
            text: Full document text to split.

        Returns:
            List of text chunks ready for embedding.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=SEPARATORS,
        )
        chunks = splitter.split_text(text)
        logger.info("input_node: produced %d chunks", len(chunks))
        return chunks

    async def input_node(state: IngestState) -> dict:
        logger.info("input_node: extracting text from uploaded file")
        schema_text = _extract_text(state["file_bytes"])
        chunks = _split_text(schema_text)
        return {**state, "schema_chunks": chunks}

    return input_node
