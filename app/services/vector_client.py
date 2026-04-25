import logging
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)


class VectorServiceError(Exception):
    pass


class VectorServiceUnavailableError(VectorServiceError):
    pass


class VectorClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.timeout = httpx.Timeout(30.0)

    async def collection_exists(self, collection_name: str) -> bool:
        """Return True if the collection exists in the vector service."""
        info = await self.get_collection_info(collection_name)
        return info is not None

    async def get_collection_info(self, collection_name: str) -> Optional[Dict]:
        """Return collection metadata, or None if it does not exist."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    f"{self.base_url}/collections/{collection_name}"
                )
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.json()
        except httpx.ConnectError:
            raise VectorServiceUnavailableError(
                "Vector service is unreachable. Ensure it is running on "
                f"{self.base_url}."
            )

    async def create_collection(
        self, collection_name: str, vector_size: int
    ) -> None:
        """Create a new collection with Cosine distance."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/collections",
                    json={
                        "collection_name": collection_name,
                        "vector_size": vector_size,
                        "distance": "Cosine",
                    },
                )
                response.raise_for_status()
                logger.info(f"Collection '{collection_name}' created.")
        except httpx.ConnectError:
            raise VectorServiceUnavailableError(
                "Vector service is unreachable."
            )

    async def upsert_points(
        self, collection_name: str, points: List[Dict[str, Any]]
    ) -> int:
        """Upsert a list of vector points. Returns the count of upserted points."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/upsert",
                    json={
                        "collection_name": collection_name,
                        "points": points,
                    },
                )
                response.raise_for_status()
                return response.json().get("upserted", 0)
        except httpx.ConnectError:
            raise VectorServiceUnavailableError(
                "Vector service is unreachable."
            )

    async def search(
        self, collection_name: str, vector: List[float], limit: int
    ) -> List[Dict]:
        """Search for the top-k most similar vectors. Returns result list with payload."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/search",
                    json={
                        "collection_name": collection_name,
                        "vector": vector,
                        "limit": limit,
                        "with_payload": True,
                    },
                )
                response.raise_for_status()
                return response.json().get("results", [])
        except httpx.ConnectError:
            raise VectorServiceUnavailableError(
                "Vector service is unreachable."
            )

    async def delete_collection(self, collection_name: str) -> bool:
        """Delete a collection. Returns True on success."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.delete(
                    f"{self.base_url}/collections/{collection_name}"
                )
                return response.status_code in (200, 204)
        except httpx.ConnectError:
            raise VectorServiceUnavailableError(
                "Vector service is unreachable."
            )
