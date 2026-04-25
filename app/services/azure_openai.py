import json
import logging
from typing import List

from openai import AsyncAzureOpenAI

logger = logging.getLogger(__name__)


class AzureOpenAIService:
    def __init__(self, config):
        self.config = config
        self.client = AsyncAzureOpenAI(
            azure_endpoint=config.azure_endpoint,
            api_key=config.azure_api_key,
            api_version=config.azure_api_version,
        )
        self.embedding_model = config.embedding_model
        self.llm_model = config.llm_model

    async def embed(self, text: str) -> List[float]:
        """Embed a single text string."""
        response = await self.client.embeddings.create(
            input=text,
            model=self.embedding_model,
        )
        return response.data[0].embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of texts in a single API call.
        Results are returned in the same order as input.
        """
        response = await self.client.embeddings.create(
            input=texts,
            model=self.embedding_model,
        )
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]

    async def generate_response(self, prompt: str, system_prompt: str, temperature: float = 0, model: str | None = None) -> dict:
        """
        Generic LLM call — returns whatever JSON the LLM produces.
        The system_prompt fully controls the output shape and fields.
        """
        resolved_model = model or self.llm_model
        logger.info("generate_response: prompt=%s..., model=%s", prompt[:80], resolved_model)

        wants_json = "json" in (system_prompt or "").lower() or "json" in prompt.lower()
        request_kwargs = dict(
            model=resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        if wants_json:
            request_kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await self.client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content
            if wants_json:
                return json.loads(content)
            return {"response": content}
        except json.JSONDecodeError as e:
            logger.error("generate_response: failed to parse LLM response as JSON: %s", e)
            raise ValueError(f"LLM returned invalid JSON: {e}")
        except Exception as e:
            logger.error("generate_response: API call failed: %s", e)
            raise

    async def generate_sql(self, prompt: str, schema_context: str, system_prompt: str = None) -> dict:
        """
        Generate SQL from a natural language prompt and retrieved schema context.
        Returns a dict with keys: sql, explanation, tables_used.
        Accepts an optional system_prompt to override the default.
        """
        if system_prompt is None:
            system_prompt = (
                "You are an expert SQL developer. Given a database schema and a natural language question, "
                "generate a precise SQL query.\n\n"
                "Rules:\n"
                "- Only use tables and columns that exist in the provided schema\n"
                "- Use proper JOINs based on foreign key relationships\n"
                "- Return only valid, executable SQL\n"
                "- Do not make up table or column names\n\n"
                "Return a JSON object with exactly these fields:\n"
                '{"sql": "the complete SQL query", '
                '"explanation": "brief explanation of what the query does", '
                '"tables_used": ["table1", "table2"]}'
            )

        user_message = (
            f"Database Schema:\n{schema_context}\n\n"
            f"Question: {prompt}\n\n"
            "Generate the SQL query."
        )

        logger.info("Generating SQL for prompt: %s...", prompt[:80])     

        response = await self.client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )

        content = response.choices[0].message.content
        return json.loads(content)
