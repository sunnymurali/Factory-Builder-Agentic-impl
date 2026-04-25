from typing import Any, Dict

# Registry of predefined workflow configurations.
# Each entry maps a workflow_id to a wf_configuration list of node dicts.
# To add a new workflow: add a new key with its node list — no code changes needed.
#
# Node structure mirrors Agentic_Orchestrator wf_configuration format:
#   { "id": str, "type": "LLM"|"OUTPUT", "params": { ... } }
#
# LLM node params:
#   prompt      — task instruction (combined with user prompt via Option B)
#   temperature — LLM temperature (0 = deterministic)
#   model       — Azure OpenAI deployment name
#
# OUTPUT node params: currently unused (formatting is fixed in dynamic_output_node_factory)

PREDEFINED_WORKFLOWS: Dict[str, Any] = {
    "document_review": {
        "wf_configuration": [
            {
                "id": "reviewer",
                "type": "LLM",
                "params": {
                    "system_prompt": (
                        "You are a senior document reviewer. "
                        "Your job is to thoroughly analyse the provided document text and identify:\n"
                        "- The main purpose and scope of the document\n"
                        "- Key findings, decisions, or obligations\n"
                        "- Risks, gaps, or areas of concern\n"
                        "- Any action items or follow-ups required\n\n"
                        "Return a JSON object with exactly these fields:\n"
                        '{"purpose": "one sentence describing the document\'s purpose", '
                        '"key_findings": ["finding1", "finding2"], '
                        '"risks": ["risk1", "risk2"], '
                        '"action_items": ["action1", "action2"], '
                        '"overall_assessment": "brief overall assessment"}'
                    ),
                    "prompt": "Review the following document and extract the key information.",
                    "temperature": 0,
                    "model": "gpt-4.1",
                },
            },
            {
                "id": "summariser",
                "type": "LLM",
                "params": {
                    "system_prompt": (
                        "You are a concise business writer. "
                        "You receive a structured document review and your job is to produce "
                        "a clear, executive-level summary suitable for a non-technical audience.\n\n"
                        "Return a JSON object with exactly these fields:\n"
                        '{"executive_summary": "2-3 sentence plain-English summary", '
                        '"headline_risks": ["top risk 1", "top risk 2"], '
                        '"recommended_next_steps": ["step1", "step2"], '
                        '"priority": "HIGH | MEDIUM | LOW"}'
                    ),
                    "prompt": "Summarise this document review into an executive briefing.",
                    "temperature": 0.1,
                    "model": "gpt-4.1",
                },
            },
            {
                "id": "output_node",
                "type": "OUTPUT",
                "params": {"output_type": "document_review_response"},
            },
        ],
        "wf_edges": [
            {"source": "reviewer",   "target": "summariser"},
            {"source": "summariser", "target": "output_node"},
        ],
    },
    "chain_llm": {
        "wf_configuration": [
            {
                "id": "llm_1",
                "type": "LLM",
                "params": {
                    "system_prompt": (
                        "You are a helpful assistant. "
                        "Your job is to understand the user's request and produce a clear, "
                        "structured analysis or draft response. "
                        "Return a JSON object with:\n"
                        '{"analysis": "your structured analysis", '
                        '"key_points": ["point1", "point2"], '
                        '"confidence": 0.0}'
                    ),
                    "prompt": "Analyse the following input and produce a structured response.",
                    "temperature": 0,
                    "model": "gpt-4.1",
                },
            },
            {
                "id": "llm_2",
                "type": "LLM",
                "params": {
                    "system_prompt": (
                        "You are a quality-review assistant. "
                        "You receive the output of a previous analysis step via the user prompt. "
                        "Your job is to refine, improve, and finalise it. "
                        "Return a JSON object with:\n"
                        '{"final_response": "the refined and finalised answer", '
                        '"improvements_made": ["improvement1", "improvement2"]}'
                    ),
                    "prompt": "Review and refine the following analysis.",
                    "temperature": 0.2,
                    "model": "gpt-4.1",
                },
            },
            {
                "id": "output_node",
                "type": "OUTPUT",
                "params": {"output_type": "chain_response"},
            },
        ],
        "wf_edges": [
            {"source": "llm_1",   "target": "llm_2"},
            {"source": "llm_2",   "target": "output_node"},
        ],
    },
    "sql": {
        "wf_configuration": [
            {
                "id": "node_1",
                "type": "LLM",
                "params": {
                    "system_prompt": (
                        "You are an expert SQL developer. "
                        "Given a natural language question, generate a precise SQL query.\n\n"
                        "Rules:\n"
                        "- Return only valid, executable SQL\n"
                        "- Do not make up table or column names\n"
                        "- Use proper JOINs where relationships are implied\n\n"
                        "Return a JSON object with exactly these fields:\n"
                        '{"sql": "the complete SQL query", '
                        '"explanation": "brief explanation of what the query does", '
                        '"tables_used": ["table1", "table2"]}'
                    ),
                    "prompt": "Generate the SQL query for the following question.",
                    "temperature": 0,
                    "model": "gpt-4.1",
                },
            },
            {
                "id": "node_2",
                "type": "OUTPUT",
                "params": {"output_type": "sql_response"},
            },
        ]
    },
}
