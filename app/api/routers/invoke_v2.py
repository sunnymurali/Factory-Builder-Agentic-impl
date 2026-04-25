import logging

from fastapi import APIRouter, Depends, HTTPException

from app.deps import get_orchestrator, get_settings
from app.schemas.sql_agent_schemas import InvokeV2Request, InvokeV2Response

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Invoke V2"])


@router.post("/invoke_v2", response_model=InvokeV2Response)
async def invoke_v2(
    request: InvokeV2Request,
    orchestrator=Depends(get_orchestrator),
    settings=Depends(get_settings),
):
    """
    Dynamic workflow invoke — runs a predefined workflow by workflow_id with the given prompt.

    The workflow shape (nodes, edges, params) is loaded from PREDEFINED_WORKFLOWS at runtime.
    No vector retrieval. Node config comes from the stored template; user prompt is injected
    into each LLM node as: "{template_prompt}\\n\\nUser question: {user_prompt}"

    workflow_id: key in PREDEFINED_WORKFLOWS (e.g. "sql")
    prompt:      the natural language question to answer
    """
    if not settings.enable_sql_agent:
        raise HTTPException(status_code=403, detail="SQL Agent feature is disabled.")

    try:
        final_state = await orchestrator.run_dynamic(request.workflow_id, request.prompt, request.system_prompt)

        return InvokeV2Response(
            workflow_id=request.workflow_id,
            result=final_state.get("result", {}),
        )

    except ValueError as e:
        # Raised when workflow_id is not registered or wf_configuration is invalid
        raise HTTPException(
            status_code=404,
            detail={"error": "workflow_not_found", "message": str(e)},
        )
    except Exception as e:
        logger.error("invoke_v2: failed workflow_id=%s: %s", request.workflow_id, e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"error": "invoke_v2_failed", "message": str(e)},
        )
