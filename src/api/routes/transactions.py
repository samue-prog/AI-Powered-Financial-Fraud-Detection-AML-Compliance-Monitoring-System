from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, Request

router = APIRouter(prefix="/api/v1/transactions", tags=["Transactions"])


@router.post("/score")
def score_transaction(payload: Dict[str, Any], request: Request) -> Dict[str, Any]:
    framl = request.app.state.framl
    try:
        return framl.score_transaction(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/stats")
def get_monitoring_stats(request: Request) -> Dict[str, Any]:
    framl = request.app.state.framl
    return framl.get_stats()


@router.get("/network/{entity_id}")
def get_entity_network(
    entity_id: str,
    request: Request,
    radius: int = Query(default=2, ge=1, le=4),
) -> Dict[str, Any]:
    framl = request.app.state.framl
    subgraph = framl.graph_analyzer.get_entity_subgraph(entity_id=entity_id, radius=radius)
    return {
        "entity_id": entity_id,
        "radius": radius,
        **subgraph,
    }
