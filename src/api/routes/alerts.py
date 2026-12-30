from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from src.compliance.case_manager import CaseStatus
from src.continuous_learning.feedback_collector import DispositionLabel

router = APIRouter(prefix="/api/v1/alerts", tags=["Alerts & Cases"])


class DispositionRequest(BaseModel):
    status: CaseStatus
    analyst_id: str = "analyst.default"
    notes: str = ""


@router.get("")
def list_alerts(
    request: Request,
    status: Optional[str] = Query(default=None),
    priority: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> List[Dict[str, Any]]:
    framl = request.app.state.framl
    cases = framl.case_manager.list_cases(status=status, priority=priority, limit=limit)
    return [c.model_dump() for c in cases]


@router.get("/{case_id}")
def get_alert_case(case_id: str, request: Request) -> Dict[str, Any]:
    framl = request.app.state.framl
    case = framl.case_manager.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")
    return case.model_dump()


@router.post("/{case_id}/feedback")
def submit_disposition_feedback(
    case_id: str,
    body: DispositionRequest,
    request: Request,
) -> Dict[str, Any]:
    framl = request.app.state.framl
    try:
        updated_case = framl.case_manager.update_disposition(
            case_id=case_id,
            new_status=body.status,
            analyst_id=body.analyst_id,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    feedback_record = None
    feedback_labels = {"CONFIRMED_FRAUD", "CONFIRMED_AML", "FALSE_POSITIVE", "SAR_FILED"}
    if body.status in feedback_labels:
        disp: DispositionLabel = body.status  # type: ignore[assignment]
        feedback_record = framl.feedback_collector.collect_from_case(
            case=updated_case,
            disposition=disp,
            analyst_id=body.analyst_id,
            notes=body.notes,
        ).model_dump()

    return {
        "case": updated_case.model_dump(),
        "feedback_recorded": feedback_record,
    }
