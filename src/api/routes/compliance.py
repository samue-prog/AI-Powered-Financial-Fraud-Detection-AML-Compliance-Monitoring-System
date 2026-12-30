import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from config.settings import settings
from src.ingestion.schema_validator import CustomerContext

router = APIRouter(prefix="/api/v1/compliance", tags=["Compliance & SAR"])


class ScreenCustomerRequest(BaseModel):
    customer_id: str
    full_name: str
    country: str = "US"
    account_age_days: int = 180
    avg_monthly_spend: float = 1500.0
    kyc_tier: str = "LOW"
    is_pep: bool = False


class GenerateSARRequest(BaseModel):
    analyst_id: str = "compliance.officer"
    mark_filed: bool = False


@router.post("/screen")
def screen_customer(body: ScreenCustomerRequest, request: Request) -> Dict[str, Any]:
    framl = request.app.state.framl
    ctx = CustomerContext(
        customer_id=body.customer_id,
        full_name=body.full_name,
        country=body.country,
        account_age_days=body.account_age_days,
        avg_monthly_spend=body.avg_monthly_spend,
        kyc_tier=body.kyc_tier,  # type: ignore[arg-type]
        is_pep=body.is_pep,
    )
    profile = framl.profile_store.get_or_create(ctx.customer_id, ctx)
    kyc_res = framl.kyc_assessor.assess_customer(ctx, profile=profile)
    return kyc_res.model_dump()


@router.post("/sar/{case_id}")
def generate_sar(
    case_id: str,
    body: GenerateSARRequest,
    request: Request,
) -> Dict[str, Any]:
    framl = request.app.state.framl
    case = framl.case_manager.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")

    customer = framl.fraud_pipeline.customers_map.get(case.sender_id)
    kyc_res = framl.kyc_assessor.assess_customer(customer) if customer else None
    subgraph = framl.graph_analyzer.get_entity_subgraph(case.sender_id, radius=2)

    sar = framl.sar_generator.generate_draft(
        case=case,
        customer=customer,
        kyc_assessment=kyc_res,
        graph_summary=subgraph,
        analyst_id=body.analyst_id,
        mark_filed=body.mark_filed,
    )
    markdown = framl.sar_generator.render_markdown(sar)
    return {
        "sar": sar.model_dump(),
        "markdown": markdown,
    }


@router.get("/audit")
def get_audit_logs(
    request: Request,
    entity_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> Dict[str, Any]:
    framl = request.app.state.framl
    logs = framl.audit_logger.get_logs(entity_id=entity_id, limit=limit)
    integrity_ok = framl.audit_logger.verify_chain_integrity()
    return {
        "chain_integrity_valid": integrity_ok,
        "count": len(logs),
        "logs": [entry.model_dump() for entry in logs],
    }


@router.get("/governance")
def get_governance_summary(request: Request) -> Dict[str, Any]:
    framl = request.app.state.framl
    registry = {}
    if settings.MODEL_REGISTRY_PATH.exists():
        with open(settings.MODEL_REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f)

    return {
        "feedback_stats": framl.feedback_collector.get_feedback_stats(),
        "model_registry": registry,
    }
