from fastapi import APIRouter, Depends, Query

from app.routers.dependencies import get_gateway
from app.schemas.gateway import UsageItem, UsagePage, UsageTotals
from app.services.gateway import Gateway

router = APIRouter(tags=["usage"])

LIMIT_NOTE = "Kept in memory. Cleared on restart."


@router.get("/usage", response_model=UsagePage)
async def usage(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    gateway: Gateway = Depends(get_gateway),
) -> UsagePage:
    log = gateway.usage_log
    return UsagePage(
        items=[UsageItem.model_validate(record) for record in log.page(page, page_size)],
        page=page,
        page_size=page_size,
        total=len(log),
        totals=UsageTotals.model_validate(log.totals),
        note=LIMIT_NOTE,
    )
