from fastapi import APIRouter, Depends

from app.providers import is_available
from app.routers.dependencies import get_gateway
from app.schemas.gateway import ModelInfo, ModelList
from app.services.gateway import Gateway

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelList)
async def list_models(gateway: Gateway = Depends(get_gateway)) -> ModelList:
    settings = gateway.settings
    return ModelList(
        models=[
            ModelInfo(
                id=row.id,
                provider=row.provider,
                model=row.model,
                input_price_per_million=row.input_price_per_million,
                output_price_per_million=row.output_price_per_million,
                price_read_on=row.price_read_on.isoformat() if row.price_read_on else None,
                available=is_available(settings, row),
                is_default=row.id == settings.default_model,
                is_fallback=row.id == settings.fallback_model,
            )
            for row in gateway.catalog.values()
        ]
    )
