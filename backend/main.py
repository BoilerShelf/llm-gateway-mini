import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.providers import build_chat_model
from app.routers import gateway, models, usage
from app.services.gateway import Gateway
from app.services.pricing import check_defaults, load_catalog
from app.services.usage_log import UsageLog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    catalog = load_catalog(settings.models_path)
    check_defaults(settings, catalog)

    app = FastAPI(title="llm-gateway-mini")
    app.state.gateway = Gateway(
        settings, catalog, UsageLog(settings.usage_log_size), build_chat_model
    )
    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    register_exception_handlers(app)
    for module in (gateway, models, usage):
        app.include_router(module.router, prefix="/api/v1")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
