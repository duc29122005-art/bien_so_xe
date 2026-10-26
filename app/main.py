from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes_cameras import router as cameras_router
from app.api.routes_health import router as health_router
from app.api.routes_metrics import router as metrics_router
from app.api.routes_streams import router as streams_router
from app.api.routes_viewer import router as viewer_router
from app.core.config import Settings, load_settings
from app.core.logging import configure_logging
from app.services.alpr_service import ALPRService


def create_app(settings: Settings | None = None, start_streams: bool = True) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        service = ALPRService(settings)
        app.state.alpr = service
        if start_streams:
            service.start()
        yield
        service.stop()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    for router in (health_router, cameras_router, metrics_router, streams_router, viewer_router):
        app.include_router(router)
    return app


app = create_app()

