from fastapi import Request

from app.services.alpr_service import ALPRService


def get_service(request: Request) -> ALPRService:
    return request.app.state.alpr

