from fastapi import Request

from app.services.gateway import Gateway


def get_gateway(request: Request) -> Gateway:
    return request.app.state.gateway
