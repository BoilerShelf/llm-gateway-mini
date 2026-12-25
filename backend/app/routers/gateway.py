from fastapi import APIRouter, Depends
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.routers.dependencies import get_gateway
from app.schemas.gateway import ChatRequest, ChatResponse, Usage
from app.services.gateway import Gateway

router = APIRouter(prefix="/gateway", tags=["gateway"])

MESSAGE_TYPES = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, gateway: Gateway = Depends(get_gateway)) -> ChatResponse:
    messages = [MESSAGE_TYPES[m.role](content=m.content) for m in body.messages]
    result = await gateway.chat(body.model, messages)
    record = result.record
    return ChatResponse(
        request_id=record.request_id,
        content=result.content,
        model=record.requested_model,
        served_model=record.served_model,
        provider=record.provider,
        attempts=record.attempts,
        used_fallback=record.used_fallback,
        usage=Usage(
            status=record.usage_status,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            cost_usd=record.cost_usd,
        ),
    )
