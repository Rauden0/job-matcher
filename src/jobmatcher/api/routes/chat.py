import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from jobmatcher.agent.answers import Turn
from jobmatcher.agent.loop import AgentEvent
from jobmatcher.agent.session import chat_events, start_turn
from jobmatcher.api.deps import (
    ChatGuardsDep,
    ClientKeyDep,
    CvExtractorDep,
    EmbedderDep,
    EndpointSessionDep,
    PrincipalDep,
    SessionDep,
    limit,
    limit_chat_address,
    reject_cross_site,
    require_captcha,
)
from jobmatcher.api.errors import ERROR_RESPONSES
from jobmatcher.api.schemas import CvExpiresAt, CvOut
from jobmatcher.config import get_settings
from jobmatcher.cv.profile import CvProfile, ProfileEdits
from jobmatcher.cv.service import create_cv, delete_cv, list_cvs, turn_profile
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.errors import LLMUnavailable
from jobmatcher.llm import LLMClient, get_llm
from jobmatcher.observability import UsageMeter
from jobmatcher.search.embeddings import Embedder

router = APIRouter(
    tags=["chat"], responses=ERROR_RESPONSES, dependencies=[Depends(reject_cross_site)]
)


class CvIn(BaseModel):
    text: str = Field(min_length=50, max_length=50_000)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    cv_id: uuid.UUID | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)
    profile: ProfileEdits = Field(default_factory=ProfileEdits)

    @model_validator(mode="after")
    def _history_fits(self) -> "ChatIn":
        # The history is re-sent on every LLM round of a turn, so its size multiplies the token
        # cost.
        limit = get_settings().chat_history_chars
        if sum(len(turn.content) for turn in self.history) > limit:
            raise ValueError(f"history exceeds {limit} characters in total")
        return self


@router.post(
    "/cv",
    response_model=CvOut,
    status_code=201,
    dependencies=[Depends(limit("cv_upload")), Depends(require_captcha)],
)
async def upload_cv(
    body: CvIn,
    session: SessionDep,
    principal: PrincipalDep,
    extractor: CvExtractorDep,
) -> CvOut:
    cv = await create_cv(session, body.text, principal, extractor)
    return CvOut(cv_id=cv.cv_id, profile=cv.profile, expires_at=cv.expires_at)


class CvListed(BaseModel):
    cv_id: uuid.UUID
    created_at: datetime
    expires_at: CvExpiresAt
    profile: CvProfile


@router.get("/cv", response_model=list[CvListed])
async def my_cvs(session: SessionDep, principal: PrincipalDep) -> list[CvListed]:
    return [
        CvListed(
            cv_id=cv.id,
            created_at=cv.created_at,
            expires_at=expires_at,
            profile=CvProfile.model_validate(cv.profile),
        )
        for cv, expires_at in await list_cvs(session, principal)
    ]


@router.delete("/cv/{cv_id}", status_code=204, dependencies=[Depends(limit("cv_delete"))])
async def remove_cv(cv_id: uuid.UUID, session: SessionDep, principal: PrincipalDep) -> None:
    await delete_cv(session, cv_id, principal)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def model_of(llm: LLMClient, embedder: Embedder) -> str:
    """The client, model, effort and embedding model: each changes the answers."""
    effort = getattr(llm, "effort", None) or getattr(llm, "reasoning_effort", None) or ""
    return f"{type(llm).__name__}:{llm.model}:{effort}:{embedder.model_name}"


@router.post("/chat", response_class=StreamingResponse, dependencies=[Depends(limit_chat_address)])
async def chat(
    body: ChatIn,
    session: EndpointSessionDep,
    embedder: EmbedderDep,
    guards: ChatGuardsDep,
    principal: PrincipalDep,
    client_id: ClientKeyDep,
) -> StreamingResponse:
    meter = UsageMeter()
    llm = get_llm("chat", client_id=client_id, meter=meter)
    if llm is None:
        raise LLMUnavailable("no API key configured for the chat model")
    profile = await turn_profile(session, body.cv_id, principal, body.profile)
    history = [turn.model_dump() for turn in body.history]
    model = model_of(llm, embedder)
    turn = Turn(body.message, body.cv_id, principal, profile.cv, history, model, profile.edits)

    def run() -> AsyncGenerator[AgentEvent]:
        return chat_events(
            llm,
            meter,
            get_sessionmaker(),
            embedder,
            body.cv_id,
            body.message,
            history,
            profile.cv,
            profile.edits,
        )

    events = await start_turn(guards, client_id, turn, run)

    async def stream() -> AsyncIterator[str]:
        async for event in events:
            yield _sse(event.type, event.data)

    return StreamingResponse(stream(), media_type="text/event-stream")
