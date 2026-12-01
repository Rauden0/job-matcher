import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, Response
from pydantic import StringConstraints

from jobmatcher.agent.tools import MAX_JOB_ID
from jobmatcher.api.deps import (
    AuthenticatorDep,
    AuthFailuresDep,
    EmbedderDep,
    SearchCacheDep,
    SessionDep,
    get_principal,
    limit_search,
    require_search_access,
)
from jobmatcher.api.errors import ERROR_RESPONSES
from jobmatcher.api.schemas import JobDetail
from jobmatcher.cv.job_search import cached_search
from jobmatcher.db import repository
from jobmatcher.db.models import Job
from jobmatcher.domain import RemotePolicy, Seniority
from jobmatcher.search.hybrid import (
    MAX_EXCLUDE_TERMS,
    ExcludeTerm,
    Mode,
    SearchFilters,
    SearchHit,
)

router = APIRouter(
    prefix="/jobs",
    tags=["jobs"],
    responses=ERROR_RESPONSES,
    dependencies=[Depends(require_search_access)],
)


@router.get("/search", response_model=list[SearchHit], dependencies=[Depends(limit_search)])
async def search(
    request: Request,
    response: Response,
    session: SessionDep,
    embedder: EmbedderDep,
    cache: SearchCacheDep,
    auth: AuthenticatorDep,
    failures: AuthFailuresDep,
    q: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2), Query(max_length=500)
    ],
    remote_policy: Annotated[list[RemotePolicy] | None, Query()] = None,
    city: Annotated[str | None, Query(max_length=100)] = None,
    max_years_required: Annotated[int | None, Query(ge=0, le=30)] = None,
    seniority: Annotated[list[Seniority] | None, Query()] = None,
    tech: Annotated[
        list[Annotated[str, StringConstraints(max_length=50)]] | None,
        Query(
            max_length=10,
            description="Skills, tools, licences or qualifications; any one must match",
        ),
    ] = None,
    exclude: Annotated[
        list[ExcludeTerm] | None,
        Query(
            max_length=MAX_EXCLUDE_TERMS,
            description="Deal-breakers: a job whose title, company or text has any of these "
            "words or phrases is left out. Whole words, any case, with or without accents",
        ),
    ] = None,
    k: Annotated[int, Query(ge=1, le=50)] = 10,
    mode: Mode = "hybrid",
    cv_id: Annotated[
        uuid.UUID | None,
        Query(description="The caller's CV: each hit then has `fit`; anyone else's CV is a 404"),
    ] = None,
) -> list[SearchHit]:
    filters = SearchFilters(
        remote_policy=remote_policy,
        city=city,
        max_years_required=max_years_required,
        seniority=seniority,
        tech=tech,
        exclude=exclude,
    )
    own_cv = None if cv_id is None else (cv_id, await get_principal(request, auth, failures))
    hits, fresh_s = await cached_search(
        session, embedder, cache, q, filters, k=k, mode=mode, own_cv=own_cv
    )
    max_age = int(fresh_s) if cache.ttl_s > 0 else None
    cache_control = _cache_control(max_age, auth.protects_search, own_cv is not None)
    if cache_control:
        response.headers["Cache-Control"] = cache_control
    return hits


def _cache_control(max_age: int | None, protected: bool, personal: bool) -> str | None:
    """Browsers may reuse a response as long as the server cache still would; one that needed
    a token or holds a CV fit is for that caller only. No `max_age`: the cache is off."""
    if max_age is not None:
        scope = "private" if protected or personal else "public"
        return f"{scope}, max-age={max_age}"
    return "private" if personal else None


@router.get("/{job_id}", response_model=JobDetail, dependencies=[Depends(limit_search)])
async def get_job(job_id: Annotated[int, Path(ge=1, le=MAX_JOB_ID)], session: SessionDep) -> Job:
    return await repository.get_job(session, job_id)
