from typing import Literal

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from jobmatcher import metrics
from jobmatcher.api.auth import Authenticator, SessionAuth
from jobmatcher.api.deps import (
    AuthenticatorDep,
    LoginDep,
    OptionalPrincipalDep,
    RequestLimiterDep,
    SessionDep,
    client_address,
    reject_cross_site,
    reject_forged_logout,
)
from jobmatcher.api.errors import ERROR_RESPONSES
from jobmatcher.api.login import Login, current_user, delete_account, user_id_of
from jobmatcher.api.login import logout as end_sessions
from jobmatcher.config import get_settings
from jobmatcher.errors import LoginFailed, RateLimited

router = APIRouter(prefix="/auth", tags=["auth"], responses=ERROR_RESPONSES)


class ProviderOut(BaseModel):
    id: str
    name: str


class CaptchaOut(BaseModel):
    # The widget CV uploads need a token from; empty when they need none.
    turnstile_site_key: str


class AnonymousOut(BaseModel):
    authenticated: Literal[False] = False


class UserOut(BaseModel):
    authenticated: Literal[True] = True
    provider: str
    name: str | None
    email: str | None
    avatar_url: str | None


async def limit_login(request: Request, limiter: RequestLimiterDep) -> None:
    try:
        await limiter.check("auth", client_address(request))
    except RateLimited as exc:
        # Answered as a redirect, so the error handler does not count the refusal.
        metrics.recorder.rejected(exc.kind)
        raise LoginFailed("rate_limited", str(exc)) from exc


def configured(login: Login | None) -> Login:
    if login is None:
        raise LoginFailed("unknown_provider", "sign-in is not configured")
    return login


def clear_session(request: Request, auth: Authenticator) -> None:
    if isinstance(auth, SessionAuth):
        request.state.issued_cookie = [auth.clear_cookie_header()]


@router.get("/providers", response_model=list[ProviderOut])
async def providers(login: LoginDep) -> list[ProviderOut]:
    if login is None:
        return []
    return [ProviderOut(id=pid, name=name) for pid, name in login.names()]


@router.get("/captcha", response_model=CaptchaOut)
async def captcha(response: Response) -> CaptchaOut:
    # The same for every caller and sets no cookie, so shared caches may keep it too.
    settings = get_settings()
    response.headers["Cache-Control"] = f"public, max-age={settings.captcha_max_age_s}"
    return CaptchaOut(turnstile_site_key=settings.turnstile_site_key)


@router.get("/login/{provider}", status_code=302, dependencies=[Depends(limit_login)])
async def start_login(
    provider: str, login: LoginDep, request: Request, next: str | None = None
) -> RedirectResponse:
    flow = configured(login)
    result = await flow.start(provider, next, flow.session_auth.cookie_value(request))
    request.state.issued_cookie = result.cookies
    return RedirectResponse(result.location, status_code=302)


@router.get("/callback/{provider}", status_code=302, dependencies=[Depends(limit_login)])
async def finish_login(
    provider: str, request: Request, login: LoginDep, session: SessionDep
) -> RedirectResponse:
    flow = configured(login)
    # Cleared on every outcome, failures included: a pending login is used at most once.
    request.state.issued_cookie = [flow.clear_state_cookie()]
    result = await flow.finish(
        session,
        provider,
        request.cookies.get(flow.cookie),
        dict(request.query_params),
        flow.session_auth.cookie_value(request),
    )
    request.state.issued_cookie = result.cookies
    return RedirectResponse(result.location, status_code=302)


@router.post("/logout", status_code=204, dependencies=[Depends(reject_forged_logout)])
async def logout(
    request: Request, session: SessionDep, principal: OptionalPrincipalDep, auth: AuthenticatorDep
) -> None:
    # An anonymous identity has nothing to end, and dropping its cookie would orphan its CVs.
    if user_id_of(principal) is None:
        return
    await end_sessions(session, principal)
    clear_session(request, auth)


@router.get("/me", response_model=UserOut | AnonymousOut)
async def me(session: SessionDep, principal: OptionalPrincipalDep) -> UserOut | AnonymousOut:
    user = await current_user(session, principal)
    if user is None:
        return AnonymousOut()
    return UserOut(
        provider=user.provider,
        name=user.name,
        email=user.email,
        avatar_url=user.avatar_url,
    )


@router.delete("/me", status_code=204, dependencies=[Depends(reject_cross_site)])
async def delete_me(
    request: Request, session: SessionDep, principal: OptionalPrincipalDep, auth: AuthenticatorDep
) -> None:
    await delete_account(session, principal)
    clear_session(request, auth)
