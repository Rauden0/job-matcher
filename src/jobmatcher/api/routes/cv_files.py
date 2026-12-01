from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from python_multipart.exceptions import FormParserError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

from jobmatcher.api.deps import (
    ClientKeyDep,
    CvExtractorDep,
    PrincipalDep,
    SessionDep,
    get_cv_file_extractor,
    limit,
    reject_cross_site_upload,
    require_captcha,
)
from jobmatcher.api.errors import ERROR_RESPONSES
from jobmatcher.api.schemas import CvOut
from jobmatcher.cv.files import Extractor, FileKind, safe_name
from jobmatcher.cv.service import create_cv
from jobmatcher.errors import CvTimedOut, ServerBusy

router = APIRouter(
    tags=["chat"], responses=ERROR_RESPONSES, dependencies=[Depends(reject_cross_site_upload)]
)


class SourceFile(BaseModel):
    name: str
    type: FileKind
    pages: int | None = Field(default=None, exclude_if=lambda v: v is None)


class CvFileOut(CvOut):
    source_file: SourceFile


# The body is not a parameter of the route: FastAPI would parse it before any dependency.
_REQUEST_BODY: dict[str, Any] = {
    "required": True,
    "content": {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "required": ["file"],
                "properties": {"file": {"type": "string", "format": "binary"}},
            }
        }
    },
}


async def uploaded_file(request: Request) -> AsyncIterator[UploadFile]:
    """Parses the upload, after the route's CSRF, rate limit and captcha dependencies."""
    try:
        form = await request.form(max_files=1, max_fields=0)
    except FormParserError as exc:
        raise HTTPException(400, "There was an error parsing the body") from exc
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            missing = {"type": "missing", "loc": ("body", "file"), "msg": "Field required"}
            raise RequestValidationError([missing])
        yield file
    finally:
        await form.close()


@router.post(
    "/cv/file",
    response_model=CvFileOut,
    status_code=201,
    openapi_extra={"requestBody": _REQUEST_BODY},
    dependencies=[
        Depends(limit("cv_upload", refund_on=(ServerBusy, CvTimedOut))),
        Depends(require_captcha),
    ],
)
async def upload_cv_file(
    file: Annotated[UploadFile, Depends(uploaded_file)],
    session: SessionDep,
    principal: PrincipalDep,
    client_id: ClientKeyDep,
    read_file: Annotated[Extractor, Depends(get_cv_file_extractor)],
    extractor: CvExtractorDep,
) -> CvFileOut:
    # The body limit already capped the upload, so reading it whole is bounded.
    extracted = await read_file(await file.read(), client_id)
    cv = await create_cv(session, extracted.text, principal, extractor)
    source = SourceFile(name=safe_name(file.filename), type=extracted.kind, pages=extracted.pages)
    return CvFileOut(
        cv_id=cv.cv_id, profile=cv.profile, expires_at=cv.expires_at, source_file=source
    )
