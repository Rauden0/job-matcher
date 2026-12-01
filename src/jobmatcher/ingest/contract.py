from pydantic import BaseModel, ValidationError

from jobmatcher.domain import CONTRACT_VERSION
from jobmatcher.errors import IngestUnavailable
from jobmatcher.logs import get_logger

log = get_logger(__name__)

RETRY_AFTER_S = 30


class _Envelope(BaseModel):
    schema_version: int = CONTRACT_VERSION


def require_supported_version(body: bytes) -> None:
    """Raises `IngestUnavailable` for a newer version, so that the repeater holds the event
    until a consumer that reads it is deployed. Checked before the body is validated: a newer
    shape would otherwise be refused for good. A body without a readable version is left to
    that validation."""
    try:
        version = _Envelope.model_validate_json(body).schema_version
    except ValidationError:
        return
    if version <= CONTRACT_VERSION:
        return
    log.warning(
        "unsupported_version schema_version=%d supported=%d",
        version,
        CONTRACT_VERSION,
        extra={"event": "unsupported_version", "schema_version": version},
    )
    raise IngestUnavailable("unsupported schema_version, retry later", RETRY_AFTER_S)
