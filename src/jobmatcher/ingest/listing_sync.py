from datetime import timedelta

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import messaging
from jobmatcher.config import get_settings
from jobmatcher.db import repository
from jobmatcher.domain import SourceCrawled
from jobmatcher.ingest.contract import require_supported_version
from jobmatcher.logs import get_logger

log = get_logger(__name__)


async def sync_listing(
    sessionmaker: async_sessionmaker[AsyncSession], body: bytes, encoding: str | None = None
) -> repository.ListingSync | None:
    try:
        decoded = messaging.decode_body(body, encoding)
        require_supported_version(decoded)
        event = SourceCrawled.model_validate_json(decoded)
    except (ValidationError, messaging.UndecodableBody):
        log.error("dropping malformed source.crawled event")
        return None
    # A scope that has not listed an id for as long as the stale sweep waits no longer keeps
    # it open.
    forget_after = timedelta(days=get_settings().job_max_unseen_days)
    async with sessionmaker() as session, session.begin():
        source_id = await repository.get_or_create_source(session, event.kind, event.source)
        result = await repository.sync_listing(
            session,
            source_id,
            set(event.external_ids),
            event.complete,
            event.crawled_at,
            scope=event.listing_scope,
            forget_after=forget_after,
        )
    where = f"{event.kind}/{event.source} scope {event.listing_scope}"
    if result.stale:
        log.info(
            "%s: ignored a listing crawled at %s, before the last applied one",
            where,
            event.crawled_at,
        )
        return result
    log.info("%s: %d reopened, %d closed", where, result.reopened, result.closed)
    return result
