import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.db.session import get_engine

CV_TEXT = "Jana Nováková, Brno, 8 years of Python"


async def test_a_failed_statement_keeps_its_parameters_out_of_the_error(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    get_engine.cache_clear()
    engine = get_engine()
    try:
        async with engine.connect() as conn:
            with pytest.raises(DBAPIError) as failed:
                await conn.execute(text("SELECT CAST(:cv AS text), 1 / 0"), {"cv": CV_TEXT})
    finally:
        await engine.dispose()
        get_engine.cache_clear()
    assert "division by zero" in str(failed.value)
    assert CV_TEXT not in str(failed.value)
