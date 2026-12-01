import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.db.models import Cv, UsedLoginState, User
from jobmatcher.db.session import affected_rows


@dataclass(frozen=True, slots=True)
class Identity:
    """Who the provider says signed in; `subject` is the provider's stable user id."""

    provider: str
    subject: str
    email: str | None
    name: str | None
    avatar_url: str | None


def principal_of(user_id: int) -> str:
    return f"user:{user_id}"


def first_session_version() -> int:
    """Random, so that an id issued again (a restore, a 0011 down/up) never accepts an earlier
    account's cookie; 62 bits leave a bigint room for every logout."""
    return secrets.randbits(62)


async def use_login_state(session: AsyncSession, state: str, expires_at: datetime) -> bool:
    """False when the state was used before. A concurrent use waits for this transaction."""
    statement = (
        insert(UsedLoginState)
        .values(state_hash=hashlib.sha256(state.encode()).digest(), expires_at=expires_at)
        .on_conflict_do_nothing()
        .returning(UsedLoginState.state_hash)
    )
    return await session.scalar(statement) is not None


async def upsert_user(session: AsyncSession, identity: Identity) -> User:
    profile = {"email": identity.email, "name": identity.name, "avatar_url": identity.avatar_url}
    statement = (
        insert(User)
        .values(
            provider=identity.provider,
            subject=identity.subject,
            session_version=first_session_version(),
            **profile,
        )
        .on_conflict_do_update(
            constraint="users_provider_subject", set_={**profile, "last_login_at": func.now()}
        )
        .returning(User)
    )
    return (await session.execute(statement)).scalar_one()


async def get_user(session: AsyncSession, user_id: int) -> User | None:
    return await session.get(User, user_id)


async def session_valid(session: AsyncSession, user_id: int, version: int) -> bool:
    found = await session.scalar(select(User.session_version).where(User.id == user_id))
    return found is not None and found == version


async def end_sessions(session: AsyncSession, user_id: int) -> None:
    await session.execute(
        update(User).where(User.id == user_id).values(session_version=User.session_version + 1)
    )


async def move_cvs(session: AsyncSession, from_owner: str, to_owner: str) -> int:
    statement = update(Cv).where(Cv.owner_id == from_owner).values(owner_id=to_owner)
    return await affected_rows(session, statement)


async def hold_owner(session: AsyncSession, owner_id: str) -> bool:
    """False for an account that no longer exists. An existing one cannot be deleted until the
    transaction ends, so `delete_user` also finds what the transaction writes for it."""
    prefix, _, value = owner_id.partition(":")
    if prefix != "user":
        return True
    statement = select(User.id).where(User.id == int(value))
    found = await session.scalar(statement.with_for_update(read=True, key_share=True))
    return found is not None


async def delete_user(session: AsyncSession, user_id: int) -> int:
    """Deletes the account and every CV it owns; returns the number of CVs."""
    # The account first: that waits for the transactions holding it (`hold_owner`), and the
    # next statement then sees the CVs they committed.
    await session.execute(delete(User).where(User.id == user_id))
    return await affected_rows(session, delete(Cv).where(Cv.owner_id == principal_of(user_id)))
