import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from jobmatcher.cv.profile import CvProfile

CvExpiresAt = Annotated[
    datetime,
    Field(
        description=(
            "When the CV is deleted: CV_RETENTION_DAYS after its upload. The retention job "
            "deletes it at its first run after this time. A fixed deadline: using the CV in "
            "chat or search does not postpone it."
        )
    ),
]


class CvOut(BaseModel):
    cv_id: uuid.UUID
    profile: CvProfile
    expires_at: CvExpiresAt


class JobDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    company: str
    url: str
    location_raw: str | None
    description: str
    seniority: str | None
    years_required_min: int | None
    remote_policy: str | None
    office_city: str | None
    salary_min: int | None
    salary_max: int | None
    currency: str | None
    contract_type: str | None
    # Kept under its original name: any skill, tool, licence or qualification of the job.
    tech_stack: list[str]
    status: str
    first_seen_at: datetime
    last_seen_at: datetime
