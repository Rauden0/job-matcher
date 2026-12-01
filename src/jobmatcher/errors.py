class JobMatcherError(Exception):
    """Base of every failure a caller is expected to handle; anything else is a bug."""


class NotFound(JobMatcherError):
    def __init__(self, resource: str, key: object) -> None:
        super().__init__(f"{resource} {key} not found")
        self.resource = resource
        self.key = key


class LLMUnavailable(JobMatcherError):
    """No LLM is configured for this purpose."""


class LLMError(JobMatcherError):
    """The provider call failed: network, timeout, error status or an unreadable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModelUnpriced(JobMatcherError):
    """A configured model is missing from the price file."""


class ExtractionError(JobMatcherError):
    """The LLM answered, but not with valid facts."""


class ToolError(JobMatcherError):
    """An agent tool rejected its input; the message is shown to the model."""


class BudgetExceeded(JobMatcherError):
    def __init__(self, purpose: str, spent_usd: float, limit_usd: float) -> None:
        super().__init__(f"{purpose} budget exhausted: ${spent_usd:.2f} of ${limit_usd:.2f}")
        self.purpose = purpose
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


class ClientLimited(JobMatcherError):
    def __init__(self, reason: str, retry_after_s: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after_s = retry_after_s


class RateLimited(ClientLimited):
    """A ClientLimited that names the guard which refused, as a bounded metric label."""

    def __init__(self, kind: str, reason: str, retry_after_s: int) -> None:
        super().__init__(reason, retry_after_s)
        self.kind = kind


class ServerBusy(RateLimited):
    """Refused because of everyone's load, not this client's: 503 instead of 429."""


class IngestUnavailable(JobMatcherError):
    """/ingest/* cannot take an event now; the repeater holds it and retries after
    ``retry_after_s``. The message is public: never put exception text in it."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class PostingRejected(JobMatcherError):
    """A posting the database refuses for its content (a value out of range, a key past the
    index row limit): a retry would redo the paid extraction and fail again. The message is
    public: never put exception text in it."""


class Unauthenticated(JobMatcherError):
    """The request carries no valid credentials for an endpoint that needs them."""


class SessionEnded(Unauthenticated):
    """A sign-in cookie this API signed that no longer holds: signed out, the account deleted
    or the cookie expired."""


class CsrfRejected(JobMatcherError):
    """A state-changing request that a cross-site page could have forged."""


class AuthUnavailable(JobMatcherError):
    """The identity provider's discovery document or signing keys cannot be fetched."""


class LoginFailed(JobMatcherError):
    """A browser sign-in that cannot finish; `code` is shown to the page as ?login_error."""

    def __init__(self, code: str, reason: str = "") -> None:
        super().__init__(reason or code)
        self.code = code


class UnsupportedFileType(JobMatcherError):
    """An uploaded file whose content is none of the accepted types."""


class CvUnreadable(JobMatcherError):
    """An uploaded CV file of an accepted type that yields no usable text."""


class CvTimedOut(CvUnreadable):
    """A CV file not read by its deadline; the upload is not counted against the client."""


class CaptchaRejected(JobMatcherError):
    """The request carries no Turnstile token or one Cloudflare does not accept."""


class CaptchaUnavailable(JobMatcherError):
    """Cloudflare's verification endpoint cannot be reached."""


def retry_delay_s(failures: int, base_s: float, cap_s: float) -> float:
    """Exponential backoff for a loop that keeps running through outages of its dependencies."""
    return min(cap_s, base_s * 2.0 ** max(failures - 1, 0))
