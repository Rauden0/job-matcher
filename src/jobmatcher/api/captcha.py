from collections.abc import Callable

import httpx

from jobmatcher.errors import CaptchaRejected, CaptchaUnavailable
from jobmatcher.logs import get_logger

log = get_logger(__name__)

VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
ORIGIN = "https://challenges.cloudflare.com"
HEADER = "x-turnstile-token"
MAX_TOKEN_CHARS = 2048


class Turnstile:
    def __init__(
        self,
        secret: str,
        http: Callable[[], httpx.AsyncClient] = lambda: httpx.AsyncClient(timeout=5),
        hostname: str | None = None,
    ) -> None:
        self.secret = secret
        self.http = http
        # The host the widget must have been solved on; None accepts any the site key allows.
        self.hostname = hostname

    async def verify(self, token: str, remote_ip: str | None) -> None:
        if not token or len(token) > MAX_TOKEN_CHARS:
            raise CaptchaRejected("complete the captcha first")
        form = {"secret": self.secret, "response": token}
        if remote_ip:
            form["remoteip"] = remote_ip
        try:
            async with self.http() as http:
                response = await http.post(VERIFY_URL, data=form)
                response.raise_for_status()
                result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise CaptchaUnavailable(f"captcha verification failed: {exc!r}") from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            codes = result.get("error-codes") if isinstance(result, dict) else None
            log.info("captcha rejected: %s", codes)
            raise CaptchaRejected("captcha was not accepted, try again")
        solved_on = str(result.get("hostname", "")).lower()
        if self.hostname is not None and solved_on != self.hostname:
            log.warning("captcha rejected: solved on %r, expected %r", solved_on, self.hostname)
            raise CaptchaRejected("captcha was not accepted, try again")
