import re

# Stops at whitespace, brackets and quotes, typographic ones included („url“ in Czech text):
# models also answer in Markdown links or JSON.
_URL_RE = re.compile(r"https?://[^\s()\[\]<>\"'`„“”‚‘’«»‹›…（）]+")
# Trailing punctuation and Markdown emphasis (**url**, _url_); inside a URL both are legal.
_URL_TRAILERS = ".,;:!?*_"


def cited_urls(answer: str) -> list[str]:
    """The URLs an answer links, sorted; the agent links every job it recommends this way."""
    return sorted({u.rstrip(_URL_TRAILERS) for u in _URL_RE.findall(answer)})
