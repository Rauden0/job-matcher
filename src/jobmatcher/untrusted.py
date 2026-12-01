import re

# Chat-template control tokens (ChatML, Llama 3, Mistral) and tool-protocol tags. Ollama
# tokenizes them as real control tokens even inside message content, so a text containing
# them could end a tool result and open a fake system or user turn.
_ROLE_MARKER_RE = re.compile(
    r"<\|[\w-]{1,30}\|>|\[/?INST\]|<</?SYS>>"
    r"|</?(?:tool_response|tool_call|tool_result|function_results?|system|assistant|user"
    r"|untrusted_data|cv)\b[^>]*>",
    re.IGNORECASE,
)


def strip_role_markers(text: str) -> str:
    """Removes chat-template role and turn markers a text could use to pose as another turn."""
    return _ROLE_MARKER_RE.sub(" ", text)


REDACTED = "[redacted]"
# Quantifiers are bounded: the input is a visitor's file, and an unbounded run before a
# literal makes the search quadratic.
_GAP = r"[ \t\u00a0]"
_HOUSE = r"\d{1,5}[a-z]?(?:/\d{1,5}[a-z]?)?"
_CONTACT_RES = tuple(
    re.compile(pattern)
    for pattern in (
        r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,5}",
        r"(?i:\bhttps?://|\bwww\.)[^\s<>]+",
        # A link written without a scheme: a domain followed by a path.
        r"(?i:\b(?:[a-z0-9-]{1,63}\.){1,5}(?:com|cz|sk|org|net|io|dev|me|eu|info|de|uk|app)/)"
        r"[^\s<>]*",
        # Phone numbers: international, Czech and Slovak 3-3-3, North American.
        r"(?:\+|(?<![\w/])00)\d(?:[ \t\u00a0()./-]{0,3}\d){7,14}",
        r"(?<![\d.,/-])\d{3}([ \u00a0.-]?)(?!000(?:\1)000)\d{3}\1\d{3}(?![\d/])",
        r"(?<![\d(])(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\d)",
        # Street and house number; the town stays, the profile asks for it.
        rf"\b(?i:ul\.|ulice|nám\.|náměstí|třída|tř\.){_GAP}{{0,3}}[^\n,;|]{{0,40}}?\b{_HOUSE}\b",
        rf"\b[A-ZÁ-Ž]\w{{1,40}}(?:ská|cká|ova|ová|ého|ní|[áý]){_GAP}{{1,3}}"
        rf"(?:\d{{1,5}}/\d{{1,5}}[a-z]?\b|\d{{1,4}}[a-z]?(?=,{_GAP}{{0,3}}(?:\d{{3}} |[A-ZÁ-Ž])))",
        rf"\b\d{{1,5}}[a-z]?,?{_GAP}(?:[A-Z][\w'-]{{0,30}}{_GAP}){{1,3}}"
        r"(?:Street|St\.|Road|Rd\.|Avenue|Ave\.|Lane|Boulevard|Blvd\.|Drive)(?!\w)",
        # A Czech or Slovak postcode before the town's name.
        rf"(?<!\d)(?<!\d )\d{{3}} \d{{2}}(?={_GAP}{{1,3}}[A-ZÁ-Ž])",
    )
)


def redact_contacts(text: str) -> str:
    """Replaces e-mail addresses, links, phone numbers and street addresses with a marker.
    By pattern, so an unusual form can get through; names and towns are left."""
    for pattern in _CONTACT_RES:
        text = pattern.sub(REDACTED, text)
    return text
