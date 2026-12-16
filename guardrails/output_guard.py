"""Output filtering for personal data and unapproved links."""

import re
from urllib.parse import urlparse


ALLOWED_LINK_DOMAINS = {"support.example.com"}
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
URL_PATTERN = re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE)


def guard_output(text):
    """Mask PII and remove links whose host is not explicitly allowed."""
    guarded = EMAIL_PATTERN.sub("[EMAIL REDACTED]", str(text))
    guarded = PHONE_PATTERN.sub("[PHONE REDACTED]", guarded)
    guarded = CARD_PATTERN.sub("[CARD REDACTED]", guarded)

    def keep_or_remove_link(match):
        url = match.group(0).rstrip(".,!?")
        domain = (urlparse(url).hostname or "").lower()
        if domain in ALLOWED_LINK_DOMAINS:
            return url
        return "[LINK REMOVED]"

    guarded = URL_PATTERN.sub(keep_or_remove_link, guarded)
    return guarded
