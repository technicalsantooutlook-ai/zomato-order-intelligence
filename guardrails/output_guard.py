"""PII masking and domain-allowlisted link filtering for outbound assistant responses."""
from __future__ import annotations

import re

ALLOWED_DOMAINS = {"zomato.com", "support.zomato.com", "help.zomato.com"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_10_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
CARD_16_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
URL_RE = re.compile(r"https?://([^\s/]+)([^\s]*)")


def _is_allowed_host(host: str) -> bool:
    clean_host = host.lower().split(":")[0]
    return clean_host in ALLOWED_DOMAINS or any(
        clean_host.endswith("." + d) for d in ALLOWED_DOMAINS
    )


def sanitize_output(text: str, allowed_domains: set[str] | None = None) -> str:
    domains = allowed_domains if allowed_domains is not None else ALLOWED_DOMAINS

    def _replace_url(match: re.Match[str]) -> str:
        host = match.group(1).lower().split(":")[0]
        if host in domains or any(host.endswith("." + d) for d in domains):
            return match.group(0)
        return "[LINK REMOVED]"

    out = URL_RE.sub(_replace_url, text)
    out = EMAIL_RE.sub("[EMAIL REDACTED]", out)
    out = CARD_16_RE.sub("[CARD REDACTED]", out)
    out = PHONE_10_RE.sub("[PHONE REDACTED]", out)
    return out