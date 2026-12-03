"""Minimize contact information in provider messages, not in local evidence."""

import re
import unicodedata


_EMAIL = re.compile(r"[^\s@<>()\[\]{},;:\"\\]+@[^\s@<>()\[\]{},;:\"\\]+\.[^\s@<>()\[\]{},;:\"\\]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().\-\u2010-\u2015]*\d"
                    r"(?:[ \t]*(?:ext\.?|extension|x|\#)[ \t]*\d{1,6})?(?!\w)", re.I)


def redact_contacts(value: str) -> str:
    """Redact email tokens and phone-like sequences with at least seven digits.

    Includes dotted, international, Unicode-digit, and extension formats. This
    conservative contact filter is not a detector for names or postal addresses.
    """
    value = unicodedata.normalize("NFKC", value)
    value = "".join(c for c in value if unicodedata.category(c) != "Cf")
    value = _EMAIL.sub("[contact omitted]", value)
    return _PHONE.sub(lambda m: "[contact omitted]" if sum(c.isdecimal() for c in m[0]) >= 7 else m[0], value)


def provider_payload(value):
    """Apply contact redaction recursively at the final provider boundary."""
    if isinstance(value, str):
        return redact_contacts(value)
    if isinstance(value, dict):
        return {redact_contacts(k): provider_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [provider_payload(v) for v in value]
    return value
