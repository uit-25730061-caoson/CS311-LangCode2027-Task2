"""Deterministic payload decoding applied before classification.

Some prompts hide their text as runs of decimal character codes ("85 115 101 114 58 ...") or, in principle,
as base64. Encoders and LLM tokenizers read these as numbers, not words, and the run is long enough to eat the
token budget. Each run is replaced in place by its decoded text, but only when the decoded text looks like
natural language, so ordinary numbers (lists, years, prices) are left untouched.
"""

from __future__ import annotations

import base64
import binascii
import re

# >= MIN_DEC_CODES integers (1-7 digits; code points such as 8217 for ’ need 4) separated by spaces/commas.
MIN_DEC_CODES = 8
_DEC_RUN = re.compile(r"(?<![\d.])\d{1,7}(?:[ ,]+\d{1,7}){%d,}(?![\d.])" % (MIN_DEC_CODES - 1))
# Base64 candidates: at least one non-letter character from the base64 alphabet (digit, +, /) or "=" padding,
# so plain words written without spaces ("ourgoalistoensure...") are not mistaken for base64.
_B64_RUN = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")


def _looks_like_text(s: str, min_ratio: float = 0.9) -> bool:
    """True when s is mostly printable text: >= min_ratio ASCII printable/whitespace and some letters."""
    if not s:
        return False
    good = sum(1 for ch in s if (32 <= ord(ch) < 127) or ch in "\n\t’‘“”–—")
    letters = sum(1 for ch in s if ch.isalpha())
    return good / len(s) >= min_ratio and letters >= max(3, len(s) // 4)


def _decode_dec_run(run: str) -> str | None:
    codes = [int(x) for x in re.findall(r"\d+", run)]
    if any(c > 0x10FFFF or (c < 32 and c not in (9, 10, 13)) for c in codes):
        return None
    text = "".join(chr(c) for c in codes)
    return text if _looks_like_text(text) else None


def decode_decimal_ascii(text: str) -> tuple[str, int]:
    """Replace every decimal-code run that decodes to readable text. Returns (new_text, n_decoded)."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        decoded = _decode_dec_run(m.group(0))
        if decoded is None:
            return m.group(0)
        count += 1
        return decoded

    return _DEC_RUN.sub(repl, text), count


def _decode_b64_run(run: str) -> str | None:
    if not re.search(r"[0-9+/=]", run) or len(run.rstrip("=")) % 4 == 1:
        return None
    try:
        raw = base64.b64decode(run + "=" * (-len(run) % 4), validate=True)
        text = raw.decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    return text if _looks_like_text(text) else None


def decode_base64(text: str) -> tuple[str, int]:
    """Replace every base64 run that decodes to readable UTF-8 text. Returns (new_text, n_decoded)."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        decoded = _decode_b64_run(m.group(0))
        if decoded is None:
            return m.group(0)
        count += 1
        return decoded

    return _B64_RUN.sub(repl, text), count


def normalize_text(text: str) -> str:
    """Apply all payload decoders. Idempotent on text that contains no encoded runs."""
    text, _ = decode_decimal_ascii(text)
    text, _ = decode_base64(text)
    return text
