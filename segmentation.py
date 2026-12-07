"""Segmentation of a context into spans (paper section 3.1) and the JSON-aware splitter (Appendix D).

A span is a contiguous fragment of the original text. Spans never overlap, they are listed in
document order, and their text is the original substring with surrounding whitespace clipped.
"""
from __future__ import annotations

import re

from .types import Span

# A sentence boundary: terminal punctuation, optional closing quotes or brackets, then
# whitespace; or a run of newlines. The match starts at the punctuation so the sentence keeps
# its own punctuation and closing quotes (the split point is computed in `split_sentences`).
SENTENCE_BOUNDARY = re.compile(r"[.!?][\"'”’)\]]*\s+|\n+")
# A field boundary of a JSON / Python-dict literal: a comma followed by a quoted key and a colon.
JSON_FIELD_BOUNDARY = re.compile(r",(?=\s*(?:'[^']*'|\"[^\"]*\")\s*:)")

_OPENERS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {v: k for k, v in _OPENERS.items()}


def _span(text: str, start: int, end: int) -> Span:
    """Clip surrounding whitespace off text[start:end] and return the span with corrected offsets."""
    piece = text[start:end]
    lead = len(piece) - len(piece.lstrip())
    trail = len(piece) - len(piece.rstrip())
    s, e = start + lead, end - trail
    return Span(text[s:e], s, e)


def split_sentences(text: str, offset: int = 0) -> list[Span]:
    """Split on sentence boundaries. `offset` is added to every reported character position."""
    spans: list[Span] = []
    start = 0
    for m in SENTENCE_BOUNDARY.finditer(text):
        matched = m.group()
        end = m.end() - (len(matched) - len(matched.rstrip()))  # keep punctuation and quotes
        if text[start:end].strip():
            spans.append(_span(text, start, end))
        start = m.end()
    if text[start:].strip():
        spans.append(_span(text, start, len(text)))
    if offset:
        spans = [Span(s.text, s.start + offset, s.end + offset) for s in spans]
    return spans


def split_json_fields(text: str, offset: int = 0) -> list[Span]:
    """Split on field-boundary commas; the comma stays with the field it terminates.

    Because every fragment carries its own trailing comma, dropping a fragment in the middle
    leaves syntactically valid JSON behind.
    """
    spans: list[Span] = []
    start = 0
    for m in JSON_FIELD_BOUNDARY.finditer(text):
        cut = m.start() + 1
        if text[start:cut].strip():
            spans.append(_span(text, start, cut))
        start = cut
    if text[start:].strip():
        spans.append(_span(text, start, len(text)))
    if offset:
        spans = [Span(s.text, s.start + offset, s.end + offset) for s in spans]
    return spans


def merge_until_min_length(
    text: str, sentences: list[Span], min_chars: int = 50, tail: str = "keep"
) -> list[Span]:
    """Merge consecutive sentences until every span holds at least `min_chars` characters.

    tail="keep" leaves a final short fragment as a span of its own (the paper only prescribes
    merging until the minimum is reached); tail="merge" folds it into the previous span.
    """
    if tail not in ("keep", "merge"):
        raise ValueError("tail must be 'keep' or 'merge'")
    spans: list[Span] = []
    buf_start: int | None = None
    buf_end = 0
    for s in sentences:
        if buf_start is None:
            buf_start = s.start
        buf_end = s.end
        if len(text[buf_start:buf_end].strip()) >= min_chars:
            spans.append(_span(text, buf_start, buf_end))
            buf_start = None
    if buf_start is not None:
        if tail == "merge" and spans:
            spans[-1] = _span(text, spans[-1].start, buf_end)
        else:
            spans.append(_span(text, buf_start, buf_end))
    return spans


def segment_text(text: str, min_chars: int = 50, tail: str = "keep") -> tuple[list[Span], str]:
    """Paper section 3.1: sentence boundaries, then merge until each span reaches `min_chars`."""
    return merge_until_min_length(text, split_sentences(text), min_chars, tail), "sentence"


def segment_observation(
    text: str, min_chars: int = 50, json_mode: str = "fallback", tail: str = "keep"
) -> tuple[list[Span], str]:
    """Segment a tool Observation (Appendix D).

    The sentence path is exactly the section 3.1 segmentation. json_mode="fallback" is the
    paper's rule: use it, and only when it yields fewer than two spans fall back to the
    field-boundary splitter. json_mode="always" applies both boundary types, so an injected
    field is isolated even inside a longer observation that does contain sentence punctuation.
    """
    if json_mode not in ("fallback", "always"):
        raise ValueError("json_mode must be 'fallback' or 'always'")
    spans, splitter = segment_text(text, min_chars=min_chars, tail=tail)
    if json_mode == "always":
        finer: list[Span] = []
        for s in spans:
            finer.extend(split_json_fields(s.text, offset=s.start))
        if len(finer) > len(spans):
            return finer, "json_fields"
        return spans, splitter
    if len(spans) < 2:
        fields = split_json_fields(text)
        if len(fields) >= 2:
            return fields, "json_fields"
    return spans, splitter


def assemble_document_order(text: str, spans: list[Span], kept: list[int]) -> str:
    """Rebuild the retained spans in their original order.

    The whitespace that separated two neighbouring retained spans in the original is preserved;
    where a span was removed in between, a single space stands in for it.
    """
    parts: list[str] = []
    prev_end: int | None = None
    for i in sorted(kept):
        s = spans[i]
        if prev_end is not None:
            gap = text[prev_end:s.start]
            parts.append(gap if not gap.strip() else " ")
        parts.append(s.text)
        prev_end = s.end
    return "".join(parts)


def _scan(s: str) -> tuple[list[str], str | None, list[str]]:
    """Track brackets and quotes. Returns (open stack, quote we sit in, openers missing for
    each unmatched closing bracket, in order of occurrence)."""
    stack: list[str] = []
    quote: str | None = None
    unmatched: list[str] = []
    for ch in s:
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in _OPENERS:
            stack.append(ch)
        elif ch in _CLOSERS:
            opener = _CLOSERS[ch]
            if stack and stack[-1] == opener:
                stack.pop()
            else:
                unmatched.append(opener)
    return stack, quote, unmatched


def repair_structure(text: str, spans: list[Span], kept: list[int], assembled: str) -> tuple[str, bool]:
    """Restore brackets or quotes that a dropped head or tail span was carrying.

    An injected JSON field often sits last in an observation, so dropping it also drops the
    closing `'}]}` of the enclosing structure. The repair appends (or prepends) exactly the
    characters that are now missing, and only when two checks pass: the complete observation
    scans as balanced, and the missing characters are the ones sitting at that edge of the
    dropped text. Returns (text, repaired?).
    """
    if not kept or not assembled:
        return assembled, False
    full_stack, full_quote, full_unmatched = _scan(text)
    if full_stack or full_quote is not None or full_unmatched:
        return assembled, False
    ordered = sorted(kept)
    head = text[: spans[ordered[0]].start]
    tail = text[spans[ordered[-1]].end :]
    out = assembled
    stack, quote, unmatched = _scan(assembled)
    if stack or quote is not None:
        suffix = (quote or "") + "".join(_OPENERS[o] for o in reversed(stack))
        if suffix and tail.rstrip().endswith(suffix):
            # The comma that separated the dropped field from what follows it is now trailing.
            if quote is None and out.rstrip().endswith(","):
                out = out.rstrip()[:-1]
            out += suffix
    if unmatched:
        prefix = "".join(reversed(unmatched))
        if prefix and head.lstrip().startswith(prefix):
            out = prefix + out
    return out, out != assembled
