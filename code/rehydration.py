"""Replace <ref-law> and <ref-ruling> placeholders in SCALE considerations text.

The SCALE dataset encodes cited laws as sequential <ref-law> tags paired with
a separate `laws_list` field. This module expands them to readable markers.
"""
from __future__ import annotations

import re

REF_LAW_RE = re.compile(r"<ref-law>")
REF_RULING_RE = re.compile(r"<ref-ruling>")


def rehydrate_citations(
    considerations: str | None,
    laws_list: list[str] | None,
    law_lookup: dict[str, dict],
) -> str:
    """Replace <ref-law> placeholders with [ABBR] markers, left-to-right.

    Args:
        considerations: Raw considerations text containing <ref-law> tags.
        laws_list:      Ordered list of law UUIDs matching each <ref-law> tag.
        law_lookup:     Dict mapping UUID → {"abbreviation": ..., "sr_number": ...}.

    Returns:
        Rehydrated text. <ref-ruling> tags are replaced with [ruling].
        If laws_list is exhausted before tags are consumed, remaining tags
        are left as-is to make the mismatch visible.
    """
    text = considerations or ""
    law_iter = iter(laws_list or [])

    def _sub(_m):
        try:
            uuid = next(law_iter)
            meta = law_lookup.get(uuid)
            if meta:
                label = meta.get("abbreviation") or meta.get("sr_number") or uuid
                return f"[{label}]"
            return "<ref-law>"
        except StopIteration:
            return "<ref-law>"

    text = REF_LAW_RE.sub(_sub, text)
    text = REF_RULING_RE.sub("[ruling]", text)
    return text


def rehydrate_append_fallback(
    considerations: str | None,
    laws_list: list[str] | None,
    law_lookup: dict[str, dict],
    match_rate_threshold: float = 0.70,
) -> tuple[str, str]:
    """Rehydrate with automatic fallback to appending citation list.

    If the fraction of successfully resolved <ref-law> tags is below
    match_rate_threshold, falls back to stripping all tags and appending
    '[Cited laws: ABBR1, ABBR2, ...]' at the end.

    Returns:
        (rehydrated_text, mode) where mode is "inline" or "appended".
    """
    text = considerations or ""
    n_tags = len(REF_LAW_RE.findall(text))
    n_laws = len(laws_list or [])

    if n_tags == 0:
        return rehydrate_citations(text, laws_list, law_lookup), "inline"

    match_rate = min(n_laws, n_tags) / n_tags if n_tags else 1.0
    if match_rate >= match_rate_threshold:
        return rehydrate_citations(text, laws_list, law_lookup), "inline"

    # Fallback: strip placeholders and append citation list
    clean = REF_LAW_RE.sub("", text)
    clean = REF_RULING_RE.sub("", clean)
    labels = []
    for uuid in (laws_list or []):
        meta = law_lookup.get(uuid)
        if meta:
            labels.append(meta.get("abbreviation") or meta.get("sr_number") or uuid)
    suffix = f" [Cited laws: {', '.join(labels)}]" if labels else ""
    return clean + suffix, "appended"
