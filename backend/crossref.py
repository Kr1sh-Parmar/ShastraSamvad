"""Gita <-> Mahabharata links (arch doc 4.4). A dict lookup, nothing more."""
import json

from . import config, embed, retriever

_map: dict[str, list[dict]] | None = None


def _load() -> dict:
    global _map
    if _map is None:
        _map = (json.loads(config.CROSSREF_MAP.read_text(encoding="utf-8"))
                if config.CROSSREF_MAP.exists() else {})
    return _map


def expand(verse_ids: list[str], limit: int = 2, query: str | None = None,
           floor: float = 0.0) -> list[dict]:
    """-> [{verse_id, text}] illustrating passages for the given verses.

    With a query, a link is kept only if it scores at least `floor` against the
    question itself. A link is verse-to-verse, so it says nothing about what
    was ASKED: measured over 17 answered questions, the illustration scored
    0.45-0.62 against the question while every retrieved verse scored 0.64+ —
    the lying question was handed "the terrible carnage of my kinsmen". Each
    such passage is ~2,000 chars of prompt the model then cites loosely. Lessons
    pass no query: a verse being taught is its own reason for its illustration.
    """
    links = _load()
    out, seen = [], set(verse_ids)
    qv = embed.encode(query)[0] if query else None
    for vid in verse_ids:
        for link in links.get(vid, []):
            if link["verse_id"] in seen:
                continue
            rec = retriever.get(link["verse_id"])
            if rec and qv is not None and float(retriever.vector(rec["id"]) @ qv) < floor:
                continue
            if rec:
                seen.add(rec["id"])
                out.append({"verse_id": rec["id"], "text": rec["text"],
                            "score": link["score"], "source": rec["source"],
                            "ref": rec.get("ref", rec["id"]),
                            "illustrates": vid})
            if len(out) >= limit:
                return out
    return out
