"""Verse-anchored retrieval. Strategy varies by mode (arch doc 4.3)."""
import json
import re
import sqlite3
import threading
from itertools import zip_longest

import numpy as np

from . import config, embed

_index = None
_records: list[dict] = []
_by_id: dict[str, dict] = {}
_pos: dict[str, int] = {}
_share: dict[str, float] = {}


def _load():
    global _index, _records, _by_id, _pos, _share
    if _index is not None:
        return
    import faiss
    if not config.FAISS_INDEX.exists():
        raise RuntimeError(
            f"No index at {config.FAISS_INDEX}. Run scripts/00..03 first."
        )
    _index = faiss.read_index(str(config.FAISS_INDEX))
    _records = json.loads(config.ID_MAP.read_text(encoding="utf-8"))
    _by_id = {r["id"]: r for r in _records}
    _pos = {r["id"]: i for i, r in enumerate(_records)}
    counts: dict[str, int] = {}
    for r in _records:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    _share = {s: n / len(_records) for s, n in counts.items()}


def get(verse_id: str) -> dict | None:
    _load()
    return _by_id.get(verse_id)


def vector(verse_id: str) -> np.ndarray:
    """The passage's stored embedding, read back from the flat index — no
    re-encode of a ~2,000-char chunk on the turn's critical path."""
    _load()
    return _index.reconstruct(_pos[verse_id])


def all_records() -> list[dict]:
    _load()
    return _records


def _hit(i: int, score: float) -> dict:
    r = _records[i]
    return {"verse_id": r["id"], "text": r["text"], "score": round(float(score), 4),
            "source": r["source"], "ref": r.get("ref", r["id"])}


# bge-small-en-v1.5 was trained for query->passage search with this prefix on
# the QUERY side only; passages are indexed plain (03_build_embeddings.py),
# which is correct. Retrieval only: the verifier compares sentence to verse
# (symmetric, no prefix) and relevance() is calibrated on plain scores.
# Alone it moved little — it earns its place once a query carries concept
# phrases (below): topic precision on the life questions 69% -> 88% with it.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# A modern question names nothing the texts name: no Ganguli or Prabhupada
# passage says "exam" or "homework", so "should i cheat in my exam" matched on
# surface words — "examination of one's character", hospitality, adultery —
# and the model recited those duty lists. Each entry maps the student's words
# to the texts' own words for the same thing, searched as a second query and
# interleaved with the plain one. Hand-written on purpose: one regex and one
# phrase per topic, no extra model, no LLM call before first words. Phrases
# are in the texts' vocabulary — "speaking words that are truthful, pleasing
# and beneficial" is how 17.15 says it; "honesty" alone never reached it.
# Extend it when a real topic retrieves noise; it is the knob for that.
CONCEPTS = [
    (r"\bcheat|\bcopy|\bcopying\b|plagiar|homework",
     "honesty and truthfulness against deceit and fraud; do one's own "
     "prescribed duty sincerely, even imperfectly, rather than another's"),
    (r"\b(lie|lies|lying|lied|liar)\b|dishonest",
     "truthfulness; speaking words that are truthful, pleasing and "
     "beneficial; falsehood and untruth"),
    (r"\bsteal|\bstole|theft|\bthief",
     "theft; one should not take what belongs to others"),
    (r"jealous|\benvy|envious",
     "envy and malice; one who is not envious but is a kind friend to all "
     "creatures; freedom from hatred"),
    (r"betray|backstab",
     "treachery of a friend; forgiveness; freedom from anger and enmity"),
    (r"\bfail|worthless|useless|\bloser\b",
     "equipoise in success and failure; grief and lamentation; the self is "
     "eternal and is not the body"),
    (r"stress|anxious|anxiety|\bworr|\bexams?\b",
     "a steady mind undisturbed in distress; equanimity in happiness and "
     "distress"),
    (r"\banger|\bangry|\brage\b",
     "anger and wrath; lust, anger and greed are the gates of hell"),
    (r"revenge|hurt me|wronged",
     "forgiveness; one should not return injury for injury"),
    # "i always want more money" was refused as off-topic: the scope gate
    # heard finance. Greed is one of the texts' oldest subjects.
    (r"\bgreed|more money|\bwealth|\brich(es)?\b|never (satisfied|enough)",
     "greed and covetousness; contentment; desire is never satisfied by "
     "enjoyment"),
    (r"\blazy|laziness|procrastinat",
     "sloth, sleep and indolence of the mode of ignorance; diligent work"),
]


def concepts(query: str) -> str:
    """The texts' words for what the student asked about, or ''."""
    low = query.lower()
    return " ".join(c for pat, c in CONCEPTS if re.search(pat, low))


def _interleave(lists: list[list[dict]], k: int) -> list[dict]:
    """Round-robin merge without duplicates, so no list can crowd out another."""
    merged, seen = [], set()
    for rank in zip_longest(*lists):
        for h in rank:
            if h and h["verse_id"] not in seen:
                seen.add(h["verse_id"])
                merged.append(h)
    return merged[:k]


def _semantic(query: str, k: int, source: str | None = None,
              concept: str = "") -> list[dict]:
    """Top-k for the query, interleaved with the top-k for its concept."""
    hits = _search(query, k, source)
    return _interleave([_search(concept, k, source), hits], k) if concept else hits


# --- keyword search -------------------------------------------------------------
# Dense search knows meaning but not names: "who is Bhishma" with the Gita picked
# found one Gita chunk in 218 candidates, and Karna's birth (Adi 67, 111) never
# reached the top 6 for "who is Karna" — every Karna passage is "about" Karna to
# an embedder. BM25 ranks the passages that actually say the rare word. The two
# lists are fused by rank (RRF), so neither score scale has to be calibrated
# against the other, and each hit keeps its cosine as `score`, which every floor
# downstream (relevance, crossref, the verifier) is measured on.
STOPWORDS = set("""a about above after again all am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers him his how
i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our out over own same she should so some such than that the
their them then there these they this those through to too under until up very
was we were what when where which while who whom why will with would you your
tell say says said""".split())
RRF_K = 60              # the usual constant: rank 1 scores 1/61, rank 30 1/90
CANDIDATES = 30         # per list, before fusion
_fts_lock = threading.Lock()
_fts: sqlite3.Connection | None = None


def _fts_db() -> sqlite3.Connection:
    """The FTS5 index, built from id_map.json on first use (~2s, ~25 MB)."""
    global _fts
    with _fts_lock:
        if _fts is None:
            path = config.FTS_INDEX
            fresh = not path.exists()
            db = sqlite3.connect(str(path), check_same_thread=False)
            if fresh:
                db.execute("CREATE VIRTUAL TABLE chunks USING fts5("
                           "text, source UNINDEXED, tokenize='porter unicode61')")
                db.executemany("INSERT INTO chunks(rowid, text, source) VALUES (?,?,?)",
                               ((i, r["text"], r["source"]) for i, r in enumerate(_records)))
                db.commit()
            _fts = db
    return _fts


def _keyword(query: str, n: int, source: str | None = None) -> list[int]:
    """Row positions of the top-n BM25 matches for the query's content words."""
    words = [w for w in re.findall(r"[a-z]+", query.lower())
             if len(w) > 2 and w not in STOPWORDS]
    if not words:
        return []
    match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
    sql = "SELECT rowid FROM chunks WHERE chunks MATCH ?"
    args: tuple = (match,)
    if source:
        sql += " AND source = ?"
        args += (source,)
    db = _fts_db()
    with _fts_lock:
        rows = db.execute(sql + " ORDER BY bm25(chunks) LIMIT ?", args + (n,)).fetchall()
    return [r[0] for r in rows]


def _fuse(*ranked: list[int]) -> list[int]:
    score: dict[int, float] = {}
    for lst in ranked:
        for rank, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(score, key=lambda i: -score[i])


def _search(query: str, k: int, source: str | None = None) -> list[dict]:
    _load()
    # Over-fetch when filtering by source, so the filter can't starve the result
    # — scaled by how much of the corpus that source actually is, not a flat
    # multiple. The flat 8x was set when the index held nothing but the Gita, so
    # the filter discarded nothing. The Gita is now 11% of 17k chunks, and 8x
    # returned 6 verses of the 8 asked for on the DEBATE counter-query: the same
    # starvation that once had the model arguing from memory with every sentence
    # withheld. Searching 280 of 17,380 in a flat index costs single-digit ms.
    want = max(k, CANDIDATES)
    fetch = int(want / _share.get(source, 1.0) * 4) if source else want
    qv = embed.encode(QUERY_PREFIX + query)
    scores, ids = _index.search(qv, min(fetch, _index.ntotal))
    cos = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i >= 0}
    dense = [i for i in cos if not source or _records[i]["source"] == source][:want]
    rest = [i for i in cos if source and _records[i]["source"] != source]
    lexical = _keyword(query, want, source)
    for i in lexical:
        if i not in cos:                  # a keyword-only hit: its cosine, read back
            cos[i] = float(_index.reconstruct(i) @ qv[0])
    # ponytail: no cross-encoder reranker. ms-marco-MiniLM-L-6 over the fused
    # top 30 moved hit@6 0, precision 0 and cost 0.8-1.5s a search on laptop
    # CPU (eval --no-llm, Dec 2026). Revisit with a reranker trained on
    # scripture-like text, not web search.
    hits = [_hit(i, cos[i]) for i in _fuse(dense, lexical)[:k]]
    rest = [_hit(i, cos[i]) for i in rest]
    # The picked text is respected unless it barely speaks to the question:
    # "who is Bhishma" with the picker on the Gita found 1 Gita chunk in 218
    # candidates — the Mahabharata holds hundreds of Bhishma passages. Only then
    # does the whole corpus answer. Counted, not scored: the top Gita hit for
    # Bhishma (0.637) outscored the top hit for real life questions (0.58-0.60),
    # so no score floor tells "not covered" from "covered in other words".
    if len(hits) >= k // 2:
        return hits
    return sorted(hits + rest, key=lambda h: -h["score"])[:k]


# What the texts speak to, and what they do not — the relevance gate's second
# signal (config.RELEVANCE_MIN has the measurements). Categories, not questions:
# none of the evaluated questions is written here. Extend SCOPE when a real
# scriptural topic is refused; it is the knob for that.
SCOPE = [
    "duty, dharma and right action", "fear, anxiety, stress and worry",
    "anger, desire, greed and jealousy", "grief, death and loss",
    "the soul, the self and God", "the mind, meditation and self-control",
    "laziness, discipline and effort", "family, parents, marriage and friendship",
    "work, success, failure and results", "truth, lying and honesty",
    "violence, war, revenge and forgiveness",
    "characters and stories of the Mahabharata",
    "Krishna and Arjuna in the Bhagavad Gita", "devotion, worship and liberation",
    "suffering, purpose and meaning in life",
    "virtue, humility, patience and character", "kings, leadership and justice",
]
OFF_SCOPE = [
    "taxes, finance, prices and investing",
    "computers, software, programming and gadgets",
    "cooking, recipes and food preparation", "sports scores and matches",
    "geography, countries and capitals", "weather and the news",
    "science, mathematics and engineering facts",
    "movies, music and entertainment", "travel, visas and transport",
    "health, fitness and dieting", "shopping and product recommendations",
    "writing and translating text",
]
_scope: tuple[np.ndarray, np.ndarray] | None = None


def relevance(query: str) -> float:
    """Top-1 cosine over the whole corpus plus the scope margin. ~10ms."""
    global _scope
    _load()
    if _scope is None:
        _scope = embed.encode(SCOPE), embed.encode(OFF_SCOPE)
    v = embed.encode(query)
    top = float(_index.search(v, 1)[0][0][0])
    return top + float((v @ _scope[0].T).max() - (v @ _scope[1].T).max())


def _lesson_order(rec: dict) -> tuple[int, int]:
    """Where a chunk sits in the lesson: (unit number, split index).

    Gita:         verse number. '47' -> 47, '16_18' -> 16. Verse ids are
                  strings, so sorting them lexically would teach chapter 2 as
                  1, 10, 11, ... 2, 20.
    Mahabharata:  section number, then which chunk of that section. A long
                  section is packed into several — mbh_karna_1, mbh_karna_1_2 —
                  and they must be taught in that order, not interleaved.
    """
    if rec["source"] == "Gita":
        return int(str(rec.get("verse", 0)).split("_")[0]), 0
    section = int(rec.get("section", 0))
    # The trailing number is the section itself on the first chunk, and the
    # split index on the rest: mbh_karna_1 vs mbh_karna_1_2.
    if rec["id"].endswith(f"_{section}"):
        return section, 1
    tail = rec["id"].rsplit("_", 1)[-1]
    return section, int(tail) if tail.isdigit() else 1


def _purports(verse_id: str) -> list[dict]:
    """The commentary chunks belonging to one verse: gita_2_5 -> gita_2_5_p1.

    A lesson needs them. The verse itself is first-person speech ("how can I
    counterattack Bhishma"); the Guru teaches it in third-person prose, and a
    faithful paraphrase measured only 0.560 against the verse but 0.715 against
    its purport. Without the purport in the retrieved set, correct teaching
    scores as drift and the whole turn is withheld.
    """
    _load()
    ps = [r for r in _records if r["id"].startswith(verse_id + "_p")]
    # ponytail: first chunk only. Verse 2.2 carries four, and handing the model
    # all of them turned the lesson into a chapter-wide recap citing verses it
    # had not been given. Take more per verse only if a lesson reads thin.
    return ps[:1]


def _lesson_chunks(source: str, unit: int | str) -> list[dict]:
    """The teachable units of one chapter (Gita) or one parva (Mahabharata).

    A lesson walks the scripture itself; the Gita's purports are commentary and
    would otherwise consume the teaching window, so they are excluded here and
    added back per verse by _purports. The Mahabharata has no purports — its
    passages are already narrative prose, which is what a lesson reads out.
    """
    _load()
    if source == "Gita":
        units = [r for r in _records
                 if r["source"] == source and r.get("chapter") == unit
                 and r.get("kind") == "verse"]
    else:
        # Case-insensitive: the parva name is a label chosen by the client.
        want = str(unit).lower()
        units = [r for r in _records
                 if r["source"] == source
                 and str(r.get("parva", "")).lower() == want]
    return sorted(units, key=_lesson_order)


def locate(topic: str) -> tuple[str, int | str, int] | None:
    """Where a lesson on a topic should start: (source, chapter or parva, position).

    "teach me about Karna" names no chapter; the lesson opens at the passage
    that best matches the topic and walks on from there in the text's own order.
    A purport stands for its verse, and a later chunk of a long section for the
    section's first, so the lesson never starts mid-commentary or mid-section.
    """
    _load()
    hits = _semantic(topic, 3, None, concepts(topic))
    if not hits:
        return None
    rec = _by_id[re.sub(r"_p\d+$", "", hits[0]["verse_id"])]
    unit = rec.get("chapter") if rec["source"] == "Gita" else rec.get("parva")
    units = _lesson_chunks(rec["source"], unit)
    key = _lesson_order(rec)[0]
    start = next((i for i, u in enumerate(units) if _lesson_order(u)[0] == key), 0)
    return rec["source"], unit, start


def _balanced(query: str, k: int, concept: str) -> list[dict]:
    """Both texts, the Gita first. With no text named, a life question searched
    across the whole corpus is mostly answered by the Mahabharata, which is 88%
    of it: "should i cheat in my exam" got five Anusasana duty lists and one
    Gita verse, and the model recited the lists. The Gita is the teaching; the
    Mahabharata passages that rank on their own merit, and crossref's
    illustrations, still come in alongside it."""
    return _interleave([_semantic(query, k, "Gita", concept),
                        _semantic(query, k, None, concept)], k)


def search(query: str, mode: str = "COUNSEL", state: dict | None = None) -> list[dict]:
    """-> [{verse_id, text, score, source}]  (contract: arch doc 8)

    state["scope"] is the text to search (route() sets it, None for both); a
    caller without it may pass state["source"] as the picked text.
    """
    state = state or {}
    source = state.get("scope", state.get("source"))
    mode = (mode or "COUNSEL").upper()

    if mode == "TEACH":
        # Sequential walk through the chapter or parva — no embedding search.
        unit = state.get("chapter")
        units = _lesson_chunks(state.get("source") or "Gita", unit) if unit else []
        if units:
            pos = int(state.get("position", 0))
            window = units[pos:pos + config.TEACH_WINDOW]
            if window:
                return [{"verse_id": r["id"], "text": r["text"], "score": 1.0,
                         "source": r["source"], "ref": r.get("ref", r["id"])}
                        for v in window for r in [v, *_purports(v["id"])]]

    # Every path below is a search, so every path below can find nothing worth
    # saying. [] sends main.py down its existing no-scriptural-basis branch,
    # before the LLM is called. A doubt is gated with its lesson attached, so
    # "what does that mean" mid-lesson is never refused for being contentless.
    #
    # A CONCEPTS match is in scope by construction — someone wrote down which
    # scriptural teaching it maps to. "should i copy my friend's homework"
    # scored 0.611 and was refused as off-topic before that was true.
    # Concepts are read off the question alone, never the lesson text, which
    # would match whatever words the verse being taught happens to use.
    concept = concepts(query)
    lesson = state.get("current_verse_text", "") if mode == "DOUBT" else ""
    probe = f"{query}\n{lesson}".strip()
    if not concept and relevance(probe) < config.RELEVANCE_MIN:
        return []

    if mode == "TEACH":
        # unit unknown -> fall back
        return _semantic(query, config.TOP_K, source, concept)

    if mode == "DOUBT":
        # Anchor the doubt to the verse currently being taught.
        return _semantic(probe, config.TOP_K, source, concept)

    if mode == "DEBATE":
        # Verses supporting AND countering the position, so the Guru can argue
        # both — and more of them than any other mode gets. Debate has the most
        # to say; handed three verses the model argued from memory instead, and
        # every sentence of the turn was withheld as unsupported.
        #
        # Two measured changes. Each side now fetches DEBATE_TOP_K rather than
        # TOP_K // 2 — after dedup the old split returned 3 verses where COUNSEL
        # got 6. And the counter-query names the rebuttal: "arguments against:
        # X" proved to be a reordering of X (1-2 of 6 verses were new), because
        # the embedder scores the topic and ignores the prefix. Asking for the
        # refutation turns up 2-5 verses the plain query never sees.
        side = ((lambda q: _semantic(q, config.DEBATE_TOP_K, source, concept)) if source
                else (lambda q: _balanced(q, config.DEBATE_TOP_K, concept)))
        sides = [side(q) for q in
                 (query, f"the scriptural answer refuting the claim that {query}")]
        # Round-robin, so the cap cannot leave one side unrepresented.
        return _interleave(sides, config.DEBATE_TOP_K)

    # COUNSEL — mapping the situation to principles, in the text the student
    # picked. It used to ignore the picker and search both: with the Gita
    # picked, "should i cheat in my exam" got five Mahabharata duty lists and
    # one Gita verse, and the model recited the lists.
    if source:
        return _semantic(query, config.TOP_K, source, concept)
    return _balanced(query, config.TOP_K, concept)


if __name__ == "__main__":
    for q in ["what is my duty when I do not want to fight",
              "how do I act without craving the result",
              "my mind will not stay still"]:
        print(f"\n=== {q}")
        for h in search(q):
            print(f"  {h['score']:.3f}  [{h['verse_id']}]  {h['text'][:90]}...")
