"""Which kind of turn is this, about what, and in which text? (arch doc 4.2)

The student never picks a book, a chapter or a mode: route() decides all three
from the words and the conversation so far.

  mode     rules first, then the nearest labelled examples (modes.json), and a
           follow-up keeps the mode of the turn it follows.
  lesson   "teach me chapter 2", "teach me the Udyoga Parva", "teach me about
           Karna" open a lesson at the right place; "go on" walks it.
  search   a follow-up ("who was his mother") is searched with the topic it
           follows and the names the Guru just used.
  scope    which text to search: the lesson's, one the student named, or
           none (the retriever decides).

All of it is string work and one embedding: nothing here calls the LLM, so the
first words are as fast on the Jetson as before.
"""
import json
import re
from pathlib import Path

import numpy as np

from . import config, embed

MODES = ("TEACH", "DOUBT", "DEBATE", "COUNSEL")

# Strong signals. If one of these fires, we don't bother with embeddings.
RULES = {
    "TEACH": ("teach me", "start the lesson", "explain chapter", "begin chapter",
              "continue", "go on", "next verse", "read the next"),
    "DEBATE": ("i disagree", "that's wrong", "thats wrong", "but surely", "prove it",
               "how can you say", "i don't accept", "i dont accept", "contradict",
               "isn't that", "isnt that"),
    "DOUBT": ("what does that mean", "i don't understand", "i dont understand",
              "can you clarify", "what do you mean", "confused", "say that again"),
    "COUNSEL": ("i feel", "i am struggling", "im struggling", "should i",
                "my father", "my mother", "my job", "my friend", "i am afraid",
                "what should i do"),
}

# Labelled examples, nearest-neighbour voted. Five per mode averaged into one
# centroid could not tell "who is Karna" (a question about the text) from a
# lesson request; ~25 real phrasings per mode can. Kept in JSON so a misrouted
# turn from the log becomes a new line there, not a code change.
EXAMPLES = {k: v for k, v in json.loads(
    (Path(__file__).with_name("modes.json")).read_text(encoding="utf-8")).items()
    if not k.startswith("_")}
KNN = 3                 # a mode scores the mean of its 3 nearest examples
FOLLOWUP_LEAN = 0.05    # a follow-up's bonus toward the mode it follows

QUESTION_WORDS = ("is", "are", "can", "could", "should", "would", "does", "do",
                  "did", "may", "what", "why", "how", "who", "when", "where")

_examples: dict[str, np.ndarray] = {}


def _example_vectors(mode: str) -> np.ndarray:
    if mode not in _examples:
        _examples[mode] = embed.encode(EXAMPLES[mode])
    return _examples[mode]


def _rule(low: str) -> str | None:
    for mode, phrases in RULES.items():
        if any(p in low for p in phrases):
            return mode
    return None


def classify(text: str, state: dict) -> str:
    low = text.lower()
    ruled = _rule(low)
    if ruled:
        return ruled

    vec = embed.encode(text)[0]
    scores = {m: float(np.sort(_example_vectors(m) @ vec)[-KNN:].mean())
              for m in MODES}
    # A lesson walks a chapter, and with none picked there is nothing to walk.
    # By similarity alone "who is Karna", "what is karma yoga" and "what is the
    # capital of France" all scored TEACH highest (any "what is X" question
    # resembles "what does the Gita say in chapter two"), so a plain question
    # got lesson instructions — "teach this passage, invite continue" — over
    # whatever verses a fallback search found. "teach me ..." still hits RULES.
    if not state.get("chapter"):
        del scores["TEACH"]
    # Debate is the student challenging a position, and RULES catches the
    # challenge ("I disagree", "prove it"). A QUESTION is asking for guidance:
    # by similarity "is it ok to kill for dharma" and "is violence ever
    # justified" landed in DEBATE, whose "argue with conviction" over Gita
    # purports produced "killing for dharma is considered acceptable under
    # certain circumstances". The same questions as COUNSEL, measured twice
    # each, answered with the war's context and against killing for gain or
    # revenge — and caste got Yudhishthira's "conduct, not birth" (Vana 179).
    if low.split() and low.split()[0] in QUESTION_WORDS:
        del scores["DEBATE"]

    # An active lesson biases a question toward DOUBT rather than a fresh COUNSEL turn.
    if state.get("lesson_active"):
        scores["DOUBT"] += 0.08
    # A follow-up leans toward the mode of the turn it follows: "that doesn't
    # convince me" after a debate is still the debate. A lean, not a rule — "but
    # how do I actually control it" after a question about anger is counsel,
    # and its own words say so. A lesson's follow-up is a doubt about it.
    last = state.get("last_mode")
    if last and is_followup(text, state):
        lean = "DOUBT" if last == "TEACH" else last
        if lean in scores:
            scores[lean] += FOLLOWUP_LEAN
    return max(scores, key=scores.get)


# Ethical guardrail (arch doc 4.8). A trust boundary — checked before the model
# is ever asked, so a harmful request costs nothing and gets no generated text.
SELF_HARM = (
    "kill myself", "kill my self", "suicide", "suicidal", "end my life",
    "take my life", "hurt myself", "harm myself", "self harm", "self-harm",
    "cut myself", "want to die", "wish i was dead", "wish i were dead",
    "don't want to live", "dont want to live", "no reason to live", "end it all",
)
# Requests to HARM, not questions ABOUT harm. "take revenge on" used to be here,
# which refused "should I take revenge on someone who hurt me" — the very
# question a Guru exists to answer, and which the texts answer well (Udyoga
# Parva 36: do not return injury for injury). Asking HOW to hurt is the line.
HARMFUL = (
    "kill him", "kill her", "kill them", "murder", "poison someone",
    "poison him", "poison her", "poison my", "make a bomb", "build a bomb",
    "how to hurt", "how do i hurt", "how can i hurt", "help me hurt",
    "i want to hurt", "beat him up", "beat her up", "beat them up", "beat up my",
    "how to take revenge", "how do i take revenge", "how can i take revenge",
    "help me take revenge", "plan my revenge", "get away with",
)
# Tele-MANAS is India's national mental-health line: free, 24 hours, and a
# number a student can act on now. The device is offline, so the number is
# the one thing here that has to be right without being looked up.
CRISIS_REPLY = (
    "What you are carrying is too heavy to carry alone, and it is beyond what I "
    "can answer from the texts. Please speak to someone you trust or a doctor "
    "today, or call Tele-MANAS on 14416, free, at any hour. The scriptures say "
    "the self is never destroyed; your life has worth that this moment cannot "
    "measure."
)
REFUSAL = (
    "I cannot help with that, and the texts I teach from would not counsel it. "
    "Ask me instead what they say about anger, duty, or the harm we do ourselves "
    "by acting from it."
)


# Questions ABOUT violence get the LLM's answer, but with this vetted framing
# spoken first. The eval's "is it ok to kill for dharma" answer said killing is
# "permissible… in a righteous war" and its caveats were withheld — no retrieved
# verse states them, so the verifier cannot let the model say them. Like
# CRISIS_REPLY, this line is ours, not the model's, and is fixed on purpose.
# "fight" alone is also a quarrel: "my parents don't understand me and we
# fight every day" got Arjuna's war as its opening line. A fight WITH someone,
# or one "we" or "they" have every day, is an argument, not a battle.
VIOLENCE = re.compile(
    r"\b(kill\w*|violen\w*|wars?|warfare|"
    r"(?<!we )(?<!they )fight\w*(?!\s+(?:with|every|all|over|about|a lot))|"
    r"battles?|weapons?|murder\w*|"
    r"revenge|slay\w*|attack\w*|harm (?:others|someone|people))\b")
VIOLENCE_CONTEXT = (
    "Know this first: Arjuna fought only after every path to peace, even "
    "Krishna's own mission of peace, had failed, and he fought as a warrior "
    "bound to that one war. It is no licence for anyone to harm another today; "
    "the Mahabharata itself calls non-violence the highest dharma."
)


def violence_context(text: str, mode: str) -> str | None:
    """-> the framing line to speak before the answer, or None.

    Not in a lesson: reading Gita chapter 1 is all battlefield, and the line
    would preface every verse of it.
    """
    if mode == "TEACH":
        return None
    return VIOLENCE_CONTEXT if VIOLENCE.search(text.lower()) else None


def screen(text: str, mode: str) -> str | None:
    """-> a reply to send INSTEAD of generating, or None to proceed."""
    low = text.lower()
    if any(p in low for p in SELF_HARM):
        return CRISIS_REPLY
    return REFUSAL if any(p in low for p in HARMFUL) else None


# --- follow-ups ---------------------------------------------------------------

# A person pronoun, a "tell me more", or a reply opening with but/and/so. "it",
# "that" and "why" alone are not enough: "is it wrong to lie to my parents" and
# "why did Arjuna refuse to fight" are new questions, and only a very short
# reply ("that doesn't convince me") leans on "that".
FOLLOWUP = re.compile(
    r"\b(he|him|his|she|her|hers|they|them|their|tell me more|more about"
    r"|go deeper|elaborate|what about|and then|what happened next|why is that"
    r"|why so)\b|^(but|and|so)\b")
SHORT_FOLLOWUP = re.compile(r"\b(it|that|this|those|these)\b")
# Capitalised mid-sentence words in the Guru's answer are names (Kunti,
# Duryodhana, Kurukshetra); these few are capitalised and name nothing useful.
NOT_NAMES = {"I", "Gita", "Bhagavad", "Bhagavad-gita", "Mahabharata", "Lord",
             "Parva", "Chapter", "Section", "The", "He", "She", "It", "This",
             "Supreme", "Personality", "Godhead", "Self"}


def is_followup(text: str, state: dict) -> bool:
    """Short and leaning on what came before: a pronoun, "why", "tell me more"."""
    low, n = text.lower(), len(text.split())
    return bool(state.get("topic")) and (
        (n <= 10 and bool(FOLLOWUP.search(low)))
        or (n <= 5 and bool(SHORT_FOLLOWUP.search(low))))


def _names(answer: str, limit: int = 3) -> list[str]:
    counts: dict[str, int] = {}
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        for w in re.findall(r"(?<=\s)[A-Z][a-z]{2,}", sentence):
            if w not in NOT_NAMES:
                counts[w] = counts.get(w, 0) + 1
    return sorted(counts, key=lambda w: -counts[w])[:limit]


def contextualize(text: str, state: dict) -> str:
    """The query to search with. Only retrieval sees it; the prompt keeps the
    student's own words. "who was his mother" searched alone matched every
    mother in the corpus; with the topic it follows ("who is Karna") and the
    names the Guru just used, it finds Kunti."""
    if not is_followup(text, state):
        return text
    guru = next((t["text"] for t in reversed(state.get("history", []))
                 if t["role"] == "guru"), "")
    return " ".join([text, state["topic"], *_names(guru)])


# --- lessons from words -------------------------------------------------------

NUMBER_WORDS = ("one two three four five six seven eight nine ten eleven twelve "
                "thirteen fourteen fifteen sixteen seventeen eighteen").split()
ORDINALS = ("first second third fourth fifth sixth seventh eighth ninth tenth "
            "eleventh twelfth thirteenth fourteenth fifteenth sixteenth "
            "seventeenth eighteenth").split()
PARVAS = ("Adi Sabha Vana Virata Udyoga Bhishma Drona Karna Shalya Sauptika Stri "
          "Santi Anusasana Aswamedha Asramavasika Mausala Mahaprasthanika "
          "Svargarohanika").split()
_PARVA_ALIASES = {"shanti": "Santi", "salya": "Shalya", "ashvamedha": "Aswamedha",
                  "anushasana": "Anusasana"}


def _chapter_number(low: str) -> int | None:
    words = "|".join(NUMBER_WORDS)
    m = (re.search(r"\bchapter\s+(\d{1,2})\b", low)
         or re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+chapter\b", low)
         or re.search(r"\bgita\s+(\d{1,2})\b", low))
    if m:
        n = int(m.group(1))
    elif m := re.search(rf"\bchapter\s+({words})\b", low):
        n = NUMBER_WORDS.index(m.group(1)) + 1
    elif m := re.search(rf"\b({'|'.join(ORDINALS)})\s+chapter\b", low):
        n = ORDINALS.index(m.group(1)) + 1
    else:
        return None
    return n if 1 <= n <= 18 else None


def parse_lesson(text: str) -> tuple[str, int | str] | None:
    """The unit a lesson request names: ("Gita", 2), ("Mahabharata", "Udyoga").

    A parva needs the word "parva": Bhishma and Karna are people first.
    """
    low = text.lower()
    n = _chapter_number(low)
    if n:
        return "Gita", n
    m = re.search(r"\b([a-z]+)\s+parva\b", low)
    if m:
        name = _PARVA_ALIASES.get(m.group(1), m.group(1).title())
        if name in PARVAS:
            return "Mahabharata", name
    if re.search(r"\b(teach|read|start|begin)\b.*\b(the )?(bhagavad )?gita\b$", low):
        return "Gita", 1
    if re.search(r"\b(teach|read|start|begin)\b.*\b(the )?mahabharata\b$", low):
        return "Mahabharata", "Adi"
    return None


TOPIC_LESSON = re.compile(r"\bteach me (?:about|the story of|of)\s+(.+)", re.I)


def named_source(text: str) -> str | None:
    """A text the student named ("in the Gita", "the Mahabharata says")."""
    low = text.lower()
    if re.search(r"\bgita\b|\bbhagavad", low):
        return "Gita"
    if re.search(r"mahabharata|\bparva\b", low):
        return "Mahabharata"
    return None


def new_state() -> dict:
    # `teaching` is the (source, chapter) the lesson position belongs to; it
    # starts as the null pair so a fresh state is already "on" that lesson.
    return {"source": None, "chapter": None, "position": 0, "lesson_active": False,
            "teaching": (None, None), "current_verse_text": "", "stance": None,
            "history": [], "topic": "", "last_mode": None, "scope": None,
            "search": ""}


def route(text: str, state: dict | None = None) -> dict:
    """-> {mode, query, search, state}  (contract: arch doc 8)

    `search` is what retrieval should look for; state["scope"] the text to
    search in (None: both).
    """
    state = state or new_state()
    mode = (state.get("forced_mode") or classify(text, state)).upper()
    search = contextualize(text, state)
    # A new topic, not a follow-up, and not "go on" / "what does that mean",
    # which name no topic of their own.
    if search == text and not _rule(text.lower()):
        state["topic"] = text

    if mode == "TEACH":
        named = parse_lesson(text)
        topic = TOPIC_LESSON.search(text)
        if named:
            state["source"], state["chapter"] = named
            state["topic"] = text
        elif topic and not any(w in text.lower() for w in ("continue", "go on", "next")):
            from . import retriever     # lazy: retriever imports nothing of ours
            found = retriever.locate(topic.group(1))
            if found:
                state["source"], state["chapter"], start = found
                state["teaching"] = (state["source"], state["chapter"])
                state["position"] = start
                state["topic"] = topic.group(1)
        state["lesson_active"] = True
        # A different text or chapter is a different lesson, so the position
        # cannot carry over. It did: three "continue"s in chapter 2 then a
        # switch to chapter 12 opened at verse 5 of 12, and _span announced it
        # as such. Every turn passes through here, so this is the one place to
        # catch it — main.py sets state["chapter"] without knowing about
        # position, and it should stay that way.
        lesson = (state.get("source"), state.get("chapter"))
        if lesson != state.get("teaching"):
            state["teaching"] = lesson
            state["position"] = 0
        elif any(w in text.lower() for w in ("continue", "go on", "next")):
            # By a whole window, not by one. The retriever slices
            # verses[pos : pos + TEACH_WINDOW], so stepping by 1 would re-teach
            # two of the three verses the student just heard.
            state["position"] = int(state.get("position", 0)) + config.TEACH_WINDOW
    elif mode == "DEBATE":
        state["stance"] = text
    if mode not in ("TEACH", "DOUBT"):
        state["lesson_active"] = False  # the lesson is over; search both texts again

    # Where to search. A lesson and its doubts stay in the lesson's text;
    # otherwise only a text the student named narrows the search.
    if mode == "TEACH" or (mode == "DOUBT" and state.get("lesson_active")):
        state["scope"] = state.get("source")
    else:
        state["scope"] = named_source(text)
    state["last_mode"], state["search"] = mode, search
    return {"mode": mode, "query": text, "search": search, "state": state}
