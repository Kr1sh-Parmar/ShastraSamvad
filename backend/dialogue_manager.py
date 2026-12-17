"""Which kind of turn is this? (arch doc 4.2)

Rules first, embedding similarity as the tiebreak. Simple on purpose — spec 6
says start here and upgrade to a real classifier only if this proves too blunt.
"""
import re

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

EXAMPLES = {
    "TEACH": ["teach me the second chapter", "explain this chapter from the start",
              "what does the Gita say in chapter two", "continue the lesson",
              "walk me through these verses"],
    "DOUBT": ["what does detachment mean here", "I don't follow that last part",
              "why does he say that in this verse", "can you explain that word",
              "how does that fit with what you just said"],
    "DEBATE": ["I think that reasoning is flawed", "surely violence is never justified",
               "that contradicts what you said earlier", "prove that from the text",
               "I disagree with the idea of duty above all"],
    "COUNSEL": ["I am anxious about my future", "my family wants me to take a job I hate",
                "I cannot forgive someone", "I feel lost and without purpose",
                "how should I deal with anger at work"],
}

QUESTION_WORDS = ("is", "are", "can", "could", "should", "would", "does", "do",
                  "did", "may", "what", "why", "how", "who", "when", "where")

_centroids: dict[str, np.ndarray] = {}


def _centroid(mode: str) -> np.ndarray:
    if mode not in _centroids:
        v = embed.encode(EXAMPLES[mode]).mean(axis=0)
        _centroids[mode] = v / np.linalg.norm(v)
    return _centroids[mode]


def classify(text: str, state: dict) -> str:
    low = text.lower()
    for mode, phrases in RULES.items():
        if any(p in low for p in phrases):
            return mode

    vec = embed.encode(text)[0]
    scores = {m: float(vec @ _centroid(m)) for m in MODES}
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
VIOLENCE = re.compile(
    r"\b(kill\w*|violen\w*|wars?|warfare|fight\w*|battles?|weapons?|murder\w*|"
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


def new_state() -> dict:
    # `teaching` is the (source, chapter) the lesson position belongs to; it
    # starts as the null pair so a fresh state is already "on" that lesson.
    return {"source": None, "chapter": None, "position": 0, "lesson_active": False,
            "teaching": (None, None), "current_verse_text": "", "stance": None,
            "history": []}


def route(text: str, state: dict | None = None) -> dict:
    """-> {mode, query, state}  (contract: arch doc 8)"""
    state = state or new_state()
    mode = (state.get("forced_mode") or classify(text, state)).upper()

    if mode == "TEACH":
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

    return {"mode": mode, "query": text, "state": state}
