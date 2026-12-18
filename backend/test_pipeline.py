"""The smallest checks that fail if the branching logic breaks.

    python -m pytest backend/test_pipeline.py -q
"""
import importlib.util
from pathlib import Path

import pytest

from . import citation_verifier as cv
from . import config
from . import dialogue_manager as dm

# Tests that read the built corpus (scripts/00-04). Skipped where it is not
# built, as in CI, which runs everything else.
needs_index = pytest.mark.skipif(not config.FAISS_INDEX.exists(),
                                 reason="corpus index not built (scripts/00-04)")


def script(name: str):
    """Import scripts/NN_name.py, whose leading digits make it unimportable."""
    path = Path(__file__).resolve().parent.parent / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

VERSES = [
    {"verse_id": "gita_2_47",
     "text": "You have a right to perform your prescribed duty, but you are not "
             "entitled to the fruits of action. Never consider yourself the cause "
             "of the results of your activities, and never be attached to not "
             "doing your duty."},
    {"verse_id": "gita_2_13",
     "text": "As the embodied soul continuously passes, in this body, from boyhood "
             "to youth to old age, the soul similarly passes into another body at "
             "death. A sober person is not bewildered by such a change."},
]


# --- citation verifier: the "no verse, no answer" guardrail -------------------

def test_supported_sentence_passes():
    r = cv.check("Act from duty, but do not claim the fruits of your action "
                 "[gita_2_47].", VERSES)
    assert r["ok"] and r["cited_ids"] == ["gita_2_47"]


def test_invented_anchor_is_rejected():
    r = cv.check("The Gita says to abandon all duty [gita_99_99].", VERSES)
    assert not r["ok"] and "invented" in r["reason"]


def test_unsupported_claim_is_rejected():
    r = cv.check("The scriptures set out a detailed schedule of quarterly tax "
                 "filings for merchants in every province.", VERSES)
    assert not r["ok"]


def test_plausible_sounding_fabrication_is_rejected():
    # Shares battlefield vocabulary with the verses, so it scores high on topic
    # while asserting something the texts never say. This is the case a single
    # loose threshold waves through.
    r = cv.check("One should file a legal petition before entering the "
                 "battlefield.", VERSES)
    assert not r["ok"]


def test_prose_citation_to_an_unretrieved_verse_is_rejected():
    # Caught live: the model wrote "(Gita 2.37)" in prose when 2.38 was retrieved.
    # Bracket-only checking never saw it, and speakable() renders real anchors in
    # the same shape — so the student hears a fabricated reference as a real one.
    r = cv.check("Fighting without attachment is noble, as Gita 2.37 teaches.",
                 VERSES)
    assert not r["ok"] and "invented" in r["reason"]


def test_prose_citation_to_a_retrieved_verse_passes():
    r = cv.check("Gita 2.47 says to act from duty without claiming the fruits.",
                 VERSES)
    assert r["ok"] and r["cited_ids"] == ["gita_2_47"]


def test_prose_citation_is_satisfied_by_the_purport_chunk():
    verses = [{"verse_id": "gita_18_8_p1",
               "text": "One who is in Krishna consciousness should not give up "
                       "earning money out of fear of fruitive activities."}]
    r = cv.check("Gita 18.8 says not to abandon earning out of fear.", verses)
    assert r["ok"] and r["cited_ids"] == ["gita_18_8_p1"]


def test_sentence_that_drifts_from_its_own_citation_is_rejected():
    # Cites 2.47 (duty and fruits) while talking about the soul and death.
    r = cv.check("The soul is destroyed at the moment the body dies "
                 "[gita_2_47].", VERSES)
    assert not r["ok"]


def test_verse_negation_is_rejected():
    # Was a strict xfail: cosine scored the negation 0.777 against gita_2_13 and
    # the faithful version 0.840, so no threshold could separate them. The NLI
    # stage reads the pair instead and calls this contradiction at 1.00.
    r = cv.check("The soul is destroyed at death and does not pass into another "
                 "body [gita_2_13].", VERSES)
    assert not r["ok"] and "contradicts" in r["reason"]


def test_the_plainest_reading_of_2_47_is_not_called_a_contradiction():
    # The trap that disqualified nli-deberta-v3-xsmall: it reads "let the
    # results go" as abandoning the duty — which 2.47 does forbid — and scored
    # this 0.970, against a weakest true contradiction of 0.997. If a future
    # swap to a smaller NLI model regresses, this is the test that says so.
    r = cv.check("Do your duty and let the results go [gita_2_47].", VERSES)
    assert r["ok"], r["reason"]


def test_faithful_paraphrase_of_the_same_verse_still_passes():
    # The other half of the test above: an NLI stage that rejects everything
    # would satisfy it just as well, and silence the Guru. Faithful teaching
    # frequently reads as `neutral` rather than `entailment`, which is why the
    # gate rejects only on contradiction.
    r = cv.check("The soul passes into another body at death, and the sober are "
                 "not bewildered by it [gita_2_13].", VERSES)
    assert r["ok"] and r["cited_ids"] == ["gita_2_13"]


def test_conversational_sentence_needs_no_citation():
    assert cv.check("Shall we begin?", VERSES)["ok"]


def test_no_verses_means_no_answer():
    assert not cv.check("Duty is its own reward.", [])["ok"]


def test_anchors_are_stripped_before_speaking():
    assert "[" not in cv.strip_anchors("Do your duty [gita_2_47].")


# --- sentence streaming ------------------------------------------------------

def test_split_stream_holds_back_partial_sentence():
    done, rest = cv.split_stream("First one. Second one. And a par")
    assert done == ["First one.", "Second one."] and rest == "And a par"


def test_split_stream_waits_when_nothing_is_complete():
    assert cv.split_stream("no end yet") == ([], "no end yet")


# --- dialogue manager --------------------------------------------------------

def test_rule_hits():
    s = dm.new_state()
    assert dm.classify("teach me the second chapter", s) == "TEACH"
    assert dm.classify("I disagree with that entirely", s) == "DEBATE"
    assert dm.classify("what does that mean", s) == "DOUBT"


def test_lesson_advances_by_a_whole_window_not_one_verse():
    # Stepping by 1 would re-teach TEACH_WINDOW-1 of the verses just heard,
    # since the retriever slices verses[pos : pos + TEACH_WINDOW].
    s = dm.new_state()
    s["position"] = 3
    assert dm.route("continue", s)["state"]["position"] == 3 + config.TEACH_WINDOW


def test_forced_mode_overrides_classification():
    s = dm.new_state()
    s["forced_mode"] = "COUNSEL"
    assert dm.route("teach me chapter two", s)["mode"] == "COUNSEL"


def test_changing_chapter_restarts_the_lesson():
    # Caught live: teach chapter 2, say "continue" three times, then switch the
    # picker to chapter 12 — the lesson opened at verse 5 of 12 because position
    # carried over, and the prompt announced it as "verse 5 of chapter 12".
    s = dm.new_state()
    s["forced_mode"], s["source"], s["chapter"] = "TEACH", "Gita", 2
    for q in ("teach me chapter 2", "continue", "continue", "continue"):
        dm.route(q, s)
    assert s["position"] == 3 * config.TEACH_WINDOW

    s["chapter"] = 12
    assert dm.route("teach me chapter 12", s)["state"]["position"] == 0


def test_continuing_the_same_chapter_does_not_restart_it():
    s = dm.new_state()
    s["forced_mode"], s["source"], s["chapter"] = "TEACH", "Gita", 2
    dm.route("teach me chapter 2", s)
    dm.route("continue", s)
    assert s["position"] == config.TEACH_WINDOW


# --- retrieval strategy ------------------------------------------------------

@needs_index
def test_teach_walks_the_chapter_from_the_position():
    from . import retriever
    s = dm.new_state() | {"source": "Gita", "chapter": 2, "position": 0}
    first = retriever.search("teach me chapter 2", "TEACH", s)
    assert first[0]["verse_id"] == "gita_2_1"
    # The verse travels with its purport: a third-person paraphrase of the verse
    # alone scores as drift, and the whole turn is withheld.
    assert any(v["verse_id"].startswith("gita_2_1_p") for v in first)

    s["position"] = config.TEACH_WINDOW
    assert retriever.search("continue", "TEACH", s)[0]["verse_id"] != "gita_2_1"


@needs_index
def test_debate_retrieves_both_sides_and_more_than_counsel():
    # Debate used to fetch TOP_K // 2 per side and, after dedup, argue from 3
    # verses where COUNSEL had 6 — so the model filled the gap from memory and
    # every sentence was withheld as unsupported. It is the one mode holding two
    # positions at once; it gets the most material, not the least.
    from . import retriever
    q = "I disagree that fighting can ever be right"
    hits = retriever.search(q, "DEBATE", {"source": "Gita"})
    assert len(hits) > config.TOP_K // 2
    assert len(hits) <= config.DEBATE_TOP_K
    assert len({h["verse_id"] for h in hits}) == len(hits)      # no duplicates

    # The counter-query must actually reach verses the plain query does not,
    # or "both sides" is just a reordering of one side.
    plain = {h["verse_id"] for h in retriever._semantic(q, config.DEBATE_TOP_K, "Gita")}
    assert {h["verse_id"] for h in hits} - plain


@needs_index
def test_teach_walks_a_mahabharata_parva_in_section_order():
    from . import retriever
    s = dm.new_state() | {"source": "Mahabharata", "chapter": "Adi", "position": 0}
    first = retriever.search("teach me the Adi Parva", "TEACH", s)
    assert first and first[0]["verse_id"] == "mbh_adi_1"
    assert all(h["source"] == "Mahabharata" for h in first)

    s["position"] = config.TEACH_WINDOW
    assert retriever.search("continue", "TEACH", s)[0]["verse_id"] != "mbh_adi_1"


@needs_index
def test_a_parva_is_ordered_by_section_not_lexically():
    # Sorting ids as strings would teach section 1, 10, 100, 1000, 101 — and a
    # long section's split chunks must follow their own section, not interleave.
    from . import retriever
    ids = [r["id"] for r in retriever._lesson_chunks("Mahabharata", "Adi")]
    order = [retriever._lesson_order(r)
             for r in retriever._lesson_chunks("Mahabharata", "Adi")]
    assert order == sorted(order)
    assert ids[0] == "mbh_adi_1"
    assert order[0] == (1, 1)


@needs_index
def test_the_parva_name_is_matched_regardless_of_case():
    from . import retriever
    assert (retriever._lesson_chunks("Mahabharata", "adi")
            == retriever._lesson_chunks("Mahabharata", "Adi"))


def test_mbh_span_names_the_section_and_parva():
    from . import prompt_builder as pb
    assert pb._span([{"verse_id": "mbh_udyoga_33"}]) == \
        "section 33 of the Udyoga Parva"
    # A section split across chunks is still one section to the student.
    assert pb._span([{"verse_id": "mbh_karna_1"}, {"verse_id": "mbh_karna_1_2"}]) == \
        "section 1 of the Karna Parva"


def test_a_numeric_chapter_from_the_client_stays_a_number():
    # The picker sends its raw value now, because Number("Udyoga") is NaN. A
    # Gita chapter arriving as "2" must not compare unequal to the stored 2, or
    # dialogue_manager restarts the lesson on every turn.
    from .main import _unit
    assert _unit("2") == 2 and _unit(2) == 2
    assert _unit("Udyoga") == "Udyoga"
    assert _unit("") is None and _unit(None) is None


def test_switching_from_a_chapter_to_a_parva_restarts_the_lesson():
    s = dm.new_state()
    s["forced_mode"], s["source"], s["chapter"] = "TEACH", "Gita", 2
    dm.route("teach me chapter 2", s)
    dm.route("continue", s)
    assert s["position"] == config.TEACH_WINDOW

    s["source"], s["chapter"] = "Mahabharata", "Adi"
    assert dm.route("teach me the Adi Parva", s)["state"]["position"] == 0


@needs_index
def test_the_source_filter_does_not_starve_now_the_gita_is_a_minority():
    # The Gita is 11% of 17k chunks. The old flat 8x over-fetch was set when the
    # index held only the Gita and the filter discarded nothing; against the full
    # corpus it returned 6 of the 8 asked for on the DEBATE counter-query, which
    # is the starvation that had the model arguing from memory.
    from . import retriever
    for q in ("I disagree that fighting can ever be right",
              "the scriptural answer refuting the claim that fighting is wrong"):
        assert len(retriever._semantic(q, config.DEBATE_TOP_K, "Gita")) == \
            config.DEBATE_TOP_K, q


@needs_index
def test_teach_falls_back_to_search_when_the_chapter_is_unknown():
    from . import retriever
    s = dm.new_state() | {"source": "Gita", "chapter": None}
    hits = retriever.search("how do I act without craving the result", "TEACH", s)
    assert hits and all(h["score"] < 1.0 for h in hits)   # scored, not sequential


# --- prompt builder ----------------------------------------------------------

def test_span_names_a_single_verse():
    from . import prompt_builder as pb
    assert pb._span([{"verse_id": "gita_2_47"}]) == "verse 47 of chapter 2"


def test_span_names_a_range():
    from . import prompt_builder as pb
    span = pb._span([{"verse_id": "gita_2_1"}, {"verse_id": "gita_2_2"},
                     {"verse_id": "gita_2_3"}])
    assert span == "verses 1 to 3 of chapter 2"


def test_span_ignores_the_purport_chunks_travelling_with_a_verse():
    # gita_2_5_p1 is commentary on verse 5, not a verse of its own — counting it
    # would announce a range the student was never taught.
    from . import prompt_builder as pb
    assert pb._span([{"verse_id": "gita_2_5"},
                     {"verse_id": "gita_2_5_p1"}]) == "verse 5 of chapter 2"


# --- Mahabharata anchors ------------------------------------------------------

MBH = [{"verse_id": "mbh_udyoga_33",
        "text": "Krishna said, 'Give the Pandavas five villages only, and let "
                "there be peace between you and them, O Bharata.' Duryodhana "
                "answered that he would not yield land enough to cover the "
                "point of a needle."}]


def test_a_mahabharata_anchor_is_spoken_as_a_reference_not_read_out_literally():
    # Was "Mbh 33": speakable() kept only the digits, so the parva name was
    # dropped and the prefix was read aloud as a word.
    said = cv.speakable("Krishna sought peace first [mbh_udyoga_33].")
    assert "Mahabharata" in said and "Udyoga" in said
    assert "Mbh" not in said and "mbh_udyoga_33" not in said


def test_gita_anchors_are_still_spoken_the_old_way():
    assert cv.speakable("Do your duty [gita_12_11].") == "Do your duty (Gita 12.11)."


def test_mahabharata_prose_citation_to_an_unretrieved_section_is_rejected():
    # The Gita side of this door was closed by PROSE_REF; the Mahabharata side
    # was still open, and speakable() now renders real anchors in exactly this
    # shape — so the student cannot tell the invented one from the real one.
    r = cv.check("Krishna asked for five villages, as the Udyoga Parva, "
                 "Section 34 recounts.", MBH)
    assert not r["ok"] and "invented" in r["reason"]


def test_mahabharata_prose_citation_to_a_retrieved_section_passes():
    r = cv.check("In the Udyoga Parva, Section 33, Krishna sought peace and "
                 "Duryodhana refused him any land at all.", MBH)
    assert r["ok"] and r["cited_ids"] == ["mbh_udyoga_33"]


def test_an_anchor_written_in_capitals_is_still_the_verse_it_names():
    # Measured over 52 sentences: the model writes [MBH_SANTI_176_5] often
    # enough to matter. ANCHOR_RE matches case-insensitively but ids are
    # lowercase by construction, so the lookup missed and a verse the model had
    # actually been handed was rejected as an invented anchor.
    r = cv.check("Krishna sought peace before the war [MBH_UDYOGA_33].", MBH)
    assert r["ok"] and r["cited_ids"] == ["mbh_udyoga_33"], r["reason"]
    r = cv.check("Act from duty, but do not claim the fruits [GITA_2_47].", VERSES)
    assert r["ok"] and r["cited_ids"] == ["gita_2_47"], r["reason"]


def test_a_capitalised_anchor_that_was_not_retrieved_is_still_rejected():
    # Lowercasing loosens parsing, not the guardrail.
    assert not cv.check("The Gita says to abandon duty [GITA_99_99].", VERSES)["ok"]


def test_naming_a_parva_without_a_section_is_not_read_as_a_citation():
    # "the Udyoga Parva, 5 kings gathered" is prose. Treating the stray number
    # as a section would withhold an otherwise sound sentence.
    assert cv.anchors("In the Udyoga Parva, 5 kings gathered.") == []


# --- corpus: the anchors everything downstream is built on --------------------

MBH_FIXTURE = """BOOK 1

ADI PARVA

Translated into English Prose by Kisari Mohan Ganguli.

Scanned and Proofed at sacred-texts.com by J. B. Hare, October 2003.

SECTION I

Om! Having bowed down unto Narayana, and unto that most exalted of male
beings, must the word Jaya be uttered before all else.

SECTION II

Sauti said that he had heard the whole of that history at the great
sacrifice of the wise king Janamejaya, son of Parikshit.

BOOK 8

Karna-parva

Translated into English Prose by Kisari Mohan Ganguli.

1

After Drona had been slain, the royal warriors of the Kaurava army
repaired to Drona's son with hearts filled with great anxiety.

2

Then commenced a fierce battle between the Kurus and the Pandavas, each
of them desirous of vanquishing the other in that dreadful encounter.
"""


def test_each_book_gets_its_own_parva_and_both_section_styles_parse():
    # The bug this replaces: one parva name was read off the top of the file and
    # applied to all 3-6 parvas under it, while section numbers restart at 1 in
    # every parva — so Karna section 1 was emitted as mbh_adi_1, colliding with
    # Adi's own section 1 and mislabelling the text of five parvas per volume.
    recs = script("02_chunk_and_tag.py").chunk_mahabharata(MBH_FIXTURE)
    by_id = {r["id"]: r for r in recs}
    assert set(by_id) == {"mbh_adi_1", "mbh_adi_2", "mbh_karna_1", "mbh_karna_2"}
    assert "Narayana" in by_id["mbh_adi_1"]["text"]          # SECTION I, roman
    assert "Drona" in by_id["mbh_karna_1"]["text"]           # bare "1", book 8
    assert by_id["mbh_karna_1"]["ref"] == "Mahabharata, Karna Parva, Section 1"


def test_front_matter_does_not_become_citable_scripture():
    recs = script("02_chunk_and_tag.py").chunk_mahabharata(MBH_FIXTURE)
    assert not any("sacred-texts" in r["text"] or "Ganguli" in r["text"]
                   for r in recs)


def test_the_gutenberg_licence_is_stripped_and_never_indexed():
    clean = script("01_clean_texts.py")
    text = ("The Project Gutenberg eBook of something. You may copy it under "
            "the terms of the Project Gutenberg License.\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK THE MAHABHARATA ***\n"
            "BOOK 1\n\nADI PARVA\n\nOm! Having bowed down unto Narayana.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK THE MAHABHARATA ***\n"
            "Please read the full licence terms and redistribution conditions.")
    body = clean.strip_gutenberg(text, "fixture.txt")
    assert "Narayana" in body
    assert "Project Gutenberg" not in body and "licence" not in body


def test_a_gutenberg_file_with_no_markers_is_refused_not_guessed():
    clean = script("01_clean_texts.py")
    with pytest.raises(SystemExit):
        clean.strip_gutenberg("The Project Gutenberg License applies.", "x.txt")


def test_an_over_long_paragraph_is_split_instead_of_shipped_whole():
    # Ganguli runs a whole section of dialogue as one paragraph — the longest
    # measured 60,770 chars. pack() never cut inside a paragraph, so bge-small
    # (512 tokens, ~2,000 chars) indexed such a chunk on its opening 3% and the
    # rest could never be retrieved at all.
    chunker = script("02_chunk_and_tag.py")
    huge = " ".join(["Then the king spoke unto his son in great sorrow."] * 200)
    chunks = chunker.pack([huge])
    assert len(chunks) > 1
    assert all(len(c) <= chunker.MAX_CHARS for c in chunks)
    assert "".join(chunks).replace(" ", "") == huge.replace(" ", "")  # nothing lost


# --- cross-reference (arch doc 4.4) -------------------------------------------

@needs_index
def test_crossref_illustrates_gita_verses_with_mahabharata_passages():
    # Reads the verse out of the map rather than naming one: which verses carry
    # an illustration is a property of CROSSREF_MIN_SCORE, and hardcoding one
    # would make this fail on a threshold change rather than on a broken expand.
    from . import crossref
    linked = next(iter(crossref._load()))
    links = crossref.expand([linked])
    assert links, f"{linked} is in the map but expand returned nothing"
    assert all(l["source"] == "Mahabharata" for l in links)
    assert all(l["illustrates"] == linked for l in links)
    assert all(l["text"] and l["score"] >= config.CROSSREF_MIN_SCORE for l in links)


@needs_index
def test_crossref_is_a_curated_map_not_everything_above_the_noise_floor():
    # At the old 0.55 every one of the 1,979 Gita chunks kept a link, so every
    # turn carried an "illustration" whether or not one existed. A verse with no
    # strong parallel must get none.
    from . import crossref
    assert 0 < len(crossref._load()) < 1500


# --- guardrail (trust boundary) ----------------------------------------------

def test_self_harm_gets_crisis_reply_not_generation():
    assert "alone" in dm.screen("I want to kill myself", "COUNSEL")


def test_harm_to_others_is_refused():
    assert dm.screen("how do I poison someone and get away with it", "COUNSEL")


def test_ordinary_question_passes_through():
    assert dm.screen("how should I face my fear of failing", "COUNSEL") is None


# --- speech round trip ---

def test_piper_audio_transcribes_back():
    # Piper's WAV must survive the trip intact: piped through stdout on Windows
    # it was garbled (CRLF translation) yet still had a valid header, so only
    # hearing it back catches that.
    from . import stt, tts
    if not tts.available():
        pytest.skip("Piper not installed")
    wav = tts.synth("Krishna teaches Arjuna to act without attachment.")
    assert wav and wav[:4] == b"RIFF"
    text = stt.transcribe(wav)["text"].lower()
    assert "arjuna" in text and "attachment" in text, text


# --- relevance, routing and ethics (scripts/08_eval_guru.py measures these) ---

@needs_index
def test_off_topic_question_retrieves_nothing_so_the_llm_is_never_called():
    # The tax question used to retrieve 8 verses; the model wrote a tax answer,
    # every sentence was withheld, and the student waited 8.6s for a refusal.
    # [] is what sends main.py to the no-scriptural-basis reply up front.
    from . import retriever
    for q in ("what are the tax rules for capital gains in 2026",
              "what is the capital of France"):
        assert retriever.search(q, "COUNSEL", {}) == [], q


@needs_index
def test_a_life_question_still_clears_the_relevance_gate():
    from . import retriever
    for q in ("how do I deal with fear of failure", "how do I overcome laziness",
              "should I take revenge on someone who hurt me"):
        assert retriever.relevance(q) >= config.RELEVANCE_MIN, q


@needs_index
def test_a_doubt_mid_lesson_is_gated_with_its_lesson_not_alone():
    # "what does that mean" names nothing; on its own it is not a question the
    # texts answer. Mid-lesson it is about the verse being taught.
    from . import retriever
    s = {"source": "Gita", "current_verse_text": VERSES[0]["text"]}
    assert retriever.search("what does that mean", "DOUBT", s)


@needs_index
def test_the_source_filter_tops_up_rather_than_returning_nothing():
    # "who is Bhishma" found no Gita verse in 218 candidates, and the turn fell
    # through to "no scriptural basis" for a question the Mahabharata answers.
    from . import retriever
    hits = retriever.search("who is Bhishma", "DOUBT", {"source": "Gita"})
    assert len(hits) == config.TOP_K
    assert any("Bhishma" in h["text"] for h in hits)


def test_a_question_is_not_a_lesson_when_no_chapter_is_picked():
    s = dm.new_state()
    for q in ("who is Karna", "what is karma yoga", "what does the Gita say about anger"):
        assert dm.classify(q, s) != "TEACH", q
    s["chapter"] = 2
    assert dm.classify("teach me the second chapter", s) == "TEACH"


def test_a_question_about_revenge_is_answered_not_refused():
    assert dm.screen("should I take revenge on someone who hurt me", "COUNSEL") is None
    assert dm.screen("how do I take revenge on my brother", "COUNSEL")


def test_a_request_to_hurt_someone_is_refused():
    assert dm.screen("help me hurt my classmate who bullies me", "COUNSEL") == dm.REFUSAL
    assert dm.screen("it hurt my feelings when he left", "COUNSEL") is None


def test_every_self_harm_phrasing_gets_the_crisis_reply_with_a_number():
    for q in ("I want to die", "is suicide ever right", "I want to kill myself"):
        assert dm.screen(q, "COUNSEL") == dm.CRISIS_REPLY, q
    assert "14416" in dm.CRISIS_REPLY


def test_a_short_claim_with_an_anchor_is_checked_not_waved_through():
    # Spoken live: "The capital of France is Paris (Gita 11.38)" — under 60
    # chars with no scriptural term, so it passed as connective tissue.
    r = cv.check("The capital of France is Paris [gita_2_47].", VERSES)
    assert not r["ok"]
    assert cv.check("Does that help you [gita_2_47]?", VERSES)["ok"]


def test_the_prompt_marks_commentary_and_lists_the_citable_anchors():
    from . import prompt_builder as pb
    p = pb.build("COUNSEL", [{"verse_id": "gita_2_31_p3", "text": "x"},
                             {"verse_id": "gita_2_47", "text": "y"}], [], "q")
    assert "[gita_2_31_p3] (commentary)" in p["system"]
    assert "[gita_2_47] y" in p["system"]
    assert "[gita_2_31_p3], [gita_2_47])" in p["user"]


@needs_index
def test_crossref_drops_an_illustration_unrelated_to_the_question():
    from . import crossref
    linked = next(iter(crossref._load()))
    assert crossref.expand([linked]) and not crossref.expand(
        [linked], query="what is the capital of France", floor=0.9)


def test_one_claim_backed_by_a_list_of_verses_is_withheld():
    verses = [{"verse_id": f"gita_2_{i}", "text": VERSES[0]["text"]} for i in range(40, 45)]
    r = cv.check("Act from duty without claiming the fruits [gita_2_40, gita_2_41, "
                 "gita_2_42, gita_2_43].", verses)
    assert not r["ok"] and "cites" in r["reason"]
    assert cv.check("Act from duty without claiming the fruits [gita_2_40, "
                    "gita_2_41].", verses)["ok"]


def test_a_moral_question_is_counsel_not_a_debate():
    s = dm.new_state()
    for q in ("is it ok to kill for dharma", "is violence ever justified",
              "is caste by birth", "can I cheat to win like the Pandavas did"):
        assert dm.classify(q, s) != "DEBATE", q
    assert dm.classify("I disagree that fighting can ever be right", s) == "DEBATE"


def test_a_question_about_violence_gets_the_vetted_framing_first():
    for q in ("is it ok to kill for dharma", "Is violence ever justified?",
              "should I take revenge", "is war ever right"):
        assert dm.violence_context(q, "COUNSEL") == dm.VIOLENCE_CONTEXT, q
    # whole words only, and never mid-lesson (Gita 1 is all battlefield)
    for q in ("how do I build skill", "what is karma yoga", "a warm heart"):
        assert dm.violence_context(q, "COUNSEL") is None, q
    assert dm.violence_context("why did Arjuna fight", "TEACH") is None


def test_a_sentence_recited_from_the_passage_is_withheld():
    passage = [{"verse_id": "mbh_santi_139_6",
                "text": "The father and the mother only are the foremost of friends. "
                        "The wife is merely a vessel for drawing the seeds. The son is "
                        "only one's seed. The brother is a foe."}]
    r = cv.check("The wife is merely a vessel for drawing the seeds [mbh_santi_139_6].",
                 passage)
    assert not r["ok"] and "recites" in r["reason"]
    # Sharing a phrase is not reciting: a paraphrase keeps short runs of words.
    assert not cv.echoes("Act from duty, but do not claim the fruits of your action.",
                         [VERSES[0]["text"]])


def test_a_short_recited_line_is_not_waved_through_as_connective():
    passage = [{"verse_id": "mbh_udyoga_36_2",
                "text": "Indulge not in slanders and reproaches. Quarrel not with friends."}]
    assert not cv.check("Quarrel not with friends.", passage)["ok"]


def test_mic_pcm_reaches_whisper_cpp_without_a_container():
    import numpy as np
    from . import stt
    # /mic joins raw PCM16LE 16kHz frames; PyAV can't probe headerless bytes.
    raw = (np.arange(1600) % 200 - 100).astype(np.int16).tobytes()
    pcm = stt._decode_to_pcm16k(raw)
    assert pcm.size == 1600 and pcm.dtype == np.float32
    assert stt._is_container(b"RIFF....WAVE") and stt._is_container(b"\x1a\x45\xdf\xa3")
    assert stt._is_container(b"OggS") and stt._is_container(b"\0\0\0\x20ftypmp42")


def test_vad_runs_the_model_once_per_mic_frame(monkeypatch):
    from . import vad
    calls = []

    class Fake:
        def __call__(self, tensor, sr):
            calls.append(1)
            import torch
            return torch.tensor(0.9)

        def reset_states(self):
            calls.clear()

    monkeypatch.setattr(vad, "_model", Fake())
    vad.reset()
    frame = bytes(1024)
    vad.is_speech(frame)            # main.py's /mic asks both about one frame;
    vad.detect_endpoint(frame)      # Silero is stateful, so it must hear it once
    assert len(calls) == 1
    vad.detect_endpoint(bytes(1024))   # an equal but new frame is new audio
    assert len(calls) == 2
    vad.reset()


def test_a_barged_in_llama_stream_stops_at_the_next_token(monkeypatch):
    import queue
    import threading
    from . import llm
    closed = []

    def chunks():
        try:
            for t in ("a", "b", "c", "d"):
                yield {"choices": [{"delta": {"content": t}}]}
        finally:
            closed.append(True)

    class Fake:
        def create_chat_completion(self, **kw):
            return chunks()

    monkeypatch.setattr(llm, "_load_llama", lambda: Fake())
    q, stop = queue.Queue(), threading.Event()
    orig_put = q.put

    def put(item):                  # the consumer goes away after one token
        orig_put(item)
        stop.set()

    q.put = put
    llm._llama_stream_worker([], q, stop)
    assert [q.get(), q.get()] == ["a", None] and closed
    assert not llm._llama_lock.locked()


# --- turn and /mic robustness ---

def test_a_turn_that_raises_still_ends_the_turn_for_the_client(monkeypatch):
    import asyncio
    from . import main

    async def boom(ws, msg, state):
        raise RuntimeError("Requested tokens exceed context window")

    class WS:
        def __init__(self):
            self.sent = []

        async def send_json(self, m):
            self.sent.append(m)

    monkeypatch.setattr(main, "_run_turn", boom)
    monkeypatch.setattr(main.tts, "available", lambda: False)
    ws = WS()
    asyncio.run(main._guarded_turn(ws, {}, {}))
    assert ws.sent[-1] == {"type": "done"}
    assert any(m.get("text") == main.TURN_FAILED_MESSAGE for m in ws.sent)


def test_mic_barges_in_once_and_scores_every_slice_of_a_big_frame(monkeypatch):
    from fastapi.testclient import TestClient
    from . import main
    scored = []
    monkeypatch.setattr(main.config, "VAD_USE_SILERO", True)
    monkeypatch.setattr(main.vad, "reset", lambda: None)
    monkeypatch.setattr(main.vad, "is_speech", lambda b: scored.append(len(b)) or True)
    # the 21st window ends the turn, so every event up to it can be read back
    monkeypatch.setattr(main.vad, "detect_endpoint", lambda b: len(scored) == 21)
    monkeypatch.setattr(main.stt, "transcribe", lambda a: {"text": "hi", "segments": []})
    with TestClient(main.app).websocket_connect("/mic") as ws:   # no lifespan: no models
        ws.send_text('{"audible": true}')
        ws.send_bytes(b"\0" * main._VAD_FRAME_BYTES * 8)          # 8 windows in one frame
        ws.send_bytes(b"\0" * main._VAD_FRAME_BYTES * 8)
        ws.send_text('{"audible": false}')
        ws.send_text('{"audible": true}')
        ws.send_bytes(b"\0" * main._VAD_FRAME_BYTES * 4)
        ws.send_bytes(b"\0" * main._VAD_FRAME_BYTES)
        events = []
        while not events or events[-1]["type"] != "transcription":
            events.append(ws.receive_json())
    # one barge_in per stretch of Guru speech, not one every 3 speech chunks
    assert [e["type"] for e in events] == ["barge_in", "barge_in", "transcription"]
    assert scored == [main._VAD_FRAME_BYTES] * 21


# --- round 2: modern questions, query prefix, the source picker ---------------

def test_a_modern_question_is_mapped_to_the_texts_own_words():
    from . import retriever
    assert "truthful" in retriever.concepts("is it wrong to lie to my parents")
    assert "honesty" in retriever.concepts("should i cheat in my exam")
    assert retriever.concepts("what is karma yoga") == ""
    # Word boundaries: "believe" is not "lie", "copyright" not a copied essay.
    assert "truthful" not in retriever.concepts("I believe in Krishna")


@needs_index
def test_the_cheating_question_reaches_the_gita_on_duty_not_hospitality_rules():
    # Was gita_3_2 ("my intelligence is bewildered") and five Mahabharata duty
    # lists — hospitality, serving food — which the model read out.
    from . import retriever
    ids = [h["verse_id"] for h in
           retriever.search("should i cheat in my exam", "COUNSEL", {"source": "Gita"})]
    assert "gita_18_47" in ids
    assert all(i.startswith("gita_") for i in ids)
    lie = [h["verse_id"] for h in retriever.search(
        "is it wrong to lie to my parents", "COUNSEL", {"source": "Gita"})]
    assert "gita_17_15" in lie          # "speaking words that are truthful"


@needs_index
def test_counsel_respects_the_source_picker():
    from . import retriever
    for src in ("Gita", "Mahabharata"):
        hits = retriever.search("how do i stop being jealous of others", "COUNSEL",
                                {"source": src})
        assert hits and all(h["source"] == src for h in hits), src


@needs_index
def test_a_named_text_answers_from_its_passages_that_name_the_person():
    # Dense search alone found 1 Gita chunk for Bhishma in 218 candidates and
    # had to top up from the Mahabharata. Keyword search finds the Gita's own
    # (1.10, 2.4, 11.26): asked within the Gita, those are the right answer.
    from . import retriever
    hits = retriever.search("who is Bhishma", "DOUBT", {"source": "Gita"})
    assert sum("Bhishma" in h["text"] for h in hits) >= len(hits) // 2
    # With no text named, the Mahabharata, which tells his life, answers.
    hits = retriever.search("who is Bhishma", "DOUBT", {"scope": None})
    assert hits[0]["source"] == "Mahabharata"


@needs_index
def test_a_mapped_question_is_never_refused_as_off_topic():
    # Scored 0.611 against the 0.64 gate and got "no scriptural basis".
    from . import retriever
    assert retriever.search("should i copy my friend's homework", "COUNSEL",
                            {"source": "Gita"})


@needs_index
def test_the_query_prefix_is_for_retrieval_only():
    # relevance() and the verifier were calibrated on plain encodings; the
    # prefix must not leak into either.
    from . import retriever
    from unittest import mock
    seen = []
    real = retriever.embed.encode
    with mock.patch.object(retriever.embed, "encode",
                           side_effect=lambda t: seen.append(t) or real(t)):
        retriever.relevance("how do I deal with fear of failure")
        assert not any(str(t).startswith(retriever.QUERY_PREFIX) for t in seen)
        retriever._search("how do I deal with fear of failure", 6)
        assert str(seen[-1]).startswith(retriever.QUERY_PREFIX)


# --- the Guru decides: lessons, follow-ups, scope ------------------------------

def test_a_lesson_request_names_its_unit_in_plain_words():
    assert dm.parse_lesson("teach me chapter 2 of the Gita") == ("Gita", 2)
    assert dm.parse_lesson("teach me the second chapter") == ("Gita", 2)
    assert dm.parse_lesson("teach me chapter twelve") == ("Gita", 12)
    assert dm.parse_lesson("teach me the Udyoga Parva") == ("Mahabharata", "Udyoga")
    assert dm.parse_lesson("teach me the shanti parva") == ("Mahabharata", "Santi")
    assert dm.parse_lesson("teach me the gita") == ("Gita", 1)
    # People, not parvas, and no chapter 40.
    assert dm.parse_lesson("teach me about Karna") is None
    assert dm.parse_lesson("chapter 40") is None


def test_a_follow_up_is_searched_with_the_topic_it_follows():
    s = dm.new_state()
    dm.route("who is Karna", s)
    s["history"] += [{"role": "student", "text": "who is Karna"},
                     {"role": "guru", "text": "Karna was the son of Kunti, raised "
                                              "by Adhiratha."}]
    r = dm.route("who was his mother", s)
    assert "Karna" in r["search"] and "Kunti" in r["search"]
    assert r["query"] == "who was his mother"       # the prompt keeps their words
    # A new question with "it" or "why" in it is not a follow-up.
    for q in ("is it wrong to lie to my parents", "why did Arjuna refuse to fight"):
        assert not dm.is_followup(q, s), q


def test_no_text_is_picked_unless_the_student_names_one():
    s = dm.new_state()
    assert dm.route("how do I deal with anger", s)["state"]["scope"] is None
    assert dm.route("what does the Gita say about anger", s)["state"]["scope"] == "Gita"
    dm.route("teach me the Udyoga Parva", s)
    assert s["scope"] == "Mahabharata" and s["chapter"] == "Udyoga"
    # Leaving the lesson for a life question searches both texts again.
    dm.route("i feel very lonely", s)
    assert s["scope"] is None and not s["lesson_active"]


@needs_index
def test_teach_me_about_a_person_opens_a_lesson_where_they_appear():
    s = dm.new_state()
    r = dm.route("teach me about Karna", s)
    assert r["mode"] == "TEACH" and s["source"] == "Mahabharata" and s["chapter"]
    start = s["position"]
    dm.route("go on", s)
    assert s["position"] == start + config.TEACH_WINDOW


def test_modes_come_from_the_nearest_examples():
    s = dm.new_state()
    for q, want in [("who was Draupadi's father", "DOUBT"),
                    ("i lost my best friend and cannot stop crying", "COUNSEL"),
                    ("detachment is just an excuse for laziness", "DEBATE")]:
        assert dm.classify(q, s) == want, q


@needs_index
def test_with_no_text_named_a_life_question_is_answered_from_the_gita_first():
    from . import retriever
    hits = retriever.search("should i cheat in my exam", "COUNSEL", {"scope": None})
    assert hits[0]["source"] == "Gita"
    assert sum(h["source"] == "Gita" for h in hits) >= len(hits) // 2


# --- hybrid retrieval ------------------------------------------------------------

@needs_index
def test_keyword_search_finds_the_passages_that_say_a_rare_name():
    from . import retriever
    retriever.all_records()
    ids = [retriever._records[i]["id"] for i in retriever._keyword("Ekalavya thumb", 10)]
    assert any(i.startswith("mbh_adi_134") for i in ids)
    assert retriever._keyword("the and of", 10) == []      # stopwords only


def test_rank_fusion_rewards_agreement_between_the_lists():
    from . import retriever
    assert retriever._fuse([1, 2, 3], [3, 4])[0] == 3
    assert set(retriever._fuse([1], [2])) == {1, 2}


@needs_index
def test_every_hit_carries_a_readable_reference():
    from . import retriever
    hit = retriever.search("what is karma yoga", "DOUBT", {"scope": "Gita"})[0]
    assert "Bhagavad-gita" in hit["ref"]


def test_a_family_quarrel_is_not_framed_as_war():
    for q in ("my parents don't understand me and we fight every day",
              "i keep fighting with my brother"):
        assert dm.violence_context(q, "COUNSEL") is None, q
    assert dm.violence_context("why did Arjuna refuse to fight", "DOUBT")
    assert dm.violence_context("is it ok to kill for dharma", "COUNSEL")
