"""FastAPI orchestrator: the async loop tying the stages together (arch doc 4.10)."""
import asyncio
import json
import time
import traceback
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from . import (citation_verifier, config, crossref, dialogue_manager, embed, llm,
               nli, prompt_builder, retriever, stt, tts, vad)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every model before the first question, not during it.

    The first cold encode takes ~30s. Inside a turn that blocks the event loop
    long enough that the client's WebSocket keepalive times out and kills the
    connection — the turn never gets to answer. The LLM is the same story
    without the disconnect: seconds of cold load on the first thing the student
    asks, which is the one answer a demo is judged on.
    """
    await asyncio.to_thread(retriever.all_records)
    await asyncio.to_thread(embed.encode, "warm")
    await asyncio.to_thread(nli.contradicts, "warm", "warm")
    # Whisper too, for the same reason: it was the one model left loading inside
    # a turn, so the first press of the mic paid the cold load — and the mic is
    # how the device is meant to be used at all.
    await asyncio.to_thread(stt.model)
    await llm.warm()
    # Only relevant to a kiosk build (/mic below) — browser builds do their
    # own barge-in in JS and never touch this. Skipped otherwise so a laptop
    # dev session doesn't pay a torch.hub download for a model it never uses.
    if config.VAD_USE_SILERO:
        await asyncio.to_thread(vad._load_model)
    yield


app = FastAPI(title="Shastra Samvad", lifespan=lifespan)


@app.get("/")
async def ui():
    """The kiosk UI. Served from here so the page and API share one origin."""
    return FileResponse(config.ROOT / "frontend" / "kiosk.html")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "index": config.FAISS_INDEX.exists(),
        "ollama": await llm.health(),
        "model": config.LLM_MODEL,
        "whisper": stt.available(),
        "piper": tts.available(),
        # False until a Mahabharata corpus exists — crossref.expand then returns
        # [] on every turn, which is correct but otherwise invisible.
        "crossref": config.CROSSREF_MAP.exists(),
        "vad": config.VAD_USE_SILERO,
    }


@app.get("/texts")
async def texts():
    """Chapter / parva list for the pickers."""
    out: dict[str, dict] = {}
    for r in retriever.all_records():
        src = out.setdefault(r["source"], {"source": r["source"], "chapters": {}})
        if r["source"] == "Gita":
            key, order = r.get("chapter"), r.get("chapter")
        else:
            # By book number, not alphabetically: a reader picks the Adi Parva
            # to start at the beginning, and sorting by name opens with Adi,
            # Anusasana, Asramavasika — books 1, 13 and 15.
            key, order = r.get("parva"), r.get("book")
        if key is not None:
            src["chapters"].setdefault(key, order)
    return [
        {"source": s["source"],
         "chapters": [c for c, _ in sorted(s["chapters"].items(),
                                           key=lambda kv: (kv[1] is None, kv[1]))]}
        for s in out.values()
    ]


@app.get("/verse/{verse_id}")
async def verse(verse_id: str):
    rec = retriever.get(verse_id)
    if not rec:
        raise HTTPException(404, f"no verse {verse_id}")
    return rec


@app.post("/stt")
async def transcribe(audio: UploadFile):
    # Read bounded, not all-at-once: this is the network handing us bytes to
    # hold in memory, so the cap has to apply before the whole body exists.
    parts, total = [], 0
    while chunk := await audio.read(1 << 20):
        total += len(chunk)
        if total > config.MAX_AUDIO_BYTES:
            raise HTTPException(413, "audio too large")
        parts.append(chunk)
    if not total:
        raise HTTPException(400, "empty audio")
    return await asyncio.to_thread(stt.transcribe, b"".join(parts))


@app.post("/tts")
async def speak(payload: dict):
    wav = await asyncio.to_thread(tts.synth, payload.get("text", ""))
    if wav is None:
        return {"browser_tts": True}      # client speaks it with speechSynthesis
    return Response(wav, media_type="audio/wav")


# Sentence audio waiting to be collected over GET /tts/{id}, rather than
# base64'd into the WebSocket frame that announces the sentence. Inline, a
# 283-char sentence is ~0.9 MB on the wire and nothing reaches the student until
# Piper has finished synthesizing — which is the sentence-by-sentence streaming
# the latency budget assumes (arch doc 6) given away for a shortcut.
#
# ponytail: a dict in this process, not Redis or a temp dir. One backend serves
# one student; the audio is worthless the moment it has been played once.
_AUDIO_CACHE_SIZE = 32
_audio: OrderedDict[str, bytes | None] = OrderedDict()
_audio_ready: dict[str, asyncio.Event] = {}
# asyncio holds only a weak reference to a running task, so one that nothing
# else refers to can be collected mid-synthesis and the audio just never arrives.
_synth_tasks: set[asyncio.Task] = set()


async def _synth_into_cache(clip_id: str, text: str, ready: asyncio.Event) -> None:
    """Synthesize in the background so the sentence frame need not wait on it."""
    try:
        _audio[clip_id] = await asyncio.to_thread(tts.synth, text)
    except Exception:
        _audio[clip_id] = None            # the GET 404s; the turn carries on
    finally:
        # The event is passed in rather than looked up: eviction below may
        # already have taken this id out of the map.
        ready.set()
        while len(_audio) > _AUDIO_CACHE_SIZE:
            old, _ = _audio.popitem(last=False)
            evicted = _audio_ready.pop(old, None)
            if evicted:
                evicted.set()     # or a GET still waiting on it never returns


@app.get("/tts/{clip_id}")
async def clip(clip_id: str):
    ready = _audio_ready.get(clip_id)
    if ready is None:
        raise HTTPException(404, "no such clip")
    # The client can ask before Piper has finished — it is told the URL first on
    # purpose. Wait for the synthesis rather than 404 on the race.
    await ready.wait()
    wav = _audio.get(clip_id)
    if not wav:
        raise HTTPException(404, "no audio for that clip")
    return Response(wav, media_type="audio/wav")


def _unit(value):
    """The lesson unit: a Gita chapter number, or a Mahabharata parva name.

    Normalized here, once, because dialogue_manager compares (source, unit)
    against the lesson in progress to decide whether to restart it — and "2"
    arriving where 2 was stored would silently reopen chapter 2 at verse 1.
    """
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return value or None


async def _send_sentence(ws: WebSocket, text: str, cited_ids: list[str]) -> None:
    """Announce a sentence now; let Piper catch up behind it.

    Synthesis starts but is not awaited, so the sentence is on screen while
    Piper is still working and the client collects the audio from the URL.
    audio_url is None when Piper is absent — the client's signal to speak it
    with speechSynthesis instead.

    Every spoken line goes through here, including the refusal and the
    no-scriptural-basis message. Those used to be handed straight to the browser
    voice, so the one reply that matters most — the crisis reply — came out in a
    different voice from the rest of the Guru.
    """
    audio_url = None
    if tts.available():
        clip_id = uuid.uuid4().hex
        ready = _audio_ready[clip_id] = asyncio.Event()
        _audio[clip_id] = None
        task = asyncio.create_task(_synth_into_cache(clip_id, text, ready))
        _synth_tasks.add(task)
        task.add_done_callback(_synth_tasks.discard)
        audio_url = f"/tts/{clip_id}"
    await ws.send_json({"type": "sentence", "text": text,
                        "cited_ids": cited_ids, "audio_url": audio_url})


async def _run_turn(ws: WebSocket, msg: dict, state: dict) -> None:
    """One full turn: route -> retrieve -> prompt -> generate -> verify -> speak."""
    query = (msg.get("text") or "").strip()
    if not query:
        return
    t0 = time.perf_counter()
    log = {"query": query, "t": {}}
    try:
        await _turn(ws, msg, state, query, log, t0)
    finally:
        log["t"]["total"] = round(time.perf_counter() - t0, 3)
        _log_turn(log)


def _log_turn(row: dict) -> None:
    """One JSON line per turn, so real use can become eval rows. Never fails a turn."""
    if not config.TURN_LOG:
        return
    try:
        config.TURN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with config.TURN_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


async def _turn(ws: WebSocket, msg: dict, state: dict, query: str, log: dict,
                t0: float) -> None:
    def mark(stage: str) -> None:
        log["t"][stage] = round(time.perf_counter() - t0, 3)

    # The Guru picks the text, the lesson and the mode (dialogue_manager.route).
    # A client may still name a lesson unit or force a mode — the eval and old
    # kiosks do — but the kiosk no longer asks the student to.
    if msg.get("chapter"):
        state["source"] = msg.get("source") or state.get("source")
        state["chapter"] = _unit(msg.get("chapter"))
    state["forced_mode"] = msg.get("mode") if msg.get("mode") not in (None, "AUTO") else None

    routed = dialogue_manager.route(query, state)
    mode, state, search = routed["mode"], routed["state"], routed["search"]
    log["mode"], log["search"] = mode, search
    mark("route")
    await ws.send_json({"type": "mode", "mode": mode})

    refusal = dialogue_manager.screen(query, mode)
    if refusal:
        log["refused"] = True
        await ws.send_json({"type": "verses", "items": []})
        await _send_sentence(ws, refusal, [])
        await ws.send_json({"type": "citations", "ids": []})
        await ws.send_json({"type": "done", "refused": True})
        return

    verses = await asyncio.to_thread(retriever.search, search, mode, state)
    # An illustration must earn its place against the question, as the weakest
    # retrieved verse did. A lesson's verses are not scored, so it is exempt.
    lesson = mode == "TEACH" and verses and verses[0]["score"] == 1.0
    verses += await asyncio.to_thread(
        crossref.expand, [v["verse_id"] for v in verses], 2,
        None if lesson else search, min((v["score"] for v in verses), default=0.0)
    )
    log["verses"] = [v["verse_id"] for v in verses]
    mark("retrieve")
    await ws.send_json({"type": "verses", "items": verses})
    await ws.send_json(_route_message(mode, verses, lesson))

    if mode == "TEACH" and verses:
        state["current_verse_text"] = verses[0]["text"]

    if not verses:
        await _send_sentence(ws, config.NO_BASIS_MESSAGE, [])
        await ws.send_json({"type": "citations", "ids": []})
        await ws.send_json({"type": "done"})
        return

    prompt = prompt_builder.build(mode, verses, state["history"], query, state)

    # Spoken before the model starts, so it also lands as the first words.
    spoken, cited, withheld = [], [], []
    log["spoken"], log["withheld"] = spoken, withheld
    framing = dialogue_manager.violence_context(query, mode)
    if framing:
        await _send_sentence(ws, framing, [])
        spoken.append(framing)

    # ponytail: sentences are emitted, not raw tokens. The verifier gates each
    # sentence, so streaming tokens would put unverified claims on screen — the
    # one thing "no verse, no answer" exists to prevent. First sentence lands at
    # ~2s either way (arch doc 6), so nothing is lost but the typewriter effect.
    buffer = ""
    async for token in llm.generate(prompt):
        buffer += token
        done, buffer = citation_verifier.split_stream(buffer)
        for sentence in done:
            await _emit_sentence(ws, sentence, verses, spoken, cited, withheld)
            if spoken and "first" not in log["t"]:
                mark("first")

    # Whatever is left is only a sentence if the model finished it. Hitting
    # MAX_TOKENS mid-clause used to speak the stump — "Arjuna's attachment was
    # rooted in his concern both for" — which the verifier happily passed,
    # because a truncated true statement is still true.
    if buffer.strip().endswith((".", "!", "?", '."', ".'", '!"', '?"')):
        await _emit_sentence(ws, buffer, verses, spoken, cited, withheld)

    if not spoken:
        await _send_sentence(ws, config.NO_BASIS_MESSAGE, [])

    answer = " ".join(spoken) or config.NO_BASIS_MESSAGE
    state["history"] += [{"role": "student", "text": query},
                         {"role": "guru", "text": answer}]
    await ws.send_json({"type": "citations", "ids": cited})
    await ws.send_json({"type": "done"})


def _route_message(mode: str, verses: list[dict], lesson: bool) -> dict:
    """What the Guru chose, for the tag under its answer: the mode, the text
    most of the top passages come from ("both" when they split evenly), and
    for a lesson where it stands — "verses 3 to 4 of chapter 2"."""
    top = [v["source"] for v in verses if not v.get("illustrates")][:config.TOP_K]
    counts = {s: top.count(s) for s in set(top)}
    source = None
    if counts:
        best = max(counts, key=counts.get)
        source = "both" if list(counts.values()).count(counts[best]) > 1 else best
    return {"type": "route", "mode": mode, "source": source,
            "lesson": prompt_builder._span(verses) if lesson else None}


async def _emit_sentence(ws: WebSocket, sentence: str, verses: list[dict],
                         spoken: list[str], cited: list[str],
                         withheld: list | None = None) -> None:
    result = await asyncio.to_thread(citation_verifier.check, sentence, verses)
    if not result["ok"]:
        if withheld is not None:
            withheld.append(result["reason"])
        await ws.send_json({"type": "withheld", "text": sentence.strip(),
                            "reason": result["reason"]})
        return

    clean = citation_verifier.speakable(sentence)
    # A small model can lock into a loop and re-emit the same sentence until it
    # hits MAX_TOKENS. Measured on a DEBATE turn: phi4-mini produced one good
    # sentence and then six identical copies of the next, and the verifier
    # passed every copy — each one is supported, it is only the repetition that
    # is wrong, and nothing downstream of here can see that. Caught once, where
    # every sentence already passes through.
    if clean in spoken:
        return
    spoken.append(clean)
    for cid in result["cited_ids"]:
        if cid not in cited:
            cited.append(cid)
    await _send_sentence(ws, clean, result["cited_ids"])


TURN_FAILED_MESSAGE = "Forgive me, something went wrong on my side. Please ask again."


async def _guarded_turn(ws: WebSocket, msg: dict, state: dict) -> None:
    """A turn that raises must still end the turn for the client.

    Unguarded, the exception sat unretrieved on the task and no "done" was
    ever sent, so the kiosk waited forever (smoke_chat timed out at 300s when
    llama.cpp overflowed its context). Cancellation (barge-in) passes through.
    """
    try:
        await _run_turn(ws, msg, state)
    except (asyncio.CancelledError, WebSocketDisconnect):
        raise
    except Exception:
        traceback.print_exc()
        try:
            await _send_sentence(ws, TURN_FAILED_MESSAGE, [])
            await ws.send_json({"type": "citations", "ids": []})
            await ws.send_json({"type": "done"})
        except Exception:
            pass                      # socket already gone; nothing to tell


@app.websocket("/chat")
async def chat(ws: WebSocket):
    await ws.accept()
    state = dialogue_manager.new_state()
    turn: asyncio.Task | None = None
    try:
        while True:
            msg = await ws.receive_json()
            # Kiosk keepalive: confirms the connection is actually alive
            # rather than a socket the OS still thinks is open. Answered
            # before anything else so it never waits behind a turn in flight.
            if msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
                continue
            # Barge-in: the user talking over the Guru cancels generation mid-flight.
            if msg.get("type") == "interrupt":
                if turn and not turn.done():
                    turn.cancel()
                await ws.send_json({"type": "interrupted"})
                continue
            if msg.get("type") == "ask":
                if turn and not turn.done():
                    turn.cancel()
                turn = asyncio.create_task(_guarded_turn(ws, msg, state))
    except WebSocketDisconnect:
        pass
    finally:
        if turn and not turn.done():
            turn.cancel()


_VAD_FRAME_BYTES = 512 * 2       # PCM16: vad.py's 512-sample window


@app.websocket("/mic")
async def mic(ws: WebSocket):
    """Server-side VAD for a kiosk with no browser doing its own RMS barge-in
    (config.VAD_USE_SILERO — see vad.py). Binary frames are raw PCM16LE mono
    16kHz audio, 512 samples each — vad.py's trained chunk size, not
    negotiable per-call. Text frames are JSON control signals:
      {"audible": true/false}  — is the Guru currently speaking client-side,
                                  i.e. does a burst of speech now mean barge-in
      {"reset": true}          — client is starting a fresh turn; drop
                                  whatever audio/VAD state was accumulating
    """
    await ws.accept()
    if not config.VAD_USE_SILERO:
        # Nothing to serve: this endpoint exists to run a model the config
        # says isn't loaded. A generic close leaves the client guessing why;
        # 4000+ is the reserved-for-the-app range, so the client can tell
        # "config says use RMS instead" apart from a network failure.
        await ws.close(code=4000)
        return

    vad.reset()
    chunks: list[bytes] = []
    consecutive_speech = 0
    audible = False
    barged = False        # one barge_in per stretch of Guru speech, not one per 3 chunks

    def _reset_turn():
        nonlocal chunks, consecutive_speech, barged
        chunks = []
        consecutive_speech = 0
        barged = False
        vad.reset()

    try:
        while True:
            frame = await ws.receive()
            if frame["type"] == "websocket.disconnect":
                break

            raw = frame.get("bytes")
            if raw is not None:
                # vad.py scores exactly 512 samples and truncates anything
                # longer, so a client sending bigger frames lost most of its
                # audio to the VAD. Score every 512-sample slice instead.
                for i in range(0, len(raw), _VAD_FRAME_BYTES):
                    piece = raw[i:i + _VAD_FRAME_BYTES]
                    chunks.append(piece)
                    if vad.is_speech(piece):
                        consecutive_speech += 1
                        # Sustained, not a single chunk, the same reasoning as
                        # page.jsx's 12-consecutive-loud-frames RMS gate: one
                        # speech-probable 32ms chunk is noise, not a barge-in.
                        if consecutive_speech >= 3 and audible and not barged:
                            await ws.send_json({"type": "barge_in"})
                            barged = True
                    else:
                        consecutive_speech = 0

                    if vad.detect_endpoint(piece):
                        audio = b"".join(chunks)
                        result = await asyncio.to_thread(stt.transcribe, audio)
                        await ws.send_json({"type": "transcription", "text": result["text"]})
                        _reset_turn()
                continue

            text = frame.get("text")
            if text is None:
                continue
            try:
                signal = json.loads(text)
            except ValueError:
                continue
            if "audible" in signal:
                audible = bool(signal["audible"])
                barged = False            # a new stretch of speech may be barged once
            if signal.get("reset"):
                _reset_turn()
    except WebSocketDisconnect:
        pass
