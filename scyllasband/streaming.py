"""Speak a plan as packed targets, yielding audio as each target is ready.

Within a chain, the plan's sentences are read as one stream of phones, the way the model saw connected text in
training. Each synthesized target is a span of that stream from one silence to another, sized by the durations the
model predicts for its own delivery and speed:

- the first target of a request ends at the first sentence end past the trained minimum, so audio starts quickly (at a
  clause, else between words, only when the opening sentence is too long for one pass);
- every later target reaches as far toward the trained maximum as the text allows, ending at a sentence boundary, else
  at a clause, else between words;
- a paragraph or a new record ends a target once it is long enough, and a change of voice, language or delivery always
  does; a short remainder is never left on its own;
- a target over the trained maximum gives way to an earlier boundary before it is synthesized;
- on a v5 bundle no target holds fewer than ``Engine.min_target_phones`` phones while the passage has a neighbour for
  them to join: a sentence of a word or two is spoken in one pass with the next (the last one with the one before).

Every target gets the neighbouring phones as context, the last latent frames already spoken as its acoustic prefix, and
the preceding latents as the vocoder's left context, so the emitted pieces join into one continuous waveform with no
added pauses or crossfades.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import Any, Iterator, TextIO

import numpy as np

from .engine import Engine, Sentence, edge_silence
from .events import SILENCE, mark_sounded_pauses
from .planner import PlanChunk, SynthesisPlan


@dataclass
class StreamingEvent:
    type: str                                  # plan | chunk_started | audio_chunk | done
    chunk: PlanChunk | None = None
    audio: np.ndarray | None = None
    sample_rate: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_audio: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = dict(type=self.type, metadata=self.metadata)
        if self.chunk is not None:
            payload["chunk"] = self.chunk.to_dict()
        if self.sample_rate is not None:
            payload["sample_rate"] = self.sample_rate
        if self.audio is not None:
            payload["samples"] = int(self.audio.size)
            if include_audio:
                payload["audio"] = self.audio.tolist()
        return payload


@dataclass
class StreamOptions:
    steps: int = 4                 # the released bundles' defaults; ScyllasBandRuntime.stream_options reads them from the manifest
    sampler: str = "euler"
    speed: float = 1.0
    seed: int | None = None
    temperature: float = 1.0
    pause_ms: float = 0.0          # extra silence where the voice, language or delivery changes (and no carry-over there)
    style: str = "spoken"          # a speech style of the bundle (Engine.speech_styles; v5: spoken, rap)
    creak_rule: bool | None = None   # the bundle's creak rule (controls.creak_rule) on or off; None: the bundle's default
    edge_silence: bool | None = None   # the bundle's edge-silence rule (controls.edge_silence) on or off; None: its default
    timing_style: str | None = None    # a timing style of the bundle (controls.timing_styles); None or "default": its default


SENTENCE_END = frozenset({"<end_stmt>", "<end_question>", "<end_exclaim>", "<ellipsis>"})
CLAUSE_PAUSE = frozenset({"<pause_comma>", "<pause_semicolon>", "<pause_colon>", "<pause_dash>"})
WINDOW_PHONES = 200        # phones measured ahead to choose a target's end; past the trained maximum at any speed
FIRST_WINDOW_PHONES = 48   # the first target looks only this far ahead at first, so little text is phonemized early
SENTENCE_STOPS = ("sentence", "paragraph", "end")
FILL_SHARE = 0.5           # a later target prefers a sentence end in the upper half of the trained range
UNCOUNTED_PHONES = frozenset({"ˈ", "ˌ", "ː", "̃"})   # not phones for Engine.min_target_phones
JOIN_HOLD_MS = 40.0        # JoinBlend: the end of each target held back for the next decode's render of it
JOIN_FADE_MS = 20.0        # JoinBlend: the crossfade into that render, and the fade at the end of a passage


class JoinBlend:
    """Joins the targets of a passage for a decoder that takes pitch and noise. Such a decoder renders the last ~20 ms of
    every decode with a burst of noise, while the same samples decoded with frames after them are clean, and the next
    target's decode renders them anyway, as the end of its left context. So the last ``hold`` samples of each target are
    held back, and when the next target is decoded its render of them takes over: the held samples cross into it (equal
    power) over the first ``fade`` samples and the render plays for the rest, so the last hold - fade samples of a decode
    are never played. At the end of a passage, or where the next decode renders less of them than was held (less left
    context), the held samples fade out over ``fade`` samples (raised cosine) instead."""

    def __init__(self, hold: int, fade: int):
        self.hold, self.fade = int(hold), int(fade)
        self.held = np.zeros(0, np.float32)

    @classmethod
    def for_engine(cls, engine: Engine) -> "JoinBlend | None":
        """The blend for a stream of ``engine``'s speech decoder; None where that decoder takes no pitch."""
        if not engine.decoder_takes_pitch(engine.default_decoder):
            return None
        rate = int(engine.manifest["audio"]["sample_rate"])
        return cls(round(rate * JOIN_HOLD_MS / 1000), round(rate * JOIN_FADE_MS / 1000))

    @property
    def lead(self) -> int:
        """Samples of the previous target the next decode renders before its target (Engine.decode_with_lead)."""
        return int(self.held.size)

    def push(self, lead: np.ndarray, audio: np.ndarray) -> tuple[np.ndarray, int]:
        """(the samples to play, how many of them end the previous target) for a target's ``audio`` decoded with ``lead``,
        its decode's render of the held samples."""
        carried, out = int(self.held.size), []
        if carried:
            out.append(self._cross(np.asarray(lead, np.float32)) if lead.size >= carried else self._fade_out(self.held))
        keep = min(self.hold, audio.size)
        out.append(np.asarray(audio[:audio.size - keep], np.float32))
        self.held = np.array(audio[audio.size - keep:], np.float32)
        return np.concatenate(out), carried

    def finish(self) -> np.ndarray:
        """The held samples, faded out: the passage ends."""
        held, self.held = self.held, np.zeros(0, np.float32)
        return self._fade_out(held)

    def _cross(self, lead: np.ndarray) -> np.ndarray:
        count = self.held.size
        out = np.array(lead[lead.size - count:], np.float32)
        span = min(self.fade, count)
        angle = np.linspace(0.0, np.pi / 2, span)
        out[:span] = (self.held[:span] * np.cos(angle) + out[:span] * np.sin(angle)).astype(np.float32)
        return out

    def _fade_out(self, held: np.ndarray) -> np.ndarray:
        out = np.array(held, np.float32)
        span = min(self.fade, out.size)
        if span:
            out[out.size - span:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, span))).astype(np.float32)
        return out


def synthesize_plan_stream(engine: Engine, plan: SynthesisPlan, options: StreamOptions | None = None, *,
                           progress: TextIO | None = None) -> Iterator[StreamingEvent]:
    options = options or StreamOptions()
    sample_rate = int(engine.manifest["audio"]["sample_rate"])
    yield StreamingEvent(type="plan", metadata=plan.to_dict())
    started = time.perf_counter()
    first_audio_ms: float | None = None
    spoken = 0
    previous_chain: str | None = None
    chains = list(_chains(plan.chunks))
    streams = [_ChainStream(engine, chain) for chain in chains]
    for index in range(1, len(streams)):   # the same voice going on with a new delivery: one passage, no pause between
        if options.pause_ms <= 0 and _same_speaker(chains[index - 1][0], chains[index][0]):
            streams[index].previous, streams[index - 1].following = streams[index - 1], streams[index]
    tail: np.ndarray | None = None
    contour_tail: np.ndarray | None = None   # v5: the pitch contour rendered so far in this passage, for the predictor's prefix
    pitch_tail: np.ndarray | None = None     # the pitch of the frames in ``tail``, for a decoder that takes pitch
    mode = engine.speech_style(options.style)[0]   # the style's row, for the duration, pitch and flow graphs
    # The timing style whose duration graph times every target (None on a bundle that declares none); a style the bundle
    # does not have is refused here, before anything is spoken.
    timing = engine.timing_style(options.timing_style)[0]
    blend = JoinBlend.for_engine(engine)
    # The edge-silence rule: the request's opening silence is faded on its first target, its closing silence on its last.
    edges = (engine.edge_silence is not None and str(options.style or "spoken") in engine.edge_styles
             and (engine.edge_default if options.edge_silence is None else options.edge_silence))
    for chain, stream in zip(chains, streams):
        values, present, row, resolved = style_delivery(engine, options.style, chain[0])
        delivery = (values, present, resolved.get("pitch", 0.0), engine.style_pace(present, resolved.get("pace")))
        if stream.previous is None:   # a new voice or language, or a requested pause: nothing carries over
            tail = None
            contour_tail = None
            pitch_tail = None
        start = 0
        while True:
            end, sentence, durations = _next_target(engine, stream, start, spoken == 0, delivery, options.speed, row, mode, timing)
            chunk = stream.target_chunk(start, end)
            seed = None if options.seed is None else int(options.seed) + chunk.index
            yield StreamingEvent(type="chunk_started", chunk=chunk)
            _progress(progress, f"[scyllasband] {chunk.chunk_id} {chunk.voice}/{chunk.language}: {chunk.text[:80]}")
            rng = np.random.default_rng(seed)   # the target's noise: the pitch predictor's, the flow's, then the decoder's
            result = engine.synthesize_sentence(sentence, voice=chunk.voice, language=chunk.language, delivery=delivery,
                                                prefix=tail, steps=options.steps, sampler=options.sampler, speed=options.speed,
                                                noise_scale=options.temperature, rng=rng, durations=durations,
                                                voice_row=row, pitch_prefix=contour_tail, delivery_mode=mode,
                                                creak_rule=options.creak_rule)
            if result.contour is not None and engine.pitch_prefix_frames:
                joined_contour = result.contour if contour_tail is None else np.concatenate([contour_tail, result.contour], -1)
                contour_tail = joined_contour[:, -engine.pitch_prefix_frames:]
            rendered, audio = engine.decode_with_lead(result.latents, voice=chunk.voice, language=chunk.language, left=tail,
                                                  pitch=result.pitch, left_pitch=pitch_tail, rng=rng,
                                                  lead=blend.lead if blend is not None and tail is not None else 0)
            edged = None
            if edges and (spoken == 0 or (stream is streams[-1] and stream.at_end(end))):
                audio, lead, closing = edge_silence(audio, result.metadata["phones"], result.durations, lead=spoken == 0,
                                                    tail=stream is streams[-1] and stream.at_end(end), ramp=engine.edge_ramp,
                                                    hop=engine.decoder_rule(engine.default_decoder)[0])
                edged = dict(lead_samples=lead, tail_samples=closing)
            if previous_chain is not None and previous_chain != chunk.chain_id and options.pause_ms > 0:
                audio = np.concatenate([np.zeros(int(sample_rate * options.pause_ms / 1000), np.float32), audio])
            joined_at = None
            if blend is not None:   # the end of the previous target first, then this one's audio without its own end
                audio, carried = blend.push(rendered, audio)
                if stream.at_end(end) and stream.following is None:   # the passage ends: nothing is decoded after it
                    audio = np.concatenate([audio, blend.finish()])
                joined_at = dict(lead_samples=carried, held_samples=blend.lead)
            joined = result.latents if tail is None else np.concatenate([tail, result.latents], -1)
            tail = joined[:, -max(engine.prefix_frames, engine.decode_context):]
            if result.pitch is not None:
                joined_pitch = result.pitch if pitch_tail is None else np.concatenate([pitch_tail, result.pitch])
                pitch_tail = joined_pitch[-max(engine.prefix_frames, engine.decode_context):]
            previous_chain = chunk.chain_id
            spoken += 1
            if first_audio_ms is None:
                first_audio_ms = (time.perf_counter() - started) * 1000
            yield StreamingEvent(type="audio_chunk", chunk=chunk, audio=audio, sample_rate=sample_rate,
                                 metadata=dict(result.metadata, seed=seed, first_audio_ms=round(first_audio_ms, 1), delivery=resolved,
                                               **({} if timing is None else dict(timing_style=timing)),
                                               **({} if edged is None else dict(edge_silence=edged)),
                                               **({} if joined_at is None else dict(join=joined_at))))
            if stream.at_end(end):
                break
            start = end
    yield StreamingEvent(type="done", sample_rate=sample_rate,
                         metadata=dict(chunks=spoken, first_audio_ms=None if first_audio_ms is None else round(first_audio_ms, 1),
                                       elapsed_ms=round((time.perf_counter() - started) * 1000, 1)))


def style_delivery(engine: Engine, style: str | None, chunk: PlanChunk) -> tuple[np.ndarray, np.ndarray, int, dict[str, Any]]:
    """``Engine.delivery_inputs`` for a chunk spoken in ``style``. A style trained without intensity and pace (rap) gets
    neither, and a request that sets one is refused; its pitch shift stays. Where the bundle takes the pace of such a
    style as a scale of its durations (``controls.delivery.duration_pace_default`` whose scale has ``uncontrolled_styles``), a
    requested pace is accepted and stays in the resolved delivery; the graphs' slots are the same as without it.

    A further control the bundle lists languages for (``controls.delivery.layout``) is given only for speech in those: in
    another language a request that sets it is refused, and a default of the voice is left out of the graphs' input and
    of the resolved delivery. A style trained without controls refuses a request for it and leaves a default out."""
    values, present, row, resolved = engine.delivery_inputs(chunk.voice, chunk.delivery)
    request = chunk.delivery or {}
    controlled = engine.speech_style(style)[1]
    for name, (place, _, _) in engine.extra_controls.items():
        if name not in resolved:
            continue
        outside = not engine.control_given(name, chunk.language)
        if outside and request.get(name) is not None:
            raise ValueError(f"This model takes {name} only for {', '.join(engine.extra_languages[name])} speech; leave it unset for "
                             f"{chunk.language!r}")
        if outside or (not controlled and request.get(name) is None):
            values, present = values.copy(), present.copy()
            values[0, place], present[0, place] = 0.0, False
            del resolved[name]
    if controlled:
        return values, present, row, resolved
    given = [name for name in ("intensity", "pace", *engine.extra_controls) if request.get(name) is not None]
    paced = "pace" in given and engine.duration_pace_uncontrolled
    if paced:
        given.remove("pace")
        values = values.copy()
        values[0, 1] = engine.delivery_inputs(chunk.voice, None)[0][0, 1]
    if given:
        raise ValueError(f"Style {style!r} was trained without intensity and pace; leave {' and '.join(given)} unset "
                         "(a pitch shift is fine)")
    return values, np.zeros_like(present), row, dict(resolved, intensity=None, pace=resolved["pace"] if paced else None)


def _same_speaker(a: PlanChunk, b: PlanChunk) -> bool:
    return a.voice == b.voice and a.language == b.language


def _chains(chunks: list[PlanChunk]) -> Iterator[list[PlanChunk]]:
    """Consecutive plan sentences that share a chain."""
    group: list[PlanChunk] = []
    for chunk in chunks:
        if group and chunk.chain_id != group[-1].chain_id:
            yield group
            group = []
        group.append(chunk)
    if group:
        yield group


@dataclass
class _Piece:
    chunk: PlanChunk
    start: int                 # stream index of the sentence's leading silence
    end: int                   # stream index of its trailing silence
    word_phones: list[int]     # stream index of each word's first phone
    parts: int = 0             # targets that took part of the sentence so far


class _ChainStream:
    """One chain's sentences joined as connected text (one shared silence between sentences), phonemized only as far
    as the targets and their context need. ``cuts`` maps silences that can end a target to their kind: end, paragraph
    (a paragraph or record ends there), sentence, clause or word."""

    def __init__(self, engine: Engine, chunks: list[PlanChunk]):
        self.engine, self.chunks = engine, chunks
        self.phones: list[str] = []
        self.word_starts: list[int] = []
        self.cuts: dict[int, str] = {}
        self.min_pauses: set[int] = set()   # silences after a dash typed with no spaces around it
        self.pieces: list[_Piece] = []
        # The chains spoken just before and after this one by the same voice in the same language (only the delivery
        # changes): their text is context for this chain's targets, and the audio continues across the change.
        self.previous: _ChainStream | None = None
        self.following: _ChainStream | None = None

    @property
    def complete(self) -> bool:
        return len(self.pieces) == len(self.chunks)

    def extend(self, length: int) -> None:
        while len(self.phones) < length and not self.complete:
            self._append(self.chunks[len(self.pieces)])

    def extend_context(self, end: int) -> None:
        """Phonemize until ``reach`` context phones follow ``end`` (or the chain is complete)."""
        while not self.complete and sum(p != SILENCE for p in self.phones[end + 1:]) < self.engine.context_phones:
            self._append(self.chunks[len(self.pieces)])

    def at_end(self, index: int) -> bool:
        self.extend(index + 2)
        return self.complete and index == len(self.phones) - 1

    def _append(self, chunk: PlanChunk) -> None:
        result = self.engine.phonemize(chunk.text, language=chunk.language)
        phones = list(result["phones"])
        if self.engine.pause_mark:
            # v5: every pause after punctuation inside the passage is marked sounded; the passage's last silence is not.
            more = len(self.pieces) < len(self.chunks) - 1 or self.following is not None
            phones, moved = mark_sounded_pauses(phones, last=more, mark=self.engine.pause_mark)
            result = dict(result, phones=phones, word_starts=[moved[j] for j in result["word_starts"]],
                          word_boundary_candidates=[moved[j] for j in result["word_boundary_candidates"]],
                          min_pause_phones=[moved[j] for j in result.get("min_pause_phones", ())])
        base = len(self.phones) - 1 if self.phones else 0
        if self.phones:
            previous = self.pieces[-1].chunk
            self.cuts[base] = "paragraph" if previous.paragraph_end or previous.record_index != chunk.record_index else "sentence"
            self.phones.extend(phones[1:])
        else:
            self.phones.extend(phones)
        first_word = base + next(j for j, phone in enumerate(phones) if phone != SILENCE)
        starts = [base + j for j in result["word_starts"]]
        self.word_starts.extend(([first_word] if self.pieces else []) + starts)
        candidates = set(result["word_boundary_candidates"])
        self.min_pauses.update(base + j for j in result.get("min_pause_phones", ()))
        for j in range(1, len(phones) - 1):
            if phones[j] == SILENCE:
                kind = ("sentence" if phones[j - 1] in SENTENCE_END else "clause" if phones[j - 1] in CLAUSE_PAUSE
                        else "word" if j in candidates else None)
                if kind:
                    self.cuts[base + j] = kind
        self.cuts[base + len(phones) - 1] = "end"
        self.pieces.append(_Piece(chunk, base, base + len(phones) - 1, [first_word, *starts]))

    def context_tail(self, count: int) -> list[int]:
        """The last ``count`` context phones of this chain (already spoken), reaching into the chains before it."""
        ids = self.engine.context_ids(self.phones)[-count:]
        if len(ids) < count and self.previous is not None:
            ids = self.previous.context_tail(count - len(ids)) + ids
        return ids

    def context_head(self, count: int) -> list[int]:
        """The first ``count`` context phones of this chain, phonemized only as far as needed, reaching into the next."""
        while not self.complete and sum(p != SILENCE for p in self.phones) < count:
            self._append(self.chunks[len(self.pieces)])
        ids = self.engine.context_ids(self.phones)[:count]
        if len(ids) < count and self.following is not None:
            ids = ids + self.following.context_head(count - len(ids))
        return ids

    def sentence(self, start: int, end: int) -> Sentence:
        """The target ``[start, end]`` (silence to silence) with its context."""
        reach = self.engine.context_phones
        self.extend_context(end)
        first_word = next(i for i in range(start, end + 1) if self.phones[i] != SILENCE)
        word_starts = [w - start for w in self.word_starts if start < w <= end and w != first_word]
        before = self.engine.context_ids(self.phones[max(0, start - 3 * reach):start])[-reach:]
        if len(before) < reach and self.previous is not None:
            before = self.previous.context_tail(reach - len(before)) + before
        after = self.engine.context_ids(self.phones[end + 1:end + 1 + 3 * reach])[:reach]
        if len(after) < reach and self.following is not None:
            after = after + self.following.context_head(reach - len(after))
        opens = [0] if start == 0 or self.cuts.get(start) in SENTENCE_STOPS else []
        return Sentence(phones=self.phones[start:end + 1], word_starts=word_starts, before_ids=before, after_ids=after,
                        min_pauses=[i - start for i in sorted(self.min_pauses) if start < i <= end],
                        sentence_starts=opens + [i - start for i in range(start + 1, end) if self.cuts.get(i) in SENTENCE_STOPS])

    def spoken_phones(self, start: int, end: int | None = None) -> int:
        """Phones between two stream positions, stress and length marks and <tokens> not counted."""
        return sum(1 for phone in self.phones[start:end] if not phone.startswith("<") and phone not in UNCOUNTED_PHONES)

    def short_rest(self, index: int, least: int) -> bool:
        """Whether fewer than ``least`` phones are left in the chain after the silence ``index`` (and some are)."""
        while not self.complete and self.spoken_phones(index) < least:
            self._append(self.chunks[len(self.pieces)])
        return 0 < self.spoken_phones(index) < least

    def target_chunk(self, start: int, end: int) -> PlanChunk:
        """A plan chunk describing the target: its sentences' ids and text (part of a sentence gets ``id.n``)."""
        labels, texts = [], []
        pieces = [p for p in self.pieces if p.start < end and p.end > start]
        for piece in pieces:
            words = piece.chunk.text.split()
            inside = [i for i, w in enumerate(piece.word_phones) if start < w < end]
            if len(inside) == len(piece.word_phones):
                labels.append(piece.chunk.chunk_id)
                texts.append(piece.chunk.text)
                continue
            piece.parts += 1
            labels.append(f"{piece.chunk.chunk_id}.{piece.parts}")
            if len(words) == len(piece.word_phones):
                texts.append(" ".join(words[inside[0]:inside[-1] + 1]) if inside else "")
            else:                       # the text's words do not line up with the G2P's: share them out evenly
                share = len(words) / max(1, len(piece.word_phones))
                texts.append(" ".join(words[round(inside[0] * share):round((inside[-1] + 1) * share)]) if inside else "")
        chunk_id = labels[0] if len(labels) == 1 else f"{labels[0]}+{labels[-1]}"
        return replace(pieces[-1].chunk, chunk_id=chunk_id, text=" ".join(t for t in texts if t))


def _next_target(engine: Engine, stream: _ChainStream, start: int, first: bool,
                 delivery: tuple, speed: float, voice_row: int | None = None, style: int | None = None,
                 timing_style: str | None = None) -> tuple[int, Sentence, list[int]]:
    """The end of the next target, its sentence and durations. ``style``: the style row the durations are predicted for.
    ``timing_style``: the timing style whose duration graph predicts them (the bundle's default when not given)."""
    shortest, longest = engine.min_target_frames, engine.max_target_frames
    voice = engine.voice_index(stream.chunks[0].voice) if voice_row is None else int(voice_row)
    language = engine.language_index(stream.chunks[0].language)

    measured: dict[int, tuple[Sentence, list[int]]] = {}   # the window's measurement is reused when the chosen end is the same silence

    def measure(end: int) -> tuple[Sentence, list[int]]:
        if end not in measured:
            sentence = stream.sentence(start, end)
            measured[end] = (sentence, engine.durations(sentence, voice=voice, language=language, delivery=delivery, speed=speed,
                                                        style=style, timing_style=timing_style))
        return measured[end]

    least = engine.min_target_phones

    def keeps(end: int) -> bool:        # an end the phone minimum leaves standing
        return least <= 0 or stream.at_end(end) or (stream.spoken_phones(start, end) >= least and not stream.short_rest(end, least))

    window = FIRST_WINDOW_PHONES if first else WINDOW_PHONES
    while True:
        stream.extend(start + window + 2)
        last = min(len(stream.phones) - 1, start + window)
        stops = [(i, stream.cuts[i]) for i in sorted(stream.cuts) if start < i <= last]
        if not stops:                   # no silence within the window: run to the next one
            stops = [next((i, kind) for i, kind in sorted(stream.cuts.items()) if i > start)]
        if (first and window < WINDOW_PHONES and not stream.at_end(stops[-1][0])
                and all(kind not in SENTENCE_STOPS for _, kind in stops)):
            window *= 2                 # no sentence end in view yet: widen before measuring
            continue
        _, durations = measure(stops[-1][0])
        reach = np.cumsum(durations)
        frames = {i: int(reach[i - start]) for i, _ in stops}
        # The first target widens its window until a sentence end past the minimum, one the phone minimum leaves standing,
        # is in view: without the last condition a short opening sentence ended the search, was then removed for being
        # too few phones, and the target was cut at a comma further on with the rest of its sentence still unread.
        if not first or window >= WINDOW_PHONES or stream.at_end(stops[-1][0]) or any(
                kind in SENTENCE_STOPS and frames[i] >= shortest and keeps(i) for i, kind in stops):
            break
        window *= 2
    if least > 0:                       # no end that makes this target, or leaves the chain's last one, a few phones long
        enough = [i for i, _ in stops if keeps(i)]
        stops = [(i, stream.cuts[i]) for i in enough or [stops[-1][0]]]
    candidates = []
    for i, kind in stops:               # a paragraph or record ends the target once it is long enough
        candidates.append((i, kind))
        if kind == "end" or (kind == "paragraph" and frames[i] >= shortest):
            break
    while True:
        end = _choose(candidates, frames, first, shortest, longest)
        sentence, durations = measure(end)
        earlier = [c for c in candidates if c[0] < end]
        if sum(durations) <= longest or not earlier:
            return end, sentence, durations
        candidates, first = earlier, False     # over the maximum: the furthest earlier boundary that fits


def _choose(candidates: list[tuple[int, str]], frames: dict[int, int], first: bool, shortest: int, longest: int) -> int:
    fit = [c for c in candidates if frames[c[0]] <= longest] or candidates[:1]
    long_enough = [c for c in fit if frames[c[0]] >= shortest]
    stop = candidates[-1] if candidates[-1][1] in ("end", "paragraph") else None
    if stop and stop in fit and not first:
        return stop[0]
    marks = [c for c in long_enough if c[1] != "word"]
    if first:
        ends = [c for c in long_enough if c[1] in SENTENCE_STOPS]
        choice = ends[0] if ends else stop if stop and stop in fit else marks[0] if marks else (long_enough or fit)[0]
    else:
        full = [c for c in marks if frames[c[0]] >= FILL_SHARE * longest]
        sentences = [c for c in full if c[1] in ("sentence", "paragraph")]
        choice = (sentences or full or marks or long_enough or fit)[-1]
    if stop and choice != stop and frames[stop[0]] - frames[choice[0]] < shortest:   # never leave a short remainder
        if stop in fit:
            return stop[0]
        balanced = [c for c in long_enough if frames[stop[0]] - frames[c[0]] >= shortest]
        if balanced:
            choice = ([c for c in balanced if c[1] != "word"] or balanced)[-1]
    return choice[0]


def _progress(stream: TextIO | None, message: str) -> None:
    if stream is not None:
        print(message, file=stream, flush=True)


def render_plan(engine: Engine, plan: SynthesisPlan, options: StreamOptions | None = None, *,
                progress: TextIO | None = None) -> tuple[np.ndarray, int, dict[str, Any]]:
    pieces, chunks, sample_rate, summary = [], [], int(engine.manifest["audio"]["sample_rate"]), {}
    for event in synthesize_plan_stream(engine, plan, options, progress=progress):
        if event.type == "audio_chunk" and event.audio is not None:
            pieces.append(event.audio)
            chunks.append(dict(chunk=event.chunk.to_dict() if event.chunk else None, **event.metadata))
        elif event.type == "done":
            summary = event.metadata
    audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
    return audio, sample_rate, dict(summary, chunks=chunks)

