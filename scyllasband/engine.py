"""Scylla's Band synthesis engine: one target at a time, with passage context and acoustic continuity.

Long text is spoken as targets of 64 to 420 latent frames cut by :mod:`scyllasband.streaming`. For each target:

1. its phones (from :mod:`scyllasband.g2p`) form the target of a before/target/after span whose context is up
   to 180 phones (silences excluded) of the neighbouring text;
2. the duration graph predicts frames for every span position; the target slice is rounded to integer frames, with
   pauses scaled by the requested pace (``controls.pace_pauses``);
3. per-frame phone ids and text events are built (:mod:`scyllasband.events`);
4. the pitch predictor integrates noise to a pitch and voicing contour for those frames (a bundle may scale the slow
   part of that noise's pitch row first, ``controls.pitch.start_noise``, :func:`shape_start_noise`); the requested pitch
   shift is added and the voice's soft limit applied (``controls.pitch``), giving the flow's melody input;
5. the flow integrates noise to latents in the smallest fitting fixed-shape bucket, conditioned on the span, the melody
   and the last 96 latent frames already spoken (right-aligned prefix);
6. the vocoder decodes the target's latents with up to 48 frames of the preceding latents as left context, so
   consecutive targets join as one continuous decode.

Delivery is intensity and pace (graph slots 0 and 1, in the voice's standard deviations / z_scale) plus a pitch shift in
semitones. A target with fewer than ``min_spoken_phones`` spoken phones gets neither slot, as in training.

A v4 bundle (:mod:`scyllasband.contract`) adds singing: the flow also takes a delivery mode id (0 spoken, 1 sung, 2 rap,
3 ballad), a sung target brings its own melody from a score (:mod:`scyllasband.singing`), which replaces steps 2 and 4
(durations come from the score, the pitch predictor and its soft limit are skipped), and the bundle may carry a second
decoder (``controls.decoders``). On a v3 bundle the mode input is never fed and everything above is unchanged.

A v5 bundle adds each voice's identity vector as a graph input and a table of style rows (``controls.delivery_modes.ids``,
read from the bundle): the duration, pitch and flow graphs all take the target's row. Speech uses the rows the duration
and pitch graphs were trained on (``duration_styles_trained``: spoken, and rap, which is spoken with intensity and pace
unset); the other rows are sung from a score. The pitch predictor continues from the contour rendered so far, pauses
after punctuation carry the sounded-pause mark, and an opening "Uh-uh" keeps minimum lengths (:mod:`scyllasband.events`).

A v5_2 bundle is a v5 bundle whose decoder takes pitch and noise (``controls.decoders.<name>.inputs``): beside the latents
it is fed ``f0``, one value in Hz per 256-sample block, and unit-normal ``noise``, one value per output sample. The engine
keeps the pitch of every target per latent frame (``SentenceResult.pitch``: for speech from the contour the flow was
given, after the pitch shift and the soft limit; for a sung target from its contour, else from the score's melody) and
turns it into block values when it decodes (:func:`speech_block_f0`, :func:`sung_block_f0`); frames decoded as left
context bring their own pitch. Its flow also takes ``expanded_contour`` (zeros for speech), and a bundle may declare a
creak rule (``controls.creak_rule``, :func:`creak_trim`) that the engine applies to each spoken contour before the flow
sees it.

A bundle may also declare how a request's intensity and pace reach the graphs (``controls.delivery.intensity_scale``, a
scale per voice; ``controls.delivery.duration_pace_default``, the pace slot of the duration graph and a scale of its
frames) and two parts of the creak rule (``statement_end``, ``applies``); :mod:`scyllasband.contract` describes each.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contract import (CONTOUR_INPUT, DELIVERY_MODE_INPUT, GRAPH_CONTRACTS, GRAPH_CONTRACTS_V5_FAMILY, GRAPH_CONTRACT_V4, GRAPH_CONTRACTS_V5_2,
                       DEFAULT_TIMING, IDENTITY_INPUT, STYLE_INPUT, TIMING_GRAPH, timing_styles)
from .events import frame_events, frames_to_durations, modifier_bits, opening_minimums
from .g2p_phrases import is_non_acoustic_phone_modifier
from .g2p import SILENCE, G2PFrontend

GRAPH_CONTRACT = "scyllasband_measured_controls_v3"
LATENT_HOP = 512
# The decoder every bundle has, as v3 manifests (which have no controls.decoders) describe it.
DEFAULT_DECODERS = {"vocos": dict(component="vocoder", samples_per_frame=LATENT_HOP, output_samples="latent_frames * 512 - 256")}
_OUTPUT_RULE = re.compile(r"^\s*latent_frames\s*\*\s*(\d+)\s*(?:-\s*(\d+))?\s*$")
# Target lengths v2 was trained on, in latent frames (about 1.4 to 9 seconds): shorter targets lose their prosody and
# longer ones their intelligibility. A bundle can state its own as controls.chunking.min/max_target_frames.
MIN_TARGET_FRAMES, MAX_TARGET_FRAMES = 64, 420
# v5: a target never holds fewer phones than this (stress and length marks and <tokens> not counted) while the passage
# has a neighbour to join; shorter than anything the flow trained on, a lone "Really." came out squeezed. A bundle can
# state its own as controls.chunking.min_target_phones.
MIN_TARGET_PHONES_V5 = 12
# A dash typed with no spaces around it ("a—dream") interrupts the word before it: its pause lasts at least this long.
TIGHT_DASH_PAUSE_SECONDS, LATENT_SAMPLE_RATE = 0.3, 24000
A4_MIDI = 69.0   # the MIDI note of the sung pitch reference (440 Hz)
FLOW_IDS_KEY = "flow_ids"   # controls.delivery_modes: {style: its row on the flow graph} where that differs from ids


def speech_block_f0(latent_hz: np.ndarray) -> np.ndarray:
    """Pitch per latent frame [T] (Hz, all positive) -> pitch per 256-sample block [2T]: block m reads the curve at
    m / 2 - 0.25 latent frames, linear in log Hz between the two neighbouring frames, the ends held
    (``controls.decoders.<name>.f0.speech.block``)."""
    hz = np.asarray(latent_hz, np.float32).reshape(-1)
    if not hz.size:
        return np.zeros(0, np.float32)
    log = np.log(hz)
    before, after = np.concatenate([log[:1], log[:-1]]), np.concatenate([log[1:], log[-1:]])
    return np.exp(np.stack([0.25 * before + 0.75 * log, 0.75 * log + 0.25 * after], -1).reshape(-1)).astype(np.float32)


def sung_block_f0(latent_hz: np.ndarray) -> np.ndarray:
    """Sung pitch per latent frame [T] (Hz; 0 = unvoiced) -> pitch per 256-sample block [2T]: block m reads the curve at
    m / 2 - 0.25 latent frames, in log Hz when both neighbouring frames are voiced, the nearer frame's value when only it
    is voiced, else 0; then every 0 is bridged linearly in Hz between the voiced blocks on either side, the ends held. A
    curve with no voiced block stays 0 (``controls.decoders.<name>.f0.sung.block``)."""
    c = np.asarray(latent_hz, np.float32).reshape(-1)
    if not c.size:
        return np.zeros(0, np.float32)
    voiced = c > 1.0
    x = np.maximum(np.arange(2 * c.size) / 2 - 0.25, 0.0)   # the first block holds the first frame
    a = np.clip(np.floor(x).astype(int), 0, c.size - 1)
    b = np.clip(a + 1, 0, c.size - 1)
    w = np.clip(x - np.floor(x), 0, 1)
    near = np.where(w < 0.5, a, b)
    log = np.log(np.maximum(c, 1.0))
    out = np.where(voiced[a] & voiced[b], np.exp(log[a] * (1 - w) + log[b] * w), np.where(voiced[near], c[near], 0.0)).astype(np.float32)
    empty = out == 0
    if empty.any() and not empty.all():
        out[empty] = np.interp(np.where(empty)[0], np.where(~empty)[0], out[~empty])
    return out


def carried_phase_block(blocks: np.ndarray, block: int, step: float) -> float:
    """The pitch to give the first block of a window that starts at ``block`` of a sequence's block pitch ``blocks`` (Hz),
    so that the decoder's harmonic phase continues the whole sequence's from the window's third block on.

    A decoder that takes pitch and noise accumulates its fundamental's phase in cycles over the blocks: each block adds
    (its pitch + the next block's) * ``step`` (half a block's samples / the sample rate, mod 1), from the first block's
    pitch repeated before it, less the first block's pitch * ``step``. A window therefore starts its phase over. Its first
    block's pitch ``x`` enters every later block's phase as 2 * ``x`` * ``step``, so ``x`` is chosen (the value nearest that
    block's own pitch) to make that term the whole sequence's phase there. The first block sits in the window's context,
    which is not kept."""
    f = np.asarray(blocks, np.float64).reshape(-1)
    edged = np.concatenate([f[:1], f, f[-1:]])
    increments = (edged[:-1] + edged[1:]) * step
    increments -= np.floor(increments)
    wanted = float((increments[:block + 2].sum() - f[0] * step - f[block + 1] * step) % 1.0)
    turns = round(float(f[block]) * 2.0 * step - wanted)
    return (wanted + turns) / (2.0 * step)


def edge_silence(audio: np.ndarray, phones: Sequence[str], durations: Sequence[int], *, lead: bool, tail: bool, ramp: int,
                 hop: int = LATENT_HOP) -> tuple[np.ndarray, int, int]:
    """The edge-silence rule (``controls.edge_silence``) on the audio of one target with its phones and their frames. The
    phones that open the target before its first sounding phone (``<tokens>`` and phones of no frames) are its lead, those
    after its last sounding phone its tail. ``lead``: when the lead is longer than ``ramp`` samples, it is silenced up to
    ``ramp`` samples before the first sounding phone and rises linearly over them. ``tail``: the same at the end, falling
    over the first ``ramp`` samples after the last sounding phone. Returns (the audio, lead samples, tail samples), the
    counts 0 where nothing was done."""
    quiet = [str(phone).startswith("<") or int(frames) == 0 for phone, frames in zip(phones, durations)]
    first = next((i for i, q in enumerate(quiet) if not q), len(quiet))
    last = next((i for i in range(len(quiet), first, -1) if not quiet[i - 1]), first)
    count = audio.size
    lead_samples = min(int(sum(durations[:first])) * hop, count) if lead else 0
    tail_samples = min(int(sum(durations[last:])) * hop, count) if tail else 0
    lead_samples, tail_samples = (lead_samples if lead_samples > ramp else 0), (tail_samples if tail_samples > ramp else 0)
    if not lead_samples and not tail_samples:
        return audio, 0, 0
    audio = np.array(audio, np.float32, copy=True)
    if lead_samples:
        audio[:lead_samples - ramp] = 0.0
        audio[lead_samples - ramp:lead_samples] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
    if tail_samples:
        audio[count - tail_samples + ramp:] = 0.0
        audio[count - tail_samples:count - tail_samples + ramp] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
    return audio, lead_samples, tail_samples


# Singing from the score with ``pitch_follow`` below 1: the seconds a change of note is spread over.
PITCH_GLIDE_SECONDS = 0.07
PITCH_LEVEL_EDGE_FRAMES = 4    # ``pitch_level`` reads frames at least this far inside their note on both sides
PITCH_LEVEL_MIN_FRAMES = 10    # and needs this many frames to act


def sung_pitch_offset(offset: np.ndarray, voicing: np.ndarray, melody: np.ndarray, base: np.ndarray, *, follow: float = 1.0,
                      level: bool = False, scale: float = 24.0, glide_frames: float = 0.07 * 24000 / 512) -> tuple[np.ndarray, float]:
    """The pitch offset from the written note (semitones, float64 [T]) a sung phrase is packed with, and the level removed.

    ``offset`` and ``voicing`` [T]: the two channels the pitch graph for singing sampled (semitones from the frame's note;
    voiced where above 0). ``melody`` [T, 3]: the score (note, phase inside the note, note flag). ``base`` [T]: the written
    note carried through rests, as (MIDI - 60) / ``scale``.

    1. ``level``: the median offset over the frames where a note sounds, the model is voiced and the frame is at least
       ``PITCH_LEVEL_EDGE_FRAMES`` frames inside its note on both sides is subtracted from every frame of the phrase. With
       fewer than ``PITCH_LEVEL_MIN_FRAMES`` such frames, all voiced frames where a note sounds are read instead; with
       fewer than that again, nothing is subtracted. A constant per phrase: glides and vibrato keep their shape.
    2. ``follow`` (0 to 1): the offset is multiplied by it. Below 1, each change of the written note is also spread over
       ``glide_frames`` frames centred on the change as a raised cosine, weighted ``1 - follow``; at 0 the pitch is the
       written note with these glides alone.
    """
    offset = np.asarray(offset, np.float64).reshape(-1)
    melody = np.asarray(melody, np.float32).reshape(-1, 3)
    length = offset.shape[0]
    sounding = melody[:, 2] > 0.5
    removed = 0.0
    if level and length:
        read = (np.asarray(voicing).reshape(-1) > 0) & sounding
        # A note starts where one sounds after a rest, the pitch changes, or the phase inside the note falls back.
        start = sounding.copy()
        start[1:] &= ~sounding[:-1] | (melody[1:, 0] != melody[:-1, 0]) | (melody[1:, 1] < melody[:-1, 1])
        edge = np.zeros(length, bool)
        begins = np.flatnonzero(start)
        for begin in begins:
            end = begin
            while end < length and sounding[end] and (end == begin or not start[end]):
                end += 1
            edge[begin + PITCH_LEVEL_EDGE_FRAMES:max(begin, end - PITCH_LEVEL_EDGE_FRAMES)] = True
        inner = read & edge
        chosen = inner if int(inner.sum()) >= PITCH_LEVEL_MIN_FRAMES else read
        if int(chosen.sum()) >= PITCH_LEVEL_MIN_FRAMES:
            values = np.sort(offset[chosen])
            middle = values.shape[0] // 2
            removed = float(values[middle]) if values.shape[0] % 2 else float((values[middle - 1] + values[middle]) * 0.5)
            offset = offset - removed
    follow = float(follow)
    if follow != 1.0:
        offset = offset * follow
        base = np.asarray(base, np.float64).reshape(-1)
        width = float(glide_frames)
        frames = np.arange(length, dtype=np.float64)
        for change in np.flatnonzero(base[1:] != base[:-1]) + 1:   # frame ``change`` is the first of the new note
            step = (base[change] - base[change - 1]) * float(scale)
            u = np.clip((frames - (change - 0.5)) / width + 0.5, 0.0, 1.0)
            offset = offset + (1.0 - follow) * step * (0.5 - 0.5 * np.cos(np.pi * u) - (frames >= change))
    return offset, removed


def statement_end_stretch(phones: Sequence[str], durations: Sequence[int], sonorant: Sequence[bool], ends: Sequence[str]) -> list[bool]:
    """Per phone: whether it belongs to the last vowel or sonorant stretch in front of one of the ``ends`` tokens. From the
    end token back, past the ``<tokens>`` in front of it, the stretch ends at the last phone of that word (the phones up to
    the next ``<token>``) that is a vowel or sonorant and has frames, and runs back over the vowel or sonorant phones and
    the phones of no frames before it, up to the first other phone or ``<token>``. A word with no such phone has none."""
    held = [False] * len(phones)
    token = lambda index: str(phones[index]).startswith("<")   # noqa: E731
    for end, phone in enumerate(phones):
        if phone not in ends:
            continue
        index = end - 1
        while index >= 0 and token(index):
            index -= 1
        while index >= 0 and not token(index) and not (sonorant[index] and int(durations[index]) > 0):
            index -= 1
        while index >= 0 and not token(index) and (sonorant[index] or int(durations[index]) <= 0):
            held[index] = bool(sonorant[index])
            index -= 1
    return held


def shape_start_noise(noise: np.ndarray, slow_scale: float, limit: float) -> np.ndarray:
    """The pitch predictor's start noise [2, T] (pitch row, voicing row) for one spoken target, with the slow part of its
    pitch row scaled (``controls.pitch.start_noise``). The pitch row is taken apart into T cosines over the target's frames
    (the orthonormal DCT-II, cosine k = cos(pi (2 t + 1) k / (2 T))); the cosines with k below ``limit`` are multiplied by
    ``slow_scale`` and the row is put together again. ``limit`` = 2 x T x (seconds per frame) / slow_seconds, so those are
    the parts of the row that change more slowly than once in ``slow_seconds``. The faster parts and the voicing row are kept
    as drawn, no value is drawn or dropped, and the result is a copy: ``noise`` itself is left alone."""
    out = np.array(noise, np.float32)
    count = int(out.shape[-1])
    slow = min(count, int(np.ceil(limit))) if limit > 0.0 else 0
    if slow <= 0 or slow_scale == 1.0:
        return out
    k = np.arange(slow, dtype=np.float64)[:, None]
    t = np.arange(count, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (2.0 * t + 1.0) * k / (2.0 * count)) * np.sqrt(2.0 / count)
    basis[0] = np.sqrt(1.0 / count)
    row = out[0].astype(np.float64)
    out[0] = row - (1.0 - float(slow_scale)) * (basis.T @ (basis @ row))
    return out


def creak_trim(contour: np.ndarray, phones: Sequence[str], durations: Sequence[int], *, target: float, min_median_st: float,
               sonorant_chars: str, scale: float, center: float, voiced_threshold: float = 0.5,
               statement_ends: Sequence[str] = (), applies: bool | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """The creak rule (``controls.creak_rule``) on one sampled pitch contour [2, T] (pitch line, voicing channel), before
    any pitch shift. The flow renders creak where a vowel or sonorant frame is flagged unvoiced, and the share of such
    frames swings from draw to draw. On the frames of phones that hold any of ``sonorant_chars`` (``<tokens>`` excluded):
    when the median voiced pitch is at least ``min_median_st`` semitones over 100 Hz and the share flagged unvoiced is
    above ``target``, each unvoiced stretch keeps only its last part, its length scaled by target / share (fractions carry
    to the next stretch); the frames in front of it are flagged voiced, at the mean voicing value of the voiced frames.
    Pitch values and every other frame are untouched, and the rule never adds unvoiced frames.

    ``statement_ends`` (``controls.creak_rule.statement_end``): the frames of the last vowel or sonorant stretch in front
    of each of these tokens (:func:`statement_end_stretch`) are left as sampled, and the share, the scaling and the
    stretches are those of the remaining vowel and sonorant frames; the median is still that of all of them.
    ``applies`` (``controls.creak_rule.applies``): True or False decides the rule in place of the median test.

    Returns (the contour, {applied, share, after, median_st}; with ``statement_ends`` also skipped, the frames left out)."""
    contour = np.asarray(contour, np.float32)
    total = contour.shape[-1]
    if int(sum(durations)) != total:
        raise ValueError("creak rule: the phone durations do not cover the contour")
    sonorant = [not str(phone).startswith("<") and any(ch in sonorant_chars for ch in str(phone)) for phone in phones]
    every = np.repeat(np.asarray(sonorant, bool), np.asarray(durations, np.int64)) if total else np.zeros(0, bool)
    mask = every
    record: dict[str, Any] = dict(applied=False, share=None, after=None, median_st=None)
    if statement_ends:
        held = statement_end_stretch(phones, durations, sonorant, statement_ends)
        mask = every & ~np.repeat(np.asarray(held, bool), np.asarray(durations, np.int64)) if total else every
        record.update(skipped=int(every.sum() - mask.sum()))
    voiced = contour[1] > np.float32(2.0 * voiced_threshold - 1.0)
    unvoiced = ~voiced & mask
    if not mask.any() or not (voiced & every).any():
        return contour, record
    share = float(unvoiced[mask].mean())
    median = float(np.median(contour[0][voiced & every] * np.float32(scale) + np.float32(center)))
    record.update(share=round(share, 3), after=round(share, 3), median_st=round(median, 2))
    if (median < float(min_median_st) if applies is None else not applies) or share <= float(target):
        return contour, record
    keep = float(target) / share
    out = contour.copy()
    on = np.float32(contour[1][voiced].mean())
    t, carry = 0, 0.0
    while t < total:
        if not unvoiced[t]:
            t += 1
            continue
        end = t
        while end < total and unvoiced[end]:
            end += 1
        want = (end - t) * keep + carry
        kept = int(np.floor(want + 1e-9))
        carry = want - kept
        out[1, t:end - kept] = on
        t = end
    after = ~(out[1] > np.float32(2.0 * voiced_threshold - 1.0))
    record.update(applied=True, after=round(float(after[mask].mean()), 3))
    return out, record


def balanced_context(before: Sequence[int], target: Sequence[int], after: Sequence[int], max_phones: int) -> tuple[list[int], list[int]]:
    """Span ids and segments (0 before, 1 target, 2 after), context split evenly with spare given to either side."""
    target = list(target)[:max_phones]
    if len(target) >= max_phones:
        return target, [1] * len(target)
    remaining = max_phones - len(target)
    before_keep = min(len(before), (remaining + 1) // 2)
    after_keep = min(len(after), remaining - before_keep)
    spare = remaining - before_keep - after_keep
    if spare > 0 and before_keep < len(before):
        extra = min(spare, len(before) - before_keep)
        before_keep += extra
        spare -= extra
    if spare > 0 and after_keep < len(after):
        after_keep += min(spare, len(after) - after_keep)
    kept_before = list(before)[-before_keep:] if before_keep else []
    kept_after = list(after)[:after_keep] if after_keep else []
    return kept_before + target + kept_after, [0] * len(kept_before) + [1] * len(target) + [2] * len(kept_after)


class OverlongError(ValueError):
    """The sentence needs more latent frames (or phones) than the largest bucket holds."""

    def __init__(self, message: str, *, frames: int | None = None, limit: int | None = None):
        super().__init__(message)
        self.frames, self.limit = frames, limit


@dataclass
class Sentence:
    """Phones of one sentence plus the context the engine needs around it."""
    phones: list[str]
    word_starts: list[int]
    before_ids: list[int] = field(default_factory=list)   # preceding passage phones, silences excluded
    after_ids: list[int] = field(default_factory=list)    # following passage phones, silences excluded
    min_pauses: list[int] = field(default_factory=list)   # silences held at least TIGHT_DASH_PAUSE_SECONDS (unspaced dashes)
    sentence_starts: list[int] = field(default_factory=lambda: [0])   # the silence in front of each sentence that begins here


@dataclass
class SentenceResult:
    latents: np.ndarray            # [24, T]
    durations: list[int]
    bucket: int
    metadata: dict[str, Any]
    contour: np.ndarray | None = None   # [2, T] the pitch contour as rendered (soft-limited, before any pitch shift); v5 chains it
    pitch: np.ndarray | None = None     # [T] Hz per latent frame for a decoder that takes pitch (0 = unvoiced, sung targets only)


CUDA_HINT = ("ONNX Runtime with CUDA is needed for --compute-units gpu: install the runtime with the cuda extra "
             "(pip install -e \".[cuda]\") in an environment without the CPU-only onnxruntime package")


def onnx_providers(compute_units: str | Mapping[str, str] | None) -> Callable[[str], list[str]]:
    """ONNX Runtime execution providers for each graph: ``cpu`` (the default), ``gpu`` (NVIDIA GPUs through CUDA, also
    written ``cuda``), or a default plus per-graph choices, e.g. ``gpu,g2p=cpu``."""
    from .coreml import parse_compute_units
    value = None if compute_units in (None, "", "auto") else compute_units
    choose = parse_compute_units(value, default="cpu", units=("cpu", "gpu", "cuda"))
    return lambda graph: ["CUDAExecutionProvider", "CPUExecutionProvider"] if choose(graph) in ("gpu", "cuda") else ["CPUExecutionProvider"]


@functools.cache
def _preload_cuda() -> None:
    """Load CUDA and cuDNN from the nvidia pip packages that onnxruntime-gpu[cuda,cudnn] installs (ONNX Runtime 1.21+)."""
    import onnxruntime as ort
    try:
        ort.preload_dlls()
    except Exception:
        pass


class OnnxSession:
    def __init__(self, path: Path, *, threads: int | None = None, providers: Sequence[str] | None = None):
        import onnxruntime as ort
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = int(threads)
        providers = list(providers or ["CPUExecutionProvider"])
        if "CUDAExecutionProvider" in providers:
            _preload_cuda()
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        if providers[0] not in self.session.get_providers():
            # ONNX Runtime falls back to the CPU when the CUDA provider cannot load (for example without cuDNN).
            raise RuntimeError(f"{path.name}: ONNX Runtime could not use {providers[0]}. {CUDA_HINT}.")
        self.inputs = [i.name for i in self.session.get_inputs()]

    def run(self, feeds: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.session.run(None, {name: feeds[name] for name in self.inputs})[0]


# The graphs a target calls once per sampler evaluation: the flow's and the pitch predictor's estimators, in every bucket.
CUDA_GRAPH_COMPONENTS = ("vector_estimator", "pitch_estimator")
_OFF = ("0", "off", "false", "no")


def cuda_graph_default() -> bool:
    """Whether the estimators run as captured CUDA graphs on the CUDA provider: yes unless SCYLLASBAND_CUDA_GRAPH is 0."""
    return os.environ.get("SCYLLASBAND_CUDA_GRAPH", "").strip().lower() not in _OFF


class CudaGraphSession:
    """A fixed-shape graph on the CUDA provider, replayed as one captured CUDA graph: each input lives in a device buffer
    that is overwritten in place when its values change, the output in another, so a call launches the whole graph at once
    instead of one kernel at a time. The values are those of :class:`OnnxSession` up to the GPU's own rounding.

    The graph must have fixed shapes and run wholly on the CUDA provider; ONNX Runtime refuses to create the session
    otherwise. If a call fails, the graph goes back to an :class:`OnnxSession` for good, with one line on stderr."""

    def __init__(self, path: Path, *, threads: int | None = None, providers: Sequence[str]):
        import onnxruntime as ort
        self.path, self.threads, self.providers = path, threads, list(providers)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = int(threads)
        _preload_cuda()
        capture = ("CUDAExecutionProvider", {"enable_cuda_graph": "1"})
        self.session = ort.InferenceSession(str(path), options,
                                            providers=[capture if name == capture[0] else name for name in self.providers])
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("the CUDA provider did not load")
        outputs = self.session.get_outputs()
        tensors = list(self.session.get_inputs()) + outputs[:1]
        if len(outputs) != 1 or any(not all(isinstance(dim, int) and dim > 0 for dim in tensor.shape) for tensor in tensors):
            raise RuntimeError("its shapes are not fixed")
        if any(tensor.type not in _ONNX_DTYPES for tensor in tensors):
            raise RuntimeError("it has a tensor type the device buffers do not hold")
        self.inputs = [i.name for i in self.session.get_inputs()]
        # Host copies of what the device buffers hold: an input is uploaded again only when its bytes differ.
        self.host = {i.name: np.zeros(i.shape, _ONNX_DTYPES[i.type]) for i in self.session.get_inputs()}
        self.device = {name: ort.OrtValue.ortvalue_from_numpy(value, "cuda", 0) for name, value in self.host.items()}
        self.output = ort.OrtValue.ortvalue_from_shape_and_type(list(outputs[0].shape), _ONNX_DTYPES[outputs[0].type], "cuda", 0)
        self.binding = self.session.io_binding()
        for name, value in self.device.items():
            self.binding.bind_ortvalue_input(name, value)
        self.binding.bind_ortvalue_output(outputs[0].name, self.output)
        self.plain: OnnxSession | None = None
        self._lock = threading.Lock()   # one set of buffers: one call at a time

    def run(self, feeds: Mapping[str, np.ndarray]) -> np.ndarray:
        with self._lock:
            if self.plain is None:
                try:
                    return self._replay(feeds)
                except Exception as exc:
                    _cuda_graph_off(self.path, exc)
                    self.session = self.binding = self.device = self.output = None   # frees the buffers and the captured graph
                    self.plain = OnnxSession(self.path, threads=self.threads, providers=self.providers)
            return self.plain.run(feeds)

    def _replay(self, feeds: Mapping[str, np.ndarray]) -> np.ndarray:
        for name in self.inputs:
            value, held = np.asarray(feeds[name]), self.host[name]
            if value.dtype != held.dtype or value.shape != held.shape:
                raise ValueError(f"input {name} is {value.dtype}{list(value.shape)}, not {held.dtype}{list(held.shape)}")
            if not np.array_equal(value.view(_BITS[held.dtype.itemsize]), held.view(_BITS[held.dtype.itemsize])):
                np.copyto(held, value)
                self.device[name].update_inplace(held)
        self.session.run_with_iobinding(self.binding)
        return self.output.numpy()


_ONNX_DTYPES = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}
_BITS = {1: np.uint8, 4: np.uint32, 8: np.uint64}


def _cuda_graph_off(path: Path, reason: BaseException) -> None:
    why = (str(reason).strip() or type(reason).__name__).splitlines()[0]
    print(f"{path.name}: running without CUDA graph capture ({why}); SCYLLASBAND_CUDA_GRAPH=0 turns it off for every graph.",
          file=sys.stderr)


def cuda_graph_session(path: Path, *, threads: int | None = None, providers: Sequence[str]) -> "CudaGraphSession | OnnxSession":
    """``path`` as a captured CUDA graph, or as a plain session (with one line on stderr) when this ONNX Runtime or this
    graph cannot be captured."""
    try:
        return CudaGraphSession(path, threads=threads, providers=providers)
    except Exception as exc:
        _cuda_graph_off(path, exc)
        return OnnxSession(path, threads=threads, providers=providers)


class Engine:
    def __init__(self, bundle_dir: str | Path, *, backend: str = "onnx", threads: int | None = None,
                 session_factory: Callable[[str, Mapping[str, Any]], Any] | None = None,
                 providers: Callable[[str], Sequence[str]] | None = None, cuda_graph: bool | None = None) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        controls = self.manifest["controls"]
        if controls.get("graph_input_contract") not in GRAPH_CONTRACTS:
            raise ValueError(f"Bundle graph contract {controls.get('graph_input_contract')!r} is not supported by this runtime "
                             f"(expected one of {', '.join(GRAPH_CONTRACTS)}); download the current model.")
        self.backend, self.threads, self.providers = backend, threads, providers
        # ONNX Runtime on CUDA: the estimators run as captured CUDA graphs (None: unless SCYLLASBAND_CUDA_GRAPH is 0).
        self.cuda_graph = cuda_graph_default() if cuda_graph is None else bool(cuda_graph)
        self.controls = controls
        self.graph_contract = str(controls["graph_input_contract"])
        # v5: each voice's fixed identity vector is a graph input, the duration and pitch graphs take the style row too, the
        # pitch predictor takes the contour rendered so far as a prefix, and pauses after punctuation carry the
        # sounded-pause mark by default (controls.pause_marks).
        self.v5 = self.graph_contract in GRAPH_CONTRACTS_V5_FAMILY
        # v5_2: the flow also takes the sung contour (zeros for speech), and the decoder takes pitch and noise.
        self.v5_2 = self.graph_contract in GRAPH_CONTRACTS_V5_2
        # v4 and v5 flows take the delivery mode id on every call (the spoken row for speech); v3 flows have no such input.
        self.feeds_delivery_mode = self.graph_contract == GRAPH_CONTRACT_V4 or self.v5
        self.identity: dict[int, np.ndarray] = {}
        self.pitch_prefix_frames = 0
        self.pause_mark: str | None = None
        modes = controls.get("delivery_modes") or {}
        self.delivery_modes: dict[str, int] = ({str(k): int(v) for k, v in (modes.get("ids") or {}).items()} if modes.get("enabled") else {})
        # v5_2: a style the flow alone has a row for (the sung row) is listed in flow_ids only; it takes that row.
        if modes.get("enabled") and isinstance(modes.get(FLOW_IDS_KEY), Mapping):
            for name, row in modes[FLOW_IDS_KEY].items():
                self.delivery_modes.setdefault(str(name), int(row))
        self.singing: dict[str, Any] = dict(modes.get("singing") or {}) if modes.get("enabled") else {}
        self.spoken_mode = int(self.delivery_modes.get("spoken", 0))
        # The styles speech may ask for: the rows the duration and pitch graphs were trained on (v5); spoken alone before.
        self.speech_styles: tuple[str, ...] = ("spoken",)
        if self.v5:
            if "spoken" not in self.delivery_modes:
                raise ValueError("This bundle gives no style rows (controls.delivery_modes.ids with a 'spoken' row)")
            trained = [str(style) for style in modes.get("duration_styles_trained") or ()]
            unknown = [style for style in trained if style not in self.delivery_modes]
            if "spoken" not in trained or unknown:
                raise ValueError("This bundle must list the styles its duration graph was trained on "
                                 f"(controls.delivery_modes.duration_styles_trained); got {trained}"
                                 + (f", with no row for {', '.join(unknown)}" if unknown else ""))
            pitched = modes.get("pitch_styles_trained")   # the pitch graph's own list, where the bundle gives one
            self.speech_styles = tuple(style for style in trained if pitched is None or style in pitched)
        # v5_2: an optional pitch graph for singing from the score (controls.delivery_modes.singing.pitch_model): it samples
        # the pitch contour of a sung target that brings none. {latent_frames: component}, where this backend has the graphs.
        self.sung_pitch_model: dict[str, Any] = dict(self.singing.get("pitch_model") or {}) if self.v5_2 else {}
        key = str(self.sung_pitch_model.get("bucket_key") or "sung_pitch_estimator")
        components = self.manifest.get("components") or {}
        self.sung_pitch_graphs = {int(b["latent_frames"]): str(b[key]) for b in controls["target_buckets"]["buckets"]
                                  if self.sung_pitch_model and b.get(key) and backend in (components.get(str(b[key]), {}).get("artifacts") or {})}
        # The edge-silence rule (controls.edge_silence): for its styles, the audio before a request's first sounding phone and
        # after its last one is faded to silence (streaming.py applies it to the request's first and last targets).
        edges = controls.get("edge_silence")
        self.edge_silence: dict[str, Any] | None = dict(edges) if isinstance(edges, Mapping) else None
        self.edge_default = bool(self.edge_silence and self.edge_silence.get("default"))
        self.edge_styles = frozenset(str(style) for style in (self.edge_silence or {}).get("styles", ()))
        self.edge_ramp = int((self.edge_silence or {}).get("ramp_samples", 480))
        # v5_2: a speech style may be one row on the duration and pitch graphs (ids) and another on the flow graph
        # (controls.delivery_modes.flow_ids {style: row}, which also holds the rows only the flow has): {duration and pitch
        # row: flow row} of the speech styles.
        self.flow_rows: dict[int, int] = {}
        flow_ids = modes.get(FLOW_IDS_KEY) if modes.get("enabled") else None
        if isinstance(flow_ids, Mapping):
            missing = [style for style in self.speech_styles if style not in flow_ids]
            if missing:
                raise ValueError(f"This bundle gives no flow row (controls.delivery_modes.{FLOW_IDS_KEY}) for {', '.join(missing)}")
            self.flow_rows = {int(self.delivery_modes[style]): int(flow_ids[style]) for style in self.speech_styles}
        # Speech styles trained with the intensity and pace slots absent (the score-free rap rows).
        self.uncontrolled_styles = frozenset(str(style) for style in (modes.get("controls_absent") or {}).get("styles") or ())
        self.decoders = {str(k): dict(v) for k, v in (controls.get("decoders") or DEFAULT_DECODERS).items()}
        # The decoder speech uses: vocos where the bundle declares it (every bundle before v5_2), else the decoder behind the
        # bundle's vocoder graphs.
        self.default_decoder = "vocos" if "vocos" in self.decoders else next(
            (name for name, spec in self.decoders.items() if str(spec.get("component") or "vocoder") == "vocoder"), "vocos")
        # How pitch becomes the decoder's f0 input, where a decoder takes one (controls.decoders.<name>.f0).
        self.f0_rule: dict[str, Any] | None = next((dict(spec.get("f0") or {}) for spec in self.decoders.values()
                                                    if "f0" in (spec.get("inputs") or ())), None)
        # The creak rule (controls.creak_rule): applied to the sampled contour of each target spoken in one of its styles.
        rule = controls.get("creak_rule")
        self.creak_rule: dict[str, Any] | None = dict(rule) if isinstance(rule, Mapping) else None
        self.creak_default = bool(self.creak_rule and self.creak_rule.get("default"))
        self.creak_rows = frozenset(int(self.delivery_modes.get(str(style), -1) if str(style) != "spoken" else self.spoken_mode)
                                    for style in (self.creak_rule or {}).get("styles", ("spoken",)))
        # Optional parts of the rule. statement_end {skip: "last_stretch", ends: [tokens]}: the last vowel or sonorant stretch
        # in front of each of those tokens is left as sampled. applies {by: "voice", voices: [...]}: the rule runs for those
        # voices, in place of the median test.
        end, applies = ((self.creak_rule or {}).get(key) for key in ("statement_end", "applies"))
        strings = lambda value: tuple(item for item in value if isinstance(item, str)) if isinstance(value, list) else ()   # noqa: E731
        self.creak_statement_ends: tuple[str, ...] = (strings(end.get("ends"))
                                                      if isinstance(end, Mapping) and end.get("skip") == "last_stretch" else ())
        self.creak_voices: frozenset[str] | None = (frozenset(strings(applies.get("voices")))
                                                    if isinstance(applies, Mapping) and applies.get("by") == "voice" else None)
        assets = self.manifest["assets"]
        vocab = json.loads((self.bundle_dir / assets["phone_vocab"]).read_text(encoding="utf-8"))
        self.phone_to_id: dict[str, int] = {str(k): int(v) for k, v in dict(vocab.get("token_to_id", vocab)).items()}
        self.voice_to_id = _index(self.bundle_dir / assets["voice_index"])
        self.language_to_id = _index(self.bundle_dir / assets["language_index"])
        delivery = controls["delivery"]
        self.z_scale, self.z_limit = float(delivery.get("z_scale", 5.0)), float(delivery.get("z_limit", 2.5))
        self.min_spoken_phones = int(delivery.get("min_spoken_phones", 4))
        self.control_ranges = {str(k): tuple(v) for k, v in (delivery.get("ranges") or {}).items()}
        # Optional (controls.delivery.layout.slots): further controls {name: {place, z_scale, z_limit[, graph_limit]
        # [, languages]}}, each with its own place in the graphs' delivery input. A request is clamped into graph_limit
        # (z_limit where none is given) and packed as value / z_scale. ``languages``: the control is given only for speech in
        # these (a language matches "en" as "en" or "en_*"); elsewhere a request that sets it is refused and a default of
        # the voice is left out (:func:`scyllasband.streaming.style_delivery`).
        from .delivery import EXTRA_CONTROLS
        layout = delivery.get("layout")
        slots = layout.get("slots") if isinstance(layout, Mapping) else None
        declared = {name: (slots or {}).get(name) for name in EXTRA_CONTROLS if isinstance((slots or {}).get(name), Mapping)}
        self.extra_controls: dict[str, tuple[int, float, float]] = {
            name: (int(slot.get("place", -1)), float(slot.get("z_scale", 0.0)), float(slot.get("graph_limit", slot.get("z_limit", 0.0))))
            for name, slot in declared.items()}
        places = [place for place, _, _ in self.extra_controls.values()]
        if (len(set(places)) != len(places)
                or any(not 2 <= place <= 4 or scale <= 0 or limit <= 0 or limit / scale > 0.5 + 1e-9 for place, scale, limit in self.extra_controls.values())):
            raise ValueError("controls.delivery.layout: a further control needs a place of its own from 2 to 4 and a limit that packs within 0.5")
        self.extra_languages: dict[str, tuple[str, ...]] = {
            name: tuple(str(item).strip().lower().replace("-", "_") for item in slot["languages"])
            for name, slot in declared.items() if slot.get("languages")}
        for name, (_, _, limit) in self.extra_controls.items():      # a request is clamped as the other controls are
            self.control_ranges.setdefault(name, (-limit, limit))
        self.voice_defaults = {str(k): dict(v) for k, v in (delivery.get("defaults") or {}).items()}
        for voice_id, values in self.voice_defaults.items():
            for name in EXTRA_CONTROLS:
                if values.get(name) is not None and name not in self.extra_controls:
                    raise ValueError(f"controls.delivery.defaults gives {voice_id} a {name} the bundle does not declare (controls.delivery.layout)")
        # Optional (controls.delivery.duration_pace_default). {mode: "absent"}: a pace of 0 reaches the duration graph as an
        # absent pace slot. With a "scale" {per_unit} beside that mode, the duration graph takes the pace slot as absent at
        # every pace, and the frames it predicts for speech are multiplied by exp(per_unit * pace). The pitch and flow
        # graphs take the delivery as given in both. With "uncontrolled_styles": true inside the scale, a style trained
        # without intensity and pace takes a requested pace as that scale alone (:meth:`style_pace`).
        pace_default = delivery.get("duration_pace_default")
        pace_default = pace_default if isinstance(pace_default, Mapping) else {}
        self.duration_pace_mode = str(pace_default.get("mode", ""))
        pace_scale = pace_default.get("scale") if self.duration_pace_mode == "absent" else None
        self.duration_pace_scaled = isinstance(pace_scale, Mapping)
        self.duration_pace_per_unit = _number(pace_scale.get("per_unit"), 0.0) if self.duration_pace_scaled else 0.0
        self.duration_pace_uncontrolled = self.duration_pace_scaled and pace_scale.get("uncontrolled_styles") is True
        # Optional (controls.delivery.intensity_scale {default, voices: {voice: scale}}): the requested intensity is
        # multiplied by the voice's scale on its way to the graphs; requests, ranges and defaults stay as they are.
        scales = delivery.get("intensity_scale")
        scales = scales if isinstance(scales, Mapping) else {}
        self.intensity_scale_default = _number(scales.get("default"), 1.0)
        voices = scales.get("voices")
        self.intensity_scales = ({str(voice): _number(scale, self.intensity_scale_default) for voice, scale in voices.items()}
                                 if isinstance(voices, Mapping) else {})
        self.pace_pause_per_sd = float((controls.get("pace_pauses") or {}).get("per_sd", 0.0))
        self.pitch = dict(controls["pitch"])
        self.pitch_sampler = str(self.pitch.get("sampler", {}).get("default", "euler")).lower()
        self.pitch_steps = int(self.pitch.get("steps", {}).get("default", 4))
        self.pitch_context = str(self.pitch.get("context_encoder", "pitch_context_encoder"))
        # Optional (controls.pitch.start_noise {slow_scale, slow_seconds}): the pitch row of the pitch predictor's start noise
        # has its parts slower than slow_seconds multiplied by slow_scale for each spoken target (shape_start_noise). Without
        # the key, or at a scale of 1, the noise is used as drawn.
        start = self.pitch.get("start_noise")
        start = start if isinstance(start, Mapping) else {}
        self.pitch_start_scale = _number(start.get("slow_scale"), 1.0)
        self.pitch_start_seconds = _number(start.get("slow_seconds"), 1.0)
        if not (self.pitch_start_scale >= 0.0 and 0.0 < self.pitch_start_seconds < float("inf")):
            raise ValueError("Bundle controls.pitch.start_noise must give slow_scale (0 or more) and slow_seconds (above 0)")
        self.bits = modifier_bits(self.phone_to_id)
        # Optional (controls.nonverbal_marks): where the manifest states the marks' modifier bits, they are the vocabulary's.
        for key in ("marker", "long"):
            mark = (controls.get("nonverbal_marks") or {}).get(key)
            token = str(mark.get("token")) if isinstance(mark, Mapping) else ""
            if token in self.bits and mark.get("modifier_bit") is not None and self.bits[token] != int(mark["modifier_bit"]):
                raise ValueError(f"Bundle non-verbal mark {token!r} states modifier bit {mark['modifier_bit']}, "
                                 f"but the phone vocabulary gives it {self.bits[token]}")
        if self.v5:
            table = json.loads((self.bundle_dir / assets["voice_identity"]).read_text(encoding="utf-8"))
            dim = int(table["dim"])
            for name, vector in table["voices"].items():
                if name in self.voice_to_id:
                    self.identity[int(self.voice_to_id[name])] = np.asarray(vector, np.float32).reshape(1, dim)
            prefix = self.pitch.get("prefix") or {}
            self.pitch_prefix_frames = int(prefix.get("max_frames", 0)) if prefix.get("enabled") else 0
            marks = controls.get("pause_marks") or {}
            if marks.get("default") not in ("all", "none"):
                raise ValueError("This bundle does not say how pauses are marked (controls.pause_marks.default: all or none)")
            if marks["default"] == "all":
                if marks.get("token") not in self.phone_to_id:
                    raise ValueError(f"This bundle's pause mark {marks.get('token')!r} is not in its phone vocabulary")
                self.pause_mark = str(marks["token"])
        span = controls["span_conditioning"]
        self.span_width = int(span["context_max_phones"])
        self.context_phones = int(span.get("context_phones_each_side", 180))
        self.prefix_frames = int(controls["prefix_conditioning"]["max_frames"])
        self.decode_context = int(controls.get("decoding", {}).get("context_frames", 48))
        self.latent_dim = int(self.manifest["audio"]["latent_dim"])
        buckets = controls["target_buckets"]["buckets"]
        self.buckets = sorted((int(b["latent_frames"]), str(b["vector_estimator"]), str(b.get("vocoder") or "")) for b in buckets)
        self.pitch_graphs = {int(b["latent_frames"]): str(b["pitch_estimator"]) for b in buckets}
        # Decoder graphs per bucket, by decoder name: a bucket names a decoder's component under that component's base
        # name ("vocoder", "vocoder_bigvgan"); an optional decoder may be missing from some or all buckets.
        self.decoder_graphs = {name: {int(b["latent_frames"]): str(b[key]) for b in buckets if b.get(key)}
                               for name, spec in self.decoders.items() for key in [str(spec.get("component") or "vocoder")]}
        self.decoder_windows = self._decoder_windows()
        # Optional graphs that run every flow step in one call, for one sampler and step count: {latent_frames: component}.
        fused = controls.get("fused_flow") or {}
        self.fused_flow = (str(fused.get("sampler", "")).lower(), int(fused.get("steps", 0)))
        self.flow_graphs = {int(b["latent_frames"]): str(b["vector_flow"]) for b in buckets if b.get("vector_flow")}
        # Optional graphs without the prefix tokens, for targets with no prefix (a chain's first): masked prefix keys
        # contribute nothing, so they return what the full graphs return there, for less work.
        self.first_graphs = {int(b["latent_frames"]): str(b["vector_estimator_first"]) for b in buckets if b.get("vector_estimator_first")}
        self.first_flow_graphs = {int(b["latent_frames"]): str(b["vector_flow_first"]) for b in buckets if b.get("vector_flow_first")}
        chunking = controls.get("chunking") or {}
        self.min_target_frames = int(chunking.get("min_target_frames", MIN_TARGET_FRAMES))
        self.max_target_frames = min(int(chunking.get("max_target_frames", MAX_TARGET_FRAMES)), self.buckets[-1][0])
        self.min_target_phones = int(chunking.get("min_target_phones", MIN_TARGET_PHONES_V5 if self.v5 else 0))
        # Optional narrower G2P inputs, smallest first: a phrase runs at the smallest width that holds it.
        self.g2p_buckets = sorted((int(b["text_tokens"]), str(b["component"])) for b in controls.get("g2p_buckets") or [])
        # Optional narrower span graphs: padding is masked and positions are absolute, so the narrowest that holds the span
        # gives the same values. [(phones, duration component, context encoder component)], smallest first.
        self.span_buckets = sorted((int(b["phones"]), str(b.get("duration_predictor") or ""), str(b.get("vector_context_encoder") or ""),
                                    str(b.get("pitch_context_encoder") or "")) for b in controls.get("span_buckets") or [])
        # Optional (controls.timing_styles): the bundle's timing styles {style: its duration graph} and its default style
        # (:meth:`timing_style`). Without the key the bundle has one timing, the duration_predictor graph.
        self.timing_default, self.timing_styles = timing_styles(controls)
        self._session_factory = session_factory or self._onnx_session
        self._sessions: dict[str, Any] = {}
        self._lock = threading.RLock()
        self.g2p = G2PFrontend(self.bundle_dir, assets, controls, self.phone_to_id, infer=self._g2p)

    # --- sessions -----------------------------------------------------------------------------------------------------
    def _onnx_session(self, name: str, spec: Mapping[str, Any]) -> "OnnxSession | CudaGraphSession":
        path, providers = self.bundle_dir / spec["artifacts"]["onnx"]["path"], self.providers(name) if self.providers else None
        if self.cuda_graph and providers and providers[0] == "CUDAExecutionProvider" and name.startswith(CUDA_GRAPH_COMPONENTS):
            return cuda_graph_session(path, threads=self.threads, providers=providers)
        return OnnxSession(path, threads=self.threads, providers=providers)

    def session(self, name: str) -> Any:
        with self._lock:
            if name not in self._sessions:
                self._sessions[name] = self._session_factory(name, self.manifest["components"][name])
            return self._sessions[name]

    def _run(self, name: str, **feeds: np.ndarray) -> np.ndarray:
        return self.session(name).run(feeds)

    def _g2p(self, text: np.ndarray) -> np.ndarray:
        """G2P logits for padded text ids [1, tokens]; padding is masked, so a narrower graph gives the same logits."""
        if self.g2p_buckets:
            pad = int(self.g2p.tokenizer.get("text_pad_index", 0))
            used = np.flatnonzero(np.asarray(text)[0] != pad)
            length = int(used[-1]) + 1 if used.size else 1
            for width, name in self.g2p_buckets:
                if width >= length:
                    return self._run(name, text=np.asarray(text)[:, :width])
        return self._run("g2p", text=text)

    def _span_graph(self, phones: int, which: int, default: str) -> tuple[int, str]:
        for width, *names in self.span_buckets:
            if phones <= width < self.span_width and names[which]:
                return width, names[which]
        return self.span_width, default

    def timing_style(self, name: str | None = None) -> tuple[str | None, str]:
        """(style, its duration graph) for the timing style a request names. None, "" or "default" is the bundle's default
        style: its name and the ``duration_predictor`` graph (None for the name on a bundle that declares no timing
        styles). Any other name must be a style the bundle declares (``controls.timing_styles``)."""
        value = "" if name is None else str(name).strip().lower()
        if value in ("", DEFAULT_TIMING):
            return self.timing_default, TIMING_GRAPH
        if not self.timing_styles:
            raise ValueError(f"This bundle times speech one way: it declares no timing styles (controls.timing_styles), so "
                             f"timing style {value!r} cannot be asked for")
        if value not in self.timing_styles:
            raise ValueError(f"Unknown timing style {value!r}; this bundle has {', '.join(self.timing_styles)} "
                             f"(default: {self.timing_default})")
        return value, self.timing_styles[value]

    @property
    def max_frames(self) -> int:
        return self.buckets[-1][0]

    def bucket(self, frames: int) -> tuple[int, str, str]:
        for bucket in self.buckets:
            if bucket[0] >= frames:
                return bucket
        raise OverlongError(f"Predicted {frames} latent frames, but this bundle supports at most {self.max_frames}. "
                            "Split the text into shorter sentences.", frames=frames, limit=self.max_frames)

    def decoder_bucket(self, decoder: str, frames: int) -> tuple[int, str]:
        """The smallest bucket of at least ``frames`` that has a graph for ``decoder``, and that graph."""
        graphs = self.decoder_graphs.get(decoder)
        if graphs is None:
            raise ValueError(f"Unknown decoder {decoder!r}; this bundle declares {', '.join(sorted(self.decoders))}")
        if not graphs:
            raise ValueError(f"This bundle has no {decoder} decoder graphs")
        for size in sorted(graphs):
            if size >= frames:
                return size, graphs[size]
        limit = max(graphs)
        raise OverlongError(f"{frames} latent frames to decode, but the {decoder} decoder supports at most {limit}.",
                            frames=frames, limit=limit)

    def _decoder_windows(self) -> dict[str, tuple[int, int]]:
        """Decoders that decode in fixed windows through one bucket graph, as libscyllasband does: {name: (the window's
        bucket in frames, frames of context either side of each cut)}, from ``controls.decoders.<name>.window`` {frames,
        context} or SCYLLASBAND_DECODER_WINDOW ("bigvgan=256:16"; "bigvgan=0" turns it off). A windowed decoder decodes any
        length, so a bundle may carry it at the window's bucket only. A decoder that takes pitch and noise keeps one noise
        draw for the whole sequence and carries its harmonic phase into each window (carried_phase_block)."""
        requested = {name: (int((spec.get("window") or {}).get("frames", 0)), int((spec.get("window") or {}).get("context", 0)))
                     for name, spec in self.decoders.items()}
        for entry in filter(None, os.environ.get("SCYLLASBAND_DECODER_WINDOW", "").split(",")):
            name, _, value = entry.partition("=")
            frames, _, context = value.partition(":")
            if name not in self.decoders or not frames.isdigit() or (context and not context.isdigit()):
                raise ValueError(f"SCYLLASBAND_DECODER_WINDOW entry {entry!r} is not decoder=frames[:context] for a decoder of this bundle")
            requested[name] = (int(frames), int(context or 0))
        windows = {}
        for name, (frames, context) in requested.items():
            if frames <= 0:
                continue
            if self.decoder_rule(name)[1] != 0:
                raise ValueError(f"The {name} decoder cannot decode in windows (its output is not whole frames)")
            graphs = self.decoder_graphs.get(name) or {}
            if graphs:
                frames = self.decoder_bucket(name, min(frames, max(graphs)))[0]
            if context < 0 or 2 * context >= frames:
                raise ValueError(f"The {name} decoder's window context must leave frames to keep: {frames} frames, {context} context")
            windows[name] = (frames, context)
        return windows

    def decoder_takes_pitch(self, decoder: str) -> bool:
        """Whether ``decoder`` is fed pitch and noise beside the latents (``controls.decoders.<name>.inputs`` lists f0)."""
        return "f0" in (self.decoders.get(decoder, {}).get("inputs") or ())

    def delivery_mode_id(self, mode: str | int | None) -> int:
        """A delivery mode's id (``controls.delivery_modes.ids``); the spoken row (0 when the bundle has no table) when none
        is asked."""
        if mode is None or mode == "spoken":
            return self.spoken_mode
        if isinstance(mode, str):
            if mode not in self.delivery_modes:
                raise ValueError(f"Unknown delivery mode {mode!r}; this bundle has {', '.join(sorted(self.delivery_modes)) or 'spoken only'}")
            return int(self.delivery_modes[mode])
        if int(mode) != 0 and not self.feeds_delivery_mode:
            raise ValueError("This bundle has no delivery modes (a v3 bundle); singing needs a v4 bundle")
        return int(mode)

    def speech_style(self, style: str | None) -> tuple[int, bool]:
        """(the style's row, whether intensity and pace are set) for speech in ``style``. Only the styles the duration and
        pitch graphs were trained on can be spoken (``controls.delivery_modes.duration_styles_trained`` and
        ``pitch_styles_trained``; v5): "spoken", and score-free styles such as "rap", whose training rows carried neither
        intensity nor pace (``controls.delivery_modes.controls_absent.styles``)."""
        name = "spoken" if style is None else str(style).strip().lower()
        if name == "spoken":
            return self.spoken_mode, True
        if not self.v5:
            raise ValueError(f"This bundle speaks only in the spoken style, not in --style {name}")
        if name not in self.speech_styles:
            sung = " (it is a sung style: give a score to sing)" if name in self.delivery_modes else ""
            raise ValueError(f"Style {name!r} cannot be spoken{sung}: this bundle's duration and pitch models were trained on "
                             f"{', '.join(self.speech_styles)}")
        return int(self.delivery_modes[name]), name not in self.uncontrolled_styles

    # --- text ---------------------------------------------------------------------------------------------------------
    def phonemize(self, text: str, *, language: str, nonverbal: bool = True) -> dict[str, Any]:
        return self.g2p.phonemize(text, language=language, nonverbal=nonverbal)

    def context_ids(self, phones: Sequence[str]) -> list[int]:
        return [self.phone_to_id[p] for p in phones if p != SILENCE]

    def voice_index(self, voice: str) -> int:
        if voice not in self.voice_to_id:
            raise ValueError(f"Unknown voice {voice!r}; available: {', '.join(sorted(self.voice_to_id))}")
        return int(self.voice_to_id[voice])

    def language_index(self, language: str) -> int:
        if language not in self.language_to_id:
            raise ValueError(f"Unknown language {language!r}; available: {', '.join(sorted(self.language_to_id))}")
        return int(self.language_to_id[language])

    def delivery_inputs(self, voice: str, request: Mapping[str, Any] | str | None) -> tuple[np.ndarray, np.ndarray, int, dict[str, Any]]:
        """(delivery values, present, the voice row, the resolved {intensity, pace, pitch}) for a planned request; whatever the
        request leaves out takes the voice's default. Where the bundle declares ``controls.delivery.intensity_scale``, the
        intensity slot holds the resolved intensity times the voice's scale; the resolved values are the request's own.
        A further control the bundle declares (``controls.delivery.layout``) is resolved and given only when the request
        or the voice's defaults set it; one the bundle does not declare is refused."""
        from .delivery import delivery_tensors, resolve_delivery, with_defaults
        index = self.voice_index(voice)
        if isinstance(request, Mapping) and request.get("kind") == "style":
            raise ValueError("This model takes intensity, pace and pitch; emotion styles belonged to the v2 models")
        resolved = with_defaults(resolve_delivery(request, self.control_ranges), self.voice_defaults.get(voice))
        unknown = [name for name in resolved if name not in ("intensity", "pace", "pitch") and name not in self.extra_controls]
        if unknown:
            raise ValueError(f"This model does not take {' and '.join(unknown)}; leave {'it' if len(unknown) == 1 else 'them'} unset")
        scale = self.intensity_scales.get(voice, self.intensity_scale_default)
        values, present = delivery_tensors(dict(resolved, intensity=resolved["intensity"] * scale), z_scale=self.z_scale, z_limit=self.z_limit,
                                           extra=self.extra_controls)
        return values, present, index, resolved

    def control_given(self, name: str, language: str) -> bool:
        """Whether a further control is given to the graphs for speech in ``language`` (its ``languages``, where listed)."""
        listed = self.extra_languages.get(name)
        return not listed or any(language == item or language.startswith(item + "_") for item in listed)

    def target_delivery(self, phones: Sequence[str], delivery: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """The graph's delivery for a target. With fewer than ``min_spoken_phones`` spoken phones it keeps only its side,
        where the bundle declares one: training never set a measured control (intensity, pace, pitch height) on such short
        views, and the side belongs to the sentence however short the view."""
        values, present = np.asarray(delivery[0], np.float32), np.asarray(delivery[1], bool)
        spoken = sum(1 for p in phones if not str(p).startswith("<") and not is_non_acoustic_phone_modifier(p))
        if spoken >= self.min_spoken_phones:
            return values, present
        short = np.zeros_like(present)
        side = self.extra_controls.get("side")
        if side is not None:
            short[0, side[0]] = present[0, side[0]]
        return values, short

    def duration_delivery(self, phones: Sequence[str], delivery: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """The duration graph's delivery for a target: :meth:`target_delivery`, with the pace slot absent where the bundle
        declares that (``controls.delivery.duration_pace_default``): when the pace is 0 under mode "absent", at every pace
        (value 0) where that mode carries a scale."""
        values, present = self.target_delivery(phones, delivery)
        if self.duration_pace_scaled:
            values, present = values.copy(), present.copy()
            values[0, 1], present[0, 1] = 0.0, False
        elif self.duration_pace_mode == "absent" and present[0, 1] and float(values[0, 1]) == 0.0:
            present = present.copy()
            present[0, 1] = False
        return values, present

    def style_pace(self, present: np.ndarray, pace: float | None) -> np.float32 | None:
        """The fourth entry of a target's delivery: the pace (packed as the graphs' slot would be) of a style trained
        without intensity and pace, where the bundle takes it as a scale of the durations
        (``controls.delivery.duration_pace_default`` whose scale has ``uncontrolled_styles``); None for any other target."""
        if pace is None or not self.duration_pace_uncontrolled or bool(np.asarray(present, bool)[0, 1]):
            return None
        return np.float32(min(max(float(pace), -self.z_limit), self.z_limit) / self.z_scale)

    def _duration_pace(self, delivery: Sequence[Any]) -> float:
        """The pace that scales a target's durations: graph slot 1 x z_scale where the slot is set, else the pace a style
        without controls was asked for (the delivery's fourth entry), else 0."""
        values, present = np.asarray(delivery[0], np.float32), np.asarray(delivery[1], bool)
        if present[0, 1]:
            return float(values[0, 1]) * self.z_scale
        return float(np.float32(delivery[3])) * self.z_scale if len(delivery) > 3 and delivery[3] is not None else 0.0

    def pause_scale(self, delivery: Sequence[Any]) -> float:
        """Pause frames move with pace: exp(per_sd * pace), pace in standard deviations (graph slot 1 x z_scale)."""
        return float(np.exp(self.pace_pause_per_sd * self._duration_pace(delivery)))

    def speech_scale(self, delivery: Sequence[Any]) -> float:
        """What the predicted frames of spoken phones are multiplied by: exp(per_unit * pace) under
        the scale of ``controls.delivery.duration_pace_default`` (pace as for :meth:`pause_scale`, whatever the
        length of the target), 1 otherwise."""
        if not self.duration_pace_scaled:
            return 1.0
        return float(np.exp(self.duration_pace_per_unit * self._duration_pace(delivery)))

    def melody(self, contour: np.ndarray, voice: str, shift: float = 0.0) -> np.ndarray:
        """Pitch contour [2, T] -> the flow's melody input [T, 3]: pitch shifted, soft-limited inside the voice's edges, on the
        melody scale where voiced; voicing probability; voiced flag (``controls.pitch.rule``)."""
        p = self.pitch
        st = contour[0].astype(np.float64) * float(p["scale"]) + float(p["center"]) + float(shift)
        low, high = (float(e) for e in p["edges"][voice])
        knee = min(float(p["knee"]), (high - low) / 4)
        top, bottom = high - knee, low + knee
        st = np.where(st > top, top + knee * np.tanh((st - top) / knee), st)
        st = np.where(st < bottom, bottom - knee * np.tanh((bottom - st) / knee), st)
        probability = np.clip((contour[1].astype(np.float64) + 1.0) / 2.0, 0.0, 1.0)
        voiced = (probability > float(p["voiced_threshold"])).astype(np.float64)
        pitch = (st - float(p["melody_center"])) / float(p["melody_scale"]) * voiced
        return np.stack([pitch, probability, voiced], -1).astype(np.float32)

    def rendered_contour(self, contour: np.ndarray, voice: str) -> np.ndarray:
        """The contour [2, T] as the flow heard it, in the predictor's own units: the pitch line soft-limited inside the
        voice's edges (no pitch shift: a shift is added after the predictor, so chaining it would add it again), the
        voicing channel as sampled. This is what the next target's predictor continues from (``controls.pitch.prefix``)."""
        p = self.pitch
        st = contour[0].astype(np.float64) * float(p["scale"]) + float(p["center"])
        low, high = (float(e) for e in p["edges"][voice])
        knee = min(float(p["knee"]), (high - low) / 4)
        top, bottom = high - knee, low + knee
        st = np.where(st > top, top + knee * np.tanh((st - top) / knee), st)
        st = np.where(st < bottom, bottom - knee * np.tanh((bottom - st) / knee), st)
        return np.stack([(st - float(p["center"])) / float(p["scale"]), contour[1].astype(np.float64)]).astype(np.float32)

    def speech_pitch(self, contour: np.ndarray, voice: str, shift: float = 0.0) -> np.ndarray:
        """Pitch contour [2, T] -> Hz per latent frame [T] for a decoder that takes pitch: the pitch line the flow was given
        (shifted, then soft-limited inside the voice's edges), continuous through unvoiced frames; the voicing channel is
        not used (``controls.decoders.<name>.f0.speech``)."""
        p, rule = self.pitch, (self.f0_rule or {}).get("speech") or {}
        scale, center = float(rule.get("scale", p["scale"])), float(rule.get("center", p["center"]))
        st = contour[0].astype(np.float64) * float(p["scale"]) + float(p["center"]) + float(shift)
        low, high = (float(e) for e in p["edges"][voice])
        knee = min(float(p["knee"]), (high - low) / 4)
        top, bottom = high - knee, low + knee
        st = np.where(st > top, top + knee * np.tanh((st - top) / knee), st)
        st = np.where(st < bottom, bottom - knee * np.tanh((bottom - st) / knee), st)
        line = ((st - float(p["center"])) / float(p["scale"])).astype(np.float32)   # channel 0 of the contour the flow was given
        return (float(rule.get("reference_hz", 100.0)) * 2.0 ** ((line.astype(np.float64) * scale + center) / 12.0)).astype(np.float32)

    def sung_pitch(self, contour: np.ndarray) -> np.ndarray:
        """A sung contour or score melody [T, 3] (pitch as (MIDI - 60) / 24, any, sounding flag) -> Hz per latent frame [T],
        0 where the flag is not set (``controls.decoders.<name>.f0.sung``)."""
        rule = (self.f0_rule or {}).get("sung") or {}
        scale, center = float(rule.get("pitch_scale", 24.0)), float(rule.get("midi_center", 60.0))
        c = np.asarray(contour, np.float64).reshape(-1, 3)
        hz = float(rule.get("reference_hz", 440.0)) * 2.0 ** ((c[:, 0] * scale + center - A4_MIDI) / 12.0)
        return np.where(c[:, 2] > 0.5, hz, 0.0).astype(np.float32)

    def score_pitch(self, melody: np.ndarray) -> np.ndarray:
        """Hz per latent frame [T] for a target sung from the score alone (no contour): the score's own melody [T, 3], each
        note's pitch on the frames where it sounds and 0 elsewhere. The one place that decides the decoder's pitch when the
        flow is given no contour and the bundle has no pitch graph for singing."""
        return self.sung_pitch(melody)

    def score_contour(self, melody: np.ndarray, phone_ids: Sequence[int], durations: Sequence[int], *, voice_row: int, frames: int,
                      noise: np.ndarray, follow: float = 1.0, level: bool = False) -> np.ndarray | None:
        """The pitch contour [T, 3] of a target sung from the score, sampled by the bundle's pitch graph for singing
        (``controls.delivery_modes.singing.pitch_model``), or None when the bundle has no such graph for this bucket.
        ``noise`` [2, T]: a pitch offset from the written note (semitones) and a voicing channel are integrated from it
        with the model's sampler; the contour is (the written note carried through rests plus the offset, where voiced and
        a note sounds, else 0; voiced; voiced).

        ``level`` and ``follow`` change the sampled offset before the contour is packed (:func:`sung_pitch_offset`); the
        voicing channel is left as sampled. With ``level`` off and ``follow`` 1 the offset is used as sampled."""
        graph = self.sung_pitch_graphs.get(int(frames))
        if graph is None:
            return None
        melody = np.asarray(melody, np.float32)
        length = melody.shape[0]
        sampler = self.sung_pitch_model.get("sampler") or {}
        position = np.concatenate([np.arange(k, dtype=np.float32) / np.float32(k) for k in durations if k > 0]) if length else np.zeros(0, np.float32)
        padded_melody = np.zeros((1, frames, 3), np.float32)
        padded_melody[0, :length] = melody
        mask = _pad([True] * length, frames, False)
        feeds = dict(expanded_phone_ids=_pad(np.repeat(np.asarray(phone_ids, np.int64), durations), frames), voice_id=_scalar(voice_row),
                     latent_mask=mask, expanded_melody=padded_melody, expanded_phone_position=_pad(position, frames, 0))
        x = self._integrate(graph, np.asarray(noise, np.float32).reshape(2, length), frames, mask, feeds, int(sampler.get("steps", 8)),
                            str(sampler.get("default", "heun")).lower() == "heun")
        sounding = melody[:, 2] > 0.5
        base = np.zeros(length, np.float32)
        if sounding.any():   # the written note, carried forward through rests; frames before the first note take its value
            index = np.maximum.accumulate(np.where(sounding, np.arange(length), -1))
            index = np.where(index < 0, int(np.argmax(sounding)), index)
            base = melody[index, 0]
        voiced = (x[1] > 0) & sounding
        scale = np.float32(((self.f0_rule or {}).get("sung") or {}).get("pitch_scale", 24.0))
        if level or float(follow) != 1.0:
            audio = self.manifest.get("audio", {})
            glide = PITCH_GLIDE_SECONDS * float(audio.get("sample_rate", 24000)) / float(audio.get("latent_hop_length", 512))   # frames
            offset, _ = sung_pitch_offset(x[0], x[1], melody, base, follow=float(follow), level=bool(level), scale=float(scale),
                                          glide_frames=glide)
            pitch = np.where(voiced, (base.astype(np.float64) + offset / float(scale)).astype(np.float32), np.float32(0.0)).astype(np.float32)
        else:
            pitch = np.where(voiced, base + x[0] / scale, np.float32(0.0)).astype(np.float32)
        return np.stack([pitch, voiced.astype(np.float32), voiced.astype(np.float32)], -1)

    def identity_feeds(self, voice_row: int) -> dict[str, np.ndarray]:
        """{identity_reference: the voice's fixed vector} on a v5 bundle, {} otherwise."""
        if not self.v5:
            return {}
        if int(voice_row) not in self.identity:
            raise ValueError(f"This bundle has no identity vector for voice row {voice_row}")
        return {IDENTITY_INPUT: self.identity[int(voice_row)]}

    def style_feeds(self, style: int | None) -> dict[str, np.ndarray]:
        """{style_id: the row} for the duration graph of a v5 bundle (the spoken row when none is given), {} otherwise."""
        return {STYLE_INPUT: _scalar(self.spoken_mode if style is None else style)} if self.v5 else {}

    # --- synthesis ----------------------------------------------------------------------------------------------------
    def durations(self, sentence: Sentence, *, voice: int, language: int, delivery: tuple[np.ndarray, np.ndarray],
                  speed: float = 1.0, style: int | None = None, timing_style: str | None = None) -> list[int]:
        """Frames per phone of the target. ``style`` (v5): the style row fed to the duration graph; the spoken row by default.
        ``timing_style``: the timing style whose duration graph predicts them (:meth:`timing_style`); the bundle's default
        when not given."""
        target = [self.phone_to_id[p] for p in sentence.phones]
        if len(target) > self.span_width:
            raise OverlongError(f"Sentence has {len(target)} phones, but this bundle supports at most {self.span_width}.",
                                frames=len(target), limit=self.span_width)
        span, segments = balanced_context(sentence.before_ids[-self.context_phones:], target,
                                          sentence.after_ids[:self.context_phones], self.span_width)
        # The narrower duration graphs a bundle may list (controls.span_buckets) are the default timing style's. Another
        # style has the one graph the bundle names for it, which runs at the full span width for every span: padding is
        # masked and positions are absolute, so that gives the values a narrower graph of the style would.
        graph = self.timing_style(timing_style)[1]
        width, graph = self._span_graph(len(span), 0, graph) if graph == TIMING_GRAPH else (self.span_width, graph)
        ids, segs, mask = _pad(span, width), _pad(segments, width), _pad([True] * len(span), width, False)
        values, present = self.duration_delivery(sentence.phones, delivery)
        frames = self._run(graph, span_phone_ids=ids, span_segment_ids=segs, span_mask=mask,
                           voice_id=_scalar(voice), language_id=_scalar(language), delivery_values=values, delivery_present=present,
                           **self.identity_feeds(voice), **self.style_feeds(style))
        offset = int(((segs == 0) & mask).sum())
        durations = frames_to_durations(frames[0, offset:offset + len(target)].tolist(), sentence.phones, scale=1.0 / float(speed),
                                        pause_scale=self.pause_scale(delivery), min_pauses=sentence.min_pauses,
                                        min_pause_frames=TIGHT_DASH_PAUSE_SECONDS * LATENT_SAMPLE_RATE / LATENT_HOP,
                                        speech_scale=self.speech_scale(delivery))
        return opening_minimums(sentence.phones, durations, sentence.sentence_starts) if self.v5 else durations

    def synthesize_sentence(self, sentence: Sentence, *, voice: str, language: str, delivery: Sequence[Any],
                            prefix: np.ndarray | None = None, steps: int = 8, sampler: str = "heun", speed: float = 1.0,
                            noise_scale: float = 1.0, rng: np.random.Generator | None = None, noise: np.ndarray | None = None,
                            durations: list[int] | None = None, voice_row: int | None = None, pitch_noise: np.ndarray | None = None,
                            pitch_steps: int | None = None, pitch_sampler: str | None = None, melody: np.ndarray | None = None,
                            delivery_mode: int | str | None = None, guidance: float = 1.0, pitch_prefix: np.ndarray | None = None,
                            guidance_until: float | None = None, contour: np.ndarray | None = None,
                            creak_rule: bool | None = None, pitch_follow: float = 1.0, pitch_level: bool = False,
                            timing_style: str | None = None) -> SentenceResult:
        """``delivery``: (values, present[, pitch shift in semitones[, :meth:`style_pace`]]) from delivery_inputs. ``voice_row``: the duration / flow
        voice row; defaults to the voice index. The pitch predictor draws its noise from ``rng`` before the flow does.

        ``melody``: a ready melody input [T, 3] (T = the sum of ``durations``) in the flow's layout, as a score gives it
        (:mod:`scyllasband.singing`); it replaces the pitch predictor's contour and the voice's soft limit entirely, so the
        pitch graphs do not run and the pitch shift is ignored. ``delivery_mode``: the mode id fed to a v4 flow (0 spoken;
        a v3 bundle takes only 0); on a v5 bundle the style row, fed to the duration and pitch graphs as well (the spoken
        row by default). ``pitch_prefix`` (v5): the contours rendered so far in this chain [2, n]
        (``SentenceResult.contour`` of the targets before, joined); the predictor continues from its tail. ``guidance`` > 1 contrasts the melody and mode against both switched off
        (v = v_off + guidance * (v_on - v_off), classifier-free guidance; off = no melody and the spoken row); 1 runs the
        flow once per evaluation. ``guidance_until``: flow time (0 to 1) from which evaluations run unguided; None guides all.

        v5_2 bundles: ``contour`` is a sung target's pitch contour [T, 3] in the melody layout, fed to the flow beside the
        score's ``melody`` (None: zeros, singing from the score alone) and the source of the decoder's pitch; speech feeds
        zeros. ``creak_rule``: whether the bundle's creak rule (``controls.creak_rule``) is applied to this target's sampled
        contour; None takes the bundle's default. It applies to spoken targets only, and only on a bundle that declares it.
        ``pitch_follow`` and ``pitch_level``: for a target sung from the score through the bundle's pitch graph, how much of
        the sampled offset from the written note is kept and whether its level is removed first (:func:`sung_pitch_offset`);
        they change nothing for any other target. ``timing_style``: the timing style that predicts the durations when
        none are given (:meth:`timing_style`).
        """
        voice_id = self.voice_index(voice) if voice_row is None else int(voice_row)
        language_id = self.language_index(language)
        mode_id = self.delivery_mode_id(delivery_mode)
        if durations is None:
            durations = self.durations(sentence, voice=voice_id, language=language_id, delivery=delivery, speed=speed, style=mode_id,
                                       timing_style=timing_style)
        length = int(sum(durations))
        if length <= 0:
            raise ValueError("Predicted zero latent frames; cannot synthesize")
        if melody is not None:
            melody = np.asarray(melody, np.float32)
            if melody.shape != (length, 3):
                raise ValueError(f"melody must be [{length}, 3] (one row per latent frame); got {melody.shape}")
        if contour is not None:
            if melody is None or not self.v5_2:
                raise ValueError("contour is the pitch contour of a sung target (one with a melody) on a bundle whose flow takes one")
            contour = np.asarray(contour, np.float32)
            if contour.shape != (length, 3):
                raise ValueError(f"contour must be [{length}, 3] (one row per latent frame); got {contour.shape}")
        frames, vector_name, _ = self.bucket(length)
        target = [self.phone_to_id[p] for p in sentence.phones]
        events = frame_events(sentence.phones, durations, sentence.word_starts,
                              [self._id_to_token(i) for i in sentence.after_ids[:self.context_phones]], self.phone_to_id, self.bits)
        span, segments = balanced_context(sentence.before_ids[-self.context_phones:], target, sentence.after_ids[:self.context_phones],
                                          self.span_width)
        width, graph = self._span_graph(len(span), 1, "vector_context_encoder")
        span_feeds = dict(span_context_phone_ids=_pad(span, width), span_context_segment_ids=_pad(segments, width),
                          span_context_mask=_pad([True] * len(span), width, False))
        hidden = self._run(graph, **span_feeds)
        if melody is None:
            pitch_width, pitch_graph = self._span_graph(len(span), 2, self.pitch_context)
            pitch_hidden = (self._run(pitch_graph, **span_feeds) if pitch_width == width else
                            self._run(pitch_graph, span_context_phone_ids=_pad(span, pitch_width), span_context_segment_ids=_pad(segments, pitch_width),
                                      span_context_mask=_pad([True] * len(span), pitch_width, False)))
        values, present = self.target_delivery(sentence.phones, delivery)
        shift = float(delivery[2]) if len(delivery) > 2 and delivery[2] is not None else 0.0
        prefix_latents = np.zeros((1, self.latent_dim, self.prefix_frames), np.float32)
        prefix_mask = np.zeros((1, self.prefix_frames), bool)
        if prefix is not None and prefix.shape[-1]:
            tail = np.asarray(prefix, np.float32).reshape(self.latent_dim, -1)[:, -self.prefix_frames:]
            prefix_latents[0, :, self.prefix_frames - tail.shape[-1]:] = tail
            prefix_mask[0, self.prefix_frames - tail.shape[-1]:] = True
        mask = _pad([True] * length, frames, False)
        common = dict(expanded_phone_ids=_pad(np.repeat(target, durations), frames), voice_id=_scalar(voice_id),
                      language_id=_scalar(language_id), delivery_values=values, delivery_present=present, latent_mask=mask,
                      **{k: _pad(v, frames, 0) for k, v in events.items()}, **self.identity_feeds(voice_id))
        rng = rng if rng is not None else np.random.default_rng()
        expanded_melody = np.zeros((1, frames, 3), np.float32)
        rendered = None
        latent_pitch: np.ndarray | None = None
        creak: dict[str, Any] | None = None
        pitch_prefix_used = 0
        if melody is None:
            if pitch_noise is None:
                pitch_noise = rng.standard_normal((2, length)).astype(np.float32)
            pitch_feeds = dict(common, span_context_hidden=pitch_hidden)
            if self.v5:
                width = self.pitch_prefix_frames
                contour_prefix = np.zeros((1, 2, width), np.float32)
                contour_mask = np.zeros((1, width), bool)
                if pitch_prefix is not None and width:
                    tail = np.asarray(pitch_prefix, np.float32).reshape(2, -1)[:, -width:]
                    if tail.shape[-1] and (tail[1] > 0.0).any():   # a tail with no voiced frame says nothing about pitch
                        contour_prefix[0, :, width - tail.shape[-1]:] = tail
                        contour_mask[0, width - tail.shape[-1]:] = True
                        pitch_prefix_used = int(tail.shape[-1])
                pitch_feeds.update(prefix_latents=contour_prefix, prefix_mask=contour_mask)
                pitch_feeds[DELIVERY_MODE_INPUT] = _scalar(mode_id)
            start = np.asarray(pitch_noise, np.float32).reshape(2, length)
            if self.pitch_start_scale != 1.0:   # the bundle's own start for the pitch row; drawn or given, the noise is the same
                audio = self.manifest.get("audio") or {}
                start = shape_start_noise(start, self.pitch_start_scale, 2.0 * length * audio.get("latent_hop_length", 512)
                                          / audio.get("sample_rate", 24000) / self.pitch_start_seconds)
            sampled = self._integrate(self.pitch_graphs[frames], start, frames, mask,
                                      pitch_feeds, int(pitch_steps or self.pitch_steps),
                                      str(pitch_sampler or self.pitch_sampler).lower() == "heun")
            if self.creak_rule is not None and mode_id in self.creak_rows and (self.creak_default if creak_rule is None else creak_rule):
                rule = self.creak_rule
                sampled, creak = creak_trim(sampled, sentence.phones, durations, target=float(rule["target"]),
                                            min_median_st=float(rule["min_median_st"]), sonorant_chars=str(rule["sonorant_chars"]),
                                            scale=float(self.pitch["scale"]), center=float(self.pitch["center"]),
                                            voiced_threshold=float(self.pitch["voiced_threshold"]),
                                            statement_ends=self.creak_statement_ends,
                                            applies=None if self.creak_voices is None else voice in self.creak_voices)
            expanded_melody[0, :length] = self.melody(sampled, voice, shift)
            rendered = self.rendered_contour(sampled, voice)
            if self.f0_rule is not None:
                latent_pitch = self.speech_pitch(sampled, voice, shift)
        else:
            expanded_melody[0, :length] = melody
            contour_source = "contour" if contour is not None else "score"
            if contour is None and frames in self.sung_pitch_graphs:   # singing from the score: the bundle's pitch graph
                if pitch_noise is None:
                    pitch_noise = rng.standard_normal((2, length)).astype(np.float32)
                contour = self.score_contour(melody, target, durations, voice_row=voice_id, frames=frames, noise=pitch_noise,
                                             follow=pitch_follow, level=pitch_level)
                contour_source = "pitch_graph"
            if self.f0_rule is not None:   # the contour the flow is given, else the score's own melody
                latent_pitch = self.score_pitch(melody) if contour is None else self.sung_pitch(contour)
        feeds = dict(common, span_context_hidden=hidden, prefix_latents=prefix_latents, prefix_mask=prefix_mask, expanded_melody=expanded_melody)
        # The flow's own row of a spoken target's style, where the bundle numbers it apart from the duration and pitch graphs'.
        flow_mode_id = self.flow_rows.get(mode_id, mode_id) if melody is None else mode_id
        if self.feeds_delivery_mode:
            feeds[DELIVERY_MODE_INPUT] = _scalar(flow_mode_id)
        if self.v5_2:
            feeds[CONTOUR_INPUT] = np.zeros((1, frames, 3), np.float32)
            if contour is not None:
                feeds[CONTOUR_INPUT][0, :length] = contour
        x = np.zeros((1, self.latent_dim, frames), np.float32)
        if noise is None:
            noise = rng.standard_normal((self.latent_dim, length)).astype(np.float32) * float(noise_scale)
        x[0, :, :length] = noise
        heun = str(sampler).lower() == "heun"
        no_prefix = not prefix_mask.any()
        if no_prefix and frames in self.first_graphs:
            vector_name = self.first_graphs[frames]
        flows = self.first_flow_graphs if no_prefix and frames in self.first_flow_graphs else self.flow_graphs
        # Guidance contrasts the conditioned velocity with the melody and mode switched off; it needs the stepped graph.
        guided = float(guidance) != 1.0 and (melody is not None or mode_id != self.spoken_mode)
        off = dict(feeds, expanded_melody=np.zeros_like(expanded_melody)) if guided else None
        if off is not None and self.v5_2:
            off[CONTOUR_INPUT] = np.zeros_like(feeds[CONTOUR_INPUT])
        if off is not None and self.feeds_delivery_mode:
            off[DELIVERY_MODE_INPUT] = _scalar(self.spoken_mode)
        fused = flows.get(frames) if (str(sampler).lower(), int(steps)) == self.fused_flow and not guided else None

        def velocity(current: np.ndarray, t: float) -> np.ndarray:
            on = self._run(vector_name, noise=current, time=np.array([t], np.float32), **feeds)
            if off is None or (guidance_until is not None and t >= float(guidance_until) - 1e-6):
                return on
            base = self._run(vector_name, noise=current, time=np.array([t], np.float32), **off)
            return base + float(guidance) * (on - base)

        if fused is not None:
            x = self._run(fused, noise=x, **feeds)
        for step in range(0 if fused is not None else int(steps)):
            a = velocity(x, step / steps)
            if heun:
                b = velocity(x + a / steps, (step + 1) / steps)
                x = x + (a + b) / (2 * steps)
            else:
                x = x + a / steps
            x = x * mask[:, None, :]
        metadata = dict(phones=sentence.phones, durations=durations, latent_frames=length, bucket=frames, steps=int(steps), sampler=sampler,
                        pitch_steps=int(pitch_steps or self.pitch_steps), pitch_sampler=str(pitch_sampler or self.pitch_sampler),
                        pitch_shift=shift, delivery_set=bool(present.any()),
                        fused_flow=fused is not None, flow_graph=fused if fused is not None else vector_name,
                        prefix_frames=int(prefix_mask.sum()), context_before=min(len(sentence.before_ids), self.context_phones),
                        context_after=min(len(sentence.after_ids), self.context_phones))
        if self.feeds_delivery_mode or melody is not None:
            metadata.update(delivery_mode=mode_id, melody_source="pitch_predictor" if melody is None else "score", guidance=float(guidance))
        if self.v5:
            metadata.update(pitch_prefix_frames=pitch_prefix_used)
        if flow_mode_id != mode_id:
            metadata.update(flow_delivery_mode=flow_mode_id)
        if self.v5_2 and melody is not None:
            metadata.update(contour_source=contour_source)
        if creak is not None:
            metadata.update(creak_rule=creak)
        return SentenceResult(latents=x[0, :, :length].copy(), durations=durations, bucket=frames, metadata=metadata, contour=rendered,
                              pitch=latent_pitch)

    def _integrate(self, graph: str, noise: np.ndarray, frames: int, mask: np.ndarray, feeds: Mapping[str, np.ndarray], steps: int,
                   heun: bool) -> np.ndarray:
        """The pitch predictor's contour [2, T] for ``noise`` [2, T] in a ``frames`` bucket, Euler or Heun on a uniform grid."""
        length = noise.shape[-1]
        x = np.zeros((1, noise.shape[0], frames), np.float32)
        x[0, :, :length] = noise
        for step in range(steps):
            a = self._run(graph, noise=x, time=np.array([step / steps], np.float32), **feeds)
            if heun:
                b = self._run(graph, noise=x + a / steps, time=np.array([(step + 1) / steps], np.float32), **feeds)
                x = x + (a + b) / (2 * steps)
            else:
                x = x + a / steps
            x = x * mask[:, None, :]
        return x[0, :, :length]

    def decoder_rule(self, decoder: str) -> tuple[int, int]:
        """(samples per latent frame, samples the decoder's output falls short of frames * samples_per_frame) from
        ``controls.decoders[decoder].output_samples`` ("latent_frames * 512 - 256"; Vocos) or "latent_frames * 512" (BigVGAN)."""
        spec = self.decoders.get(decoder)
        if spec is None:
            raise ValueError(f"Unknown decoder {decoder!r}; this bundle declares {', '.join(sorted(self.decoders))}")
        per_frame = int(spec.get("samples_per_frame", LATENT_HOP))
        match = _OUTPUT_RULE.match(str(spec.get("output_samples") or ""))
        if match:
            per_frame, short = int(match.group(1)), int(match.group(2) or 0)
        else:
            short = 0
        return per_frame, short

    def decode(self, latents: np.ndarray, *, voice: str, language: str, left: np.ndarray | None = None, decoder: str | None = None,
               pitch: np.ndarray | None = None, left_pitch: np.ndarray | None = None, sung: bool = False,
               rng: np.random.Generator | None = None) -> np.ndarray:
        """Waveform for ``latents`` [latent_dim, T], decoded after up to ``decoding.context_frames`` frames of ``left`` context.
        ``decoder`` names one of ``controls.decoders``; None is the bundle's speech decoder (``default_decoder``: vocos on
        every bundle that has it).

        A decoder that takes pitch and noise (v5_2) also needs ``pitch``, the Hz per latent frame of ``latents``
        (``SentenceResult.pitch``), and ``left_pitch``, the same for the frames of ``left``; ``sung`` says the values follow
        the sung rule (0 = unvoiced) rather than the speech one. Its noise is drawn from ``rng`` (a fresh generator when
        None), so a seeded generator reproduces the waveform."""
        return self.decode_with_lead(latents, voice=voice, language=language, left=left, decoder=decoder, pitch=pitch,
                                     left_pitch=left_pitch, sung=sung, rng=rng)[1]

    def decode_with_lead(self, latents: np.ndarray, *, voice: str, language: str, left: np.ndarray | None = None,
                         decoder: str | None = None, pitch: np.ndarray | None = None, left_pitch: np.ndarray | None = None,
                         sung: bool = False, rng: np.random.Generator | None = None, lead: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(lead audio, audio): decode(), and the decoder's render of up to ``lead`` samples just before the target, the end
        of the left context as decoded in the same call (streaming.JoinBlend). Fewer samples where less left context is
        decoded; none for a decoder that takes no pitch."""
        decoder = self.default_decoder if decoder is None else decoder
        latents = np.asarray(latents, np.float32).reshape(self.latent_dim, -1)
        context = np.zeros((self.latent_dim, 0), np.float32) if left is None else np.asarray(left, np.float32).reshape(self.latent_dim, -1)
        per_frame, short = self.decoder_rule(decoder)
        pitched = self.decoder_takes_pitch(decoder)
        if pitched:
            if pitch is None or np.asarray(pitch).size != latents.shape[-1]:
                raise ValueError(f"The {decoder} decoder needs the pitch of the {latents.shape[-1]} frames it decodes (SentenceResult.pitch)")
            if context.shape[-1] and (left_pitch is None or np.asarray(left_pitch).size != context.shape[-1]):
                raise ValueError(f"The {decoder} decoder needs the pitch of its left context frames (left_pitch)")
            pitch = np.asarray(pitch, np.float32).reshape(-1)
            context_pitch = np.zeros(0, np.float32) if not context.shape[-1] else np.asarray(left_pitch, np.float32).reshape(-1)
        none = np.zeros(0, np.float32)
        if decoder in self.decoder_windows and pitched:
            context = context[:, context.shape[-1] - min(self.decode_context, context.shape[-1]):]
            return self._decode_pitched_windowed(np.concatenate([context, latents], -1),
                                                 np.concatenate([context_pitch[context_pitch.size - context.shape[-1]:], pitch]),
                                                 context.shape[-1], decoder=decoder, sung=sung, rng=rng, lead=lead)
        if decoder in self.decoder_windows:
            return none, self._decode_windowed(latents, context, decoder=decoder, voice=voice, language=language)
        graphs = self.decoder_graphs.get(decoder) or {}
        limit = max(graphs) if graphs else self.max_frames
        if latents.shape[-1] > limit:   # (BigVGAN may stop below the flow's largest bucket)
            raise OverlongError(f"{latents.shape[-1]} latent frames to decode, but the {decoder} decoder supports at most {limit}.",
                                frames=latents.shape[-1], limit=limit)
        # Left context gives way to the sentence itself when both do not fit the largest bucket.
        keep = min(self.decode_context, max(0, limit - 1 - latents.shape[-1]))
        context = context[:, context.shape[-1] - min(keep, context.shape[-1]):]
        joined = np.concatenate([context, latents], -1)
        if pitched:
            return self._decode_pitched(joined, np.concatenate([context_pitch[context_pitch.size - context.shape[-1]:], pitch]),
                                        context.shape[-1], decoder=decoder, sung=sung, rng=rng, lead=lead)
        # Vocos returns frames * 512 - 256 samples, so keep one spare frame to emit the sentence's last frame in full; a
        # sentence that fills the largest bucket has its last 256 samples padded with silence instead. BigVGAN returns
        # frames * 512 samples and needs no spare frame.
        spare = 1 if short > 0 else 0
        frames, vocoder_name = self.decoder_bucket(decoder, min(joined.shape[-1] + spare, limit))
        padded = np.zeros((1, self.latent_dim, frames), np.float32)
        padded[0, :, :joined.shape[-1]] = joined
        audio = self._run(vocoder_name, latents=padded, latent_mask=_pad([True] * joined.shape[-1], frames, False),
                          voice_id=_scalar(self.voice_index(voice)), language_id=_scalar(self.language_index(language)),
                          emotion_id=_scalar(0))
        audio = np.asarray(audio, np.float32).reshape(-1)
        start, length = context.shape[-1] * per_frame, latents.shape[-1] * per_frame
        audio = audio[start:start + length]
        return none, np.clip(np.pad(audio, (0, length - audio.size)), -1.0, 1.0)

    def _decode_pitched(self, joined: np.ndarray, joined_pitch: np.ndarray, context: int, *, decoder: str, sung: bool,
                        rng: np.random.Generator | None, lead: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """decode() through a decoder that takes pitch and noise: ``joined`` [latent_dim, n] (``context`` frames of left
        context, then the target) with its pitch per latent frame. The block pitch is read off the joined curve, so the
        target's first block continues from the context's last frame; past the n valid frames the last block's pitch is
        held and the noise is zero (both ignored by the graph). Returns (the last ``lead`` samples of the context's render, or
        fewer, the target's audio)."""
        per_frame, _ = self.decoder_rule(decoder)
        count = joined.shape[-1]
        frames, graph = self.decoder_bucket(decoder, count)
        padded = np.zeros((1, self.latent_dim, frames), np.float32)
        padded[0, :, :count] = joined
        blocks = sung_block_f0(joined_pitch) if sung else speech_block_f0(joined_pitch)
        f0 = np.full((1, 2 * frames), blocks[-1] if blocks.size else 0.0, np.float32)
        f0[0, :blocks.size] = blocks
        noise = np.zeros((1, frames * per_frame), np.float32)
        rng = rng if rng is not None else np.random.default_rng()
        noise[0, :count * per_frame] = rng.standard_normal(count * per_frame).astype(np.float32)
        audio = np.asarray(self._run(graph, latents=padded, latent_mask=_pad([True] * count, frames, False), f0=f0, noise=noise),
                           np.float32).reshape(-1)
        start, length = context * per_frame, (count - context) * per_frame
        before = np.clip(audio[start - min(max(int(lead), 0), start):start], -1.0, 1.0)
        audio = audio[start:start + length]
        return before, np.clip(np.pad(audio, (0, length - audio.size)), -1.0, 1.0)

    def _decode_pitched_windowed(self, joined: np.ndarray, joined_pitch: np.ndarray, context: int, *, decoder: str, sung: bool,
                                 rng: np.random.Generator | None, lead: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """_decode_pitched through the window's one bucket graph (libscyllasband's Engine::decode_pitched_windowed): the
        sequence (``context`` frames of left context, then the target) is decoded ``window`` frames at a time as
        _decode_windowed cuts it, from one noise draw for the whole sequence and its block pitch, each window's first block
        set by carried_phase_block so the harmonic phase runs on across the cuts."""
        window_frames, overlap = self.decoder_windows[decoder]
        window, graph = self.decoder_bucket(decoder, window_frames)
        per_frame, _ = self.decoder_rule(decoder)
        count = joined.shape[-1]
        blocks = (sung_block_f0(joined_pitch) if sung else speech_block_f0(joined_pitch)).astype(np.float32)
        rng = rng if rng is not None else np.random.default_rng()
        noise = rng.standard_normal(count * per_frame).astype(np.float32)   # the draw one whole decode takes
        step = per_frame / 4 / float(self.manifest["audio"]["sample_rate"])   # half a block of samples, in seconds
        before = min(context, -(-max(int(lead), 0) // per_frame))            # context frames kept for the lead audio
        begin = context - before
        out = np.zeros((count - begin) * per_frame, np.float32)
        start = begin
        while start < count:
            first = max(0, min(start - overlap, count - window))
            last = min(count, first + window)
            keep = count if last == count else last - overlap
            valid = last - first
            latents = np.zeros((1, self.latent_dim, window), np.float32)
            latents[0, :, :valid] = joined[:, first:last]
            f0 = np.full((1, 2 * window), blocks[2 * last - 1], np.float32)
            f0[0, :2 * valid] = blocks[2 * first:2 * last]
            if first > 0:
                f0[0, 0] = carried_phase_block(blocks, 2 * first, step)
            piece_noise = np.zeros((1, window * per_frame), np.float32)
            piece_noise[0, :valid * per_frame] = noise[first * per_frame:last * per_frame]
            audio = np.asarray(self._run(graph, latents=latents, latent_mask=_pad([True] * valid, window, False), f0=f0, noise=piece_noise),
                               np.float32).reshape(-1)
            piece = audio[(start - first) * per_frame:(keep - first) * per_frame]
            out[(start - begin) * per_frame:(start - begin) * per_frame + piece.size] = piece
            start = keep
        out = np.clip(out, -1.0, 1.0)
        split = before * per_frame
        return out[split - min(max(int(lead), 0), split):split], out[split:]

    def _decode_windowed(self, latents: np.ndarray, context: np.ndarray, *, decoder: str, voice: str, language: str) -> np.ndarray:
        """decode() through the window's one bucket graph (libscyllasband's Engine::decode_windowed): the sequence (up to
        ``decoding.context_frames`` of left context, then the target) is decoded ``window`` frames at a time, each call
        keeping the frames at least ``context`` from a cut inside the sequence; the last window ends at the sequence end and
        moves left to decode a full window where it can."""
        window_frames, overlap = self.decoder_windows[decoder]
        window, graph = self.decoder_bucket(decoder, window_frames)
        per_frame, _ = self.decoder_rule(decoder)
        left = min(context.shape[-1], self.decode_context)
        sequence = np.concatenate([context[:, context.shape[-1] - left:], latents], -1)
        total = sequence.shape[-1]
        out = np.zeros(latents.shape[-1] * per_frame, np.float32)
        ids = dict(voice_id=_scalar(self.voice_index(voice)), language_id=_scalar(self.language_index(language)), emotion_id=_scalar(0))
        start = left
        while start < total:
            first = max(0, min(start - overlap, total - window))
            last = min(total, first + window)
            keep = total if last == total else last - overlap
            padded = np.zeros((1, self.latent_dim, window), np.float32)
            padded[0, :, :last - first] = sequence[:, first:last]
            audio = np.asarray(self._run(graph, latents=padded, latent_mask=_pad([True] * (last - first), window, False), **ids),
                               np.float32).reshape(-1)
            piece = audio[(start - first) * per_frame:(keep - first) * per_frame]
            out[(start - left) * per_frame:(start - left) * per_frame + piece.size] = piece
            start = keep
        return np.clip(out, -1.0, 1.0)

    def _id_to_token(self, index: int) -> str:
        if not hasattr(self, "_tokens"):
            self._tokens = {v: k for k, v in self.phone_to_id.items()}
        return self._tokens[int(index)]


def _index(path: Path) -> dict[str, int]:
    """Rows of {"id", "index"}."""
    return {str(row["id"]): int(row["index"]) for row in json.loads(path.read_text(encoding="utf-8"))}


def _number(value: Any, fallback: float) -> float:
    """A manifest number as a float; ``fallback`` for anything else."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float(fallback)


def _scalar(value: int) -> np.ndarray:
    return np.array([int(value)], np.int64)


def _pad(values: Sequence[Any] | np.ndarray, width: int, fill: Any = 0) -> np.ndarray:
    values = np.asarray(values)
    dtype = bool if values.dtype == bool else values.dtype if values.size else (bool if isinstance(fill, bool) else np.int64)
    if dtype not in (bool, np.float32) and np.issubdtype(dtype, np.integer):
        dtype = np.int64
    out = np.full((1, width), fill, dtype=dtype)
    out[0, :values.shape[0]] = values
    return out
