#!/usr/bin/env python3
"""Regenerate tests/fixtures/*.json from the Python reference runtime (no model files needed).

Usage: PYTHONPATH=<repo> python generate_fixtures.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

from scyllasband.delivery import delivery_spec, resolve_delivery
from scyllasband.engine import balanced_context
from scyllasband.events import frame_events, frames_to_durations, modifier_bits
from scyllasband.g2p import _marked_segments, punctuated_segments
from scyllasband.g2p_phrases import normalize_g2p_phrase_punctuation
from scyllasband.planner import _PARAGRAPH_RE, plan_records, records_from_text, split_for_retry, split_sentences
from scyllasband.streaming import StreamOptions, _choose, synthesize_plan_stream
from scyllasband.text_data import TEXT_DATA, forms
from scyllasband.text_normalizer import normalize_spoken_text

OUT = Path(__file__).resolve().parent / "fixtures"
REPO = Path(__file__).resolve().parents[2]
VOCAB = ["<pad>", "<unk>", "<sil>", "<pause_comma>", "<pause_semicolon>", "<pause_colon>", "<pause_dash>", "<ellipsis>", "<end_stmt>",
         "<end_question>", "<end_exclaim>", "<ctx_sentence_start>", "<ctx_continuation>", "<ctx_sentence_end>", "<ctx_chunk_continue>",
         "a", "b", "d", "e", "h", "i", "k", "l", "n", "o", "s", "t", "ə", "ɪ", "ʊ", "ˈ", "ˌ", "ː", "̃", "̩", "̪"]
TOKEN_TO_ID = {token: index for index, token in enumerate(VOCAB)}
PUNCTUATION = ["<pause_comma>", "<pause_semicolon>", "<pause_colon>", "<pause_dash>", "<ellipsis>", "<end_stmt>", "<end_question>", "<end_exclaim>"]
ACOUSTIC = ["a", "b", "d", "e", "h", "i", "k", "l", "n", "o", "s", "t", "ə", "ɪ", "ʊ"]
MODIFIERS = ["ˈ", "ˌ", "ː", "̃", "̩", "̪"]
TEXTS = [
    'You. Are. Not. It. "Really?!" she asked... Fine', "I kept the letter for years... I never opened it. Maybe I was afraid…  ok",
    "Wait — what was that? I heard it, too.", "for Death, — He kindly stopped —", "Really?! she asked.", "one two three four five six.",
    "Hello (there). [laughs] Fine!) Next? 'Quoted.' “Curly.” End", "No terminal punctuation here", "...", "Ok!!! Sure?? Yes?!?! Fine..",
    "Para one.\n\nPara two line one.\nline two.\n \n\t\nPara three.", "A -- B - C-D — E – F", "x y z, ‘a’ «b»",
    "one, two; three: four - five", "Dr. Smith arrived at 9 a.m. Then he left.", "",
    "It was only a\u2014dream, he said. A\u2014B \u2014 c--d e---f g\u2013h 3\u20135 x\u2014\u2014y \u00e9t\u00e9\u2014hiver a\u2e3ab door\u2014\u2019 well-known",
    "Well, the engineer who rebuilt the clockwork orchestra in the basement finally invited everyone to hear it play, at last.",
    "quatre-vingt-dix-sept, well-known - no; COVID-19 a\u2011b-c x--y",
]


def events_cases(rng: random.Random) -> list[dict]:
    cases = [
        dict(phones=["<sil>", "ˈ", "a", "b", "<pause_comma>", "<sil>", "h", "ː", "<end_stmt>", "<sil>"], durations=[2, 0, 3, 2, 0, 3, 2, 0, 0, 2],
             word_starts=[6], following=[]),
        dict(phones=["<sil>", "a", "<pause_comma>", "<sil>", "b", "<sil>"], durations=[1, 2, 0, 0, 2, 1], word_starts=[4], following=[]),
    ]
    for _ in range(60):
        phones, word_starts = ["<sil>"], []
        for word in range(rng.randint(1, 6)):
            if word:
                if phones[-1] != "<sil>":
                    phones.append("<sil>")
                word_starts.append(len(phones))
            for _ in range(rng.randint(1, 5)):
                if rng.random() < 0.3:
                    phones.append(rng.choice(["ˈ", "ˌ"]))
                phones.append(rng.choice(ACOUSTIC))
                if rng.random() < 0.25:
                    phones.append(rng.choice(["ː", "̃", "̩", "̪"]))
            if rng.random() < 0.4:
                for _ in range(rng.randint(1, 2)):
                    phones.append(rng.choice(PUNCTUATION))
                phones.append("<sil>")
        if phones[-1] != "<sil>":
            phones.append("<sil>")
        values = [rng.uniform(-0.5, 6.0) for _ in phones]
        durations = frames_to_durations(values, phones)
        if sum(durations) == 0:
            continue
        following = [rng.choice(ACOUSTIC + PUNCTUATION) for _ in range(rng.randint(0, 6))]
        cases.append(dict(phones=phones, durations=durations, word_starts=word_starts + ([99] if rng.random() < 0.1 else []), following=following))
    bits = modifier_bits(TOKEN_TO_ID)
    for case in cases:
        events = frame_events(case["phones"], case["durations"], case["word_starts"], case["following"], TOKEN_TO_ID, bits)
        case["expected"] = {key: value.tolist() for key, value in events.items()}
    return cases


def durations_cases(rng: random.Random) -> list[dict]:
    cases = []
    floors = random.Random(20261110)   # its own stream, so the other suites' draws stay as they were
    for _ in range(40):
        phones = [rng.choice(ACOUSTIC + MODIFIERS + PUNCTUATION + ["<sil>"]) for _ in range(rng.randint(1, 20))]
        values = [rng.choice([rng.uniform(-1, 8), float(rng.randint(0, 6)) + 0.5, 2.5, 0.5, 1.5, 0.4999]) for _ in phones]
        values = [float(f"{v:.4f}") if rng.random() < 0.5 else v for v in values]
        import numpy as np
        values = np.asarray(values, np.float32).tolist()
        scale = rng.choice([1.0, 1 / 0.75, 1 / 1.25, 1 / 1.1])
        pause_scale = rng.choice([1.0, 1.0, float(np.exp(0.13)), float(np.exp(-0.26)), 1.3])
        silences = [i for i, p in enumerate(phones) if p == "<sil>"]
        min_pauses = sorted(floors.sample(silences, floors.randint(0, min(2, len(silences))))) if floors.random() < 0.4 else []
        min_pause_frames = floors.choice([0.3 * 24000 / 512, 6.5, 3.0])
        cases.append(dict(phones=phones, values=values, scale=scale, pause_scale=pause_scale, min_pauses=min_pauses,
                          min_pause_frames=min_pause_frames,
                          expected=frames_to_durations(values, phones, scale=scale, pause_scale=pause_scale, min_pauses=min_pauses,
                                                       min_pause_frames=min_pause_frames)))
    return cases


def context_cases(rng: random.Random) -> list[dict]:
    cases = [dict(before=list(range(10)), target=[99] * 4, after=list(range(20, 30)), width=10),
             dict(before=[1, 2], target=[9], after=list(range(20, 30)), width=8),
             dict(before=list(range(300)), target=list(range(600)), after=[], width=512)]
    for _ in range(40):
        cases.append(dict(before=[rng.randint(3, 80) for _ in range(rng.randint(0, 200))], target=[rng.randint(3, 80) for _ in range(rng.randint(1, 60))],
                          after=[rng.randint(3, 80) for _ in range(rng.randint(0, 200))], width=rng.choice([16, 64, 128, 512])))
    for case in cases:
        span, segments = balanced_context(case["before"], case["target"], case["after"], case["width"])
        case["expected"] = dict(span=span, segments=segments)
    return cases


def delivery_cases() -> list[dict]:
    specs = [None, "default", " Neutral ", "intensity=1", "intensity=1,pace=-0.5,pitch=2", "pace=-3", "pitch=2.5", " intensity = 1 ",
             "intensity=1 , pace=0.25", "energy=3", "whisper=on", "intensity=abc", "intensity=1,intensity=2", "tempo=1", "intensity", "",
             "intensity=1e0", "pace=.5", "pace=2.", "intensity=nan", "intensity=inf", "pace=Default", "pitch=auto", "Intensity=-1.5",
             "side=1", "side=-2,pitch_height=0.5", "pitch_height=-7.25", " Side = 1 , intensity=0.5", "side=default,pitch_height=auto",
             "side=abc", "pitch_height=nan", "side=1,side=0", "side=", "pitch_height=1e1,pace=3"]
    cases = []
    for spec in specs:
        try:
            resolved = resolve_delivery(spec)
            cases.append(dict(spec=spec, error=False, resolved=resolved, spec_text=delivery_spec(resolved)))
        except ValueError:
            cases.append(dict(spec=spec, error=True))
    return cases


def text_cases() -> dict:
    sentences, retry, paragraphs, segments, phrase = [], [], [], [], []
    for text in TEXTS:
        sentences.append(dict(text=text, expected=split_sentences(text)))
        paragraphs.append(dict(text=text, expected=[p for p in _PARAGRAPH_RE.split(text) if p.strip()]))
        phrase.append(dict(text=text, expected=normalize_g2p_phrase_punctuation(text)))
        for max_chars in (140, 10):
            segments.append(dict(text=text, max_chars=max_chars,
                                 expected=[[segment, list(tokens)] for segment, tokens in punctuated_segments(text, max_chars=max_chars)],
                                 tight=[tight for _, _, tight in _marked_segments(text, max_chars=max_chars)]))
        for min_share in (0.0, 0.1, 0.3):
            try:
                retry.append(dict(text=text, min_share=min_share, expected=split_for_retry(text, min_share=min_share)))
            except ValueError:
                retry.append(dict(text=text, min_share=min_share, error=True))
    return dict(sentences=sentences, retry=retry, paragraphs=paragraphs, segments=segments, phrase=phrase)


def choose_cases(rng: random.Random) -> list[dict]:
    """Target-end choices over candidate silences built as the streaming loop builds them."""
    cases = []
    for _ in range(400):
        shortest, longest = rng.choice([(6, 12), (10, 40), (64, 420)])
        first = rng.random() < 0.35
        index, frames, stops = rng.randint(0, 4), 0, []
        for _ in range(rng.randint(1, 12)):
            index += rng.randint(1, 30)
            frames += rng.randint(0, longest // 3 + 1)
            stops.append((index, rng.choices(["sentence", "clause", "word", "paragraph"], weights=[3, 3, 4, 1])[0], frames))
        if rng.random() < 0.4:
            stops[-1] = (stops[-1][0], "end", stops[-1][2])
        candidates = []
        for stop in stops:               # a paragraph or record ends the target once it is long enough
            candidates.append(stop)
            if stop[1] == "end" or (stop[1] == "paragraph" and stop[2] >= shortest):
                break
        expected = _choose([(i, kind) for i, kind, _ in candidates], {i: f for i, _, f in candidates}, first, shortest, longest)
        cases.append(dict(candidates=[list(c) for c in candidates], first=first, shortest=shortest, longest=longest, expected=expected))
    return cases


def stream_cases() -> dict:
    """Targets the Python streaming loop chooses with the fake graphs of tests/test_runtime.py (one frame per phone and
    silence, none for punctuation; trained range 6 to 12 frames; a span wide enough for the measuring window)."""
    spec = importlib.util.spec_from_file_location("scyllasband_test_runtime", REPO / "tests" / "test_runtime.py")
    fakes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fakes)
    text = lambda value: records_from_text(value, voice="scylla", language=None)  # noqa: E731
    scenarios = [
        ("short sentences join", text("ab. ab. ab ab ab. ab ab."), 1.0),
        ("short last sentence", text("ab ab. ab."), 1.0),
        ("short first sentence", text("ab. ab ab ab ab."), 1.0),
        ("fill", text("ab. ab. ab. ab. ab. ab. ab. ab."), 1.0),
        ("no punctuation", text("ab ab ab ab ab ab ab ab"), 1.0),
        ("slow", text("ab. ab. ab. ab. ab. ab."), 2.0),
        ("short paragraphs", text("ab.\n\nab."), 1.0),
        ("short records", [dict(text="ab.", voice="scylla"), dict(text="ab.", voice="scylla")], 1.0),
        ("chains", [dict(text="ab.", voice="scylla"), dict(text="ab.", voice="scylla", delivery="intensity=1")], 1.0),
        ("long paragraph", text("ab ab. ab ab.\n\nab ab."), 1.0),
        ("clauses", text("ab ab, ab ab ab; ab ab: ab ab ab, ab. ab ab ab ab, ab ab ab ab ab. ab, ab ab ab ab ab ab, ab ab."), 1.0),
        ("clauses fast", text("ab ab, ab ab ab; ab ab: ab ab ab, ab. ab ab ab ab, ab ab ab ab ab. ab, ab ab ab ab ab ab, ab ab."), 0.5),
        ("words", text(" ".join(["ab"] * 40)), 0.6),
        ("mixed", [dict(text="ab ab ab. ab, ab.\n\nab ab ab ab ab ab ab ab ab ab ab ab ab.", voice="scylla"),
                   dict(text="ab. ab ab ab ab ab ab ab, ab ab ab.", voice="scylla"),
                   dict(text="ab ab ab ab ab.", voice="scylla", delivery="intensity=1")], 1.0),
    ]
    controls = dict(chunking=dict(min_target_frames=6, max_target_frames=12), span_conditioning=dict(context_max_phones=256, context_phones_each_side=8))
    cases = []
    for name, records, frames_per_phone in scenarios:
        engine = fakes._fake_engine(frames_per_phone, **controls)
        plan = plan_records(records, resolve_language=lambda voice, language: "en_us")
        targets = []
        for event in synthesize_plan_stream(engine, plan, StreamOptions(steps=1, seed=0)):
            if event.type == "audio_chunk":
                meta = event.metadata
                targets.append(dict(chunk_id=event.chunk.chunk_id, text=event.chunk.text, index=event.chunk.index, phones=meta["phones"],
                                    durations=meta["durations"], latent_frames=meta["latent_frames"], context_before=meta["context_before"],
                                    context_after=meta["context_after"], prefix_frames=meta["prefix_frames"], seed=meta["seed"]))
        chunks = [dict(chunk.to_dict(), delivery=delivery_spec(chunk.delivery)) for chunk in plan.chunks]
        cases.append(dict(name=name, frames_per_phone=frames_per_phone, chunks=chunks, targets=targets))
    with tempfile.TemporaryDirectory() as tmp:     # the fake bundle, for the native fake graphs to load
        bundle = fakes._fake_bundle(Path(tmp), controls=controls)
        files = {str(path.relative_to(bundle)): json.loads(path.read_text()) if path.suffix == ".json" else None
                 for path in sorted(bundle.rglob("*")) if path.is_file()}
    return dict(bundle=files, cases=cases)


def records_cases() -> dict:
    """Plans of records (planner.plan_records through the runtime: voice and language checks, delivery forms, chains) and a
    records stream with pause_ms, from the Python runtime on the fake bundle (one voice, scylla / en_us)."""
    spec = importlib.util.spec_from_file_location("scyllasband_test_runtime", REPO / "tests" / "test_runtime.py")
    fakes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fakes)
    from scyllasband.runtime import ScyllasBandRuntime
    controls = dict(chunking=dict(min_target_frames=6, max_target_frames=12), span_conditioning=dict(context_max_phones=256, context_phones_each_side=8))
    S = "scylla"
    scenarios = [
        ("one record", [dict(text="ab. ab ab.\n\nab.", voice=S)], True),
        ("records join one chain", [dict(text="ab.", voice=S), dict(text="ab ab.", voice=S, language="en_us")], True),
        ("language spellings", [dict(text="ab.", voice=S, language="EN-US"), dict(text="ab.", voice=S, language="english"),
                                dict(text="ab.", voice=S, language="en"), dict(text="ab.", voice=S, language=" ")], True),
        ("delivery string", [dict(text="ab.", voice=S, delivery="intensity=1,pace=-0.5"), dict(text="ab.", voice=S, delivery="pace=-0.5,intensity=1")], True),
        ("delivery default", [dict(text="ab.", voice=S), dict(text="ab.", voice=S, delivery="default"), dict(text="ab.", voice=S, delivery={}),
                              dict(text="ab.", voice=S, delivery=dict(intensity=None, pace="default", pitch=" Auto "))], True),
        ("delivery mapping", [dict(text="ab.", voice=S, delivery=dict(intensity=1, pace="-0.5")), dict(text="ab.", voice=S, delivery=dict(pitch=5))], True),
        ("delivery fields", [dict(text="ab.", voice=S, intensity=1, pace=-0.5), dict(text="ab.", voice=S, delivery="intensity=1,pace=-0.5"),
                             dict(text="ab.", voice=S, pitch=-9)], True),
        ("empty record between", [dict(text="ab.", voice=S), dict(text="", voice=S, delivery="intensity=2"), dict(text="ab.", voice=S)], True),
        ("empty record same key", [dict(text="ab.", voice=S), dict(text=None, voice=S), dict(text="ab.", voice=S)], True),
        ("voice padded", [dict(text="ab.", voice="  scylla ")], True),
        ("no normalize", [dict(text="ab 12.", voice=S)], False),
        ("normalize", [dict(text="ab 12.", voice=S)], True),
        ("no voice", [dict(text="ab.", voice=S), dict(text="ab.", voice=" ")], True),
        ("missing voice", [dict(text="ab.")], True),
        ("unknown voice", [dict(text="ab.", voice="nobody")], True),
        ("unsupported language", [dict(text="ab.", voice=S, language="fr")], True),
        ("emotion", [dict(text="ab.", voice=S, emotion="happy")], True),
        ("fields and delivery", [dict(text="ab.", voice=S, intensity=1, delivery="pace=1")], True),
        ("old keys", [dict(text="ab.", voice=S, delivery=dict(energy=1))], True),
        ("old keys string", [dict(text="ab.", voice=S, delivery="valence=1")], True),
        ("extra keys", [dict(text="ab.", voice=S, delivery=dict(tempo=1, speed=2, intensity=1))], True),
        ("boolean", [dict(text="ab.", voice=S, delivery=dict(intensity=True))], True),
        ("not a number", [dict(text="ab.", voice=S, delivery=dict(pace="fast"))], True),
        ("not finite", [dict(text="ab.", voice=S, delivery=dict(pitch="nan"))], True),
        ("not finite field", [dict(text="ab.", voice=S, pace="-inf")], True),
        ("delivery number", [dict(text="ab.", voice=S, delivery=5)], True),
        ("duplicate string", [dict(text="ab.", voice=S, delivery="intensity=1,intensity=2")], True),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        bundle = fakes._fake_bundle(Path(tmp), controls=controls)
        files = _bundle_files(bundle)
        runtime = ScyllasBandRuntime(fakes._fake_engine(1.0, **controls), bundle_dir=bundle, backend="onnx")
        cases = []
        for name, records, normalize in scenarios:
            try:
                plan = runtime.plan_records(records, normalize=normalize).to_dict()
                cases.append(dict(name=name, records=records, normalize=normalize, plan=plan))
            except ValueError as exc:
                cases.append(dict(name=name, records=records, normalize=normalize, error=str(exc)))
        records = [dict(text="ab. ab.", voice=S), dict(text="ab.", voice=S, delivery="intensity=1"), dict(text="", voice=S, pace=1),
                   dict(text="ab ab.", voice=S), dict(text="ab.", voice=S)]
        targets = []
        for event in runtime.synthesize_stream(records, pause_ms=100.0, steps=1, seed=0):
            if event.type == "audio_chunk":
                zeros = 0
                while zeros < event.audio.size and event.audio[zeros] == 0.0:
                    zeros += 1
                targets.append(dict(chunk_id=event.chunk.chunk_id, chain_id=event.chunk.chain_id, samples=int(event.audio.size), leading_zeros=zeros,
                                    seed=event.metadata["seed"]))
    return dict(bundle=files, cases=cases, pause=dict(records=records, pause_ms=100.0, targets=targets))


def _bundle_files(bundle: Path) -> dict:
    return {str(path.relative_to(bundle)): json.loads(path.read_text()) if path.suffix == ".json" else None
            for path in sorted(bundle.rglob("*")) if path.is_file()}


def _run_length(values) -> list:
    """[[value, count], ...] of a float32 waveform (the fake decoders return constants)."""
    out = []
    for value in (float(v) for v in values):
        if out and out[-1][0] == value:
            out[-1][1] += 1
        else:
            out.append([value, 1])
    return out


def singing_cases() -> dict:
    """The singing planner and renderer of scyllasband/singing.py on the fake v4 bundle of tests/test_runtime.py: scores, the
    phrase plan (phones, durations, melody), what a sung phrase feeds the graphs and the song it returns. The fake G2P spells
    letters (e -> o), so words use a, b, h, l, o, w and e; at 1200 bpm a beat is 0.05 s, so phrases fit the 16-frame buckets."""
    import numpy as np
    from scyllasband import singing
    spec = importlib.util.spec_from_file_location("scyllasband_test_runtime", REPO / "tests" / "test_runtime.py")
    fakes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fakes)
    score = dict(text="hello bob wow", bpm=1200, style="pop",
                 notes=[["hello", "C4", 2], ["-", "rest", 6], ["bob~1", "D4", 1], ["bob~2", "E4", 1], ["wow", "G4", 2]])
    scores = dict(
        basic=score,
        ballad=dict(score, style="ballad"),
        syllables=dict(text="hellow how", bpm=1200, style="pop", notes=[["hel~1", "A3", 1], ["low~2", "B3", 1], ["how", "C#4", 2]]),
        melisma=dict(bpm=1200, style="sung", notes=[["how~1", "Bb3", 1], ["how~2", "F#4", 1], ["-", "rest", 0.5], ["wow", "G5", 1.5]]),
        continuous=dict(text="how bob wow hello below allow", bpm=1200, style="pop",
                        notes=[["how", "C4", 1], ["bob", "D4", 1], ["wow", "E4", 1], ["hello", "F4", 1.5], ["below", "G4", 1], ["allow", "A4", 1]]),
        string_numbers=dict(text=" Bob  WOW ", bpm="1200", style=" Pop ", notes=[["bob", "c4", "2"], ["wow", "d#4", 2.5]]),
        many_rests=dict(text="bob how wow", bpm=1200, style="ballad",
                        notes=[["-", "rest", 1], ["bob", "C3", 1], ["-", "r", 2], ["how", "E3", 1], ["-", "", 6], ["wow", "G3", 1], ["-", "rest", 1]]),
    )
    errors = [
        [1, 2], dict(bpm=0, notes=[["a", "C4", 1]]), dict(bpm="fast", notes=[["a", "C4", 1]]), dict(notes=[["a", "C4", 1]]),
        dict(bpm=100, style="jazz", notes=[["a", "C4", 1]]), dict(bpm=100, notes=[]), dict(bpm=100, notes="abc"),
        dict(bpm=100, notes=[["a", "C4"]]), dict(bpm=100, notes=[["a", "C4", "long"]]), dict(bpm=100, notes=[["a", "C4", -1]]),
        dict(bpm=100, notes=[["a", "H4", 1]]), dict(bpm=100, notes=[["a", "C", 1]]), dict(bpm=100, notes=[["a~2", "C4", 1]]),
        dict(bpm=100, notes=[["a~x", "C4", 1]]), dict(bpm=100, notes=[["~1", "C4", 1]]), dict(bpm=100, notes=[["-", "rest", 1]]),
        dict(text="other words", bpm=100, notes=[["a", "C4", 1]]), dict(bpm=100, notes=[["a~1", "C4", 1], ["-", "rest", 1], ["a~2", "D4", 1]]),
    ]
    parse = []
    for name, data in scores.items():
        parse.append(dict(name=name, score=data, expected=singing.parse_score(data).to_dict(), error=False))
    for data in errors:
        try:
            singing.parse_score(data)
            raise AssertionError(f"expected a ScoreError for {data}")
        except singing.ScoreError:
            parse.append(dict(name=json.dumps(data)[:60], score=data, error=True))
    notes = []
    for name in ["C4", "c4", "D#4", "Bb3", "bb3", "F#3", "E♭5", "G♯2", "B#3", "Cb4", "A-1", "C10", " G4 ", "rest", "-", "r", "", "REST",
                 "H4", "C", "4C", "C#", "Cx4", "é4"]:
        try:
            notes.append(dict(name=name, midi=singing.note_to_midi(name), error=False))
        except singing.ScoreError:
            notes.append(dict(name=name, error=True))
    names = [dict(midi=m, name=singing.midi_to_note(m)) for m in (-13, -1, 0, 11, 12, 59, 60, 61, 127, 128)]
    registers = []
    for pitched in ([60, 62, 64], [48], [72, 76, 79], [36, 40], [84, 88], [55, 67]):
        for center in (None, 58.35, 50.0, 49.0, 59.0, 63.0):
            data = dict(bpm=120, notes=[[f"w{i}", singing.midi_to_note(m), 1] for i, m in enumerate(pitched)])
            registers.append(dict(score=data, center=center, shift=singing.register_shift(singing.parse_score(data), center)))
    controls = dict(chunking=dict(min_target_frames=6, max_target_frames=12), span_conditioning=dict(context_max_phones=256, context_phones_each_side=8))
    guided = json.loads(json.dumps(fakes.V4_DELIVERY_MODES))
    guided["singing"].update(guidance=2.0, voice_midi_center=dict(scylla=63.0))
    plans = []
    for name, data in scores.items():
        for register, transpose, pad, max_seconds in ((True, 0, 0.02, None), (False, 0, 0.02, None), (True, -5, 0.02, None), (True, 0, 0.01, 0.12)):
            engine = fakes._fake_engine(v4=True)
            try:
                plan = singing.plan_song(data, engine, "scylla", "en_us", register=register, transpose=transpose, pad=pad, max_seconds=max_seconds)
            except Exception as error:   # noqa: BLE001 - a phrase longer than the fake buckets
                plans.append(dict(score=data, register=register, transpose=transpose, pad=pad, max_seconds=max_seconds, error=type(error).__name__))
                continue
            plans.append(dict(score=data, register=register, transpose=transpose, pad=pad, max_seconds=max_seconds, error=None,
                              register_shift=plan.register_shift, mode_id=plan.mode_id, seconds=plan.seconds,
                              phrases=[dict(start=p.phrase.start, end=p.phrase.end, text=p.phrase.text, phones=list(p.sentence.phones),
                                            word_starts=list(p.sentence.word_starts), durations=list(p.durations), frames=p.frames,
                                            melody=[float(v) for v in np.asarray(p.melody, np.float32).reshape(-1)]) for p in plan.phrases]))
    sings = []
    for bundle, data, kwargs in (("v4", score, {}), ("v4", dict(score, style="ballad"), {}), ("v4", score, dict(steps=2, sampler="euler", decoder="vocos")),
                                 ("v4_guided", score, dict(steps=1, sampler="euler")), ("v4_guided", score, dict(steps=1, sampler="heun", guidance=1.0)),
                                 ("v4_guided", scores["melisma"], dict(steps=1, sampler="euler", transpose=3))):
        engine = fakes._fake_engine(v4=True, **({"delivery_modes": guided} if bundle == "v4_guided" else {}))
        engine._fake.calls.clear()
        result = singing.sing(engine, data, "scylla", "en_us", seed=5, pad=0.02, **kwargs)
        calls = []
        for call in engine._fake.calls:
            row = dict(name=call["name"])
            if call["name"].startswith("vector_estimator"):
                row.update(mode=int(call["delivery_mode_id"][0]), melody_zero=bool((call["expanded_melody"] == 0).all()), time=float(call["time"][0]))
            calls.append(row)
        meta = result.metadata
        sings.append(dict(bundle=bundle, score=data, options=kwargs, calls=calls, audio=_run_length(result.audio),
                          metadata=dict(decoder=meta["decoder"], steps=meta["steps"], sampler=meta["sampler"], guidance=meta["guidance"],
                                        mode=meta["mode"], mode_id=meta["mode_id"], register_shift=meta["register_shift"], transpose=meta["transpose"],
                                        seconds=meta["seconds"], phrases=[dict(text=p["text"], frames=p["frames"], bucket=p["bucket"], seed=p["seed"],
                                                                               seconds=p["seconds"], durations=p["durations"]) for p in meta["phrases"]])))
    # Speech on the v4 bundle: the targets of the v3 loop, with delivery_mode_id = 0 on every flow call.
    speech = []
    for text, frames_per_phone in (("ab. ab ab ab ab.", 1.0), ("ab ab, ab ab ab; ab ab: ab ab ab, ab.", 1.0)):
        engine = fakes._fake_engine(frames_per_phone, v4=True, **controls)
        plan = plan_records(records_from_text(text, voice="scylla", language=None), resolve_language=lambda voice, language: "en_us")
        targets = []
        for event in synthesize_plan_stream(engine, plan, StreamOptions(steps=1, seed=0)):
            if event.type == "audio_chunk":
                meta = event.metadata
                targets.append(dict(chunk_id=event.chunk.chunk_id, text=event.chunk.text, phones=meta["phones"], durations=meta["durations"],
                                    latent_frames=meta["latent_frames"], prefix_frames=meta["prefix_frames"], delivery_mode=meta["delivery_mode"]))
        modes = sorted({int(c["delivery_mode_id"][0]) for c in engine._fake.calls if c["name"].startswith("vector_estimator")})
        speech.append(dict(chunks=[dict(chunk.to_dict(), delivery=delivery_spec(chunk.delivery)) for chunk in plan.chunks],
                           frames_per_phone=frames_per_phone, targets=targets, flow_modes=modes))
    bundles = {}
    with tempfile.TemporaryDirectory() as tmp:
        bundles["v4"] = _bundle_files(fakes._fake_bundle(Path(tmp) / "v4", v4=True))
        bundles["v4_guided"] = _bundle_files(fakes._fake_bundle(Path(tmp) / "guided", v4=True, controls=dict(delivery_modes=guided)))
        bundles["v4_speech"] = _bundle_files(fakes._fake_bundle(Path(tmp) / "speech", v4=True, controls=controls))
        bundles["v3"] = _bundle_files(fakes._fake_bundle(Path(tmp) / "v3"))
    return dict(bundles=bundles, parse=parse, notes=notes, names=names, registers=registers, plans=plans, sings=sings, speech=speech)


def v5_cases(rng: random.Random) -> dict:
    """The v5 rules against the Python runtime on the fake v5 bundle of tests/test_v5.py: the non-verbal spellings and phones,
    the minimum lengths of an opening "Uh-uh", bundles the contract refuses, the targets of the streaming loop (the phone
    minimum, pause marks, styles and what each graph is fed), and singing (lyrics read as a phrase and cut into words, their
    timing, styles, the register floor, guidance and the decoder rule)."""
    import sys
    from scyllasband import singing
    from scyllasband.contract import BundleError, validate_bundle_layout
    from scyllasband.events import opening_minimums
    from scyllasband.runtime import ScyllasBandRuntime
    from scyllasband.text_normalizer import nonverbal_spellings
    sys.path.insert(0, str(REPO / "tests"))
    import test_v5 as fakes

    # --- spellings: every variant in every casing, alone and between characters that do and do not end a word ---------------
    variants = ["uhuh", "nuhuh", "hehheh", "ah-ha-ha", "a-ha-ha", "ah ha ha", "ah‑ha‑ha", "a‑ha-ha", "a-hem", "a‑hem", "pst", "sh",
                "uh-uh", "ahaha", "ah-ha ha", "ah  ha ha", "a ha ha", "ahh-ha-ha", "shh", "psst", "ahem", "uhuhuh", "hehhehheh",
                "ah-ha-ha-ha", "ſh", "pſt", "ahem-", "ps t", "s h"]
    casings = [str.lower, str.upper, str.capitalize, lambda v: v[:-1].lower() + v[-1:].upper(), lambda v: v[:1].lower() + v[1:].upper()]
    befores = ["", " ", "x", "X", "'", "’", "-", "‑", "(", '"', "1", "é", "\n", "—", ". "]
    afters = ["", " ", "x", "Z", "'", "’", "-", "‑", ".", ",", "!", "?", "…", ";", ":", " .", "  !", " x", "\n", " \n", "\t,", ")", "1", "é", " and", " — "]
    texts = []
    for variant in variants:
        for casing in casings:
            word = casing(variant)
            texts.append(word)
            texts.extend(rng.choice(befores) + word + rng.choice(afters) for _ in range(10))
    texts += ["Uhuh, no. Nuhuh! HEHHEH... A-hem. Pst! Sh.", "sh, sh, she said sh", "Ah-ha-ha and ah ha ha, a-ha-ha", "Pst pst PST pSt",
              "push ah-ha-han uhuhs", "Sh", "sh\n", "sh \n\n", "Sh  ", "sh x", "", "   ", "UHUH NUHUH", "uhuh‑nuhuh", "It's uhuh's"]
    spellings = [dict(text=text, language="en_us", expected=nonverbal_spellings(text, language="en_us")) for text in dict.fromkeys(texts)]
    for language in ("en_gb", "en", "", "de", "vi", "es"):
        spellings += [dict(text=text, language=language, expected=nonverbal_spellings(text, language=language)) for text in texts[-15:]]

    # --- opening minimums ---------------------------------------------------------------------------------------------------
    word = ["ʌ", "̃", "ʔ", "<sil>", "ʌ", "̃"]
    pool = ["<sil>", "n", "ˈ", "a", "b", "<end_stmt>", "<nonverbal>", "ʌ"]
    opening = []
    for _ in range(400):
        phones = []
        for _ in range(rng.randint(1, 4)):
            phones += [rng.choice(pool) for _ in range(rng.randint(0, 4))]
            phones += word if rng.random() < 0.8 else word[:rng.randint(1, 5)]
        phones += [rng.choice(pool) for _ in range(rng.randint(0, 3))]
        durations = [rng.randint(0, 14) for _ in phones]
        starts = sorted(rng.sample(range(len(phones)), k=rng.randint(0, min(5, len(phones)))))
        opening.append(dict(phones=phones, durations=durations, sentence_starts=starts, expected=opening_minimums(phones, durations, starts)))

    bundles: dict[str, dict] = {}

    def engine_of(name: str, frames_per_phone: float = 1.0, *, mutate=None, **controls):
        engine = fakes._v5_engine(frames_per_phone, mutate=mutate, **controls)
        bundle = Path(engine._tmp.name) / "bundle"
        bundles.setdefault(name, _bundle_files(bundle))
        return engine, bundle

    # --- the G2P with and without the non-verbal table ----------------------------------------------------------------------
    phonemize = []
    engine, _ = engine_of("default")
    for text in ["aha", "haha", "ha ha", "ha ha ha", "ha ha ha ha", "ha ha ha ha ha", '"uh uh" hello', "uh uh, hello.", "(hmm) hello", "hmm, ha, ha!",
                 "HAHA hello", "ha-ha", "hello aha's", "nuh uh", "uh huh", "'ha' ha", "ha (ha)", "ha, ha", "uhuh", "hello mm ow", "nuh uh uh",
                 "ha) ha", "ha (ha ha", "Ha HA ha.", "hello hahaha hello", "ah ahh aw aww", "hello", "below allow"]:
        for nonverbal in (True, False):
            result = engine.phonemize(text, language="en_us", nonverbal=nonverbal)
            phonemize.append(dict(text=text, nonverbal=nonverbal, phones=result["phones"], word_starts=result["word_starts"],
                                  word_boundary_candidates=result["word_boundary_candidates"]))

    # --- bundles the contract refuses ---------------------------------------------------------------------------------------
    def edit(path, value=None, *, delete=False):
        def mutate(manifest):
            node = manifest
            for key in path[:-1]:
                node = node[key]
            if delete:
                del node[path[-1]]
            else:
                node[path[-1]] = value
        return mutate

    def v4_inputs(manifest):
        manifest["components"]["duration_predictor"]["inputs"].remove("style_id")

    refused = []
    for name, mutate, same_message in (
            ("named v5", edit(["controls", "graph_input_contract"], "scyllasband_measured_controls_v5"), True),
            ("no identity asset", edit(["assets", "voice_identity"], delete=True), False),
            ("identity file missing", edit(["assets", "voice_identity"], "assets/none.json"), True),
            ("modes disabled", edit(["controls", "delivery_modes", "enabled"], False), True),
            ("no spoken row", edit(["controls", "delivery_modes", "ids"], dict(rap=1)), True),
            ("no trained list", edit(["controls", "delivery_modes", "duration_styles_trained"], delete=True), True),
            ("spoken not trained", edit(["controls", "delivery_modes", "duration_styles_trained"], ["rap"]), True),
            ("trained without a row", edit(["controls", "delivery_modes", "duration_styles_trained"], ["spoken", "chant"]), True),
            ("no pause marks", edit(["controls", "pause_marks"], delete=True), True),
            ("pause marks unsaid", edit(["controls", "pause_marks"], dict(token="<nonverbal>")), True),
            ("pause mark outside the vocabulary", edit(["controls", "pause_marks"], dict(token="<hum>", default="all")), True),
            ("quiet pauses need no token", edit(["controls", "pause_marks"], dict(default="none")), True),
            ("no style input", v4_inputs, False),
            ("unknown contract", edit(["controls", "graph_input_contract"], "scyllasband_measured_controls_v6"), False)):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = fakes._v5_bundle(Path(tmp), mutate=mutate)
            try:
                validate_bundle_layout(bundle)
                error = None
            except BundleError as exc:
                error = str(exc)
            refused.append(dict(name=name, bundle=_bundle_files(bundle), error=error, same_message=same_message and error is not None))
    with tempfile.TemporaryDirectory() as tmp:   # an identity table without the bundle's voice
        bundle = fakes._v5_bundle(Path(tmp))
        (bundle / "assets/voice_identity.json").write_text(json.dumps(dict(dim=4, voices=dict(other=[0.0] * 4))))
        try:
            validate_bundle_layout(bundle)
            raise AssertionError("expected a BundleError")
        except BundleError as exc:
            refused.append(dict(name="no vector for the voice", bundle=_bundle_files(bundle), error=str(exc), same_message=True))

    # --- the streaming loop -------------------------------------------------------------------------------------------------
    S = "scylla"
    passage = fakes.PASSAGE
    three = dict(passage, chunking={**passage["chunking"], "min_target_phones": 3})

    def wide(manifest):   # room for an opening "Uh-uh" at its minimum lengths
        manifest["controls"]["target_buckets"]["buckets"][1]["latent_frames"] = 96

    long_targets = dict(chunking=dict(min_target_frames=3, max_target_frames=90), span_conditioning=dict(context_max_phones=128, context_phones_each_side=8))
    variants_ = dict(three=dict(controls=three), passage=dict(controls=passage), quiet=dict(controls=dict(passage, pause_marks=dict(default="none"))),
                     wide=dict(controls=dict(long_targets, chunking={**long_targets["chunking"], "min_target_phones": 3}), mutate=wide),
                     twelve=dict(controls=long_targets, mutate=wide))
    text = lambda value: records_from_text(value, voice=S, language=None)   # noqa: E731
    scenarios = [
        ("short joins the next", "three", text("ab. ab ab."), {}, 1.0),
        ("short last joins the one before", "three", text("ab ab. ab."), {}, 1.0),
        ("short takes part of the next", "three", text("ab. ab ab ab ab."), {}, 1.0),
        ("short last takes part of the one before", "three", text("ab ab ab ab. ab."), {}, 1.0),
        ("lone short", "three", text("ab."), {}, 1.0),
        ("new chain", "three", [dict(text="ab.", voice=S), dict(text="ab.", voice=S, delivery="intensity=1")], {}, 1.0),
        ("paragraphs", "three", text("ab.\n\nab ab."), {}, 1.0),
        ("several short", "three", text("ab. ab. ab. ab ab ab. ab. ab."), {}, 1.0),
        ("marks are not counted", "three", text("aha, ab. ab."), {}, 1.0),
        ("frames alone", "passage", text("ab. ab ab. ab ab. ab."), {}, 1.0),
        ("pause marks", "passage", text("ab, ab. ab ab? ab."), {}, 1.0),
        ("quiet pauses", "quiet", text("ab, ab. ab ab? ab."), {}, 1.0),
        ("rap", "passage", text("ab ab. ab ab, ab."), dict(style="rap"), 1.0),
        ("rap in capitals with a pitch shift", "passage", [dict(text="ab ab. ab ab.", voice=S, pitch=1.5)], dict(style=" RAP "), 1.0),
        ("rap takes no intensity", "passage", [dict(text="ab ab.", voice=S, intensity=1)], dict(style="rap"), 1.0),
        ("rap takes no pace in a later record", "passage", [dict(text="ab ab.", voice=S), dict(text="ab.", voice=S, pace=1, intensity=-1)],
         dict(style="rap"), 1.0),
        ("a sung style is not spoken", "passage", text("ab ab."), dict(style="jazz"), 1.0),
        ("an unknown style", "passage", text("ab ab."), dict(style="opera"), 1.0),
        ("spoken by name", "passage", text("ab ab."), dict(style="spoken"), 1.0),
        ("the delivery changes", "passage", [dict(text="ab ab ab.", voice=S), dict(text="ab ab ab.", voice=S, delivery="pitch=1")], {}, 1.0),
        ("a pause between chains", "passage", [dict(text="ab ab ab.", voice=S), dict(text="ab ab ab.", voice=S, delivery="pitch=1")],
         dict(pause_ms=50.0), 1.0),
        ("opening uh-uh", "wide", text("Uh-uh, ab ab. Nuhuh! ab uhuh ab. Uh uh."), {}, 2.0),
        ("opening uh-uh in later sentences", "wide", text("ab ab ab. Uh-uh. ab ab, nuh-uh ab.\n\nNuh-uh, ab ab ab ab."), {}, 2.0),
        ("typed variants", "wide", text("A-hem. Hehheh, ab! Ah-ha-ha... ab uhuh."), {}, 1.0),
        ("twelve phones", "twelve", text("ab. ab ab ab ab ab ab ab ab. ab ab. ab ab ab ab ab ab ab ab ab ab. ab."), {}, 1.0),
        ("twelve phones in paragraphs", "twelve", text("ab ab.\n\nab ab ab ab ab ab ab.\n\nab."), {}, 1.0),
    ]
    streams = []
    for name, variant, records, options, frames_per_phone in scenarios:
        spec = variants_[variant]
        engine, bundle = engine_of(variant, frames_per_phone, mutate=spec.get("mutate"), **spec["controls"])
        runtime = ScyllasBandRuntime(engine, bundle_dir=bundle, backend="onnx")
        case = dict(name=name, bundle=variant, records=records, options=options, frames_per_phone=frames_per_phone,
                    plan=runtime.plan_records(records).to_dict())
        engine._fake.calls.clear()
        try:
            targets = []
            for event in runtime.synthesize_stream(records, steps=1, seed=0, **options):
                if event.type == "audio_chunk":
                    meta = event.metadata
                    targets.append(dict(chunk_id=event.chunk.chunk_id, text=event.chunk.text, samples=int(event.audio.size),
                                        **{key: meta[key] for key in ("phones", "durations", "latent_frames", "prefix_frames", "pitch_prefix_frames",
                                                                      "delivery_mode", "delivery_set", "delivery", "seed", "context_before",
                                                                      "context_after")}))
            case.update(targets=targets, calls=_graph_calls(engine))
        except ValueError as exc:
            case.update(error=str(exc))
        streams.append(case)

    # --- singing: lyrics as a phrase, cut into the score's words ------------------------------------------------------------
    lines = []
    table = dict(fakes.SungLyricsV5Test.LINES)
    table.update({"i know": [["a", "ɪ"], ["n", "ˈ", "o", "ʊ"]], "I know": [["a", "ɪ"], ["n", "ˈ", "o", "ʊ"]],
                  "for i know": [["f", "ɔ", "ː", "ɹ", "a", "ɪ"], ["n", "ˈ", "o", "ʊ"]], "for": [["f", "ɔ", "ː"]], "i": [["ˈ", "a", "ɪ"]],
                  "know": [["n", "ˈ", "o", "ʊ"]], "i'm i'll i'd i've": [["a", "ɪ", "m"], ["a", "ɪ", "l"], ["a", "ɪ", "d"], ["a", "ɪ", "v"]],
                  "it is i": [["ɪ", "t"], ["ɪ", "z"], ["ˈ", "a", "ɪ"]], "si i": [["s", "i"], ["i"]], "it": [["ˈ", "ɪ", "t"]], "is": [["ˈ", "ɪ", "z"]],
                  "and i i": [["æ", "n", "d", "a", "ɪ", "a", "ɪ"]], "and": [["ˈ", "æ", "n", "d"]],
                  "mm i": [["m", "̩", "ː"], ["ˌ", "a", "ɪ"]], "mm": [["m", "̩", "ː"]],
                  "the the way on": [["ð", "ə", "ð", "ə", "w", "ˈ", "e", "ɪ", "ɒ", "n"]], "see see ah ah": [["s", "ˈ", "i", "ː", "s", "ˈ", "i", "ː", "ɑ", "ː"], ["ɑ", "ː"]]})
    g2p = fakes._line_g2p(table)
    for words, language in ((["to", "me"], "en_us"), (["on", "the", "way"], "en_us"), (["far", "away"], "en_gb"), (["see", "ah"], "en_us"),
                            (["a", "b", "c"], "en_us"), (["i", "know"], "en_us"), (["I", "know"], "en_gb"), (["for", "i", "know"], "en_gb"),
                            (["for", "i", "know"], "de"), (["i'm", "i'll", "i'd", "i've"], "en_us"), (["it", "is", "i"], "en_us"), (["si", "i"], "it"),
                            (["and", "i", "i"], "en_us"), (["mm", "i"], "en_us"), (["the", "the", "way", "on"], "en_us"),
                            (["see", "see", "ah", "ah"], "en_us")):
        try:
            lines.append(dict(words=words, language=language, expected=singing.line_phones(words, g2p, language)))
        except singing.ScoreError as exc:
            lines.append(dict(words=words, language=language, error=str(exc)))
    timing = []
    sounds = ["a", "e", "o", "ᵻ", "ɪ", "b", "t", "s", "m", "ɹ", "ˈ", "ː", "̩", "ˌ"]
    for index in range(300):
        groups = [[rng.choice(sounds) for _ in range(rng.randint(1, 7))] for _ in range(rng.randint(1, 5))]
        phones, starts = singing.word_layout(groups)
        cursor, words = rng.randint(0, 4), []
        for group in groups:
            first = cursor + rng.randint(0, 3)
            cursor = first + rng.randint(1, 20)
            words.append((first, cursor))
        if index % 25 == 0:
            phones[rng.randrange(1, len(phones) - 1)] = "<sil>"   # not one word between two silences (or the same layout)
            groups = None
        total, share = cursor + rng.randint(-3, 6), rng.choice([0.51, 0.42, 0.3, 0.8])
        case = dict(groups=groups, phones=phones, word_starts=starts, words=[[f"w{i}", *span] for i, span in enumerate(words)], total=total, share=share)
        try:
            case.update(expected=singing.score_durations(phones, starts, [fakes._word(f"w{i}", *span) for i, span in enumerate(words)], total, share))
        except singing.ScoreError as exc:
            case.update(error=str(exc))
        timing.append(case)

    # --- singing: plans and songs on the fake bundle ------------------------------------------------------------------------
    modes = json.loads(json.dumps(fakes.V5_DELIVERY_MODES))
    floor = json.loads(json.dumps(modes))
    floor["singing"]["register_floor"] = "F2"
    half = json.loads(json.dumps(modes))
    half["singing"]["guidance_steps"] = "first_half"
    last = json.loads(json.dumps(modes))
    last["singing"]["guidance_steps"] = "last"
    unsaid = json.loads(json.dumps(modes))
    del unsaid["singing"]["guidance"]
    moved = dict(modes, ids=dict(fakes.STYLE_IDS, spoken=4, jazz=0, rap=6))

    def renamed(required, graphs=True):
        def mutate(manifest):
            spec = dict(manifest["controls"]["decoders"].pop("bigvgan"), component="vocoder_wave")
            spec.pop("required", None)
            if required is not None:
                spec["required"] = required
            manifest["controls"]["decoders"]["wave"] = spec
            manifest["controls"]["delivery_modes"]["singing"]["decoder"] = "wave"
            for bucket in manifest["controls"]["target_buckets"]["buckets"]:
                graph = bucket.pop("vocoder_bigvgan")
                if graphs:
                    bucket["vocoder_wave"] = graph
        return mutate

    sung = dict(default=dict(), floor=dict(delivery_modes=floor), half=dict(delivery_modes=half), last=dict(delivery_modes=last),
                unsaid=dict(delivery_modes=unsaid), moved=dict(delivery_modes=moved), wave=dict(mutate=renamed(None)),
                wave_needed=dict(mutate=renamed(True, graphs=False)), wave_spare=dict(mutate=renamed(False, graphs=False)))

    def sung_engine(name):
        spec = dict(sung[name])
        return engine_of("sung_" + name, mutate=spec.pop("mutate", None), **spec)[0]

    score = fakes.SCORE
    low = dict(bpm=1200, notes=[["hello", "C2", 2], ["bob", "C5", 2]])
    scores = dict(pop=score, folk=dict(score, style="folk"), lullaby=dict(score, style="lullaby"), ballad=dict(score, style=" Ballad "),
                  sung=dict(score, style="sung"), rap=dict(score, style="rap"), spoken=dict(score, style="spoken"), low=low,
                  unvoiced=dict(text="hello bob wow how", bpm=1200, style="rock",
                                notes=[["hello", "C4", 2], ["bob", "x", 1], ["-", "x", 1], ["wow~1", "X", 1], ["wow~2", "E4", 1], ["-", "rest", 6],
                                       ["how", " x ", 2]]),
                  nonverbal=dict(bpm=1200, style="pop", notes=[["aha", "C4", 2], ["hello", "D4", 2], ["haha", "E4", 2]]),
                  syllables=dict(text="hellow how", bpm=1200, style="jazz", notes=[["hel~1", "A3", 1], ["low~2", "B3", 1], ["how", "C#4", 2]]),
                  continuous=dict(text="how bob wow hello below allow", bpm=1200, style="soul",
                                  notes=[["how", "C4", 1], ["bob", "D4", 1], ["wow", "E4", 1], ["hello", "F4", 1.5], ["below", "G4", 1], ["allow", "A4", 1]]))
    plans = []
    for bundle in ("default", "floor", "moved"):
        engine = sung_engine(bundle)
        for name, data in scores.items():
            for register, transpose in ((True, 0), (False, 0), (True, -5)):
                case = dict(bundle="sung_" + bundle, name=name, score=data, register=register, transpose=transpose)
                try:
                    plan = singing.plan_song(data, engine, S, "en_us", register=register, transpose=transpose, pad=fakes.PAD)
                    case.update(register_shift=plan.register_shift, mode=plan.mode, mode_id=plan.mode_id, seconds=plan.seconds,
                                phrases=[dict(start=p.phrase.start, end=p.phrase.end, text=p.phrase.text, phones=list(p.sentence.phones),
                                              word_starts=list(p.sentence.word_starts), durations=list(p.durations), frames=p.frames,
                                              notes=[n.name for n in p.phrase.notes],
                                              melody=[float(v) for v in np.asarray(p.melody, np.float32).reshape(-1)]) for p in plan.phrases])
                except ValueError as exc:   # ScoreError, or a phrase longer than the fake buckets
                    case.update(error=str(exc), error_type=type(exc).__name__)
                plans.append(case)
    sings = []
    for bundle, data, kwargs in (("default", dict(score, style="folk"), dict(steps=2)), ("default", score, dict(steps=1, sampler="euler", guidance=1.0)),
                                 ("default", scores["unvoiced"], dict(steps=1, decoder="vocos")), ("half", score, dict(steps=4)),
                                 ("half", score, dict(steps=3, sampler="euler")), ("last", score, {}), ("unsaid", score, {}),
                                 ("unsaid", score, dict(steps=1, guidance=1.0)), ("moved", dict(score, style="jazz"), dict(steps=1)),
                                 ("wave", score, dict(steps=1, guidance=1.0)), ("wave", score, dict(steps=1, guidance=1.0, decoder="vocos")),
                                 ("wave_needed", score, dict(steps=1, guidance=1.0)), ("wave_spare", score, dict(steps=1, guidance=1.0)),
                                 ("floor", low, dict(steps=1))):
        engine = sung_engine(bundle)
        engine._fake.calls.clear()
        case = dict(bundle="sung_" + bundle, score=data, options=kwargs)
        try:
            result = singing.sing(engine, data, S, "en_us", seed=5, pad=fakes.PAD, **kwargs)
            meta = result.metadata
            case.update(calls=_graph_calls(engine), audio=_run_length(result.audio),
                        metadata=dict(decoder=meta["decoder"], steps=meta["steps"], sampler=meta["sampler"], guidance=meta["guidance"],
                                      guidance_steps=meta.get("guidance_steps"), mode=meta["mode"], mode_id=meta["mode_id"],
                                      register_shift=meta["register_shift"], seconds=meta["seconds"],
                                      phrases=[dict(text=p["text"], frames=p["frames"], bucket=p["bucket"], seed=p["seed"], seconds=p["seconds"],
                                                    durations=p["durations"]) for p in meta["phrases"]]))
        except ValueError as exc:
            case.update(error=str(exc))
        sings.append(case)
    styles = {"sung_" + name: singing.singing_styles(sung_engine(name)) for name in ("default", "moved")}
    return dict(spellings=spellings, opening=opening, phonemize=phonemize, refused=refused, bundles=bundles, streams=streams, lines=lines,
                line_table=table, timing=timing, plans=plans, sings=sings, styles=styles, identity=fakes.IDENTITY)


def v5_2_cases(rng: random.Random) -> dict:
    """The rules of a v5_2 bundle against the Python runtime on the fake bundle of tests/test_v5_2.py: pitch per block, the
    creak rule, the pitch a target keeps, what a decoder that takes pitch and noise is fed, and singing without guidance."""
    import sys
    from scyllasband import singing
    from scyllasband.engine import Engine, creak_trim, speech_block_f0, sung_block_f0
    sys.path.insert(0, str(REPO / "tests"))
    spec = importlib.util.spec_from_file_location("scyllasband_test_v5_2", REPO / "tests" / "test_v5_2.py")
    fakes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fakes)
    numbers = lambda values: [float(v) for v in np.asarray(values, np.float32).reshape(-1)]  # noqa: E731

    blocks = []
    for frames in (1, 2, 3, 5, 9, 40):
        for _ in range(6):
            hz = (100.0 * 2.0 ** rng_array(rng, frames, 0.0, 2.0)).astype(np.float32)
            blocks.append(dict(rule="speech", hz=numbers(hz), expected=numbers(speech_block_f0(hz))))
            voiced = np.asarray([rng.random() < rng.choice([0.2, 0.6, 1.0]) for _ in range(frames)])
            sung = np.where(voiced, hz * 2, 0.0).astype(np.float32)
            blocks.append(dict(rule="sung", hz=numbers(sung), expected=numbers(sung_block_f0(sung))))
    blocks.append(dict(rule="sung", hz=[0.0, 0.0, 0.0], expected=[0.0] * 6))

    creak = []
    phones_pool = ["<sil>", "a", "b", "h", "l", "o", "w", "<end_stmt>", "ˈ", "ə"]
    for index in range(120):
        phones = [rng.choice(phones_pool) for _ in range(rng.randint(1, 14))]
        durations = [rng.randint(0, 9) for _ in phones]
        total = sum(durations)
        line = np.asarray([rng.gauss(0.3 if index % 4 else -1.0, 0.8) for _ in range(total)], np.float32)
        walk, voicing = 0.0, []
        for _ in range(total):
            walk = max(-1.5, min(1.5, walk + rng.gauss(0.0, 0.6)))
            voicing.append(walk)
        contour = np.stack([line, np.asarray(voicing, np.float32)]) if total else np.zeros((2, 0), np.float32)
        rule = dict(target=rng.choice([0.1, 0.1, 0.05, 0.3]), min_median_st=7.0, sonorant_chars="aolwə")
        out, record = creak_trim(contour, phones, durations, scale=6.0, center=10.0, voiced_threshold=0.5, **rule)
        creak.append(dict(contour=numbers(contour), phones=phones, durations=durations, rule=rule, expected=numbers(out), record=record))

    bundles: dict[str, dict] = {}

    def engine_of(name: str, **options):
        engine = fakes._engine(**options)
        bundles.setdefault(name, _bundle_files(Path(engine._tmp.name) / "bundle"))
        return engine

    def old_vocoder(manifest):
        manifest["components"]["vocoder_8"]["inputs"] = ["latents", "latent_mask", "voice_id", "language_id", "emotion_id"]

    def undeclared(manifest):
        del manifest["controls"]["decoders"]

    def broken_rule(manifest):
        manifest["controls"]["creak_rule"]["target"] = 1.5
    refused = []
    for name, mutate in (("old_vocoder", old_vocoder), ("undeclared", undeclared), ("broken_rule", broken_rule)):
        with tempfile.TemporaryDirectory() as tmp:
            bundles[name] = _bundle_files(fakes._v5_2_bundle(Path(tmp), mutate=mutate))
        refused.append(name)

    engine = engine_of("default", **fakes.WIDE)
    engine_of("no_rule", creak=None, **fakes.WIDE)
    engine_of("rule_off", creak=dict(fakes.CREAK_RULE, default=False), **fakes.WIDE)
    pitch = []
    for shift in (0.0, 2.0, -1.5):
        contour = np.stack([rng_array(rng, 12, -1.5, 3.0), rng_array(rng, 12, -1.0, 1.0)]).astype(np.float32)
        melody = np.stack([rng_array(rng, 12, -0.5, 0.5), rng_array(rng, 12, 0.0, 1.0),
                           np.asarray([float(rng.random() < 0.7) for _ in range(12)])], -1).astype(np.float32)
        pitch.append(dict(contour=numbers(contour), shift=shift, speech=numbers(engine.speech_pitch(contour, "scylla", shift)),
                          melody=numbers(melody), sung=numbers(engine.sung_pitch(melody))))

    decodes = []
    for frames, left, sung in ((3, 0, False), (3, 6, False), (7, 2, False), (5, 0, True), (12, 6, False)):
        latents, context = np.full((24, frames), 0.5, np.float32), np.full((24, left), 0.25, np.float32)
        hz = (100.0 * 2.0 ** rng_array(rng, frames, 0.0, 2.0)).astype(np.float32)
        if sung:
            hz[[0, 3]] = 0.0
        left_hz = (100.0 * 2.0 ** rng_array(rng, left, 0.0, 2.0)).astype(np.float32)
        engine._fake.calls.clear()
        audio = engine.decode(latents, voice="scylla", language="en_us", left=context if left else None, pitch=hz,
                              left_pitch=left_hz if left else None, sung=sung, rng=np.random.default_rng(0))
        call = engine._fake.calls[-1]
        valid = int(call["latent_mask"].sum())
        decodes.append(dict(frames=frames, left=left, sung=sung, pitch=numbers(hz), left_pitch=numbers(left_hz), graph=call["name"],
                            bucket=int(call["latents"].shape[-1]), valid=valid, samples=int(audio.size),
                            blocks=numbers(call["f0"][0, 2 * (valid - frames):2 * valid])))

    sung = engine_of("sung")
    result = singing.sing(sung, fakes.SCORE, "scylla", "en_us", seed=5, pad=fakes.PAD)
    flows = [c for c in sung._fake.calls if c["name"].startswith("vector_estimator")]
    sing_case = dict(score=fakes.SCORE, flow_calls=len(flows), modes=sorted({int(c["delivery_mode_id"][0]) for c in flows}),
                     decoder=result.metadata["decoder"], steps=result.metadata["steps"], guidance=result.metadata["guidance"],
                     frames=[p["frames"] for p in result.metadata["phrases"]], samples=int(result.audio.size))
    plan = singing.plan_song(fakes.SCORE, sung, "scylla", "en_us", pad=fakes.PAD)
    sing_case["plan"] = [dict(phones=list(item.sentence.phones), durations=list(item.durations), word_starts=list(item.sentence.word_starts),
                              end=item.phrase.end) for item in plan.phrases]
    marked = singing.mark_sounded_rests(["<sil>", "a", "<sil>", "b", "<sil>", "o", "<sil>"], [20, 3, 15, 2, 14, 4, 30], [3, 5], "<nonverbal>", 15)
    sing_case["marked"] = [list(part) for part in marked]
    sing_case["blocks"] = [numbers(sung_block_f0(sung.sung_pitch(item.melody))) for item in plan.phrases]
    try:
        singing.sing(sung, fakes.SCORE, "scylla", "en_us", guidance=3.0, pad=fakes.PAD)
    except ValueError as error:
        sing_case["guidance_error"] = str(error)
    from scyllasband.engine import edge_silence
    edges = []
    for _ in range(40):
        phones = [rng.choice(phones_pool) for _ in range(rng.randint(1, 10))]
        durations = [rng.randint(0, 6) for _ in phones]
        audio = np.asarray([rng.uniform(0.2, 1.0) for _ in range(4 * sum(durations))], np.float32)
        lead, tail, ramp = rng.random() < 0.8, rng.random() < 0.8, rng.choice([3, 6, 10])
        out, lead_samples, tail_samples = edge_silence(audio, phones, durations, lead=lead, tail=tail, ramp=ramp, hop=4)
        edges.append(dict(audio=numbers(audio), phones=phones, durations=durations, lead=lead, tail=tail, ramp=ramp, expected=numbers(out),
                          lead_samples=lead_samples, tail_samples=tail_samples))
    edged = engine_of("edges", edge_silence=dict(default=True, styles=["rap"], ramp_samples=100), **fakes.WIDE)
    edge_plan = plan_records(records_from_text("wow wow wow. bob wow.", voice="scylla", language=None),
                             resolve_language=lambda voice, language: "en_us", nonverbal_spellings=True)
    edge_stream = [event.metadata.get("edge_silence") for event in synthesize_plan_stream(edged, edge_plan, StreamOptions(steps=1, seed=3, style="rap"))
                   if event.type == "audio_chunk"]
    # One syllable per note: words of one to four notes over random phones, against singing.score_durations.
    syllable_timing = []
    vowel_pool, consonant_pool = ["a", "o", "ə", "ɪ", "ʊ"], ["b", "h", "l", "w", "t", "s"]
    for _ in range(200):
        phones, starts, words, notes, at = ["<sil>"], [], [], [], rng.uniform(0.05, 0.3)
        for w in range(rng.randint(1, 4)):
            if w:
                starts.append(len(phones))
            for _ in range(rng.randint(1, 4)):
                phones += [rng.choice(consonant_pool) for _ in range(rng.randint(0, 2))]
                if rng.random() < 0.3:
                    phones.append("ˈ")
                phones += [rng.choice(vowel_pool) for _ in range(rng.choice([1, 1, 1, 2, 3]))]
            phones += [rng.choice(consonant_pool) for _ in range(rng.randint(0, 2))] + ["<sil>"]
            begin, spans = at, []
            for _ in range(rng.randint(1, 4)):
                length = rng.choice([0.05, 0.12, 0.25, 0.5, 0.8])
                spans.append((at, at + length))
                at += length
            words.append((begin, at))
            notes += [[None if rng.random() < 0.05 else 60, a, b] for a, b in spans]
            at += rng.choice([0.0, 0.0, 0.3])
        total = int(round(at * 24000 / 512)) + 2
        share = rng.choice([0.51, 0.42])
        expected = singing.score_durations(phones, starts, [singing.Word(f"w{i}", a, b) for i, (a, b) in enumerate(words)], total, share,
                                           notes=[singing.Note("n", midi, a, b) for midi, a, b in notes])
        syllable_timing.append(dict(phones=phones, word_starts=starts, words=[list(w) for w in words], notes=notes, total=total, share=share,
                                    expected=expected))
    # A bundle with the pitch graph for singing from the score: the pitch each phrase keeps, given noise of all ones.
    def with_pitch_graph(manifest):
        inputs = ["noise", "time", "expanded_phone_ids", "voice_id", "latent_mask", "expanded_melody", "expanded_phone_position"]
        for bucket in manifest["controls"]["target_buckets"]["buckets"]:
            name = "sung_pitch_estimator" + ("_8" if bucket["latent_frames"] == 8 else "")
            bucket["sung_pitch_estimator"] = name
            manifest["components"][name] = dict(artifacts=dict(onnx=dict(path=f"onnx/{name}.onnx", format="onnx")), inputs=inputs,
                                                outputs=["velocity"], required=False)
        manifest["controls"]["delivery_modes"]["singing"]["pitch_model"] = dict(bucket_key="sung_pitch_estimator",
                                                                                sampler=dict(default="heun", steps=3))
    graphed = engine_of("sung_graph", mutate=with_pitch_graph)
    (graphed.bundle_dir / "onnx/sung_pitch_estimator.onnx").write_bytes(b"")
    (graphed.bundle_dir / "onnx/sung_pitch_estimator_8.onnx").write_bytes(b"")
    bundles["sung_graph"] = _bundle_files(graphed.bundle_dir)
    pitch_graph = []
    for item in singing.plan_song(fakes.SCORE, graphed, "scylla", "en_us", pad=fakes.PAD).phrases:
        result = graphed.synthesize_sentence(item.sentence, voice="scylla", language="en_us", delivery=(np.zeros((1, 5), np.float32), np.zeros((1, 5), bool)),
                                             steps=1, sampler="euler", durations=item.durations, melody=item.melody, delivery_mode=1,
                                             pitch_noise=np.ones((2, item.frames), np.float32), noise=np.ones((24, item.frames), np.float32))
        pitch_graph.append(dict(pitch=numbers(result.pitch), source=result.metadata["contour_source"]))
    # Sung diction and rules a bundle states itself: the plans the Python planner gives.
    def stated_rules(manifest):
        manifest["controls"]["delivery_modes"]["singing"].update(
            timing=dict(syllable_per_note=True), phrase_room=dict(to_next_phrase=False, last_phrase_seconds=0.1),
            phrase_fade=dict(fade_seconds=0.01, silent_tail_seconds=0.0), gap_marks=dict(token="<nonverbal>", min_frames=2, after_first_word=True),
            diction=dict(substitute=dict(o="a", w="l")))
    stated = engine_of("sung_stated", mutate=stated_rules)
    stated_plan = [dict(phones=list(item.sentence.phones), durations=list(item.durations), word_starts=list(item.sentence.word_starts), end=item.phrase.end)
                   for item in singing.plan_song(fakes.SCORE, stated, "scylla", "en_us", pad=fakes.PAD).phrases]
    stated_song = singing.sing(stated, fakes.SCORE, "scylla", "en_us", seed=5, pad=fakes.PAD)
    # The consonant fit and the beat shift on random phrases, against the Python functions.
    fit_classes = dict(affricate=["ab"], stop=["b", "t"], fricative=["h", "s"], liquid=["l", "w"])
    fit_targets = dict(affricate=[5, 5, 5], stop=[4, 3, 3], fricative=[5, 4, 4], liquid=[4, 4, 5])
    fit_strip, fit_vowels = "ˈˌː", "aoə"   # the tables a bundle may list: here the stress mark is stripped and d is no class
    fits = []
    for _ in range(200):
        phones, starts = ["<sil>"], []
        for w in range(rng.randint(1, 4)):
            if w:
                starts.append(len(phones))
            phones += [rng.choice(["a", "o", "ə", "b", "t", "h", "s", "l", "w", "d", "ˈ"]) for _ in range(rng.randint(1, 6))] + ["<sil>"]
        durations = [0 if p == "ˈ" else rng.randint(0, 12) for p in phones]
        fitted = singing.consonant_fit(phones, durations, starts, fit_classes, fit_targets, strip=fit_strip, vowels=frozenset(fit_vowels))
        fits.append(dict(phones=phones, durations=durations, word_starts=starts, fitted=fitted,
                         shifted=singing.beat_shift(phones, fitted, 3, strip=fit_strip, vowels=frozenset(fit_vowels))))
    # engine.carried_phase_block over random block pitch; a decode through the decoder's window (8 frames, 2 of context): the
    # graph, the pitch each call is fed, and the audio's blocks (zero noise on the C++ side: each sample is its block / 1000).
    from scyllasband.engine import carried_phase_block
    phase_blocks = []
    for _ in range(40):
        count = rng.randint(6, 60)
        blocks_hz = (100.0 * 2.0 ** rng_array(rng, count, 0.0, 2.5)).astype(np.float32)
        block = rng.randrange(0, count - 2)
        step = rng.choice([512 / 4 / 24000, 256 / 4 / 24000])
        phase_blocks.append(dict(blocks=numbers(blocks_hz), block=block, step=step, expected=carried_phase_block(blocks_hz, block, step)))

    def with_window(manifest):
        manifest["controls"]["decoders"]["pulse"]["window"] = dict(frames=8, context=2)
    windowed = engine_of("windowed", mutate=with_window, **fakes.WIDE)

    def window_only(manifest):   # the decoder at the window's bucket only
        with_window(manifest)
        for bucket in manifest["controls"]["target_buckets"]["buckets"]:
            if bucket["latent_frames"] != 8:
                manifest["components"].pop(bucket.pop("vocoder"))
    engine_of("window_only", mutate=window_only, **fakes.WIDE)
    frames, left = 12, 4
    hz = (100.0 * 2.0 ** rng_array(rng, frames, 0.0, 2.0)).astype(np.float32)
    left_hz = (100.0 * 2.0 ** rng_array(rng, left, 0.0, 2.0)).astype(np.float32)
    windowed._fake.calls.clear()
    window_lead, window_audio = windowed.decode_with_lead(np.full((24, frames), 0.5, np.float32), voice="scylla", language="en_us",
                                                          left=np.full((24, left), 0.25, np.float32), pitch=hz, left_pitch=left_hz,
                                                          rng=np.random.default_rng(0), lead=700)
    window_calls = [c for c in windowed._fake.calls if c["name"].startswith("vocoder")]
    joined_blocks = speech_block_f0(np.concatenate([left_hz, hz]))
    windowed_case = dict(frames=frames, left=left, pitch=numbers(hz), left_pitch=numbers(left_hz), lead=700, lead_samples=int(window_lead.size),
                         graph=window_calls[0]["name"], calls=[numbers(c["f0"][0]) for c in window_calls], samples=int(window_audio.size),
                         blocks=numbers(joined_blocks[2 * left:]))
    # streaming.JoinBlend over random targets: what each one plays and carries over, then the passage's end.
    from scyllasband.streaming import JoinBlend
    joins = []
    for _ in range(40):
        hold, fade = rng.choice([(8, 4), (6, 6), (5, 1), (9, 2), (4, 0)])
        blend, steps = JoinBlend(hold, fade), []
        for _ in range(rng.randint(1, 5)):
            audio = rng_array(rng, rng.randint(0, 3 * hold), -1.0, 1.0).astype(np.float32)
            lead = rng_array(rng, rng.choice([blend.lead, blend.lead, blend.lead + 3, max(0, blend.lead - 1), 0]), -1.0, 1.0).astype(np.float32)
            out, carried = blend.push(lead, audio)
            steps.append(dict(lead=numbers(lead), audio=numbers(audio), out=numbers(out), carried=carried, held=blend.lead))
        joins.append(dict(hold=hold, fade=fade, steps=steps, finish=numbers(blend.finish())))
    rap_row, _ = engine.speech_style("rap")
    stream_records = records_from_text("wow wow wow. bob wow.", voice="scylla", language=None)
    plan = plan_records(stream_records, resolve_language=lambda voice, language: "en_us", nonverbal_spellings=True)
    stream_frames = [event.metadata["latent_frames"] for event in synthesize_plan_stream(engine, plan, StreamOptions(steps=1, seed=3))
                     if event.type == "audio_chunk"]
    # The pitch settings of a sung request: the offset rule on random phrases, and the pitch the bundle above keeps with them.
    from scyllasband.engine import sung_pitch_offset
    pitch_offsets = []
    for index in range(60):
        melody_rows, at = [], 0
        while at < rng.randint(4, 90):
            count = rng.randint(1, 22)
            if rng.random() < 0.25:
                melody_rows += [(0.0, 0.0, 0.0)] * count
            else:
                note = rng.randint(-12, 12) / 24.0
                melody_rows += [(note, j / count, 1.0) for j in range(count)]
            at += count
        melody = np.asarray(melody_rows, np.float32)
        length = melody.shape[0]
        sounding = melody[:, 2] > 0.5
        base = np.zeros(length, np.float32)
        if sounding.any():
            carried = np.maximum.accumulate(np.where(sounding, np.arange(length), -1))
            base = melody[np.where(carried < 0, int(np.argmax(sounding)), carried), 0]
        offset = np.asarray([rng.gauss(rng.choice([-0.2, 0.1]), 0.4) for _ in range(length)], np.float32)
        voicing = np.asarray([rng.gauss(0.6, 1.0) for _ in range(length)], np.float32)
        follow, level, glide = rng.choice([1.0, 0.5, 0.25, 0.0]), index % 3 != 0, rng.choice([3.28125, 1.0, 6.5])
        expected, removed = sung_pitch_offset(offset, voicing, melody, base, follow=follow, level=level, scale=24.0, glide_frames=glide)
        pitch_offsets.append(dict(melody=numbers(melody), base=numbers(base), offset=numbers(offset), voicing=numbers(voicing), follow=follow,
                                  level=level, glide=glide, expected=[float(v) for v in expected], removed=removed))
    pitch_graph_set = []
    for item in singing.plan_song(fakes.SCORE, graphed, "scylla", "en_us", pad=fakes.PAD).phrases:
        result = graphed.synthesize_sentence(item.sentence, voice="scylla", language="en_us", delivery=(np.zeros((1, 5), np.float32), np.zeros((1, 5), bool)),
                                             steps=1, sampler="euler", durations=item.durations, melody=item.melody, delivery_mode=1,
                                             pitch_noise=np.ones((2, item.frames), np.float32), noise=np.ones((24, item.frames), np.float32),
                                             pitch_follow=0.25, pitch_level=True)
        pitch_graph_set.append(dict(pitch=numbers(result.pitch)))
    return dict(pitch_offsets=pitch_offsets, pitch_graph_set=pitch_graph_set,
                blocks=blocks, creak=creak, bundles=bundles, refused=refused, pitch=pitch, decodes=decodes, sing=sing_case,
                rap=dict(row=rap_row, flow_row=engine.flow_rows[rap_row]), edges=edges, edge_stream=edge_stream, joins=joins, phase_blocks=phase_blocks, windowed=windowed_case, syllable_timing=syllable_timing, pitch_graph=pitch_graph, fits=dict(classes=fit_classes, targets=fit_targets, strip=fit_strip, vowels=fit_vowels, cases=fits), stated_plan=stated_plan, stated_samples=int(stated_song.audio.size),
                stream=dict(records=stream_records, frames=stream_frames))


def v5_3_cases(rng: random.Random) -> dict:
    """Non-verbal marks against the Python runtime on the fake bundle of tests/test_v5_3.py: the marks in the phones, the
    frames and events of marked phones, the bundles the contract refuses, and what speech gives the graphs."""
    import sys
    from scyllasband.runtime import ScyllasBandRuntime
    sys.path.insert(0, str(REPO / "tests"))
    spec = importlib.util.spec_from_file_location("scyllasband_test_v5_3", REPO / "tests" / "test_v5_3.py")
    fakes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fakes)
    mark, long = fakes.SPAN_MARK, fakes.SPAN_LONG
    ids = dict(fakes.PHONE_IDS)
    bits = modifier_bits(ids)

    events, durations = [], []
    pool = ["a", "b", "h", "o", "ʊ", "ˈ", "ː"]
    for _ in range(80):
        phones, word_starts = ["<sil>"], []
        for word in range(rng.randint(1, 6)):
            if word:
                if rng.random() < 0.3:
                    phones.append(rng.choice(["<pause_comma>", "<end_stmt>", "<end_question>"]))
                phones.append("<sil>")
                word_starts.append(len(phones))
            if rng.random() < 0.6:
                phones.append(mark)
                if rng.random() < 0.4:
                    phones.append(long)
            phones += [rng.choice(pool) for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.5:
            phones.append("<end_stmt>")
        phones.append("<sil>")
        values = [rng.choice([rng.uniform(0, 5), 0.4, 2.5]) for _ in phones]
        values = np.asarray(values, np.float32).tolist()
        frames = frames_to_durations(values, phones)
        durations.append(dict(phones=phones, values=values, scale=1.0, pause_scale=1.0, min_pauses=[], min_pause_frames=0.0, expected=frames))
        expected = frame_events(phones, frames, word_starts, [], ids, bits)
        events.append(dict(phones=phones, durations=frames, word_starts=word_starts, following=[],
                           expected={key: value.tolist() for key, value in expected.items()}))

    bundles: dict[str, dict] = {}
    quiet = dict(pause_marks=dict(token="<nonverbal>", default="none"))

    def engine_of(name: str, frames_per_phone: float = 1.0, **options):
        engine = fakes._engine(frames_per_phone, **options)
        bundle = Path(engine._tmp.name) / "bundle"
        bundles.setdefault(name, _bundle_files(bundle))
        return engine, bundle

    variants = dict(marked=dict(quiet, **fakes.PASSAGE), unmarked=dict(quiet, contract=fakes.GRAPH_CONTRACT_V5_2, marks=None, **fakes.PASSAGE),
                    earlier=dict(quiet, contract=fakes.GRAPH_CONTRACT_V5_2, **fakes.PASSAGE),
                    limited=dict(quiet, marks=dict(fakes.MARKS, languages=["en-GB", "vi"]), **fakes.PASSAGE),
                    listed=dict(quiet, marks=dict(fakes.MARKS, languages=["vi", "en_us"]), **fakes.PASSAGE),
                    off=dict(quiet, marks=dict(fakes.MARKS, enabled=False), **fakes.PASSAGE),
                    untyped=dict(quiet, marks=dict(fakes.MARKS, default="none"), **fakes.PASSAGE),
                    sounded=dict(fakes.PASSAGE))
    phonemize = []
    texts = ["ab oh, ohh. ha ha uh ab", "z ab oh uh ab", "Oh! OHH? oh-h o'h", "uh-huh ab", "ab uhhuh.", "oh", "ohh ohh", "ha ha ha", "haha oh",
             '"oh" (ohh) ab', "hello below", "z oh", "z oh ohh ab", "uh uh, hello.", "ab, oh; ohh: uh - ha"]
    for name in ("marked", "unmarked", "earlier", "limited", "listed", "off", "untyped"):
        engine, _ = engine_of(name, **variants[name])
        for text in texts:
            for nonverbal in (True, False):
                result = engine.phonemize(text, language="en_us", nonverbal=nonverbal)
                phonemize.append(dict(bundle=name, text=text, nonverbal=nonverbal, phones=result["phones"], word_starts=result["word_starts"],
                                      word_boundary_candidates=result["word_boundary_candidates"]))

    refused = []
    plain_vocab = {p: i for i, p in enumerate(fakes.V5_VOCAB)}
    for name, options in (("undeclared", dict(marks=None)), ("no_tokens", dict(vocab=plain_vocab)),
                          ("no_words", dict(marks=dict(fakes.MARKS, words=[]))), ("long_unlisted", dict(marks=dict(fakes.MARKS, long_words=["ahh"]))),
                          ("earlier_no_tokens", dict(contract=fakes.GRAPH_CONTRACT_V5_2, vocab=plain_vocab)),
                          ("other_token", dict(contract=fakes.GRAPH_CONTRACT_V5_2, marks=dict(fakes.MARKS, marker=dict(token="<nonverbal>")))),
                          ("other_bit", dict(marks=dict(fakes.MARKS, long=dict(token=long, modifier_bit=128))))):
        with tempfile.TemporaryDirectory() as tmp:
            bundles[name] = _bundle_files(fakes._bundle(Path(tmp), **options))
        refused.append(name)

    S = "scylla"
    text = lambda value, **request: records_from_text(value, voice=S, language=None, **request)   # noqa: E731
    scenarios = [("a marked word", "marked", text("hello oh wow."), 1.0), ("a long mark", "marked", text("ab ohh, ab."), 2.0),
                 ("marks are not phones", "marked", text("oh a.", pace=1.0), 1.0), ("four phones with marks", "marked", text("ohh ab.", pace=1.0), 1.0),
                 ("a pace", "marked", text("hello oh.", pace=1.0), 1.0), ("no pace given", "marked", text("hello oh."), 1.0),
                 ("several sentences", "marked", text("oh. ab ab. ha ha, ab ab. uh."), 1.0), ("sounded pauses", "sounded", text("oh, ab. ohh ab? ab."), 1.0),
                 ("without the key", "unmarked", text("hello oh wow. ohh ab."), 1.0), ("an earlier contract with the key", "earlier", text("hello oh wow."), 1.0),
                 ("another language", "limited", text("hello oh wow."), 1.0)]
    streams = []
    for name, variant, records, frames_per_phone in scenarios:
        engine, bundle = engine_of(variant, frames_per_phone, **variants[variant])
        runtime = ScyllasBandRuntime(engine, bundle_dir=bundle, backend="onnx")
        case = dict(name=name, bundle=variant, records=records, frames_per_phone=frames_per_phone, plan=runtime.plan_records(records).to_dict())
        engine._fake.calls.clear()
        targets = []
        for event in runtime.synthesize_stream(records, steps=1, seed=0):
            if event.type == "audio_chunk":
                meta = event.metadata
                targets.append(dict(chunk_id=event.chunk.chunk_id, text=event.chunk.text, samples=int(event.audio.size),
                                    **{key: meta[key] for key in ("phones", "durations", "latent_frames", "context_before", "context_after")}))
        calls = _graph_calls(engine)
        slots = [c for c in engine._fake.calls if not c["name"].startswith("g2p")]
        for row, call in zip(calls, slots):
            if "delivery_present" in call:
                row.update(pace_present=bool(call["delivery_present"][0, 1]), pace=float(call["delivery_values"][0, 1]))
        case.update(targets=targets, calls=calls)
        streams.append(case)
    # The pitch graph's start noise (controls.pitch.start_noise, tests/test_start_noise.py): the rule on rows of several
    # lengths, bundles without the key, with it at a half and at one, and two with a key the runtime refuses. Drawn last, so
    # the cases above keep their values.
    from scyllasband.engine import shape_start_noise
    numbers = lambda values: [float(v) for v in np.asarray(values, np.float32).reshape(-1)]  # noqa: E731
    start_rows = []
    for count in (1, 2, 3, 7, 24, 47, 375):
        for scale, seconds in ((0.5, 1.0), (0.0, 0.25), (2.0, 0.1)):
            noise = np.asarray([[rng.gauss(0.0, 1.0) for _ in range(count)], [0.0] * count], np.float32)
            limit = 2.0 * count * 512 / 24000 / seconds
            start_rows.append(dict(row=numbers(noise[0]), scale=scale, limit=limit, expected=numbers(shape_start_noise(noise, scale, limit)[0])))
    pitch = dict(engine_of("marked", **variants["marked"])[0].pitch)
    key = dict(slow_scale=0.5, slow_seconds=0.1)
    engine_of("start_plain", **quiet, **fakes.PASSAGE)
    engine_of("start_half", **quiet, **fakes.PASSAGE, pitch=dict(pitch, start_noise=key))
    engine_of("start_one", **quiet, **fakes.PASSAGE, pitch=dict(pitch, start_noise=dict(key, slow_scale=1.0)))
    start_refused = []
    for name, broken in (("start_negative", dict(key, slow_scale=-0.5)), ("start_no_seconds", dict(slow_scale=0.5))):
        with tempfile.TemporaryDirectory() as tmp:
            bundles[name] = _bundle_files(fakes._bundle(Path(tmp), pitch=dict(pitch, start_noise=broken), **quiet, **fakes.PASSAGE))
        start_refused.append(name)
    start_noise = dict(rows=start_rows, records=text("hello bob wow. oh wow hello bob. bob wow hello."), refused=start_refused, **key)

    # Further delivery controls (controls.delivery.layout, tests/test_delivery_controls.py): what each graph is given for a
    # request, the voice's defaults, a short target, a style trained without controls, a language outside a control's list,
    # a bundle that declares none, and layouts the runtime refuses. Nothing is drawn here.
    base = json.loads((engine_of("marked", **variants["marked"])[1] / "manifest.json").read_text())["controls"]["delivery"]
    slots = dict(side=dict(place=2, z_scale=5.0, z_limit=1.0, graph_limit=2.0, languages=["en"]), pitch_height=dict(place=3, z_scale=10.0, z_limit=5.0))

    def laid(slots, **defaults):
        return dict(base, layout=dict(slots=slots), defaults=dict(scylla=dict(base["defaults"]["scylla"], **defaults)))

    layouts = dict(layout=laid(slots), layout_defaults=laid(slots, pitch_height=0.5, side=-1),
                   layout_elsewhere=laid(dict(slots, side=dict(slots["side"], languages=["vi", "en-gb"])), side=1.0),
                   layout_side=laid(dict(side=dict(place=4, z_scale=4.0, z_limit=2.0))),
                   layout_ranged=dict(laid(slots), ranges=dict(base["ranges"], side=[-1.0, 1.0])))

    def options_of(variant):
        return dict(quiet, **fakes.PASSAGE, delivery=layouts[variant]) if variant in layouts else variants[variant]
    requests = [
        ("layout", [dict(text="hello bob wow.", voice=S, delivery=dict(side=side))], {}) for side in (-2, -1, 0, 1, 2, 3.5, -9)
    ] + [
        ("layout", [dict(text="hello bob wow.", voice=S, delivery=dict(pitch_height=height))], {}) for height in (-2, 0, 2, 7.5, -0.25)
    ] + [
        ("layout", text("hello bob wow."), {}),
        ("layout", [dict(text="hello bob wow.", voice=S, delivery="side=1,pitch_height=-0.5,intensity=1.5,pace=-1,pitch=2")], {}),
        ("layout", [dict(text="hello bob wow.", voice=S, side=-1, pitch_height=1.5, pace=0.5)], {}),
        ("layout", [dict(text="hello bob wow.", voice=S, side=1, delivery="pitch_height=1")], {}),
        ("layout", [dict(text="ab.", voice=S, delivery=dict(side=1, pitch_height=2, intensity=1))], {}),
        ("layout", [dict(text="ab. hello bob wow. oh.", voice=S, delivery=dict(side=-1, pitch_height=2))], {}),
        ("layout", [dict(text="hello bob wow.", voice=S, delivery=dict(side=1)), dict(text="bob wow hello.", voice=S, delivery=dict(side=-1)),
                    dict(text="wow hello bob.", voice=S), dict(text="hello wow bob.", voice=S, delivery=dict(side=0))], {}),
        ("layout", [dict(text="hello bob wow.", voice=S, delivery=dict(side=1))], dict(style="rap")),
        ("layout", [dict(text="hello bob wow.", voice=S, delivery=dict(pitch_height=1, pitch=1))], dict(style="rap")),
        ("layout", [dict(text="hello bob wow.", voice=S, delivery=dict(pitch=1))], dict(style="rap")),
        ("layout_defaults", text("hello bob wow."), {}),
        ("layout_defaults", [dict(text="hello bob wow.", voice=S, delivery=dict(pitch_height=-1))], {}),
        ("layout_defaults", [dict(text="hello bob wow.", voice=S, delivery=dict(side=2, intensity=-1))], {}),
        ("layout_defaults", text("ab."), {}),
        ("layout_defaults", text("hello bob wow."), dict(style="rap")),
        ("layout_defaults", [dict(text="hello bob wow.", voice=S, delivery=dict(side=1))], dict(style="rap")),
        ("layout_elsewhere", text("hello bob wow."), {}),
        ("layout_elsewhere", [dict(text="hello bob wow.", voice=S, delivery=dict(side=-1))], {}),
        ("layout_elsewhere", [dict(text="hello bob wow.", voice=S, delivery=dict(pitch_height=1))], {}),
        ("layout_elsewhere", [dict(text="hello bob wow.", voice=S, delivery=dict(side=-1))], dict(style="rap")),
        ("layout_side", [dict(text="hello bob wow.", voice=S, delivery=dict(side=1.5))], {}),
        ("layout_side", [dict(text="hello bob wow.", voice=S, delivery=dict(pitch_height=1))], {}),
        ("layout_side", [dict(text="hello bob wow.", voice=S, delivery=dict(side=1, pitch_height=1))], {}),
        ("layout_ranged", [dict(text="hello bob wow.", voice=S, delivery=dict(side=2))], {}),
        ("marked", [dict(text="hello bob wow.", voice=S, delivery=dict(side=1))], {}),
        ("marked", [dict(text="hello bob wow.", voice=S, delivery="pitch_height=1,side=0")], {}),
        ("marked", [dict(text="hello bob wow.", voice=S, delivery=dict(side="up"))], {}),
        ("marked", [dict(text="hello bob wow.", voice=S, delivery=dict(height=1))], {}),
    ]
    control_cases = []
    for variant, records, options in requests:
        engine, bundle = engine_of(variant, **options_of(variant))
        runtime = ScyllasBandRuntime(engine, bundle_dir=bundle, backend="onnx")
        case = dict(bundle=variant, records=records, options=options)
        try:
            case.update(plan=runtime.plan_records(records).to_dict())
            engine._fake.calls.clear()
            targets = []
            for event in runtime.synthesize_stream(records, steps=1, seed=0, **options):
                if event.type == "audio_chunk":
                    targets.append(dict(text=event.chunk.text, phones=event.metadata["phones"], delivery=event.metadata["delivery"],
                                        delivery_set=event.metadata["delivery_set"]))
            case.update(targets=targets, calls=[dict(name=call["name"], values=[float(v) for v in call["delivery_values"][0]],
                                                     present=[bool(v) for v in call["delivery_present"][0]])
                                                for call in engine._fake.calls if "delivery_present" in call])
        except ValueError as exc:
            case.update(error=str(exc))
        control_cases.append(case)
    layout_refused = []
    for name, broken in (("layout_low_place", dict(slots, side=dict(slots["side"], place=1))),
                         ("layout_shared_place", dict(slots, pitch_height=dict(slots["pitch_height"], place=2))),
                         ("layout_wide", dict(slots, side=dict(slots["side"], graph_limit=3.0))),
                         ("layout_no_scale", dict(slots, pitch_height=dict(place=3, z_limit=5.0))),
                         ("layout_stray_default", None)):
        with tempfile.TemporaryDirectory() as tmp:
            given = laid(broken) if broken is not None else laid(dict(side=slots["side"]), pitch_height=1.0)
            bundles[name] = _bundle_files(fakes._bundle(Path(tmp), delivery=given, **quiet, **fakes.PASSAGE))
        layout_refused.append(name)
    info = {}
    for name in ("layout", "layout_defaults", "layout_side", "layout_ranged", "layout_elsewhere", "marked"):
        engine, bundle = engine_of(name, **options_of(name))
        runtime = ScyllasBandRuntime(engine, bundle_dir=bundle, backend="onnx")
        info[name] = dict(ranges={key: [float(v) for v in value] for key, value in runtime.delivery_ranges().items()},
                          defaults=runtime.voice_delivery_defaults(S), languages={key: list(value) for key, value in engine.extra_languages.items()})
    delivery_controls = dict(cases=control_cases, refused=layout_refused, info=info)

    # The first target of a chain under a phone minimum (controls.chunking.min_target_phones): a short opening sentence does
    # not end the search for a sentence end, so the target runs to the end of the next sentence, not to a comma inside it.
    wide_buckets = json.loads((engine_of("marked", **variants["marked"])[1] / "manifest.json").read_text())["controls"]["target_buckets"]
    wide_buckets["buckets"][1]["latent_frames"] = 96
    first_targets = []
    for least in (0, 3, 6, 12):
        variant = f"first_{least}"
        options = dict(quiet, chunking=dict(min_target_frames=3, max_target_frames=90, min_target_phones=least),
                       span_conditioning=dict(context_max_phones=128, context_phones_each_side=8), target_buckets=wide_buckets)
        for passage in ("ab. ab ab ab ab ab ab, ab ab ab ab ab ab ab ab ab ab ab ab. ab ab ab ab ab.",
                        "ab. ab ab ab ab, " + "ab " * 22 + "ab.",
                        "a. bob wow hello, " + "hello bob wow " * 4 + "bob. hello bob wow.",
                        "oh. hello bob wow hello, bob wow hello bob wow hello bob wow hello bob wow hello bob wow hello bob wow. hello bob.",
                        "hello bob wow hello bob, wow hello bob wow. ab. ab ab ab, ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab.",
                        "ab, ab. ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab, ab ab ab ab ab ab ab ab ab. ab."):
            engine, bundle = engine_of(variant, **options)
            runtime = ScyllasBandRuntime(engine, bundle_dir=bundle, backend="onnx")
            records = text(passage)
            targets = [dict(text=event.chunk.text, phones=event.metadata["phones"], durations=event.metadata["durations"],
                            latent_frames=event.metadata["latent_frames"])
                       for event in runtime.synthesize_stream(records, steps=1, seed=0) if event.type == "audio_chunk"]
            first_targets.append(dict(bundle=variant, records=records, targets=targets))
    return dict(events=dict(token_to_id=ids, cases=events), durations=dict(cases=durations), bundles=bundles, refused=refused, phonemize=phonemize,
                streams=streams, bits={mark: bits[mark], long: bits[long]}, start_noise=start_noise, delivery_controls=delivery_controls,
                first_targets=first_targets)


def rng_array(rng: random.Random, count: int, low: float, high: float) -> np.ndarray:
    return np.asarray([rng.uniform(low, high) for _ in range(count)], np.float64)


def _graph_calls(engine) -> list[dict]:
    """What the fake graphs were called with, the G2P aside: the component, the style row (style_id or delivery_mode_id),
    whether intensity and pace were set, the identity vector's first value, and for flow calls whether the melody was all
    zero and the time."""
    calls = []
    for call in engine._fake.calls:
        name = call["name"]
        if name.startswith("g2p"):
            continue
        row = dict(name=name)
        mode = call.get("delivery_mode_id", call.get("style_id"))
        if mode is not None:
            row.update(mode=int(mode[0]))
        if "delivery_present" in call:
            row.update(present=bool(call["delivery_present"].any()))
        if "identity_reference" in call:
            row.update(identity=float(call["identity_reference"][0, 0]))
        if name.startswith("vector_estimator"):
            row.update(melody_zero=bool((call["expanded_melody"] == 0).all()), time=float(call["time"][0]))
        calls.append(row)
    return calls


def normalizer_cases() -> list[dict]:
    corpus = ["Meet me at 9 a.m. Then we leave.", "It ends at 5 p.m.", "Dr. Smith met Mrs. Jones on Main Dr. today.",
              "I paid $3.50, then £12 and 40€.", "On Jan. 5, 2024 we had 25% more; by 3/4/2025 it was 1/2.", "Call me at 10:30pm or 7:05 AM.",
              "She came 1st and 22nd.", "Email jane.doe+tts@example.co.uk or ping @scylla.", "Ok... OK?! ok!!", "Well -- that's it - right?", "It was only a\u2014dream. Well--no; \u00e9t\u00e9\u2014hiver, wait\u2014 and a \u2e3a b.",
              "e-mail, X-ray, T-shirt and A - B.", "Café café 2024-03-07.", "It's 3.14159 or 2,718.28 or 1,000,000.", "x = 5 and 20°",
              "12345678901234567890123 and ٣٤", "D.J. Stumpy charged $99.99. I met J.K. Rowling.", "He moved to the U.S. Then he left.",
              "She lives in the U.S.", 'Call me at 9 a.m. "Sure," he said.',
              "Anni 108, 180, 1880 e il 0º; el 0.º y 0ª.", "Whisper Large V3 beat v3.5 and v2.", "Play the MP3 in 4K on a 3D TV; H2O, B2B, 2FA and e2e.", "GPT4 on an RTX4090 and an A100, Python3, COVID19, iPhone15, x86 at 1080p and 60fps.", "Run it at 10am or 5 PM; the 1990s, the '80s, her 20s, the 2000s; wait 30s.", "On March 4, 1990 and 3/4/2005; test_voice2.py, user_42 and 3.5GB of 16GB.", "100s of 4s, two MP3s, Route 66's history, the 1500s and 1.5s; 68x faster on a 4x4 grid at 1920x1080, 1.5x, 100ms, 24 kHz, 1 GB, 5 mins and 30 mph.", "Edge cases: 4x4.5, 4x45a, 2X, 1.5.s, '1.5s, '1990s, 6's, 0x1F, 1,000s, 10 ms. and 1 fps.", "1,000s of people and 10,000s more, 1,000 ms, 1,500.5x and 1,0005s.",
              # Initials, abbreviations and titles.
              "Kenneth A. Schmied met W. C. Handy in Washington D. C. in 1939-1945.", "He chose plan B. The others left 3-2.",
              "Er kam in Gruppe B. Die anderen gingen.", "Washington D. C. debe su nombre", "J. C. Bach.", "D. K. Arya sagte", "Selon M. Pittman",
              "Inspekteur D. K. Arya fuhr 480 km/h, 1 km weit, mit 90 kg und 30 % Last.", "I. M. Pei and I. Then B. He left. Ask for A. Smith or J. R. R. Tolkien.",
              "Dr. Lee und John Baldwin Jr. fuhren nach St. Louis.", "Mme Curie, Mlle Dupont, le Dr. Damadian et Prof. Rossi; Dra. Ruiz, Dott. Bianchi e il Sig. Verdi.",
              "EE. UU.", "EE.UU.", "Los EE UU y EE. UU. Luego", "z.B.", "z. B.", "usw. Der Rest", "etc.", "etc., bzw. ca. 5, Nr. 7, ggf. evtl. inkl. bspw. d. h. u. a. hier",
              "av. J.-C.", "n.º 11", "le n° 5, nº 6", "Sig.ra Rossi", "En el 44 a. C. y el 14 d. C. Roma, p. ej. Ud. y Uds. con la Srta. Paz, el Sr. Gil y la Sra. Gil.",
              "Nel 44 a.C. e nel 14 d.C. Roma, ecc. Poi Jr. e Sr.", "La SNCF et le Dr. Damadian, 5 000 ans av. J.-C.", "Metc. etc.x a.etc.",
              # Initialisms in capitals and Roman numerals.
              "Das UN-Mitgliedsland nutzt z.B. UMTS bzw. LTE usw. Der NDR und die NATO senden.", "ACHTUNG, DIE SPD TAGT.",
              "J. C. Bach y el NDP: 104 500 barriles a 11 km/h, el n.º 11.", "La ONU, la UE y el PIB; l'ONG, la TVA, le B-52, FBI-4 et un TGV's.",
              "papa Giovanni XXIII e Elisabetta II", "el rey Juan Carlos I y Alfonso XIII", "la reina Isabel II.", "François Ier et Napoléon III", "XVe siècle",
              "siglo IX", "nel XV secolo", "secolo XV", "Au XVIIIe siècle, François Ier et Elizabeth II roulaient à 56-64 km/h, etc.",
              "En los EE. UU. del siglo XX, la reina Isabel II y Alfonso XIII, etc.", "Nel XV secolo Elisabetta II, e/o Kier Starmer QC, a 11 km/h, ecc.",
              "La Ire armée, le IIe et la XXIème; Luis XIV, Pío XII, Benedetto XVI, (Carlo V), secolo XXX, MIX, Vitamin XI e Maria I.",
              "World War II ended in Queen Elizabeth II's youth; Gordon R. Dickson, Malcolm X.", "Le TGV, une ONG et le NPWS.", "Pagine 21, 38 e 45.",
              "Henry VIII’s six wives, Louis XIV'sx, Rocky IV, Rocky IVs, part II, Apollo XIII. MARK II AND Mark XL, Type XXXIX-b, 28, 81, 88 e 121.",
              # Grouped numbers, ranges, clock times, percent, units, slashes and degrees.
              "Appelez le 0800 123 456 vite", "capacidad de 104 500 barriles", "5 000 000 de visiteurs", "1 000 et 12 345 678 mais 1 2345, 1234 567 et 1 000 5",
              "4,2-3,9 milioni", "(1644-1912)", "1995- 96", "56-64 km/h", "7-2", "pages 10-15", "555-1234", "4.2-3.9 million, 0-5, 5-05, 3 - 4, 1-2-3, 2-3.5.1 and 10-20%",
              "Selon M. Pittman, 31 % des 5 000 000 de visiteurs partent à 7 h 19 ou 21 h.", "1 h 05", "21 h", "25 h 99", "7h30, 0 h, 7 h 195, 123 h et 7 hommes",
              "31 %", "31%", "bis zu 480 km/h (133 m/s; 300 MPH)", "1 km", "1 m, 2 m/s, 3 mm, 4 cm, 5 kg, 6 mph, 7 km/hx, 8 m/s2 and 1,5 km",
              "Drive to/from work at 40 mph (64 km/h) in 30 °C heat.", "5 kph, 1 km/h and 3 m/s", "to/from", "and/or", "e/o", "seiner/ihrer", "a / b, 1/x, x/2 and n/a/b",
              "30 °C", "90 °F", "20°C, 5 ° F, 30 °Cx and 40 °K", "A *bold* word * and a footnote*.",
              # Non-verbal words: one spelling by shape, whole tokens, never after a number.
              "Hm, I had not thought of that. Hhhmmm... maybe. HMMMM.", "The HMM model, H.M.M., M.H.M. and S.H.H.", "HMMMM.", "MM-HMM, SHHH! UH HUH.",
              "Mm-hmm, go on; mm hmm, mmhm, MM-HMM, mmm hmmm, mm-hm, mhmm and m-hm.", "Uh huh, sure. UH-HUH! uhhuh, uhuh, uh-uh, uh-oh and uhhh-oh.",
              "Shhh, listen. Sssh! Sh! Quiet. Sh is a symbol? Shh. sh, Sh... shhhip and sshh.", "Uhh, give me a second, ummm, or two. UM, UH, Uh.",
              "Errr, no. Errm, yes. I err on purpose. We all err. Er sagte, er, erm; the ER. ER, ERM!", "Heh, hehh, heeeh, he, heh's. Tssk tsk, TSK.",
              "Mmm, that is good. Mm? mm, m, Mmmmmmmmmm.", "The bolt is 5 mm wide, the film 35 MM, the gap 2mm and 5 hmm, 3 uh, 1.5 um.",
              "Call at 9 a.m. Hmm, then go, etc. Uhh, fine. Dr. Hmm and Mrs. Umm.", "'Hmm,' she said. \"Uhh\" Well...hmmm. (hm) [mhm] hmm—uh\u2014um",
              "I hummed to mom; um's, main.mm, src/mm, mm/s, mm-wave, hmm_x, hmm2, 2hmm, ühm, hmmé, .hmm ..hmm ...hmm hmm. hmm.x hmm..x",
              "Aha, there. Ah-hah! Ah hah, I see. Ahah. AH-HA, ahhh haaa! ahha aha's a-ha a ha, A-ha. a hah of joy; ah, ha. ah  ha ah - ha",
              "Ha ha, the Sahara, Utah-haters, aah, ah, aha-moment, 3 aha, ah ha ha ha, hah ah hah",
              "Listen, Stephen, I have the keys. Mary I think so. John I am sure. Queen Elizabeth I was crowned. Charles I of England, under James I.",
              "Henry I's court, Henry I 's, Stephen, II and Henry VIII; George I) Paul I\" Peter I offer, Louis I ofter, William I", "Pope John Paul I said. Mary, I. Mary I",
              "mm hmm hmm", "uh huh huh uh", "mm  hmm", "mm - hmm", "uh\u2010huh and mm\u2011hmm", "hmm@uhh.com and @umm", "HMM", "Hmm", "u h, h m, s h h",
              # Table entries in context: abbreviations, titles, symbols, currency with scales, units, ordinals and dates.
              "Dr. Smith met Mrs. Jones on Main Dr. today, e.g. at 5 p.m. etc.", "DR. SMITH AND MR JONES, ETC. THE FBI SAID.",
              "Mr Smith & Co. paid $3.5 billion, £2bn and $5m to Smith Bros. Inc. in 2020.",
              "See No. 5, pp. 12–15 and § 3; ~5 km away at 40 mph, 1 kg, 1.5 kg, 10 lbs, 3 ft and 5 m.", "Max. 5 people. I saw Max. Then he left.",
              "Queen Elizabeth II's reign, Henry VIII, World War II, Rocky II and Pope John Paul II; King George V.",
              "St Paul's and Baker St. The St. Louis arch.", "It was 1939–1945 and the score was 7–2.", "vs. vs VS and aka AKA a.k.a. w/ w/o",
              "Dr. Lee, z.B. Herr Müller u. a., fuhr am 3. Oktober 1990 mit 120 km/h, 1 t und 1 km. Usw. Der Rest.",
              "Am 03.10.2026 kamen ca. 5 Mio. Menschen, d. h. 21 % mehr; der 2. Weltkrieg; S. 12; Nr. 5; 1 h.",
              "Die EU, die USA, die UN, die CDU, die ICE-Strecke und die AfD; die GmbH & Co. KG.", "Er war 5. Danach ging er. 1. Einleitung",
              "Selon M. Pittman, le Dr Martin et Mme Dupont, n° 5, au XVIIIe siècle, le 1er mai et la 2e fois, 21 h 05.",
              "Il pèse 1 t, 21 t, 1,5 km, 2 km; c.-à-d. 5 % du PIB, l'UE et les USA, etc. Fin.",
              "El Sr. García y la Dra. López, en EE. UU., el siglo XX, la reina Isabel II, Alfonso XIII, el 1.º y la 3.ª.",
              "Pesa 1 t, 21 t, 21 km, 31 km, 1 km; p. ej., 5 % del PIB, n.º 11, pág. 4, C/ Mayor s/n.",
              "Il Sig. Rossi e la Sig.ra Bianchi, Dott.ssa Verdi, nel XV secolo, papa Giovanni XXIII, 1º maggio, 23, 38, 135, 2023, 103.",
              "A 11 km/h, 1 t, 21 km, ecc., p. es. il 5 % e 3,5 mln.",
              "TP.HCM và TP. Hà Nội, UBND, THPT, GS.TS. Nguyễn Văn An, 50.000đ, 5h30, 30°C, Q. 1, v.v.", '" , Carlo VI e ( , Carlos VI',
              # Minus signs, clock times, French decimals and thousands.
              "Il fait -3,5 °C à 15:00, 15 h 00, 0 h 15 et 00:05; x = -2, −4, (-7), 10 -12, 5-3 et 2026-11-24.",
              "3,14, 0,05, 21,75 %, 9,30, 2,125 kg, 1,000,000, 1,000 € et 1 500 kWh; 80 000, 200 000, 1 280 000 et 5,1,2.",
              "Um 1:00 und 21:15; a las 15:00; alle 15:00 e 3:30; IL FAIT -3 DEGRÉS.", "-3,5 °C",
              # "One" agreeing with the noun after it, dates by dialect, times, decimals and year ranges by language.
              "Tienes 1 mensaje nuevo y 1 alarma; 21 años, 31 días, 21 casas, 101 perros, 21 000 personas, 31 millones; el capítulo 1 "
              "sección 2, 1 de cada 3, 1 vez y 1 día.",
              "Hai 1 nuovo messaggio, 1 studente, 1 ora, 1 casa, 1 milione; capitolo 1 sezione 2; il 1 settembre alle 15:30; 2.500.000.000.",
              "In 1 Stunde: 1 neue Nachricht, 1 Termin, 1 Million, um 1 Uhr, seit 1 Jahr, mit 1 neuen Nachricht, mit 1 neuen Termin, 12:00 Uhr und 00:30 Uhr; Kapitel 1 Abschnitt 2; 1939-1945.",
              "On 1/9/2026, 24/11/2026, the 1st September, The 1st May, 12 May-14 May; at 15:00, 00:00 and 3:00 PM; 5 may be.",
              "Ngày 1/9/2026, giá 41 093,38 $, 3,14, 0,05, 1500 kWh và lúc 15:30 giờ.", "3,14 et 0,05; 1,75 m; le 1 Septembre; 1 Mai.",
              # Letters that are not letter names: the end of a contraction before a hyphen, English "a-", elided words
              # written onto the next, "&c." and "C++".
              "What's-his-name and Don't-care met the I'm-all-right crowd; he'd-be king, she'll-do, they're-off, we've-won, 's-Hertogenbosch.",
              "We were a-going to town, a-huntin' and a-fishin'; whack-a-mole, rock-a-bye, pit-a-pat and well-a-day. It's-a me, whoo-a.",
              "He spelled c-a-t, J-A-X and a-b aloud; an A-list actor, an a-list, vitamin-A, vitamin-a, a-a-men, 'a-going' and \"a-coming\".",
              "A-HUNTING WE WILL GO, A-B, WHACK-A-MOLE.", "a-", "-a", "a-b", "x-a-y", "é-a-é and a-é",
              "Th'old oak, th' old oak, TH'OLD OAK, t'other day, T'Challa, o'erflows, o'er the hills, both'ered, 'th'old, with'old, o'ernight, th'9 and t'.",
              "TH'OLD OAK O'ERFLOWS.", "th'", "o'er", "t'a",
              "Th' lad took th' road by th' old oak; TH' LAD, th'lad, i' th' head, th'  hills, th' 9, th' universe and th'.", "TH' LAD AND TH' OAK.",
              "Paper, pens, &c. were sold; ink &c, &c., and R&c. I write C++ and c++; AC++, C+ and C++.", "P&C AND R&C. PENS, &C. AND C++."]
    cases = []
    for language in ("en_us", "en_gb", "es", "it", "fr", "de", "vi"):
        for text in corpus:
            cases.append(dict(text=text, language=language, expected=normalize_spoken_text(text, language=language)))
    for language, text in text_data_cases():
        cases.append(dict(text=text, language=language, expected=normalize_spoken_text(text, language=language)))
    return cases


def text_data_cases() -> list[tuple[str, str]]:
    """Every written form of every table entry (scyllasband/text_data), in its own language: as written, in lower and upper
    case, in a sentence written all in capitals, capitalised at the start of a sentence, and without the space after a dot."""
    sentences = {"abbreviations": lambda form: f"aa {form} bb", "titles": lambda form: f"aa {form} Zorro bb",
                 "before_number": lambda form: f"aa {form} 7 bb", "units": lambda form: f"aa 7 {form} bb"}
    openings = {"abbreviations": lambda form: f"{form} bb", "titles": lambda form: f"{form} Zorro bb",
                "before_number": lambda form: f"{form} 7 bb", "units": lambda form: f"7 {form} bb"}
    cases = []
    for lang, data in TEXT_DATA.items():
        language = "en_us" if lang == "en" else lang
        for section, sentence in sentences.items():
            for entry in data.get(section, ()):
                for form in forms(entry["written"]):
                    texts = [sentence(form), sentence(form).upper(), sentence(form.lower()), sentence(form.upper()),
                             openings[section](form[:1].upper() + form[1:]), sentence(form.replace(". ", "."))]
                    cases.extend((language, text) for text in dict.fromkeys(texts))
    return cases


def unicode_cases() -> list[dict]:
    samples = ["ÀÉÎÕÜ Ñ İstanbul ΣΑΣ Москва ẞ", "é Å Å ẛ̣ q̣̇ 각", "Việt Nam", "Straße ﬁne ŉ ΐ ǆǅ ı ſ µ ᾳ"]
    return [dict(text=text, lower=text.lower(), upper=text.upper(), nfc=unicodedata.normalize("NFC", text)) for text in samples]


def main() -> None:
    rng = random.Random(20261005)
    OUT.mkdir(parents=True, exist_ok=True)
    fixtures = dict(events=dict(token_to_id=TOKEN_TO_ID, cases=events_cases(rng)), durations=dict(cases=durations_cases(rng)),
                    context=dict(cases=context_cases(rng)), delivery=dict(cases=delivery_cases()), text=text_cases(),
                    normalizer=dict(cases=normalizer_cases()), unicode=dict(cases=unicode_cases()),
                    targets=dict(choose=choose_cases(rng), streams=stream_cases()), singing=singing_cases(), records=records_cases(),
                    v5=v5_cases(random.Random(20261123)), v5_2=v5_2_cases(random.Random(20261128)),
                    v5_3=v5_3_cases(random.Random(20261130)))
    for name, data in fixtures.items():
        (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=None, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"{OUT / name}.json")


if __name__ == "__main__":
    main()
