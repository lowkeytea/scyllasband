#!/usr/bin/env python3
"""Native libscyllasband vs the Python reference runtime on a real bundle.

Checks, for the build's own backend (ONNX Runtime, LiteRT, or Core ML / Core AI for Apple builds, on the same compute unit
as the Python reference):
- text frontend: spoken-text normalization, sentence split, punctuation segments, Unicode lower/NFC tables;
- G2P: identical phones, word starts and word-boundary candidates;
- per target the Python streaming loop speaks (with its context and the previous target's latents as prefix):
  identical durations, latents within --latent-tolerance relative error given identical noise, decoded audio SNR
  above --min-snr;
- long-form: identical plans; synthesis with a fixed seed runs end to end; with the reference's noise injected, the
  native loop speaks the same targets (ids, texts, phones, durations, context and prefix sizes, seeds) and the whole
  waveform matches the reference;
- singing (v4 and v5 bundles): identical phrase plans (phones, durations, melody input, register) for every voice and score;
  per phrase, latents and audio given the same noise with each decoder (vocos, and bigvgan where the bundle has it); whole
  songs with the reference's noise injected;
- v5 bundles: the typed spellings of non-verbal words; lines that use the v5 rules (non-verbal phones, an opening "Uh-uh", a
  one-word sentence, a paragraph, rap, other languages), each spoken whole by both loops with the reference's noise: the
  same targets, phones and durations, and the waveform's SNR and largest sample difference.

Usage: PYTHONPATH=<repo> python parity_harness.py --library libscyllasband_native.so --bundle <bundle> [--report out.json]
       [--melodies <dir of score JSON files>] [--skip-speech] [--checks sentences lines ...]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from scyllasband.native import Audio, EventCallback, RecordsRequest, Request, RuntimeOptions, SingRequest

DELIVERY ="intensity=1.5,pace=-1,pitch=1.5"   # every control away from the default, on one sentence per voice
TEXTS = (
    ("exclamatory", "You thought the clock had run out, but the referee was still watching the ball! There's one more play! We're still in this!"),
    ("trailing", "I kept the letter for years... I never opened it. Maybe I was afraid of what it would say..."),
    ("staccato", "You. Are. Not. It. Not this time, and not ever again."),
    ("question", "Did you really leave the gate open all night? What were you thinking?"),
    ("statement", "Please put the small blue box beside the kitchen window, then close the door behind you."),
    ("lexicon", "Two GPUs ran pytest on a new git branch, then beat Whisper Large V3 on LibriSpeech in the TV room."),
    ("spelled", "The PTWC and two more PTWCs told NASA that the NPR feed's down."),
)
# Long-form only, as paragraphs of their own: short sentences the streaming loop packs together, one sentence longer
# than the model was trained on, which it cuts at clauses, and a passage without punctuation, which it cuts between words.
LONG_FORM_EXTRA = (
    "Hey. Hey! You, with the headphones. Come closer... the others don't know you're here yet.",
    "When the caravan finally reached the old stone bridge at the edge of the valley, where the river widened into a slow "
    "brown mirror and the herons stood like forgotten statues among the reeds, the travellers set down their packs and "
    "argued for an hour about whether to cross before dark or wait for the ferryman who had promised, three days earlier "
    "and with considerable ceremony, to meet them there at noon.",
    "the old men sat by the water all afternoon and talked about the weather and the price of grain and the long winter "
    "that was coming and the children who had gone away to the city and never written home and nobody listened to them "
    "at all but they kept on talking anyway because talking was what they had left and the river did not mind",
)
# Per long-form target, the metadata both loops report.
TARGET_KEYS = ("phones", "durations", "latent_frames", "context_before", "context_after", "prefix_frames", "seed")
VOICES = ("scylla", "ink", "max")
SEED = 2027

# Singing scores (v4 bundles): a pop phrase, a ballad phrase, and a song of several phrases with a cut and a melisma.
SCORES = {
    "pop": dict(text="give me a ring baby make me feel so", bpm=108, style="pop",
                notes=[["give", "C4", 0.5], ["me", "D4", 0.5], ["a", "E4", 0.5], ["ring", "G4", 1.0], ["-", "rest", 0.5],
                       ["ba~1", "E4", 0.5], ["by~2", "D4", 0.5], ["make", "C4", 0.5], ["me", "D4", 0.5], ["feel", "E4", 1.0], ["so", "C4", 1.5]]),
    "ballad": dict(text="hold on to the light", bpm=76, style="ballad",
                   notes=[["hold", "A3", 1.5], ["on", "C4", 0.5], ["to", "D4", 0.5], ["the", "E4", 0.5], ["light~1", "G4", 1.0],
                          ["light~2", "E4", 1.5]]),
    "song": dict(text="the river runs to the sea and the sea runs home to me so we wait by the water all night long",
                 bpm=120, style="pop",
                 notes=[["the", "E4", 0.5], ["ri~1", "G4", 0.5], ["ver~2", "G4", 0.5], ["runs", "A4", 1.0], ["to", "G4", 0.5], ["the", "E4", 0.5],
                        ["sea", "D4", 2.0], ["-", "rest", 1.0], ["and", "E4", 0.5], ["the", "G4", 0.5], ["sea", "A4", 1.0], ["runs", "C5", 1.0],
                        ["home", "B4", 1.0], ["to", "A4", 0.5], ["me", "G4", 2.5], ["so", "E4", 0.5], ["we", "E4", 0.5], ["wait", "G4", 1.0],
                        ["by", "A4", 0.5], ["the", "G4", 0.5], ["wa~1", "E4", 1.0], ["ter~2", "D4", 1.0], ["all", "C4", 0.5], ["night~1", "D4", 1.0],
                        ["night~2", "E4", 1.0], ["long", "C4", 3.0]]),
}
# v5 bundles: lyrics with the pronoun "I" (stressed as its own word, also after a linking r; not in "I'm" or "I'll").
SCORES_V5 = {
    "pronoun": dict(text="for I know I'm here and I will stay", bpm=100, style="folk",
                    notes=[["for", "E4", 0.5], ["I", "G4", 0.5], ["know", "A4", 1.0], ["I'm", "G4", 0.5], ["here", "E4", 1.5], ["-", "rest", 1.0],
                           ["and", "D4", 0.5], ["I", "E4", 0.5], ["will", "G4", 0.5], ["stay", "E4", 2.0]]),
    "carried": dict(text="i carried your heart and i'll wait for you there", bpm=92, style="ballad",
                    notes=[["i", "C4", 0.5], ["car~1", "E4", 0.5], ["ried~2", "E4", 0.5], ["your", "D4", 0.5], ["heart", "G4", 1.5], ["-", "rest", 0.5],
                           ["and", "E4", 0.5], ["i'll", "E4", 0.5], ["wait", "G4", 1.0], ["for", "E4", 0.5], ["you", "D4", 0.5], ["there", "C4", 2.0]]),
}
SING_SEED = 7
# v5 bundles: lines for the rules a v5 bundle adds, each spoken whole by both loops: (label, voice, language, style, text).
V5_LINES = (
    ("nonverbal", "scylla", None, None, "Hmm, I thought so. Ugh, the rain again... Phew! That was close, haha. Psst, over here. Mhm."),
    ("opening_uh_uh", "scylla", None, None, "Uh-uh, I am not doing that again. Nuh-uh! You said that last time, uhuh, and look what happened."),
    ("one_word", "ink", None, None, "Really. I had no idea the bridge was closed. No. Not since the flood."),
    ("paragraph", "ink", None, None,
     "The ferry left at noon, as it always did. Nobody noticed the missing crate until the far shore, where the harbour master counted "
     "the cargo twice and frowned. A-hem, he said, somebody owes me an explanation. Well? The captain shrugged; the mate looked at his "
     "boots. It was, everyone agreed later, a very long afternoon."),
    ("rap", "scylla", None, "rap", "I keep the rhythm steady when the lights go low, every word a footstep and I let them flow. No pause, no doubt, just the beat and me."),
    ("german", "scylla", "de", None, "Guten Morgen! Der Zug nach Hamburg fährt heute von Gleis sieben ab. Bitte beeilen Sie sich."),
    ("vietnamese", "ink", "vi", None, "Xin chào các bạn. Hôm nay trời đẹp quá, chúng ta đi dạo một chút nhé?"),
)

FRONTEND_CORPUS = (
    "Hm, I had not thought of that. Hhhmmm... maybe.", "Mm-hmm, go on; mm hmm. Uh huh, sure. Shhh, listen. Uhh, ummm, errm, heh.",
    "The HMM model, H.M.M., 5 mm, Sh! Sh is a symbol. MHM, SHH, UH-HUH.",
    "Meet me at 9 a.m. Then we leave.", "It ends at 5 p.m.", "The U.S. Army and the U.K. Navy met.", "Dr. Smith met Mrs. Jones on Main Dr. today.",
    "I paid $3.50, then £12 and 40€ — or 1.234,56 EUR?", "On Jan. 5, 2024 we had 25% more; by 3/4/2025 it was 1/2.",
    "Call me at 10:30pm or 7:05 AM.", "She came 1st, he was 22nd, and they were 103rd.", "Email jane.doe+tts@example.co.uk or ping @scylla.",
    "Ok... OK?! ok!!", "Well -- that's it - right?", "e-mail, X-ray, T-shirt and A - B.", "The year 2024-03-07 was fine.",
    "Café, naïve, café and Ångström.", "It's 3.14159 or 2,718.28 or 1,000,000.", "Thirty-three point five, 33.5, and 0.5.",
    "“Quoted,” she said… ‘really’?", "[laughs] Okay [sighs] fine.", "A—B–C − D", "x = 5 and 20°",
    "Whisper Large V3 beat v3.5 and v2.", "Play the MP3 in 4K on a 3D TV; H2O, B2B, 2FA and e2e.", "GPT4 on an RTX4090 and an A100, Python3, COVID19, iPhone15, x86 at 1080p and 60fps.", "Run it at 10am or 5 PM; the 1990s, the '80s, her 20s, the 2000s; wait 30s.", "On March 4, 1990 and 3/4/2005; test_voice2.py, user_42 and 3.5GB of 16GB.", "100s of 4s, two MP3s, Route 66's history, the 1500s and 1.5s; 68x faster on a 4x4 grid at 1920x1080, 1.5x, 100ms, 24 kHz, 1 GB, 5 mins and 30 mph.", "Edge cases: 4x4.5, 4x45a, 2X, 1.5.s, '1.5s, '1990s, 6's, 0x1F, 1,000s, 10 ms. and 1 fps.", "1,000s of people and 10,000s more, 1,000 ms, 1,500.5x and 1,0005s.",
)
FRONTEND_LANGUAGES = ("en_us", "en_gb", "es", "it", "fr", "de", "vi")
SPELLING_VARIANTS = ("uhuh", "nuhuh", "hehheh", "ah-ha-ha", "a-ha-ha", "ah ha ha", "ah‑ha‑ha", "a-hem", "a‑hem", "pst", "sh", "uh-uh", "ahaha",
                     "ah-ha ha", "ah  ha ha", "a ha ha", "shh", "psst", "ahem", "uhuhuh", "ah-ha-ha-ha", "ſh")
SPELLING_NEIGHBOURS = (("", " ", "x", "X", "'", "’", "-", "‑", "(", '"', "1", "é", "\n", "—", ". "),
                       ("", " ", "x", "Z", "'", "’", "-", "‑", ".", ",", "!", "?", "…", ";", ":", " .", "  !", " x", "\n", " \n", "\t,", ")", "1", "é", " and"))
FRONTEND_EXTRA = {
    "es": ("Tengo 1.234 euros y 3,5 kilos; el 2º día, 15/03/2024.", "Tienes 1 mensaje y 1 alarma; 21 años, 31 millones, 3,14."),
    "fr": ("J'ai 81 ans, 1.000.000 et 3,75 € le 1er mai.", "Il fait -3,5 °C à 15:00 et 15 h 00; 3,14, 2,125 kg, 200 000 et 1,000,000."),
    "de": ("Am 3. Mai 2024 kostet es 21,50 € oder 1.234 Euro.", "In 1 Stunde 1 neue Nachricht, um 12:00 Uhr; 1939-1945."),
    "it": ("Il 2º posto costa 1.234,50 € e 99%.", "Hai 1 nuovo messaggio e 1 ora, il 1 maggio alle 15:30; 3,14."),
    "vi": ("Tôi có 21 quyển sách và 105 cây bút, 1.000.000 đồng.", "Ngày 1/9/2026, 41 093,38 $, 3,14 và 1500 kWh."),
}


class Native:
    """The library through scyllasband.native (its C API declarations and structures), plus the test entry points
    (src/scyllasband_test_api.h) the comparisons need."""

    def __init__(self, path: str):
        from scyllasband.native import NativeLibrary, TestNoise
        self.library = NativeLibrary(path)   # declares the public API, checks the ABI version and the request structure sizes
        lib = self.library.lib
        self.lib = lib
        c = ctypes
        lib.scyllasband_test_free.argtypes = [c.c_void_p]
        for name in ("scyllasband_test_normalize",):
            getattr(lib, name).argtypes = [c.c_char_p, c.c_char_p, c.POINTER(c.c_void_p)]
        lib.scyllasband_test_split_sentences.argtypes = [c.c_char_p, c.POINTER(c.c_void_p)]
        lib.scyllasband_test_punctuated_segments.argtypes = [c.c_char_p, c.c_int32, c.POINTER(c.c_void_p)]
        lib.scyllasband_test_unicode.argtypes = [c.c_char_p, c.c_char_p, c.POINTER(c.c_void_p)]
        lib.scyllasband_test_phonemize.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.POINTER(c.c_void_p)]
        lib.scyllasband_test_synthesize_sentence.argtypes = [
            c.c_void_p, c.c_char_p, c.POINTER(c.c_float), c.c_int64, c.POINTER(c.c_float), c.c_int64, c.POINTER(c.c_void_p),
            c.POINTER(c.c_void_p), c.POINTER(c.c_int64), c.POINTER(c.c_void_p), c.POINTER(c.c_int64)]
        lib.scyllasband_test_sing_plan.argtypes = [c.c_void_p, c.c_void_p, c.POINTER(c.c_void_p)]
        self.noise_type = TestNoise
        lib.scyllasband_test_set_noise.argtypes = [c.c_void_p, self.noise_type, c.c_void_p]
        self.runtime = None

    @property
    def backend(self) -> str:
        return self.lib.scyllasband_backend().decode()

    def error(self) -> str:
        return (self.lib.scyllasband_last_error() or b"").decode()

    def _take_text(self, pointer: ctypes.c_void_p) -> str:
        value = ctypes.cast(pointer, ctypes.c_char_p).value.decode("utf-8")
        self.lib.scyllasband_test_free(pointer)
        return value

    def _check(self, status: int, what: str) -> None:
        if status != 0:
            raise RuntimeError(f"{what} failed ({status}): {self.error()}")

    def open(self, bundle: str, accelerator: int = 0) -> None:
        options = RuntimeOptions(bundle.encode(), 0, accelerator)
        runtime = ctypes.c_void_p()
        self._check(self.lib.scyllasband_runtime_create(ctypes.byref(options), ctypes.byref(runtime)), "runtime_create")
        self.runtime = runtime

    def warmup(self, voice: str) -> None:
        self._check(self.lib.scyllasband_warmup(self.runtime, voice.encode()), "warmup")

    def close(self) -> None:
        if self.runtime is not None:
            self.lib.scyllasband_runtime_destroy(self.runtime)
            self.runtime = None

    def spellings(self, text: str, language: str) -> str:
        out = ctypes.c_void_p()
        self.lib.scyllasband_test_nonverbal_spellings.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        self._check(self.lib.scyllasband_test_nonverbal_spellings(text.encode(), language.encode(), ctypes.byref(out)), "nonverbal_spellings")
        return self._take_text(out)

    def normalize(self, text: str, language: str) -> str:
        out = ctypes.c_void_p()
        self._check(self.lib.scyllasband_test_normalize(text.encode(), language.encode(), ctypes.byref(out)), "normalize")
        return self._take_text(out)

    def split_sentences(self, text: str) -> list[str]:
        out = ctypes.c_void_p()
        self._check(self.lib.scyllasband_test_split_sentences(text.encode(), ctypes.byref(out)), "split_sentences")
        return json.loads(self._take_text(out))

    def segments(self, text: str, max_chars: int) -> list:
        out = ctypes.c_void_p()
        self._check(self.lib.scyllasband_test_punctuated_segments(text.encode(), max_chars, ctypes.byref(out)), "segments")
        return [(segment, tokens) for segment, tokens in json.loads(self._take_text(out))]

    def unicode(self, text: str, operation: str) -> str:
        out = ctypes.c_void_p()
        self._check(self.lib.scyllasband_test_unicode(text.encode("utf-8", "surrogatepass"), operation.encode(), ctypes.byref(out)), "unicode")
        return self._take_text(out)

    def phonemize(self, text: str, language: str) -> dict:
        out = ctypes.c_void_p()
        self._check(self.lib.scyllasband_test_phonemize(self.runtime, text.encode(), language.encode(), ctypes.byref(out)), "phonemize")
        return json.loads(self._take_text(out))

    def sentence(self, request: dict, noise: np.ndarray | None, prefix: np.ndarray | None, decoder_noise: np.ndarray | None = None):
        """``decoder_noise``: the samples a decoder that takes noise is given (through the test noise source)."""
        def pool(index, seed, has_seed, dim, frames, pointer, _user):
            values = np.ascontiguousarray(decoder_noise[:frames], np.float32)
            ctypes.memmove(pointer, values.ctypes.data, values.nbytes)

        callback = self.noise_type(pool) if decoder_noise is not None else self.noise_type()
        self.lib.scyllasband_test_set_noise(self.runtime, callback, None)
        try:
            return self._sentence(request, noise, prefix)
        finally:
            self.lib.scyllasband_test_set_noise(self.runtime, self.noise_type(), None)

    def _sentence(self, request: dict, noise: np.ndarray | None, prefix: np.ndarray | None):
        out_json, latents, audio = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        latent_count, sample_count = ctypes.c_int64(), ctypes.c_int64()
        fp = ctypes.POINTER(ctypes.c_float)
        noise_c = np.ascontiguousarray(noise, np.float32) if noise is not None else None
        prefix_c = np.ascontiguousarray(prefix, np.float32) if prefix is not None and prefix.shape[-1] else None
        status = self.lib.scyllasband_test_synthesize_sentence(
            self.runtime, json.dumps(request).encode(),
            noise_c.ctypes.data_as(fp) if noise_c is not None else None, 0 if noise_c is None else noise_c.shape[-1],
            prefix_c.ctypes.data_as(fp) if prefix_c is not None else None, 0 if prefix_c is None else prefix_c.shape[-1],
            ctypes.byref(out_json), ctypes.byref(latents), ctypes.byref(latent_count), ctypes.byref(audio), ctypes.byref(sample_count))
        self._check(status, "synthesize_sentence")
        meta = json.loads(self._take_text(out_json))
        if noise is None:
            return meta, None, None
        lat = np.ctypeslib.as_array(ctypes.cast(latents, fp), shape=(latent_count.value,)).copy()
        wav = np.ctypeslib.as_array(ctypes.cast(audio, fp), shape=(sample_count.value,)).copy()
        self.lib.scyllasband_test_free(latents)
        self.lib.scyllasband_test_free(audio)
        return meta, lat.reshape(-1, noise.shape[-1]), wav

    def _request(self, text: str, voice: str, seed: int | None, steps: int = 0, sampler: str | None = None, delivery: str | None = None):
        request = Request()
        self.lib.scyllasband_request_init(ctypes.byref(request))
        request.text, request.voice_id = text.encode(), voice.encode()
        if delivery is not None:
            request.delivery = delivery.encode()
        request.steps, request.sampler = steps, {None: 0, "heun": 1, "euler": 2}[sampler]
        if seed is not None:
            request.seed, request.has_seed = seed, 1
        return request

    def plan(self, text: str, voice: str, delivery: str | None = None) -> dict:
        out = ctypes.c_void_p()
        request = self._request(text, voice, None, delivery=delivery)
        self._check(self.lib.scyllasband_plan_json(self.runtime, ctypes.byref(request), ctypes.byref(out)), "plan_json")
        value = ctypes.cast(out, ctypes.c_char_p).value.decode()
        self.lib.scyllasband_test_free(out)
        return json.loads(value)

    def synthesize(self, text: str, voice: str, seed: int, noise=None, steps: int = 0, sampler: str | None = None):
        callback = self.noise_type(noise) if noise is not None else self.noise_type()
        self.lib.scyllasband_test_set_noise(self.runtime, callback, None)
        request, audio = self._request(text, voice, seed, steps, sampler), Audio()
        try:
            self._check(self.lib.scyllasband_synthesize(self.runtime, ctypes.byref(request), ctypes.byref(audio)), "synthesize")
            samples = np.ctypeslib.as_array(audio.samples, shape=(audio.sample_count,)).copy() if audio.sample_count else np.zeros(0, np.float32)
            meta = json.loads(audio.metadata_json.decode())
        finally:
            self.lib.scyllasband_audio_free(ctypes.byref(audio))
            self.lib.scyllasband_test_set_noise(self.runtime, self.noise_type(), None)
        return samples, meta

    def _sing_request(self, score: dict, voice: str, *, seed: int | None = None, decoder: str | None = None, transpose: int = 0,
                      register: bool = True, pitch_follow: float = 1.0, pitch_level: bool = False):
        request = SingRequest()   # its size against the library's was checked when the library loaded
        self.lib.scyllasband_sing_request_init(ctypes.byref(request))
        request._score = json.dumps(score).encode()   # keep the bytes alive with the request
        request.score_json, request.voice_id = request._score, voice.encode()
        if seed is not None:
            request.seed, request.has_seed = seed, 1
        if decoder:
            request.decoder = decoder.encode()
        request.transpose, request.use_register = transpose, 1 if register else 0
        request.pitch_follow, request.pitch_level = pitch_follow, int(pitch_level)
        return request

    def sing_plan(self, score: dict, voice: str, **kwargs) -> dict:
        out = ctypes.c_void_p()
        request = self._sing_request(score, voice, **kwargs)
        self._check(self.lib.scyllasband_test_sing_plan(self.runtime, ctypes.byref(request), ctypes.byref(out)), "sing_plan")
        return json.loads(self._take_text(out))

    def sing(self, score: dict, voice: str, seed: int, noise=None, **kwargs):
        callback = self.noise_type(noise) if noise is not None else self.noise_type()
        self.lib.scyllasband_test_set_noise(self.runtime, callback, None)
        request, audio = self._sing_request(score, voice, seed=seed, **kwargs), Audio()
        try:
            self._check(self.lib.scyllasband_sing(self.runtime, ctypes.byref(request), ctypes.byref(audio)), "sing")
            samples = np.ctypeslib.as_array(audio.samples, shape=(audio.sample_count,)).copy() if audio.sample_count else np.zeros(0, np.float32)
            meta = json.loads(audio.metadata_json.decode())
        finally:
            self.lib.scyllasband_audio_free(ctypes.byref(audio))
            self.lib.scyllasband_test_set_noise(self.runtime, self.noise_type(), None)
        return samples, meta

    def _records_request(self, records: list, *, seed: int | None = None, steps: int = 0, sampler: str | None = None, pause_ms: float = 0.0,
                         normalize: bool = True):
        request = RecordsRequest()   # its size against the library's was checked when the library loaded
        self.lib.scyllasband_records_request_init(ctypes.byref(request))
        request._records = json.dumps(records).encode()
        request.records_json = request._records
        request.steps, request.sampler, request.pause_ms, request.normalize_text = steps, {None: 0, "heun": 1, "euler": 2}[sampler], pause_ms, int(normalize)
        if seed is not None:
            request.seed, request.has_seed = seed, 1
        return request

    def records_plan(self, records: list, normalize: bool = True) -> dict:
        out = ctypes.c_void_p()
        request = self._records_request(records, normalize=normalize)
        self._check(self.lib.scyllasband_plan_records_json(self.runtime, ctypes.byref(request), ctypes.byref(out)), "plan_records_json")
        return json.loads(self._take_text(out))

    def records_stream(self, records: list, seed: int, noise=None, style: str | None = None, **kwargs):
        """The whole stream's audio and the AUDIO events' metadata. ``style``: a speech style of the bundle (ABI 3.2)."""
        pieces, metas = [], []

        def on_event(event, _user):
            e = event.contents
            if e.type == 3:
                pieces.append(np.ctypeslib.as_array(e.samples, shape=(e.sample_count,)).copy() if e.sample_count else np.zeros(0, np.float32))
                metas.append(json.loads(e.metadata_json.decode()))
            return 0

        callback = EventCallback(on_event)
        noise_callback = self.noise_type(noise) if noise is not None else self.noise_type()
        self.lib.scyllasband_test_set_noise(self.runtime, noise_callback, None)
        request = self._records_request(records, seed=seed, **kwargs)
        try:
            if style is None:
                status = self.lib.scyllasband_synthesize_records_stream(self.runtime, ctypes.byref(request), callback, None)
            else:
                status = self.lib.scyllasband_synthesize_records_style_stream(self.runtime, ctypes.byref(request), style.encode(), callback, None)
            self._check(status, "records_stream")
        finally:
            self.lib.scyllasband_test_set_noise(self.runtime, self.noise_type(), None)
        return (np.concatenate(pieces) if pieces else np.zeros(0, np.float32)), metas

    def voices(self) -> dict:
        return json.loads(self.lib.scyllasband_voices_json(self.runtime).decode())


class ReferenceNoise:
    """The Python engine's draws for a target, as the native runtime's test noise source: the pitch predictor's and the
    flow's rows from the target's generator (a sung phrase draws the flow's only), then, for a decoder that takes noise, its
    samples from the same generator (asked for with a latent dim of 1)."""

    def __init__(self, sung: bool = False, pitch: bool = False):
        self.sung, self.generators = sung and not pitch, {}   # ``pitch``: sung phrases draw the pitch rows too

    def __call__(self, index, seed, has_seed, dim, frames, pointer, _user):
        key = int(seed) if has_seed else None
        if dim == 1:
            values = self.generators.pop(key, None) or np.random.default_rng(key)
            values = values.standard_normal(frames).astype(np.float32)
        else:
            self.generators[key] = generator = np.random.default_rng(key)
            values = np.zeros((dim, frames), np.float32)
            first = 2 if self.sung else 0
            values[first:] = generator.standard_normal((dim - first, frames)).astype(np.float32)
        ctypes.memmove(pointer, values.ctypes.data, values.nbytes)


class NoisePool:
    """Stands in for the generator a decoder's noise is drawn from, so both runtimes decode with the same samples."""

    def __init__(self, seed: int, count: int):
        self.values = np.random.default_rng(seed).standard_normal(count).astype(np.float32)

    def standard_normal(self, count: int) -> np.ndarray:
        return self.values[:count]


def snr_db(reference: np.ndarray, candidate: np.ndarray) -> float:
    n = min(reference.size, candidate.size)
    if reference.size != candidate.size:
        return float("-inf")
    error = float(np.sum((reference[:n].astype(np.float64) - candidate[:n]) ** 2))
    signal = float(np.sum(reference[:n].astype(np.float64) ** 2))
    return float("inf") if error == 0 else 10 * math.log10(max(signal, 1e-30) / error)


def max_abs(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.size != candidate.size:
        return float("inf")
    return float(np.max(np.abs(reference.astype(np.float64) - candidate))) if reference.size else 0.0


def rel_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    denominator = float(np.linalg.norm(reference.astype(np.float64)))
    return float(np.linalg.norm(reference.astype(np.float64) - candidate)) / max(denominator, 1e-30)


ACCELERATORS = {"cpu": 0, "gpu": 1, "ane": 3}
CHECKS = ("frontend", "sentences", "long_form", "records", "lines", "singing")


def reference_runtime(bundle: str, backend: str, compute_units: str = "cpu"):
    from scyllasband.engine import Engine
    from scyllasband.runtime import ScyllasBandRuntime
    if backend == "apple":   # the bundle names Core ML or Core AI; run it on the native side's compute unit
        return ScyllasBandRuntime.from_bundle(Path(bundle), compute_units=compute_units)
    factory = None
    if backend == "litert":
        from scyllasband.litert import litert_session_factory
        factory = litert_session_factory(Path(bundle))
    engine = Engine(bundle, backend=backend, session_factory=factory)
    return ScyllasBandRuntime(engine, bundle_dir=Path(bundle), backend=backend)


def check_frontend(native: Native, report: dict, failures: list[str]) -> None:
    from scyllasband.g2p import punctuated_segments
    from scyllasband.planner import split_sentences
    from scyllasband.text_normalizer import normalize_spoken_text
    mismatches = []
    cases = 0
    for language in FRONTEND_LANGUAGES:
        corpus = list(FRONTEND_CORPUS) + [t for _, t in TEXTS] + list(FRONTEND_EXTRA.get(language, ()))
        for text in corpus:
            cases += 1
            expected, got = normalize_spoken_text(text, language=language), native.normalize(text, language)
            if expected != got:
                mismatches.append(dict(kind="normalize", language=language, text=text, python=expected, native=got))
            for source in (text, expected):
                if split_sentences(source) != native.split_sentences(source):
                    mismatches.append(dict(kind="split_sentences", text=source))
                for max_chars in (140, 12):
                    want = [(segment, list(tokens)) for segment, tokens in punctuated_segments(source, max_chars=max_chars)]
                    if want != native.segments(source, max_chars):
                        mismatches.append(dict(kind="segments", text=source, max_chars=max_chars))
    # Unicode tables: every scalar value through lower() and NFC.
    scalar = lambda cp: cp and not 0xD800 <= cp <= 0xDFFF  # noqa: E731 (NUL ends a C string)
    chars = "".join(chr(cp) for cp in range(0x110000) if scalar(cp))
    unicode_mismatch = 0
    step = 4096
    for start in range(0, len(chars), step):
        block = chars[start:start + step]
        if native.unicode(block, "lower") != block.lower():
            unicode_mismatch += 1
    import random
    rng = random.Random(0)
    pool = ["\u03a3", "\u0391", "\u03c3", "'", "\u0301", "\u00ad", ".", " ", "1", "a", "\u02b0", "\u200d", ":", "\u1fbc", "\u01c5"]
    for _ in range(2000):  # context-dependent lowercasing (final sigma)
        text = "".join(rng.choice(pool) for _ in range(rng.randint(1, 8)))
        if native.unicode(text, "lower") != text.lower():
            unicode_mismatch += 1
    import unicodedata
    samples = ["é", "Å", "Å", "ẛ̣", "ą́", "q̣̇", "각", "각",
               "Việt Nam", "Việt Nam", "Ą́", "Ǻ"]
    samples += ["".join(chr(cp) for cp in range(base, base + 256) if scalar(cp)) for base in range(0, 0x30000, 256)]
    nfc_mismatch = sum(native.unicode(s, "nfc") != unicodedata.normalize("NFC", s) for s in samples)
    decomposed = [unicodedata.normalize("NFD", "".join(chr(cp) for cp in range(base, base + 256) if scalar(cp))) for base in range(0, 0x30000, 256)]
    nfc_mismatch += sum(native.unicode(s, "nfc") != unicodedata.normalize("NFC", s) for s in decomposed)
    # The typed spellings of non-verbal words (v5 bundles): every variant in every casing between every pair of neighbours.
    from scyllasband.text_normalizer import nonverbal_spellings
    spelling_cases = 0
    for variant in SPELLING_VARIANTS:
        for word in dict.fromkeys((variant.lower(), variant.upper(), variant.capitalize(), variant[:-1].lower() + variant[-1:].upper())):
            texts = [before + word + after for before in SPELLING_NEIGHBOURS[0] for after in SPELLING_NEIGHBOURS[1]]
            for language in ("en_us", "de"):
                spelling_cases += 1
                expected, got = [nonverbal_spellings(t, language=language) for t in texts], [native.spellings(t, language) for t in texts]
                if expected != got:
                    wrong = next((t, e, g) for t, e, g in zip(texts, expected, got) if e != g)
                    mismatches.append(dict(kind="nonverbal_spellings", language=language, text=wrong[0], python=wrong[1], native=wrong[2]))
    cases += spelling_cases
    report["frontend"] = dict(cases=cases, mismatches=mismatches[:20], mismatch_count=len(mismatches), unicode_lower_block_mismatches=unicode_mismatch,
                              nfc_mismatches=nfc_mismatch)
    if mismatches or unicode_mismatch or nfc_mismatch:
        failures.append(f"frontend: {len(mismatches)} mismatches, lower blocks {unicode_mismatch}, nfc {nfc_mismatch}")


def python_targets(engine, plan, speed: float = 1.0, style: str | None = None):
    """The targets the Python streaming loop speaks for ``plan`` in ``style``, without synthesizing them:
    (chunk, sentence, durations, delivery, first of its chain)."""
    from scyllasband.streaming import _chains, _ChainStream, _next_target, style_delivery
    spoken = 0
    mode = engine.speech_style(style)[0]
    for chain in _chains(plan.chunks):
        stream = _ChainStream(engine, chain)
        values, present, row, resolved = style_delivery(engine, style, chain[0])
        delivery = (values, present, resolved["pitch"], engine.style_pace(present, resolved["pace"]))
        start = 0
        while True:
            end, sentence, durations = _next_target(engine, stream, start, spoken == 0, delivery, speed, row, mode)
            yield stream.target_chunk(start, end), sentence, durations, delivery, start == 0
            spoken += 1
            if stream.at_end(end):
                break
            start = end


def compare_targets(native: Native, engine, plan, voice: str, label: str, failures: list[str], args, style: str | None = None) -> list[dict]:
    """Native durations, latents and audio for each Python target, given the same sentence, noise and prefix (on a v5 bundle
    also the same style row and the pitch contour rendered so far, whose native rendering is compared too)."""
    from scyllasband.delivery import delivery_spec
    language = plan.chunks[0].language
    rows = []
    tail = contour = pitch_tail = None
    mode, controlled = engine.speech_style(style)
    pitched = engine.decoder_takes_pitch(engine.default_decoder)   # the decoder is fed the targets' pitch and noise
    for index, (chunk, sentence, python_durations, delivery, chain_start) in enumerate(python_targets(engine, plan, style=style)):
        tail, contour, pitch_tail = (None, None, None) if chain_start else (tail, contour, pitch_tail)
        request = dict(phones=sentence.phones, word_starts=sentence.word_starts, before_ids=sentence.before_ids, after_ids=sentence.after_ids,
                       min_pauses=sentence.min_pauses, voice=voice, language=language, delivery=delivery_spec(chunk.delivery), steps=args.steps,
                       sampler=args.sampler, speed=1.0)
        if engine.v5:
            request.update(style=mode, controlled=controlled, sentence_starts=sentence.sentence_starts,
                           pitch_prefix=[] if contour is None else [float(v) for v in contour.reshape(-1)])
        native_durations = native.sentence(request, None, None)[0]["durations"]
        length = int(sum(python_durations))
        noise = np.random.default_rng(SEED + 31 * index).standard_normal((2 + engine.latent_dim, length)).astype(np.float32)
        result = engine.synthesize_sentence(sentence, voice=voice, language=language, delivery=delivery, prefix=tail, steps=args.steps,
                                            sampler=args.sampler, pitch_noise=noise[:2], noise=noise[2:], durations=python_durations,
                                            delivery_mode=mode, pitch_prefix=contour)
        pool = NoisePool(SEED + 31 * index + 1, (engine.decode_context + length) * 512) if pitched else None
        python_audio = engine.decode(result.latents, voice=voice, language=language, left=tail, pitch=result.pitch, left_pitch=pitch_tail,
                                     rng=pool)
        if pitched:
            request.update(prefix_pitch=[] if pitch_tail is None else [float(v) for v in pitch_tail])
        native_meta, native_latents, native_audio = native.sentence(dict(request, durations=python_durations), noise, tail,
                                                                    decoder_noise=pool.values if pitched else None)
        latent_rel = rel_error(result.latents, native_latents)
        snr = snr_db(python_audio, native_audio)
        rows.append(dict(voice=voice, text=label, target=index, chunk_id=chunk.chunk_id, phones=len(sentence.phones), frames=length,
                         bucket=result.bucket, durations_identical=python_durations == native_durations, duration_frames_python=length,
                         duration_frames_native=int(sum(native_durations)), latent_rel=latent_rel, snr_db=snr,
                         max_abs=max_abs(python_audio, native_audio), prefix_frames=native_meta["prefix_frames"]))
        if python_durations != native_durations:
            failures.append(f"durations differ: {voice}/{label}/{chunk.chunk_id}")
        if latent_rel > args.latent_tolerance:
            failures.append(f"latents differ: {voice}/{label}/{chunk.chunk_id}: rel {latent_rel:.3g}")
        if snr < args.min_snr:
            failures.append(f"audio SNR {snr:.1f} dB: {voice}/{label}/{chunk.chunk_id}")
        if engine.v5:
            native_contour = np.asarray(native_meta["contour"], np.float32).reshape(2, -1)
            rows[-1].update(contour_rel=rel_error(result.contour, native_contour), pitch_prefix_frames=native_meta["pitch_prefix_frames"],
                            delivery_mode=native_meta["delivery_mode"])
            if (rows[-1]["contour_rel"] > args.latent_tolerance or native_meta["pitch_prefix_frames"] != result.metadata["pitch_prefix_frames"]
                    or native_meta["delivery_mode"] != mode):
                failures.append(f"pitch contour, its prefix or the style row differs: {voice}/{label}/{chunk.chunk_id}: rel {rows[-1]['contour_rel']:.3g}")
            if engine.pitch_prefix_frames:
                contour = (result.contour if contour is None else np.concatenate([contour, result.contour], -1))[:, -engine.pitch_prefix_frames:]
        joined = result.latents if tail is None else np.concatenate([tail, result.latents], -1)
        tail = joined[:, -max(engine.prefix_frames, engine.decode_context):]
        if pitched:
            pitch_tail = (result.pitch if pitch_tail is None else np.concatenate([pitch_tail, result.pitch]))[-tail.shape[-1]:]
    return rows


def compare_g2p(native: Native, engine, plan, label: str, failures: list[str]) -> bool:
    identical = True
    for chunk in plan.chunks:
        python_g2p = engine.phonemize(chunk.text, language=chunk.language)
        native_g2p = native.phonemize(chunk.text, chunk.language)
        if any(python_g2p[key] != native_g2p[key] for key in ("phones", "word_starts", "word_boundary_candidates")):
            identical = False
            failures.append(f"g2p differs: {label}/{chunk.chunk_id}: {python_g2p['phones']} vs {native_g2p['phones']}")
    return identical


def worst_of(rows: list[dict]) -> dict:
    return dict(latent_rel=max((r["latent_rel"] for r in rows), default=0.0), snr_db=min((r["snr_db"] for r in rows), default=float("inf")),
                max_abs=max((r.get("max_abs", 0.0) for r in rows), default=0.0))


def check_sentences(native: Native, runtime, report: dict, failures: list[str], args) -> None:
    engine = runtime.engine
    rows = []
    g2p_identical = True
    cases = [(voice, kind, text, None) for voice in args.voices for kind, text in TEXTS]
    cases += [(voice, "statement+delivery", TEXTS[-1][1], DELIVERY) for voice in args.voices]
    for voice, kind, text, delivery in cases:
        plan = runtime.plan_text(text, voice_id=voice, delivery=delivery)
        if native.plan(text, voice, delivery) != json.loads(json.dumps(plan.to_dict())):
            failures.append(f"plan differs: {voice}/{kind}")
        g2p_identical &= compare_g2p(native, engine, plan, f"{voice}/{kind}", failures)
        rows += compare_targets(native, engine, plan, voice, kind, failures, args)
    if engine.v5:   # the lines for the v5 rules, target by target in their style
        for label, voice, language, style, text in V5_LINES:
            if voice not in runtime.voices or (language is not None and language not in runtime.voice_for_id(voice).languages):
                continue
            plan = runtime.plan_text(text, voice_id=voice, language=language)
            g2p_identical &= compare_g2p(native, engine, plan, f"{voice}/{label}", failures)
            rows += compare_targets(native, engine, plan, voice, label, failures, args, style=style)
    report["sentences"] = dict(rows=rows, count=len(rows), worst=worst_of(rows), g2p_identical=g2p_identical,
                               durations_identical=all(r["durations_identical"] for r in rows))


def end_kind(chunk_id: str, text: str, plan) -> str:
    """Where a target ends: a paragraph (or the passage), a sentence, a clause or between words."""
    label = chunk_id.split("+")[-1]
    index = next(i for i, c in enumerate(plan.chunks) if c.chunk_id == label.split(".")[0])
    sentence = plan.chunks[index]
    if "." not in label or sentence.text.endswith(text):
        return "paragraph" if sentence.paragraph_end or index == len(plan.chunks) - 1 else "sentence"
    return "clause" if text.rstrip("\"'”’»)]")[-1:] in ",;:—-" else "word"


def check_long_form(native: Native, runtime, report: dict, failures: list[str], args) -> None:
    from scyllasband.runtime import SynthesisRequest
    text = "\n\n".join([" ".join(t for _, t in TEXTS), *LONG_FORM_EXTRA])
    out = dict()
    # Built-in noise: runs end to end with a fixed seed and is reproducible.
    started = time.perf_counter()
    first, meta = native.synthesize(text, "scylla", SEED, steps=args.steps, sampler=args.sampler)
    second, _ = native.synthesize(text, "scylla", SEED, steps=args.steps, sampler=args.sampler)
    out["native_seconds"] = round(time.perf_counter() - started, 2)
    out["native_samples"] = int(first.size)
    out["native_chunks"] = len(meta["chunks"])
    out["native_reproducible"] = bool(np.array_equal(first, second))
    if first.size == 0 or not out["native_reproducible"] or not np.isfinite(first).all():
        failures.append("long-form native synthesis did not produce reproducible finite audio")
    # The reference's noise injected: the native loop should speak the same targets and the whole passage should match.
    reference = runtime.synthesize(SynthesisRequest(text=text, voice_id="scylla", seed=SEED, steps=args.steps, sampler=args.sampler))

    noise = ReferenceNoise()

    injected, injected_meta = native.synthesize(text, "scylla", SEED, noise=noise, steps=args.steps, sampler=args.sampler)
    python_targets_ = reference.metadata["chunks"]
    native_targets = injected_meta["chunks"]
    out["reference_samples"] = int(reference.audio.size)
    out["injected_samples"] = int(injected.size)
    python_chunks = [(c["chunk"]["chunk_id"], c["chunk"]["text"]) for c in python_targets_]
    native_chunks = [(c["chunk"]["chunk_id"], c["chunk"]["text"]) for c in native_targets]
    out["chunks_identical"] = python_chunks == native_chunks
    out["durations_identical"] = [c["durations"] for c in python_targets_] == [c["durations"] for c in native_targets]
    differing = sorted({key for key in TARGET_KEYS for p, n in zip(python_targets_, native_targets) if p[key] != n[key]})
    out["target_metadata_identical"] = len(python_targets_) == len(native_targets) and not differing
    frames = [sum(c["durations"]) for c in python_targets_]
    out["targets"] = len(python_targets_)
    out["target_frames"] = [min(frames), max(frames)]
    out["joined"] = sum("+" in chunk_id for chunk_id, _ in python_chunks)
    out["partial"] = sum("." in chunk_id for chunk_id, _ in python_chunks)
    plan = runtime.plan_text(text, voice_id="scylla")
    ends = [end_kind(chunk_id, t, plan) for chunk_id, t in python_chunks]
    out["ends"] = {kind: ends.count(kind) for kind in ("paragraph", "sentence", "clause", "word")}
    out["chunks"] = [dict(chunk_id=chunk_id, text=t, frames=f) for (chunk_id, t), f in zip(python_chunks, frames)]
    if not out["chunks_identical"]:
        failures.append("long-form chunks differ from the reference")
    if not out["durations_identical"]:
        failures.append("long-form durations differ from the reference")
    if not out["target_metadata_identical"]:
        failures.append(f"long-form target metadata differs from the reference: {differing}")
    out["snr_db"] = snr_db(reference.audio, injected)
    if out["snr_db"] < args.min_snr:
        failures.append(f"long-form SNR {out['snr_db']:.1f} dB")
    # Per target, the native graphs given the reference's sentence, noise and prefix.
    rows = compare_targets(native, runtime.engine, plan, "scylla", "long_form", failures, args)
    out["per_target"] = dict(count=len(rows), worst=worst_of(rows), durations_identical=all(r["durations_identical"] for r in rows))
    report["long_form"] = out


# Records (group-speak): several voices, languages and delivery forms, an empty record that still starts a chain, and errors.
RECORDS = (
    dict(text="Hello there. It has been a while.", voice="scylla"),
    dict(text="It has, and the weather has not improved.", voice="ink", language="en_gb", delivery="intensity=-1,pace=-0.5"),
    dict(text="", voice="scylla", delivery={"pace": 1}),
    dict(text="Nobody asked about the weather!", voice="max", intensity=1.5, pitch=1),
    dict(text="Then let us talk about the bridge instead.\n\nIt is still standing.", voice="scylla", delivery={"pace": "0.5", "pitch": None}),
    dict(text="Hola, ¿qué tal? Todo bien por aquí.", voice="scylla", language="es"),
    dict(text="Il fait -3,5 °C à 15:00; la pile est à 97 %, il reste 18 jours, et 22 en 2026. Il en reste huit.", voice="scylla",
         language="fr"),
)
BAD_RECORDS = (
    [dict(text="Hi.", voice=" ")], [dict(text="Hi.", voice="nobody")], [dict(text="Hi.", voice="scylla", language="xx")],
    [dict(text="Hi.", voice="scylla", emotion="happy")], [dict(text="Hi.", voice="scylla", pace=1, delivery="pace=1")],
    [dict(text="Hi.", voice="scylla", delivery={"energy": 1})], [dict(text="Hi.", voice="scylla", delivery={"speed": 1, "tempo": 2})],
    [dict(text="Hi.", voice="scylla", delivery={"pace": "fast"})], [dict(text="Hi.", voice="scylla", delivery={"pitch": True})],
    [dict(text="Hi.", voice="scylla", delivery=3)],
)


def check_records(native: Native, runtime, report: dict, failures: list[str], args) -> None:
    """Records plans, errors and the records stream with pause_ms against the Python runtime."""
    out = dict()
    records = [r for r in RECORDS if r.get("language") is None or r["language"] in runtime.voice_for_id(r["voice"]).languages]
    python_plan = json.loads(json.dumps(runtime.plan_records(records).to_dict()))
    native_plan = native.records_plan(records)
    out["plan_identical"] = python_plan == native_plan
    out["chains"] = python_plan["chains"]
    if not out["plan_identical"]:
        failures.append("records plan differs from the reference")
    errors = []
    for bad in BAD_RECORDS:
        try:
            runtime.plan_records(bad)
            python_error = None
        except ValueError as exc:
            python_error = str(exc)
        try:
            native.records_plan(bad)
            native_error = None
        except RuntimeError as exc:
            native_error = str(exc).split(": ", 1)[1] if ": " in str(exc) else str(exc)
        errors.append(dict(python=python_error, native=native_error))
        if python_error is None or python_error != native_error:
            failures.append(f"records error differs: {python_error!r} vs {native_error!r}")
    out["errors"] = errors
    # The stream with pause_ms, with the reference's noise injected.
    pause_ms = 250.0
    reference = runtime.render_records(records, seed=SEED, steps=args.steps, sampler=args.sampler, pause_ms=pause_ms)

    noise = ReferenceNoise()

    injected, metas = native.records_stream(records, SEED, noise=noise, steps=args.steps, sampler=args.sampler, pause_ms=pause_ms)
    python_chunks = [(c["chunk"]["chunk_id"], c["chunk"]["chain_id"]) for c in reference.metadata["chunks"]]
    native_chunks = [(m["chunk"]["chunk_id"], m["chunk"]["chain_id"]) for m in metas]
    out["targets_identical"] = python_chunks == native_chunks
    out["samples"] = [int(reference.audio.size), int(injected.size)]
    out["snr_db"] = snr_db(reference.audio, injected)
    if not out["targets_identical"]:
        failures.append("records stream targets differ from the reference")
    if out["snr_db"] < args.min_snr:
        failures.append(f"records stream SNR {out['snr_db']:.1f} dB")
    if runtime.engine.v5:   # a speech style: rap is sent to all three models without intensity and pace, and takes neither
        rap = [dict(text="No pause, no doubt. Just the beat and me, and the long way round.", voice="scylla", pitch=1)]
        reference = runtime.render_records(rap, seed=SEED, steps=args.steps, sampler=args.sampler, style="rap")
        injected, metas = native.records_stream(rap, SEED, noise=noise, steps=args.steps, sampler=args.sampler, style="rap")
        row = runtime.engine.speech_style("rap")[0]
        out["rap"] = dict(snr_db=snr_db(reference.audio, injected), max_abs=max_abs(reference.audio, injected),
                          targets_identical=[c["durations"] for c in reference.metadata["chunks"]] == [m["durations"] for m in metas],
                          rows=sorted({m["delivery_mode"] for m in metas}), delivery_set=any(m["delivery_set"] for m in metas))
        if out["rap"]["snr_db"] < args.min_snr or not out["rap"]["targets_identical"] or out["rap"]["rows"] != [row] or out["rap"]["delivery_set"]:
            failures.append(f"rap stream differs from the reference: {out['rap']}")
        refusals = []
        for records, style in (([dict(text="Hi there.", voice="scylla", pace=1)], "rap"), ([dict(text="Hi there.", voice="scylla")], "pop"),
                               ([dict(text="Hi there.", voice="scylla")], "opera")):
            try:
                runtime.render_records(records, seed=SEED, style=style)
                python_error = None
            except ValueError as exc:
                python_error = str(exc)
            try:
                native.records_stream(records, SEED, style=style)
                native_error = None
            except RuntimeError as exc:
                native_error = str(exc).split(": ", 1)[1] if ": " in str(exc) else str(exc)
            refusals.append(dict(python=python_error, native=native_error))
            if python_error is None or python_error != native_error:
                failures.append(f"style refusal differs: {python_error!r} vs {native_error!r}")
        out["style_refusals"] = refusals
    report["records"] = out


def check_lines(native: Native, runtime, report: dict, failures: list[str], args) -> None:
    """v5 bundles: each line of V5_LINES spoken whole by both loops with the reference's noise injected. Per line: whether the
    targets (ids and texts), their phones and their durations are identical, and the waveform's SNR and largest difference."""
    noise = ReferenceNoise()

    rows = []
    for label, voice, language, style, text in V5_LINES:
        if voice not in runtime.voices or (language is not None and language not in runtime.voice_for_id(voice).languages):
            continue
        records = [dict(text=text, voice=voice, **({} if language is None else dict(language=language)))]
        options = {} if style is None else dict(style=style)
        reference = runtime.render_records(records, seed=SEED, steps=args.steps, sampler=args.sampler, **options)
        injected, metas = native.records_stream(records, SEED, noise=noise, steps=args.steps, sampler=args.sampler, **options)
        python_targets_ = reference.metadata["chunks"]
        same = lambda key: [c[key] for c in python_targets_] == [m[key] for m in metas]   # noqa: E731
        row = dict(label=label, voice=voice, language=python_targets_[0]["chunk"]["language"], style=style or "spoken",
                   plan_identical=native.records_plan(records) == json.loads(json.dumps(runtime.plan_records(records).to_dict())),
                   targets=[c["chunk"]["text"] for c in python_targets_],
                   targets_identical=[(c["chunk"]["chunk_id"], c["chunk"]["text"]) for c in python_targets_]
                   == [(m["chunk"]["chunk_id"], m["chunk"]["text"]) for m in metas],
                   phones_identical=same("phones"), durations_identical=same("durations"),
                   metadata_identical=all(same(key) for key in (*TARGET_KEYS, "pitch_prefix_frames", "delivery_mode", "delivery_set")),
                   phones=sum(len(c["phones"]) for c in python_targets_), frames=sum(c["latent_frames"] for c in python_targets_),
                   samples=[int(reference.audio.size), int(injected.size)], snr_db=snr_db(reference.audio, injected),
                   max_abs=max_abs(reference.audio, injected))
        rows.append(row)
        for key in ("plan_identical", "targets_identical", "phones_identical", "durations_identical", "metadata_identical"):
            if not row[key]:
                failures.append(f"v5 line {label}: not {key}")
        if row["snr_db"] < args.min_snr:
            failures.append(f"v5 line {label}: SNR {row['snr_db']:.1f} dB")
    report["v5_lines"] = rows


def check_singing(native: Native, runtime, report: dict, failures: list[str], args) -> None:
    """Sing plans, per-phrase graphs and whole songs against the Python runtime (v4 bundles)."""
    from scyllasband.singing import plan_song
    engine = runtime.engine
    info = native.voices().get("singing", {})
    out = dict(native_info=info)
    if not runtime.supports_singing:
        out["supported"] = False
        if info.get("supported"):
            failures.append("native reports singing on a bundle the reference cannot sing with")
        report["singing"] = out
        return
    out["supported"] = True
    python_decoders = sorted(name for name, graphs in engine.decoder_graphs.items() if graphs)
    if sorted(info.get("decoders", [])) != python_decoders or not info.get("supported"):
        failures.append(f"singing info differs: {info} vs decoders {python_decoders}")
    scores = dict(SCORES, **(SCORES_V5 if engine.v5 else {}))
    if args.melodies:
        for path in sorted(Path(args.melodies).glob("*.json")):
            scores[path.stem] = json.loads(path.read_text())
    plans = differing = 0
    for voice in args.voices:
        language = runtime.resolve_language_for_voice(voice, None)
        for name, score in scores.items():
            for transpose, register in ((0, True), (-5, True), (0, False)):
                plans += 1
                python = plan_song(score, engine, voice, language, register=register, transpose=transpose)
                native_plan = native.sing_plan(score, voice, transpose=transpose, register=register)
                same = (python.register_shift == native_plan["register_shift"] and python.mode_id == native_plan["mode_id"]
                        and len(python.phrases) == len(native_plan["phrases"]))
                for p, n in zip(python.phrases, native_plan["phrases"]):
                    same &= (p.phrase.text == n["text"] and list(p.sentence.phones) == n["phones"] and list(p.durations) == n["durations"]
                             and p.frames == n["frames"] and round(p.phrase.start, 4) == n["start"] and round(p.phrase.end, 4) == n["end"]
                             and np.array_equal(np.asarray(p.melody, np.float32).reshape(-1), np.asarray(n["melody"], np.float32)))
                if not same:
                    differing += 1
                    failures.append(f"sing plan differs: {voice}/{name}/transpose {transpose}/register {register}")
    out["plans"] = dict(count=plans, differing=differing)
    # Per phrase: the native graphs given the reference's phones, durations, melody and noise, with each decoder.
    singing = engine.singing
    from scyllasband.singing import GUIDANCE_STEPS
    steps, sampler, guidance = int(singing.get("steps") or 8), str(singing.get("sampler") or "heun"), float(singing.get("guidance", 1.0))
    guidance_until = GUIDANCE_STEPS[str(singing.get("guidance_steps") or "all")]
    delivery = (np.zeros((1, 5), np.float32), np.zeros((1, 5), bool))
    rows = []
    voice = args.voices[0]
    language = runtime.resolve_language_for_voice(voice, None)
    for name in ("pop", "ballad", "song", *(SCORES_V5 if engine.v5 else ())):
        if args.sing_scores and name not in args.sing_scores:
            continue
        plan = plan_song(scores[name], engine, voice, language)
        for item in plan.phrases:
            noise = np.zeros((2 + engine.latent_dim, item.frames), np.float32)
            noise[2:] = np.random.default_rng(SING_SEED + item.index).standard_normal((engine.latent_dim, item.frames)).astype(np.float32)
            if getattr(engine, "sung_pitch_graphs", None):   # the pitch graph for singing from the score draws the first two rows
                noise[:2] = np.random.default_rng(SING_SEED + 53 * item.index + 2).standard_normal((2, item.frames)).astype(np.float32)
            result = engine.synthesize_sentence(item.sentence, voice=voice, language=language, delivery=delivery, steps=steps, sampler=sampler,
                                                pitch_noise=noise[:2], noise=noise[2:], durations=item.durations, melody=item.melody, delivery_mode=plan.mode_id,
                                                guidance=guidance, guidance_until=guidance_until)
            for decoder in python_decoders:
                pool = NoisePool(SING_SEED + 97 * item.index + 1, item.frames * 512) if engine.decoder_takes_pitch(decoder) else None
                python_audio = engine.decode(result.latents, voice=voice, language=language, decoder=decoder, pitch=result.pitch, sung=True,
                                             rng=pool)
                request = dict(phones=list(item.sentence.phones), word_starts=list(item.sentence.word_starts), before_ids=[], after_ids=[],
                               voice=voice, language=language, delivery=None, steps=steps, sampler=sampler, speed=1.0, durations=list(item.durations),
                               melody=[float(v) for v in np.asarray(item.melody, np.float32).reshape(-1)], delivery_mode=plan.mode_id,
                               guidance=guidance, decoder=decoder, **({} if guidance_until is None else dict(guidance_until=guidance_until)))
                meta, native_latents, native_audio = native.sentence(request, noise, None, decoder_noise=None if pool is None else pool.values)
                latent_rel, snr = rel_error(result.latents, native_latents), snr_db(python_audio, native_audio)
                rows.append(dict(score=name, phrase=item.index, frames=item.frames, bucket=result.bucket, decoder=decoder, latent_rel=latent_rel,
                                 snr_db=snr, max_abs=max_abs(python_audio, native_audio), samples=int(native_audio.size)))
                if meta.get("melody_source") != "score" or meta.get("delivery_mode") != plan.mode_id:
                    failures.append(f"sung phrase metadata: {name}/{item.index}: {meta.get('melody_source')}, mode {meta.get('delivery_mode')}")
                if latent_rel > args.latent_tolerance:
                    failures.append(f"sung latents differ: {name}/{item.index}/{decoder}: rel {latent_rel:.3g}")
                if snr < args.min_snr:
                    failures.append(f"sung audio SNR {snr:.1f} dB: {name}/{item.index}/{decoder}")
    out["phrases"] = dict(count=len(rows), worst={d: worst_of([r for r in rows if r["decoder"] == d]) for d in python_decoders}, rows=rows)
    # Whole songs with the reference's noise injected (phrase i draws from seed + i).
    noise = ReferenceNoise(sung=True, pitch=bool(getattr(engine, "sung_pitch_graphs", None)))

    songs = []
    for name in ("pop", "song", *(SCORES_V5 if engine.v5 else ()), *(sorted(set(scores) - set(SCORES) - set(SCORES_V5)) if args.sing_melodies else ())):
        if args.sing_scores and name not in args.sing_scores:
            continue
        for decoder in python_decoders:
            reference = runtime.sing(scores[name], voice, seed=SING_SEED, decoder=decoder)
            started = time.perf_counter()
            injected, meta = native.sing(scores[name], voice, SING_SEED, noise=noise, decoder=decoder)
            seconds = time.perf_counter() - started
            builtin, _ = native.sing(scores[name], voice, SING_SEED, decoder=decoder)
            again, _ = native.sing(scores[name], voice, SING_SEED, decoder=decoder)
            snr = snr_db(reference.audio, injected)
            plan_same = [p["durations"] for p in reference.metadata["phrases"]] == [p["durations"] for p in meta["phrases"]]
            plan_same &= [p["phones"] for p in reference.metadata["phrases"]] == [p["phones"] for p in meta["phrases"]]
            songs.append(dict(score=name, decoder=decoder, style=reference.metadata["style"], samples=int(injected.size),
                              reference_samples=int(reference.audio.size), snr_db=snr, max_abs=max_abs(reference.audio, injected),
                              phrases=len(meta["phrases"]), phrases_identical=plan_same, native_seconds=round(seconds, 2), reproducible=bool(np.array_equal(builtin, again)),
                              finite=bool(np.isfinite(builtin).all())))
            if snr < args.min_snr:
                failures.append(f"song SNR {snr:.1f} dB: {name}/{decoder}")
            if not plan_same:
                failures.append(f"song phrases differ: {name}/{decoder}")
            if not songs[-1]["reproducible"] or not songs[-1]["finite"]:
                failures.append(f"native song with built-in noise not reproducible or not finite: {name}/{decoder}")
    out["songs"] = songs
    report["singing"] = out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--voices", nargs="+", default=list(VOICES))
    parser.add_argument("--steps", type=int, help="flow steps on both sides (default: the bundle's)")
    parser.add_argument("--sampler", choices=["heun", "euler"], help="sampler on both sides (default: the bundle's)")
    parser.add_argument("--latent-tolerance", type=float, default=1e-4)
    parser.add_argument("--min-snr", type=float, default=50.0)
    parser.add_argument("--accelerator", choices=sorted(ACCELERATORS), default="cpu", help="Apple builds: compute unit on both sides")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--skip-frontend", action="store_true")
    parser.add_argument("--skip-speech", action="store_true", help="only the singing checks (v4 bundles)")
    parser.add_argument("--melodies", type=Path, help="extra score JSON files for the sing plan comparison")
    parser.add_argument("--sing-melodies", action="store_true", help="also sing the --melodies scores whole on both sides")
    parser.add_argument("--sing-scores", nargs="+", help="sing only these scores (by name)")
    parser.add_argument("--checks", nargs="+", choices=CHECKS, default=list(CHECKS), help="the checks to run (default: all)")
    args = parser.parse_args()

    native = Native(args.library)
    report: dict = dict(backend=native.backend, bundle=args.bundle)
    failures: list[str] = []
    if not args.skip_frontend and "frontend" in args.checks:
        check_frontend(native, report, failures)
    native.open(args.bundle, ACCELERATORS[args.accelerator])
    if native.backend == "apple":
        # Core AI specializes each asset once per process. The native bridge keeps the system's persistent
        # specialization and cannot adopt the one coreai-core's Python loader makes first, so load natively first.
        native.warmup("scylla")
    runtime = reference_runtime(args.bundle, native.backend, args.accelerator)
    args.steps = args.steps or runtime.default_steps
    args.sampler = args.sampler or runtime.default_sampler
    speech = () if args.skip_speech else ("sentences", "long_form", "records", "lines")
    try:
        for name, check in (("sentences", check_sentences), ("long_form", check_long_form), ("records", check_records), ("lines", check_lines),
                            ("singing", check_singing)):
            if name in args.checks and (name in speech or name == "singing") and (name != "lines" or runtime.engine.v5):
                check(native, runtime, report, failures, args)
    finally:
        native.close()
    report["failures"] = failures
    summary = dict(backend=report["backend"], bundle=args.bundle, failures=len(failures),
                   frontend={k: v for k, v in report.get("frontend", {}).items() if k != "mismatches"})
    if "sentences" in report:
        summary.update(sentences=report["sentences"]["count"], g2p_identical=report["sentences"]["g2p_identical"],
                       durations_identical=report["sentences"]["durations_identical"], worst=report["sentences"]["worst"])
    if "long_form" in report:
        summary.update(long_form={k: v for k, v in report["long_form"].items() if k != "chunks"})
    if "records" in report:
        summary.update(records={k: v for k, v in report["records"].items() if k != "errors"})
    if "v5_lines" in report:
        summary.update(v5_lines=report["v5_lines"])
    singing = report.get("singing", {})
    summary["singing"] = {k: (v if k != "phrases" else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in singing.items() if k != "native_info"}
    print(json.dumps(summary, indent=2))
    for failure in failures[:40]:
        print("FAIL", failure, file=sys.stderr)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, default=float))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
