"""v5_3 bundle tests on a fake bundle: the contract, the non-verbal marks in the phones, and what the graphs are given."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scyllasband.contract import BundleError, GRAPH_CONTRACT_V5_2, GRAPH_CONTRACT_V5_3, GRAPH_CONTRACTS, validate_bundle_layout
from scyllasband.engine import Engine
from scyllasband.events import SPAN_LONG, SPAN_MARK, frame_events, frames_to_durations, modifier_bits, span_mark_spans
from scyllasband.g2p import span_mark_word
from scyllasband.planner import plan_records, records_from_text
from scyllasband.singing import plan_song
from scyllasband.streaming import StreamOptions, synthesize_plan_stream
from test_runtime import _FakeGraphs
from test_v5 import PASSAGE, SCORE, V5_VOCAB, _calls
from test_v5_2 import _v5_2_bundle

# The fake bundle's vocabulary with the two marks appended, as a vocabulary that holds them does.
VOCAB = V5_VOCAB + [SPAN_MARK, SPAN_LONG]
PHONE_IDS = {p: i for i, p in enumerate(VOCAB)}
# "oh" is read by the G2P, "uh" and "ha ha" by the non-verbal table; "ohh" is the long spelling of "oh".
MARKS = dict(enabled=True, default="typed", marker=dict(token=SPAN_MARK, token_id=PHONE_IDS[SPAN_MARK], modifier_bit=32),
             long=dict(token=SPAN_LONG, token_id=PHONE_IDS[SPAN_LONG], modifier_bit=64), frames=0, languages=["en"],
             words=["oh", "ohh", "uh", "ha", "uhhuh"], long_words=["ohh"], styles=["spoken", "rap"])


def _bundle(root: Path, *, contract: str = GRAPH_CONTRACT_V5_3, marks: dict | None = MARKS, vocab=PHONE_IDS, **controls) -> Path:
    def mutate(manifest):
        manifest["controls"]["graph_input_contract"] = contract
        if marks is not None:
            manifest["controls"]["nonverbal_marks"] = json.loads(json.dumps(marks))
    bundle = _v5_2_bundle(root, mutate=mutate, **controls)
    (bundle / "assets/phone_vocab.json").write_text(json.dumps(dict(token_to_id=vocab)))
    return bundle


def _engine(frames_per_phone: float = 1.0, **options) -> Engine:
    tmp = tempfile.TemporaryDirectory()
    graphs = _FakeGraphs(frames_per_phone)
    engine = Engine(_bundle(Path(tmp.name), **options), session_factory=graphs.factory)
    engine._fake, engine._tmp = graphs, tmp
    return engine


def _stream(engine: Engine, text: str, **request):
    plan = plan_records(records_from_text(text, voice="scylla", language=None, **request), resolve_language=lambda voice, language: "en_us",
                        nonverbal_spellings=True)
    return [e for e in synthesize_plan_stream(engine, plan, StreamOptions(steps=1, seed=0)) if e.type == "audio_chunk"]


class ContractV53Test(unittest.TestCase):
    def _check(self, **options):
        with tempfile.TemporaryDirectory() as tmp:
            return validate_bundle_layout(_bundle(Path(tmp), **options))

    def test_the_fake_bundle_validates(self):
        self.assertIn(GRAPH_CONTRACT_V5_3, GRAPH_CONTRACTS)
        self.assertEqual(self._check()["graph_contract"], GRAPH_CONTRACT_V5_3)

    def test_the_marks_must_be_declared_and_whole(self):
        with self.assertRaisesRegex(BundleError, "must declare controls.nonverbal_marks"):
            self._check(marks=None)
        with self.assertRaisesRegex(BundleError, "not both in the phone vocabulary"):
            self._check(vocab={p: i for i, p in enumerate(V5_VOCAB)})
        with self.assertRaisesRegex(BundleError, "marker.token, long.token and words"):
            self._check(marks=dict(MARKS, words=[]))
        with self.assertRaisesRegex(BundleError, "long_words must be among its words"):
            self._check(marks=dict(MARKS, long_words=["ahh"]))

    def test_an_earlier_contract_may_declare_them_or_not(self):
        self.assertEqual(self._check(contract=GRAPH_CONTRACT_V5_2)["graph_contract"], GRAPH_CONTRACT_V5_2)
        self.assertEqual(self._check(contract=GRAPH_CONTRACT_V5_2, marks=None)["graph_contract"], GRAPH_CONTRACT_V5_2)


class MarkedPhonesTest(unittest.TestCase):
    def test_words_are_compared_on_their_letters(self):
        self.assertEqual([span_mark_word(t) for t in ("Oh", "UH-huh", '"ohh"', "o'h", "öh", "h2o", "...")], ["oh", "uhhuh", "ohh", "oh", "h", "ho", ""])

    def test_listed_words_get_their_marks(self):
        result = _engine().phonemize("ab oh, ohh. ha ha uh ab", language="en_us")
        self.assertEqual(result["phones"], [
            "<sil>", "a", "b", "<sil>", SPAN_MARK, "o", "h", "<pause_comma>", "<sil>", SPAN_MARK, SPAN_LONG, "ˈ", "o", "ʊ", "<end_stmt>", "<sil>",
            SPAN_MARK, "h", "ɑ", "<sil>", SPAN_MARK, "h", "ˈ", "ɑ", "<sil>", SPAN_MARK, "ˈ", "ʌ", "<sil>", "a", "b", "<sil>"])
        self.assertEqual(result["word_starts"], [4, 9, 16, 20, 25, 29])   # a marked word starts at its mark
        self.assertEqual(span_mark_spans(result["phones"]), [(5, 7, False), (11, 14, True), (17, 19, False), (21, 24, False), (26, 28, False)])

    def test_a_word_the_g2p_joins_or_drops_is_still_one_marked_group(self):
        engine = _engine()
        # "z" has no symbol in the fake G2P, so the prediction has fewer groups than the text has words.
        result = engine.phonemize("z ab oh uh ab", language="en_us")
        self.assertEqual(result["phones"], ["<sil>", "a", "b", "<sil>", SPAN_MARK, "o", "h", "<sil>", SPAN_MARK, "ˈ", "ʌ", "<sil>", "a", "b", "<sil>"])
        self.assertEqual(result["word_starts"], [4, 8, 12])

    def test_no_marks_without_the_key_in_other_languages_or_in_sung_lyrics(self):
        plain = _engine(contract=GRAPH_CONTRACT_V5_2, marks=None)
        marked = _engine(contract=GRAPH_CONTRACT_V5_2)
        text = "ab oh, ohh. ha ha uh ab"
        phones = plain.phonemize(text, language="en_us")
        self.assertFalse(any(p in (SPAN_MARK, SPAN_LONG) for p in phones["phones"]))
        with_marks = marked.phonemize(text, language="en_us")
        self.assertEqual([p for p in with_marks["phones"] if p not in (SPAN_MARK, SPAN_LONG)], phones["phones"])
        self.assertEqual(marked.phonemize(text, language="en_us", nonverbal=False)["phones"],
                         plain.phonemize(text, language="en_us", nonverbal=False)["phones"])
        for off in (dict(languages=["en-GB"]), dict(languages=["vi"]), dict(enabled=False), dict(default="none")):
            self.assertFalse(SPAN_MARK in _engine(marks=dict(MARKS, **off)).phonemize("ab oh", language="en_us")["phones"], off)
        for on in (dict(languages=["en_us"]), dict(languages=None), dict(languages=["vi", "EN"])):
            self.assertTrue(SPAN_MARK in _engine(marks=dict(MARKS, **on)).phonemize("ab oh", language="en_us")["phones"], on)
        sung = plan_song(dict(SCORE, text="oh bob wow", notes=[["oh", "C4", 2], ["bob", "D4", 2], ["wow", "G4", 2]]), _engine(), "scylla", "en_us")
        self.assertFalse(any(p in (SPAN_MARK, SPAN_LONG) for phrase in sung.phrases for p in phrase.sentence.phones))

    def test_the_marks_must_be_the_vocabularys_own(self):
        with self.assertRaisesRegex(ValueError, "both in its phone vocabulary"):
            _engine(contract=GRAPH_CONTRACT_V5_2, vocab={p: i for i, p in enumerate(V5_VOCAB)})
        with self.assertRaisesRegex(ValueError, "must be '<nv>' and '<nv_long>'"):
            _engine(contract=GRAPH_CONTRACT_V5_2, marks=dict(MARKS, marker=dict(token="<nonverbal>")))
        with self.assertRaisesRegex(ValueError, "states modifier bit 128"):
            _engine(marks=dict(MARKS, marker=dict(token=SPAN_MARK, modifier_bit=128)))


class MarkedEventsTest(unittest.TestCase):
    def test_marks_own_no_frames_and_have_their_own_bits(self):
        phones = ["<sil>", SPAN_MARK, SPAN_LONG, "o", "h", "<sil>"]
        self.assertEqual(frames_to_durations([3, 3, 3, 3, 0.2, 3], phones), [3, 0, 0, 3, 1, 3])
        bits = modifier_bits(PHONE_IDS)
        earlier = modifier_bits({p: i for i, p in enumerate(V5_VOCAB)})
        self.assertEqual({k: v for k, v in bits.items() if k not in (SPAN_MARK, SPAN_LONG)}, earlier)   # the other bits keep their places
        self.assertEqual((bits[SPAN_MARK], bits[SPAN_LONG]), (1 << len(earlier), 1 << (len(earlier) + 1)))

    def test_a_mark_reaches_the_frames_of_its_word(self):
        bits = modifier_bits(PHONE_IDS)
        mark, long = bits[SPAN_MARK], bits[SPAN_LONG]
        phones = ["<sil>", "a", "b", "<sil>", SPAN_MARK, SPAN_LONG, "ˈ", "o", "ʊ", "<end_stmt>", "<sil>", SPAN_MARK, "o", "h", "<sil>", "a", "<sil>"]
        durations = [1, 2, 2, 0, 0, 0, 0, 3, 2, 0, 2, 0, 1, 2, 1, 2, 1]
        events = frame_events(phones, durations, [4, 11, 15], [], PHONE_IDS, bits)
        modifier, boundary = events["expanded_modifier_event_ids"], events["expanded_boundary_event_ids"]
        self.assertEqual((modifier & (mark | long)).tolist(), [0] * 5 + [mark | long] * 5 + [0] * 2 + [mark] * 3 + [0] * 4)
        self.assertEqual((modifier[5:8] & bits["ˈ"]).tolist(), [bits["ˈ"]] * 3)   # the stress mark still reaches its vowel
        word = len(PHONE_IDS)
        # a marked word starts on its first phone after the marks, as an unmarked word does (here a stress mark: the vowel's first frame)
        self.assertEqual(boundary.tolist(), [0] * 5 + [word] + [0] * 4 + [PHONE_IDS["<end_stmt>"]] * 2 + [word] + [0] * 3 + [word] * 2 + [0])
        plain = frame_events([p for p in phones if p not in (SPAN_MARK, SPAN_LONG)], [d for p, d in zip(phones, durations) if p not in (SPAN_MARK, SPAN_LONG)],
                             [4, 9, 12], [], PHONE_IDS, bits)
        self.assertEqual(plain["expanded_boundary_event_ids"].tolist(), boundary.tolist())
        self.assertEqual(plain["expanded_modifier_event_ids"].tolist(), (modifier & ~(mark | long)).tolist())

    def test_marks_need_their_bits(self):
        with self.assertRaisesRegex(ValueError, "modifier bits do not include them"):
            frame_events(["<sil>", SPAN_MARK, "o", "<sil>"], [1, 0, 2, 1], [], [], PHONE_IDS, modifier_bits({p: i for i, p in enumerate(V5_VOCAB)}))


class SpeechV53Test(unittest.TestCase):
    def test_the_graphs_take_the_marks_as_phones_context_and_bits(self):
        engine = _engine(pause_marks=dict(token="<nonverbal>", default="none"))
        events = _stream(engine, "hello oh wow.")
        self.assertEqual(len(events), 1)
        mark = PHONE_IDS[SPAN_MARK]
        duration = _calls(engine, "duration_predictor")[0]
        ids = duration["span_phone_ids"][0][duration["span_mask"][0]].tolist()
        self.assertEqual(ids.count(mark), 1)
        at = ids.index(mark)
        self.assertEqual(ids[at + 1:at + 3], [PHONE_IDS["o"], PHONE_IDS["h"]])
        chunk = events[0].metadata
        phones, durations = chunk["phones"], chunk["durations"]
        self.assertEqual(durations[phones.index(SPAN_MARK)], 0)
        bit = engine.bits[SPAN_MARK]
        for call in _calls(engine, "vector_estimator") + _calls(engine, "pitch_estimator"):
            frames = int(call["latent_mask"].sum())
            marked = (call["expanded_modifier_event_ids"][0, :frames] & bit) > 0
            start = sum(durations[:phones.index(SPAN_MARK) + 1])
            self.assertEqual(np.flatnonzero(marked).tolist(), list(range(start, start + 2)))   # the frames of "o" and "h"
            self.assertNotIn(mark, call["expanded_phone_ids"][0, :frames].tolist())   # a mark owns no frames
        for call in _calls(engine, "vector_context_encoder") + _calls(engine, "pitch_context_encoder"):
            self.assertIn(mark, call["span_context_phone_ids"][0][call["span_context_mask"][0]].tolist())

    def test_a_bundle_without_the_key_is_spoken_as_before(self):
        plain = _engine(contract=GRAPH_CONTRACT_V5_2, marks=None)
        events = _stream(plain, "hello oh wow.")
        self.assertNotIn(SPAN_MARK, events[0].metadata["phones"])
        self.assertFalse(any((c["expanded_modifier_event_ids"] & (plain.bits[SPAN_MARK] | plain.bits[SPAN_LONG])).any() for c in _calls(plain, "vector_estimator")))

    def test_pace_reaches_the_duration_graph_from_four_spoken_phones(self):
        # No controls.delivery.duration_pace_default: the pace slot is present on a target of four or more spoken phones and
        # absent under that; the marks are not counted.
        engine = _engine(pause_marks=dict(token="<nonverbal>", default="none"), **PASSAGE)
        long_target = _stream(engine, "hello oh.", pace=1.0)[0].metadata
        self.assertGreaterEqual(sum(1 for p in long_target["phones"] if not p.startswith("<")), 4)
        call = _calls(engine, "duration_predictor")[-1]
        self.assertTrue(call["delivery_present"][0, 1])
        self.assertGreater(float(call["delivery_values"][0, 1]), 0.0)
        engine = _engine(pause_marks=dict(token="<nonverbal>", default="none"), **PASSAGE)
        _stream(engine, "ohh ab.", pace=1.0)   # o ʊ a b would be four, but ˈ and the two marks are not phones: "ˈ o ʊ" + "a b" = 4
        self.assertTrue(_calls(engine, "duration_predictor")[-1]["delivery_present"][0, 1])
        engine = _engine(pause_marks=dict(token="<nonverbal>", default="none"), **PASSAGE)
        _stream(engine, "oh a.", pace=1.0)    # three spoken phones and a mark
        self.assertFalse(_calls(engine, "duration_predictor")[-1]["delivery_present"].any())
        zero = _engine(pause_marks=dict(token="<nonverbal>", default="none"), **PASSAGE)
        _stream(zero, "hello oh.")
        call = _calls(zero, "duration_predictor")[-1]
        self.assertTrue(call["delivery_present"][0, 1])            # a pace left out is the voice's default, given as present
        self.assertEqual(float(call["delivery_values"][0, 1]), 0.0)

    def test_a_bundle_may_still_keep_the_pace_from_the_duration_graph(self):
        tmp = tempfile.TemporaryDirectory()
        bundle = _bundle(Path(tmp.name), pause_marks=dict(token="<nonverbal>", default="none"), **PASSAGE)
        manifest = json.loads((bundle / "manifest.json").read_text())
        manifest["controls"]["delivery"]["duration_pace_default"] = dict(mode="absent", scale=dict(per_unit=-0.079))
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        graphs = _FakeGraphs(1.0)
        engine = Engine(bundle, session_factory=graphs.factory)
        engine._fake = graphs
        _stream(engine, "hello oh.", pace=2.0)
        call = _calls(engine, "duration_predictor")[-1]
        self.assertFalse(call["delivery_present"][0, 1])
        self.assertEqual(float(call["delivery_values"][0, 1]), 0.0)
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
