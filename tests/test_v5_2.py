"""v5_2 bundle tests on a fake bundle: the contract, the decoder's pitch and noise inputs, the creak rule and singing."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from scyllasband.cli import build_parser
from scyllasband.contract import (BundleError, validate_bundle_layout, CONTOUR_INPUT, GRAPH_CONTRACT_V5_2, VECTOR_INPUTS_V5, VECTOR_INPUTS_V5_2, VOCODER_INPUTS,
                                  VOCODER_INPUTS_V5_2, validate_bundle_layout, vector_inputs)
from scyllasband.engine import (Engine, Sentence, creak_trim, edge_silence, speech_block_f0, statement_end_stretch, sung_block_f0,
                                sung_pitch_offset)
from scyllasband.planner import plan_records, records_from_text
from scyllasband.runtime import ScyllasBandRuntime, SynthesisRequest
from scyllasband.singing import (Note, Word, beat_shift, consonant_class, consonant_fit, mark_sounded_rests, note_syllables, plan_song, score_durations, sing,
                                 singing_styles, sung_rules)
from scyllasband.streaming import JoinBlend, StreamOptions, synthesize_plan_stream
from test_runtime import _FakeGraphs
from test_v5 import IDENTITY, PAD, SCORE, _calls, _v5_bundle, _v5_engine
from test_v5 import V5_PHONE_TO_ID as PHONE_IDS

HOP = 512
# Rap is row 9 on the duration and pitch graphs and row 2 on the flow graph; the sung row belongs to the flow alone.
DELIVERY_MODES = dict(enabled=True, input="delivery_mode_id", duration_input="style_id", ids=dict(spoken=0, rap=9),
                      flow_ids=dict(spoken=0, sung=1, rap=2), default="spoken",
                      aliases=dict(pop="sung", ballad="sung", rock="sung"), duration_styles_trained=["spoken", "rap"],
                      pitch_styles_trained=["spoken", "rap"], controls_absent=dict(styles=["rap"]),
                      singing=dict(modes=["sung"], decoder="pulse", guidance=1.0, guidance_enabled=False, guidance_steps="none",
                                   sampler="heun", steps=2, register_floor=None, timing=dict(syllable_per_note=True),
                                   phrase_room=dict(to_next_phrase=True, last_phrase_seconds=0.45),
                                   phrase_fade=dict(fade_seconds=0.03, silent_tail_seconds=0.01),
                                   gap_marks=dict(token="<nonverbal>", min_frames=15, after_first_word=True),
                                   diction=dict(substitute={"ɾ": "t"}),
                                   consonant_fit=dict(classes=dict(stop_first_chars=["b", "t"], fricative=["h"], liquid=["l", "w"]),
                                                      targets=dict(stop=[4, 3, 3], fricative=[5, 4, 4], liquid=[4, 4, 5]),
                                                      strip=["ˈ", "ˌ", "ː"], vowel_first_chars=["a", "o", "ə"]),
                                   beat_shift=dict(vowel_donor_margin_frames=3, silence_token="<sil>")))
DECODERS = dict(pulse=dict(component="vocoder", default=True, inputs=list(VOCODER_INPUTS_V5_2), samples_per_frame=HOP,
                           output_samples="latent_frames * 512",
                           f0=dict(speech=dict(reference_hz=100.0, scale=6.0, center=10.0),
                                   sung=dict(reference_hz=440.0, pitch_scale=24.0, midi_center=60.0))))
# The fake phones a, o, l and w count as vowels and sonorants; b and h do not.
CREAK_RULE = dict(default=True, target=0.1, min_median_st=7.0, sonorant_chars="aolw", styles=["spoken"])


def _v5_2_bundle(root: Path, *, creak: dict | None = CREAK_RULE, mutate=None, **controls) -> Path:
    """The fake v5 bundle under the v5_2 contract: the flow takes the contour, the vocoder graphs pitch and noise, one
    decoder, the two style rows and (unless ``creak`` is None) a creak rule."""
    def reshape(manifest):
        for name, spec in list(manifest["components"].items()):
            if name.startswith("vector_estimator"):
                spec["inputs"] = list(VECTOR_INPUTS_V5_2)
            elif name.startswith("vocoder_bigvgan"):
                del manifest["components"][name]
            elif name.startswith("vocoder"):
                spec["inputs"] = list(VOCODER_INPUTS_V5_2)
        for bucket in manifest["controls"]["target_buckets"]["buckets"]:
            bucket.pop("vocoder_bigvgan", None)
        manifest["controls"].update(decoders=json.loads(json.dumps(DECODERS)), delivery_modes=json.loads(json.dumps(DELIVERY_MODES)))
        if creak is not None:
            manifest["controls"]["creak_rule"] = dict(creak)
        manifest["controls"].update(json.loads(json.dumps(controls)))
        if mutate is not None:
            mutate(manifest)
    return _v5_bundle(root, contract=GRAPH_CONTRACT_V5_2, mutate=reshape)


def _engine(frames_per_phone: float = 1.0, **options) -> Engine:
    tmp = tempfile.TemporaryDirectory()
    graphs = _FakeGraphs(frames_per_phone)
    engine = Engine(_v5_2_bundle(Path(tmp.name), **options), session_factory=graphs.factory)
    engine._fake, engine._tmp = graphs, tmp
    return engine


def _stream(engine: Engine, text: str, **options):
    plan = plan_records(records_from_text(text, voice="scylla", language=None), resolve_language=lambda voice, language: "en_us",
                        nonverbal_spellings=True)
    options = StreamOptions(**{"steps": 1, "seed": 0, **options})
    return [e for e in synthesize_plan_stream(engine, plan, options) if e.type == "audio_chunk"]


def _sentence():
    return Sentence(phones=["<sil>", "a", "b", "l", "o", "<sil>"], word_starts=[])


DELIVERY = (np.zeros((1, 5), np.float32), np.zeros((1, 5), bool))
# Room for a few words per target: targets of 6 to 12 frames, a span of 64 phones.
WIDE = dict(chunking=dict(min_target_frames=6, max_target_frames=12, min_target_phones=0),
            span_conditioning=dict(context_max_phones=64, context_phones_each_side=8))


class ContractV52Test(unittest.TestCase):
    def test_the_fake_bundle_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = validate_bundle_layout(_v5_2_bundle(Path(tmp)))
        self.assertEqual((summary["graph_contract"], summary["singing"]), (GRAPH_CONTRACT_V5_2, True))
        self.assertEqual(vector_inputs(GRAPH_CONTRACT_V5_2), (*VECTOR_INPUTS_V5, CONTOUR_INPUT))
        self.assertEqual(VOCODER_INPUTS_V5_2, ("latents", "latent_mask", "f0", "noise"))

    def test_graphs_must_have_the_inputs_of_the_contract(self):
        def old_vocoder(manifest):
            manifest["components"]["vocoder_8"]["inputs"] = list(VOCODER_INPUTS)

        def old_flow(manifest):
            manifest["components"]["vector_estimator"]["inputs"] = list(VECTOR_INPUTS_V5)
        for mutate, component in ((old_vocoder, "vocoder_8"), (old_flow, "vector_estimator")):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(BundleError, f"{component}.*inputs"):
                validate_bundle_layout(_v5_2_bundle(Path(tmp), mutate=mutate))

    def test_the_decoder_must_be_declared_with_its_inputs(self):
        def undeclared(manifest):
            del manifest["controls"]["decoders"]

        def other_inputs(manifest):
            manifest["controls"]["decoders"]["pulse"]["inputs"] = list(VOCODER_INPUTS)
        for mutate, message in ((undeclared, "must declare the decoder"), (other_inputs, "must declare the inputs")):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(BundleError, message):
                validate_bundle_layout(_v5_2_bundle(Path(tmp), mutate=mutate))

    def test_a_creak_rule_is_optional_but_must_be_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            validate_bundle_layout(_v5_2_bundle(Path(tmp), creak=None))
        for broken in (dict(CREAK_RULE, target=1.5), dict(CREAK_RULE, default="yes"), {k: v for k, v in CREAK_RULE.items() if k != "sonorant_chars"}):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(BundleError, "creak_rule"):
                validate_bundle_layout(_v5_2_bundle(Path(tmp), creak=broken))


class BlockPitchTest(unittest.TestCase):
    def test_speech_blocks_read_the_curve_a_quarter_frame_either_side(self):
        hz = np.asarray([100.0, 200.0, 400.0], np.float32)
        blocks = speech_block_f0(hz)
        want = [100.0, 100.0 * 2 ** 0.25, 100.0 * 2 ** 0.75, 200.0 * 2 ** 0.25, 200.0 * 2 ** 0.75, 400.0]   # log Hz; the ends held
        np.testing.assert_allclose(blocks, want, rtol=1e-5)
        self.assertEqual((blocks.dtype, speech_block_f0(hz[:1]).tolist(), speech_block_f0(hz[:0]).size), (np.float32, [100.0, 100.0], 0))

    def test_sung_blocks_take_the_voiced_neighbour_and_bridge_the_gaps(self):
        # Frames: unvoiced, voiced 200, voiced 400, unvoiced, unvoiced, voiced 100.
        blocks = sung_block_f0(np.asarray([0.0, 200.0, 400.0, 0.0, 0.0, 100.0], np.float32))
        self.assertEqual(blocks.shape, (12,))
        # Up to the first voiced frame the nearer voiced value is taken or held; between two voiced frames, log Hz.
        np.testing.assert_allclose(blocks[:6], [200.0, 200.0, 200.0, 200.0 * 2 ** 0.25, 200.0 * 2 ** 0.75, 400.0], rtol=1e-5)
        # Blocks 6 to 9 have no voiced frame nearer: bridged in a straight line in Hz from block 5 (400) to block 10 (100).
        np.testing.assert_allclose(blocks[6:10], [340.0, 280.0, 220.0, 160.0], rtol=1e-5)
        np.testing.assert_allclose(blocks[10:], [100.0, 100.0], rtol=1e-5)
        # Ends are held, and a curve with nothing voiced stays zero.
        np.testing.assert_allclose(sung_block_f0(np.asarray([0.0, 300.0, 0.0], np.float32)), [300.0] * 6, rtol=1e-6)
        np.testing.assert_allclose(sung_block_f0(np.asarray([200.0, 400.0], np.float32)), [200.0, 200.0 * 2 ** 0.25, 200.0 * 2 ** 0.75, 400.0], rtol=1e-5)
        # A curve voiced from its first frame: the first block holds that frame (220 Hz), the last block the last one.
        held = sung_block_f0(np.asarray([220.0, 247.0, 262.0], np.float32))
        self.assertAlmostEqual(float(held[0]), 220.0, places=3)
        np.testing.assert_allclose(held[1:], [226.47, 239.95, 250.66, 258.17, 262.0], rtol=1e-4)
        self.assertFalse(sung_block_f0(np.zeros(4, np.float32)).any())

    def test_the_engine_gives_pitch_per_latent_frame(self):
        engine = _engine()
        contour = np.asarray([[0.0, 1.0, 2.25], [-1.0, 1.0, 1.0]], np.float32)   # 10, 16 and 23.5 semitones over 100 Hz; the first unvoiced
        hz = engine.speech_pitch(contour, "scylla", shift=2.0)
        # Shifted, then held inside the voice's edges (5 to 25); the voicing channel is not used.
        np.testing.assert_allclose(hz[:2], [100.0 * 2 ** (12.0 / 12), 100.0 * 2 ** (18.0 / 12)], rtol=1e-5)
        self.assertTrue(100.0 * 2 ** (23.0 / 12) < hz[2] < 100.0 * 2 ** (25.0 / 12))
        np.testing.assert_allclose(100.0 * 2.0 ** ((engine.melody(contour, "scylla", 2.0)[1:, 0] * 24.0 + 16.65) / 12), hz[1:], rtol=1e-5)
        melody = np.asarray([[0.0, 0.5, 1.0], [9.0 / 24, 0.5, 1.0], [0.25, 0.0, 0.0]], np.float32)   # C4, A4, a rest
        np.testing.assert_allclose(engine.sung_pitch(melody), [261.6256, 440.0, 0.0], rtol=1e-5)


class CreakRuleTest(unittest.TestCase):
    RULE = dict(target=0.25, min_median_st=7.0, sonorant_chars="aolw", scale=6.0, center=10.0)

    def test_unvoiced_stretches_keep_their_last_part(self):
        phones, durations = ["<sil>", "a", "b", "o"], [2, 8, 2, 8]
        voicing = np.asarray([-1, -1] + [1, -1, -1, -1, -1, 1, 1, 1] + [-1, -1] + [1, 1, -1, -1, -1, -1, 1, 1], np.float32)
        contour = np.stack([np.linspace(0.0, 1.0, 20, dtype=np.float32), voicing])
        out, record = creak_trim(contour, phones, durations, **self.RULE)
        # 8 of the 16 vowel frames are flagged (share 0.5): each stretch of 4 keeps its last 2 (target / share = half).
        want = voicing.copy()
        want[[3, 4, 14, 15]] = 1.0
        np.testing.assert_array_equal(out[1], want)
        np.testing.assert_array_equal(out[0], contour[0])                          # pitch untouched
        np.testing.assert_array_equal(out[1][[0, 1, 10, 11]], [-1, -1, -1, -1])     # the silence and the consonant too
        self.assertEqual(record, dict(applied=True, share=0.5, after=0.25, median_st=record["median_st"]))
        self.assertIsNot(out, contour)
        np.testing.assert_array_equal(contour[1], voicing)

    def test_fractions_carry_to_the_next_stretch(self):
        phones, durations = ["a"], [12]
        voicing = np.asarray([1, -1, -1, -1, 1, -1, -1, -1, 1, 1, 1, 1], np.float32)   # two stretches of 3; share 0.5
        contour = np.stack([np.full(12, 0.5, np.float32), voicing])
        out, record = creak_trim(contour, phones, durations, **dict(self.RULE, target=0.25))
        # Each stretch may keep 1.5 frames: the first keeps 1 and carries 0.5, the second keeps 2.
        self.assertEqual((out[1] <= 0).tolist(), [False, False, False, True, False, False, True, True, False, False, False, False])
        self.assertEqual(record["after"], 0.25)
        # The frames flagged voiced take the mean voicing value of the voiced frames.
        self.assertEqual(float(out[1][1]), 1.0)

    def test_low_voices_and_small_shares_are_left_alone(self):
        phones, durations = ["a"], [10]
        voicing = np.asarray([1, 1, -1, -1, -1, -1, 1, 1, 1, 1], np.float32)
        low = np.stack([np.full(10, -1.0, np.float32), voicing])                   # 4 semitones over 100 Hz: under the floor
        out, record = creak_trim(low, phones, durations, **self.RULE)
        self.assertIs(out, low)
        self.assertEqual((record["applied"], record["share"], record["median_st"]), (False, 0.4, 4.0))
        high = np.stack([np.full(10, 0.5, np.float32), voicing])
        self.assertIs(creak_trim(high, phones, durations, **dict(self.RULE, target=0.4))[0], high)   # the share is not above the target
        self.assertTrue(creak_trim(high, phones, durations, **dict(self.RULE, target=0.3))[1]["applied"])
        # No vowel or sonorant frames, or none of them voiced: nothing to measure.
        self.assertEqual(creak_trim(high, ["b"], durations, **self.RULE)[1]["share"], None)
        self.assertEqual(creak_trim(high, ["<a>"], durations, **self.RULE)[1]["share"], None)
        with self.assertRaisesRegex(ValueError, "durations"):
            creak_trim(high, phones, [9], **self.RULE)

    def test_the_last_stretch_before_a_statement_end_may_be_left_as_sampled(self):
        # Two sentences of two words each: "ab la." and "ol bal!"; the last stretches are the a of "la" with its l, and "al".
        phones = ["<sil>", "a", "b", "<sil>", "l", "ˈ", "a", "<x>", "<end_stmt>", "<sil>", "o", "l", "<sil>", "b", "a", "l", "b", "<end_exclaim>"]
        durations = [2, 4, 1, 0, 2, 0, 4, 0, 0, 2, 4, 2, 1, 1, 4, 2, 1, 0]
        sonorant = [False, True, False, False, True, False, True, False, False, False, True, True, False, False, True, True, False, False]
        ends = ("<end_stmt>", "<end_exclaim>")
        held = statement_end_stretch(phones, durations, sonorant, ends)
        self.assertEqual([p for p, h in zip(phones, held) if h], ["l", "a", "a", "l"])
        self.assertEqual([i for i, h in enumerate(held) if h], [4, 6, 14, 15])
        self.assertEqual(statement_end_stretch(phones, durations, sonorant, ("<end_exclaim>",)), [i in (14, 15) for i in range(len(phones))])
        # A last word with no vowel or sonorant holds nothing, and neither does a vowel or sonorant of no frames.
        self.assertFalse(any(statement_end_stretch(["a", "<sil>", "b", "<end_stmt>"], [3, 0, 2, 0], [True, False, False, False], ends)))
        self.assertEqual(statement_end_stretch(["a", "b", "l", "a", "b", "<end_stmt>"], [3, 2, 2, 0, 1, 0], [True, False, True, True, False, False], ends),
                         [False, False, True, False, False, False])
        total = sum(durations)
        voicing = np.ones(total, np.float32)
        voicing[[2, 3, 4]] = -1      # the first a: frames 2 to 5
        voicing[[7, 9, 10, 11]] = -1  # l (7, 8) and a (9 to 12) of "la"
        voicing[[16, 17, 18, 19]] = -1   # o (15 to 18) and l (19, 20)
        voicing[[24, 25, 27]] = -1   # a (23 to 26) and l (27, 28) of "bal"
        contour = np.stack([np.full(total, 0.5, np.float32), voicing])
        rule = dict(self.RULE, target=0.2)
        plain, record = creak_trim(contour, phones, durations, **rule)
        self.assertEqual((record["share"], record["applied"]), (round(14 / 22, 3), True))
        self.assertNotIn("skipped", record)
        self.assertTrue((plain[1][[9, 10, 24]] > 0).all())                # frames of both last stretches are flagged voiced
        out, record = creak_trim(contour, phones, durations, statement_ends=ends, **rule)
        # 12 of the 22 vowel and sonorant frames are left out; of the 10 others 7 are flagged (share 0.7), and each stretch
        # keeps 2 / 7 of its length: the first keeps none and carries 6 / 7, the second keeps 2.
        self.assertEqual(record, dict(applied=True, share=0.7, after=0.2, median_st=13.0, skipped=12))
        want = voicing.copy()
        want[[2, 3, 4, 16, 17]] = 1.0
        np.testing.assert_array_equal(out[1], want)
        np.testing.assert_array_equal(out[0], contour[0])
        # Only the first sentence's end named: the second sentence is treated whole.
        first, record = creak_trim(contour, phones, durations, statement_ends=("<end_stmt>",), **rule)
        self.assertEqual(record["skipped"], 6)
        np.testing.assert_array_equal(first[1][5:13], voicing[5:13])
        self.assertTrue((first[1][[24]] > 0).all())
        # A target that is one such stretch has nothing left to measure.
        alone = np.stack([np.full(6, 0.5, np.float32), np.asarray([1, -1, -1, -1, -1, 1], np.float32)])
        out, record = creak_trim(alone, ["l", "a", "<end_stmt>"], [2, 4, 0], statement_ends=ends, **rule)
        self.assertIs(out, alone)
        self.assertEqual(record, dict(applied=False, share=None, after=None, median_st=None, skipped=6))

    def test_the_rule_may_be_decided_in_place_of_the_median_test(self):
        phones, durations = ["a"], [10]
        voicing = np.asarray([1, 1, -1, -1, -1, -1, 1, 1, 1, 1], np.float32)
        low = np.stack([np.full(10, -1.0, np.float32), voicing])     # under the floor
        high = np.stack([np.full(10, 0.5, np.float32), voicing])
        self.assertFalse(creak_trim(low, phones, durations, **self.RULE)[1]["applied"])
        out, record = creak_trim(low, phones, durations, applies=True, **self.RULE)
        self.assertEqual((record["applied"], record["share"], record["after"], record["median_st"]), (True, 0.4, 0.2, 4.0))
        self.assertTrue(creak_trim(high, phones, durations, **self.RULE)[1]["applied"])
        out, record = creak_trim(high, phones, durations, applies=False, **self.RULE)
        self.assertIs(out, high)
        self.assertEqual((record["applied"], record["share"], record["after"]), (False, 0.4, 0.4))
        # The share still has to be above the target.
        self.assertFalse(creak_trim(low, phones, durations, applies=True, **dict(self.RULE, target=0.4))[1]["applied"])


class SpeechV52Test(unittest.TestCase):
    def test_the_flow_takes_a_zero_contour_and_the_decoder_pitch_and_noise(self):
        engine = _engine()
        events = _stream(engine, "hello wow.")
        frames = events[0].metadata["latent_frames"]
        self.assertEqual(events[0].audio.shape, (frames * HOP,))
        for call in _calls(engine, "vector_estimator"):
            self.assertEqual(call[CONTOUR_INPUT].shape, (1, call["noise"].shape[-1], 3))
            self.assertFalse(call[CONTOUR_INPUT].any())
        decoded = _calls(engine, "vocoder")
        self.assertEqual(len(decoded), 1)
        call = decoded[0]
        bucket = call["latents"].shape[-1]
        self.assertEqual({k for k in call if k != "name"}, set(VOCODER_INPUTS_V5_2))
        self.assertEqual((call["latents"].shape, call["f0"].shape, call["noise"].shape), ((1, 24, bucket), (1, 2 * bucket), (1, bucket * HOP)))
        self.assertEqual((call["f0"].dtype, call["noise"].dtype, int(call["latent_mask"].sum())), (np.float32, np.float32, frames))
        self.assertTrue(np.isfinite(call["f0"]).all() and (call["f0"] > 0).all())
        self.assertTrue((call["f0"][0, 2 * frames:] == call["f0"][0, 2 * frames - 1]).all())   # the last block's pitch is held
        self.assertTrue(call["noise"][0, :frames * HOP].std() > 0.5 and not call["noise"][0, frames * HOP:].any())

    def test_a_seed_reproduces_the_audio(self):
        first, again, other = (_stream(_engine(), "hello wow.", seed=seed)[0].audio for seed in (3, 3, 4))
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.array_equal(first, other))

    def test_left_context_brings_its_own_pitch(self):
        engine = _engine()
        latents, left = np.full((24, 3), 0.5, np.float32), np.full((24, 6), 0.25, np.float32)
        pitch, left_pitch = np.asarray([200.0, 200.0, 200.0], np.float32), np.full(6, 100.0, np.float32)
        audio = engine.decode(latents, voice="scylla", language="en_us", left=left, pitch=pitch, left_pitch=left_pitch,
                              rng=np.random.default_rng(0))
        call = _calls(engine, "vocoder")[-1]
        self.assertEqual((audio.shape, int(call["latent_mask"].sum())), ((3 * HOP,), 4 + 3))   # decoding.context_frames is 4
        # Blocks: the four context frames at 100 Hz, then the target, whose first block starts from the context's last frame.
        np.testing.assert_allclose(call["f0"][0, :14], [100.0] * 7 + [100.0 * 2 ** 0.25, 100.0 * 2 ** 0.75] + [200.0] * 5, rtol=1e-5)
        np.testing.assert_allclose(audio[:256], 100.0 * 2 ** 0.75 / 1000 + call["noise"][0, 4 * HOP:4 * HOP + 256] / 100, rtol=1e-5)
        with self.assertRaisesRegex(ValueError, "needs the pitch"):
            engine.decode(latents, voice="scylla", language="en_us")
        with self.assertRaisesRegex(ValueError, "left context"):
            engine.decode(latents, voice="scylla", language="en_us", left=left, pitch=pitch)

    def test_a_chain_decodes_each_target_after_the_pitch_before_it(self):
        engine = _engine(**WIDE)
        events = _stream(engine, "wow wow. bob wow.", creak_rule=False)
        self.assertEqual(len(events), 2)
        first, second = _calls(engine, "vocoder")
        context = int(second["latent_mask"].sum()) - events[1].metadata["latent_frames"]
        self.assertEqual(context, 4)
        frames = events[0].metadata["latent_frames"]
        # The context blocks of the second decode are the last blocks of the first target's own curve.
        np.testing.assert_allclose(second["f0"][0, 1:2 * context - 1], first["f0"][0, 2 * (frames - context) + 1:2 * frames - 1], rtol=1e-6)

    def test_targets_are_joined_through_the_next_decodes_render(self):
        engine = _engine(**WIDE)
        events = _stream(engine, "wow wow. bob wow.", creak_rule=False)
        first, second = _calls(engine, "vocoder")
        render = lambda call: (np.repeat(call["f0"][0], 256) / 1000 + call["noise"][0] / 100).astype(np.float32)  # noqa: E731 (the fake)
        hold, fade = 960, 480   # JOIN_HOLD_MS and JOIN_FADE_MS at 24 kHz
        own = render(first)[:int(first["latent_mask"].sum()) * HOP]   # the first target, decoded without left context
        start = (int(second["latent_mask"].sum()) - events[1].metadata["latent_frames"]) * HOP   # the second target in its decode
        again, tail = render(second)[start - hold:start], render(second)[start:int(second["latent_mask"].sum()) * HOP]
        self.assertEqual([e.metadata["join"] for e in events], [dict(lead_samples=0, held_samples=hold), dict(lead_samples=hold, held_samples=0)])
        np.testing.assert_allclose(events[0].audio, own[:-hold], rtol=1e-6)
        # The first target's held samples cross into the second decode's render of them, which then plays on.
        angle = np.linspace(0.0, np.pi / 2, fade)
        np.testing.assert_allclose(events[1].audio[:fade], own[-hold:-hold + fade] * np.cos(angle) + again[:fade] * np.sin(angle), rtol=1e-5)
        np.testing.assert_allclose(events[1].audio[fade:hold], again[fade:], rtol=1e-6)
        np.testing.assert_allclose(events[1].audio[hold:-fade], tail[:-fade], rtol=1e-6)
        ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
        np.testing.assert_allclose(events[1].audio[-fade:], tail[-fade:] * ramp, rtol=1e-5, atol=1e-7)   # the passage's end fades out
        self.assertEqual(sum(e.audio.size for e in events), sum(e.metadata["latent_frames"] for e in events) * HOP)
        self.assertIsNone(JoinBlend.for_engine(_v5_engine()))   # a decoder that takes no pitch is not blended

    def test_a_windowed_decoder_runs_one_bucket_and_carries_the_phase(self):
        rng = np.random.default_rng(3)
        latents, left = rng.standard_normal((24, 12)).astype(np.float32), rng.standard_normal((24, 2)).astype(np.float32)
        pitch, left_pitch = (120 * 2 ** rng.uniform(0, 1.5, (2, 12))).astype(np.float32)[0], (120 * 2 ** rng.uniform(0, 1.5, 2)).astype(np.float32)
        args = dict(voice="scylla", language="en_us", left=left, pitch=pitch, left_pitch=left_pitch, lead=300)
        whole = _engine()
        lead, audio = whole.decode_with_lead(latents, rng=np.random.default_rng(5), **args)
        with mock.patch.dict(os.environ, {"SCYLLASBAND_DECODER_WINDOW": "pulse=8:2"}):
            windowed = _engine()
        self.assertEqual(windowed.decoder_windows, {"pulse": (8, 2)})
        window_lead, window_audio = windowed.decode_with_lead(latents, rng=np.random.default_rng(5), **args)
        calls = _calls(windowed, "vocoder")
        self.assertTrue(len(calls) > 1 and all(c["latents"].shape[-1] == 8 for c in calls))   # one bucket graph, any length
        np.testing.assert_array_equal(window_audio, audio)     # the fake decoder is sample-local: the same samples, cut and joined
        np.testing.assert_array_equal(window_lead, lead)
        # The harmonic phase each window's graph accumulates (its first block from carried_phase_block) is the whole
        # sequence's from the window's third block on.
        step = HOP / 4 / 24000

        def phase(blocks):   # the pulse decoder's start phase per block, in cycles
            edged = np.concatenate([blocks[:1], blocks, blocks[-1:]]).astype(np.float64)
            increments = (edged[:-1] + edged[1:]) * step
            increments -= np.floor(increments)
            s = np.cumsum(increments) - increments - blocks[0] * step
            return s - np.floor(s)
        sequence = _calls(whole, "vocoder")[-1]["f0"][0, :2 * 14]
        carried = 0
        for call in calls:
            valid = int(call["latent_mask"].sum())
            blocks = call["f0"][0, :2 * valid]
            first = next(b for b in range(0, 2 * 14 - 2 * valid + 1, 2) if np.array_equal(blocks[1:], sequence[b + 1:b + 2 * valid]))
            if first:
                gap = phase(blocks)[2:2 * valid] - phase(sequence)[first + 2:first + 2 * valid]   # (the last boundary is the window's edge)
                self.assertTrue(np.all(np.abs(gap - np.round(gap)) < 1e-6))
                carried += 1
        self.assertGreater(carried, 0)

    def test_a_windowed_decoder_may_be_named_at_its_window_bucket_only(self):
        def window_only(manifest, window=True):
            if window:
                manifest["controls"]["decoders"]["pulse"]["window"] = dict(frames=8, context=2)
            for bucket in manifest["controls"]["target_buckets"]["buckets"]:
                if bucket["latent_frames"] != 8:
                    manifest["components"].pop(bucket.pop("vocoder"))
        engine = _engine(mutate=window_only)
        validate_bundle_layout(engine.bundle_dir)
        self.assertEqual((engine.decoder_windows, engine.decoder_graphs["pulse"]), ({"pulse": (8, 2)}, {8: "vocoder_8"}))
        audio = engine.decode(np.zeros((24, 14), np.float32), voice="scylla", language="en_us", pitch=np.full(14, 150.0, np.float32),
                              rng=np.random.default_rng(0))
        self.assertEqual(audio.shape, (14 * HOP,))
        self.assertTrue(all(c["name"] == "vocoder_8" for c in _calls(engine, "vocoder")))
        plain = _engine(mutate=lambda manifest: window_only(manifest, window=False))   # kept: the engine owns its bundle folder
        with self.assertRaisesRegex(BundleError, "vocoder"):   # without the window every bucket names its decoder
            validate_bundle_layout(plain.bundle_dir)

    def test_a_join_without_the_render_fades_out(self):
        blend = JoinBlend(4, 2)
        out, carried = blend.push(np.zeros(0, np.float32), np.arange(1, 7, dtype=np.float32))
        self.assertEqual((out.tolist(), carried, blend.lead), ([1.0, 2.0], 0, 4))
        out, carried = blend.push(np.ones(2, np.float32), np.full(3, 9.0, np.float32))   # a render of fewer samples than were held
        self.assertEqual((out.tolist(), carried, blend.lead), ([3.0, 4.0, 5.0, 0.0], 4, 3))
        self.assertEqual((blend.finish().tolist(), blend.lead), ([9.0, 9.0, 0.0], 0))

    def test_the_creak_rule_is_on_by_default_and_can_be_turned_off(self):
        text = "wow wow wow."
        on, off = _engine(**WIDE), _engine(**WIDE)
        with_rule = _stream(on, text, seed=1)[0]
        without = _stream(off, text, seed=1, creak_rule=False)[0]
        record = with_rule.metadata["creak_rule"]
        self.assertTrue(record["applied"] and record["after"] < record["share"])
        self.assertNotIn("creak_rule", without.metadata)
        voiced_on, voiced_off = (_calls(e, "vector_estimator")[0]["expanded_melody"][0, :, 2] for e in (on, off))
        self.assertTrue((voiced_on >= voiced_off).all() and voiced_on.sum() > voiced_off.sum())   # it only ever flags frames voiced
        # The decoder's pitch does not depend on the voicing flags.
        np.testing.assert_array_equal(_calls(on, "vocoder")[0]["f0"], _calls(off, "vocoder")[0]["f0"])
        # A bundle that turns the rule off by default applies it on request; one without the rule ignores the request.
        asked = _engine(creak=dict(CREAK_RULE, default=False), **WIDE)
        self.assertNotIn("creak_rule", _stream(asked, text, seed=1)[0].metadata)
        self.assertTrue(_stream(asked, text, seed=1, creak_rule=True)[0].metadata["creak_rule"]["applied"])
        self.assertNotIn("creak_rule", _stream(_engine(creak=None, **WIDE), text, seed=1, creak_rule=True)[0].metadata)

    def test_a_bundle_may_name_the_voices_of_the_rule_and_spare_statement_ends(self):
        text = "wow wow wow."
        plain = _stream(_engine(**WIDE), text, seed=1)[0].metadata["creak_rule"]
        self.assertTrue(plain["applied"] and "skipped" not in plain)
        # The fake voice sits above the rule's floor; a list without it turns the rule off, and a list with it turns it on
        # under a floor the voice does not reach.
        record = lambda **rule: _stream(_engine(creak=dict(CREAK_RULE, **rule), **WIDE), text, seed=1)[0].metadata["creak_rule"]  # noqa: E731
        named = lambda voices, **rule: record(applies=dict(by="voice", voices=voices), **rule)  # noqa: E731
        self.assertEqual(named(["scylla"]), plain)
        self.assertEqual(named(["ink"]), dict(plain, applied=False, after=plain["share"]))
        self.assertFalse(record(min_median_st=99.0)["applied"])
        self.assertTrue(named(["scylla"], min_median_st=99.0)["applied"])
        self.assertEqual(record(applies=dict(by="other", voices=[])), plain)      # another kind of entry is not read
        # The last "wow" before a full stop is left as sampled: the flow sees its flags as the pitch graph gave them.
        text = "wow wow. bob wow."
        ends = dict(skip="last_stretch", ends=["<end_stmt>", "<end_exclaim>"])
        spared, whole, off = _engine(creak=dict(CREAK_RULE, statement_end=ends), **WIDE), _engine(**WIDE), _engine(**WIDE)
        event = _stream(spared, text, seed=1)[1]
        plain = _stream(whole, text, seed=1)[1].metadata["creak_rule"]
        _stream(off, text, seed=1, creak_rule=False)
        phones, durations = event.metadata["phones"], event.metadata["durations"]
        self.assertEqual(phones[-5:], ["w", "o", "w", "<end_stmt>", "<sil>"])
        last = list(range(sum(durations[:-5]), sum(durations[:-2])))
        self.assertEqual(event.metadata["creak_rule"]["skipped"], len(last))
        voiced, treated, sampled = (_calls(e, "vector_estimator")[1]["expanded_melody"][0, :, 2] for e in (spared, whole, off))
        np.testing.assert_array_equal(voiced[last], sampled[last])
        self.assertTrue((voiced >= sampled).all() and (treated >= voiced).all())
        other = _engine(creak=dict(CREAK_RULE, statement_end=dict(skip="last_stretch", ends=["<end_question>"])), **WIDE)
        self.assertEqual(_stream(other, text, seed=1)[1].metadata["creak_rule"], dict(plain, skipped=0))
        unread = _engine(creak=dict(CREAK_RULE, statement_end=dict(skip="other", ends=["<end_stmt>"])), **WIDE)
        self.assertEqual(_stream(unread, text, seed=1)[1].metadata["creak_rule"], plain)

    def test_requests_and_the_command_line_carry_the_switch(self):
        engine = _engine(**WIDE)
        runtime = ScyllasBandRuntime(engine, bundle_dir=engine.bundle_dir, backend="onnx")
        self.assertEqual(runtime.runtime_status()["creak_rule"], True)
        self.assertIsNone(runtime.stream_options().creak_rule)
        self.assertIs(runtime.stream_options(creak_rule=False).creak_rule, False)
        text = "wow wow wow."
        default = runtime.synthesize(SynthesisRequest(text=text, voice_id="scylla", seed=1, steps=1))
        off = runtime.synthesize(SynthesisRequest(text=text, voice_id="scylla", seed=1, steps=1, creak_rule=False))
        self.assertIn("creak_rule", default.metadata["chunks"][0])
        self.assertNotIn("creak_rule", off.metadata["chunks"][0])
        parser = build_parser()
        self.assertIs(parser.parse_args(["speak", "hi", "--no-creak-rule"]).creak_rule, False)
        self.assertIsNone(parser.parse_args(["speak", "hi"]).creak_rule)

    def test_steps_and_samplers_come_from_the_manifest(self):
        def pitch_settings(manifest):
            manifest["controls"]["pitch"].update(steps=dict(default=5), sampler=dict(default="heun"))
        engine = _engine(steps=dict(default=3), sampler=dict(default="euler"), mutate=pitch_settings)
        runtime = ScyllasBandRuntime(engine, bundle_dir=engine.bundle_dir, backend="onnx")
        self.assertEqual((runtime.default_steps, runtime.default_sampler, engine.pitch_steps, engine.pitch_sampler), (3, "euler", 5, "heun"))
        result = runtime.synthesize(SynthesisRequest(text="hello wow.", voice_id="scylla", seed=0))
        self.assertEqual(len(_calls(engine, "vector_estimator")), 3)      # Euler: one call per step
        self.assertEqual(len(_calls(engine, "pitch_estimator")), 10)      # Heun: two
        self.assertEqual([result.metadata["chunks"][0][k] for k in ("steps", "sampler", "pitch_steps", "pitch_sampler")], [3, "euler", 5, "heun"])

    def test_rap_takes_its_own_row_on_each_graph(self):
        engine = _engine(**WIDE)
        self.assertEqual(engine.speech_styles, ("spoken", "rap"))
        self.assertEqual((engine.speech_style("rap"), engine.flow_rows), ((9, False), {0: 0, 9: 2}))
        with self.assertRaisesRegex(ValueError, "sung style"):
            engine.speech_style("sung")
        event = _stream(engine, "wow wow wow.", seed=1, style="rap")[0]
        self.assertEqual([c["style_id"].tolist() for c in _calls(engine, "duration_predictor")][-1], [9])
        self.assertEqual({c["delivery_mode_id"].tolist()[0] for c in _calls(engine, "pitch_estimator")}, {9})
        flows = _calls(engine, "vector_estimator")
        self.assertEqual({c["delivery_mode_id"].tolist()[0] for c in flows}, {2})
        self.assertFalse(any(c["delivery_present"].any() or c[CONTOUR_INPUT].any() for c in flows))
        self.assertEqual((event.metadata["delivery_mode"], event.metadata["flow_delivery_mode"]), (9, 2))
        self.assertNotIn("creak_rule", event.metadata)                      # the rule is for the spoken style
        join = event.metadata["join"]   # the chunk's audio: the previous target's held samples, then its own but the held ones
        self.assertEqual(event.audio.shape, (event.metadata["latent_frames"] * HOP + join["lead_samples"] - join["held_samples"],))
        self.assertNotIn("flow_delivery_mode", _stream(engine, "wow wow wow.", seed=1)[0].metadata)
        plan = plan_records(records_from_text("wow wow wow.", voice="scylla", language=None, intensity=1.0),
                            resolve_language=lambda voice, language: "en_us")
        runtime = ScyllasBandRuntime(engine, bundle_dir=engine.bundle_dir, backend="onnx")
        with self.assertRaisesRegex(ValueError, "without intensity and pace"):
            runtime._styled(plan, runtime.stream_options(style="rap"))

    def test_edge_silence_fades_the_ends_of_a_rap_request(self):
        audio = np.ones(10 * HOP, np.float32)
        phones, durations = ["<sil>", "ˈ", "a", "b", "<end_stmt>", "<sil>"], [3, 0, 2, 2, 0, 3]
        out, lead, tail = edge_silence(audio, phones, durations, lead=True, tail=True, ramp=480)
        self.assertEqual((lead, tail), (3 * HOP, 3 * HOP))
        self.assertFalse(out[:3 * HOP - 480].any() or out[7 * HOP + 480:].any())
        np.testing.assert_allclose(out[3 * HOP - 480:3 * HOP], np.linspace(0.0, 1.0, 480, dtype=np.float32))
        np.testing.assert_allclose(out[7 * HOP:7 * HOP + 480], np.linspace(1.0, 0.0, 480, dtype=np.float32))
        self.assertTrue((out[3 * HOP:7 * HOP] == 1.0).all() and (audio == 1.0).all())
        self.assertEqual(edge_silence(audio, phones, durations, lead=False, tail=True, ramp=480)[1:], (0, 3 * HOP))
        self.assertIs(edge_silence(audio, phones, durations, lead=True, tail=True, ramp=4 * HOP)[0], audio)   # no longer than the ramp
        rule = dict(default=True, styles=["rap"], ramp_samples=100)
        texts = "wow wow. bob wow."
        engine = _engine(edge_silence=rule, **WIDE)
        rap = _stream(engine, texts, seed=1, style="rap")
        self.assertEqual(len(rap), 2)
        self.assertEqual([e.metadata.get("edge_silence") for e in rap], [dict(lead_samples=HOP, tail_samples=0), dict(lead_samples=0, tail_samples=HOP)])
        self.assertFalse(rap[0].audio[:HOP - 100].any() or rap[1].audio[-(HOP - 100):].any())
        self.assertTrue(rap[0].audio[-HOP:].all() and rap[1].audio[:HOP].all())     # never between targets
        plain = _stream(_engine(edge_silence=rule, **WIDE), texts, seed=1, style="rap", edge_silence=False)
        self.assertTrue(plain[0].audio[:HOP - 100].all() and "edge_silence" not in plain[0].metadata)
        np.testing.assert_array_equal(plain[0].audio[HOP:], rap[0].audio[HOP:])
        self.assertNotIn("edge_silence", _stream(_engine(edge_silence=rule, **WIDE), texts, seed=1)[0].metadata)   # spoken: untouched
        self.assertNotIn("edge_silence", _stream(_engine(**WIDE), texts, seed=1, style="rap", edge_silence=True)[0].metadata)
        off = _engine(edge_silence=dict(rule, default=False), **WIDE)
        self.assertNotIn("edge_silence", _stream(off, texts, seed=1, style="rap")[0].metadata)
        self.assertIn("edge_silence", _stream(off, texts, seed=1, style="rap", edge_silence=True)[0].metadata)
        self.assertIs(build_parser().parse_args(["speak", "hi", "--no-edge-silence"]).edge_silence, False)

    def test_a_flow_table_must_cover_the_speech_styles(self):
        def no_rap_row(manifest):
            del manifest["controls"]["delivery_modes"]["flow_ids"]["rap"]

        def no_table(manifest):
            del manifest["controls"]["delivery_modes"]["flow_ids"]
        with self.assertRaisesRegex(ValueError, "no flow row"):
            _engine(mutate=no_rap_row)
        same = _engine(mutate=no_table, **WIDE)                             # without the table every graph takes the row of ids
        _stream(same, "wow wow wow.", seed=1, style="rap")
        self.assertEqual({c["delivery_mode_id"].tolist()[0] for c in _calls(same, "vector_estimator")}, {9})
        self.assertEqual(singing_styles(_engine()), ["sung", "pop", "ballad", "rock"])   # rap is spoken, never a score style


class SingingV52Test(unittest.TestCase):
    def test_the_old_style_names_sing_the_one_sung_row(self):
        engine = _engine()
        self.assertEqual(singing_styles(engine), ["sung", "pop", "ballad", "rock"])
        for style in ("sung", "pop", "rock"):
            self.assertEqual(plan_song(dict(SCORE, style=style), engine, "scylla", "en_us", pad=PAD).mode_id, 1)

    def test_a_word_on_several_notes_is_timed_one_syllable_per_note(self):
        frame = HOP / 24000
        phones, starts = ["<sil>", "b", "a", "l", "o", "w", "<sil>"], []
        words = [Word("ballow", 2 * frame, 22 * frame, 2)]
        notes = [Note("ba", 60, 2 * frame, 6 * frame), Note("llow", 62, 6 * frame, 22 * frame)]
        whole = score_durations(phones, starts, words, 26, 0.5)
        timed = score_durations(phones, starts, words, 26, 0.5, notes=notes)
        # "ba" takes the first note's 4 frames; "low" (with the closing w) the second note's 16.
        self.assertEqual((sum(timed), timed[0], sum(timed[1:3]), sum(timed[3:6]), timed[6]), (26, 2, 4, 16, 4))
        self.assertEqual(timed[1:6], [2, 2, 4, 8, 4])
        self.assertNotEqual(timed, whole)
        self.assertEqual(sum(whole), 26)
        # Three notes for two vowel groups of one phone each: the syllables do not match, the whole-word rule stays.
        three = [notes[0], Note("llow", 62, 6 * frame, 20 * frame), Note("x", 64, 20 * frame, 22 * frame)]
        self.assertEqual(score_durations(phones, starts, words, 26, 0.5, notes=three), whole)
        self.assertEqual(note_syllables([1, 2, 3, 4], [2, 3, 4], 2), [([1], [2, 3]), ([], [4])])   # a run of three is cut after two
        self.assertIsNone(note_syllables([1, 2, 3], [2, 3], 2))                                       # a run of two is not
        # Only bundles of this contract time by syllable.
        score = dict(SCORE, notes=[["hello~1", "C4", 2], ["hello~2", "D4", 2], *SCORE["notes"][1:]])
        self.assertNotEqual(plan_song(score, _engine(), "scylla", "en_us", pad=PAD).phrases[0].durations,
                            plan_song(score, _v5_engine(), "scylla", "en_us", pad=PAD).phrases[0].durations)

    def test_phrases_run_on_to_the_next_and_long_rests_are_marked(self):
        phones, durations, starts = mark_sounded_rests(["<sil>", "a", "<sil>", "b", "<sil>", "o", "<sil>"], [20, 3, 15, 2, 14, 4, 30], [3, 5],
                                                       "<nonverbal>", 15)
        # The leading silence and the short rest stay bare; the marks take no frames, and the word starts move with them.
        self.assertEqual(phones, ["<sil>", "a", "<nonverbal>", "<sil>", "b", "<sil>", "o", "<nonverbal>", "<sil>"])
        self.assertEqual((durations, starts), ([20, 3, 0, 15, 2, 14, 4, 0, 30], [4, 6]))
        frame = HOP / 24000
        new, old = (plan_song(SCORE, engine, "scylla", "en_us", pad=PAD) for engine in (_engine(), _v5_engine()))
        first, last = new.phrases
        # The first phrase runs to the start of the second; the last one is PHRASE_ROOM_SECONDS longer than before (neither
        # past the bundle's largest bucket, 16 frames here).
        self.assertEqual(first.frames, min(16, int(round((round(last.phrase.start, 4) - round(first.phrase.start, 4)) / frame))))
        self.assertEqual(last.frames, min(16, old.phrases[1].frames + int(round(0.45 / frame))))
        self.assertTrue(first.frames > old.phrases[0].frames and last.frames > old.phrases[1].frames)
        self.assertAlmostEqual(first.phrase.end, first.phrase.start + first.frames * frame)
        self.assertAlmostEqual(new.seconds, last.phrase.start + last.frames * frame)
        for item in new.phrases:   # a mark of no frames in front of every long silence after the first word, and nowhere else
            marks = [i for i, phone in enumerate(item.sentence.phones) if phone == "<nonverbal>"]
            long_rests = [i for i, (phone, frames) in enumerate(zip(item.sentence.phones, item.durations)) if phone == "<sil>" and i and frames >= 15]
            self.assertEqual(([i + 1 for i in marks], [item.durations[i] for i in marks]), (long_rests, [0] * len(marks)))
        self.assertFalse(any("<nonverbal>" in item.sentence.phones for item in old.phrases))
        # The phrase fades only at its end: its closing rest is not gated away.
        engine = _engine()
        result = sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD)
        self.assertEqual(result.audio.size, int(np.ceil(new.seconds * 24000)))
        self.assertTrue(np.abs(result.audio[-HOP * 2:-HOP]).min() > 0 and result.audio[-200:].max() == 0)

    def test_sung_lines_swap_phones_and_the_bundle_may_state_its_own_rules(self):
        def swapped(table):
            def mutate(manifest):
                manifest["controls"]["delivery_modes"]["singing"]["diction"] = dict(substitute=table)
            return mutate
        plain = plan_song(SCORE, _engine(), "scylla", "en_us", pad=PAD)             # its own table names no phone of these lyrics
        sung = plan_song(SCORE, _engine(mutate=swapped(dict(o="a", w="l"))), "scylla", "en_us", pad=PAD)
        for before, after in zip(plain.phrases, sung.phrases):
            self.assertEqual([dict(o="a", w="l").get(p, p) for p in before.sentence.phones], after.sentence.phones)
            self.assertEqual((before.durations, before.sentence.word_starts), (after.durations, after.sentence.word_starts))
        self.assertIn("a", sung.phrases[0].sentence.phones)
        with self.assertRaisesRegex(ValueError, "outside its vocabulary"):
            plan_song(SCORE, _engine(mutate=swapped(dict(o="zz"))), "scylla", "en_us", pad=PAD)
        # Speech is not touched by the table.
        spoken = _stream(_engine(mutate=swapped(dict(o="a", w="l")), **WIDE), "wow wow wow.", seed=1)[0]
        self.assertIn("o", spoken.metadata["phones"])
        self.assertEqual(sung_rules(_v5_engine()), {})

        def stated(manifest):
            manifest["controls"]["delivery_modes"]["singing"].update(
                timing=dict(syllable_per_note=False), phrase_room=dict(to_next_phrase=False, last_phrase_seconds=0.0),
                phrase_fade=dict(fade_seconds=0.01, silent_tail_seconds=0.0), gap_marks=dict(token="<nonverbal>", min_frames=1, after_first_word=True),
                diction=dict(substitute={}))
        engine = _engine(mutate=stated)
        rules = sung_rules(engine)
        self.assertEqual((rules["syllables"], rules["to_next"], rules["last_seconds"], rules["fade"], rules["tail"], rules["mark_frames"], rules["diction"]),
                         (False, False, 0.0, 0.01, 0.0, 1, {}))
        stated_plan, old = plan_song(SCORE, engine, "scylla", "en_us", pad=PAD), plan_song(SCORE, _v5_engine(), "scylla", "en_us", pad=PAD)
        self.assertEqual([p.frames for p in stated_plan.phrases], [p.frames for p in old.phrases])            # no room asked for
        self.assertTrue(all(p.sentence.phones[-2] == "<nonverbal>" for p in stated_plan.phrases))              # every rest of a frame or more
        declared = sung_rules(_engine())
        self.assertEqual((declared["syllables"], declared["room"], declared["to_next"], declared["last_seconds"], declared["fade"], declared["tail"],
                          declared["mark"], declared["mark_frames"], declared["mark_after_first"], declared["diction"]),
                         (True, True, True, 0.45, 0.03, 0.01, "<nonverbal>", 15, True, {"ɾ": "t"}))

        # A bundle of the same contract that declares none of the rules plans its phrases as earlier bundles do.
        def undeclared(manifest):
            for key in ("timing", "phrase_room", "phrase_fade", "gap_marks", "diction", "consonant_fit", "beat_shift"):
                del manifest["controls"]["delivery_modes"]["singing"][key]
        bare = _engine(mutate=undeclared)
        self.assertEqual(sung_rules(bare), {})
        for mine, theirs in zip(plan_song(SCORE, bare, "scylla", "en_us", pad=PAD).phrases, old.phrases):
            self.assertEqual((mine.sentence.phones, mine.durations, mine.phrase.end), (theirs.sentence.phones, theirs.durations, theirs.phrase.end))

    def test_consonants_fit_their_class_and_lead_into_the_note(self):
        classes = dict(affricate=["tʃ"], stop=["t", "b"], liquid=["l"])
        targets = dict(affricate=[5, 5, 5], stop=[4, 3, 3], liquid=[4, 4, 5])
        self.assertEqual([consonant_class(p, classes) for p in ("tʃ", "t", "ˈ", "l", "s", "a")], ["affricate", "stop", None, "liquid", None, None])
        phones = ["<sil>", "b", "a", "l", "o", "t", "<sil>", "s", "b", "<sil>", "tʃ", "a", "<sil>"]
        durations = [10, 6, 5, 7, 5, 9, 4, 6, 6, 3, 8, 4, 20]
        fitted = consonant_fit(phones, durations, [7, 10], classes, targets)
        # "balot": b 6 -> 4 (first), l 7 -> 4 (inside), t 9 -> 3 (last; no vowel follows, so the last vowel takes it). "sb" has no
        # vowel and stays. "tʃa": the affricate 8 -> 5.
        self.assertEqual(fitted, [10, 4, 7, 4, 14, 3, 4, 6, 6, 3, 5, 7, 20])
        self.assertEqual(sum(fitted), sum(durations))
        self.assertEqual(consonant_fit(phones, [10, 2, 5, 2, 5, 2, 4, 6, 6, 3, 2, 4, 20], [7, 10], classes, targets),
                         [10, 2, 5, 2, 5, 2, 4, 6, 6, 3, 2, 4, 20])                                 # nothing is lengthened
        # The beat shift: "b" (4) comes out of the leading silence; "l" (4) out of the vowel before it, which keeps 3; the closing
        # "t" and "sb" lead into no vowel of their own... the run "t <sil>" ends at the silence; "tʃ" (5) is longer than the
        # silence before it (3) and stays.
        shifted = beat_shift(phones, fitted, 3)
        self.assertEqual((shifted[0], shifted[1], shifted[2], shifted[3], shifted[4]), (6, 4, 7, 4, 18))
        self.assertEqual((shifted[5:], sum(shifted)), ([3, 4, 6, 6, 3, 5, 7, 20], sum(durations)))
        self.assertEqual(beat_shift(["<sil>", "a", "b", "o", "<sil>"], [5, 4, 2, 6, 5], 3), [5, 4, 2, 6, 5])   # the vowel would keep too little
        self.assertEqual(beat_shift(["<sil>", "a", "b", "o", "<sil>"], [5, 5, 2, 6, 5], 3), [5, 3, 2, 8, 5])
        # In a plan: fit, then shift, then the marks, on a bundle that declares them; the phrase's length does not change.
        def without(manifest):
            for key in ("consonant_fit", "beat_shift"):
                del manifest["controls"]["delivery_modes"]["singing"][key]
        both, neither = (plan_song(SCORE, engine, "scylla", "en_us", pad=PAD) for engine in (_engine(), _engine(mutate=without)))
        rules = sung_rules(_engine())
        for mine, plain in zip(both.phrases, neither.phrases):
            bare = [(p, d) for p, d in zip(plain.sentence.phones, plain.durations) if p != "<nonverbal>"]
            starts = [i + 1 for i, (p, _) in enumerate(bare[:-1]) if p == "<sil>" and i]
            want = beat_shift([p for p, _ in bare], consonant_fit([p for p, _ in bare], [d for _, d in bare], starts, **rules["fit"]), **rules["beat"])
            self.assertEqual((rules["fit"]["classes"]["stop"], rules["fit"]["strip"], rules["beat"]["margin"]), (["b", "t"], "ˈˌː", 3))
            self.assertEqual([d for p, d in zip(mine.sentence.phones, mine.durations) if p != "<nonverbal>"], want)
            self.assertEqual(mine.frames, plain.frames)
        self.assertNotEqual([p.durations for p in both.phrases], [p.durations for p in neither.phrases])

    def test_a_phrase_is_one_flow_call_per_evaluation_from_the_score_alone(self):
        engine = _engine()
        result = sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD)
        names = {c["name"].rsplit("_", 1)[0] if c["name"][-1].isdigit() else c["name"] for c in engine._fake.calls}
        self.assertFalse({"duration_predictor", "pitch_estimator", "pitch_context_encoder"} & names)
        flows = _calls(engine, "vector_estimator")
        self.assertEqual(len(flows), 2 * 4)                                # two phrases, Heun with the manifest's two steps, no guidance
        self.assertEqual({c["delivery_mode_id"].tolist()[0] for c in flows}, {1})
        self.assertTrue(all(c["expanded_melody"].any() and not c[CONTOUR_INPUT].any() for c in flows))
        np.testing.assert_array_equal(flows[0]["identity_reference"], np.asarray([IDENTITY], np.float32))
        self.assertEqual((result.metadata["guidance"], result.metadata["decoder"], result.metadata["mode_id"], result.metadata["steps"]),
                         (1.0, "pulse", 1, 2))
        self.assertEqual([p["contour_source"] for p in result.metadata["phrases"]], ["score", "score"])
        self.assertTrue(np.isfinite(result.audio).all() and np.abs(result.audio).max() > 0)
        with self.assertRaisesRegex(ValueError, "without guidance"):
            sing(engine, SCORE, "scylla", "en_us", guidance=3.0, pad=PAD)
        self.assertEqual(sing(engine, SCORE, "scylla", "en_us", seed=0, guidance=1.0, pad=PAD).metadata["guidance"], 1.0)

    def test_a_pitch_graph_gives_the_contour_of_a_phrase_sung_from_the_score(self):
        def with_graph(manifest):
            inputs = ["noise", "time", "expanded_phone_ids", "voice_id", "latent_mask", "expanded_melody", "expanded_phone_position"]
            for bucket in manifest["controls"]["target_buckets"]["buckets"]:
                name = "sung_pitch_estimator" + ("_8" if bucket["latent_frames"] == 8 else "")
                bucket["sung_pitch_estimator"] = name
                manifest["components"][name] = dict(artifacts=dict(onnx=dict(path=f"onnx/{name}.onnx", format="onnx")), inputs=inputs,
                                                    outputs=["velocity"], required=False)
            manifest["controls"]["delivery_modes"]["singing"]["pitch_model"] = dict(bucket_key="sung_pitch_estimator",
                                                                                    sampler=dict(default="heun", steps=3))
        engine = _engine(mutate=with_graph)
        plan = plan_song(SCORE, engine, "scylla", "en_us", pad=PAD, register=False)
        result = sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False)
        self.assertEqual([p["contour_source"] for p in result.metadata["phrases"]], ["pitch_graph", "pitch_graph"])
        calls = _calls(engine, "sung_pitch_estimator")
        self.assertEqual(len(calls), 2 * 6)                                # two phrases, Heun with the model's three steps
        item, first = plan.phrases[0], calls[0]
        frames = item.frames
        np.testing.assert_array_equal(first["expanded_melody"][0, :frames], item.melody)
        self.assertEqual(first["expanded_phone_ids"][0, :frames].tolist(), np.repeat([PHONE_IDS[p] for p in item.sentence.phones], item.durations).tolist())
        want = np.concatenate([np.arange(k) / k for k in item.durations if k])
        np.testing.assert_allclose(first["expanded_phone_position"][0, :frames], want, rtol=1e-6)
        self.assertEqual((first["noise"].shape[1], first["voice_id"].tolist()), (2, [0]))
        # The flow and the decoder get the same contour: the written note where voiced, offset by the sample, else 0.
        flow = _calls(engine, "vector_estimator")[0]
        contour = flow[CONTOUR_INPUT][0, :frames]
        voiced = contour[:, 2] > 0.5
        self.assertTrue(voiced.any() and not voiced[item.melody[:, 2] < 0.5].any() and (contour[~voiced] == 0).all())
        self.assertTrue((np.abs(contour[voiced, 0] - item.melody[voiced, 0]) < 0.2).all() and (contour[voiced, 0] != item.melody[voiced, 0]).any())
        np.testing.assert_array_equal(contour[:, 1], contour[:, 2])
        np.testing.assert_allclose(_calls(engine, "vocoder")[0]["f0"][0, :2 * frames], sung_block_f0(engine.sung_pitch(contour)), rtol=1e-6)
        # A contour the caller gives is used as it is.
        engine._fake.calls.clear()
        sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False, contours=[plan.phrases[0].melody, plan.phrases[1].melody])
        self.assertFalse(_calls(engine, "sung_pitch_estimator"))
        # The pitch settings: the defaults leave the song as it is; the flow and the decoder follow the changed contour.
        engine._fake.calls.clear()
        again = sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False, pitch_follow=1.0, pitch_level=False)
        np.testing.assert_array_equal(again.audio, result.audio)
        self.assertNotIn("pitch_follow", again.metadata)
        np.testing.assert_array_equal(_calls(engine, "vector_estimator")[0][CONTOUR_INPUT][0, :frames], contour)
        engine._fake.calls.clear()
        written = sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False, pitch_follow=0.0)
        self.assertEqual((written.metadata["pitch_follow"], written.metadata["pitch_level"]), (0.0, False))
        flat = _calls(engine, "vector_estimator")[0][CONTOUR_INPUT][0, :frames]
        np.testing.assert_array_equal(flat[:, 2], contour[:, 2])           # the voicing is the sampled one
        inside = voiced.copy()                                             # away from a change of note the pitch is the written note
        base = item.melody[np.maximum.accumulate(np.where(item.melody[:, 2] > 0.5, np.arange(frames), 0)), 0]
        for change in np.flatnonzero(base[1:] != base[:-1]) + 1:
            inside[max(0, change - 2):change + 2] = False
        np.testing.assert_allclose(flat[inside, 0], item.melody[inside, 0], atol=1e-7)
        np.testing.assert_allclose(_calls(engine, "vocoder")[0]["f0"][0, :2 * frames], sung_block_f0(engine.sung_pitch(flat)), rtol=1e-6)
        for value in (-0.1, 1.5, float("nan"), "1", True):
            with self.assertRaisesRegex(ValueError, "pitch_follow"):
                sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, pitch_follow=value)
        # A bundle without the pitch graph takes the settings and sings as before.
        plain = _engine()
        np.testing.assert_array_equal(sing(plain, SCORE, "scylla", "en_us", seed=0, pad=PAD, pitch_follow=0.0, pitch_level=True).audio,
                                      sing(plain, SCORE, "scylla", "en_us", seed=0, pad=PAD).audio)
        arguments = build_parser().parse_args(["sing", "--score", "s.json", "--pitch-follow", "0.5", "--pitch-level"])
        self.assertEqual((arguments.pitch_follow, arguments.pitch_level), (0.5, True))
        arguments = build_parser().parse_args(["sing", "--score", "s.json"])
        self.assertEqual((arguments.pitch_follow, arguments.pitch_level), (1.0, False))

    def test_the_pitch_settings_level_and_weigh_the_sampled_offset(self):
        # Three notes of 20, 6 and 20 frames with a rest before the last; the sampled offset is 0.3 above the notes plus a wobble.
        melody = np.zeros((56, 3), np.float32)
        for begin, count, note in ((2, 20, 0.0), (22, 6, 2 / 24), (34, 20, -1 / 24)):
            melody[begin:begin + count] = np.stack([np.full(count, note), np.arange(count) / count, np.ones(count)], -1)
        sounding = melody[:, 2] > 0.5
        base = melody[np.where(np.maximum.accumulate(np.where(sounding, np.arange(56), -1)) < 0, 2,
                               np.maximum.accumulate(np.where(sounding, np.arange(56), -1))), 0]
        wobble = (0.1 * np.sin(np.arange(56))).astype(np.float32)
        offset, voicing = (0.3 + wobble).astype(np.float32), np.where(np.arange(56) % 11 == 5, -1.0, 1.0).astype(np.float32)
        same, removed = sung_pitch_offset(offset, voicing, melody, base)
        np.testing.assert_array_equal(same, offset.astype(np.float64))
        self.assertEqual(removed, 0.0)
        # The level: the median over voiced frames at least 4 frames inside their note (the 6-frame note has none).
        inner = np.zeros(56, bool)
        inner[6:18] = inner[38:50] = True
        inner &= voicing > 0
        levelled, removed = sung_pitch_offset(offset, voicing, melody, base, level=True)
        self.assertAlmostEqual(removed, float(np.median(offset[inner].astype(np.float64))), places=12)
        np.testing.assert_allclose(levelled, offset.astype(np.float64) - removed, atol=1e-12)   # every frame, the same amount
        # Too few frames inside the notes: all voiced frames of the notes; too few of those: nothing.
        short = melody[:14].copy()
        _, removed = sung_pitch_offset(offset[:14], voicing[:14], short, base[:14], level=True)
        self.assertAlmostEqual(removed, float(np.median(offset[:14][(voicing[:14] > 0) & (short[:, 2] > 0.5)].astype(np.float64))), places=12)
        self.assertEqual(sung_pitch_offset(offset[:9], voicing[:9], melody[:9], base[:9], level=True)[1], 0.0)
        # The weight scales the offset; a change of note is spread over the glide, weighted by what is not followed.
        half, _ = sung_pitch_offset(offset, voicing, melody, base, follow=0.5, glide_frames=3.28125)
        none, _ = sung_pitch_offset(offset, voicing, melody, base, follow=0.0, glide_frames=3.28125)
        far = np.ones(56, bool)
        for change in (22, 34):   # the rest carries the note before it, so the second change is where the third note starts
            far[change - 2:change + 2] = False
        self.assertEqual((np.flatnonzero(base[1:] != base[:-1]) + 1).tolist(), [22, 34])
        np.testing.assert_allclose(half[far], 0.5 * offset[far].astype(np.float64), atol=1e-12)
        np.testing.assert_array_equal(none[far], 0.0)
        glide = none[20:24] + np.where(np.arange(20, 24) >= 22, 2.0, 0.0)       # the pitch above the first note, in semitones
        self.assertTrue((np.diff(glide) > 0).all() and 0.0 < glide[0] < 0.2 and 1.8 < glide[-1] < 2.0)
        np.testing.assert_allclose(glide + glide[::-1], 2.0, atol=1e-12)        # a raised cosine about the change
        np.testing.assert_allclose(half[20:24], 0.5 * offset[20:24].astype(np.float64) + 0.5 * none[20:24], atol=1e-12)

    def test_the_decoder_pitch_is_the_score_melody_bridged_over_rests(self):
        engine = _engine()
        plan = plan_song(SCORE, engine, "scylla", "en_us", pad=PAD, register=False)
        sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False)
        for item, call in zip(plan.phrases, _calls(engine, "vocoder")):
            frames = item.frames
            self.assertEqual(int(call["latent_mask"].sum()), frames)
            want = sung_block_f0(np.where(item.melody[:, 2] > 0.5, 440.0 * 2.0 ** ((item.melody[:, 0] * 24.0 + 60.0 - 69.0) / 12.0), 0.0))
            np.testing.assert_allclose(call["f0"][0, :2 * frames], want, rtol=1e-6)
            self.assertTrue((call["f0"][0, :2 * frames] > 0).all())           # rests and the lead-in are bridged or held, never zero
        first = _calls(engine, "vocoder")[0]["f0"][0]
        self.assertAlmostEqual(float(first[2]), 261.6256, places=2)           # "hello" on C4

    def test_a_contour_is_fed_beside_the_score_and_gives_the_decoder_pitch(self):
        engine = _engine()
        plan = plan_song(SCORE, engine, "scylla", "en_us", pad=PAD, register=False)
        contours = []
        for item in plan.phrases:
            contour = item.melody.copy()
            contour[:, 0] = (contour[:, 0] + 1.0 / 24) * contour[:, 2]        # a semitone above the score
            contours.append(contour)
        result = sing(engine, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False, contours=[contours[0], None])
        self.assertEqual([p["contour_source"] for p in result.metadata["phrases"]], ["contour", "score"])
        flows = _calls(engine, "vector_estimator")
        frames = plan.phrases[0].frames
        np.testing.assert_array_equal(flows[0][CONTOUR_INPUT][0, :frames], contours[0])
        np.testing.assert_array_equal(flows[0]["expanded_melody"][0, :frames], plan.phrases[0].melody)
        self.assertFalse(flows[-1][CONTOUR_INPUT].any())
        self.assertAlmostEqual(float(_calls(engine, "vocoder")[0]["f0"][0, 2]), 261.6256 * 2 ** (1 / 12), places=2)
        with self.assertRaisesRegex(ValueError, "one entry per phrase"):
            sing(engine, SCORE, "scylla", "en_us", pad=PAD, contours=[contours[0]])
        with self.assertRaisesRegex(ValueError, r"contour must be \["):
            engine.synthesize_sentence(plan.phrases[0].sentence, voice="scylla", language="en_us", delivery=DELIVERY, steps=1,
                                       durations=plan.phrases[0].durations, melody=plan.phrases[0].melody, delivery_mode=1,
                                       contour=contours[0][:-1])
        with self.assertRaisesRegex(ValueError, "sung target"):
            engine.synthesize_sentence(_sentence(), voice="scylla", language="en_us", delivery=DELIVERY, steps=1, durations=[1] * 6,
                                       contour=np.zeros((6, 3), np.float32))


if __name__ == "__main__":
    unittest.main()
