"""The noise a spoken target's pitch graph starts from (``controls.pitch.start_noise``), on a fake bundle: the slow cosines
of its pitch row are scaled, and every other value a request draws or feeds is as without the key."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from scyllasband.contract import BundleError, validate_bundle_layout
from scyllasband.engine import shape_start_noise
from scyllasband.singing import sing
from test_v5 import PAD, SCORE, _calls
from test_v5_2 import DELIVERY, WIDE, _engine, _sentence, _stream, _v5_2_bundle

HOP, RATE = 512, 24000
TEXT = "hello bob wow. oh wow hello bob. bob wow hello."


def _key(slow_scale=0.5, slow_seconds=0.1, also=None):
    def mutate(manifest):
        manifest["controls"]["pitch"]["start_noise"] = dict(slow_scale=slow_scale, slow_seconds=slow_seconds)
        if also is not None:
            also(manifest)
    return mutate


def _first(engine, prefix):
    """The first call of each integration of the graphs named ``prefix``: (frames of the target, its noise input)."""
    return [(int(c["latent_mask"].sum()), c["noise"][0]) for c in _calls(engine, prefix) if float(c["time"][0]) == 0.0]


def _limit(frames, slow_seconds):
    return 2.0 * frames * HOP / RATE / slow_seconds


def _by_definition(row, scale, limit):
    """The row through the whole orthonormal DCT-II: every cosine with an index below ``limit`` multiplied by ``scale``."""
    count = len(row)
    k, t = np.arange(count)[:, None], np.arange(count)[None, :]
    cosines = np.cos(np.pi * (2 * t + 1) * k / (2 * count)) * np.sqrt(2.0 / count)
    cosines[0] = np.sqrt(1.0 / count)
    parts = cosines @ row.astype(np.float64)
    parts[np.arange(count) < limit] *= scale
    return cosines.T @ parts


class ShapeStartNoiseTest(unittest.TestCase):
    def test_the_slow_cosines_are_scaled_and_the_rest_is_kept(self):
        rng = np.random.default_rng(0)
        for count in (1, 2, 7, 64, 375, 1200):
            noise = rng.standard_normal((2, count)).astype(np.float32)
            kept = noise.copy()
            for scale in (0.5, 0.0, 2.0):
                for limit in (0.3, 1.0, 4.2, _limit(count, 1.0), count + 5.0):
                    out = shape_start_noise(noise, scale, limit)
                    self.assertEqual((out.dtype, out.shape), (np.float32, (2, count)))
                    np.testing.assert_allclose(out[0], _by_definition(noise[0], scale, limit), atol=2e-6)
                    np.testing.assert_array_equal(out[1], noise[1])       # the voicing row is as drawn
                    np.testing.assert_array_equal(noise, kept)            # and so is the array that was given

    def test_the_mean_is_the_slowest_part(self):
        noise = np.random.default_rng(1).standard_normal((2, 50)).astype(np.float32)
        out = shape_start_noise(noise, 0.5, 1.0)                           # one cosine: the row's mean
        np.testing.assert_allclose(out[0], noise[0] - 0.5 * noise[0].mean(), atol=1e-6)
        whole = shape_start_noise(noise, 0.25, 50.0)                       # every cosine: the row itself
        np.testing.assert_allclose(whole[0], 0.25 * noise[0], atol=1e-6)

    def test_a_scale_of_one_or_no_slow_part_gives_the_noise_as_drawn(self):
        noise = np.random.default_rng(2).standard_normal((2, 40)).astype(np.float32)
        for scale, limit in ((1.0, 6.0), (0.5, 0.0), (0.5, -1.0)):
            out = shape_start_noise(noise, scale, limit)
            np.testing.assert_array_equal(out, noise)
            self.assertIsNot(out, noise)

    def test_a_limit_counts_the_cosines_below_it(self):
        noise = np.random.default_rng(3).standard_normal((2, 375)).astype(np.float32)
        self.assertEqual(_limit(375, 1.0), 16.0)                           # 375 frames are 8 s: cosines 0 to 15 are slower than 1 s
        np.testing.assert_allclose(shape_start_noise(noise, 0.5, 16.0)[0], _by_definition(noise[0], 0.5, 15.5), atol=2e-6)
        self.assertFalse(np.allclose(shape_start_noise(noise, 0.5, 16.0)[0], shape_start_noise(noise, 0.5, 16.5)[0], atol=1e-4))


class SpeechStartNoiseTest(unittest.TestCase):
    def test_a_bundle_without_the_key_or_at_one_runs_as_before(self):
        plain, one = _engine(**WIDE), _engine(mutate=_key(slow_scale=1.0), **WIDE)
        first, second = _stream(plain, TEXT, seed=5), _stream(one, TEXT, seed=5)
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a.audio, b.audio)
        self.assertEqual(len(plain._fake.calls), len(one._fake.calls))
        for a, b in zip(plain._fake.calls, one._fake.calls):
            self.assertEqual(sorted(a), sorted(b))
            for name in a:
                np.testing.assert_array_equal(a[name], b[name])

    def test_each_spoken_target_starts_from_its_own_shaped_pitch_row(self):
        plain, keyed = _engine(**WIDE), _engine(mutate=_key(), **WIDE)
        _stream(plain, TEXT, seed=5)
        _stream(keyed, TEXT, seed=5)
        drawn, shaped = _first(plain, "pitch_estimator"), _first(keyed, "pitch_estimator")
        self.assertGreater(len(drawn), 2)                                  # several targets, each with its own draw
        self.assertEqual([frames for frames, _ in drawn], [frames for frames, _ in shaped])
        for (frames, before), (_, after) in zip(drawn, shaped):
            want = shape_start_noise(before[:, :frames], 0.5, _limit(frames, 0.1))
            self.assertGreater(np.ceil(_limit(frames, 0.1)), 1)            # more than the mean is scaled
            np.testing.assert_array_equal(after[0, :frames], want[0])
            self.assertFalse(np.array_equal(after[0, :frames], before[0, :frames]))
            np.testing.assert_array_equal(after[1], before[1])             # voicing row
            self.assertFalse(after[:, frames:].any())                      # the padding stays zero
        # The flow and the decoder draw what they drew before: the same generator, in the same order.
        for (_, before), (_, after) in zip(_first(plain, "vector_estimator"), _first(keyed, "vector_estimator")):
            np.testing.assert_array_equal(after, before)
        for before, after in zip(_calls(plain, "vocoder"), _calls(keyed, "vocoder")):
            np.testing.assert_array_equal(after["noise"], before["noise"])

    def test_a_seed_still_gives_one_take(self):
        first, again, other = (np.concatenate([e.audio for e in _stream(_engine(mutate=_key(), **WIDE), TEXT, seed=seed)]) for seed in (3, 3, 4))
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.array_equal(first, other))

    def test_noise_that_is_given_is_shaped_like_noise_that_is_drawn(self):
        engine = _engine(mutate=_key(slow_seconds=0.05))
        sentence = _sentence()
        frames = len(sentence.phones)                                      # one frame per phone
        given = np.random.default_rng(7).standard_normal((2, frames)).astype(np.float32)
        kept = given.copy()
        engine.synthesize_sentence(sentence, voice="scylla", language="en_us", delivery=DELIVERY, steps=1, pitch_noise=given,
                                   rng=np.random.default_rng(0))
        np.testing.assert_array_equal(given, kept)
        (count, start), = _first(engine, "pitch_estimator")
        self.assertEqual(count, frames)
        np.testing.assert_array_equal(start[:, :frames], shape_start_noise(given, 0.5, _limit(frames, 0.05)))

    def test_the_shortest_target_is_one_frame(self):
        engine = _engine(mutate=_key())
        engine.synthesize_sentence(_sentence(), voice="scylla", language="en_us", delivery=DELIVERY, steps=1, durations=[0, 1, 0, 0, 0, 0],
                                   pitch_noise=np.asarray([[2.0], [3.0]], np.float32), rng=np.random.default_rng(0))
        (count, start), = _first(engine, "pitch_estimator")
        self.assertEqual((count, start[:, 0].tolist()), (1, [1.0, 3.0]))   # one frame is its own mean

    def test_a_phrase_sung_from_the_score_starts_from_the_noise_as_drawn(self):
        def with_graph(manifest):
            inputs = ["noise", "time", "expanded_phone_ids", "voice_id", "latent_mask", "expanded_melody", "expanded_phone_position"]
            for bucket in manifest["controls"]["target_buckets"]["buckets"]:
                name = "sung_pitch_estimator" + ("_8" if bucket["latent_frames"] == 8 else "")
                bucket["sung_pitch_estimator"] = name
                manifest["components"][name] = dict(artifacts=dict(onnx=dict(path=f"onnx/{name}.onnx", format="onnx")), inputs=inputs,
                                                    outputs=["velocity"], required=False)
            manifest["controls"]["delivery_modes"]["singing"]["pitch_model"] = dict(bucket_key="sung_pitch_estimator",
                                                                                    sampler=dict(default="heun", steps=3))
        plain, keyed = _engine(mutate=with_graph), _engine(mutate=_key(also=with_graph))
        first = sing(plain, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False)
        second = sing(keyed, SCORE, "scylla", "en_us", seed=0, pad=PAD, register=False)
        self.assertTrue(_calls(keyed, "sung_pitch_estimator") and not _calls(keyed, "pitch_estimator"))
        for before, after in zip(_calls(plain, "sung_pitch_estimator"), _calls(keyed, "sung_pitch_estimator")):
            np.testing.assert_array_equal(after["noise"], before["noise"])
        np.testing.assert_array_equal(first.audio, second.audio)


class StartNoiseContractTest(unittest.TestCase):
    def test_the_key_is_optional_but_must_be_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            validate_bundle_layout(_v5_2_bundle(Path(tmp), mutate=_key()))
        with tempfile.TemporaryDirectory() as tmp:
            validate_bundle_layout(_v5_2_bundle(Path(tmp), mutate=_key(slow_scale=0, slow_seconds=2)))
        for broken in (dict(slow_scale=-0.1, slow_seconds=1.0), dict(slow_scale=0.5, slow_seconds=0.0), dict(slow_scale=0.5),
                       dict(slow_seconds=1.0), dict(slow_scale="half", slow_seconds=1.0), dict(slow_scale=True, slow_seconds=1.0),
                       dict(slow_scale=0.5, slow_seconds=float("inf")), 0.5):
            def mutate(manifest, broken=broken):
                manifest["controls"]["pitch"]["start_noise"] = broken
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(BundleError, "start_noise"):
                validate_bundle_layout(_v5_2_bundle(Path(tmp), mutate=mutate))
        for scale, seconds in ((-1.0, 1.0), (0.5, 0.0)):
            with self.assertRaisesRegex(ValueError, "start_noise"):
                _engine(mutate=_key(slow_scale=scale, slow_seconds=seconds))


if __name__ == "__main__":
    unittest.main()
