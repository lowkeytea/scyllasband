"""Further delivery controls (``controls.delivery.layout``) and the first target under a phone minimum, on a fake bundle:
what each graph is given for a request, and what is refused."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from scyllasband.delivery import delivery_spec, delivery_tensors, resolve_delivery, with_defaults
from scyllasband.planner import normalize_request, records_from_text
from scyllasband.runtime import ScyllasBandRuntime
from test_v5 import PASSAGE
from test_v5_3 import _engine

QUIET = dict(pause_marks=dict(token="<nonverbal>", default="none"))
SLOTS = dict(side=dict(place=2, z_scale=5.0, z_limit=1.0, graph_limit=2.0, languages=["en"]),
             pitch_height=dict(place=3, z_scale=10.0, z_limit=5.0))
TEXT = "hello bob wow."


def _base() -> dict:
    engine = _engine(**QUIET, **PASSAGE)
    return json.loads((Path(engine._tmp.name) / "bundle" / "manifest.json").read_text())["controls"]


def _laid(slots=SLOTS, ranges=None, **defaults) -> dict:
    delivery = _base()["delivery"]
    laid = dict(delivery, layout=dict(slots=slots), defaults=dict(scylla=dict(delivery["defaults"]["scylla"], **defaults)))
    if ranges:
        laid["ranges"] = dict(delivery["ranges"], **ranges)
    return laid


def _runtime(delivery=None, **controls):
    options = dict(QUIET, **PASSAGE, **controls)
    if delivery is not None:
        options["delivery"] = delivery
    engine = _engine(**options)
    return ScyllasBandRuntime(engine, bundle_dir=Path(engine._tmp.name) / "bundle", backend="onnx"), engine


def _speak(runtime, engine, records, **options):
    """(the delivery of each target as resolved, the distinct (values, present) rows the graphs were given)."""
    engine._fake.calls.clear()
    resolved = [event.metadata["delivery"] for event in runtime.synthesize_stream(records, steps=1, seed=0, **options) if event.type == "audio_chunk"]
    rows = {(tuple(round(float(v), 6) for v in call["delivery_values"][0]), tuple(bool(v) for v in call["delivery_present"][0]))
            for call in engine._fake.calls if "delivery_present" in call}
    return resolved, rows


def _record(**delivery):
    return [dict(text=TEXT, voice="scylla", delivery=delivery or None)]


class RequestTest(unittest.TestCase):
    def test_a_further_control_is_in_the_request_only_when_set(self):
        self.assertEqual(resolve_delivery("intensity=1"), dict(intensity=1.0, pace=None, pitch=None))
        self.assertEqual(resolve_delivery("side=-2,pitch_height=0.5"), dict(intensity=None, pace=None, pitch=None, side=-2.0, pitch_height=0.5))
        self.assertEqual(resolve_delivery(dict(side="default", pitch_height=None)), dict(intensity=None, pace=None, pitch=None))
        self.assertEqual(resolve_delivery(dict(side=9)), dict(intensity=None, pace=None, pitch=None, side=9.0))      # no range of its own
        self.assertEqual(resolve_delivery(dict(side=9), dict(side=(-2, 2)))["side"], 2.0)
        self.assertEqual(delivery_spec("intensity=1"), "intensity=1.0,pace=default,pitch=default")
        self.assertEqual(delivery_spec(dict(side=1)), "intensity=default,pace=default,pitch=default,side=1.0")
        for bad in ("side=up", dict(pitch_height=float("nan")), dict(side=True), "side=1,side=2"):
            with self.assertRaises(ValueError):
                resolve_delivery(bad)

    def test_unset_is_not_zero(self):
        self.assertEqual(with_defaults(resolve_delivery(None), None), dict(intensity=0.0, pace=0.0, pitch=0.0))
        self.assertEqual(with_defaults(resolve_delivery(None), dict(pitch_height=0.5)), dict(intensity=0.0, pace=0.0, pitch=0.0, pitch_height=0.5))
        self.assertEqual(with_defaults(resolve_delivery(dict(side=0)), None)["side"], 0.0)
        extra = dict(side=(2, 5.0, 2.0), pitch_height=(3, 10.0, 5.0))
        values, present = delivery_tensors(dict(intensity=0.0, pace=0.0, pitch=0.0), extra=extra)
        self.assertEqual((values.tolist(), present.tolist()), ([[0.0] * 5], [[True, True, False, False, False]]))
        values, present = delivery_tensors(dict(intensity=0.0, pace=0.0, pitch=0.0, side=0.0, pitch_height=-7.0), extra=extra)
        np.testing.assert_allclose(values, [[0.0, 0.0, 0.0, -0.5, 0.0]])
        self.assertEqual(present.tolist(), [[True, True, True, True, False]])

    def test_a_record_gives_the_controls_as_fields_or_as_a_delivery(self):
        self.assertEqual(normalize_request(dict(side=1, pace=0.5)), dict(intensity=None, pace=0.5, pitch=None, side=1.0))
        self.assertIsNone(normalize_request(dict(text="x")))
        with self.assertRaises(ValueError):
            normalize_request(dict(side=1, delivery="pitch_height=1"))


class GraphsTest(unittest.TestCase):
    def test_each_control_goes_to_its_place_clamped_and_scaled(self):
        runtime, engine = _runtime(_laid())
        for side, packed in ((-2, -0.4), (-1, -0.2), (0, 0.0), (1, 0.2), (2, 0.4), (3.5, 0.4)):
            resolved, rows = _speak(runtime, engine, _record(side=side))
            self.assertEqual(rows, {((0.0, 0.0, packed, 0.0, 0.0), (True, True, True, False, False))}, side)
            self.assertEqual(resolved[0], dict(intensity=0.0, pace=0.0, pitch=0.0, side=float(min(side, 2))))
        for height, packed in ((-2, -0.2), (0, 0.0), (2, 0.2), (7.5, 0.5)):
            _, rows = _speak(runtime, engine, _record(pitch_height=height))
            self.assertEqual(rows, {((0.0, 0.0, 0.0, packed, 0.0), (True, True, False, True, False))}, height)
        resolved, rows = _speak(runtime, engine, records_from_text(TEXT, voice="scylla", language=None))
        self.assertEqual(rows, {((0.0,) * 5, (True, True, False, False, False))})
        self.assertEqual(resolved[0], dict(intensity=0.0, pace=0.0, pitch=0.0))

    def test_a_bundle_without_the_layout_speaks_as_before_and_refuses_the_controls(self):
        runtime, engine = _runtime()
        plain, rows = _speak(runtime, engine, records_from_text(TEXT, voice="scylla", language=None))
        self.assertEqual(rows, {((0.0,) * 5, (True, True, False, False, False))})
        self.assertEqual(runtime.delivery_ranges().keys(), {"intensity", "pace", "pitch"})
        with self.assertRaisesRegex(ValueError, "does not take side; leave it unset"):
            _speak(runtime, engine, _record(side=1))
        with self.assertRaisesRegex(ValueError, "does not take side and pitch_height; leave them unset"):
            _speak(runtime, engine, _record(side=0, pitch_height=1))

    def test_a_short_target_keeps_only_its_side(self):
        runtime, engine = _runtime(_laid())
        records = [dict(text="ab.", voice="scylla", delivery=dict(side=1, pitch_height=2, intensity=1))]
        _, rows = _speak(runtime, engine, records)
        self.assertEqual(rows, {((0.2, 0.0, 0.2, 0.2, 0.0), (False, False, True, False, False))})
        given = lambda items: [e.metadata["delivery_set"] for e in runtime.synthesize_stream(items, steps=1, seed=0) if e.type == "audio_chunk"]  # noqa: E731
        self.assertEqual(given(records), [True])        # the side alone still counts as a delivery given to the graphs
        self.assertEqual(given([dict(text="ab.", voice="scylla", delivery=dict(pitch_height=2, intensity=1))]), [False])

    def test_the_defaults_of_a_voice(self):
        runtime, engine = _runtime(_laid(pitch_height=0.5, side=-1))
        self.assertEqual(runtime.voice_delivery_defaults("scylla"), dict(intensity=0.0, pace=0.0, pitch=0.0, side=-1.0, pitch_height=0.5))
        resolved, rows = _speak(runtime, engine, records_from_text(TEXT, voice="scylla", language=None))
        self.assertEqual(rows, {((0.0, 0.0, -0.2, 0.05, 0.0), (True, True, True, True, False))})
        self.assertEqual(resolved[0], dict(intensity=0.0, pace=0.0, pitch=0.0, side=-1.0, pitch_height=0.5))
        _, rows = _speak(runtime, engine, _record(pitch_height=-1))
        self.assertEqual(rows, {((0.0, 0.0, -0.2, -0.1, 0.0), (True, True, True, True, False))})
        with self.assertRaisesRegex(ValueError, "does not declare"):
            _runtime(_laid(dict(side=SLOTS["side"]), pitch_height=1.0))

    def test_a_style_trained_without_controls(self):
        runtime, engine = _runtime(_laid(pitch_height=0.5))
        resolved, rows = _speak(runtime, engine, records_from_text(TEXT, voice="scylla", language=None), style="rap")
        self.assertEqual(rows, {((0.0,) * 5, (False,) * 5)})                 # the voice's default is left out
        self.assertEqual(resolved[0], dict(intensity=None, pace=None, pitch=0.0))
        for name in ("side", "pitch_height"):
            with self.assertRaisesRegex(ValueError, f"leave {name} unset"):
                _speak(runtime, engine, _record(**{name: 1}), style="rap")

    def test_a_language_outside_a_controls_list(self):
        runtime, engine = _runtime(_laid(dict(SLOTS, side=dict(SLOTS["side"], languages=["vi", "en-GB"])), side=1.0))
        self.assertEqual(engine.extra_languages, dict(side=("vi", "en_gb")))
        self.assertTrue(engine.control_given("side", "en_gb") and engine.control_given("side", "vi") and not engine.control_given("side", "en_us"))
        self.assertTrue(engine.control_given("pitch_height", "en_us"))
        resolved, rows = _speak(runtime, engine, records_from_text(TEXT, voice="scylla", language=None))
        self.assertEqual(rows, {((0.0,) * 5, (True, True, False, False, False))})      # the voice's default side is left out
        self.assertEqual(resolved[0], dict(intensity=0.0, pace=0.0, pitch=0.0))
        with self.assertRaisesRegex(ValueError, "takes side only for vi, en_gb speech; leave it unset for 'en_us'"):
            _speak(runtime, engine, _record(side=-1))
        plain, _ = _runtime(_laid())
        self.assertTrue(plain.engine.control_given("side", "en_us") and plain.engine.control_given("side", "en") and not plain.engine.control_given("side", "es"))

    def test_the_bundles_range_and_layouts_that_are_refused(self):
        runtime, engine = _runtime(_laid(ranges=dict(side=[-1.0, 1.0])))
        resolved, rows = _speak(runtime, engine, _record(side=2))
        self.assertEqual((resolved[0]["side"], rows), (1.0, {((0.0, 0.0, 0.2, 0.0, 0.0), (True, True, True, False, False))}))
        for broken in (dict(SLOTS, side=dict(SLOTS["side"], place=1)), dict(SLOTS, pitch_height=dict(SLOTS["pitch_height"], place=2)),
                       dict(SLOTS, side=dict(SLOTS["side"], graph_limit=3.0)), dict(SLOTS, pitch_height=dict(place=3, z_limit=5.0))):
            with self.assertRaisesRegex(ValueError, "controls.delivery.layout"):
                _runtime(_laid(broken))


class FirstTargetTest(unittest.TestCase):
    def _targets(self, least, text):
        buckets = _base()["target_buckets"]
        buckets["buckets"][1]["latent_frames"] = 96
        engine = _engine(**QUIET, chunking=dict(min_target_frames=3, max_target_frames=90, min_target_phones=least),
                         span_conditioning=dict(context_max_phones=128, context_phones_each_side=8), target_buckets=buckets)
        runtime = ScyllasBandRuntime(engine, bundle_dir=Path(engine._tmp.name) / "bundle", backend="onnx")
        return [event.chunk.text for event in runtime.synthesize_stream(records_from_text(text, voice="scylla", language=None), steps=1, seed=0)
                if event.type == "audio_chunk"]

    def test_a_short_opening_sentence_does_not_end_the_search_for_a_sentence_end(self):
        text = "ab. ab ab ab ab ab ab, ab ab ab ab ab ab ab ab ab ab ab ab. ab ab ab ab ab."
        sentence = "ab. ab ab ab ab ab ab, ab ab ab ab ab ab ab ab ab ab ab ab."
        self.assertEqual(self._targets(0, text)[0], "ab.")                    # no minimum: the opening sentence is a target
        self.assertEqual(self._targets(3, text), [sentence, "ab ab ab ab ab."])
        self.assertEqual(self._targets(6, text), [sentence, "ab ab ab ab ab."])

    def test_a_sentence_too_long_for_one_target_is_still_cut_at_a_pause(self):
        text = "oh. hello bob wow hello, bob wow hello bob wow hello bob wow hello bob wow hello bob wow hello bob wow. hello bob."
        self.assertEqual(self._targets(3, text)[0], "oh. hello bob wow hello,")


if __name__ == "__main__":
    unittest.main()
