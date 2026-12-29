"""A bundle's timing styles (``controls.timing_styles``) on a fake bundle: a style is one more duration graph, a request names
the style that times its speech, and a request that names none, on any bundle, speaks as before."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from scyllasband import native
from scyllasband.cli import _options, build_parser
from scyllasband.contract import BundleError, validate_bundle_layout
from scyllasband.engine import Engine
from scyllasband.planner import plan_records, records_from_text
from scyllasband.runtime import ScyllasBandRuntime, SynthesisRequest
from scyllasband.streaming import StreamOptions, synthesize_plan_stream
from test_runtime import _FakeGraphs, _fake_bundle
from test_v5 import _calls
from test_v5_2 import DELIVERY, WIDE, _sentence, _v5_2_bundle

TEXT = "hello bob wow. oh wow hello bob. bob wow hello."
STYLES = dict(default="steady", component="duration_predictor",
              styles=dict(steady=dict(duration_predictor="duration_predictor"), brisk=dict(duration_predictor="duration_predictor_brisk")))
NARROW = dict(phones=32, duration_predictor="duration_predictor_32")   # a narrower copy of the duration graph


class _TimedGraphs(_FakeGraphs):
    """The fake graphs, and duration graphs under other names: a narrower copy of the duration graph
    (``duration_predictor_<phones>``) gives ``frames_per_phone`` like the graph itself, any other gives one frame more."""

    def factory(self, name, spec):
        if not name.startswith("duration_predictor_"):
            return super().factory(name, spec)
        graphs, frames = self, self.frames_per_phone + (0.0 if name.rsplit("_", 1)[1].isdigit() else 1.0)

        class Session:
            def run(self, feeds):
                graphs.calls.append(dict(feeds, name=name))
                return np.full((1, feeds["span_phone_ids"].shape[1]), frames, np.float32)
        return Session()


def _timed(block=STYLES, graphs=("duration_predictor_brisk",), also=None):
    """A manifest edit: the timing-style block and a component for each further duration graph."""
    def mutate(manifest):
        for name in graphs:
            manifest["components"][name] = json.loads(json.dumps(manifest["components"]["duration_predictor"]))
        if block is not None:
            manifest["controls"]["timing_styles"] = json.loads(json.dumps(block))
        if also is not None:
            also(manifest)
    return mutate


def _engine(frames_per_phone: float = 1.0, *, styles: bool = True, mutate=None, **controls) -> Engine:
    tmp = tempfile.TemporaryDirectory()
    graphs = _TimedGraphs(frames_per_phone)
    bundle = _v5_2_bundle(Path(tmp.name), mutate=mutate or (_timed() if styles else None), **{**WIDE, **controls})
    engine = Engine(bundle, session_factory=graphs.factory)
    engine._fake, engine._tmp = graphs, tmp
    return engine


def _stream(engine: Engine, text: str = TEXT, **options):
    plan = plan_records(records_from_text(text, voice="scylla", language=None), resolve_language=lambda voice, language: "en_us",
                        nonverbal_spellings=engine.v5)
    return [e for e in synthesize_plan_stream(engine, plan, StreamOptions(**{"steps": 1, "seed": 5, **options})) if e.type == "audio_chunk"]


def _same_calls(test, first, second, renamed=None):
    """Both engines ran the same graphs on the same inputs; ``renamed`` {name in first: name in second} where a name differs."""
    test.assertEqual(len(first._fake.calls), len(second._fake.calls))
    for a, b in zip(first._fake.calls, second._fake.calls):
        test.assertEqual((renamed or {}).get(a["name"], a["name"]), b["name"])
        test.assertEqual(sorted(a), sorted(b))
        for key in a:
            if key != "name":
                np.testing.assert_array_equal(a[key], b[key])


class TimingStyleContractTest(unittest.TestCase):
    def _check(self, mutate):
        with tempfile.TemporaryDirectory() as tmp:
            return validate_bundle_layout(_v5_2_bundle(Path(tmp), mutate=mutate))

    def test_the_block_is_optional_but_must_be_whole(self):
        plain, styled = self._check(None), self._check(_timed())
        self.assertEqual({k: v for k, v in plain.items() if k != "bundle_dir"}, {k: v for k, v in styled.items() if k != "bundle_dir"})
        self._check(_timed(dict(default="steady", styles=dict(steady=dict(duration_predictor="duration_predictor"))), graphs=()))
        whole = json.loads(json.dumps(STYLES))
        for broken in ("brisk", [], {}, dict(whole, styles={}), dict(whole, default="quick"), dict(whole, default="brisk"),
                       dict(whole, default=None), dict(whole, component="pitch_estimator"), dict(whole, component=None),
                       dict(whole, styles=dict(whole["styles"], brisk={})), dict(whole, styles=dict(whole["styles"], brisk="duration_predictor_brisk")),
                       dict(whole, styles=dict(whole["styles"], brisk=dict(duration_predictor=""))),
                       dict(whole, styles=dict(whole["styles"], default=dict(duration_predictor="duration_predictor_brisk"))),
                       dict(whole, styles=dict(whole["styles"], Brisk=dict(duration_predictor="duration_predictor_brisk"))),
                       dict(whole, styles={**whole["styles"], " brisk": dict(duration_predictor="duration_predictor_brisk")}),
                       dict(default="steady", styles=dict(steady=dict(duration_predictor="duration_predictor_brisk")))):
            with self.assertRaisesRegex(BundleError, "timing_styles"):
                self._check(_timed(broken))
            with self.assertRaisesRegex(ValueError, "timing_styles"):
                _engine(mutate=_timed(broken))

    def test_a_styles_graph_is_a_duration_graph_of_the_bundle(self):
        with self.assertRaisesRegex(BundleError, "'duration_predictor_brisk' is missing"):
            self._check(_timed(graphs=()))

        def other_inputs(manifest):
            manifest["components"]["duration_predictor_brisk"]["inputs"] = manifest["components"]["duration_predictor"]["inputs"][:-1]
        with self.assertRaisesRegex(BundleError, "'duration_predictor_brisk' inputs"):
            self._check(_timed(also=other_inputs))

        def no_file(manifest):
            manifest["components"]["duration_predictor_brisk"]["artifacts"]["onnx"]["path"] = "onnx/duration_predictor_brisk.onnx"
        with self.assertRaisesRegex(BundleError, "'duration_predictor_brisk' has no onnx artifact"):
            self._check(_timed(also=no_file))


class TimingStyleEngineTest(unittest.TestCase):
    def test_a_request_names_a_style_of_the_bundle_or_its_default(self):
        engine = _engine()
        self.assertEqual((engine.timing_default, engine.timing_styles), ("steady", dict(steady="duration_predictor", brisk="duration_predictor_brisk")))
        for name in (None, "", "default", " Default ", "steady", "STEADY"):
            self.assertEqual(engine.timing_style(name), ("steady", "duration_predictor"))
        for name in ("brisk", " Brisk "):
            self.assertEqual(engine.timing_style(name), ("brisk", "duration_predictor_brisk"))
        with self.assertRaisesRegex(ValueError, r"Unknown timing style 'quick'; this bundle has steady, brisk \(default: steady\)"):
            engine.timing_style("quick")

    def test_a_request_that_names_no_style_speaks_as_a_bundle_without_the_block(self):
        plain = _engine(styles=False)
        first = _stream(plain)
        self.assertGreater(len(first), 2)                                  # several targets
        for options in ({}, dict(timing_style="default"), dict(timing_style="steady")):
            styled = _engine()
            second = _stream(styled, **options)
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a.audio, b.audio)
                self.assertEqual(b.metadata["timing_style"], "steady")
                self.assertEqual(a.metadata, {k: v for k, v in b.metadata.items() if k not in ("timing_style", "first_audio_ms")}
                                 | dict(first_audio_ms=a.metadata["first_audio_ms"]))
            _same_calls(self, plain, styled)
            self.assertFalse(_calls(styled, "duration_predictor_"))

    def test_a_style_times_the_speech_with_its_own_graph(self):
        # The style's graph gives two frames a phone: the request is the plain bundle's, spoken with a graph that does.
        twice, styled = _engine(2.0, styles=False), _engine(1.0)
        want, got = _stream(twice), _stream(styled, timing_style="brisk")
        self.assertEqual(len(want), len(got))
        for a, b in zip(want, got):
            np.testing.assert_array_equal(a.audio, b.audio)
            self.assertEqual((a.metadata["phones"], a.metadata["durations"]), (b.metadata["phones"], b.metadata["durations"]))
            self.assertEqual(b.metadata["timing_style"], "brisk")
        _same_calls(self, twice, styled, renamed=dict(duration_predictor="duration_predictor_brisk"))
        self.assertTrue(_calls(styled, "duration_predictor_brisk"))
        self.assertFalse([c for c in styled._fake.calls if c["name"] == "duration_predictor"])
        slower = _stream(_engine(1.0))
        self.assertNotEqual([e.metadata["durations"] for e in slower], [e.metadata["durations"] for e in got])

    def test_a_target_without_given_durations_is_timed_by_the_style(self):
        engine, sentence = _engine(), _sentence()
        args = dict(voice=0, language=0, delivery=DELIVERY)
        self.assertEqual(engine.durations(sentence, **args, timing_style="brisk"), [2 * frames for frames in engine.durations(sentence, **args)])
        spoken = dict(voice="scylla", language="en_us", delivery=DELIVERY, steps=1)
        plain = engine.synthesize_sentence(sentence, rng=np.random.default_rng(0), **spoken)
        brisk = engine.synthesize_sentence(sentence, rng=np.random.default_rng(0), timing_style="brisk", **spoken)
        self.assertEqual(brisk.durations, [2 * frames for frames in plain.durations])

    def test_another_speech_style_is_timed_by_the_same_graph(self):
        engine = _engine()
        event = _stream(engine, "wow wow wow.", style="rap", timing_style="brisk")[0]
        timed = [c for c in engine._fake.calls if c["name"].startswith("duration_predictor")]
        self.assertEqual({c["name"] for c in timed}, {"duration_predictor_brisk"})
        self.assertEqual({int(c["style_id"][0]) for c in timed}, {9})      # the rap row, as on the default graph
        self.assertEqual(event.metadata["timing_style"], "brisk")

    def test_a_style_the_bundle_does_not_have_is_refused_before_anything_is_spoken(self):
        engine = _engine()
        with self.assertRaisesRegex(ValueError, "Unknown timing style 'quick'; this bundle has steady, brisk"):
            _stream(engine, timing_style="quick")
        self.assertFalse(engine._fake.calls)

    def test_a_bundle_without_the_block_refuses_any_named_style(self):
        engine = _engine(styles=False)
        self.assertEqual((engine.timing_default, engine.timing_styles), (None, {}))
        for name in (None, "", "default", " DEFAULT"):
            self.assertEqual(engine.timing_style(name), (None, "duration_predictor"))
        for name in ("brisk", "steady", "spoken"):
            with self.assertRaisesRegex(ValueError, "declares no timing styles"):
                engine.timing_style(name)
            with self.assertRaisesRegex(ValueError, "declares no timing styles"):
                _stream(engine, timing_style=name)
        self.assertFalse(engine._fake.calls)
        first, again = _stream(_engine(styles=False)), _stream(_engine(styles=False), timing_style="default")
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a.audio, b.audio)
            self.assertNotIn("timing_style", a.metadata)
            self.assertNotIn("timing_style", b.metadata)

    def test_narrower_duration_graphs_are_the_default_styles(self):
        def narrow(manifest):
            manifest["controls"]["span_buckets"] = [dict(NARROW)]
        engine = _engine(mutate=_timed(graphs=("duration_predictor_brisk", "duration_predictor_32"), also=narrow))
        widths = lambda: {(c["name"], c["span_phone_ids"].shape[1]) for c in engine._fake.calls if c["name"].startswith("duration_predictor")}  # noqa: E731
        default = _stream(engine, "hello bob wow.")
        self.assertEqual(widths(), {("duration_predictor_32", 32)})        # the text's spans fit the narrower graph
        engine._fake.calls.clear()
        brisk = _stream(engine, "hello bob wow.", timing_style="brisk")
        self.assertEqual(widths(), {("duration_predictor_brisk", 64)})     # the style's one graph, at the full span width
        engine._fake.calls.clear()
        _stream(engine)                                                    # a longer text: wider spans take the full graph
        self.assertEqual(widths(), {("duration_predictor_32", 32), ("duration_predictor", 64)})
        self.assertNotEqual([e.metadata["durations"] for e in default], [e.metadata["durations"] for e in brisk])


class V4TimingTest(unittest.TestCase):
    def _engine(self):
        tmp = tempfile.TemporaryDirectory()
        graphs = _FakeGraphs(1.0)
        engine = Engine(_fake_bundle(Path(tmp.name), v4=True), session_factory=graphs.factory)
        engine._fake, engine._tmp = graphs, tmp
        return engine

    def test_a_v4_bundle_has_one_timing_and_speaks_as_before(self):
        first, again = self._engine(), self._engine()
        self.assertEqual((first.timing_default, first.timing_styles, first.timing_style(None)), (None, {}, (None, "duration_predictor")))
        a, b = _stream(first, "hello wow."), _stream(again, "hello wow.", timing_style="default")
        self.assertTrue(a and len(a) == len(b))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.audio, y.audio)
            self.assertNotIn("timing_style", x.metadata)
        _same_calls(self, first, again)
        with self.assertRaisesRegex(ValueError, "declares no timing styles"):
            _stream(first, "hello wow.", timing_style="brisk")
        runtime = ScyllasBandRuntime(first, bundle_dir=first.bundle_dir, backend="onnx")
        self.assertEqual((runtime.timing_styles(), runtime.default_timing_style()), ([], None))
        self.assertNotIn("timing_styles", runtime.runtime_status())
        result = runtime.synthesize(SynthesisRequest(text="hello wow.", voice_id="scylla", seed=1, steps=1))
        self.assertNotIn("timing_style", result.metadata)


class TimingStyleRequestTest(unittest.TestCase):
    def test_requests_and_the_command_line_carry_the_style(self):
        engine = _engine()
        runtime = ScyllasBandRuntime(engine, bundle_dir=engine.bundle_dir, backend="onnx")
        self.assertEqual((runtime.timing_styles(), runtime.default_timing_style()), (["steady", "brisk"], "steady"))
        self.assertEqual(runtime.runtime_status()["timing_styles"], dict(default="steady", styles=["steady", "brisk"]))
        self.assertEqual(runtime.stream_options().timing_style, "steady")
        self.assertEqual(runtime.stream_options(timing_style=" Brisk").timing_style, "brisk")
        with self.assertRaisesRegex(ValueError, "Unknown timing style 'quick'"):
            runtime.stream_options(timing_style="quick")
        request = dict(text="hello bob wow.", voice_id="scylla", seed=1, steps=1)
        default = runtime.synthesize(SynthesisRequest(**request))
        named = runtime.synthesize(SynthesisRequest(**request, timing_style="default"))
        brisk = runtime.synthesize(SynthesisRequest(**request, timing_style="brisk"))
        np.testing.assert_array_equal(default.audio, named.audio)
        self.assertEqual((default.metadata["timing_style"], named.metadata["timing_style"], brisk.metadata["timing_style"]), ("steady", "steady", "brisk"))
        self.assertEqual((default.metadata["chunks"][0]["timing_style"], brisk.metadata["chunks"][0]["timing_style"]), ("steady", "brisk"))
        self.assertGreater(brisk.audio.size, default.audio.size)           # two frames a phone
        rendered = runtime.render_records([dict(text="hello bob wow.", voice="scylla")], seed=1, steps=1, timing_style="brisk")
        np.testing.assert_array_equal(rendered.audio, brisk.audio)
        self.assertEqual(rendered.metadata["timing_style"], "brisk")
        with self.assertRaisesRegex(ValueError, "Unknown timing style 'quick'"):
            runtime.synthesize(SynthesisRequest(**request, timing_style="quick"))

    def test_a_bundle_without_styles_takes_only_the_default(self):
        engine = _engine(styles=False)
        runtime = ScyllasBandRuntime(engine, bundle_dir=engine.bundle_dir, backend="onnx")
        self.assertEqual((runtime.timing_styles(), runtime.default_timing_style()), ([], None))
        self.assertNotIn("timing_styles", runtime.runtime_status())
        self.assertIsNone(runtime.stream_options(timing_style="default").timing_style)
        request = dict(text="hello bob wow.", voice_id="scylla", seed=1, steps=1)
        result = runtime.synthesize(SynthesisRequest(**request, timing_style="default"))
        self.assertNotIn("timing_style", result.metadata)
        self.assertNotIn("timing_style", result.metadata["chunks"][0])
        with self.assertRaisesRegex(ValueError, "declares no timing styles"):
            runtime.synthesize(SynthesisRequest(**request, timing_style="brisk"))

    def test_the_command_line_names_a_style(self):
        parser = build_parser()
        for command in ("speak", "group-speak", "stream"):
            self.assertEqual(_options(parser.parse_args([command, "hi", "--timing-style", "brisk"]))["timing_style"], "brisk")
            self.assertIsNone(_options(parser.parse_args([command, "hi"]))["timing_style"])


class NativeTimingStyleTest(unittest.TestCase):
    def _runtime(self, minor: int, info: dict):
        runtime = native.NativeRuntime.__new__(native.NativeRuntime)
        runtime.library = SimpleNamespace(has_timing_styles=minor >= 5, path="libscyllasband_native.so", version=f"3.{minor}.0")
        runtime.info = info
        return runtime

    def test_a_named_style_needs_a_library_with_the_setting(self):
        listed = dict(timing_styles=dict(default="steady", styles=["steady", "brisk"]))
        current, earlier = self._runtime(5, listed), self._runtime(4, {})
        self.assertEqual((current.timing_styles(), current.default_timing_style()), (["steady", "brisk"], "steady"))
        self.assertEqual((earlier.timing_styles(), earlier.default_timing_style()), ([], None))
        for runtime in (current, earlier):
            for name in (None, "", "default", " Default "):
                self.assertIsNone(runtime._timing_style(name))
        self.assertEqual(current._timing_style(" Brisk"), b"brisk")
        with self.assertRaisesRegex(ValueError, "ABI 3.4.0, which times speech one way; timing style brisk needs ABI 3.5"):
            earlier._timing_style("brisk")
        with self.assertRaisesRegex(ValueError, "NUL"):
            current._timing_style("bri\x00sk")


if __name__ == "__main__":
    unittest.main()
