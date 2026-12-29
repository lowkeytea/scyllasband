"""Bundle contract: what a Scylla's Band model bundle must contain for this runtime.

Five graph contracts are accepted:

- ``scyllasband_measured_controls_v3``: the spoken model. The flow (``vector_estimator[_N]``) takes ``VECTOR_INPUTS``.
- ``scyllasband_measured_controls_v4``: the same graphs plus singing. The flow takes ``VECTOR_INPUTS_V4``, which adds the
  ``delivery_mode_id`` input (0 spoken, 1 sung, 2 rap, 3 ballad; ``controls.delivery_modes``), and each bucket may name an
  optional second decoder ``vocoder_bigvgan[_N]`` with the vocoder's inputs (``controls.decoders``).
- ``scyllasband_measured_controls_v5`` (also written ``..._v5_1``): identity vectors and style rows. The duration, pitch and flow
  graphs take the voice's identity vector (the ``voice_identity`` asset) and a style row: ``style_id`` on the duration
  graph, ``delivery_mode_id`` on the pitch and flow graphs. The rows are the bundle's own table
  (``controls.delivery_modes.ids``); ``controls.delivery_modes.duration_styles_trained`` (and ``pitch_styles_trained``)
  list the ones speech may use, ``controls_absent.styles`` those of them that take neither intensity nor pace.
  The pitch graphs also take the contour rendered so far as a prefix. A bucket may name any decoder that
  ``controls.decoders`` declares.
- ``scyllasband_measured_controls_v5_2``: the v5 contract with a decoder that takes pitch and noise. The flow takes one more
  input, ``expanded_contour`` (f32 [1, frames, 3]: zeros for speech; for a sung target the pitch contour beside the score,
  or zeros), and the vocoder graphs take ``VOCODER_INPUTS_V5_2``: the latents and their mask, ``f0`` (Hz, one value per
  256-sample block, two per latent frame) and ``noise`` (unit normal, one value per output sample). The runtime prepares
  ``f0`` as ``controls.decoders.<name>.f0`` states. Beside the graphs, such a bundle may declare (each applies only where
  it is declared):

  - ``controls.delivery_modes.flow_ids`` {style: row}: the rows the flow graph takes, where they differ from ``ids`` (the
    rows of the duration and pitch graphs); a style listed there alone (the sung row) is the flow's only;
  - ``controls.creak_rule`` {default, target, min_median_st, sonorant_chars, styles}: unvoiced stretches inside vowels of
    a spoken pitch contour are shortened before the flow sees it; a request can turn it on or off. Two optional parts:
    ``statement_end`` {skip: "last_stretch", ends: [end tokens]}: the frames of the last vowel or sonorant stretch in front
    of each of those tokens keep their sampled flags, and the rule measures and shortens the remaining vowel and sonorant
    frames only; ``applies`` {by: "voice", voices: [...]}: the rule runs for the voices listed and for no other, in place
    of the ``min_median_st`` test;
  - ``controls.pitch.start_noise`` {slow_scale, slow_seconds}: for each spoken target, the pitch row of the noise the pitch
    graph starts from has its parts slower than ``slow_seconds`` multiplied by ``slow_scale`` (0 or more; 1 or no key: the
    noise as drawn). The voicing row, the flow's and the decoder's noise, and a target sung from a score are as before, and
    a seed gives the same take every time;
  - ``controls.edge_silence`` {default, styles, ramp_samples}: in those styles the audio before a request's first
    sounding phone and after its last one is faded to silence; a request can turn it on or off;
  - ``controls.timing_styles`` {default, styles: {name: {duration_predictor: component}}}: timing styles. Each style is
    one duration graph of the bundle, with the duration graph's inputs, and a request may name the style that times its
    speech; every other graph is the same for all styles. The default style's graph is ``duration_predictor``, so a
    request that names no style, and a runtime that does not read the key, speak as before. Narrower duration graphs
    (``controls.span_buckets``) are the default style's: another style runs its own graph at the full span width;
  - ``controls.delivery.duration_pace_default`` {mode: "absent"}: when the pace of a request is 0, the duration graph
    takes the pace slot (delivery slot 1) as absent, value 0; the pitch and flow graphs take the delivery unchanged.
    With ``scale`` {per_unit} beside that mode, the duration graph takes the pace slot as absent at every pace, and the
    frames it predicts for every phone but ``<sil>`` are multiplied by exp(per_unit x pace) before rounding (a spoken
    phone keeps at least one frame; pauses follow ``controls.pace_pauses`` as before); the pitch and flow graphs take
    the delivery unchanged. With ``uncontrolled_styles: true`` inside ``scale``, a request in a style of
    ``controls_absent.styles`` may give a pace: it is applied as the same scale of the style's durations (speech and
    pauses) and reaches no graph, whose slots stay absent; intensity is still not taken. The ``speed`` of a request is
    a separate factor: the predicted frames are multiplied by 1 / speed and by the pace's scale together, then rounded
    once. A runtime that does not read ``scale`` treats the key as mode "absent" alone;
  - ``controls.delivery.intensity_scale`` {default, voices: {voice: scale}}: the intensity of a request, after its range
    and the voice's default, is multiplied by the voice's scale (``default`` for a voice not listed, 1 when that is not
    given) before it is clipped and packed for the graphs; ranges, defaults and requests keep their own units;
  - under ``controls.delivery_modes.singing``: ``guidance_enabled`` (false: no guidance), ``pitch_model`` (a pitch graph
    per bucket that samples the contour of a phrase sung from the score; its inputs, sampler and packing), and the
    planning rules ``timing``, ``phrase_room``, ``phrase_fade``, ``gap_marks``, ``diction``, ``consonant_fit`` and
    ``beat_shift`` (:func:`scyllasband.singing.sung_rules`).
- ``scyllasband_measured_controls_v5_3``: the v5_2 contract (same graphs and inputs, every key above) for a model trained
  with non-verbal marks. Such a bundle must declare ``controls.nonverbal_marks`` {marker: {token}, long: {token}, words,
  long_words, languages, enabled, default}: in front of the phones of every typed word of ``words`` the phone sequence
  gets the marker token, and after it the long token when the word is one of ``long_words``. A word is compared on its
  ASCII letters alone, lower case ("Uh-huh" is ``uhhuh``; each word of "ha ha" is marked on its own), as the text reaches
  the G2P (after the spelling rules for non-verbal words). Both tokens are in the phone vocabulary, own no frames, are
  not spoken phones and count as context phones; a marked word is one word group, and its word start is its first phone
  after the marks. The flow and pitch graphs see a mark as a modifier-event bit (each mark has its own bit, in the order
  of the vocabulary ids; ``marker.modifier_bit`` and ``long.modifier_bit``, where given, must be those) on the frames of
  the phones from the mark to the next ``<...>`` token. ``languages`` limits the marks to those languages ("en" covers
  "en_us" and "en_gb"; not given: every language); ``enabled`` false or a ``default`` other than "typed" turns them off.
  Sung lyrics take no marks.

``CONTRACT_VERSION`` stays ``1.0.0``: it names the manifest layout (assets, components, buckets, controls), which v4 bundles
keep; what changed is the graph contract, which the manifest declares separately and the runtime reads per bundle. A v3
bundle runs exactly as before (the mode input is never fed); a v4 bundle is always fed the mode input, 0 for speech.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

CONTRACT_VERSION = "1.0.0"
GRAPH_CONTRACT = "scyllasband_measured_controls_v3"
GRAPH_CONTRACT_V4 = "scyllasband_measured_controls_v4"
GRAPH_CONTRACT_V5 = "scyllasband_measured_controls_v5"
GRAPH_CONTRACT_V5_2 = "scyllasband_measured_controls_v5_2"   # v5 with a decoder that takes pitch and noise
GRAPH_CONTRACT_V5_3 = "scyllasband_measured_controls_v5_3"   # v5_2 for a model trained with non-verbal marks
GRAPH_CONTRACTS_V5 = (GRAPH_CONTRACT_V5, "scyllasband_measured_controls_v5_1")   # one contract under either name
# The contracts whose decoder takes pitch and noise and whose flow takes the sung contour.
GRAPH_CONTRACTS_V5_2 = (GRAPH_CONTRACT_V5_2, GRAPH_CONTRACT_V5_3)
# Every contract with the v5 tables (identity vectors, style rows, the pitch prefix, pause marks).
GRAPH_CONTRACTS_V5_FAMILY = (*GRAPH_CONTRACTS_V5, *GRAPH_CONTRACTS_V5_2)
GRAPH_CONTRACTS = (GRAPH_CONTRACT, GRAPH_CONTRACT_V4, *GRAPH_CONTRACTS_V5_FAMILY)
DURATION_INPUTS = ("span_phone_ids", "span_segment_ids", "span_mask", "voice_id", "language_id", "delivery_values", "delivery_present")
CONTEXT_INPUTS = ("span_context_phone_ids", "span_context_segment_ids", "span_context_mask")
EVENT_INPUTS = ("expanded_boundary_event_ids", "expanded_modifier_event_ids", "expanded_phone_phase", "expanded_phone_log_duration",
                "expanded_sentence_type_ids")
VECTOR_INPUTS = ("noise", "time", "expanded_phone_ids", "voice_id", "language_id", "delivery_values", "delivery_present", "latent_mask",
                 "span_context_hidden", "prefix_latents", "prefix_mask", *EVENT_INPUTS, "expanded_melody")
DELIVERY_MODE_INPUT = "delivery_mode_id"
VECTOR_INPUTS_V4 = (*VECTOR_INPUTS, DELIVERY_MODE_INPUT)
PITCH_INPUTS = ("noise", "time", "expanded_phone_ids", "voice_id", "language_id", "delivery_values", "delivery_present", "latent_mask",
                "span_context_hidden", *EVENT_INPUTS)
# v5: the duration, pitch and flow graphs take the voice's identity vector (``identity_reference``
# f32 [1, dim], from the bundle's ``voice_identity`` asset) and a style row (int64 [1]: ``style_id`` on the duration graph,
# ``delivery_mode_id`` on the pitch and flow graphs), and the pitch graphs take the contour rendered so far as a prefix
# (``prefix_latents`` f32 [1, 2, frames], ``prefix_mask`` bool [1, frames]).
IDENTITY_INPUT = "identity_reference"
STYLE_INPUT = "style_id"
DURATION_INPUTS_V5 = (*DURATION_INPUTS, IDENTITY_INPUT, STYLE_INPUT)
VECTOR_INPUTS_V5 = (*VECTOR_INPUTS, IDENTITY_INPUT, DELIVERY_MODE_INPUT)
PITCH_INPUTS_V5 = (*PITCH_INPUTS, "prefix_latents", "prefix_mask", IDENTITY_INPUT, DELIVERY_MODE_INPUT)
VOCODER_INPUTS = ("latents", "latent_mask", "voice_id", "language_id", "emotion_id")
# v5_2: the flow also takes the sung pitch contour (``expanded_contour`` f32 [1, frames, 3]; zeros for speech), and the
# decoder takes pitch and noise (``f0`` f32 [1, 2 * frames] in Hz, ``noise`` f32 [1, frames * 512]) instead of the three ids.
CONTOUR_INPUT = "expanded_contour"
VECTOR_INPUTS_V5_2 = (*VECTOR_INPUTS_V5, CONTOUR_INPUT)
VOCODER_INPUTS_V5_2 = ("latents", "latent_mask", "f0", "noise")
COMPONENT_INPUTS = {"g2p": ("text",), "duration_predictor": DURATION_INPUTS, "vector_context_encoder": CONTEXT_INPUTS,
                    "pitch_context_encoder": CONTEXT_INPUTS}
OPTIONAL_BUCKET_COMPONENTS = {"vocoder_bigvgan": VOCODER_INPUTS}   # bucket key -> inputs; validated only when a bucket names one
TIMING_GRAPH = "duration_predictor"   # the duration graph: the default timing style's, and the key a style names its own under
DEFAULT_TIMING = "default"            # what a request says for the bundle's default timing style; no style may take the name
REQUIRED_ASSETS = ("phone_vocab", "voice_index", "language_index", "g2p_config", "g2p_tokenizer", "g2p_language_map")
BACKEND_FORMATS = {"onnx": "onnx", "litert": "litert", "coreml": "coreml", "coreai": "coreai"}


class BundleError(ValueError):
    pass


def load_manifest(bundle_dir: str | Path) -> dict[str, Any]:
    path = Path(bundle_dir) / "manifest.json"
    if not path.is_file():
        raise BundleError(f"No manifest.json in {bundle_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def vector_inputs(graph_contract: str | None) -> tuple[str, ...]:
    """The flow's inputs under a graph contract: v4 adds the delivery mode id (v3 has none), v5 the identity vector, v5_2
    the sung contour."""
    if graph_contract in GRAPH_CONTRACTS_V5_2:
        return VECTOR_INPUTS_V5_2
    if graph_contract in GRAPH_CONTRACTS_V5_FAMILY:
        return VECTOR_INPUTS_V5
    return VECTOR_INPUTS_V4 if graph_contract == GRAPH_CONTRACT_V4 else VECTOR_INPUTS


def timing_styles(controls: Mapping[str, Any]) -> tuple[str | None, dict[str, str]]:
    """``controls.timing_styles``, where a bundle declares it: (its default style, {style: that style's duration graph}) in
    the manifest's order; (None, {}) for a bundle with one timing. A style's name is lower case and not "default", and the
    default style's graph is ``duration_predictor``: what a runtime that does not read the key runs."""
    block = controls.get("timing_styles")
    if block is None:
        return None, {}
    styles = block.get("styles") if isinstance(block, Mapping) else None
    graphs = ({name: spec.get(TIMING_GRAPH) if isinstance(spec, Mapping) else None for name, spec in styles.items()}
              if isinstance(styles, Mapping) else {})
    named = all(isinstance(name, str) and name and name == name.strip().lower() and name != DEFAULT_TIMING
                and isinstance(graph, str) and graph for name, graph in graphs.items())
    default = block.get("default") if graphs and named else None
    if (not isinstance(default, str) or graphs.get(default) != TIMING_GRAPH or block.get("component", TIMING_GRAPH) != TIMING_GRAPH):
        raise BundleError("Bundle controls.timing_styles must give styles {name: {duration_predictor: component}} under lower-case "
                          "names other than 'default', and a default among them whose graph is duration_predictor")
    return default, {str(name): str(graph) for name, graph in graphs.items()}


def validate_bundle_layout(bundle_dir: str | Path) -> dict[str, Any]:
    """Raise BundleError when the bundle cannot run on this runtime; return a short summary otherwise."""
    bundle_dir = Path(bundle_dir)
    manifest = load_manifest(bundle_dir)
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise BundleError(f"Bundle contract_version {manifest.get('contract_version')!r} != {CONTRACT_VERSION!r}")
    controls = manifest.get("controls") or {}
    graph_contract = controls.get("graph_input_contract")
    if graph_contract not in GRAPH_CONTRACTS:   # v2 bundles: use a runtime from before v3
        raise BundleError(f"Bundle graph contract {graph_contract!r} is not supported by this runtime "
                          f"(expected one of {', '.join(GRAPH_CONTRACTS)}). Download the current model: python -m scyllasband download --yes")
    for key in REQUIRED_ASSETS:
        rel = (manifest.get("assets") or {}).get(key)
        if not rel or not (bundle_dir / rel).is_file():
            raise BundleError(f"Bundle asset {key!r} is missing ({rel})")
    components = manifest.get("components") or {}
    buckets = (controls.get("target_buckets") or {}).get("buckets") or []
    if not buckets:
        raise BundleError("Bundle declares no latent-frame buckets")
    expected = dict(COMPONENT_INPUTS)
    v5 = graph_contract in GRAPH_CONTRACTS_V5_FAMILY
    vocoder_inputs = VOCODER_INPUTS_V5_2 if graph_contract in GRAPH_CONTRACTS_V5_2 else VOCODER_INPUTS
    optional_keys = dict(OPTIONAL_BUCKET_COMPONENTS)
    if v5:
        expected["duration_predictor"] = DURATION_INPUTS_V5
        _validate_v5(bundle_dir, manifest)
        if graph_contract in GRAPH_CONTRACTS_V5_2:
            _validate_v5_2(manifest)
        _validate_nonverbal_marks(bundle_dir, manifest, required=graph_contract == GRAPH_CONTRACT_V5_3)
        # Any decoder the manifest declares may be named by a bucket under its component's base name.
        for spec in (controls.get("decoders") or {}).values():
            if str(spec.get("component") or "vocoder") != "vocoder":
                optional_keys[str(spec["component"])] = vocoder_inputs
    # A timing style's graph (controls.timing_styles) is a duration graph: its inputs, and an artifact for every backend.
    for graph in timing_styles(controls)[1].values():
        expected[graph] = expected[TIMING_GRAPH]
    optional: dict[str, tuple[str, ...]] = {}
    # A speech decoder that declares a window (controls.decoders.<name>.window) decodes every length through its window's
    # graph, so a bucket may leave it out; at least one bucket names it.
    windowed = any(spec.get("component", "vocoder") == "vocoder" and int((spec.get("window") or {}).get("frames", 0)) > 0
                   for spec in (controls.get("decoders") or {}).values())
    if windowed and not any(bucket.get("vocoder") for bucket in buckets):
        raise BundleError("Bundle buckets name no vocoder (a windowed decoder needs its window's bucket)")
    for bucket in buckets:
        expected[str(bucket["vector_estimator"])] = vector_inputs(graph_contract)
        expected[str(bucket["pitch_estimator"])] = PITCH_INPUTS_V5 if v5 else PITCH_INPUTS
        if not bucket.get("vocoder") and not windowed:
            raise BundleError(f"Bundle bucket of {bucket.get('latent_frames')} frames names no vocoder")
        if bucket.get("vocoder"):
            expected[str(bucket["vocoder"])] = vocoder_inputs
        for key, inputs in optional_keys.items():
            if bucket.get(key):
                optional[str(bucket[key])] = inputs
    backends = sorted({fmt for spec in components.values() for fmt in (spec.get("artifacts") or {}) if fmt in BACKEND_FORMATS})
    if not backends:
        raise BundleError(f"Bundle components declare no {', '.join(BACKEND_FORMATS)} artifacts")
    for name, inputs in expected.items():
        spec = components.get(name)
        if spec is None:
            raise BundleError(f"Bundle component {name!r} is missing")
        if tuple(spec.get("inputs") or ()) != inputs:
            raise BundleError(f"Bundle component {name!r} inputs {spec.get('inputs')} differ from the contract {list(inputs)}")
        for backend in backends:
            artifact = (spec.get("artifacts") or {}).get(backend)
            if not artifact or not (bundle_dir / artifact["path"]).exists():   # Core ML/Core AI assets are directories
                raise BundleError(f"Bundle component {name!r} has no {backend} artifact at {artifact and artifact.get('path')}")
    # An optional component (a second decoder) need not exist for every backend; the artifacts it declares must be there.
    for name, inputs in optional.items():
        spec = components.get(name)
        if spec is None:
            raise BundleError(f"Bundle component {name!r} is named by a bucket but missing")
        if tuple(spec.get("inputs") or ()) != inputs:
            raise BundleError(f"Bundle component {name!r} inputs {spec.get('inputs')} differ from the contract {list(inputs)}")
        for backend, artifact in (spec.get("artifacts") or {}).items():
            if backend in BACKEND_FORMATS and not (bundle_dir / artifact["path"]).exists():
                raise BundleError(f"Bundle component {name!r} has no {backend} artifact at {artifact.get('path')}")
    voices = manifest.get("voices") or []
    if not voices or any(not v.get("languages") for v in voices):
        raise BundleError("Bundle voices must each declare their languages")
    _validate_start_noise(controls)
    return dict(bundle_dir=str(bundle_dir), backends=backends, voices=[v["id"] for v in voices],
                buckets=sorted(int(b["latent_frames"]) for b in buckets), release=_release(controls), graph_contract=graph_contract,
                singing=bool((controls.get("delivery_modes") or {}).get("enabled")))


def _validate_start_noise(controls: Mapping[str, Any]) -> None:
    """``controls.pitch.start_noise``, where a bundle declares it: both of its numbers, in their ranges."""
    pitch = controls.get("pitch")
    start = pitch.get("start_noise") if isinstance(pitch, Mapping) else None
    if start is None:
        return
    number = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)   # noqa: E731
    if (not isinstance(start, Mapping) or not number(start.get("slow_scale")) or not number(start.get("slow_seconds"))
            or start["slow_scale"] < 0.0 or start["slow_seconds"] <= 0.0):
        raise BundleError("Bundle controls.pitch.start_noise must give slow_scale (0 or more) and slow_seconds (above 0)")


def _validate_v5(bundle_dir: Path, manifest: Mapping[str, Any]) -> None:
    """What a v5 bundle declares beside its graphs: an identity vector for every voice, the style table with the rows
    speech may use, and the pause mark it asks for."""
    controls, assets = manifest.get("controls") or {}, manifest.get("assets") or {}
    rel = assets.get("voice_identity")
    if not rel or not (bundle_dir / rel).is_file():
        raise BundleError(f"Bundle asset 'voice_identity' is missing ({rel})")
    table = json.loads((bundle_dir / rel).read_text(encoding="utf-8"))
    try:
        dim, vectors = int(table["dim"]), dict(table["voices"])
    except (KeyError, TypeError, ValueError):
        raise BundleError("Bundle asset 'voice_identity' must hold dim and voices {voice: vector}") from None
    for voice in manifest.get("voices") or []:
        if len(vectors.get(voice.get("id")) or ()) != dim:
            raise BundleError(f"Bundle asset 'voice_identity' has no {dim}-value vector for voice {voice.get('id')!r}")
    modes = controls.get("delivery_modes") or {}
    ids = modes.get("ids") if modes.get("enabled") else None
    if not isinstance(ids, Mapping) or "spoken" not in ids:
        raise BundleError("A bundle under this graph contract must enable controls.delivery_modes and give its style rows (ids) with a 'spoken' row")
    trained = modes.get("duration_styles_trained")
    if not isinstance(trained, list) or "spoken" not in trained or any(style not in ids for style in trained):
        raise BundleError("A bundle under this graph contract must list the styles its duration graph was trained on "
                          "(controls.delivery_modes.duration_styles_trained: rows of ids, 'spoken' among them)")
    marks = controls.get("pause_marks")
    if not isinstance(marks, Mapping) or marks.get("default") not in ("all", "none"):
        raise BundleError("A bundle under this graph contract must state controls.pause_marks.default (all or none)")
    if marks["default"] == "all":
        vocab = json.loads((bundle_dir / assets["phone_vocab"]).read_text(encoding="utf-8"))
        if marks.get("token") not in dict(vocab.get("token_to_id", vocab)):
            raise BundleError(f"Bundle pause mark {marks.get('token')!r} is not in the phone vocabulary")


def _validate_v5_2(manifest: Mapping[str, Any]) -> None:
    """What a v5_2 bundle declares beside the v5 tables: the decoder behind its ``vocoder`` graphs, with the pitch and noise
    inputs, and, where it has one, a well-formed creak rule."""
    controls = manifest.get("controls") or {}
    decoders = controls.get("decoders")
    main = [name for name, spec in (decoders or {}).items() if str((spec or {}).get("component") or "vocoder") == "vocoder"]
    if len(main) != 1:
        raise BundleError("A bundle under this graph contract must declare the decoder behind its vocoder graphs "
                          "(one entry of controls.decoders with component 'vocoder')")
    if tuple(decoders[main[0]].get("inputs") or ()) != VOCODER_INPUTS_V5_2:
        raise BundleError(f"Bundle decoder {main[0]!r} must declare the inputs {list(VOCODER_INPUTS_V5_2)}")
    rule = controls.get("creak_rule")
    if rule is None:
        return
    try:
        target, floor = float(rule["target"]), float(rule["min_median_st"])
        well_formed = 0.0 < target < 1.0 and floor == floor and isinstance(rule["sonorant_chars"], str) and bool(rule["sonorant_chars"])
    except (KeyError, TypeError, ValueError):
        well_formed = False
    if not well_formed or not isinstance(rule.get("default"), bool):
        raise BundleError("Bundle controls.creak_rule must give default (true or false), target (between 0 and 1), min_median_st and "
                          "sonorant_chars")


def _validate_nonverbal_marks(bundle_dir: Path, manifest: Mapping[str, Any], *, required: bool) -> None:
    """``controls.nonverbal_marks`` where a bundle declares it (a v5_3 bundle must): both tokens in the phone vocabulary, a
    word list, and the long words among the words."""
    controls, assets = manifest.get("controls") or {}, manifest.get("assets") or {}
    marks = controls.get("nonverbal_marks")
    if marks is None:
        if required:
            raise BundleError("A bundle under this graph contract must declare controls.nonverbal_marks (marker.token, long.token, words)")
        return
    words = marks.get("words") if isinstance(marks, Mapping) else None
    if not isinstance(words, list) or not words or not isinstance(marks.get("long_words", []), list):
        raise BundleError("Bundle controls.nonverbal_marks must give marker.token, long.token and words (a list), and long_words as a list")
    vocab = json.loads((bundle_dir / assets["phone_vocab"]).read_text(encoding="utf-8"))
    vocab = dict(vocab.get("token_to_id", vocab))
    tokens = [(marks.get(key) or {}).get("token") if isinstance(marks.get(key), Mapping) else None for key in ("marker", "long")]
    if any(token not in vocab for token in tokens):
        raise BundleError(f"Bundle non-verbal marks {tokens[0]!r} and {tokens[1]!r} are not both in the phone vocabulary")
    if not set(marks.get("long_words", [])) <= set(words):
        raise BundleError("Bundle controls.nonverbal_marks.long_words must be among its words")


def _release(controls: Mapping[str, Any]) -> str | None:
    delivery = controls.get("delivery") or {}
    return delivery.get("release_id")
