# libscyllasband

`libscyllasband` is the native C++ runtime for Scylla's Band model bundles (graph contracts
`scyllasband_measured_controls_v3` and `_v4` with singing). It implements the same pipeline as the Python runtime and produces
the same durations, latents and audio for the same inputs. The public C ABI is `include/scyllasband.h`.

Each build links one graph runtime:

| Backend | Bundle | Download |
| --- | --- | --- |
| LiteRT 2.2 (default) | `scyllasband/models/litert` | `python -m scyllasband download --flavor litert` |
| ONNX Runtime 1.20+ | `scyllasband/models/onnx` | `python -m scyllasband download --flavor onnx` |
| Apple: Core AI (iOS/visionOS/macOS 27) and Core ML (iOS 18 / visionOS 2 / macOS 15) | `scyllasband/models/coreai`, `scyllasband/models/coreml` | `python -m scyllasband download --flavor coreai` (or `coreml`) |

`scyllasband_backend()` reports the linked runtime (`litert`, `onnx` or `apple`), and a runtime only opens bundles with
artifacts for it. The Apple build runs whichever of Core AI or Core ML the bundle is for; Core AI is weak-linked, so the
library still loads on systems without it.

On Apple bundles `ScyllasBandRuntimeOptions.accelerator` chooses where graphs run: `CPU`, `GPU`, `AUTO` (the bundle's
recommendation per graph, `controls.<backend>.compute_units`; the GPU for both release bundles) or `NEURAL_ENGINE` (the
graphs the bundle lists in `controls.<backend>.neural_engine_assets` run on the Neural Engine, the rest on the CPU). iOS
allows no GPU work from background apps, so apps that speak in the background use `NEURAL_ENGINE` (Core AI) or `CPU`.
`SCYLLASBAND_COMPUTE_UNITS` (e.g. `gpu,vector_estimator=ane`) overrides the recommendation used by `AUTO`.

## Pipeline

Text is normalized to its spoken form and split into paragraphs and sentences. The bundle G2P converts the
sentences to phones with word starts, and the sentences of a chain (the same voice, language and delivery) are
read as one stream of phones, as connected text. The stream is spoken as targets, each a span from one silence
to another. For each target:

1. the duration graph predicts frames for a 512-phone span of the target plus up to 180 context phones on
   each side from the neighbouring text, and the target's frames are rounded to integers, with pauses scaled
   by the requested pace (`controls.pace_pauses`) and the pause after a dash typed with no spaces around it held
   for at least 0.3 seconds;
2. per-frame phone ids and text events (punctuation, word starts, stress and length marks, phone phase,
   sentence type) are built;
3. the pitch predictor integrates noise to a pitch and voicing contour for those frames (its sampler and steps
   come from `controls.pitch`); the pitch shift is added, the voice's soft limit applied, and the contour becomes
   the flow's melody input;
4. the flow integrates noise to latents with Euler (default, 4 steps) or Heun steps in the smallest fitting
   latent-frame bucket, conditioned on the span, the melody and the last 96 latent frames already spoken;
5. the vocoder decodes the target with up to 48 frames of the preceding latents as left context, so
   consecutive targets form one continuous waveform with no inserted pauses or crossfades.

Every target is sized by its predicted durations to stay within the 64 to 420 latent frames (about 1.4 to 9
seconds) the model was trained on. The first target of a request ends at the first sentence end past the minimum,
so audio starts quickly (at a clause or between words only when the opening sentence is too long for one pass). Every later target reaches as far toward the maximum as the text
allows, ending at a sentence boundary, else at a clause, else between words. A paragraph ends a target once it
is long enough, a change of voice, language or delivery always does, and a short remainder is never left on its
own.

## C API

```c
#include "scyllasband.h"

ScyllasBandRuntimeOptions options = {0};
options.bundle_dir = "scyllasband/models/litert";
options.threads = 0;                                /* default */
options.accelerator = SCYLLASBAND_ACCELERATOR_CPU;  /* LiteRT: CPU, GPU or AUTO */

ScyllasBandRuntime* runtime = NULL;
if (scyllasband_runtime_create(&options, &runtime) != SCYLLASBAND_OK) {
    fprintf(stderr, "%s\n", scyllasband_last_error());
}

ScyllasBandRequest request;
scyllasband_request_init(&request);
request.text = "Did you really leave the gate open all night?";
request.voice_id = "scylla";
request.delivery = "intensity=1,pace=-0.5";   /* NULL: the voice's own delivery */
request.seed = 2027;
request.has_seed = 1;

ScyllasBandAudio audio = {0};
if (scyllasband_synthesize(runtime, &request, &audio) == SCYLLASBAND_OK) {
    /* audio.samples: audio.sample_count mono floats at audio.sample_rate (24000) */
}
scyllasband_audio_free(&audio);
scyllasband_runtime_destroy(runtime);
```

| Function | Purpose |
| --- | --- |
| `scyllasband_runtime_create` / `_destroy` | Load a bundle; reuse one runtime for every request. |
| `scyllasband_voices_json` | Backend, sample rate, release, voices with their languages, and the delivery ranges and per-voice defaults. |
| `scyllasband_warmup` | Load the graphs a short sentence needs before interactive use. |
| `scyllasband_plan_json` | The normalized sentence plan for a request, without synthesizing. |
| `scyllasband_synthesize` | One waveform plus JSON metadata (phones, durations, buckets, timings). |
| `scyllasband_synthesize_stream` | Plan, sentence-started, audio and done events, one sentence at a time. |
| `scyllasband_cancel` | Stop requests already issued on the runtime, from any thread. |

Request fields:

| Field | Meaning |
| --- | --- |
| `text`, `voice_id` | Required. |
| `language` | `NULL` or `en`: the voice's own English dialect; otherwise one of the voice's languages. |
| `delivery` | `NULL`/`default`, or `intensity=…,pace=…,pitch=…`: intensity (calm, negative, to intense, positive) and pace (slower to faster, words and pauses) in the voice's own standard deviations, pitch as a shift in semitones; each clamped into the bundle's ranges (−2 to 2 in the released model). Omitted controls take the voice's default. A target of fewer than four spoken phones (a lone "Yes.") gets the voice's own intensity and pace, as in training. |
| `speed` | A plain time stretch on top of pace; 1 is none. |
| `steps`, `sampler` | Flow steps (0: the bundle default, 4) and sampler (default: the bundle's, Euler). |
| `seed`, `has_seed` | Sentence *i* of the plan draws its noise from `seed + i`; without a seed every request differs. |
| `temperature` | Noise scale (1 = default). |
| `normalize_text` | Expand numbers, dates, times, currency, symbols and abbreviations before G2P. |

A runtime serializes its requests; use separate runtimes for concurrent synthesis. Stream callbacks run on
the calling thread and audio pointers are valid only during the callback; returning nonzero stops the
request. Errors return a status and set the thread-local `scyllasband_last_error()`.

### Records (ABI 3.1)

A records request speaks several voices, languages and deliveries in one go, as `group-speak` does:

```c
ScyllasBandRecordsRequest request;
scyllasband_records_request_init(&request);   /* sets struct_size, which every call checks */
request.records_json = "[{\"text\": \"Hello there.\", \"voice\": \"scylla\"},"
                       " {\"text\": \"It has been a while.\", \"voice\": \"ink\", \"language\": \"en_gb\", \"pace\": -0.5}]";
request.pause_ms = 250;
request.seed = 2027;
request.has_seed = 1;
scyllasband_synthesize_records_stream(runtime, &request, on_event, user_data);
```

| Function | Purpose |
| --- | --- |
| `scyllasband_records_request_init` | Defaults and `struct_size` for a `ScyllasBandRecordsRequest`. |
| `scyllasband_plan_records_json` | The sentence plan for the records, without synthesizing. |
| `scyllasband_synthesize_records_stream` | The records spoken target by target, with the same events as `scyllasband_synthesize_stream`. |

Each record is `{"text", "voice", "language"?, "delivery"?, "intensity"?, "pace"?, "pitch"?}`: the delivery as a
`control=value` string or a `{"intensity", "pace", "pitch"}` object, or the controls as fields, not both. Consecutive
records with the same voice, language and delivery form one chain, spoken continuously with the previous target's
acoustics as context; a record that changes any of the three starts a new chain, even when it has no text, and
`pause_ms` of silence opens every chain after the first (at the start of that target's audio). A chain that changes
only the delivery goes on from the one before it (the same voice and language, `pause_ms` 0): each keeps its own
delivery, while the surrounding text, the acoustics and the waveform carry across the change. Chunk *i* of the
whole plan, counted across records, draws its noise from `seed + i`. The rules and messages are the Python runtime's (`planner.plan_records`).

### Speech styles and the bundle's score styles (ABI 3.2)

`scyllasband_voices_json` lists the speech styles the bundle can speak in (`"speech_styles"`: `["spoken"]` on v4
bundles, more on the next model in training), and `scyllasband_synthesize_records_style_stream(runtime, &request,
style, on_event, user_data)` speaks the records in one of them; a style the bundle does not list is refused.
`scyllasband_synthesize_records_stream` and the 3.0.0 calls speak in the spoken style.
`scyllasband_score_parse_for(runtime, score_json, transpose, &out_json)` checks a score with the singing styles of the
runtime's bundle; `scyllasband_score_parse` has no runtime and knows the v4 styles.

| Function | Purpose |
| --- | --- |
| `scyllasband_synthesize_records_style_stream` | `scyllasband_synthesize_records_stream` in a speech style of the bundle. |
| `scyllasband_score_parse_for` | `scyllasband_score_parse` with the singing styles of the runtime's bundle. |

### Bundles under the `..._v5_2` graph contract

A bundle that declares `scyllasband_measured_controls_v5_2` has a decoder that takes pitch and noise
(`controls.decoders.<name>.inputs`: `latents`, `latent_mask`, `f0`, `noise`) and a flow that takes a contour input. The
library prepares the decoder's pitch from the contour each target was rendered with, as `controls.decoders.<name>.f0`
states, and draws its noise from the target's seed. Everything else applies only where the bundle declares it:
`controls.delivery_modes.flow_ids` (a style's own row on the flow graph), `controls.creak_rule`, `controls.edge_silence`,
and under `controls.delivery_modes.singing` the keys `guidance_enabled`, `pitch_model` (a pitch graph for singing from
the score), `timing`, `phrase_room`, `phrase_fade`, `gap_marks`, `diction`, `consonant_fit` and `beat_shift`.
Where a bundle declares `controls.delivery.duration_pace_default` with mode `absent`, a pace of 0 reaches the duration
graph as an absent pace slot, while the pitch and flow graphs take the delivery unchanged. Where that key also
carries a `scale` (`{"per_unit": ...}`), the duration graph takes the pace slot as absent at every pace, and the frames it
predicts for speech are multiplied by exp(`per_unit` x pace) before rounding; pauses follow `controls.pace_pauses` as
before. With `"uncontrolled_styles": true` inside `scale`, a request in a style listed under
`speech_styles_without_controls` may give a pace: it scales that style's durations in the same way and reaches no graph,
and intensity is still refused. `scyllasband_voices_json` lists the styles that take a pace as `speech_styles_with_pace`. `speed` is a separate factor on every style: the predicted frames are multiplied by
1 / speed and by the pace's scale together, then rounded.
Where a bundle declares `controls.delivery.intensity_scale` (`default` and per-voice `voices`), a request's intensity is
multiplied by the voice's scale on its way to the graphs; the ranges and defaults that `scyllasband_voices_json` reports,
and the delivery a request gives, keep their own units.
A bundle that declares `scyllasband_measured_controls_v5_3` has the same graphs and keys and also
`controls.nonverbal_marks`: in front of the phones of each typed word of its `words` list ("oh", "ugh", "hmm", each word
of "ha ha") the phone sequence gets the bundle's marker token, followed by its long token for a word of `long_words`
("ohh"). Words are compared on their letters alone, lower case, as the text reaches the G2P. The two tokens own no
frames and are not counted as spoken phones; the flow and pitch graphs see them as modifier-event bits on the frames of
the marked word. `languages` limits the marks to those languages, and sung lyrics take none. Spellings outside the list
(a stretched "ohhhh") are read as ordinary words.
`scyllasband/contract.py` describes each key. Bundles under the earlier contracts are read and rendered as before.

A decoder that takes pitch and noise can also decode in windows (`controls.decoders.<name>.window`, as for BigVGAN
under Singing below). The sequence's noise is drawn once and each window gets its slice. The decoder accumulates its
harmonic phase from the start of each call, so each window's first block of pitch, which lies in the window's context and
is not kept, is set to carry the sequence's phase in (`carried_phase_block`); the cuts are then continuous. The decoder's
latent front normalizes over the frames of each call, so windows render within about 50 dB of one whole decode on speech
(log-mel distance 0.002). With a 256-frame window and 16 frames of context, the 71 s example song keeps one decoder graph
instead of one per bucket: on a Mac it peaks at 428 MB instead of 661 MB with Core ML on the GPU (5 % slower), and speech
at 376 MB instead of 454 MB. A bundle may name such a decoder at its window's bucket only: its buckets then leave
`vocoder` out, and the decoder decodes every length through the window's graph.

A decoder that takes pitch and noise renders the last ~20 ms of every decode with a burst of noise, while the same
samples decoded with frames after them are clean. Speech targets are joined around it: the last 40 ms of each target are
held back, the next target's decode renders them again as the end of its left context, the held samples cross into that
render over 20 ms (equal power) and the render plays for the rest; the last 20 ms of a passage fade out. An audio event
then starts with the previous target's held samples and ends before its own, as its metadata states
(`"join": {"lead_samples", "held_samples"}`); a stream has the same number of samples as before.

### The creak rule and edge-silence switches (ABI 3.3)

A bundle may declare a creak rule (`controls.creak_rule` in its manifest; `scyllasband_voices_json` then has
`"creak_rule": {"default": true}`): before a spoken target is rendered, the unvoiced stretches its pitch contour puts
inside vowels are shortened. The rule may carry two optional parts: `statement_end` (`skip: "last_stretch"` and the `ends`
tokens) leaves the last vowel or sonorant stretch in front of each of those sentence ends as the pitch graph gave it, and
`applies` (`by: "voice"` and `voices`) runs the rule for the voices listed, in place of its pitch-floor test.
`scyllasband_set_creak_rule(runtime, enabled)` turns it on (1) or off (0) for the speech requests that start afterwards,
or back to the bundle's default (a negative value). A bundle without the rule ignores the setting, and so does singing.

A bundle may also declare an edge-silence rule (`controls.edge_silence`; `"edge_silence"` in the voices JSON): in the
styles it names, the audio before the first sounding phone of a request and after its last one is faded to silence, on
the first and the last target of a stream and never between targets. `scyllasband_set_edge_silence(runtime, enabled)`
switches it the same way.

### Timing styles (ABI 3.5)

A bundle may declare timing styles (`controls.timing_styles` in its manifest; `scyllasband_voices_json` then has
`"timing_styles": {"default", "styles"}`): each style is one duration graph of the bundle, and the style in use decides
when the words of a spoken request fall; every other graph is the same for all styles.
`scyllasband_set_timing_style(runtime, name)` picks a style for the speech requests that start afterwards; `NULL`, `""`
or `"default"` goes back to the bundle's default. A name the bundle does not declare is refused, and so is any other
name on a bundle without timing styles. Singing is timed by its score.

### Singing (ABI 3.1)

A bundle that sings (v4 and `_v5_2`; `voices_json` → `"singing": {"supported": true, ...}`) sings a melody score:

```c
ScyllasBandSingRequest request;
scyllasband_sing_request_init(&request);   /* sets struct_size, which every call checks */
request.score_json = "{\"text\": \"hold on tight\", \"bpm\": 104, \"style\": \"pop\","
                     " \"notes\": [[\"hold\", \"E3\", 1], [\"on\", \"G3\", 1], [\"tight\", \"A3\", 2]]}";
request.voice_id = "gwen";
request.decoder = "vocos";                 /* NULL: the bundle's singing decoder (BigVGAN); "vocos": turbo */
request.seed = 7;
request.has_seed = 1;
scyllasband_sing_stream(runtime, &request, on_event, user_data);
```

| Function | Purpose |
| --- | --- |
| `scyllasband_sing_request_init` | Defaults and `struct_size` for a `ScyllasBandSingRequest`. |
| `scyllasband_score_parse` | Checks a score without a runtime and returns it normalized (notes with MIDI and times, words, range, lines); an error names the note at fault. |
| `scyllasband_sing_fit_json` | How the song sits in the voice's range after transpose and octave register, with a suggested transpose. No graph runs. |
| `scyllasband_sing_plan_json` | The phrase plan (phones, durations, notes per phrase) and the settings a sing would use. |
| `scyllasband_sing` | The whole song as one waveform, silence in the rests. |
| `scyllasband_sing_stream` | Plan, phrase-started, audio and done events; the audio events are contiguous, so a player appends them. |
| `scyllasband_sing_preview` | The score as plain tones at the pitch it will be sung, for an instant preview. No graph runs. |
| `scyllasband_warmup_singing` | Loads the graphs a short phrase needs with a decoder. |

A score is `{"text", "bpm", "style": "pop" | "ballad", "notes": [[label, note, beats], ...]}`: a note is a pitch name with
octave (`C4`, `F#3`, `Bb3`) or `rest` (label `-`), and a word over several notes is numbered (`ba~1`, `by~2`). The song is
split into phrases at rests of 0.25 s or more, moved by octaves into the voice's sung range (`use_register`) after
`transpose`, and each phrase is sung with the bundle's singing settings (`v4-20261106`: 4 Euler steps without guidance)
through BigVGAN, or Vocos with `decoder = "vocos"`; a `_v5_2` bundle sings through its one decoder. Phrase *i* draws its
noise from `seed + i`. Score parse, fit and
preview don't wait for a request in progress, so an editor can call them while a song renders.

#### Pitch settings (ABI 3.4)

A bundle with a pitch graph for singing (`voices_json` → `"singing": {"pitch_settings": true}`) samples each phrase's
pitch contour from the score: the written notes plus an offset per frame, which carries the drift, the glides between
notes and the vibrato of a take. Two fields at the end of `ScyllasBandSingRequest` shape that contour, and the flow and
the decoder both follow the result:

| Field | Default | Meaning |
| --- | --- | --- |
| `pitch_level` | 0 | Nonzero: each phrase's median offset is subtracted from the whole phrase, so the phrase sits on the written pitch while glides and vibrato keep their shape. The median is read inside the notes, at least 4 frames from their edges; a phrase with fewer than 10 frames to read is left as it is. Useful when several voices sing the same passage. |
| `pitch_follow` | 1 | From 0 to 1: the share of the offset that is kept, after the level. 1 keeps it all; 0 sings the written notes with the sampled voicing. Below 1 each change of note is also spread over about 70 ms as a raised cosine, weighted 1 - `pitch_follow`, so the notes do not step. |

The defaults leave the contour as sampled. A bundle without the pitch graph ignores both fields; a `pitch_follow` outside
0 to 1 is refused. The plan and the song's metadata carry `pitch_follow` and `pitch_level` when either is set.

On LiteRT each bucket graph a process opens keeps its own working memory, about 2 MB per latent frame for BigVGAN, so a
song whose phrases fall into several buckets holds several. A decoder window decodes every phrase through one bucket graph
instead, with `context` frames of overlap either side of each cut: `controls.decoders.bigvgan.window: {"frames": 256,
"context": 16}` in the manifest, or `SCYLLASBAND_DECODER_WINDOW=bigvgan=256:16` (`bigvgan=0` turns it off). The 71 s
example song then peaks at 1.5 GB instead of 3.7 GB on a Galaxy Z Fold 8 (3 % slower) and at 1.0 GB instead of 3.5 GB on a
Mac (7 % slower), with audio within 68 dB of whole-phrase decoding (16 frames of overlap is enough; 8 leaves audible
joins). A phrase shorter than the window is padded to it: a 3.6 s phrase (176 frames) takes 36 % longer in a 256-frame
window than in its own 192-frame bucket. Only a decoder whose output is whole frames (BigVGAN, or a decoder that takes
pitch and noise; not Vocos) can window. A windowed
decoder decodes any length, so a bundle may carry it at the window's bucket only (its phrase limit is then the flow's):
the LiteRT bundle's BigVGAN as the one 256-frame signature peaks at 1.4 GB on the Fold for the same song, at the same
speed. FP16 BigVGAN weights halve the download but cost memory on LiteRT's CPU path: XNNPACK expands them to FP32 when
it loads them, and its FP16 compute mode cannot use the weight cache in LiteRT 2.2.0. They suit the GPU: a singing LiteRT
bundle can name BigVGAN as its one GPU graph (`controls.litert.gpu: {"graphs": ["vocoder_bigvgan"], "precision":
"fp16_fp32_accumulation"}`), so `SCYLLASBAND_ACCELERATOR_AUTO` sings through the GPU and speaks on the CPU. With the
release's channels-last BigVGAN graph (BigVGAN's usual channels-first graph does not run on the GPU delegate) the Fold
renders the 71 s song in 19 s at 764 MB, against 71 s on its CPU.

`ScyllasBandRecordsRequest` and `ScyllasBandSingRequest` start with `struct_size`; initialize requests with their
init function so a caller built against another layout gets an error instead of misread fields. Every 3.0.0 type and
function is unchanged in 3.1 (`scyllasband_abi` checks it), 3.2 adds two functions and 3.3 two more, and neither changes a
type. 3.4 adds two fields at the end of `ScyllasBandSingRequest` and still takes a request of the earlier size, with the
new fields at their defaults, so a caller built against 3.0 to 3.3 runs on a 3.4 library as it is. 3.5 adds one
function and changes no type.

## Build

The LiteRT C headers (2.2.0) and ONNX Runtime headers (1.30.0) are staged under `third_party/`. Shared
libraries go under `third_party/<sdk>/lib/<platform>/` (`linux-x86_64`, `android-arm64`, `ios-arm64`, …) and
are not committed:

```bash
# LiteRT runtime (and GPU accelerator) prebuilts for the host or another platform
python scripts/stage_litert_sdk.py --download-runtime --download-gpu-accelerator --overwrite
python scripts/stage_litert_sdk.py --platform android-arm64 --download-runtime --download-gpu-accelerator --overwrite

# ONNX Runtime for Linux x86-64
curl -L https://github.com/microsoft/onnxruntime/releases/download/v1.30.0/onnxruntime-linux-x64-1.30.0.tgz | tar xz
mkdir -p third_party/onnxruntime/lib/linux-x86_64
cp -a onnxruntime-linux-x64-1.30.0/lib/libonnxruntime.so* third_party/onnxruntime/lib/linux-x86_64/
```

```bash
cmake -S . -B build/litert -DCMAKE_BUILD_TYPE=Release                          # LiteRT (default)
cmake -S . -B build/onnx -DCMAKE_BUILD_TYPE=Release -DSCYLLASBAND_BACKEND=onnx  # ONNX Runtime
cmake --build build/litert -j
ctest --test-dir build/litert --output-on-failure
```

Apple (macOS; needs the Ninja or Xcode generator for the Swift Core AI bridge):

```bash
cmake -S . -B build/apple -G Ninja -DCMAKE_BUILD_TYPE=Release -DSCYLLASBAND_BACKEND=apple -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
cmake --build build/apple
build/apple/scyllasband_speak --bundle ../scyllasband/models/coreai --voice scylla --text "Hello." --accelerator auto \
    --output hello.wav
build/apple/scyllasband_speak --bundle ../scyllasband/models/coreai --voice scylla --text "Hello. Again." --timings 4
```

`--timings N` speaks the text N times in one process and prints load, first-audio and total times as JSON. For iOS apps,
use the `ScyllasBandKit` pod (`ScyllasBandKit.podspec`, [apple/README.md](apple/README.md)).

| CMake option | Default | |
| --- | --- | --- |
| `SCYLLASBAND_BACKEND` | `litert` | `litert`, `onnx` or `apple` |
| `SCYLLASBAND_LITERT_INCLUDE_DIR`, `SCYLLASBAND_LITERT_LIBRARY` | staged SDK | LiteRT headers and `libLiteRt` |
| `SCYLLASBAND_ONNXRUNTIME_INCLUDE_DIR`, `SCYLLASBAND_ONNXRUNTIME_LIBRARY` | staged SDK | ONNX Runtime headers and library |
| `SCYLLASBAND_BUILD_TOOLS` | `ON` | `scyllasband_speak` |
| `SCYLLASBAND_BUILD_TESTS` | `ON` | unit tests (and the parity test, see below) |

The library target is `scyllasband_native` (alias `scyllasband::native`). Only `scyllasband_*` symbols are
exported. On Android, pass the `libLiteRt.so` from the `com.google.ai.edge.litert:litert` AAR or the
`libonnxruntime.so` from the `com.microsoft.onnxruntime:onnxruntime-android` AAR for `${ANDROID_ABI}`.

LiteRT runs on CPU through XNNPACK. `SCYLLASBAND_ACCELERATOR_GPU` loads the GPU accelerator library from the directory of
`libLiteRt` and runs every graph's supported ops on the GPU, the rest on the CPU. `_AUTO` puts only the graphs the bundle
lists in `controls.litert.gpu.graphs` on the GPU (a singing bundle lists BigVGAN) and runs everything else on the CPU, and
every graph of a bundle that lists none: with LiteRT 2.2.0 the duration predictor returns wrong durations on the GPU. A
graph the GPU accelerator cannot compile runs entirely on the CPU instead of failing.

## Command-line tool

```bash
build/litert/scyllasband_speak --bundle ../scyllasband/models/litert --voice ink \
    --delivery intensity=1.5,pace=-0.5 --seed 2027 \
    --text "Keep this between us." --output keep.wav --metadata keep.json
```

`--plan-only` prints the sentence plan; `--stream` prints the stream events.

```bash
build/litert/scyllasband_speak --bundle ../scyllasband/models/litert --voice gwen \
    --score ../scyllasband/models/melodies/phrase_pop_02.json --seed 7 --output phrase.wav   # BigVGAN
build/litert/scyllasband_speak --bundle ../scyllasband/models/litert --voice gwen \
    --score ../scyllasband/models/melodies/phrase_pop_02.json --turbo-sing --timings 3       # Vocos, timed
```

`--score` sings a score on a bundle that sings, with `--sing-steps`, `--guidance`, `--transpose`, `--no-register`,
`--pitch-follow` and `--pitch-level`; on a
v4 bundle `--decoder bigvgan|vocos` picks the decoder (`--turbo-sing` = Vocos), and a `_v5_2` bundle sings through its
one decoder.

`--style` speaks the text in one of the bundle's speech styles (`scyllasband_voices_json` `"speech_styles"`), as one record
through `scyllasband_synthesize_records_style_stream`; a style the bundle cannot speak is refused with the library's error.
Without `--style` the tool speaks through `scyllasband_synthesize` as before.
`--no-creak-rule` and `--no-edge-silence` turn off the creak rule and the edge-silence rule of a bundle that declares one
(`scyllasband_set_creak_rule`, `scyllasband_set_edge_silence`); they have no effect on other bundles.
`--timing-style` times the speech in one of the bundle's timing styles (`scyllasband_set_timing_style`).

## Tests

`ctest` runs the unit suites (`events`, `durations`, `context`, `delivery`, `sentences`, `segments`,
`normalizer`, `unicode`, `targets`, `singing`, `records`) against fixtures produced by the Python runtime; `targets` also runs the
streaming loop on fake graphs, and `records` plans records (delivery forms, chains, errors) and streams them with
`pause_ms`. `scyllasband_abi` checks that the 3.0.0 types keep their layout and every 3.0.0 symbol is still exported
(`fixtures/abi_3_0_layout.txt`, `fixtures/abi_3_0_symbols.txt`). Regenerate the fixtures after a reference
change:

```bash
PYTHONPATH=.. python tests/generate_fixtures.py
```

The pronunciation lexicon is embedded from `scyllasband/lexicon.py` as `src/scyllasband_lexicon.inc`, and the text
normalizer's spoken-form tables from `scyllasband/text_data/*.json` as `src/scyllasband_text_data.inc`; regenerate them
after a change (the Python tests fail while either is out of date):

```bash
python tools/generate_lexicon.py
python tools/generate_text_data.py
```

`tests/parity_harness.py` compares the built library with the Python runtime on a bundle of the build's
flavor: text normalization, sentence splitting, punctuation segments and Unicode handling; G2P phones and word
starts; per-target durations, latents (given the same noise) and decoded audio with passage context and
prefix; the long-form plan, targets and whole-passage audio; records plans, error messages and the records stream with
`pause_ms`. It loads the library through `scyllasband.native`, the Python binding, and needs numpy and `onnxruntime` or
`ai-edge-litert`:

```bash
PYTHONPATH=.. python tests/parity_harness.py --library build/litert/libscyllasband_native.so \
    --bundle ../scyllasband/models/litert --report parity.json
```

Configure with `-DSCYLLASBAND_PARITY_BUNDLE=<bundle> -DSCYLLASBAND_PARITY_PYTHON=<python>` to run it under
`ctest` as `scyllasband_parity`.

The Unicode tables in `src/scyllasband_unicode_tables.inc` come from Python's `unicodedata`; regenerate them
with `python tools/generate_unicode_tables.py`.
