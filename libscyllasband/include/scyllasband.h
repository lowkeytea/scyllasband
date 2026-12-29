/*
 * Scylla's Band native runtime: text-to-speech for scyllasband_measured_controls_v3, _v4 and _v5 bundles (_v5, _v5_1,
 * _v5_2 and _v5_3), and singing from a melody score on the bundles that sing (scyllasband_sing, scyllasband_sing_stream).
 *
 * One graph backend is linked into each build: ONNX Runtime (bundle flavor "onnx"), LiteRT ("litert"), or on Apple
 * platforms Core ML and Core AI ("coreml", iOS 18 / macOS 15; "coreai", iOS 27 / macOS 27). scyllasband_backend() names it.
 *
 * Strings are UTF-8. Audio is mono float PCM in [-1, 1] at the bundle sample rate. A runtime serializes its
 * requests; create one runtime per bundle and reuse it. Functions that return a status record a thread-local
 * message for scyllasband_last_error() on failure.
 */
#ifndef SCYLLASBAND_H
#define SCYLLASBAND_H

#include <stdint.h>

#if defined(_WIN32)
#if defined(SCYLLASBAND_BUILDING)
#define SCYLLASBAND_API __declspec(dllexport)
#else
#define SCYLLASBAND_API __declspec(dllimport)
#endif
#else
#define SCYLLASBAND_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 3.1.0 adds records and singing; every 3.0.0 type and function is unchanged. 3.2.0 adds speech styles
   (scyllasband_synthesize_records_style_stream) and scyllasband_score_parse_for; every 3.1.0 type and function is unchanged.
   3.3.0 adds scyllasband_set_creak_rule and scyllasband_set_edge_silence; every 3.2.0 type and function is unchanged.
   3.4.0 adds pitch_follow and pitch_level at the end of ScyllasBandSingRequest; a request of the 3.1.0 size is still taken
   (its struct_size tells the two apart), and every other 3.3.0 type and function is unchanged. 3.5.0 adds
   scyllasband_set_timing_style; every 3.4.0 type and function is unchanged. */
#define SCYLLASBAND_ABI_VERSION "3.5.0"

typedef struct ScyllasBandRuntime ScyllasBandRuntime;

typedef enum {
    SCYLLASBAND_OK = 0,
    SCYLLASBAND_ERROR_INVALID_ARGUMENT = 1,
    SCYLLASBAND_ERROR_RUNTIME = 2,
    SCYLLASBAND_ERROR_CANCELLED = 3
} ScyllasBandStatus;

typedef enum {
    SCYLLASBAND_ACCELERATOR_CPU = 0,
    SCYLLASBAND_ACCELERATOR_GPU = 1,  /* LiteRT GPU, with CPU for unsupported ops */
    SCYLLASBAND_ACCELERATOR_AUTO = 2,  /* LiteRT: the GPU for the graphs the bundle lists (controls.litert.gpu.graphs) when they
                                          compile for it, the CPU for the rest (every graph when it lists none). Core ML / Core AI:
                                          the bundle's recommended compute unit per graph */
    SCYLLASBAND_ACCELERATOR_NEURAL_ENGINE = 3  /* Core ML / Core AI: the graphs the bundle lists as accurate on the Neural
                                                  Engine run there, the rest on the CPU (usable from background apps) */
} ScyllasBandAccelerator;

typedef enum {
    SCYLLASBAND_SAMPLER_DEFAULT = 0,  /* the bundle default: for speech Euler in the released bundles, for singing the bundle's singing sampler */
    SCYLLASBAND_SAMPLER_HEUN = 1,
    SCYLLASBAND_SAMPLER_EULER = 2
} ScyllasBandSampler;

typedef struct {
    const char* bundle_dir;               /* directory holding manifest.json */
    int32_t threads;                      /* CPU threads per graph; 0: up to 4 (LiteRT), ONNX Runtime's default (ONNX) */
    ScyllasBandAccelerator accelerator;   /* LiteRT and Apple builds; ONNX Runtime builds run on CPU */
} ScyllasBandRuntimeOptions;

typedef struct {
    const char* text;
    const char* voice_id;
    const char* language;     /* NULL or "": the voice's default language ("en" also selects it) */
    /* NULL, "" or "default": the voice's own delivery. Otherwise control=value pairs, e.g. "intensity=1,pace=-0.5,pitch=0":
       intensity (calm, negative, to intense, positive) and pace (slower to faster, words and pauses together) in the voice's
       own standard deviations, pitch as a shift in semitones; each clamped into the bundle's ranges (-2 to 2 for all three
       in the released model, see scyllasband_voices_json "delivery"); omitted controls take the voice's default.
       A model may declare further controls, listed with their ranges in scyllasband_voices_json "delivery": side (which way
       the line leans, below 0 negative, above 0 positive) and pitch_height (how high the voice sits, in its own standard
       deviations). These have no default of 0: one left out is not given to the model at all, unless the model gives the
       voice a default. A request for one the model does not declare is refused; so is one in a speech style trained
       without controls, or in a language outside those the model lists for it ("languages" in that JSON). A default the
       model gives the voice is left out there without an error. */
    const char* delivery;
    float speed;              /* a plain time stretch on top of pace; 1.0 = none; must be positive */
    int32_t steps;            /* flow steps; 0 = bundle default (8) */
    ScyllasBandSampler sampler;
    uint64_t seed;            /* sentence i of the plan draws its noise from seed + i */
    int32_t has_seed;         /* 0: fresh random noise */
    float temperature;        /* noise scale; 1.0 = default */
    int32_t normalize_text;   /* nonzero: expand numbers, dates, symbols and abbreviations before G2P */
} ScyllasBandRequest;

typedef struct {
    float* samples;
    int64_t sample_count;
    int32_t sample_rate;
    char* metadata_json;
} ScyllasBandAudio;

typedef enum {
    SCYLLASBAND_EVENT_PLAN = 1,           /* metadata_json: the sentence plan */
    SCYLLASBAND_EVENT_CHUNK_STARTED = 2,  /* metadata_json: the target about to be spoken (whole plan sentences or part of one) */
    SCYLLASBAND_EVENT_AUDIO = 3,          /* samples of one target; they join the previous audio directly. With a decoder that
                                             takes pitch and noise an event starts with the previous target's last samples and
                                             holds back its own (metadata_json "join": {"lead_samples", "held_samples"}) */
    SCYLLASBAND_EVENT_DONE = 4            /* metadata_json: timing summary */
} ScyllasBandEventType;

typedef struct {
    ScyllasBandEventType type;
    int32_t chunk_index;   /* plan index of the target's last sentence; -1 for plan and done events */
    int32_t chunk_count;   /* sentences in the plan */
    const char* chunk_id;  /* NULL for plan and done events */
    const char* metadata_json;
    const float* samples;  /* audio events only; valid during the callback */
    int64_t sample_count;
    int32_t sample_rate;
} ScyllasBandEvent;

/* Return 0 to continue, nonzero to stop (the call then returns SCYLLASBAND_ERROR_CANCELLED). */
typedef int32_t (*ScyllasBandEventCallback)(const ScyllasBandEvent* event, void* user_data);

SCYLLASBAND_API const char* scyllasband_version(void);
SCYLLASBAND_API const char* scyllasband_backend(void); /* "onnx", "litert" or "apple" (Core ML and Core AI bundles) */
SCYLLASBAND_API const char* scyllasband_last_error(void);

/* Fills the defaults: speed 1, steps 0, default sampler, no seed, temperature 1, normalize_text 1. */
SCYLLASBAND_API void scyllasband_request_init(ScyllasBandRequest* request);

SCYLLASBAND_API ScyllasBandStatus scyllasband_runtime_create(const ScyllasBandRuntimeOptions* options, ScyllasBandRuntime** out_runtime);
SCYLLASBAND_API void scyllasband_runtime_destroy(ScyllasBandRuntime* runtime);

/* {"backend", "accelerator", "sample_rate", "release_id", "default_voice", "voices": [{"id", "languages", "default_language"}],
   "delivery": {"ranges": {control: [low, high]}, "defaults": {voice: {control: value}}, "units": {control: unit}},
   "graph_contract", "speech_styles": [style] (what scyllasband_synthesize_records_style_stream may speak in; "spoken" on
   every bundle), "speech_styles_without_controls": [style] (the speech styles trained with neither intensity nor pace: a
   record in one of them that sets either is refused, but for a pace on a bundle that takes it as a scale of the style's
   durations, the scale of controls.delivery.duration_pace_default with uncontrolled_styles; a pitch shift is fine),
   "speech_styles_with_pace": [style] (the speech styles a record may give a pace in: every style trained with intensity and
   pace, and those of speech_styles_without_controls on a bundle that scales their durations by it), "creak_rule": {"default": true or false} (only on a bundle that declares a creak rule; see
   scyllasband_set_creak_rule), "edge_silence": {"default": true or false, "styles": [style]} (only on a bundle that declares
   an edge-silence rule; see scyllasband_set_edge_silence), "timing_styles": {"default": style, "styles": [style]} (only on a
   bundle that declares timing styles; see scyllasband_set_timing_style), "singing": {"supported", "styles", "style_modes": {style: mode} (the mode each
   score style sings in; styles that share a mode are names of one style), "decoders", "default_decoder", "sampler", "steps", "guidance",
   "pitch_settings" (true where pitch_follow and pitch_level of a sing request act: the bundle samples the pitch contour from the score),
   "voice_midi_center": {voice: MIDI pitch}, "register_band": [below, above] (semitones around the centre the register aims
   for), "max_phrase_seconds", and "guidance_steps" and "register_floor" where the bundle states them}} ("singing" has
   supported = false on spoken-only bundles). Owned by the runtime. */
SCYLLASBAND_API const char* scyllasband_voices_json(ScyllasBandRuntime* runtime);

/* Loads the graphs a short sentence needs so the first request starts quickly. voice_id may be NULL. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_warmup(ScyllasBandRuntime* runtime, const char* voice_id);

/* The sentence plan for a request (normalized text split into sentences), without synthesizing.
   Free *out_json with scyllasband_string_free. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_plan_json(ScyllasBandRuntime* runtime, const ScyllasBandRequest* request, char** out_json);

/* Speaks the whole request into one waveform. Free with scyllasband_audio_free. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_synthesize(ScyllasBandRuntime* runtime, const ScyllasBandRequest* request, ScyllasBandAudio* out_audio);

/* Speaks the request target by target, calling `callback` from the calling thread as audio is ready. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_synthesize_stream(ScyllasBandRuntime* runtime, const ScyllasBandRequest* request,
                                                                ScyllasBandEventCallback callback, void* user_data);

/* Stops, at their next graph call, the requests already issued on `runtime` (running or waiting for it); later
   requests are unaffected. Safe to call from any thread. */
SCYLLASBAND_API void scyllasband_cancel(ScyllasBandRuntime* runtime);

/* --- records (ABI 3.1.0): several voices, languages and deliveries in one request, as group-speak --------------------------

   records_json is a JSON array of {"text", "voice", "language"?, "delivery"?, "intensity"?, "pace"?, "pitch"?} objects: the
   delivery as a control=value string or a {"intensity", "pace", "pitch"} mapping, or the controls as fields (not both);
   omitted controls take the voice's default. Consecutive records with the same voice, language and delivery are spoken as one
   continuous chain; a change of any starts a new chain (with pause_ms of silence before it). A chain that changes only the
   delivery continues from the previous one's text, acoustics and waveform when pause_ms is 0. Sentence i of the plan draws its
   noise from seed + i, across records. */
typedef struct {
    uint32_t struct_size;      /* sizeof(ScyllasBandRecordsRequest): set by scyllasband_records_request_init, checked by every call */
    const char* records_json;
    float speed;               /* a plain time stretch on top of pace; 1.0 = none */
    int32_t steps;             /* flow steps; 0 = bundle default */
    ScyllasBandSampler sampler;
    uint64_t seed;
    int32_t has_seed;          /* 0: fresh random noise */
    float temperature;         /* noise scale; 1.0 = default */
    int32_t normalize_text;    /* nonzero: expand numbers, dates, symbols and abbreviations before G2P */
    float pause_ms;            /* silence before each chain after the first */
} ScyllasBandRecordsRequest;

/* Fills the defaults and struct_size: speed 1, steps 0, default sampler, no seed, temperature 1, normalize_text 1, pause 0. */
SCYLLASBAND_API void scyllasband_records_request_init(ScyllasBandRecordsRequest* request);

/* The sentence plan for the records (as scyllasband_plan_json: {"source_kind", "chunks": [...], "chains"}), without
   synthesizing. Free *out_json with scyllasband_string_free. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_plan_records_json(ScyllasBandRuntime* runtime, const ScyllasBandRecordsRequest* request,
                                                                char** out_json);

/* Speaks the records target by target, as scyllasband_synthesize_stream; the AUDIO event of a chain's first target starts
   with the pause. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_synthesize_records_stream(ScyllasBandRuntime* runtime, const ScyllasBandRecordsRequest* request,
                                                                        ScyllasBandEventCallback callback, void* user_data);

/* ABI 3.2.0. As scyllasband_synthesize_records_stream, spoken in `style`: NULL, "" or "spoken" is plain speech; any other
   style must be one the bundle lists (scyllasband_voices_json "speech_styles"). A style the bundle cannot speak, or a record
   that sets a control the style does not take, is refused with SCYLLASBAND_ERROR_INVALID_ARGUMENT. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_synthesize_records_style_stream(ScyllasBandRuntime* runtime, const ScyllasBandRecordsRequest* request,
                                                                              const char* style, ScyllasBandEventCallback callback,
                                                                              void* user_data);

/* ABI 3.3.0. A bundle may declare a creak rule (manifest controls.creak_rule; scyllasband_voices_json "creak_rule"): before a
   spoken target is rendered, the unvoiced stretches its pitch contour puts inside vowels are shortened, which steadies how
   much creak the voice has from take to take. `enabled`: 1 applies the rule, 0 turns it off, a negative value goes back to
   the bundle's default (the state of a new runtime). The setting belongs to the runtime and is read by each speech request
   as it starts. A bundle without the rule ignores it; singing never uses it. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_set_creak_rule(ScyllasBandRuntime* runtime, int32_t enabled);

/* ABI 3.3.0. A bundle may declare an edge-silence rule (manifest controls.edge_silence; scyllasband_voices_json
   "edge_silence"): in the styles it names, the audio before the first sounding phone of a request and after its last one is
   faded to silence (a stream applies it to its first and its last target; never between targets). `enabled`: 1 applies the
   rule, 0 turns it off, a negative value goes back to the bundle's default. The setting belongs to the runtime and is read by
   each speech request as it starts. A bundle without the rule ignores it; singing never uses it. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_set_edge_silence(ScyllasBandRuntime* runtime, int32_t enabled);

/* ABI 3.5.0. A bundle may declare timing styles (manifest controls.timing_styles; scyllasband_voices_json "timing_styles"):
   each is one duration graph of the bundle, and the style in use decides when the words of a spoken request fall; every
   other graph is the same for all styles. `name`: one of the bundle's styles, or NULL, "" or "default" for the bundle's
   default (the state of a new runtime). A name the bundle does not declare, and any name but those three on a bundle
   without timing styles, is refused with SCYLLASBAND_ERROR_INVALID_ARGUMENT and the setting stays as it was. The setting
   belongs to the runtime and is read by each speech request as it starts; audio events state the style in their metadata
   ("timing_style", on a bundle that declares styles). Singing is timed by its score and never uses it. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_set_timing_style(ScyllasBandRuntime* runtime, const char* name);

/* --- singing (ABI 3.1.0; bundles whose voices_json "singing.supported" is true) ------------------------------------------

   A score is JSON: {"text", "bpm", "style", "notes": [[label, note, beats], ...]}; style one of voices_json "singing.styles"
   ("pop", "sung" or "ballad" on a v4 bundle); note a pitch name with octave ("C4",
   "F#3", "Bb3") or "rest" (label "-"), or "x" for a word sung with no pitch where the bundle allows it; a word over several notes is
   numbered ("baby~1", "baby~2", or its syllables "ba~1", "by~2"). The song is sung phrase by phrase (phrases split at rests of
   0.25 s or more), moved by octaves into the voice's sung range (and above the bundle's register floor, where it has one). */
typedef struct {
    uint32_t struct_size;      /* sizeof(ScyllasBandSingRequest): set by scyllasband_sing_request_init, checked by every call
                                  (the size of the 3.1.0 request, which ends at `decoder`, is taken too) */
    const char* score_json;
    const char* voice_id;
    const char* language;      /* NULL or "": the voice's default language */
    int32_t transpose;         /* semitones added to the whole score before the octave register */
    int32_t use_register;      /* nonzero (default): move the song by octaves into the voice's sung range */
    int32_t steps;             /* flow steps; 0: the bundle's singing setting (8) */
    ScyllasBandSampler sampler;/* DEFAULT: the bundle's singing sampler (v4-20261106: Euler) */
    uint64_t seed;             /* phrase i draws its noise from seed + i */
    int32_t has_seed;          /* 0: fresh random noise */
    float guidance;            /* classifier-free guidance on the melody and mode when has_guidance is set; 1 turns it off */
    int32_t has_guidance;      /* 0: the bundle's setting (1, off, for v4-20261106) */
    /* NULL or "": the bundle's singing decoder ("bigvgan" where this backend has it, else "vocos"); "bigvgan"; or "vocos", the
       speech decoder: much faster ("turbo"), with some harmonic artefacts on sustained notes in some voices. Any other
       name must be one of voices_json "singing.decoders". */
    const char* decoder;
    /* ABI 3.4.0. The two pitch settings act where the bundle samples a phrase's pitch contour from the score (voices_json
       "singing.pitch_settings" is true); any other bundle ignores them. The contour is the written notes plus a sampled
       offset per frame: the drift, glides between notes and vibrato of a take. The flow and the decoder both follow it.
       pitch_follow, 0 to 1 (default 1): the share of the offset that is kept, after pitch_level. 1 keeps it all; 0 sings the
       written notes with the sampled voicing. Below 1 each change of note is also spread over about 70 ms as a raised
       cosine, weighted 1 - pitch_follow, so the notes do not step. */
    float pitch_follow;
    /* Nonzero: each phrase's median offset (read inside the notes, at least 4 frames from their edges; phrases with fewer
       than 10 frames to read are left as they are) is subtracted from the whole phrase before pitch_follow, so the phrase
       sits on the written pitch and glides and vibrato keep their shape. Useful when several voices sing the same passage.
       0 (default): the offset as sampled. */
    int32_t pitch_level;
} ScyllasBandSingRequest;

/* Fills the defaults and struct_size: no transpose, register on, the bundle's steps, sampler, guidance and decoder, no seed,
   pitch_follow 1 and pitch_level 0. */
SCYLLASBAND_API void scyllasband_sing_request_init(ScyllasBandSingRequest* request);

/* Checks a score without a runtime (the v4 styles: pop, sung, ballad, rap; for a bundle's own, scyllasband_score_parse_for) and
   returns it normalized after transposing it by `transpose` semitones: {"text", "bpm",
   "style", "mode", "seconds", "transpose", "notes": [{"index", "label", "word_index", "part", "note", "midi", "beats", "start",
   "end"}], "words": [{"word", "start", "end", "parts"}], "range": {"low", "high", "mean", "low_note", "high_note"}, "lines":
   [{"first", "last"}]} (lines: note index ranges that end at rests of 0.25 s or more). On SCYLLASBAND_ERROR_INVALID_ARGUMENT
   *out_json is {"error": message, "note_index": index of the note at fault, or null}. Thread-safe. Free *out_json with
   scyllasband_string_free. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_score_parse(const char* score_json, int32_t transpose, char** out_json);

/* ABI 3.2.0. scyllasband_score_parse with the singing styles and notes of the runtime's bundle; on a v4
   bundle the same as scyllasband_score_parse. Runs no graph and does not wait for a request in progress. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_score_parse_for(ScyllasBandRuntime* runtime, const char* score_json, int32_t transpose,
                                                              char** out_json);

/* How the score sits in the voice's range after the transpose and the octave register: {"voice_center", "band": [low, high],
   "transpose", "register_shift", "mean_midi", "low_midi", "high_midi", "low_note", "high_note", "outside_semitones",
   "suggested_transpose"} (suggested_transpose: the request's transpose when the song fits, else the smallest transpose in
   [-6, 6] that fits or comes nearest). Runs no graph and does not wait for a request in progress. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_sing_fit_json(ScyllasBandRuntime* runtime, const ScyllasBandSingRequest* request, char** out_json);

/* The phrase plan for a score, without singing: {"voice", "language", "mode", "mode_id", "register_shift", "transpose", "bpm",
   "style", "text", "seconds", "samples", "decoder", "steps", "sampler", "guidance", "fit", "phrases": [{"index", "start",
   "end", "text", "frames", "phones", "durations", "notes"}]}. Runs the bundle's G2P. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_sing_plan_json(ScyllasBandRuntime* runtime, const ScyllasBandSingRequest* request, char** out_json);

/* Sings the whole score into one waveform (silence in the rests). Free with scyllasband_audio_free. metadata_json: the plan,
   the rendered phrases (bucket, seconds, seed) and the settings used. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_sing(ScyllasBandRuntime* runtime, const ScyllasBandSingRequest* request, ScyllasBandAudio* out_audio);

/* Sings phrase by phrase, calling `callback` from the calling thread:
   - SCYLLASBAND_EVENT_PLAN: metadata is the plan (as scyllasband_sing_plan_json, with "samples", the song's length);
   - SCYLLASBAND_EVENT_CHUNK_STARTED per phrase (chunk_id "phrase_0001", ...);
   - SCYLLASBAND_EVENT_AUDIO once per phrase: the song audio that phrase settles, contiguous with the previous AUDIO event's
     (metadata "start_sample", "sample_count", "song_samples"); appended in order, the events are the whole song, sample for
     sample as scyllasband_sing returns it. An event may carry no samples;
   - SCYLLASBAND_EVENT_DONE: timing summary.
   Cancelling (or returning nonzero from the callback) stops at the next graph call; audio already delivered is final. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_sing_stream(ScyllasBandRuntime* runtime, const ScyllasBandSingRequest* request,
                                                          ScyllasBandEventCallback callback, void* user_data);

/* The score as plain tones at the pitch it will be sung (after the transpose and, with a runtime, the voice's octave register),
   for an instant preview. `runtime` may be NULL (no register); sample_rate 0 takes the runtime's (24000 without one). Runs no
   graph and does not wait for a request in progress. metadata_json: {"transpose", "register_shift", "seconds"}. Free with
   scyllasband_audio_free. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_sing_preview(ScyllasBandRuntime* runtime, const ScyllasBandSingRequest* request,
                                                           int32_t sample_rate, ScyllasBandAudio* out_audio);

/* Loads the graphs a short sung phrase needs with `decoder` (NULL or "": the bundle's singing decoder), so the first song
   starts quickly. voice_id may be NULL. */
SCYLLASBAND_API ScyllasBandStatus scyllasband_warmup_singing(ScyllasBandRuntime* runtime, const char* voice_id, const char* decoder);

SCYLLASBAND_API void scyllasband_audio_free(ScyllasBandAudio* audio);
SCYLLASBAND_API void scyllasband_string_free(char* value);

#ifdef __cplusplus
}
#endif

#endif /* SCYLLASBAND_H */
