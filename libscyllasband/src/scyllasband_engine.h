// Scylla's Band synthesis engine (see engine.py): the bundle (manifest, contract, assets) and its graphs.
//
// For one target (a span of phones from one silence to another, with its context; built by the speech stream,
// scyllasband_speech_stream.h, or the song planner):
// 1. its phones form the target of a before/target/after span whose context is up to 180 phones (silences
//    excluded) of the neighbouring text;
// 2. the duration graph predicts frames for every span position; the target slice is rounded to integer frames, with
//    pauses scaled by the requested pace (controls.pace_pauses);
// 3. per-frame phone ids and text events are built;
// 4. the pitch predictor integrates noise to a pitch and voicing contour; the pitch shift is added and the voice's soft
//    limit applied (controls.pitch), giving the flow's melody input;
// 5. the flow integrates noise to latents in the smallest fitting bucket, conditioned on the span, the melody and the
//    last 96 latent frames already spoken (right-aligned prefix);
// 6. a decoder turns latents into a waveform, with up to 48 frames of the preceding latents as left context.
// Delivery is intensity and pace (graph slots 0 and 1, standard deviations / z_scale) and a pitch shift in semitones; a
// target with fewer than min_spoken_phones spoken phones gets neither slot, as in training.
//
// A v5 bundle (scyllasband_measured_controls_v5, also written ..._v5_1) adds each voice's identity vector as a graph input and
// a table of style rows (controls.delivery_modes.ids): the duration, pitch and flow graphs all take the target's row. Speech
// uses the rows the duration and pitch graphs were trained on (duration_styles_trained: spoken, and rap, which is spoken with
// intensity and pace unset); the other rows are sung from a score. The pitch predictor continues from the contour rendered so
// far, pauses after punctuation carry the sounded-pause mark, and an opening "Uh-uh" keeps minimum lengths.
//
// A v4 bundle (graph contract scyllasband_measured_controls_v4) adds singing: the flow also takes a delivery mode id (0
// spoken, 1 sung, 2 rap, 3 ballad; controls.delivery_modes), a sung target brings its own melody from a score, which
// replaces steps 2 and 4 (durations come from the score, the pitch predictor and its soft limit are skipped), and the
// bundle may carry a second decoder (controls.decoders, e.g. BigVGAN beside Vocos). Speech on a v4 bundle feeds mode 0
// and is otherwise unchanged; a v3 bundle never sees the mode input.
//
// A v5_2 bundle (scyllasband_measured_controls_v5_2) is a v5 bundle whose decoder takes pitch and noise: beside the latents it
// is fed f0, one value in Hz per 256-sample block, and unit-normal noise, one value per output sample. The engine keeps the
// pitch of every target per latent frame (SentenceResult::pitch: for speech from the contour the flow was given, after the
// pitch shift and the soft limit; for a sung target from its contour, else from the score's melody) and turns it into block
// values when it decodes; frames decoded as left context bring their own pitch. Its flow also takes expanded_contour (zeros
// for speech), and the bundle may declare a creak rule (controls.creak_rule) that is applied to each spoken contour before
// the flow sees it.
//
// The engine knows nothing about plans, chains, scores or phrases; it is safe to read its configuration (voices,
// buckets, decoders, singing settings) from any thread once constructed, while graph calls are serialized by the caller.
#pragma once

#include "scyllasband_errors.h"
#include "scyllasband_events.h"
#include "scyllasband_g2p.h"
#include "scyllasband_graph.h"
#include "scyllasband_json.h"
#include "scyllasband_singing_controls.h"

#include <array>
#include <limits>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace scyllasband {

extern const char* const kGraphContract;    // v3: speech
extern const char* const kGraphContractV4;  // v4: speech and singing
extern const char* const kGraphContractV5;  // v5: identity vectors, style rows, a pitch-contour prefix and pause marks
extern const char* const kGraphContractV5_1;  // the same contract under its other name
extern const char* const kGraphContractV5_2;  // v5 with a decoder that takes pitch and noise, and a contour input on the flow
bool is_v5_contract(const std::string& contract);  // any contract with the v5 tables (v5, v5_1, v5_2, v5_3)

// Pitch per latent frame [T] (Hz, all positive) -> pitch per 256-sample block [2T]: block m reads the curve at m / 2 - 0.25
// latent frames, linear in log Hz between the two neighbouring frames, the ends held (controls.decoders.<name>.f0.speech).
std::vector<float> speech_block_f0(const std::vector<float>& latent_hz);
// Sung pitch per latent frame [T] (Hz; 0 = unvoiced) -> pitch per block [2T]: block m reads the curve at m / 2 - 0.25 latent
// frames, in log Hz when both neighbouring frames are voiced, the nearer frame's value when only it is voiced, else 0; then
// every 0 is bridged linearly in Hz between the voiced blocks on either side, the ends held. A curve with no voiced block
// stays 0 (controls.decoders.<name>.f0.sung).
std::vector<float> sung_block_f0(const std::vector<float>& latent_hz);

// A bundle's creak rule (controls.creak_rule). The flow renders creak where a vowel or sonorant frame is flagged unvoiced, and
// the share of such frames swings from draw to draw. On the frames of phones that hold any of `sonorant_chars` (<tokens>
// excluded): when the median voiced pitch is at least `min_median_st` semitones over 100 Hz and the share flagged unvoiced is
// above `target`, each unvoiced stretch keeps only its last part, its length scaled by target / share (fractions carry to the
// next stretch); the frames in front of it are flagged voiced, at the mean voicing value of the voiced frames. Pitch values
// and every other frame are untouched.
// `statement_ends` (controls.creak_rule.statement_end {skip: "last_stretch", ends}): the frames of the last vowel or sonorant
// stretch in front of each of these tokens are left as sampled, and the share, the scaling and the stretches are those of
// the remaining vowel and sonorant frames; the median is still that of all of them. From the end token back, past the
// <tokens> in front of it, the stretch ends at the last phone of that word (the phones up to the next <token>) that is a
// vowel or sonorant and has frames, and runs back over the vowel or sonorant phones and the phones of no frames before it,
// up to the first other phone or <token>.
// `voices` (controls.creak_rule.applies {by: "voice", voices}): where set, the rule runs for these voices, in place of the
// median test.
struct CreakRule {
    bool on_by_default = false;
    double target = 0.1, min_median_st = 7.0;
    std::u32string sonorant_chars;
    std::set<int64_t> rows;  // the style rows it applies to (the spoken row)
    std::set<std::string> statement_ends;
    std::optional<std::set<std::string>> voices;
};
struct CreakRecord {
    bool measured = false, applied = false;  // measured: the target had voiced vowel or sonorant frames
    double share = 0.0, after = 0.0, median_st = 0.0;
    int64_t skipped = 0;  // vowel and sonorant frames left out as statement-end stretches
};
// A bundle's edge-silence rule (controls.edge_silence): for the styles it names, the audio before a request's first sounding
// phone and after its last one is faded to silence over `ramp` samples at the speech side.
struct EdgeSilence {
    bool on_by_default = false;
    std::set<std::string> styles;
    int64_t ramp = 480;
};
// The rule on the audio of one target with its phones and their frames: the phones that open it before its first sounding
// phone (<tokens> and phones of no frames) are its lead, those after its last sounding phone its tail. Where `lead` (`tail`)
// is asked and longer than the ramp, it is silenced up to the ramp, which rises (falls) linearly. Returns the lead and tail
// samples treated (0: nothing done).
std::pair<int64_t, int64_t> edge_silence(std::vector<float>& audio, const std::vector<std::string>& phones, const std::vector<int>& durations,
                                         bool lead, bool tail, int64_t ramp, int64_t hop);

// The pitch to give the first block of a decoder window that starts at `block` of a sequence's block pitch `blocks` (Hz), so
// that a decoder taking pitch and noise continues the whole sequence's harmonic phase from the window's third block on
// (engine.py carried_phase_block). The decoder accumulates its fundamental's phase over the blocks, each adding (its pitch +
// the next block's) * `step` (half a block's samples / the sample rate, mod 1); a window's first block enters every later
// block's phase as 2 * pitch * `step`, and sits in the window's context, which is not kept.
float carried_phase_block(const std::vector<float>& blocks, std::size_t block, double step);

// Singing from the score through a pitch graph: the offset from the written note (semitones) a phrase is packed with.
// `offset` [T] holds the sampled offsets and is rewritten; `voicing` [T] is the sampled voicing channel (voiced above 0),
// `melody` [T, 3] the score (note, phase inside the note, note flag) and `base` [T] the written note carried through rests,
// as (MIDI - 60) / scale. With `level`, the median offset over the frames where a note sounds, the model is voiced and the
// frame is at least kPitchLevelEdgeFrames inside its note on both sides is subtracted from every frame (fewer than
// kPitchLevelMinFrames such frames: all voiced frames where a note sounds are read; fewer again: nothing is subtracted).
// Then the offset is multiplied by `follow` (0 to 1); below 1, each change of the written note is also spread over
// `glide_frames` frames centred on the change as a raised cosine, weighted 1 - follow. Returns the level removed.
inline constexpr double kPitchGlideSeconds = 0.07;
inline constexpr int kPitchLevelEdgeFrames = 4, kPitchLevelMinFrames = 10;
double sung_pitch_offset(std::vector<double>& offset, const float* voicing, const std::vector<float>& melody, const std::vector<float>& base,
                         double follow, bool level, double scale, double glide_frames);

// The pitch row of the noise a spoken target's pitch graph starts from, with its slow part scaled
// (controls.pitch.start_noise). The row is taken apart into `frames` cosines over the target's frames (the orthonormal
// DCT-II, cosine k = cos(pi (2 t + 1) k / (2 frames))); the cosines with k below `limit` are multiplied by `slow_scale` and
// the row is put together again. limit = 2 x frames x (seconds per frame) / slow_seconds, so those are the parts that
// change more slowly than once in slow_seconds. A scale of 1, or no cosine below the limit, leaves the row untouched.
void shape_start_noise(float* row, std::size_t frames, double slow_scale, double limit);

// Applies the rule to one sampled contour [2, frames] (pitch line, voicing channel; row-major), before any pitch shift.
// `applies`: true or false decides the rule in place of the median test (the voice's entry under `rule.voices`).
CreakRecord creak_trim(std::vector<float>& contour, const std::vector<std::string>& phones, const std::vector<int>& durations,
                       const CreakRule& rule, double scale, double center, double voiced_threshold,
                       std::optional<bool> applies = std::nullopt);

struct Voice {
    std::string id;
    std::vector<std::string> languages;
    std::string default_language;
};

struct DeliveryTensors {
    float values[5];
    uint8_t present[5];
    double pitch = 0.0;  // semitones added to the predicted pitch before the voice's soft limit
    // The pace of a style trained without intensity and pace, packed as slot 1 would be, where the bundle takes it as a scale
    // of the durations (Engine::without_controls); no graph is given it.
    float style_pace = 0.0f;
    bool style_pace_set = false;
};

struct SentenceResult {
    std::vector<float> latents;  // [latent_dim, frames], row-major
    int64_t frames = 0;
    std::vector<int> durations;
    int64_t bucket = 0;
    Json metadata;
    // [2, frames]: the pitch contour as rendered (soft-limited inside the voice's edges, before any pitch shift; the voicing
    // channel as sampled). Empty for a sung target. A v5 bundle's next target continues from it (SentenceRequest::pitch_prefix).
    std::vector<float> contour;
    // [frames]: Hz per latent frame for a decoder that takes pitch (0: unvoiced, sung targets only). Empty when the bundle has
    // no such decoder.
    std::vector<float> pitch;
};

// A waveform decoder (controls.decoders): the bucket key naming its graphs and its output length rule
// ("latent_frames * 512 - 256" for Vocos, "latent_frames * 512" for BigVGAN).
struct DecoderSpec {
    std::string name, component;
    int samples_per_frame = 512;
    int short_samples = 0;  // samples the output falls short of frames * samples_per_frame
    bool optional = false;  // controls.decoders.<name>.required is false: a bundle may leave its graphs out
    bool takes_pitch = false;  // its graphs take f0 and noise beside the latents (controls.decoders.<name>.inputs)
    // Windowed decoding (0: off): every decode runs through the one bucket graph of window_frames, decoding window_context
    // frames either side of the frames each call keeps. On LiteRT each bucket graph a process opens keeps its own working
    // memory (BigVGAN: about 2 MB per frame), so one bucket bounds it whatever the phrase lengths. From the manifest's
    // controls.decoders.<name>.window {frames, context}, or SCYLLASBAND_DECODER_WINDOW ("bigvgan=256:32"; "bigvgan=0": off).
    int64_t window_frames = 0, window_context = 0;
};

// A target sung from a score: its melody input [frames, 3] replaces the pitch predictor's contour, `mode` is fed to the
// flow, and `guidance` > 1 contrasts the melody and mode against both switched off (classifier-free guidance: off = no melody
// and the spoken row). `guidance_until`: the flow time (0 to 1) from which evaluations run unguided; none guides them all.
struct SungConditioning {
    const std::vector<float>* melody = nullptr;
    int64_t mode = 0;
    double guidance = 1.0;
    std::optional<double> guidance_until;
    // v5_2: the target's pitch contour [frames, 3] in the melody layout, fed to the flow beside the score and the source of the
    // decoder's pitch; none sings from the score alone (the flow is fed zeros, the decoder the score's melody).
    const std::vector<float>* contour = nullptr;
    // A target whose contour the bundle's pitch graph samples from the score: the share of the sampled offset that is kept and
    // whether its level is removed first (sung_pitch_offset). Any other target ignores them.
    double pitch_follow = 1.0;
    bool pitch_level = false;
};

// Fills the initial noise of one target: `pitch` [2, frames] for the pitch predictor, `flow` [latent_dim, frames] for the flow
// (row-major).
using NoiseFn = std::function<void(int64_t frames, float* pitch, float* flow)>;

// How one target is synthesized (its phones and context are the Sentence).
struct SentenceRequest {
    std::string voice, language;
    DeliveryTensors delivery{};
    const std::vector<float>* prefix = nullptr;  // [latent_dim, prefix_frames]: the latents already spoken before the target
    int64_t prefix_frames = 0;
    int steps = 0;                               // flow steps (> 0)
    std::string sampler;                         // heun or euler
    double speed = 1.0;
    NoiseFn noise;
    const std::vector<int>* durations = nullptr;  // phone durations to use instead of the duration graph's
    const SungConditioning* sung = nullptr;       // a melody from a score in place of the pitch predictor (v4 and v5 bundles)
    // v5 speech: the style row fed to the duration, pitch and flow graphs (Engine::speech_style); the spoken row when unset.
    std::optional<int64_t> mode;
    const std::vector<float>* pitch_prefix = nullptr;  // v5: [2, pitch_prefix_frames] contours rendered so far in this chain
    int64_t pitch_prefix_frames = 0;
    // Whether the bundle's creak rule is applied to this target's sampled contour (spoken targets of a bundle that declares
    // one); unset: the bundle's default.
    std::optional<bool> creak_rule;
    // The timing style that predicts the durations when none are given (Engine::timing_style); empty: the bundle's default.
    std::string timing_style;
};

// How latents are decoded to a waveform.
struct DecodeRequest {
    std::string voice, language;
    const std::vector<float>* left = nullptr;  // [latent_dim, left_frames]: preceding latents, up to decode_context of them used
    int64_t left_frames = 0;
    std::string decoder;                       // a decoder of the bundle (vocos, bigvgan, ...); empty: Engine::default_decoder
    // For a decoder that takes pitch and noise: the Hz per latent frame of the latents (SentenceResult::pitch) and of `left`;
    // `sung`: the values follow the sung rule (0 = unvoiced) rather than the speech one.
    const std::vector<float>* pitch = nullptr;       // [frames]
    const std::vector<float>* left_pitch = nullptr;  // [left_frames]
    bool sung = false;
    // The decoder's noise is drawn from `noise_seed` (unset: fresh). `chunk_index` and `seed` name the draw the way the flow's
    // noise is named, for the test noise source.
    std::optional<uint64_t> noise_seed, seed;
    int chunk_index = 0;
    // Where `lead_out` is set, it receives the decoder's render of up to `lead_samples` samples just before the target: the end
    // of the left context as decoded in the same call (JoinBlend). Fewer samples where less left context is decoded; none for
    // a decoder that takes no pitch.
    int64_t lead_samples = 0;
    std::vector<float>* lead_out = nullptr;
};

// Test source of a decoder's noise: (chunk index, seed, has seed, samples, out).
using DecoderNoiseFn = std::function<void(int, uint64_t, bool, int64_t, float*)>;

class Engine {
public:
    explicit Engine(const BackendOptions& options);
    Engine(const BackendOptions& options, std::unique_ptr<Backend> backend);  // graphs from `backend` (tests)
    ~Engine();

    const std::string& bundle_dir() const { return bundle_dir_; }
    const char* backend_name() const { return backend_->name(); }
    std::string accelerator() const { return backend_->accelerator(); }
    const Json& manifest() const { return manifest_; }
    const std::vector<Voice>& voices() const { return voices_; }
    int sample_rate() const { return sample_rate_; }
    int latent_dim() const { return latent_dim_; }
    int prefix_frames() const { return prefix_frames_; }
    int decode_context() const { return decode_context_; }
    std::size_t context_phones() const { return context_phones_; }
    // Target lengths the model was trained on, in latent frames; the streaming loop keeps every target it synthesizes within them.
    int64_t min_target_frames() const { return min_target_frames_; }
    int64_t max_target_frames() const { return max_target_frames_; }
    int default_steps() const { return default_steps_; }
    const std::string& default_sampler() const { return default_sampler_; }
    int pitch_steps() const { return pitch_steps_; }
    const std::string& pitch_sampler() const { return pitch_sampler_; }
    int latent_hop() const { return latent_hop_; }
    int64_t max_frames() const { return buckets_.back().frames; }
    const std::string& graph_contract() const { return graph_contract_; }
    bool feeds_delivery_mode() const { return feeds_delivery_mode_; }
    bool v5() const { return v5_; }
    bool v5_2() const { return v5_2_; }
    bool knows_phone(const std::string& phone) const { return phone_to_id_.count(phone) != 0; }
    // Whether a target sung from the score gets its contour from the bundle's pitch graph (it then draws pitch noise).
    bool sings_from_pitch_graph() const { return sung_pitch_graphs_; }
    // The decoder speech uses: vocos where the bundle declares it (every bundle before v5_2), else the decoder behind the
    // bundle's vocoder graphs.
    const std::string& default_decoder() const { return default_decoder_; }
    // The bundle's creak rule (controls.creak_rule), where it declares one.
    const std::optional<CreakRule>& creak_rule() const { return creak_; }
    // The bundle's edge-silence rule (controls.edge_silence), where it declares one.
    const std::optional<EdgeSilence>& edge_silence_rule() const { return edge_silence_; }
    // The bundle's timing styles (controls.timing_styles) as {style, its duration graph}, in the manifest's order, and its
    // default style; none and "" on a bundle that declares none. A style is one duration graph: every other graph is the
    // same for all styles.
    const std::vector<std::pair<std::string, std::string>>& timing_styles() const { return timing_styles_; }
    const std::string& default_timing_style() const { return timing_default_; }
    // {style, its duration graph} for the timing style a request names. "" or "default" is the bundle's default style: its
    // name and the duration_predictor graph ("" for the name on a bundle that declares no timing styles). Any other name
    // must be a style the bundle declares.
    std::pair<std::string, std::string> timing_style(const std::string& name) const;
    void set_decoder_noise(DecoderNoiseFn source) { decoder_noise_ = std::move(source); }
    // The spoken row of the style table (0 when the bundle has no table).
    int64_t spoken_mode() const { return spoken_mode_; }
    // The styles speech may ask for: the rows the duration and pitch graphs were trained on (v5); spoken alone before.
    const std::vector<std::string>& speech_styles() const { return speech_styles_; }
    // (the style's row, whether intensity and pace are set) for speech in `style` ("" = spoken). Only the styles of
    // speech_styles() can be spoken; a style trained with neither intensity nor pace (controls.delivery_modes.controls_absent,
    // the score-free rap rows) takes neither.
    std::pair<int64_t, bool> speech_style(const std::string& style) const;
    // v5: a target never holds fewer phones than this while the passage has a neighbour to join (0: no such rule).
    int64_t min_target_phones() const { return min_target_phones_; }
    // v5: frames of rendered contour the pitch predictor takes as its prefix (0: none), and the sounded-pause mark the
    // streaming loop puts on every punctuation pause inside a passage (empty: no marks).
    int pitch_prefix_width() const { return pitch_prefix_width_; }
    const std::string& pause_mark() const { return pause_mark_; }
    // controls.delivery_modes.ids when enabled (empty on v3 bundles and v4 bundles without singing).
    const std::map<std::string, int64_t>& delivery_modes() const { return singing_.mode_ids; }
    const SingingControls& singing() const { return singing_; }
    bool supports_singing() const { return singing_.enabled(); }
    const std::map<std::string, DecoderSpec>& decoders() const { return decoders_; }
    // Whether the bundle has graphs for `decoder` (vocos always; bigvgan where exported for this backend).
    bool has_decoder(const std::string& decoder) const;
    std::vector<std::string> available_decoders() const;  // sorted
    // The largest bucket with a graph for `decoder` (0 when this backend has none).
    int64_t decoder_max_frames(const std::string& decoder) const;
    const std::map<std::string, std::pair<double, double>>& pitch_edges() const { return pitch_edges_; }
    double melody_center() const { return melody_center_; }
    // The graph inputs and pitch shift for a request: what it leaves out takes the voice's default; `resolved` (optional)
    // receives {intensity, pace, pitch} as used. A further control the bundle declares (controls.delivery.layout) is given,
    // and in `resolved`, only when the request or the voice's defaults set it; one the bundle does not declare is refused.
    DeliveryTensors delivery_tensors(const std::string& voice, const Delivery& delivery, Json* resolved = nullptr) const;
    // A further control (index into kDeliveryExtraControls): its place in the graphs' delivery input (-1: the bundle does
    // not declare it), the languages it is given for (empty: every language), and whether `language` is one of them (a
    // language matches "en" as "en" or "en_*").
    int extra_place(std::size_t index) const { return extra_controls_[index].declared ? extra_controls_[index].place : -1; }
    const std::vector<std::string>& extra_languages(std::size_t index) const { return extra_controls_[index].languages; }
    bool control_given(std::size_t index, const std::string& language) const;
    // `delivery` (Engine::delivery_tensors of `voice`) for a style trained without intensity and pace: every slot absent.
    // Where the bundle takes the pace of such a style as a scale of its durations (controls.delivery.duration_pace_default
    // {mode: "absent", scale: {per_unit, uncontrolled_styles: true}}) and `pace_given`, the pace is kept for that scale alone and slot 1
    // holds what it holds without a request.
    void without_controls(DeliveryTensors& delivery, const std::string& voice, bool pace_given) const;
    bool style_pace_scales() const { return duration_pace_uncontrolled_; }
    // The speech styles a request may give a pace in: every style trained with intensity and pace, and a style trained
    // without them where its pace scales its durations (style_pace_scales()). In speech_styles() order.
    std::vector<std::string> speech_styles_with_pace() const;
    // {"ranges": {control: [low, high]}, "defaults": {voice: {control: value}}, "units": {...}}.
    Json delivery_info() const;
    // Pitch contour [2, frames] -> the flow's melody input [frames, 3] (pitch shifted and soft-limited, voicing, flag).
    std::vector<float> melody(const std::vector<float>& contour, int64_t frames, const std::string& voice, double shift) const;
    // Pitch contour [2, frames] -> Hz per latent frame for a decoder that takes pitch: the pitch line the flow was given
    // (shifted, then soft-limited), continuous through unvoiced frames; the voicing channel is not used.
    std::vector<float> speech_pitch(const std::vector<float>& contour, int64_t frames, const std::string& voice, double shift) const;
    // A sung contour or score melody [frames, 3] -> Hz per latent frame, 0 where its flag (the third value) is not set.
    std::vector<float> sung_pitch(const std::vector<float>& contour, int64_t frames) const;
    // Hz per latent frame for a target sung from the score alone (no contour): the score's own melody [frames, 3]. The one
    // place that decides the decoder's pitch when the flow is given no contour.
    std::vector<float> score_pitch(const std::vector<float>& melody, int64_t frames) const { return sung_pitch(melody, frames); }
    std::string release() const;
    std::vector<int64_t> bucket_frames() const;

    const Voice& voice(const std::string& id) const;
    std::string resolve_language(const std::string& voice, const std::string& language) const;  // empty: the voice default
    int64_t voice_index(const std::string& voice) const;
    int64_t language_index(const std::string& language) const;

    Phonemized phonemize(const std::string& text, const std::string& language, bool nonverbal = true);
    std::vector<int64_t> context_ids(const std::vector<std::string>& phones) const;

    // Frames per phone of the target. `style` (v5): the style row fed to the duration graph; the spoken row by default.
    // `timing_style`: the timing style whose duration graph predicts them (timing_style()); empty: the bundle's default.
    std::vector<int> durations(const Sentence& sentence, int64_t voice, int64_t language, const DeliveryTensors& delivery, double speed,
                               std::optional<int64_t> style = std::nullopt, const std::string& timing_style = {});
    // Latents for one target. With `request.sung`, the score's melody (and mode and guidance) replaces the pitch predictor,
    // and the noise function's pitch rows are unused.
    SentenceResult synthesize_sentence(const Sentence& sentence, const SentenceRequest& request);
    // Waveform for `latents` [latent_dim, frames], decoded after up to decode_context frames of left context.
    std::vector<float> decode(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request);

    // Cancellation: a request records cancel_generation() when it is issued and passes it to begin_request();
    // request_cancel() then stops every request issued before it, including one still waiting for the runtime.
    uint64_t cancel_generation() const { return cancel_generation_.load(); }
    void begin_request(uint64_t generation) { active_generation_ = generation; }
    void request_cancel() { cancel_generation_.fetch_add(1); }

private:
    struct Bucket {
        int64_t frames;
        std::string vector_estimator, vocoder, pitch_estimator;
        std::string vector_flow;  // optional: every flow step in one graph, for fused_sampler_/fused_steps_
        // Optional graphs without the prefix tokens, for targets that have no prefix (a chain's first target). Masked
        // prefix keys contribute nothing, so they return what the full graphs return there, for less work.
        std::string vector_estimator_first, vector_flow_first;
        // v5_2, optional: the pitch graph for singing from the score (controls.delivery_modes.singing.pitch_model).
        std::string sung_pitch_estimator;
    };
    // The pitch contour [length, 3] of a target sung from the score, sampled by the bucket's pitch graph from `noise` [2, length]:
    // (the written note carried through rests plus the sampled offset, where voiced and a note sounds, else 0; voiced; voiced).
    // `level` and `follow` change the offset first (sung_pitch_offset); off and 1 use it as sampled.
    std::vector<float> score_contour(const Bucket& bucket, const std::vector<float>& melody, const std::vector<int64_t>& expanded_ids,
                                     const std::vector<int>& durations, int64_t voice_id, const std::vector<uint8_t>& latent_mask, int64_t length,
                                     const std::vector<float>& noise, double follow = 1.0, bool level = false);
    Graph& graph(const std::string& component);
    GraphOutput run(const std::string& component, const std::vector<TensorView>& inputs);
    const Bucket& bucket(int64_t frames) const;
    void validate() const;
    void validate_v5() const;
    void validate_v5_2() const;
    void validate_nonverbal_marks(bool required) const;
    // decode() through a decoder that takes pitch and noise.
    std::vector<float> decode_pitched(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request, const DecoderSpec& spec);
    void load_decoders();
    void load_decoder_windows(const Json& declared);
    // The smallest bucket of at least `frames` with a graph for `decoder`, and that graph.
    std::pair<int64_t, std::string> decoder_bucket(const std::string& decoder, int64_t frames) const;
    // decode() for a decoder with a window: fixed windows through one bucket graph, hard cuts between the frames each keeps.
    std::vector<float> decode_windowed(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request, const DecoderSpec& spec);
    // decode_pitched through the window's one bucket graph (engine.py _decode_pitched_windowed).
    std::vector<float> decode_pitched_windowed(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request, const DecoderSpec& spec);
    // The delivery graph inputs for a target: with fewer than min_spoken_phones spoken phones only its side, where the
    // bundle declares one (training set no measured control on such short views; the side belongs to the sentence).
    void target_delivery(const std::vector<std::string>& phones, const DeliveryTensors& delivery, float values[5], uint8_t present[5]) const;
    // The duration graph's delivery for a target: target_delivery, with the pace slot absent where the bundle declares that
    // (controls.delivery.duration_pace_default): when the pace is 0 under mode "absent", at every pace (value 0) where that
    // mode carries a scale.
    void duration_delivery(const std::vector<std::string>& phones, const DeliveryTensors& delivery, float values[5], uint8_t present[5]) const;
    double pause_scale(const DeliveryTensors& delivery) const;
    // What the predicted frames of spoken phones are multiplied by: exp(per_unit * pace) under the key's scale (pace as
    // for pause_scale, whatever the length of the target), 1 otherwise.
    double speech_scale(const DeliveryTensors& delivery) const;
    // The pace that scales a target's durations: slot 1 x z_scale where the slot is set, else the pace kept by
    // without_controls, else 0.
    double duration_pace(const DeliveryTensors& delivery) const;
    const std::vector<float>& identity(int64_t voice_row) const;  // v5: the voice's fixed identity vector

    std::unique_ptr<Backend> backend_;  // declared first: graphs are destroyed before their backend
    std::string bundle_dir_;
    Json manifest_;
    std::map<std::string, int> phone_to_id_;
    std::vector<std::string> id_to_token_;
    std::map<std::string, int64_t> voice_to_id_, language_to_id_, bits_;
    std::vector<Voice> voices_;
    std::vector<Bucket> buckets_;
    std::vector<std::pair<int64_t, std::string>> g2p_buckets_;  // optional narrower G2P inputs (text tokens, component), smallest first
    // Optional narrower span graphs (phones, duration component, context encoder component), smallest first: padding is
    // masked and positions are absolute, so the narrowest graph that holds the span gives the same values.
    struct SpanBucket {
        int64_t phones;
        std::string duration, context, pitch_context;
    };
    std::vector<SpanBucket> span_buckets_;
    const SpanBucket* span_bucket(std::size_t phones) const;
    std::string fused_sampler_;
    int fused_steps_ = 0;
    std::size_t span_width_ = 512, context_phones_ = 180;
    int prefix_frames_ = 96, decode_context_ = 48, latent_dim_ = 24, latent_hop_ = 512, sample_rate_ = 24000;
    int default_steps_ = 8;
    int64_t min_target_frames_ = 64, max_target_frames_ = 420;
    std::string default_sampler_ = "heun";
    // Delivery (controls.delivery, controls.pace_pauses) and pitch (controls.pitch).
    double z_scale_ = 5.0, z_limit_ = 2.5, pace_pause_per_sd_ = 0.0;
    int min_spoken_phones_ = 4;
    // controls.delivery.duration_pace_default. "absent": a pace of 0 is absent on the duration graph. With a scale
    // {per_unit} beside it every pace is, and the frames predicted for speech are multiplied by exp(per_unit * pace).
    bool duration_pace_absent_ = false, duration_pace_scaled_ = false, duration_pace_uncontrolled_ = false;
    double duration_pace_per_unit_ = 0.0;
    // controls.delivery.intensity_scale {default, voices}: the requested intensity is multiplied by the voice's scale on its
    // way to the graphs.
    double intensity_scale_default_ = 1.0;
    std::map<std::string, double> intensity_scales_;
    double ranges_[3][2] = {{-2.0, 2.0}, {-2.0, 2.0}, {-2.0, 2.0}};
    std::map<std::string, std::array<double, 3>> voice_defaults_;
    // controls.delivery.layout.slots {side, pitch_height}: {place, z_scale, z_limit[, graph_limit][, languages]}. A request is
    // clamped into [low, high] (the bundle's range for the control, else -limit to limit, limit being graph_limit or
    // z_limit) and packed at `place` as clip(value, -limit, limit) / scale.
    struct ExtraControl {
        bool declared = false;
        int place = -1;
        double scale = 1.0, limit = 0.0;
        double low = -std::numeric_limits<double>::infinity(), high = std::numeric_limits<double>::infinity();
        std::vector<std::string> languages;
    };
    std::array<ExtraControl, 2> extra_controls_{};
    std::map<std::string, std::array<std::optional<double>, 2>> voice_extra_defaults_;
    double pitch_center_ = 10.0, pitch_scale_ = 6.0, melody_center_ = 16.65, melody_scale_ = 24.0, voiced_threshold_ = 0.5, knee_ = 2.0;
    std::map<std::string, std::pair<double, double>> pitch_edges_;
    std::string pitch_context_ = "pitch_context_encoder", pitch_sampler_ = "euler";
    int pitch_steps_ = 4;
    double pitch_start_scale_ = 1.0, pitch_start_seconds_ = 1.0;  // controls.pitch.start_noise; a scale of 1: the noise as drawn
    // v4: delivery modes, singing settings and decoders.
    std::string graph_contract_;
    bool feeds_delivery_mode_ = false;
    bool v5_ = false, v5_2_ = false;
    std::string default_decoder_ = "vocos";
    bool takes_pitch_ = false;  // a decoder of the bundle takes pitch: targets keep theirs
    // How pitch becomes Hz (controls.decoders.<name>.f0): speech 100 * 2^((c0 * scale + center) / 12), sung
    // 440 * 2^((c0 * scale + center - 69) / 12).
    double f0_speech_hz_ = 100.0, f0_speech_scale_ = 6.0, f0_speech_center_ = 10.0;
    double f0_sung_hz_ = 440.0, f0_sung_scale_ = 24.0, f0_sung_center_ = 60.0;
    std::optional<CreakRule> creak_;
    std::optional<EdgeSilence> edge_silence_;
    std::vector<std::pair<std::string, std::string>> timing_styles_;  // controls.timing_styles: {style, its duration graph}
    std::string timing_default_;
    bool sung_pitch_graphs_ = false;
    int sung_pitch_steps_ = 8;
    bool sung_pitch_heun_ = true;
    // v5_2: {duration and pitch row: flow row} of the speech styles, where the bundle numbers a style apart on the flow graph
    // (controls.delivery_modes.flow_ids).
    std::map<int64_t, int64_t> flow_rows_;
    DecoderNoiseFn decoder_noise_;
    int64_t spoken_mode_ = 0;
    std::vector<std::string> speech_styles_ = {"spoken"};
    std::set<std::string> uncontrolled_styles_;  // speech styles trained with the intensity and pace slots absent
    int64_t min_target_phones_ = 0;
    std::map<int64_t, std::vector<float>> identity_;  // voice row -> its fixed identity vector (assets.voice_identity)
    int64_t identity_dim_ = 0;
    int pitch_prefix_width_ = 0;
    std::string pause_mark_;
    SingingControls singing_;
    std::map<std::string, DecoderSpec> decoders_;
    std::map<std::string, std::vector<std::pair<int64_t, std::string>>> decoder_graphs_;  // decoder -> (frames, component), smallest first
    std::unique_ptr<G2P> g2p_;
    std::mutex graphs_mutex_;
    std::map<std::string, std::unique_ptr<Graph>> graphs_;
    std::atomic<uint64_t> cancel_generation_{0};
    uint64_t active_generation_ = 0;
};

}  // namespace scyllasband
