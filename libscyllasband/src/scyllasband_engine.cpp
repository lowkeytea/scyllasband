#include "scyllasband_engine.h"

#include "scyllasband_noise.h"
#include "scyllasband_score.h"
#include "scyllasband_text.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>

namespace scyllasband {

const char* const kGraphContract = "scyllasband_measured_controls_v3";
const char* const kGraphContractV4 = "scyllasband_measured_controls_v4";
const char* const kGraphContractV5 = "scyllasband_measured_controls_v5";
const char* const kGraphContractV5_1 = "scyllasband_measured_controls_v5_1";
const char* const kGraphContractV5_2 = "scyllasband_measured_controls_v5_2";
const char* const kGraphContractV5_3 = "scyllasband_measured_controls_v5_3";  // v5_2 for a model trained with non-verbal marks
bool is_v5_2_contract(const std::string& contract) { return contract == kGraphContractV5_2 || contract == kGraphContractV5_3; }

bool is_v5_contract(const std::string& contract) {
    return contract == kGraphContractV5 || contract == kGraphContractV5_1 || is_v5_2_contract(contract);
}

std::vector<float> speech_block_f0(const std::vector<float>& latent_hz) {
    const std::size_t T = latent_hz.size();
    std::vector<float> log_hz(T), out(2 * T);
    for (std::size_t t = 0; t < T; ++t) log_hz[t] = std::log(latent_hz[t]);
    for (std::size_t t = 0; t < T; ++t) {
        const float before = log_hz[t == 0 ? 0 : t - 1], here = log_hz[t], after = log_hz[t + 1 < T ? t + 1 : T - 1];
        out[2 * t] = std::exp(0.25f * before + 0.75f * here);
        out[2 * t + 1] = std::exp(0.75f * here + 0.25f * after);
    }
    return out;
}

std::vector<float> sung_block_f0(const std::vector<float>& latent_hz) {
    const int64_t T = static_cast<int64_t>(latent_hz.size());
    std::vector<float> out(static_cast<std::size_t>(2 * T), 0.0f);
    if (T == 0) return out;
    auto voiced = [&](int64_t t) { return latent_hz[static_cast<std::size_t>(t)] > 1.0f; };
    auto log_of = [&](int64_t t) { return static_cast<double>(std::log(std::max(latent_hz[static_cast<std::size_t>(t)], 1.0f))); };
    bool any = false, all = true;
    for (int64_t m = 0; m < 2 * T; ++m) {
        const double x = std::max(static_cast<double>(m) / 2.0 - 0.25, 0.0), base = std::floor(x);   // the first block holds the first frame
        const int64_t a = std::clamp<int64_t>(static_cast<int64_t>(base), 0, T - 1), b = std::min<int64_t>(a + 1, T - 1);
        const double w = std::clamp(x - base, 0.0, 1.0);
        const int64_t near = w < 0.5 ? a : b;
        float value = 0.0f;
        if (voiced(a) && voiced(b)) value = static_cast<float>(std::exp(log_of(a) * (1.0 - w) + log_of(b) * w));
        else if (voiced(near)) value = latent_hz[static_cast<std::size_t>(near)];
        out[static_cast<std::size_t>(m)] = value;
        any = any || value != 0.0f;
        all = all && value != 0.0f;
    }
    if (!any || all) return out;
    // Bridge every 0 in a straight line between the voiced blocks on either side; the ends are held.
    const int64_t count = 2 * T;
    int64_t previous = -1;
    for (int64_t m = 0; m < count; ++m) {
        if (out[static_cast<std::size_t>(m)] != 0.0f) {
            previous = m;
            continue;
        }
        int64_t next = m;
        while (next < count && out[static_cast<std::size_t>(next)] == 0.0f) ++next;
        for (int64_t i = m; i < next; ++i) {
            double value;
            if (previous < 0) value = out[static_cast<std::size_t>(next)];
            else if (next >= count) value = out[static_cast<std::size_t>(previous)];
            else {
                const double left = out[static_cast<std::size_t>(previous)], right = out[static_cast<std::size_t>(next)];
                value = left + (right - left) * static_cast<double>(i - previous) / static_cast<double>(next - previous);
            }
            out[static_cast<std::size_t>(i)] = static_cast<float>(value);
        }
        m = next - 1;
    }
    return out;
}

std::pair<int64_t, int64_t> edge_silence(std::vector<float>& audio, const std::vector<std::string>& phones, const std::vector<int>& durations,
                                         bool lead, bool tail, int64_t ramp, int64_t hop) {
    const std::size_t count = std::min(phones.size(), durations.size());
    auto quiet = [&](std::size_t i) { return phones[i].rfind("<", 0) == 0 || durations[i] == 0; };
    std::size_t first = 0, last = count;
    while (first < count && quiet(first)) ++first;
    while (last > first && quiet(last - 1)) --last;
    const int64_t total = static_cast<int64_t>(audio.size());
    int64_t lead_frames = 0, tail_frames = 0;
    for (std::size_t i = 0; i < first; ++i) lead_frames += durations[i];
    for (std::size_t i = last; i < count; ++i) tail_frames += durations[i];
    int64_t lead_samples = lead ? std::min(lead_frames * hop, total) : 0, tail_samples = tail ? std::min(tail_frames * hop, total) : 0;
    if (lead_samples <= ramp) lead_samples = 0;
    if (tail_samples <= ramp) tail_samples = 0;
    const float step = ramp > 1 ? 1.0f / static_cast<float>(ramp - 1) : 0.0f;
    if (lead_samples) {
        std::fill_n(audio.begin(), lead_samples - ramp, 0.0f);
        for (int64_t i = 0; i < ramp; ++i) audio[static_cast<std::size_t>(lead_samples - ramp + i)] *= static_cast<float>(i) * step;
    }
    if (tail_samples) {
        std::fill(audio.begin() + (total - tail_samples + ramp), audio.end(), 0.0f);
        for (int64_t i = 0; i < ramp; ++i) audio[static_cast<std::size_t>(total - tail_samples + i)] *= static_cast<float>(ramp - 1 - i) * step;
    }
    return {lead_samples, tail_samples};
}

void shape_start_noise(float* row, std::size_t frames, double slow_scale, double limit) {
    if (frames == 0 || slow_scale == 1.0 || !(limit > 0.0)) return;
    const double count = static_cast<double>(frames), pi = 3.14159265358979323846;
    const std::size_t slow = static_cast<std::size_t>(std::min(count, std::ceil(limit)));
    std::vector<double> values(row, row + frames), slow_part(frames, 0.0), cosine(frames);
    for (std::size_t k = 0; k < slow; ++k) {
        const double norm = std::sqrt((k == 0 ? 1.0 : 2.0) / count);
        double part = 0.0;
        for (std::size_t t = 0; t < frames; ++t) {
            cosine[t] = norm * std::cos(pi * (2.0 * static_cast<double>(t) + 1.0) * static_cast<double>(k) / (2.0 * count));
            part += values[t] * cosine[t];
        }
        for (std::size_t t = 0; t < frames; ++t) slow_part[t] += part * cosine[t];
    }
    for (std::size_t t = 0; t < frames; ++t) row[t] = static_cast<float>(values[t] - (1.0 - slow_scale) * slow_part[t]);
}

CreakRecord creak_trim(std::vector<float>& contour, const std::vector<std::string>& phones, const std::vector<int>& durations,
                       const CreakRule& rule, double scale, double center, double voiced_threshold, std::optional<bool> applies) {
    const std::size_t T = contour.size() / 2;
    const std::size_t count = std::min(phones.size(), durations.size());
    std::vector<uint8_t> sonorant(count, 0), held(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        if (phones[i].rfind("<", 0) == 0) continue;
        for (char32_t ch : unicode::decode(phones[i])) sonorant[i] = sonorant[i] || rule.sonorant_chars.find(ch) != std::u32string::npos;
    }
    if (!rule.statement_ends.empty()) {
        auto token = [&](std::ptrdiff_t i) { return phones[static_cast<std::size_t>(i)].rfind("<", 0) == 0; };
        auto frames = [&](std::ptrdiff_t i) { return durations[static_cast<std::size_t>(i)] > 0; };
        auto voiced_kind = [&](std::ptrdiff_t i) { return sonorant[static_cast<std::size_t>(i)] != 0; };
        for (std::size_t end = 0; end < count; ++end) {
            if (!rule.statement_ends.count(phones[end])) continue;
            std::ptrdiff_t i = static_cast<std::ptrdiff_t>(end) - 1;
            while (i >= 0 && token(i)) --i;
            while (i >= 0 && !token(i) && !(voiced_kind(i) && frames(i))) --i;
            for (; i >= 0 && !token(i) && (voiced_kind(i) || !frames(i)); --i) held[static_cast<std::size_t>(i)] = sonorant[static_cast<std::size_t>(i)];
        }
    }
    // `every`: the vowel and sonorant frames; `mask`: those of them the rule covers.
    std::vector<uint8_t> every, mask;
    every.reserve(T);
    mask.reserve(T);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t length = static_cast<std::size_t>(std::max(durations[i], 0));
        every.insert(every.end(), length, sonorant[i]);
        mask.insert(mask.end(), length, sonorant[i] && !held[i] ? 1 : 0);
    }
    if (mask.size() != T) throw std::invalid_argument("creak rule: the phone durations do not cover the contour");
    const float* pitch = contour.data();
    float* voicing = contour.data() + T;
    const float floor = static_cast<float>(2.0 * voiced_threshold - 1.0);
    CreakRecord record;
    std::vector<float> voiced_pitch;
    std::size_t masked = 0, unvoiced_masked = 0, voiced_all = 0;
    double voicing_sum = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
        const bool voiced = voicing[t] > floor;
        if (voiced) {
            voicing_sum += static_cast<double>(voicing[t]);
            ++voiced_all;
        }
        if (every[t] && voiced) voiced_pitch.push_back(pitch[t] * static_cast<float>(scale) + static_cast<float>(center));
        if (every[t] && !mask[t]) ++record.skipped;
        if (!mask[t]) continue;
        ++masked;
        if (!voiced) ++unvoiced_masked;
    }
    if (masked == 0 || voiced_pitch.empty()) return record;
    std::sort(voiced_pitch.begin(), voiced_pitch.end());
    const std::size_t middle = voiced_pitch.size() / 2;
    const double median = voiced_pitch.size() % 2 ? voiced_pitch[middle] : (voiced_pitch[middle - 1] + voiced_pitch[middle]) / 2.0f;
    const double share = static_cast<double>(unvoiced_masked) / static_cast<double>(masked);
    record.measured = true;
    record.share = record.after = share;
    record.median_st = median;
    if ((applies ? !*applies : median < rule.min_median_st) || share <= rule.target) return record;
    const double keep = rule.target / share;
    const float on = static_cast<float>(voicing_sum / static_cast<double>(voiced_all));
    std::vector<uint8_t> flagged(T);
    for (std::size_t t = 0; t < T; ++t) flagged[t] = mask[t] && !(voicing[t] > floor);
    double carry = 0.0;
    for (std::size_t t = 0; t < T;) {
        if (!flagged[t]) {
            ++t;
            continue;
        }
        std::size_t end = t;
        while (end < T && flagged[end]) ++end;
        const double want = static_cast<double>(end - t) * keep + carry;
        const std::size_t kept = static_cast<std::size_t>(std::floor(want + 1e-9));
        carry = want - static_cast<double>(kept);
        for (std::size_t i = t; i + kept < end; ++i) voicing[i] = on;
        t = end;
    }
    std::size_t left = 0;
    for (std::size_t t = 0; t < T; ++t) left += mask[t] && !(voicing[t] > floor);
    record.applied = true;
    record.after = static_cast<double>(left) / static_cast<double>(masked);
    return record;
}

namespace {

const char* const kContractVersion = "1.0.0";
// A dash typed with no spaces around it ("a\u2014dream") interrupts the word before it: its pause lasts at least this long.
const double kTightDashPauseSeconds = 0.3;
const std::vector<std::string> kDurationInputs = {"span_phone_ids", "span_segment_ids", "span_mask", "voice_id", "language_id",
                                                  "delivery_values", "delivery_present"};
const std::vector<std::string> kContextInputs = {"span_context_phone_ids", "span_context_segment_ids", "span_context_mask"};
const std::vector<std::string> kVectorInputs = {"noise", "time", "expanded_phone_ids", "voice_id", "language_id", "delivery_values",
                                                "delivery_present", "latent_mask", "span_context_hidden", "prefix_latents", "prefix_mask",
                                                "expanded_boundary_event_ids", "expanded_modifier_event_ids", "expanded_phone_phase",
                                                "expanded_phone_log_duration", "expanded_sentence_type_ids", "expanded_melody"};
const std::vector<std::string> kPitchInputs = {"noise", "time", "expanded_phone_ids", "voice_id", "language_id", "delivery_values",
                                               "delivery_present", "latent_mask", "span_context_hidden", "expanded_boundary_event_ids",
                                               "expanded_modifier_event_ids", "expanded_phone_phase", "expanded_phone_log_duration",
                                               "expanded_sentence_type_ids"};
const std::vector<std::string> kVocoderInputs = {"latents", "latent_mask", "voice_id", "language_id", "emotion_id"};
const std::vector<std::string> kFlowInputs = {"noise", "expanded_phone_ids", "voice_id", "language_id", "delivery_values", "delivery_present",
                                              "latent_mask", "span_context_hidden", "prefix_latents", "prefix_mask", "expanded_boundary_event_ids",
                                              "expanded_modifier_event_ids", "expanded_phone_phase", "expanded_phone_log_duration",
                                              "expanded_sentence_type_ids", "expanded_melody"};
// v4: the flow graphs also take the delivery mode id (contract.py VECTOR_INPUTS_V4).
const char* const kDeliveryModeInput = "delivery_mode_id";
std::vector<std::string> with_mode(std::vector<std::string> inputs) {
    inputs.emplace_back(kDeliveryModeInput);
    return inputs;
}
const std::vector<std::string> kVectorInputsV4 = with_mode(kVectorInputs);
const std::vector<std::string> kFlowInputsV4 = with_mode(kFlowInputs);
// v5 (contract.py DURATION_INPUTS_V5, VECTOR_INPUTS_V5, PITCH_INPUTS_V5): the duration, pitch and flow graphs take the voice's
// identity vector and then a style row (style_id on the duration graph, delivery_mode_id on the pitch and flow graphs); the
// pitch graphs take the contour rendered so far as a prefix before them.
std::vector<std::string> with_inputs(std::vector<std::string> inputs, std::initializer_list<const char*> more) {
    for (const char* name : more) inputs.emplace_back(name);
    return inputs;
}
const char* const kIdentityInput = "identity_reference";
const std::vector<std::string> kDurationInputsV5 = with_inputs(kDurationInputs, {kIdentityInput, "style_id"});
const std::vector<std::string> kVectorInputsV5 = with_inputs(kVectorInputs, {kIdentityInput, kDeliveryModeInput});
const std::vector<std::string> kFlowInputsV5 = with_inputs(kFlowInputs, {kIdentityInput, kDeliveryModeInput});
const std::vector<std::string> kPitchInputsV5 = with_inputs(kPitchInputs, {"prefix_latents", "prefix_mask", kIdentityInput, kDeliveryModeInput});
// v5_2 (contract.py VECTOR_INPUTS_V5_2, VOCODER_INPUTS_V5_2): the flow graphs take the sung contour last, and the decoder
// graphs take pitch and noise instead of the three ids.
const std::vector<std::string> kVectorInputsV5_2 = with_inputs(kVectorInputsV5, {"expanded_contour"});
const std::vector<std::string> kFlowInputsV5_2 = with_inputs(kFlowInputsV5, {"expanded_contour"});
const std::vector<std::string> kVocoderInputsV5_2 = {"latents", "latent_mask", "f0", "noise"};
const double kA4Midi = 69.0;  // the MIDI note of the sung pitch reference (440 Hz)
const uint64_t kDecoderNoiseSalt = 0xD1B54A32D192ED03ULL;  // a target's decoder noise is a draw apart from its flow noise
const std::vector<std::string> kRequiredAssets = {"phone_vocab", "voice_index", "language_index", "g2p_config", "g2p_tokenizer", "g2p_language_map"};

std::map<std::string, int64_t> load_index(const std::string& path) {
    std::map<std::string, int64_t> out;
    const Json rows = Json::parse_file(path);
    for (const Json& row : rows.elements()) out[row.get("id").str()] = row.get("index").integer();
    return out;
}

template <typename T>
std::vector<T> pad(const std::vector<T>& values, std::size_t width, T fill = T{}) {
    std::vector<T> out(width, fill);
    std::copy_n(values.begin(), std::min(values.size(), width), out.begin());
    return out;
}

TensorView view(DType type, std::vector<int64_t> shape, const void* data) { return TensorView{type, std::move(shape), data}; }

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

const std::string kTimingGraph = "duration_predictor";  // the duration graph: the default timing style's
const std::string kDefaultTiming = "default";           // what a request says for the bundle's default timing style

// controls.timing_styles, where a bundle declares it: {style, its duration graph} in the manifest's order, and the default
// style in `fallback`; nothing and "" for a bundle with one timing. A style's name is lower case and not "default", and the
// default style's graph is duration_predictor: what a runtime that does not read the key runs.
std::vector<std::pair<std::string, std::string>> declared_timing_styles(const Json& controls, std::string* fallback) {
    std::vector<std::pair<std::string, std::string>> styles;
    fallback->clear();
    const Json& block = controls.get("timing_styles");
    if (block.is_null()) return styles;
    bool well_formed = block.is_object() && block.get("styles").is_object() && block.get("styles").size() > 0 && block.get("default").is_string() &&
                       (!block.has("component") || block.get("component").str() == kTimingGraph);
    bool has_default = false;
    if (well_formed) {
        for (const auto& [name, spec] : block.get("styles").items()) {
            const std::string graph = spec.get(kTimingGraph).str();
            well_formed = well_formed && !name.empty() && name != kDefaultTiming && !graph.empty() &&
                          name == unicode::encode(unicode::lower(unicode::strip(unicode::decode(name))));
            has_default = has_default || (name == block.get("default").str() && graph == kTimingGraph);
            styles.emplace_back(name, graph);
        }
    }
    if (!well_formed || !has_default) {
        throw std::invalid_argument("Bundle controls.timing_styles must give styles {name: {duration_predictor: component}} under lower-case "
                                    "names other than 'default', and a default among them whose graph is duration_predictor");
    }
    *fallback = block.get("default").str();
    return styles;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Engine

Engine::Engine(const BackendOptions& options) : Engine(options, make_backend(options)) {}

Engine::Engine(const BackendOptions& options, std::unique_ptr<Backend> backend) : backend_(std::move(backend)), bundle_dir_(options.bundle_dir) {
    const std::filesystem::path manifest_path = std::filesystem::path(bundle_dir_) / "manifest.json";
    if (!std::filesystem::is_regular_file(manifest_path)) throw std::invalid_argument("No manifest.json in " + bundle_dir_);
    manifest_ = Json::parse_file(manifest_path.string());
    validate();
    backend_->configure(manifest_);
    const Json& assets = manifest_.get("assets");
    const Json& controls = manifest_.get("controls");
    graph_contract_ = controls.get("graph_input_contract").str();
    // v5: each voice's fixed identity vector is a graph input, the duration and pitch graphs take the style row too, the
    // pitch predictor takes the contour rendered so far as a prefix, and pauses after punctuation carry the sounded-pause
    // mark by default (controls.pause_marks).
    v5_ = is_v5_contract(graph_contract_);
    v5_2_ = is_v5_2_contract(graph_contract_);
    // v4 and v5 flows take the delivery mode id on every call (the spoken row for speech); v3 flows have no such input.
    feeds_delivery_mode_ = graph_contract_ == kGraphContractV4 || v5_;
    const Json& modes = controls.get("delivery_modes");
    if (feeds_delivery_mode_ && modes.get("enabled").boolean(false)) {
        for (const auto& [mode, id] : modes.get("ids").items()) singing_.mode_ids[mode] = id.integer();
        // v5_2: a style the flow alone has a row for (the sung row) is listed in flow_ids only; it takes that row.
        for (const auto& [mode, id] : modes.get("flow_ids").items()) singing_.mode_ids.emplace(mode, id.integer());
        const Json& singing = modes.get("singing");
        for (const Json& mode : singing.get("modes").elements()) singing_.modes.push_back(mode.str());
        singing_.sampler = unicode::encode(unicode::lower(unicode::decode(singing.get("sampler").str("heun"))));
        singing_.steps = static_cast<int>(singing.get("steps").integer(8));
        singing_.decoder = singing.get("decoder").str("vocos");
        singing_.guidance = singing.get("guidance").num(1.0);
        singing_.guidance_stated = singing.has("guidance");
        if (!singing.get("guidance_steps").str().empty()) singing_.guidance_steps = singing.get("guidance_steps").str();
        const Json& floor = singing.get("register_floor");  // a note name such as F2, or a MIDI number
        if (floor.is_number()) singing_.register_floor = static_cast<int>(floor.integer());
        else if (!floor.is_null()) singing_.register_floor = note_to_midi(floor.str());
        singing_.midi_center = singing.get("melody").get("midi_center").num(60.0);
        singing_.midi_scale = singing.get("melody").get("midi_scale").num(24.0);
        for (const auto& [voice_id, center] : singing.get("voice_midi_center").items()) singing_.voice_center[voice_id] = center.num();
        singing_.v5 = v5_;
        for (const auto& [alias, style] : modes.get("aliases").items()) singing_.aliases.emplace_back(alias, style.str());
        if (v5_) {   // the planning rules the bundle declares for its sung phrases
            singing_.syllable_timing = singing.get("timing").get("syllable_per_note").boolean(false);
            const Json& room = singing.get("phrase_room");
            if (room.is_object()) {
                singing_.phrase_room = true;
                singing_.to_next_phrase = room.get("to_next_phrase").boolean(false);
                singing_.last_phrase_seconds = room.get("last_phrase_seconds").num(0.0);
            }
            const Json& fade = singing.get("phrase_fade");
            if (fade.is_object()) {
                singing_.phrase_fade = true;
                singing_.fade_seconds = fade.get("fade_seconds").num(0.03);
                singing_.silent_tail_seconds = fade.get("silent_tail_seconds").num(0.0);
            }
            const Json& marks = singing.get("gap_marks");
            if (marks.is_object()) {
                singing_.rest_mark = marks.get("token").str();
                singing_.sounded_rest_frames = static_cast<int>(marks.get("min_frames").integer(1));
                singing_.mark_after_first_word = marks.get("after_first_word").boolean(true);
            }
            for (const auto& [from, to] : singing.get("diction").get("substitute").items()) singing_.diction.emplace_back(from, to.str());
            const Json& fit = singing.get("consonant_fit");
            if (fit.is_object()) {
                singing_.consonant_fit = true;
                for (const auto& [name, phones] : fit.get("classes").items()) {
                    std::vector<std::string> members;
                    for (const Json& phone : phones.elements()) members.push_back(phone.str());
                    const std::string suffix = "_first_chars";   // a class may be written <class>_first_chars
                    const bool suffixed = name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
                    singing_.consonant_classes.emplace_back(suffixed ? name.substr(0, name.size() - suffix.size()) : name, std::move(members));
                }
                for (const Json& ch : fit.get("strip").elements()) singing_.fit_strip += unicode::decode(ch.str());
                for (const Json& ch : fit.get("vowel_first_chars").elements()) singing_.fit_vowels += unicode::decode(ch.str());
                for (const auto& [name, lengths] : fit.get("targets").items()) {
                    const bool listed = std::any_of(singing_.consonant_classes.begin(), singing_.consonant_classes.end(),
                                                    [&](const auto& item) { return item.first == name; });
                    if (lengths.size() != 3 || !listed) {
                        throw std::invalid_argument("This bundle's consonant fit must give [initial, medial, final] frames for classes it lists");
                    }
                    singing_.consonant_targets[name] = {static_cast<int>(lengths.elements()[0].integer()), static_cast<int>(lengths.elements()[1].integer()),
                                                        static_cast<int>(lengths.elements()[2].integer())};
                }
            }
            const Json& beat = singing.get("beat_shift");
            if (beat.is_object()) {
                singing_.beat_shift = true;
                singing_.beat_margin = static_cast<int>(beat.get("vowel_donor_margin_frames").integer(0));
                singing_.beat_silence = beat.get("silence_token").str("<sil>");
            }
        }
    }
    auto spoken = singing_.mode_ids.find("spoken");
    spoken_mode_ = spoken == singing_.mode_ids.end() ? 0 : spoken->second;
    if (v5_) {
        // The styles speech may ask for: the rows the duration graph was trained on, and the pitch graph too where the
        // bundle lists its own (validate_v5 checked the table).
        const Json& pitched = modes.get("pitch_styles_trained");
        speech_styles_.clear();
        for (const Json& style : modes.get("duration_styles_trained").elements()) {
            const auto listed = [&](const Json& item) { return item.str() == style.str(); };
            if (pitched.is_null() || std::any_of(pitched.elements().begin(), pitched.elements().end(), listed)) speech_styles_.push_back(style.str());
        }
    }
    for (const Json& style : modes.get("controls_absent").get("styles").elements()) uncontrolled_styles_.insert(style.str());
    const Json& flow_ids = modes.get("flow_ids");
    if (singing_.enabled() && flow_ids.is_object()) {
        for (const std::string& style : speech_styles_) {
            if (!flow_ids.get(style).is_number()) {
                throw std::invalid_argument("This bundle gives no flow row (controls.delivery_modes.flow_ids) for " + style);
            }
            flow_rows_[singing_.mode_ids.at(style)] = flow_ids.get(style).integer();
        }
    }
    auto asset = [&](const std::string& key) { return bundle_dir_ + "/" + assets.get(key).str(); };

    Json vocab = Json::parse_file(asset("phone_vocab"));
    const Json& token_to_id = vocab.has("token_to_id") ? vocab.get("token_to_id") : vocab;
    for (const auto& [token, id] : token_to_id.items()) {
        phone_to_id_[token] = static_cast<int>(id.integer());
        if (id.integer() >= static_cast<int64_t>(id_to_token_.size())) id_to_token_.resize(static_cast<std::size_t>(id.integer()) + 1);
        id_to_token_[static_cast<std::size_t>(id.integer())] = token;
    }
    voice_to_id_ = load_index(asset("voice_index"));
    language_to_id_ = load_index(asset("language_index"));
    bits_ = modifier_bits(phone_to_id_);
    // Optional (controls.nonverbal_marks): where the manifest states the marks' modifier bits, they are the vocabulary's.
    for (const char* key : {"marker", "long"}) {
        const Json& mark = controls.get("nonverbal_marks").get(key);
        auto bit = bits_.find(mark.get("token").str());
        if (bit != bits_.end() && mark.get("modifier_bit").is_number() && bit->second != mark.get("modifier_bit").integer()) {
            throw std::invalid_argument("Bundle non-verbal mark '" + bit->first + "' states modifier bit " + std::to_string(mark.get("modifier_bit").integer()) +
                                        ", but the phone vocabulary gives it " + std::to_string(bit->second));
        }
    }
    for (const auto& entry : singing_.diction) {   // sung diction and the gap mark name phones of the vocabulary
        if (!phone_to_id_.count(entry.second)) throw std::invalid_argument("This bundle's sung diction names phones outside its vocabulary: " + entry.second);
    }
    if (!singing_.rest_mark.empty() && !phone_to_id_.count(singing_.rest_mark)) {
        throw std::invalid_argument("This bundle's gap mark '" + singing_.rest_mark + "' is not in its phone vocabulary");
    }
    if (v5_) {
        const Json table = Json::parse_file(asset("voice_identity"));
        identity_dim_ = table.get("dim").integer();
        for (const auto& [voice_id, vector] : table.get("voices").items()) {
            auto row = voice_to_id_.find(voice_id);
            if (row == voice_to_id_.end()) continue;
            std::vector<float> values;
            for (const Json& value : vector.elements()) values.push_back(static_cast<float>(value.num()));
            if (static_cast<int64_t>(values.size()) != identity_dim_) throw std::invalid_argument("Identity vector of " + voice_id + " has the wrong size");
            identity_[row->second] = std::move(values);
        }
        const Json& prefix = controls.get("pitch").get("prefix");
        pitch_prefix_width_ = prefix.get("enabled").boolean(false) ? static_cast<int>(prefix.get("max_frames").integer(0)) : 0;
        const Json& marks = controls.get("pause_marks");
        if (marks.get("default").str() == "all") pause_mark_ = marks.get("token").str();  // in the vocabulary: validate_v5
    }

    const Json& span = controls.get("span_conditioning");
    span_width_ = static_cast<std::size_t>(span.get("context_max_phones").integer(512));
    context_phones_ = static_cast<std::size_t>(span.get("context_phones_each_side").integer(180));
    prefix_frames_ = static_cast<int>(controls.get("prefix_conditioning").get("max_frames").integer(96));
    decode_context_ = static_cast<int>(controls.get("decoding").get("context_frames").integer(48));
    latent_dim_ = static_cast<int>(manifest_.get("audio").get("latent_dim").integer(24));
    latent_hop_ = static_cast<int>(manifest_.get("audio").get("latent_hop_length").integer(512));
    sample_rate_ = static_cast<int>(manifest_.get("audio").get("sample_rate").integer(24000));
    default_steps_ = static_cast<int>(controls.get("steps").get("default").integer(8));
    default_sampler_ = controls.get("sampler").get("default").str("heun");
    for (const Json& b : controls.get("target_buckets").get("buckets").elements()) {
        buckets_.push_back(Bucket{b.get("latent_frames").integer(), b.get("vector_estimator").str(), b.get("vocoder").str(),
                                  b.get("pitch_estimator").str(), b.get("vector_flow").str(), b.get("vector_estimator_first").str(),
                                  b.get("vector_flow_first").str()});
    }
    const Json& pitch_model = modes.get("singing").get("pitch_model");
    if (v5_2_ && pitch_model.is_object()) {
        const std::string key = pitch_model.get("bucket_key").str("sung_pitch_estimator");
        std::size_t index = 0;
        for (const Json& b : controls.get("target_buckets").get("buckets").elements()) {
            const std::string component = b.get(key).str();
            if (!component.empty() && !manifest_.get("components").get(component).get("artifacts").get(backend_->name()).is_null()) {
                buckets_[index].sung_pitch_estimator = component;
                sung_pitch_graphs_ = true;
            }
            ++index;
        }
        sung_pitch_steps_ = static_cast<int>(pitch_model.get("sampler").get("steps").integer(8));
        sung_pitch_heun_ = unicode::encode(unicode::lower(unicode::decode(pitch_model.get("sampler").get("default").str("heun")))) == "heun";
    }
    std::sort(buckets_.begin(), buckets_.end(), [](const Bucket& a, const Bucket& b) { return a.frames < b.frames; });
    load_decoders();
    if (!decoders_.count("vocos")) {
        for (const auto& [name, decoder] : decoders_) {
            if (decoder.component == "vocoder") default_decoder_ = name;
        }
    }
    for (const auto& [name, decoder] : decoders_) {
        if (!decoder.takes_pitch) continue;
        takes_pitch_ = true;
        const Json& f0 = controls.get("decoders").get(name).get("f0");
        f0_speech_hz_ = f0.get("speech").get("reference_hz").num(100.0);
        f0_speech_scale_ = f0.get("speech").get("scale").num(controls.get("pitch").get("scale").num(6.0));
        f0_speech_center_ = f0.get("speech").get("center").num(controls.get("pitch").get("center").num(10.0));
        f0_sung_hz_ = f0.get("sung").get("reference_hz").num(440.0);
        f0_sung_scale_ = f0.get("sung").get("pitch_scale").num(24.0);
        f0_sung_center_ = f0.get("sung").get("midi_center").num(60.0);
    }
    const Json& creak = controls.get("creak_rule");
    if (creak.is_object()) {
        CreakRule rule;
        rule.on_by_default = creak.get("default").boolean(false);
        rule.target = creak.get("target").num(0.1);
        rule.min_median_st = creak.get("min_median_st").num(7.0);
        rule.sonorant_chars = unicode::decode(creak.get("sonorant_chars").str());
        if (creak.get("styles").is_array()) {
            for (const Json& style : creak.get("styles").elements()) {
                auto row = singing_.mode_ids.find(style.str());
                if (style.str() == "spoken") rule.rows.insert(spoken_mode_);
                else if (row != singing_.mode_ids.end()) rule.rows.insert(row->second);
            }
        } else {
            rule.rows.insert(spoken_mode_);
        }
        const Json& statement_end = creak.get("statement_end");
        if (statement_end.get("skip").str() == "last_stretch" && statement_end.get("ends").is_array()) {
            for (const Json& token : statement_end.get("ends").elements()) rule.statement_ends.insert(token.str());
        }
        const Json& applies = creak.get("applies");
        if (applies.get("by").str() == "voice") {
            rule.voices.emplace();
            if (applies.get("voices").is_array()) {
                for (const Json& voice : applies.get("voices").elements()) rule.voices->insert(voice.str());
            }
        }
        creak_ = std::move(rule);
    }
    const Json& edges = controls.get("edge_silence");
    if (edges.is_object()) {
        EdgeSilence rule;
        rule.on_by_default = edges.get("default").boolean(false);
        rule.ramp = edges.get("ramp_samples").integer(480);
        for (const Json& style : edges.get("styles").elements()) rule.styles.insert(style.str());
        edge_silence_ = std::move(rule);
    }
    singing_.guidance_enabled = !(modes.get("singing").get("guidance_enabled").type() == Json::Type::boolean &&
                                  !modes.get("singing").get("guidance_enabled").boolean());
    auto singing_decoder = decoders_.find(singing_.decoder);
    singing_.decoder_required = v5_ && !(singing_decoder != decoders_.end() && singing_decoder->second.optional);
    // v2 was trained on targets of 64 to 420 latent frames (about 1.4 to 9 seconds): shorter targets lose their prosody and
    // longer ones their intelligibility. A bundle can state its own as controls.chunking.min/max_target_frames.
    min_target_frames_ = controls.get("chunking").get("min_target_frames").integer(64);
    max_target_frames_ = controls.get("chunking").get("max_target_frames").integer(420);
    if (!buckets_.empty()) max_target_frames_ = std::min(max_target_frames_, buckets_.back().frames);
    // v5: a target never holds fewer phones than this (stress and length marks and <tokens> not counted) while the passage
    // has a neighbour to join; shorter than anything the flow trained on, a lone "Really." came out squeezed.
    min_target_phones_ = controls.get("chunking").get("min_target_phones").integer(v5_ ? 12 : 0);
    // Optional (Apple bundles): fused flow graphs for one sampler and step count, and narrower G2P inputs.
    fused_sampler_ = controls.get("fused_flow").get("sampler").str();
    fused_steps_ = static_cast<int>(controls.get("fused_flow").get("steps").integer(0));
    for (const Json& b : controls.get("g2p_buckets").elements()) g2p_buckets_.emplace_back(b.get("text_tokens").integer(), b.get("component").str());
    std::sort(g2p_buckets_.begin(), g2p_buckets_.end());
    for (const Json& b : controls.get("span_buckets").elements()) {
        span_buckets_.push_back(SpanBucket{b.get("phones").integer(), b.get("duration_predictor").str(), b.get("vector_context_encoder").str(),
                                           b.get("pitch_context_encoder").str()});
    }
    std::sort(span_buckets_.begin(), span_buckets_.end(), [](const SpanBucket& a, const SpanBucket& b) { return a.phones < b.phones; });
    // Optional (controls.timing_styles): the bundle's timing styles and its default (timing_style()). Without the key the
    // bundle has one timing, the duration_predictor graph.
    timing_styles_ = declared_timing_styles(controls, &timing_default_);
    const Json& delivery = controls.get("delivery");
    z_scale_ = delivery.get("z_scale").num(5.0);
    z_limit_ = delivery.get("z_limit").num(2.5);
    min_spoken_phones_ = static_cast<int>(delivery.get("min_spoken_phones").integer(4));
    const Json& pace_default = delivery.get("duration_pace_default");
    duration_pace_absent_ = pace_default.get("mode").str() == "absent";
    const Json& pace_scale = pace_default.get("scale");
    duration_pace_scaled_ = duration_pace_absent_ && pace_scale.is_object();
    duration_pace_per_unit_ = duration_pace_scaled_ ? pace_scale.get("per_unit").num(0.0) : 0.0;
    duration_pace_uncontrolled_ = duration_pace_scaled_ && pace_scale.get("uncontrolled_styles").boolean(false);
    const Json& intensity_scale = delivery.get("intensity_scale");
    intensity_scale_default_ = intensity_scale.get("default").num(1.0);
    if (intensity_scale.get("voices").is_object()) {
        for (const auto& [voice_id, scale] : intensity_scale.get("voices").items()) intensity_scales_[voice_id] = scale.num(intensity_scale_default_);
    }
    for (std::size_t i = 0; i < 3; ++i) {
        const Json& range = delivery.get("ranges").get(kDeliveryControls[i]);
        if (range.size() == 2) {
            ranges_[i][0] = range.elements()[0].num(ranges_[i][0]);
            ranges_[i][1] = range.elements()[1].num(ranges_[i][1]);
        }
    }
    const Json& slots = delivery.get("layout").get("slots");
    for (std::size_t i = 0; i < 2; ++i) {
        ExtraControl& control = extra_controls_[i];
        const Json& slot = slots.get(kDeliveryExtraControls[i]);
        if (slot.is_object()) {
            control.declared = true;
            control.place = static_cast<int>(slot.get("place").integer(-1));
            control.scale = slot.get("z_scale").num(0.0);
            control.limit = slot.get("graph_limit").is_number() ? slot.get("graph_limit").num() : slot.get("z_limit").num(0.0);
            for (const Json& item : slot.get("languages").elements()) {
                std::string language = unicode::encode(unicode::lower(unicode::strip(unicode::decode(item.str()))));
                std::replace(language.begin(), language.end(), '-', '_');
                control.languages.push_back(language);
            }
            const bool taken = i == 1 && extra_controls_[0].declared && extra_controls_[0].place == control.place;
            if (taken || control.place < 2 || control.place > 4 || !(control.scale > 0.0) || !(control.limit > 0.0) ||
                control.limit / control.scale > 0.5 + 1e-9) {
                throw std::invalid_argument("controls.delivery.layout: a further control needs a place of its own from 2 to 4 and a limit that packs within 0.5");
            }
            control.low = -control.limit;
            control.high = control.limit;
        }
        const Json& range = delivery.get("ranges").get(kDeliveryExtraControls[i]);
        if (range.size() == 2) {
            control.low = range.elements()[0].num(control.low);
            control.high = range.elements()[1].num(control.high);
        }
    }
    for (const auto& [voice_id, values] : delivery.get("defaults").items()) {
        std::array<double, 3> defaults{};
        for (std::size_t i = 0; i < 3; ++i) defaults[i] = values.get(kDeliveryControls[i]).num(0.0);
        voice_defaults_[voice_id] = defaults;
        std::array<std::optional<double>, 2> further{};
        for (std::size_t i = 0; i < 2; ++i) {
            if (!values.get(kDeliveryExtraControls[i]).is_number()) continue;
            if (!extra_controls_[i].declared) {
                throw std::invalid_argument("controls.delivery.defaults gives " + voice_id + " a " + kDeliveryExtraControls[i] +
                                            " the bundle does not declare (controls.delivery.layout)");
            }
            further[i] = values.get(kDeliveryExtraControls[i]).num();
        }
        if (further[0] || further[1]) voice_extra_defaults_[voice_id] = further;
    }
    pace_pause_per_sd_ = controls.get("pace_pauses").get("per_sd").num(0.0);
    const Json& pitch = controls.get("pitch");
    pitch_center_ = pitch.get("center").num(10.0);
    pitch_scale_ = pitch.get("scale").num(6.0);
    melody_center_ = pitch.get("melody_center").num(16.65);
    melody_scale_ = pitch.get("melody_scale").num(24.0);
    voiced_threshold_ = pitch.get("voiced_threshold").num(0.5);
    knee_ = pitch.get("knee").num(2.0);
    pitch_context_ = pitch.get("context_encoder").str("pitch_context_encoder");
    pitch_sampler_ = unicode::encode(unicode::lower(unicode::decode(pitch.get("sampler").get("default").str("euler"))));
    pitch_steps_ = static_cast<int>(pitch.get("steps").get("default").integer(4));
    // Optional (controls.pitch.start_noise {slow_scale, slow_seconds}): the pitch row of the pitch graph's start noise has its
    // parts slower than slow_seconds multiplied by slow_scale for each spoken target (shape_start_noise).
    const Json& start_noise = pitch.get("start_noise");
    if (!start_noise.is_null()) {
        const double scale = start_noise.get("slow_scale").num(-1.0), seconds = start_noise.get("slow_seconds").num(0.0);
        if (!start_noise.is_object() || !start_noise.get("slow_scale").is_number() || !start_noise.get("slow_seconds").is_number() ||
            !(scale >= 0.0) || !(seconds > 0.0) || !std::isfinite(scale) || !std::isfinite(seconds)) {
            throw std::invalid_argument("Bundle controls.pitch.start_noise must give slow_scale (0 or more) and slow_seconds (above 0)");
        }
        pitch_start_scale_ = scale;
        pitch_start_seconds_ = seconds;
    }
    for (const auto& [voice_id, edges] : pitch.get("edges").items()) {
        pitch_edges_[voice_id] = {edges.elements().at(0).num(), edges.elements().at(1).num()};
    }
    for (const Json& v : manifest_.get("voices").elements()) {
        Voice voice{v.get("id").str(), {}, v.get("default_language").str()};
        for (const Json& language : v.get("languages").elements()) voice.languages.push_back(language.str());
        voices_.push_back(std::move(voice));
    }
    // Each voice's sung centre: the manifest's voice_midi_center, else the middle of its spoken pitch edges (semitones on the
    // melody scale, whose melody_center is C4) moved onto the singing melody's MIDI scale.
    if (singing_.enabled()) {
        for (const Voice& voice : voices_) {
            auto edges = pitch_edges_.find(voice.id);
            if (singing_.voice_center.count(voice.id) || edges == pitch_edges_.end()) continue;
            singing_.voice_center[voice.id] = (edges->second.first + edges->second.second) / 2 - melody_center_ + singing_.midi_center;
        }
    }
    g2p_ = std::make_unique<G2P>(bundle_dir_, manifest_, phone_to_id_, [this](const std::vector<int64_t>& ids, int64_t& symbols) {
        // Padding is masked, so the narrowest G2P graph that holds the text gives the same logits.
        int64_t length = static_cast<int64_t>(ids.size()), used = length;
        while (used > 1 && ids[static_cast<std::size_t>(used - 1)] == g2p_->text_pad()) --used;
        std::string component = "g2p";
        for (const auto& [tokens, name] : g2p_buckets_) {
            if (tokens >= used && tokens < length) {
                component = name;
                length = tokens;
                break;
            }
        }
        GraphOutput out = run(component, {view(DType::i64, {1, length}, ids.data())});
        symbols = out.shape.empty() ? 0 : out.shape.back();
        return std::move(out.values);
    });
}

Engine::~Engine() {
    graphs_.clear();
    g2p_.reset();
}

void Engine::validate() const {
    if (manifest_.get("contract_version").str() != kContractVersion) {
        throw std::invalid_argument("Bundle contract_version '" + manifest_.get("contract_version").str() + "' != '" + kContractVersion + "'");
    }
    const Json& controls = manifest_.get("controls");
    const std::string contract = controls.get("graph_input_contract").str();
    const bool v4 = contract == kGraphContractV4, v5 = is_v5_contract(contract), v5_2 = is_v5_2_contract(contract);
    if (contract != kGraphContract && !v4 && !v5) {
        throw std::invalid_argument("Bundle graph contract '" + contract + "' is not supported by this runtime (expected one of '" + kGraphContract +
                                    "', '" + kGraphContractV4 + "', '" + kGraphContractV5 + "', '" + kGraphContractV5_1 + "', '" + kGraphContractV5_2 + "', '" + kGraphContractV5_3 +
                                    "'). Download the current model.");
    }
    const std::vector<std::string>& vector_inputs = v5_2 ? kVectorInputsV5_2 : v5 ? kVectorInputsV5 : v4 ? kVectorInputsV4 : kVectorInputs;
    const std::vector<std::string>& duration_inputs = v5 ? kDurationInputsV5 : kDurationInputs;
    const std::vector<std::string>& pitch_inputs = v5 ? kPitchInputsV5 : kPitchInputs;
    const std::vector<std::string>& flow_inputs = v5_2 ? kFlowInputsV5_2 : v5 ? kFlowInputsV5 : v4 ? kFlowInputsV4 : kFlowInputs;
    const std::vector<std::string>& vocoder_inputs = v5_2 ? kVocoderInputsV5_2 : kVocoderInputs;
    const Json& assets = manifest_.get("assets");
    for (const std::string& key : kRequiredAssets) {
        const std::string rel = assets.get(key).str();
        if (rel.empty() || !std::filesystem::is_regular_file(std::filesystem::path(bundle_dir_) / rel)) {
            throw std::invalid_argument("Bundle asset '" + key + "' is missing (" + rel + ")");
        }
    }
    const Json& buckets = controls.get("target_buckets").get("buckets");
    if (buckets.size() == 0) throw std::invalid_argument("Bundle declares no latent-frame buckets");
    std::vector<std::pair<std::string, const std::vector<std::string>*>> expected = {
        {"g2p", nullptr}, {"duration_predictor", &duration_inputs}, {"vector_context_encoder", &kContextInputs},
        {controls.get("pitch").get("context_encoder").str("pitch_context_encoder"), &kContextInputs}};
    // A speech decoder that declares a window (controls.decoders.<name>.window) decodes every length through its window's
    // graph, so a bucket may leave it out; at least one bucket names it.
    bool windowed = false, named = false;
    for (const auto& [name, spec] : controls.get("decoders").items()) {
        windowed = windowed || (spec.get("component").str("vocoder") == "vocoder" && spec.get("window").get("frames").integer(0) > 0);
    }
    for (const Json& b : buckets.elements()) named = named || !b.get("vocoder").str().empty();
    if (windowed && !named) throw std::invalid_argument("Bundle buckets name no vocoder (a windowed decoder needs its window's bucket)");
    for (const Json& b : buckets.elements()) {
        if (b.get("pitch_estimator").str().empty()) throw std::invalid_argument("Bundle bucket has no pitch_estimator");
        expected.emplace_back(b.get("vector_estimator").str(), &vector_inputs);
        expected.emplace_back(b.get("pitch_estimator").str(), &pitch_inputs);
        if (!windowed || !b.get("vocoder").str().empty()) expected.emplace_back(b.get("vocoder").str(), &vocoder_inputs);
        if (!b.get("vector_estimator_first").str().empty()) expected.emplace_back(b.get("vector_estimator_first").str(), &vector_inputs);
        if (!b.get("vector_flow").str().empty()) expected.emplace_back(b.get("vector_flow").str(), &flow_inputs);
        if (!b.get("vector_flow_first").str().empty()) expected.emplace_back(b.get("vector_flow_first").str(), &flow_inputs);
    }
    for (const Json& b : controls.get("span_buckets").elements()) {
        if (!b.get("duration_predictor").str().empty()) expected.emplace_back(b.get("duration_predictor").str(), &duration_inputs);
        if (!b.get("vector_context_encoder").str().empty()) expected.emplace_back(b.get("vector_context_encoder").str(), &kContextInputs);
        if (!b.get("pitch_context_encoder").str().empty()) expected.emplace_back(b.get("pitch_context_encoder").str(), &kContextInputs);
    }
    // A timing style's graph (controls.timing_styles) is a duration graph: its inputs, and an artifact for this backend.
    std::string default_timing;
    for (const auto& [style, graph] : declared_timing_styles(controls, &default_timing)) expected.emplace_back(graph, &duration_inputs);
    const Json& components = manifest_.get("components");
    const std::string backend = backend_->name();
    for (const auto& [name, inputs] : expected) {
        const Json& spec = components.get(name);
        if (spec.is_null()) throw std::invalid_argument("Bundle component '" + name + "' is missing");
        std::vector<std::string> declared;
        for (const Json& input : spec.get("inputs").elements()) declared.push_back(input.str());
        const std::vector<std::string> want = inputs ? *inputs : std::vector<std::string>{"text"};
        if (declared != want) throw std::invalid_argument("Bundle component '" + name + "' inputs differ from the contract");
        const Json& artifact = spec.get("artifacts").get(backend);
        if (artifact.is_null()) {
            throw std::invalid_argument("Bundle component '" + name + "' has no " + backend + " artifact; this runtime was built for " + backend +
                                        " bundles");
        }
        if (!std::filesystem::exists(std::filesystem::path(bundle_dir_) / artifact.get("path").str())) {  // Apple assets are directories
            throw std::invalid_argument("Bundle component '" + name + "' has no " + backend + " artifact at " + artifact.get("path").str());
        }
    }
    if (v5) validate_v5();
    if (v5_2) validate_v5_2();
    if (v5) validate_nonverbal_marks(contract == kGraphContractV5_3);
    const Json& voices = manifest_.get("voices");
    if (voices.size() == 0) throw std::invalid_argument("Bundle voices must each declare their languages");
    for (const Json& v : voices.elements()) {
        if (v.get("languages").size() == 0) throw std::invalid_argument("Bundle voices must each declare their languages");
        if (controls.get("pitch").get("edges").get(v.get("id").str()).size() != 2) {
            throw std::invalid_argument("Bundle pitch edges lack voice '" + v.get("id").str() + "'");
        }
    }
}

// What a v5 bundle declares beside its graphs (contract.py _validate_v5): an identity vector for every voice, the style
// table with the rows speech may use, and the pause mark it asks for.
void Engine::validate_v5() const {
    const Json& controls = manifest_.get("controls");
    const Json& assets = manifest_.get("assets");
    const std::string rel = assets.get("voice_identity").str();
    if (rel.empty() || !std::filesystem::is_regular_file(std::filesystem::path(bundle_dir_) / rel)) {
        throw std::invalid_argument("Bundle asset 'voice_identity' is missing (" + rel + ")");
    }
    const Json table = Json::parse_file(bundle_dir_ + "/" + rel);
    if (!table.get("dim").is_number() || !table.get("voices").is_object()) {
        throw std::invalid_argument("Bundle asset 'voice_identity' must hold dim and voices {voice: vector}");
    }
    const int64_t dim = table.get("dim").integer();
    for (const Json& voice : manifest_.get("voices").elements()) {
        const std::string id = voice.get("id").str();
        if (static_cast<int64_t>(table.get("voices").get(id).elements().size()) != dim) {
            throw std::invalid_argument("Bundle asset 'voice_identity' has no " + std::to_string(dim) + "-value vector for voice '" + id + "'");
        }
    }
    const Json& modes = controls.get("delivery_modes");
    const Json& ids = modes.get("ids");
    if (!modes.get("enabled").boolean(false) || !ids.is_object() || !ids.has("spoken")) {
        throw std::invalid_argument("A bundle under this graph contract must enable controls.delivery_modes and give its style rows (ids) with a 'spoken' row");
    }
    const Json& trained = modes.get("duration_styles_trained");
    bool spoken = false, known = trained.is_array();
    for (const Json& style : trained.elements()) {
        spoken = spoken || style.str() == "spoken";
        known = known && style.is_string() && ids.has(style.str());
    }
    if (!spoken || !known) {
        throw std::invalid_argument("A bundle under this graph contract must list the styles its duration graph was trained on "
                                    "(controls.delivery_modes.duration_styles_trained: rows of ids, 'spoken' among them)");
    }
    const Json& marks = controls.get("pause_marks");
    const std::string marked = marks.get("default").str();
    if (!marks.is_object() || (marked != "all" && marked != "none")) {
        throw std::invalid_argument("A bundle under this graph contract must state controls.pause_marks.default (all or none)");
    }
    if (marked == "all") {
        const Json vocab = Json::parse_file(bundle_dir_ + "/" + assets.get("phone_vocab").str());
        const Json& token_to_id = vocab.has("token_to_id") ? vocab.get("token_to_id") : vocab;
        if (!marks.get("token").is_string() || !token_to_id.has(marks.get("token").str())) {
            throw std::invalid_argument("Bundle pause mark '" + marks.get("token").str() + "' is not in the phone vocabulary");
        }
    }
}

// controls.nonverbal_marks where a bundle declares it (a v5_3 bundle must; contract.py _validate_nonverbal_marks): both tokens
// in the phone vocabulary, a word list, and the long words among the words.
void Engine::validate_nonverbal_marks(bool required) const {
    const Json& marks = manifest_.get("controls").get("nonverbal_marks");
    if (marks.is_null()) {
        if (required) {
            throw std::invalid_argument("A bundle under this graph contract must declare controls.nonverbal_marks (marker.token, long.token, words)");
        }
        return;
    }
    const Json& words = marks.get("words");
    const Json& long_words = marks.get("long_words");
    if (!marks.is_object() || !words.is_array() || words.size() == 0 || !(long_words.is_null() || long_words.is_array())) {
        throw std::invalid_argument("Bundle controls.nonverbal_marks must give marker.token, long.token and words (a list), and long_words as a list");
    }
    const Json vocab = Json::parse_file(bundle_dir_ + "/" + manifest_.get("assets").get("phone_vocab").str());
    const Json& token_to_id = vocab.has("token_to_id") ? vocab.get("token_to_id") : vocab;
    const Json& mark = marks.get("marker").get("token");
    const Json& long_mark = marks.get("long").get("token");
    if (!mark.is_string() || !long_mark.is_string() || !token_to_id.has(mark.str()) || !token_to_id.has(long_mark.str())) {
        throw std::invalid_argument("Bundle non-verbal marks '" + mark.str() + "' and '" + long_mark.str() + "' are not both in the phone vocabulary");
    }
    std::set<std::string> listed;
    for (const Json& word : words.elements()) listed.insert(word.str());
    for (const Json& word : long_words.elements()) {
        if (!listed.count(word.str())) throw std::invalid_argument("Bundle controls.nonverbal_marks.long_words must be among its words");
    }
}

// What a v5_2 bundle declares beside the v5 tables (contract.py _validate_v5_2): the decoder behind its vocoder graphs, with
// the pitch and noise inputs, and, where it has one, a well-formed creak rule.
void Engine::validate_v5_2() const {
    const Json& controls = manifest_.get("controls");
    const Json* main = nullptr;
    std::string main_name;
    int count = 0;
    for (const auto& [name, spec] : controls.get("decoders").items()) {
        if (spec.get("component").str("vocoder") != "vocoder") continue;
        main = &spec;
        main_name = name;
        ++count;
    }
    if (count != 1) {
        throw std::invalid_argument("A bundle under this graph contract must declare the decoder behind its vocoder graphs "
                                    "(one entry of controls.decoders with component 'vocoder')");
    }
    std::vector<std::string> inputs;
    for (const Json& input : main->get("inputs").elements()) inputs.push_back(input.str());
    if (inputs != kVocoderInputsV5_2) throw std::invalid_argument("Bundle decoder '" + main_name + "' must declare the inputs latents, latent_mask, f0, noise");
    const Json& rule = controls.get("creak_rule");
    if (rule.is_null()) return;
    const double target = rule.get("target").num(-1.0);
    if (!rule.is_object() || rule.get("default").type() != Json::Type::boolean || !rule.get("target").is_number() || !(target > 0.0 && target < 1.0) ||
        !rule.get("min_median_st").is_number() || !rule.get("sonorant_chars").is_string() || rule.get("sonorant_chars").str().empty()) {
        throw std::invalid_argument("Bundle controls.creak_rule must give default (true or false), target (between 0 and 1), min_median_st and "
                                    "sonorant_chars");
    }
}

void Engine::load_decoders() {
    // controls.decoders (v4); a bundle without it has the Vocos vocoder only, as v3 manifests describe it.
    const Json& declared = manifest_.get("controls").get("decoders");
    for (const auto& [name, spec] : declared.items()) {
        DecoderSpec decoder{name, spec.get("component").str("vocoder"), static_cast<int>(spec.get("samples_per_frame").integer(512)), 0};
        decoder.optional = spec.get("required").type() == Json::Type::boolean && !spec.get("required").boolean();
        for (const Json& input : spec.get("inputs").elements()) decoder.takes_pitch = decoder.takes_pitch || input.str() == "f0";
        // "latent_frames * 512" or "latent_frames * 512 - 256" (engine.py _OUTPUT_RULE).
        std::string rule;
        for (char c : spec.get("output_samples").str()) {
            if (!std::isspace(static_cast<unsigned char>(c))) rule += c;
        }
        const std::string head = "latent_frames*";
        if (rule.rfind(head, 0) == 0) {
            const std::string tail = rule.substr(head.size());
            const std::size_t minus = tail.find('-');
            const std::string per = tail.substr(0, minus), shortfall = minus == std::string::npos ? std::string() : tail.substr(minus + 1);
            auto digits = [](const std::string& text) { return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; }); };
            if (digits(per) && (minus == std::string::npos || digits(shortfall))) {
                decoder.samples_per_frame = std::stoi(per);
                decoder.short_samples = shortfall.empty() ? 0 : std::stoi(shortfall);
            }
        }
        decoders_[name] = decoder;
    }
    // A bundle that declares no decoder for its vocoder graphs has Vocos there.
    const bool declared_vocoder = std::any_of(decoders_.begin(), decoders_.end(), [](const auto& item) { return item.second.component == "vocoder"; });
    if (!decoders_.count("vocos") && !declared_vocoder) decoders_["vocos"] = DecoderSpec{"vocos", "vocoder", latent_hop_, latent_hop_ / 2};
    const Json& components = manifest_.get("components");
    const std::string backend = backend_->name();
    for (const auto& [name, decoder] : decoders_) {
        std::vector<std::pair<int64_t, std::string>>& graphs = decoder_graphs_[name];
        for (const Json& b : manifest_.get("controls").get("target_buckets").get("buckets").elements()) {
            const std::string component = b.get(decoder.component).str();
            if (component.empty()) continue;
            if (decoder.component != "vocoder") {  // an optional decoder: checked here, used where this backend has it
                const Json& spec = components.get(component);
                if (spec.is_null()) throw std::invalid_argument("Bundle component '" + component + "' is named by a bucket but missing");
                std::vector<std::string> inputs;
                for (const Json& input : spec.get("inputs").elements()) inputs.push_back(input.str());
                if (inputs != (v5_2_ ? kVocoderInputsV5_2 : kVocoderInputs)) {
                    throw std::invalid_argument("Bundle component '" + component + "' inputs differ from the contract");
                }
                const Json& artifact = spec.get("artifacts").get(backend);
                if (artifact.is_null()) continue;
                if (!std::filesystem::exists(std::filesystem::path(bundle_dir_) / artifact.get("path").str())) {
                    throw std::invalid_argument("Bundle component '" + component + "' has no " + backend + " artifact at " + artifact.get("path").str());
                }
            }
            graphs.emplace_back(b.get("latent_frames").integer(), component);
        }
        std::sort(graphs.begin(), graphs.end());
    }
    load_decoder_windows(declared);
}

namespace {

int64_t window_number(const std::string& text, const std::string& entry) {
    if (text.empty() || !std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; }) || text.size() > 6) {
        throw std::invalid_argument("SCYLLASBAND_DECODER_WINDOW entry '" + entry + "' is not decoder=frames[:context]");
    }
    return std::stoll(text);
}

}  // namespace

void Engine::load_decoder_windows(const Json& declared) {
    for (auto& [name, decoder] : decoders_) {
        const Json& window = declared.get(name).get("window");
        decoder.window_frames = window.get("frames").integer(0);
        decoder.window_context = window.get("context").integer(0);
    }
    // SCYLLASBAND_DECODER_WINDOW overrides the manifest: "bigvgan=256:32" (frames, context), "bigvgan=0" (off).
    const char* value = std::getenv("SCYLLASBAND_DECODER_WINDOW");
    const std::string text = value ? value : "";
    for (std::size_t start = 0; start < text.size();) {
        const std::size_t comma = std::min(text.find(',', start), text.size());
        const std::string entry = text.substr(start, comma - start);
        start = comma + 1;
        if (entry.empty()) continue;
        const std::size_t equals = entry.find('='), colon = entry.find(':');
        if (equals == std::string::npos) throw std::invalid_argument("SCYLLASBAND_DECODER_WINDOW entry '" + entry + "' is not decoder=frames[:context]");
        auto decoder = decoders_.find(entry.substr(0, equals));
        if (decoder == decoders_.end()) throw std::invalid_argument("SCYLLASBAND_DECODER_WINDOW names no decoder of this bundle: '" + entry + "'");
        decoder->second.window_frames = window_number(entry.substr(equals + 1, colon == std::string::npos ? std::string::npos : colon - equals - 1), entry);
        decoder->second.window_context = colon == std::string::npos ? 0 : window_number(entry.substr(colon + 1), entry);
    }
    for (auto& [name, decoder] : decoders_) {
        if (decoder.window_frames <= 0) {
            decoder.window_frames = decoder.window_context = 0;
            continue;
        }
        // Windows stitch whole frames, so only a decoder that returns frames * hop samples can window (BigVGAN, not Vocos).
        if (decoder.short_samples != 0) throw std::invalid_argument("The " + name + " decoder cannot decode in windows (its output is not whole frames)");
        const std::vector<std::pair<int64_t, std::string>>& graphs = decoder_graphs_[name];
        if (!graphs.empty()) decoder.window_frames = decoder_bucket(name, std::min(decoder.window_frames, graphs.back().first)).first;
        if (decoder.window_context < 0 || 2 * decoder.window_context >= decoder.window_frames) {
            throw std::invalid_argument("The " + name + " decoder's window context must leave frames to keep: " + std::to_string(decoder.window_frames) +
                                        " frames, " + std::to_string(decoder.window_context) + " context");
        }
    }
}

bool Engine::has_decoder(const std::string& decoder) const {
    auto found = decoder_graphs_.find(decoder);
    return found != decoder_graphs_.end() && !found->second.empty();
}

std::vector<std::string> Engine::available_decoders() const {
    std::vector<std::string> out;
    for (const auto& [name, graphs] : decoder_graphs_) {
        if (!graphs.empty()) out.push_back(name);
    }
    return out;
}

int64_t Engine::decoder_max_frames(const std::string& decoder) const {
    auto found = decoder_graphs_.find(decoder);
    if (found == decoder_graphs_.end() || found->second.empty()) return 0;
    // A windowed decoder decodes any length through its window's graph, so a bundle may carry only that bucket.
    auto spec = decoders_.find(decoder);
    if (spec != decoders_.end() && spec->second.window_frames > 0) return std::max(found->second.back().first, buckets_.back().frames);
    return found->second.back().first;
}

std::pair<int64_t, std::string> Engine::decoder_bucket(const std::string& decoder, int64_t frames) const {
    auto found = decoder_graphs_.find(decoder);
    if (found == decoder_graphs_.end()) {
        std::string list;
        for (const auto& [name, spec] : decoders_) list += (list.empty() ? "" : ", ") + name;
        throw std::invalid_argument("Unknown decoder '" + decoder + "'; this bundle declares " + list);
    }
    if (found->second.empty()) throw std::invalid_argument("This bundle has no " + decoder + " decoder graphs");
    for (const auto& [size, component] : found->second) {
        if (size >= frames) return {size, component};
    }
    throw OverlongError(std::to_string(frames) + " latent frames to decode, but the " + decoder + " decoder supports at most " +
                        std::to_string(found->second.back().first) + ".");
}

DeliveryTensors Engine::delivery_tensors(const std::string& voice_id, const Delivery& delivery, Json* resolved) const {
    voice(voice_id);
    std::array<double, 3> value{};
    auto found = voice_defaults_.find(voice_id);
    for (std::size_t i = 0; i < 3; ++i) {
        const double fallback = found != voice_defaults_.end() ? found->second[i] : 0.0;
        value[i] = delivery.controls[i] ? std::min(std::max(*delivery.controls[i], ranges_[i][0]), ranges_[i][1]) : fallback;
    }
    // The intensity slot holds the intensity times the voice's scale (controls.delivery.intensity_scale); `resolved` keeps
    // the request's own values.
    // A further control: the request (clamped) or the voice's default, else unset; refused where the bundle has no place for it.
    std::array<std::optional<double>, 2> further{};
    auto further_default = voice_extra_defaults_.find(voice_id);
    std::string unknown;
    int unknown_count = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        const ExtraControl& control = extra_controls_[i];
        if (delivery.extra[i]) {
            further[i] = std::min(std::max(*delivery.extra[i], control.low), control.high);
        } else if (further_default != voice_extra_defaults_.end()) {
            further[i] = further_default->second[i];
        }
        if (further[i] && !control.declared) {
            unknown += (unknown.empty() ? "" : " and ") + std::string(kDeliveryExtraControls[i]);
            ++unknown_count;
        }
    }
    if (unknown_count) {
        throw std::invalid_argument("This model does not take " + unknown + "; leave " + (unknown_count == 1 ? "it" : "them") + " unset");
    }
    auto scaled = intensity_scales_.find(voice_id);
    const double graph[2] = {value[0] * (scaled != intensity_scales_.end() ? scaled->second : intensity_scale_default_), value[1]};
    DeliveryTensors out{};
    for (std::size_t i = 0; i < 2; ++i) {
        out.values[i] = static_cast<float>(std::min(std::max(graph[i], -z_limit_), z_limit_) / z_scale_);
        out.present[i] = 1;
    }
    for (std::size_t i = 0; i < 2; ++i) {
        if (!further[i]) continue;
        const ExtraControl& control = extra_controls_[i];
        out.values[control.place] = static_cast<float>(std::min(std::max(*further[i], -control.limit), control.limit) / control.scale);
        out.present[control.place] = 1;
    }
    out.pitch = value[2];
    if (resolved) {
        Json json{Json::Object{}};
        for (std::size_t i = 0; i < 3; ++i) json.set(kDeliveryControls[i], Json(value[i]));
        for (std::size_t i = 0; i < 2; ++i) {
            if (further[i]) json.set(kDeliveryExtraControls[i], Json(*further[i]));
        }
        *resolved = std::move(json);
    }
    return out;
}

bool Engine::control_given(std::size_t index, const std::string& language) const {
    const std::vector<std::string>& listed = extra_controls_[index].languages;
    return listed.empty() || std::any_of(listed.begin(), listed.end(), [&](const std::string& item) {
        return language == item || language.rfind(item + "_", 0) == 0;
    });
}

Json Engine::delivery_info() const {
    Json ranges{Json::Object{}}, defaults{Json::Object{}}, units{Json::Object{}};
    for (std::size_t i = 0; i < 3; ++i) ranges.set(kDeliveryControls[i], Json(Json::Array{Json(ranges_[i][0]), Json(ranges_[i][1])}));
    Json languages{Json::Object{}};
    for (std::size_t i = 0; i < 2; ++i) {   // a further control is listed only where the bundle declares it
        const ExtraControl& control = extra_controls_[i];
        if (!control.declared) continue;
        ranges.set(kDeliveryExtraControls[i], Json(Json::Array{Json(control.low), Json(control.high)}));
        if (!control.languages.empty()) languages.set(kDeliveryExtraControls[i], Json::array_of(control.languages));
    }
    for (const Voice& v : voices_) {
        Json value{Json::Object{}};
        auto found = voice_defaults_.find(v.id);
        for (std::size_t i = 0; i < 3; ++i) value.set(kDeliveryControls[i], Json(found != voice_defaults_.end() ? found->second[i] : 0.0));
        auto further = voice_extra_defaults_.find(v.id);
        for (std::size_t i = 0; i < 2 && further != voice_extra_defaults_.end(); ++i) {
            if (further->second[i]) value.set(kDeliveryExtraControls[i], Json(*further->second[i]));
        }
        defaults.set(v.id, value);
    }
    units.set("intensity", Json("sd"));
    units.set("pace", Json("sd"));
    units.set("pitch", Json("semitones"));
    if (extra_controls_[0].declared) units.set("side", Json("side"));
    if (extra_controls_[1].declared) units.set("pitch_height", Json("sd"));
    Json out{Json::Object{}};
    out.set("ranges", ranges);
    out.set("defaults", defaults);
    out.set("units", units);
    if (languages.size()) out.set("languages", languages);
    return out;
}

void Engine::target_delivery(const std::vector<std::string>& phones, const DeliveryTensors& delivery, float values[5], uint8_t present[5]) const {
    int spoken = 0;
    for (const std::string& phone : phones) spoken += phone.rfind("<", 0) != 0 && !is_non_acoustic_modifier(phone);
    const bool few = spoken < min_spoken_phones_;
    for (int i = 0; i < 5; ++i) {
        values[i] = delivery.values[i];
        present[i] = few ? 0 : delivery.present[i];
    }
    if (few && extra_controls_[0].declared) present[extra_controls_[0].place] = delivery.present[extra_controls_[0].place];
}

void Engine::duration_delivery(const std::vector<std::string>& phones, const DeliveryTensors& delivery, float values[5], uint8_t present[5]) const {
    target_delivery(phones, delivery, values, present);
    if (duration_pace_scaled_) {
        values[1] = 0.0f;
        present[1] = 0;
    } else if (duration_pace_absent_ && present[1] && values[1] == 0.0f) {
        present[1] = 0;
    }
}

void Engine::without_controls(DeliveryTensors& delivery, const std::string& voice, bool pace_given) const {
    std::fill(std::begin(delivery.present), std::end(delivery.present), uint8_t{0});
    if (!duration_pace_uncontrolled_ || !pace_given) return;
    delivery.style_pace = delivery.values[1];
    delivery.style_pace_set = true;
    delivery.values[1] = delivery_tensors(voice, Delivery{}).values[1];
}

std::vector<std::string> Engine::speech_styles_with_pace() const {
    std::vector<std::string> out;
    for (const std::string& style : speech_styles_) {
        if (speech_style(style).second || duration_pace_uncontrolled_) out.push_back(style);
    }
    return out;
}

double Engine::duration_pace(const DeliveryTensors& delivery) const {
    if (delivery.present[1]) return static_cast<double>(delivery.values[1]) * z_scale_;
    return delivery.style_pace_set ? static_cast<double>(delivery.style_pace) * z_scale_ : 0.0;
}

double Engine::pause_scale(const DeliveryTensors& delivery) const {
    return std::exp(pace_pause_per_sd_ * duration_pace(delivery));
}

double Engine::speech_scale(const DeliveryTensors& delivery) const {
    if (!duration_pace_scaled_) return 1.0;
    return std::exp(duration_pace_per_unit_ * duration_pace(delivery));
}

std::vector<float> Engine::melody(const std::vector<float>& contour, int64_t frames, const std::string& voice, double shift) const {
    const auto edges = pitch_edges_.at(voice);
    const double low = edges.first, high = edges.second, knee = std::min(knee_, (high - low) / 4.0);
    const double top = high - knee, bottom = low + knee;
    const std::size_t T = static_cast<std::size_t>(frames);
    std::vector<float> out(T * 3);
    for (std::size_t t = 0; t < T; ++t) {
        double st = static_cast<double>(contour[t]) * pitch_scale_ + pitch_center_ + shift;
        if (st > top) st = top + knee * std::tanh((st - top) / knee);
        if (st < bottom) st = bottom - knee * std::tanh((bottom - st) / knee);
        const double probability = std::min(std::max((static_cast<double>(contour[T + t]) + 1.0) / 2.0, 0.0), 1.0);
        const double voiced = probability > voiced_threshold_ ? 1.0 : 0.0;
        out[t * 3] = static_cast<float>((st - melody_center_) / melody_scale_ * voiced);
        out[t * 3 + 1] = static_cast<float>(probability);
        out[t * 3 + 2] = static_cast<float>(voiced);
    }
    return out;
}

std::vector<float> Engine::speech_pitch(const std::vector<float>& contour, int64_t frames, const std::string& voice, double shift) const {
    const auto edges = pitch_edges_.at(voice);
    const double low = edges.first, high = edges.second, knee = std::min(knee_, (high - low) / 4.0);
    const double top = high - knee, bottom = low + knee;
    std::vector<float> out(static_cast<std::size_t>(frames));
    for (std::size_t t = 0; t < out.size(); ++t) {
        double st = static_cast<double>(contour[t]) * pitch_scale_ + pitch_center_ + shift;
        if (st > top) st = top + knee * std::tanh((st - top) / knee);
        if (st < bottom) st = bottom - knee * std::tanh((bottom - st) / knee);
        const float line = static_cast<float>((st - pitch_center_) / pitch_scale_);  // channel 0 of the contour the flow was given
        out[t] = static_cast<float>(f0_speech_hz_ * std::pow(2.0, (static_cast<double>(line) * f0_speech_scale_ + f0_speech_center_) / 12.0));
    }
    return out;
}

std::vector<float> Engine::sung_pitch(const std::vector<float>& contour, int64_t frames) const {
    std::vector<float> out(static_cast<std::size_t>(frames), 0.0f);
    for (std::size_t t = 0; t < out.size(); ++t) {
        if (!(contour[t * 3 + 2] > 0.5f)) continue;
        out[t] = static_cast<float>(f0_sung_hz_ * std::pow(2.0, (static_cast<double>(contour[t * 3]) * f0_sung_scale_ + f0_sung_center_ - kA4Midi) / 12.0));
    }
    return out;
}

std::string Engine::release() const { return manifest_.get("controls").get("delivery").get("release_id").str(); }

std::vector<int64_t> Engine::bucket_frames() const {
    std::vector<int64_t> out;
    for (const Bucket& b : buckets_) out.push_back(b.frames);
    return out;
}

const Voice& Engine::voice(const std::string& id) const {
    for (const Voice& v : voices_) {
        if (v.id == id) return v;
    }
    std::vector<std::string> names;
    for (const Voice& v : voices_) names.push_back(v.id);
    std::sort(names.begin(), names.end());
    std::string list;
    for (const std::string& name : names) list += (list.empty() ? "" : ", ") + name;
    throw std::invalid_argument("Unknown voice '" + id + "'; available: " + list);
}

std::string Engine::resolve_language(const std::string& voice_id, const std::string& language) const {
    const Voice& v = voice(voice_id);
    std::string value = unicode::encode(unicode::lower(unicode::strip(unicode::decode(language))));
    if (value.empty()) return v.default_language;
    std::replace(value.begin(), value.end(), '-', '_');
    if (value == "en" || value == "english") return v.default_language;
    if (std::find(v.languages.begin(), v.languages.end(), value) == v.languages.end()) {
        std::string list;
        for (const std::string& l : v.languages) list += (list.empty() ? "" : ", ") + l;
        throw std::invalid_argument("Voice '" + voice_id + "' supports " + list + "; got '" + language + "'");
    }
    return value;
}

int64_t Engine::voice_index(const std::string& voice) const {
    auto it = voice_to_id_.find(voice);
    if (it == voice_to_id_.end()) throw std::invalid_argument("Unknown voice '" + voice + "'");
    return it->second;
}

int64_t Engine::language_index(const std::string& language) const {
    auto it = language_to_id_.find(language);
    if (it == language_to_id_.end()) throw std::invalid_argument("Unknown language '" + language + "'");
    return it->second;
}

Phonemized Engine::phonemize(const std::string& text, const std::string& language, bool nonverbal) {
    return g2p_->phonemize(text, language, nonverbal);
}

std::pair<int64_t, bool> Engine::speech_style(const std::string& style) const {
    std::string name = unicode::encode(unicode::lower(unicode::strip(unicode::decode(style))));
    if (name.empty() || name == "spoken") return {spoken_mode_, true};
    if (!v5_) throw std::invalid_argument("This bundle speaks only in the spoken style, not in --style " + name);
    if (std::find(speech_styles_.begin(), speech_styles_.end(), name) == speech_styles_.end()) {
        std::string list;
        for (const std::string& known : speech_styles_) list += (list.empty() ? "" : ", ") + known;
        throw std::invalid_argument("Style '" + name + "' cannot be spoken" +
                                    (singing_.mode_ids.count(name) ? " (it is a sung style: give a score to sing)" : "") +
                                    ": this bundle's duration and pitch models were trained on " + list);
    }
    return {singing_.mode_ids.at(name), uncontrolled_styles_.count(name) == 0};
}

std::pair<std::string, std::string> Engine::timing_style(const std::string& name) const {
    const std::string value = unicode::encode(unicode::lower(unicode::strip(unicode::decode(name))));
    if (value.empty() || value == kDefaultTiming) return {timing_default_, kTimingGraph};
    if (timing_styles_.empty()) {
        throw std::invalid_argument("This bundle times speech one way: it declares no timing styles (controls.timing_styles), so timing style '" +
                                    value + "' cannot be asked for");
    }
    std::string list;
    for (const auto& [style, graph] : timing_styles_) {
        if (style == value) return {style, graph};
        list += (list.empty() ? "" : ", ") + style;
    }
    throw std::invalid_argument("Unknown timing style '" + value + "'; this bundle has " + list + " (default: " + timing_default_ + ")");
}

std::vector<int64_t> Engine::context_ids(const std::vector<std::string>& phones) const {
    std::vector<int64_t> out;
    for (const std::string& phone : phones) {
        if (phone != kSilencePhone) out.push_back(phone_to_id_.at(phone));
    }
    return out;
}

Graph& Engine::graph(const std::string& component) {
    std::lock_guard<std::mutex> lock(graphs_mutex_);
    std::unique_ptr<Graph>& slot = graphs_[component];
    if (!slot) slot = backend_->open(component, manifest_.get("components").get(component));
    return *slot;
}

GraphOutput Engine::run(const std::string& component, const std::vector<TensorView>& inputs) {
    if (cancel_generation_.load() != active_generation_) throw CancelledError();
    // SCYLLASBAND_TRACE_GRAPHS=1 prints each graph call's component and milliseconds to stderr (content-free).
    static const bool trace = [] {
        const char* value = std::getenv("SCYLLASBAND_TRACE_GRAPHS");
        return value != nullptr && value[0] == '1';
    }();
    if (!trace) return graph(component).run(inputs);
    const auto started = std::chrono::steady_clock::now();
    GraphOutput out = graph(component).run(inputs);
    std::fprintf(stderr, "scyllasband graph %s %.2f ms\n", component.c_str(), elapsed_ms(started));
    return out;
}

const Engine::Bucket& Engine::bucket(int64_t frames) const {
    for (const Bucket& b : buckets_) {
        if (b.frames >= frames) return b;
    }
    throw OverlongError("Predicted " + std::to_string(frames) + " latent frames, but this bundle supports at most " +
                        std::to_string(buckets_.back().frames) + ". Split the text into shorter sentences.");
}

const Engine::SpanBucket* Engine::span_bucket(std::size_t phones) const {
    for (const SpanBucket& b : span_buckets_) {
        if (static_cast<std::size_t>(b.phones) >= phones && static_cast<std::size_t>(b.phones) < span_width_) return &b;
    }
    return nullptr;
}

const std::vector<float>& Engine::identity(int64_t voice_row) const {
    auto found = identity_.find(voice_row);
    if (found == identity_.end()) throw std::invalid_argument("This bundle has no identity vector for voice row " + std::to_string(voice_row));
    return found->second;
}

std::vector<int> Engine::durations(const Sentence& sentence, int64_t voice, int64_t language, const DeliveryTensors& delivery, double speed,
                                   std::optional<int64_t> style, const std::string& timing_style) {
    std::vector<int64_t> target;
    for (const std::string& phone : sentence.phones) target.push_back(phone_to_id_.at(phone));
    if (target.size() > span_width_) {
        throw OverlongError("Sentence has " + std::to_string(target.size()) + " phones, but this bundle supports at most " +
                            std::to_string(span_width_) + ".");
    }
    std::vector<int64_t> before(sentence.before_ids.end() - static_cast<std::ptrdiff_t>(std::min(sentence.before_ids.size(), context_phones_)),
                                sentence.before_ids.end());
    std::vector<int64_t> after(sentence.after_ids.begin(), sentence.after_ids.begin() + static_cast<std::ptrdiff_t>(std::min(sentence.after_ids.size(), context_phones_)));
    auto [span, segments] = balanced_context(before, target, after, span_width_);
    // The narrower duration graphs a bundle may list (controls.span_buckets) are the default timing style's. Another style
    // has the one graph the bundle names for it, which runs at the full span width for every span: padding is masked and
    // positions are absolute, so that gives the values a narrower graph of the style would.
    const std::string timing_graph = this->timing_style(timing_style).second;
    const SpanBucket* narrow = timing_graph == kTimingGraph ? span_bucket(span.size()) : nullptr;
    const std::size_t padded = narrow ? static_cast<std::size_t>(narrow->phones) : span_width_;
    const int64_t width = static_cast<int64_t>(padded);
    std::vector<int64_t> ids = pad(span, padded), segs = pad(segments, padded);
    std::vector<uint8_t> mask = pad(std::vector<uint8_t>(span.size(), 1), padded);
    int64_t voice_id = voice, language_id = language;
    float values[5];
    uint8_t present[5];
    duration_delivery(sentence.phones, delivery, values, present);
    std::vector<TensorView> duration_inputs = {view(DType::i64, {1, width}, ids.data()), view(DType::i64, {1, width}, segs.data()),
                                               view(DType::b8, {1, width}, mask.data()), view(DType::i64, {1}, &voice_id),
                                               view(DType::i64, {1}, &language_id), view(DType::f32, {1, 5}, values),
                                               view(DType::b8, {1, 5}, present)};
    int64_t style_id = style.value_or(spoken_mode_);
    if (v5_) {
        duration_inputs.push_back(view(DType::f32, {1, identity_dim_}, identity(voice).data()));
        duration_inputs.push_back(view(DType::i64, {1}, &style_id));
    }
    GraphOutput frames = run(narrow && !narrow->duration.empty() ? narrow->duration : timing_graph, duration_inputs);
    std::size_t offset = static_cast<std::size_t>(std::count(segments.begin(), segments.end(), int64_t{0}));
    std::vector<float> predicted(frames.values.begin() + static_cast<std::ptrdiff_t>(offset),
                                 frames.values.begin() + static_cast<std::ptrdiff_t>(offset + target.size()));
    std::vector<int> out = frames_to_durations(predicted, sentence.phones, 1.0 / speed, pause_scale(delivery), sentence.min_pauses,
                                               kTightDashPauseSeconds * sample_rate_ / latent_hop_, speech_scale(delivery));
    return v5_ ? opening_minimums(sentence.phones, out, sentence.sentence_starts) : out;
}

SentenceResult Engine::synthesize_sentence(const Sentence& sentence, const SentenceRequest& request) {
    const std::string& voice = request.voice;
    const std::string& language = request.language;
    const DeliveryTensors& delivery = request.delivery;
    static const std::vector<float> kNoPrefix;
    const std::vector<float>& prefix = request.prefix ? *request.prefix : kNoPrefix;
    const int64_t prefix_frames = request.prefix ? request.prefix_frames : 0;
    const int steps = request.steps;
    const std::string& sampler = request.sampler;
    const double speed = request.speed;
    const NoiseFn& noise = request.noise;
    const std::vector<int>* forced_durations = request.durations;
    const SungConditioning* sung = request.sung;
    int64_t voice_id = voice_index(voice), language_id = language_index(language);
    const std::vector<float>* score_melody = sung ? sung->melody : nullptr;
    // The style row: a sung target's mode, a spoken target's style (v5), else the spoken row (0 when the bundle has no table).
    int64_t mode_id = sung ? sung->mode : request.mode.value_or(spoken_mode_);
    const double guidance = sung ? sung->guidance : 1.0;
    if (mode_id != 0 && !feeds_delivery_mode_) throw std::invalid_argument("This bundle has no delivery modes (a v3 bundle); singing needs a v4 bundle");
    std::vector<int> durations = forced_durations ? *forced_durations
                                                  : this->durations(sentence, voice_id, language_id, delivery, speed, mode_id, request.timing_style);
    if (durations.size() != sentence.phones.size()) throw std::invalid_argument("Durations must match the phones");
    int64_t length = 0;
    for (int frames : durations) length += frames;
    if (length <= 0) throw std::invalid_argument("Predicted zero latent frames; cannot synthesize");
    if (score_melody && score_melody->size() != static_cast<std::size_t>(length) * 3) {
        throw std::invalid_argument("melody must be [" + std::to_string(length) + ", 3] (one row per latent frame); got " +
                                    std::to_string(score_melody->size()) + " values");
    }
    const std::vector<float>* sung_contour = sung ? sung->contour : nullptr;
    if (sung_contour && (!score_melody || !v5_2_)) {
        throw std::invalid_argument("contour is the pitch contour of a sung target (one with a melody) on a bundle whose flow takes one");
    }
    if (sung_contour && sung_contour->size() != static_cast<std::size_t>(length) * 3) {
        throw std::invalid_argument("contour must be [" + std::to_string(length) + ", 3] (one row per latent frame); got " +
                                    std::to_string(sung_contour->size()) + " values");
    }
    const Bucket& chosen = bucket(length);
    const int64_t frames = chosen.frames;
    const std::size_t F = static_cast<std::size_t>(frames), D = static_cast<std::size_t>(latent_dim_), P = static_cast<std::size_t>(prefix_frames_);

    std::vector<int64_t> target;
    for (const std::string& phone : sentence.phones) target.push_back(phone_to_id_.at(phone));
    std::vector<int64_t> after(sentence.after_ids.begin(), sentence.after_ids.begin() + static_cast<std::ptrdiff_t>(std::min(sentence.after_ids.size(), context_phones_)));
    std::vector<int64_t> before(sentence.before_ids.end() - static_cast<std::ptrdiff_t>(std::min(sentence.before_ids.size(), context_phones_)),
                                sentence.before_ids.end());
    std::vector<std::string> following;
    for (int64_t id : after) following.push_back(id_to_token_.at(static_cast<std::size_t>(id)));
    FrameEvents events = frame_events(sentence.phones, durations, sentence.word_starts, following, phone_to_id_, bits_);

    auto [span, segments] = balanced_context(before, target, after, span_width_);
    const SpanBucket* narrow = span_bucket(span.size());
    const bool narrow_context = narrow && !narrow->context.empty();
    const std::size_t padded = narrow_context ? static_cast<std::size_t>(narrow->phones) : span_width_;
    const int64_t width = static_cast<int64_t>(padded);
    std::vector<int64_t> span_ids = pad(span, padded), span_segs = pad(segments, padded);
    std::vector<uint8_t> span_mask = pad(std::vector<uint8_t>(span.size(), 1), padded);
    GraphOutput hidden = run(narrow_context ? narrow->context : std::string("vector_context_encoder"), {view(DType::i64, {1, width}, span_ids.data()), view(DType::i64, {1, width}, span_segs.data()),
                                                        view(DType::b8, {1, width}, span_mask.data())});
    // The pitch predictor's own span encoder, at its narrowest graph that holds the span (not needed when a score gives the melody).
    GraphOutput pitch_hidden;
    if (!score_melody) {
        const bool narrow_pitch = narrow && !narrow->pitch_context.empty();
        const std::size_t pitch_padded = narrow_pitch ? static_cast<std::size_t>(narrow->phones) : span_width_;
        const int64_t pitch_width = static_cast<int64_t>(pitch_padded);
        std::vector<int64_t> pitch_span_ids = pad(span, pitch_padded), pitch_span_segs = pad(segments, pitch_padded);
        std::vector<uint8_t> pitch_span_mask = pad(std::vector<uint8_t>(span.size(), 1), pitch_padded);
        pitch_hidden = run(narrow_pitch ? narrow->pitch_context : pitch_context_,
                           {view(DType::i64, {1, pitch_width}, pitch_span_ids.data()), view(DType::i64, {1, pitch_width}, pitch_span_segs.data()),
                            view(DType::b8, {1, pitch_width}, pitch_span_mask.data())});
    }
    float delivery_values[5];
    uint8_t delivery_present[5];
    target_delivery(sentence.phones, delivery, delivery_values, delivery_present);

    std::vector<float> prefix_latents(D * P, 0.0f);
    std::vector<uint8_t> prefix_mask(P, 0);
    const std::size_t kept = static_cast<std::size_t>(std::min<int64_t>(prefix_frames, prefix_frames_));
    for (std::size_t d = 0; d < D && kept; ++d) {
        for (std::size_t t = 0; t < kept; ++t) {
            prefix_latents[d * P + (P - kept) + t] = prefix[d * static_cast<std::size_t>(prefix_frames) + (static_cast<std::size_t>(prefix_frames) - kept) + t];
        }
    }
    for (std::size_t t = P - kept; t < P; ++t) prefix_mask[t] = 1;

    std::vector<uint8_t> latent_mask(F, 0);
    std::fill_n(latent_mask.begin(), static_cast<std::size_t>(length), uint8_t{1});
    std::vector<int64_t> expanded;
    for (std::size_t i = 0; i < target.size(); ++i) expanded.insert(expanded.end(), static_cast<std::size_t>(durations[i]), target[i]);
    expanded = pad(expanded, F);
    std::vector<int64_t> boundary = pad(events.boundary, F), modifier = pad(events.modifier, F), sentence_type = pad(events.sentence, F);
    std::vector<float> phase = pad(events.phase, F), log_duration = pad(events.log_duration, F);

    const std::size_t L = static_cast<std::size_t>(length);
    std::vector<float> x(D * F, 0.0f), noise_values(D * L), pitch_noise(2 * L);
    noise(length, pitch_noise.data(), noise_values.data());

    // Pitch contour: the predictor integrates its own noise over the same frames and events (no audio prefix, no melody).
    // A sung target takes its melody from the score instead: no pitch predictor, no pitch shift, no soft limit.
    std::vector<float> expanded_melody(F * 3, 0.0f);
    const int pitch_steps = pitch_steps_;
    static const std::vector<float> kNoIdentity;
    const std::vector<float>& identity_vector = v5_ ? identity(voice_id) : kNoIdentity;
    // v5: the contour rendered so far, right-aligned; a tail with no voiced frame says nothing about pitch (no prefix).
    const std::size_t W = static_cast<std::size_t>(pitch_prefix_width_);
    std::vector<float> contour_prefix(2 * W, 0.0f);
    std::vector<uint8_t> contour_mask(W, 0);
    std::size_t contour_kept = 0;
    if (v5_ && request.pitch_prefix && request.pitch_prefix_frames > 0 && W > 0) {
        const std::size_t have = static_cast<std::size_t>(request.pitch_prefix_frames), take = std::min(have, W);
        const std::vector<float>& given = *request.pitch_prefix;
        bool voiced = false;
        for (std::size_t t = have - take; t < have; ++t) voiced = voiced || given[have + t] > 0.0f;
        if (voiced) {
            for (std::size_t r = 0; r < 2; ++r) {
                for (std::size_t t = 0; t < take; ++t) contour_prefix[r * W + (W - take) + t] = given[r * have + (have - take) + t];
            }
            for (std::size_t t = W - take; t < W; ++t) contour_mask[t] = 1;
            contour_kept = take;
        }
    }
    std::vector<float> rendered, latent_pitch;
    // v5_2: the flow's contour input, zeros for speech and for a target sung from the score alone.
    std::vector<float> expanded_contour(v5_2_ ? F * 3 : 0, 0.0f);
    if (sung_contour) std::copy(sung_contour->begin(), sung_contour->end(), expanded_contour.begin());
    std::optional<CreakRecord> creak;
    std::vector<float> sampled_contour;
    if (score_melody && v5_2_ && !sung_contour && !chosen.sung_pitch_estimator.empty()) {
        // Singing from the score: the bundle's pitch graph samples the contour the flow and the decoder are given.
        sampled_contour = score_contour(chosen, *score_melody, expanded, durations, voice_id, latent_mask, length, pitch_noise,
                                        sung->pitch_follow, sung->pitch_level);
        std::copy(sampled_contour.begin(), sampled_contour.end(), expanded_contour.begin());
    }
    const std::vector<float>* decoder_contour = sung_contour ? sung_contour : sampled_contour.empty() ? nullptr : &sampled_contour;
    if (score_melody) {
        std::copy(score_melody->begin(), score_melody->end(), expanded_melody.begin());
        if (takes_pitch_) latent_pitch = decoder_contour ? sung_pitch(*decoder_contour, length) : score_pitch(*score_melody, length);
    } else {
    std::vector<float> c(2 * F, 0.0f), c_probe(2 * F);
    for (std::size_t r = 0; r < 2; ++r) std::copy_n(pitch_noise.begin() + static_cast<std::ptrdiff_t>(r * L), L, c.begin() + static_cast<std::ptrdiff_t>(r * F));
    if (pitch_start_scale_ != 1.0) {  // the bundle's own start for the pitch row: drawn or given, the noise is the same
        shape_start_noise(c.data(), L, pitch_start_scale_,
                          2.0 * static_cast<double>(length) * latent_hop_ / sample_rate_ / pitch_start_seconds_);
    }
    float pitch_time = 0.0f;
    auto pitch_velocity = [&](const std::vector<float>& state, float time) {
        pitch_time = time;
        std::vector<TensorView> pitch_inputs = {
            view(DType::f32, {1, 2, frames}, state.data()), view(DType::f32, {1}, &pitch_time),
            view(DType::i64, {1, frames}, expanded.data()), view(DType::i64, {1}, &voice_id), view(DType::i64, {1}, &language_id),
            view(DType::f32, {1, 5}, delivery_values), view(DType::b8, {1, 5}, delivery_present), view(DType::b8, {1, frames}, latent_mask.data()),
            view(DType::f32, pitch_hidden.shape, pitch_hidden.values.data()), view(DType::i64, {1, frames}, boundary.data()),
            view(DType::i64, {1, frames}, modifier.data()), view(DType::f32, {1, frames}, phase.data()),
            view(DType::f32, {1, frames}, log_duration.data()), view(DType::i64, {1, frames}, sentence_type.data())};
        if (v5_) {
            pitch_inputs.push_back(view(DType::f32, {1, 2, pitch_prefix_width_}, contour_prefix.data()));
            pitch_inputs.push_back(view(DType::b8, {1, pitch_prefix_width_}, contour_mask.data()));
            pitch_inputs.push_back(view(DType::f32, {1, identity_dim_}, identity_vector.data()));
            pitch_inputs.push_back(view(DType::i64, {1}, &mode_id));
        }
        return run(chosen.pitch_estimator, pitch_inputs).values;
    };
    const float pn = static_cast<float>(pitch_steps), pn2 = static_cast<float>(2 * pitch_steps);
    for (int step = 0; step < pitch_steps; ++step) {
        std::vector<float> a = pitch_velocity(c, static_cast<float>(static_cast<double>(step) / pitch_steps));
        if (pitch_sampler_ == "heun") {
            for (std::size_t i = 0; i < c.size(); ++i) c_probe[i] = c[i] + a[i] / pn;
            std::vector<float> b = pitch_velocity(c_probe, static_cast<float>(static_cast<double>(step + 1) / pitch_steps));
            for (std::size_t i = 0; i < c.size(); ++i) c[i] = c[i] + (a[i] + b[i]) / pn2;
        } else {
            for (std::size_t i = 0; i < c.size(); ++i) c[i] = c[i] + a[i] / pn;
        }
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t t = 0; t < F; ++t) c[r * F + t] = c[r * F + t] * static_cast<float>(latent_mask[t]);
        }
    }
    std::vector<float> contour(2 * L);
    for (std::size_t r = 0; r < 2; ++r) std::copy_n(c.begin() + static_cast<std::ptrdiff_t>(r * F), L, contour.begin() + static_cast<std::ptrdiff_t>(r * L));
    if (creak_ && creak_->rows.count(mode_id) && request.creak_rule.value_or(creak_->on_by_default)) {
        creak = creak_trim(contour, sentence.phones, durations, *creak_, pitch_scale_, pitch_center_, voiced_threshold_,
                           creak_->voices ? std::optional<bool>(creak_->voices->count(voice) != 0) : std::nullopt);
    }
    std::vector<float> melody_values = melody(contour, length, voice, delivery.pitch);
    if (takes_pitch_) latent_pitch = speech_pitch(contour, length, voice, delivery.pitch);
    std::copy(melody_values.begin(), melody_values.end(), expanded_melody.begin());
    // The contour as the flow heard it, in the predictor's units and without the pitch shift (a shift is added after the
    // predictor: chaining it would add it again).
    rendered = contour;
    {
        const auto edges = pitch_edges_.at(voice);
        const double low = edges.first, high = edges.second, knee = std::min(knee_, (high - low) / 4.0);
        const double top = high - knee, bottom = low + knee;
        for (std::size_t t = 0; t < L; ++t) {
            double st = static_cast<double>(contour[t]) * pitch_scale_ + pitch_center_;
            if (st > top) st = top + knee * std::tanh((st - top) / knee);
            if (st < bottom) st = bottom - knee * std::tanh((bottom - st) / knee);
            rendered[t] = static_cast<float>((st - pitch_center_) / pitch_scale_);
        }
    }
    }

    for (std::size_t d = 0; d < D; ++d) {
        std::copy_n(noise_values.begin() + static_cast<std::ptrdiff_t>(d * static_cast<std::size_t>(length)), static_cast<std::size_t>(length),
                    x.begin() + static_cast<std::ptrdiff_t>(d * F));
    }
    // A target without a prefix (a chain's first) uses the bucket's prefix-less graphs when the bundle has them.
    const bool no_prefix = kept == 0;
    const std::string& estimator = no_prefix && !chosen.vector_estimator_first.empty() ? chosen.vector_estimator_first : chosen.vector_estimator;
    const std::string& flow = no_prefix && !chosen.vector_flow_first.empty() ? chosen.vector_flow_first : chosen.vector_flow;
    float time_value = 0.0f;
    std::vector<float> probe(D * F);
    // Guidance contrasts the conditioned velocity with the melody and mode switched off (no melody, the spoken row); it needs
    // the stepped graph.
    const bool guided = guidance != 1.0 && (score_melody != nullptr || mode_id != spoken_mode_);
    // The flow's own row of a spoken target's style, where the bundle numbers it apart from the duration and pitch graphs'.
    auto flow_row = flow_rows_.find(mode_id);
    int64_t flow_mode_id = !score_melody && flow_row != flow_rows_.end() ? flow_row->second : mode_id;
    const std::vector<float> no_melody(guided ? F * 3 : 0, 0.0f), no_contour(guided ? expanded_contour.size() : 0, 0.0f);
    int64_t no_mode = spoken_mode_;
    const std::optional<double> guidance_until = sung ? sung->guidance_until : std::nullopt;
    const float scale = static_cast<float>(guidance);
    auto conditioned = [&](const std::vector<float>& state, double time, const std::vector<float>& melody_input, const int64_t* mode,
                           const std::vector<float>& contour_input) {
        time_value = static_cast<float>(time);
        std::vector<TensorView> inputs = {
            view(DType::f32, {1, latent_dim_, frames}, state.data()), view(DType::f32, {1}, &time_value),
            view(DType::i64, {1, frames}, expanded.data()), view(DType::i64, {1}, &voice_id), view(DType::i64, {1}, &language_id),
            view(DType::f32, {1, 5}, delivery_values), view(DType::b8, {1, 5}, delivery_present), view(DType::b8, {1, frames}, latent_mask.data()),
            view(DType::f32, hidden.shape, hidden.values.data()), view(DType::f32, {1, latent_dim_, prefix_frames_}, prefix_latents.data()),
            view(DType::b8, {1, prefix_frames_}, prefix_mask.data()), view(DType::i64, {1, frames}, boundary.data()),
            view(DType::i64, {1, frames}, modifier.data()), view(DType::f32, {1, frames}, phase.data()),
            view(DType::f32, {1, frames}, log_duration.data()), view(DType::i64, {1, frames}, sentence_type.data()),
            view(DType::f32, {1, frames, 3}, melody_input.data())};
        if (v5_) inputs.push_back(view(DType::f32, {1, identity_dim_}, identity_vector.data()));
        if (feeds_delivery_mode_) inputs.push_back(view(DType::i64, {1}, mode));
        if (v5_2_) inputs.push_back(view(DType::f32, {1, frames, 3}, contour_input.data()));
        return run(estimator, inputs).values;
    };
    auto velocity = [&](const std::vector<float>& state, double time) {
        std::vector<float> on = conditioned(state, time, expanded_melody, &flow_mode_id, expanded_contour);
        if (!guided || (guidance_until && time >= *guidance_until - 1e-6)) return on;
        const std::vector<float> base = conditioned(state, time, no_melody, &no_mode, no_contour);
        for (std::size_t i = 0; i < on.size(); ++i) on[i] = base[i] + scale * (on[i] - base[i]);
        return on;
    };
    const bool heun = sampler == "heun";
    const bool fused = !flow.empty() && sampler == fused_sampler_ && steps == fused_steps_ && !guided;
    if (fused) {
        std::vector<TensorView> inputs = {
            view(DType::f32, {1, latent_dim_, frames}, x.data()), view(DType::i64, {1, frames}, expanded.data()), view(DType::i64, {1}, &voice_id),
            view(DType::i64, {1}, &language_id), view(DType::f32, {1, 5}, delivery_values), view(DType::b8, {1, 5}, delivery_present),
            view(DType::b8, {1, frames}, latent_mask.data()), view(DType::f32, hidden.shape, hidden.values.data()),
            view(DType::f32, {1, latent_dim_, prefix_frames_}, prefix_latents.data()), view(DType::b8, {1, prefix_frames_}, prefix_mask.data()),
            view(DType::i64, {1, frames}, boundary.data()), view(DType::i64, {1, frames}, modifier.data()), view(DType::f32, {1, frames}, phase.data()),
            view(DType::f32, {1, frames}, log_duration.data()), view(DType::i64, {1, frames}, sentence_type.data()),
            view(DType::f32, {1, frames, 3}, expanded_melody.data())};
        if (v5_) inputs.push_back(view(DType::f32, {1, identity_dim_}, identity_vector.data()));
        if (feeds_delivery_mode_) inputs.push_back(view(DType::i64, {1}, &flow_mode_id));
        if (v5_2_) inputs.push_back(view(DType::f32, {1, frames, 3}, expanded_contour.data()));
        x = run(flow, inputs).values;
    }
    const float n = static_cast<float>(steps), n2 = static_cast<float>(2 * steps);
    for (int step = 0; step < (fused ? 0 : steps); ++step) {
        std::vector<float> a = velocity(x, static_cast<double>(step) / steps);
        if (heun) {
            for (std::size_t i = 0; i < x.size(); ++i) probe[i] = x[i] + a[i] / n;
            std::vector<float> b = velocity(probe, static_cast<double>(step + 1) / steps);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = x[i] + (a[i] + b[i]) / n2;
        } else {
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = x[i] + a[i] / n;
        }
        for (std::size_t d = 0; d < D; ++d) {
            for (std::size_t t = 0; t < F; ++t) x[d * F + t] = x[d * F + t] * static_cast<float>(latent_mask[t]);
        }
    }

    SentenceResult result;
    result.contour = std::move(rendered);
    result.pitch = std::move(latent_pitch);
    result.frames = length;
    result.bucket = frames;
    result.durations = durations;
    result.latents.resize(D * static_cast<std::size_t>(length));
    for (std::size_t d = 0; d < D; ++d) {
        std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(d * F), static_cast<std::size_t>(length),
                    result.latents.begin() + static_cast<std::ptrdiff_t>(d * static_cast<std::size_t>(length)));
    }
    Json metadata{Json::Object{}};
    metadata.set("phones", Json::array_of(sentence.phones));
    metadata.set("durations", Json::array_of(durations));
    metadata.set("latent_frames", Json(length));
    metadata.set("bucket", Json(frames));
    metadata.set("steps", Json(steps));
    metadata.set("sampler", Json(sampler));
    metadata.set("pitch_steps", Json(pitch_steps));
    metadata.set("pitch_sampler", Json(pitch_sampler_));
    metadata.set("pitch_shift", Json(delivery.pitch));
    // any control given to the graphs: a target under the phone minimum keeps its side alone
    metadata.set("delivery_set", Json(std::any_of(std::begin(delivery_present), std::end(delivery_present), [](uint8_t set) { return set != 0; })));
    metadata.set("fused_flow", Json(fused));
    metadata.set("flow_graph", Json(fused ? flow : estimator));
    metadata.set("prefix_frames", Json(static_cast<int64_t>(kept)));
    metadata.set("context_before", Json(std::min(sentence.before_ids.size(), context_phones_)));
    metadata.set("context_after", Json(std::min(sentence.after_ids.size(), context_phones_)));
    if (v5_) metadata.set("pitch_prefix_frames", Json(static_cast<int64_t>(contour_kept)));
    if (feeds_delivery_mode_ || score_melody) {
        metadata.set("delivery_mode", Json(mode_id));
        metadata.set("melody_source", Json(score_melody ? "score" : "pitch_predictor"));
        metadata.set("guidance", Json(guidance));
    }
    if (flow_mode_id != mode_id) metadata.set("flow_delivery_mode", Json(flow_mode_id));
    if (v5_2_ && score_melody) metadata.set("contour_source", Json(sung_contour ? "contour" : sampled_contour.empty() ? "score" : "pitch_graph"));
    if (creak) {
        auto rounded = [](double value, double unit) { return std::round(value * unit) / unit; };
        Json record{Json::Object{}};
        record.set("applied", Json(creak->applied));
        record.set("share", creak->measured ? Json(rounded(creak->share, 1000.0)) : Json());
        record.set("after", creak->measured ? Json(rounded(creak->after, 1000.0)) : Json());
        record.set("median_st", creak->measured ? Json(rounded(creak->median_st, 100.0)) : Json());
        if (!creak_->statement_ends.empty()) record.set("skipped", Json(creak->skipped));
        metadata.set("creak_rule", record);
    }
    result.metadata = std::move(metadata);
    return result;
}

std::vector<float> Engine::decode(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request) {
    const std::string& voice = request.voice;
    const std::string& language = request.language;
    const std::string& decoder = request.decoder.empty() ? default_decoder_ : request.decoder;
    static const std::vector<float> kNoLeft;
    const std::vector<float>& left = request.left ? *request.left : kNoLeft;
    const int64_t left_frames = request.left ? request.left_frames : 0;
    auto spec = decoders_.find(decoder);
    if (spec == decoders_.end()) decoder_bucket(decoder, frames);  // throws: unknown decoder
    if (request.lead_out) request.lead_out->clear();
    if (spec->second.takes_pitch) return decode_pitched(latents, frames, request, spec->second);
    if (spec->second.window_frames > 0) return decode_windowed(latents, frames, request, spec->second);
    const int per_frame = spec->second.samples_per_frame;
    auto graphs = decoder_graphs_.find(decoder);
    const int64_t max_frames = graphs->second.empty() ? buckets_.back().frames : graphs->second.back().first;
    // A target longer than the decoder's largest bucket cannot be decoded (BigVGAN may stop below the flow's largest bucket).
    if (frames > max_frames) {
        throw OverlongError(std::to_string(frames) + " latent frames to decode, but the " + decoder + " decoder supports at most " +
                            std::to_string(max_frames) + ".");
    }
    // Up to decode_context frames of left context; left context gives way to the target when both do not fit the largest bucket.
    int64_t context = std::min<int64_t>(left_frames, decode_context_);
    context = std::max<int64_t>(0, std::min(context, max_frames - 1 - frames));
    const int64_t joined = context + frames;
    // Vocos returns frames * hop - hop / 2 samples, so one spare frame lets it emit the target's last frame in full; BigVGAN
    // returns frames * hop and needs none.
    const int64_t spare = spec->second.short_samples > 0 ? 1 : 0;
    const auto [bucket_frames, component] = decoder_bucket(decoder, std::min(joined + spare, max_frames));
    struct {
        int64_t frames;
        const std::string& vocoder;
    } chosen{bucket_frames, component};
    const std::size_t F = static_cast<std::size_t>(chosen.frames), D = static_cast<std::size_t>(latent_dim_);
    std::vector<float> padded(D * F, 0.0f);
    for (std::size_t d = 0; d < D; ++d) {
        for (int64_t t = 0; t < context; ++t) {
            padded[d * F + static_cast<std::size_t>(t)] = left[d * static_cast<std::size_t>(left_frames) + static_cast<std::size_t>(left_frames - context + t)];
        }
        std::copy_n(latents.begin() + static_cast<std::ptrdiff_t>(d * static_cast<std::size_t>(frames)), static_cast<std::size_t>(frames),
                    padded.begin() + static_cast<std::ptrdiff_t>(d * F + static_cast<std::size_t>(context)));
    }
    std::vector<uint8_t> mask(F, 0);
    std::fill_n(mask.begin(), static_cast<std::size_t>(joined), uint8_t{1});
    int64_t voice_id = voice_index(voice), language_id = language_index(language), emotion_id = 0;
    GraphOutput audio = run(chosen.vocoder, {view(DType::f32, {1, latent_dim_, chosen.frames}, padded.data()), view(DType::b8, {1, chosen.frames}, mask.data()),
                                             view(DType::i64, {1}, &voice_id), view(DType::i64, {1}, &language_id), view(DType::i64, {1}, &emotion_id)});
    const std::size_t start = static_cast<std::size_t>(context * per_frame), count = static_cast<std::size_t>(frames * per_frame);
    std::vector<float> out(count, 0.0f);
    for (std::size_t i = 0; i < count && start + i < audio.values.size(); ++i) out[i] = std::clamp(audio.values[start + i], -1.0f, 1.0f);
    return out;
}

std::vector<float> Engine::score_contour(const Bucket& bucket, const std::vector<float>& melody, const std::vector<int64_t>& expanded_ids,
                                         const std::vector<int>& durations, int64_t voice_id, const std::vector<uint8_t>& latent_mask, int64_t length,
                                         const std::vector<float>& noise, double follow, bool level) {
    const int64_t frames = bucket.frames;
    const std::size_t F = static_cast<std::size_t>(frames), L = static_cast<std::size_t>(length);
    std::vector<float> padded_melody(F * 3, 0.0f), position(F, 0.0f), x(2 * F, 0.0f), probe(2 * F);
    std::copy(melody.begin(), melody.end(), padded_melody.begin());
    std::size_t at = 0;
    for (int count : durations) {   // frame j of a phone with k frames: j / k
        for (int j = 0; j < count && at < F; ++j) position[at++] = static_cast<float>(j) / static_cast<float>(count);
    }
    for (std::size_t r = 0; r < 2; ++r) std::copy_n(noise.begin() + static_cast<std::ptrdiff_t>(r * L), L, x.begin() + static_cast<std::ptrdiff_t>(r * F));
    float time = 0.0f;
    auto velocity = [&](const std::vector<float>& state, float at_time) {
        time = at_time;
        return run(bucket.sung_pitch_estimator,
                   {view(DType::f32, {1, 2, frames}, state.data()), view(DType::f32, {1}, &time), view(DType::i64, {1, frames}, expanded_ids.data()),
                    view(DType::i64, {1}, &voice_id), view(DType::b8, {1, frames}, latent_mask.data()),
                    view(DType::f32, {1, frames, 3}, padded_melody.data()), view(DType::f32, {1, frames}, position.data())}).values;
    };
    const int steps = sung_pitch_steps_;
    const float n = static_cast<float>(steps), n2 = static_cast<float>(2 * steps);
    for (int step = 0; step < steps; ++step) {
        std::vector<float> a = velocity(x, static_cast<float>(static_cast<double>(step) / steps));
        if (sung_pitch_heun_) {
            for (std::size_t i = 0; i < x.size(); ++i) probe[i] = x[i] + a[i] / n;
            std::vector<float> b = velocity(probe, static_cast<float>(static_cast<double>(step + 1) / steps));
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = x[i] + (a[i] + b[i]) / n2;
        } else {
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = x[i] + a[i] / n;
        }
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t t = 0; t < F; ++t) x[r * F + t] = x[r * F + t] * static_cast<float>(latent_mask[t]);
        }
    }
    // The written note, carried forward through rests; frames before the first note take its value.
    std::vector<float> out(L * 3, 0.0f);
    float base = 0.0f;
    for (std::size_t t = 0; t < L; ++t) {
        if (melody[t * 3 + 2] > 0.5f) {
            base = melody[t * 3];
            break;
        }
    }
    const float scale = static_cast<float>(f0_sung_scale_);
    if (level || follow != 1.0) {
        std::vector<float> carried(L, 0.0f);
        for (std::size_t t = 0; t < L; ++t) {
            if (melody[t * 3 + 2] > 0.5f) base = melody[t * 3];
            carried[t] = base;
        }
        std::vector<double> offset(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(L));
        sung_pitch_offset(offset, x.data() + F, melody, carried, follow, level, f0_sung_scale_,
                          kPitchGlideSeconds * static_cast<double>(sample_rate_) / static_cast<double>(latent_hop_));
        for (std::size_t t = 0; t < L; ++t) {
            const bool voiced = x[F + t] > 0.0f && melody[t * 3 + 2] > 0.5f;
            out[t * 3] = voiced ? static_cast<float>(static_cast<double>(carried[t]) + offset[t] / f0_sung_scale_) : 0.0f;
            out[t * 3 + 1] = out[t * 3 + 2] = voiced ? 1.0f : 0.0f;
        }
        return out;
    }
    for (std::size_t t = 0; t < L; ++t) {
        const bool sounding = melody[t * 3 + 2] > 0.5f;
        if (sounding) base = melody[t * 3];
        const bool voiced = x[F + t] > 0.0f && sounding;
        out[t * 3] = voiced ? base + x[t] / scale : 0.0f;
        out[t * 3 + 1] = out[t * 3 + 2] = voiced ? 1.0f : 0.0f;
    }
    return out;
}

double sung_pitch_offset(std::vector<double>& offset, const float* voicing, const std::vector<float>& melody, const std::vector<float>& base,
                         double follow, bool level, double scale, double glide_frames) {
    const std::size_t L = offset.size();
    auto sounding = [&](std::size_t t) { return melody[t * 3 + 2] > 0.5f; };
    double removed = 0.0;
    if (level && L > 0) {
        // A note starts where one sounds after a rest, the pitch changes, or the phase inside the note falls back.
        auto starts = [&](std::size_t t) {
            return sounding(t) && (t == 0 || !sounding(t - 1) || melody[t * 3] != melody[(t - 1) * 3] || melody[t * 3 + 1] < melody[(t - 1) * 3 + 1]);
        };
        std::vector<double> inner, read;
        for (std::size_t begin = 0; begin < L;) {
            if (!starts(begin)) {
                ++begin;
                continue;
            }
            std::size_t end = begin + 1;
            while (end < L && sounding(end) && !starts(end)) ++end;
            for (std::size_t t = begin; t < end; ++t) {
                if (!(voicing[t] > 0.0f)) continue;
                read.push_back(offset[t]);
                if (t >= begin + kPitchLevelEdgeFrames && t + kPitchLevelEdgeFrames < end) inner.push_back(offset[t]);
            }
            begin = end;
        }
        std::vector<double>& chosen = inner.size() >= static_cast<std::size_t>(kPitchLevelMinFrames) ? inner : read;
        if (chosen.size() >= static_cast<std::size_t>(kPitchLevelMinFrames)) {
            std::sort(chosen.begin(), chosen.end());
            const std::size_t middle = chosen.size() / 2;
            removed = chosen.size() % 2 ? chosen[middle] : (chosen[middle - 1] + chosen[middle]) * 0.5;
            for (double& value : offset) value -= removed;
        }
    }
    if (follow != 1.0) {
        for (double& value : offset) value *= follow;
        const double pi = 3.14159265358979323846;
        for (std::size_t change = 1; change < L; ++change) {   // frame `change` is the first of the new note
            if (base[change] == base[change - 1]) continue;
            const double step = (static_cast<double>(base[change]) - static_cast<double>(base[change - 1])) * scale;
            for (std::size_t t = 0; t < L; ++t) {
                const double u = std::clamp((static_cast<double>(t) - (static_cast<double>(change) - 0.5)) / glide_frames + 0.5, 0.0, 1.0);
                offset[t] += (1.0 - follow) * step * (0.5 - 0.5 * std::cos(pi * u) - (t >= change ? 1.0 : 0.0));
            }
        }
    }
    return removed;
}

std::vector<float> Engine::decode_pitched(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request, const DecoderSpec& spec) {
    const int64_t left_frames = request.left ? request.left_frames : 0;
    if (!request.pitch || static_cast<int64_t>(request.pitch->size()) != frames) {
        throw std::invalid_argument("The " + spec.name + " decoder needs the pitch of the " + std::to_string(frames) + " frames it decodes");
    }
    if (left_frames > 0 && (!request.left_pitch || static_cast<int64_t>(request.left_pitch->size()) != left_frames)) {
        throw std::invalid_argument("The " + spec.name + " decoder needs the pitch of its left context frames");
    }
    if (spec.window_frames > 0) return decode_pitched_windowed(latents, frames, request, spec);
    const std::vector<std::pair<int64_t, std::string>>& graphs = decoder_graphs_.at(spec.name);
    const int64_t max_frames = graphs.empty() ? buckets_.back().frames : graphs.back().first;
    if (frames > max_frames) {
        throw OverlongError(std::to_string(frames) + " latent frames to decode, but the " + spec.name + " decoder supports at most " +
                            std::to_string(max_frames) + ".");
    }
    int64_t context = std::min<int64_t>(left_frames, decode_context_);
    context = std::max<int64_t>(0, std::min(context, max_frames - 1 - frames));
    const int64_t joined = context + frames;
    const auto [bucket_frames, component] = decoder_bucket(spec.name, joined);
    const std::size_t F = static_cast<std::size_t>(bucket_frames), D = static_cast<std::size_t>(latent_dim_), J = static_cast<std::size_t>(joined);
    const std::size_t hop = static_cast<std::size_t>(spec.samples_per_frame);
    std::vector<float> padded(D * F, 0.0f);
    for (std::size_t d = 0; d < D; ++d) {
        for (int64_t t = 0; t < context; ++t) {
            padded[d * F + static_cast<std::size_t>(t)] =
                (*request.left)[d * static_cast<std::size_t>(left_frames) + static_cast<std::size_t>(left_frames - context + t)];
        }
        std::copy_n(latents.begin() + static_cast<std::ptrdiff_t>(d * static_cast<std::size_t>(frames)), static_cast<std::size_t>(frames),
                    padded.begin() + static_cast<std::ptrdiff_t>(d * F + static_cast<std::size_t>(context)));
    }
    std::vector<uint8_t> mask(F, 0);
    std::fill_n(mask.begin(), J, uint8_t{1});
    // The block pitch is read off the joined curve, so the target's first block continues from the context's last frame; past
    // the valid frames the last block's pitch is held and the noise is zero (the graph ignores both).
    std::vector<float> curve;
    curve.reserve(J);
    for (int64_t t = left_frames - context; t < left_frames; ++t) curve.push_back((*request.left_pitch)[static_cast<std::size_t>(t)]);
    curve.insert(curve.end(), request.pitch->begin(), request.pitch->end());
    const std::vector<float> blocks = request.sung ? sung_block_f0(curve) : speech_block_f0(curve);
    std::vector<float> f0(2 * F, blocks.empty() ? 0.0f : blocks.back());
    std::copy(blocks.begin(), blocks.end(), f0.begin());
    std::vector<float> noise(F * hop, 0.0f);
    const int64_t samples = static_cast<int64_t>(J * hop);
    if (decoder_noise_) {
        decoder_noise_(request.chunk_index, request.seed.value_or(0), request.seed.has_value(), samples, noise.data());
    } else {
        std::random_device entropy;
        const uint64_t seed = request.noise_seed ? *request.noise_seed : (static_cast<uint64_t>(entropy()) << 32) ^ entropy();
        gaussian_noise(seed ^ kDecoderNoiseSalt, samples, 1.0f, noise.data());
    }
    GraphOutput audio = run(component, {view(DType::f32, {1, latent_dim_, bucket_frames}, padded.data()), view(DType::b8, {1, bucket_frames}, mask.data()),
                                        view(DType::f32, {1, 2 * bucket_frames}, f0.data()),
                                        view(DType::f32, {1, static_cast<int64_t>(F * hop)}, noise.data())});
    const std::size_t start = static_cast<std::size_t>(context) * hop, count = static_cast<std::size_t>(frames) * hop;
    if (request.lead_out) {
        const std::size_t before = std::min(static_cast<std::size_t>(std::max<int64_t>(request.lead_samples, 0)), start);
        for (std::size_t i = start - before; i < start && i < audio.values.size(); ++i) request.lead_out->push_back(std::clamp(audio.values[i], -1.0f, 1.0f));
    }
    std::vector<float> out(count, 0.0f);
    for (std::size_t i = 0; i < count && start + i < audio.values.size(); ++i) out[i] = std::clamp(audio.values[start + i], -1.0f, 1.0f);
    return out;
}

float carried_phase_block(const std::vector<float>& blocks, std::size_t block, double step) {
    const std::size_t n = blocks.size();
    double wanted = 0.0;
    for (std::size_t i = 0; i < block + 2; ++i) {   // the phase increments before block + 2, each mod 1 (as the graph adds them)
        const double a = i == 0 ? blocks[0] : blocks[i - 1], b = i < n ? blocks[i] : blocks[n - 1];
        const double increment = (a + b) * step;
        wanted += increment - std::floor(increment);
    }
    wanted -= (static_cast<double>(blocks[0]) + static_cast<double>(blocks[block + 1])) * step;
    wanted -= std::floor(wanted);
    const double turns = std::round(static_cast<double>(blocks[block]) * 2.0 * step - wanted);
    return static_cast<float>((wanted + turns) / (2.0 * step));
}

std::vector<float> Engine::decode_pitched_windowed(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request,
                                                   const DecoderSpec& spec) {
    const auto [window, component] = decoder_bucket(spec.name, spec.window_frames);
    const int64_t overlap = spec.window_context;
    // The sequence: up to decode_context frames of left context, then the target, with its pitch curve and one noise draw for
    // the whole of it (the draw one whole decode takes); windows are cut as decode_windowed cuts them, and each window's first
    // block of pitch carries the harmonic phase in (carried_phase_block).
    const int64_t left_frames = request.left ? request.left_frames : 0;
    const int64_t context = std::min<int64_t>(left_frames, decode_context_);
    const int64_t total = context + frames;
    const std::size_t D = static_cast<std::size_t>(latent_dim_), T = static_cast<std::size_t>(total), Wf = static_cast<std::size_t>(window);
    const std::size_t hop = static_cast<std::size_t>(spec.samples_per_frame);
    std::vector<float> sequence(D * T);
    for (std::size_t d = 0; d < D; ++d) {
        for (int64_t t = 0; t < context; ++t) {
            sequence[d * T + static_cast<std::size_t>(t)] =
                (*request.left)[d * static_cast<std::size_t>(left_frames) + static_cast<std::size_t>(left_frames - context + t)];
        }
        std::copy_n(latents.begin() + static_cast<std::ptrdiff_t>(d * static_cast<std::size_t>(frames)), static_cast<std::size_t>(frames),
                    sequence.begin() + static_cast<std::ptrdiff_t>(d * T + static_cast<std::size_t>(context)));
    }
    std::vector<float> curve;
    curve.reserve(T);
    for (int64_t t = left_frames - context; t < left_frames; ++t) curve.push_back((*request.left_pitch)[static_cast<std::size_t>(t)]);
    curve.insert(curve.end(), request.pitch->begin(), request.pitch->end());
    const std::vector<float> blocks = request.sung ? sung_block_f0(curve) : speech_block_f0(curve);
    std::vector<float> noise(T * hop, 0.0f);
    const int64_t samples = static_cast<int64_t>(T * hop);
    if (decoder_noise_) {
        decoder_noise_(request.chunk_index, request.seed.value_or(0), request.seed.has_value(), samples, noise.data());
    } else {
        std::random_device entropy;
        const uint64_t seed = request.noise_seed ? *request.noise_seed : (static_cast<uint64_t>(entropy()) << 32) ^ entropy();
        gaussian_noise(seed ^ kDecoderNoiseSalt, samples, 1.0f, noise.data());
    }
    const double step = static_cast<double>(hop) / 4.0 / static_cast<double>(sample_rate_);   // half a block of samples, in seconds
    const int64_t lead = std::max<int64_t>(request.lead_out ? request.lead_samples : 0, 0);
    const int64_t before = std::min<int64_t>(context, (lead + static_cast<int64_t>(hop) - 1) / static_cast<int64_t>(hop));
    const int64_t begin = context - before;
    std::vector<float> out(static_cast<std::size_t>(total - begin) * hop, 0.0f), padded(D * Wf), f0(2 * Wf), window_noise(Wf * hop);
    std::vector<uint8_t> mask(Wf);
    for (int64_t start = begin; start < total;) {
        const int64_t from = std::max<int64_t>(0, std::min(start - overlap, total - window));
        const int64_t to = std::min(total, from + window);
        const int64_t keep = to == total ? total : to - overlap;  // > start: window > 2 * context (load_decoder_windows)
        const std::size_t valid = static_cast<std::size_t>(to - from);
        std::fill(padded.begin(), padded.end(), 0.0f);
        for (std::size_t d = 0; d < D; ++d) {
            std::copy_n(sequence.begin() + static_cast<std::ptrdiff_t>(d * T + static_cast<std::size_t>(from)), valid,
                        padded.begin() + static_cast<std::ptrdiff_t>(d * Wf));
        }
        std::fill(mask.begin(), mask.end(), uint8_t{0});
        std::fill_n(mask.begin(), valid, uint8_t{1});
        std::fill(f0.begin(), f0.end(), blocks[2 * static_cast<std::size_t>(to) - 1]);
        std::copy_n(blocks.begin() + static_cast<std::ptrdiff_t>(2 * from), 2 * valid, f0.begin());
        if (from > 0) f0[0] = carried_phase_block(blocks, 2 * static_cast<std::size_t>(from), step);
        std::fill(window_noise.begin(), window_noise.end(), 0.0f);
        std::copy_n(noise.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(from) * hop), valid * hop, window_noise.begin());
        GraphOutput audio = run(component, {view(DType::f32, {1, latent_dim_, window}, padded.data()), view(DType::b8, {1, window}, mask.data()),
                                            view(DType::f32, {1, 2 * window}, f0.data()),
                                            view(DType::f32, {1, static_cast<int64_t>(Wf * hop)}, window_noise.data())});
        const std::size_t first = static_cast<std::size_t>(start - from) * hop, last = static_cast<std::size_t>(keep - from) * hop;
        const std::size_t at = static_cast<std::size_t>(start - begin) * hop;
        for (std::size_t i = first; i < last && i < audio.values.size(); ++i) out[at + i - first] = std::clamp(audio.values[i], -1.0f, 1.0f);
        start = keep;
    }
    const std::size_t split = static_cast<std::size_t>(before) * hop;
    if (request.lead_out) {
        const std::size_t taken = std::min(static_cast<std::size_t>(lead), split);
        request.lead_out->assign(out.begin() + static_cast<std::ptrdiff_t>(split - taken), out.begin() + static_cast<std::ptrdiff_t>(split));
    }
    return std::vector<float>(out.begin() + static_cast<std::ptrdiff_t>(split), out.end());
}

std::vector<float> Engine::decode_windowed(const std::vector<float>& latents, int64_t frames, const DecodeRequest& request, const DecoderSpec& spec) {
    const auto [window, component] = decoder_bucket(spec.name, spec.window_frames);
    const int64_t context = spec.window_context;
    // The sequence to decode: up to decode_context frames of left context, then the target. Each call decodes `window` frames
    // of it (fewer at a short sequence, padded and masked) and keeps those at least `context` frames from either cut inside
    // the sequence; the last window ends at the sequence end and moves left to decode a full window where it can.
    const int64_t left = request.left ? std::min<int64_t>(request.left_frames, decode_context_) : 0;
    const int64_t total = left + frames;
    const std::size_t D = static_cast<std::size_t>(latent_dim_), T = static_cast<std::size_t>(total), W = static_cast<std::size_t>(window);
    std::vector<float> sequence(D * T);
    for (std::size_t d = 0; d < D; ++d) {
        for (int64_t t = 0; t < left; ++t) {
            sequence[d * T + static_cast<std::size_t>(t)] =
                (*request.left)[d * static_cast<std::size_t>(request.left_frames) + static_cast<std::size_t>(request.left_frames - left + t)];
        }
        std::copy_n(latents.begin() + static_cast<std::ptrdiff_t>(d * static_cast<std::size_t>(frames)), static_cast<std::size_t>(frames),
                    sequence.begin() + static_cast<std::ptrdiff_t>(d * T + static_cast<std::size_t>(left)));
    }
    int64_t voice_id = voice_index(request.voice), language_id = language_index(request.language), emotion_id = 0;
    const std::size_t hop = static_cast<std::size_t>(spec.samples_per_frame);
    std::vector<float> out(static_cast<std::size_t>(frames) * hop, 0.0f), padded(D * W);
    std::vector<uint8_t> mask(W);
    for (int64_t start = left; start < total;) {
        const int64_t from = std::max<int64_t>(0, std::min(start - context, total - window));
        const int64_t to = std::min(total, from + window);
        const int64_t keep = to == total ? total : to - context;  // > start: window > 2 * context (load_decoder_windows)
        std::fill(padded.begin(), padded.end(), 0.0f);
        for (std::size_t d = 0; d < D; ++d) {
            std::copy_n(sequence.begin() + static_cast<std::ptrdiff_t>(d * T + static_cast<std::size_t>(from)), static_cast<std::size_t>(to - from),
                        padded.begin() + static_cast<std::ptrdiff_t>(d * W));
        }
        std::fill(mask.begin(), mask.end(), uint8_t{0});
        std::fill_n(mask.begin(), static_cast<std::size_t>(to - from), uint8_t{1});
        GraphOutput audio = run(component, {view(DType::f32, {1, latent_dim_, window}, padded.data()), view(DType::b8, {1, window}, mask.data()),
                                            view(DType::i64, {1}, &voice_id), view(DType::i64, {1}, &language_id), view(DType::i64, {1}, &emotion_id)});
        const std::size_t first = static_cast<std::size_t>(start - from) * hop, last = static_cast<std::size_t>(keep - from) * hop;
        const std::size_t at = static_cast<std::size_t>(start - left) * hop;
        for (std::size_t i = first; i < last && i < audio.values.size(); ++i) out[at + i - first] = std::clamp(audio.values[i], -1.0f, 1.0f);
        start = keep;
    }
    return out;
}


}  // namespace scyllasband
