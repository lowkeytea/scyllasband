// Unit tests against fixtures produced by the Python reference runtime (tests/generate_fixtures.py).
// Usage: scyllasband_unit_test <suite> <fixtures dir>
#include "scyllasband_engine.h"
#include "scyllasband_events.h"
#include "scyllasband_graph.h"
#include "scyllasband_json.h"
#include "scyllasband_song_render.h"
#include "scyllasband_speech_stream.h"
#include "scyllasband_text.h"
#include "scyllasband_unicode.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <algorithm>
#include <array>
#include <cctype>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace scyllasband;

namespace {

int g_failures = 0;
int g_checks = 0;

void expect(bool condition, const std::string& what) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        if (g_failures <= 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::vector<std::string> strings(const Json& value) {
    std::vector<std::string> out;
    for (const Json& item : value.elements()) out.push_back(item.str());
    return out;
}

std::vector<int64_t> ints(const Json& value) {
    std::vector<int64_t> out;
    for (const Json& item : value.elements()) out.push_back(item.integer());
    return out;
}

std::vector<std::string> encode_all(const std::vector<Text>& values) {
    std::vector<std::string> out;
    for (const Text& value : values) out.push_back(unicode::encode(value));
    return out;
}

std::string label(const Json& text) { return text.dump().substr(0, 80); }

void events_suite(const Json& fixture) {
    std::map<std::string, int> token_to_id;
    for (const auto& [token, id] : fixture.get("token_to_id").items()) token_to_id[token] = static_cast<int>(id.integer());
    const auto bits = modifier_bits(token_to_id);
    for (const Json& c : fixture.get("cases").elements()) {
        std::vector<int> durations, word_starts;
        for (int64_t value : ints(c.get("durations"))) durations.push_back(static_cast<int>(value));
        for (int64_t value : ints(c.get("word_starts"))) word_starts.push_back(static_cast<int>(value));
        FrameEvents events = frame_events(strings(c.get("phones")), durations, word_starts, strings(c.get("following")), token_to_id, bits);
        const Json& expected = c.get("expected");
        const std::string name = label(c.get("phones"));
        expect(events.boundary == ints(expected.get("expanded_boundary_event_ids")), "boundary events " + name);
        expect(events.modifier == ints(expected.get("expanded_modifier_event_ids")), "modifier events " + name);
        expect(events.sentence == ints(expected.get("expanded_sentence_type_ids")), "sentence types " + name);
        const auto& phase = expected.get("expanded_phone_phase").elements();
        const auto& log_duration = expected.get("expanded_phone_log_duration").elements();
        bool same = phase.size() == events.phase.size() && log_duration.size() == events.log_duration.size();
        for (std::size_t i = 0; same && i < phase.size(); ++i) {
            same = static_cast<float>(phase[i].num()) == events.phase[i] && static_cast<float>(log_duration[i].num()) == events.log_duration[i];
        }
        expect(same, "phase and log duration " + name);
    }
}

void durations_suite(const Json& fixture) {
    for (const Json& c : fixture.get("cases").elements()) {
        std::vector<float> values;
        for (const Json& v : c.get("values").elements()) values.push_back(static_cast<float>(v.num()));
        std::vector<int> min_pauses;
        for (int64_t index : ints(c.get("min_pauses"))) min_pauses.push_back(static_cast<int>(index));
        std::vector<int> got = frames_to_durations(values, strings(c.get("phones")), c.get("scale").num(), c.get("pause_scale").num(1.0),
                                                   min_pauses, c.get("min_pause_frames").num(0.0));
        std::vector<int64_t> want = ints(c.get("expected"));
        expect(std::vector<int64_t>(got.begin(), got.end()) == want, "durations " + label(c.get("values")));
    }
}

void context_suite(const Json& fixture) {
    for (const Json& c : fixture.get("cases").elements()) {
        auto [span, segments] = balanced_context(ints(c.get("before")), ints(c.get("target")), ints(c.get("after")),
                                                 static_cast<std::size_t>(c.get("width").integer()));
        expect(span == ints(c.get("expected").get("span")) && segments == ints(c.get("expected").get("segments")),
               "balanced context width " + std::to_string(c.get("width").integer()));
    }
}

void delivery_suite(const Json& fixture) {
    for (const Json& c : fixture.get("cases").elements()) {
        const Json& spec = c.get("spec");
        const std::string text = spec.str();
        bool error = false;
        Delivery delivery;
        try {
            delivery = Delivery::parse(spec.is_null() ? nullptr : text.c_str());
        } catch (const std::invalid_argument&) {
            error = true;
        }
        const std::string name = "delivery " + spec.dump();
        expect(error == c.get("error").boolean(), name + " error state");
        if (error || c.get("error").boolean()) continue;
        expect(delivery.to_json().dump() == c.get("resolved").dump(), name + " resolved " + delivery.to_json().dump());
        expect(delivery.spec() == c.get("spec_text").str(), name + " spec " + delivery.spec());
    }
}

void sentences_suite(const Json& fixture) {
    for (const Json& c : fixture.get("sentences").elements()) {
        expect(encode_all(split_sentences(unicode::decode(c.get("text").str()))) == strings(c.get("expected")), "split_sentences " + label(c.get("text")));
    }
    for (const Json& c : fixture.get("paragraphs").elements()) {
        expect(encode_all(split_paragraphs(unicode::decode(c.get("text").str()))) == strings(c.get("expected")), "paragraphs " + label(c.get("text")));
    }
    for (const Json& c : fixture.get("retry").elements()) {
        bool error = false;
        std::vector<std::string> got;
        try {
            got = encode_all(split_for_retry(unicode::decode(c.get("text").str()), c.get("min_share").num(0.0)));
        } catch (const std::exception&) {
            error = true;
        }
        if (c.get("error").boolean()) expect(error, "split_for_retry error " + label(c.get("text")));
        else expect(!error && got == strings(c.get("expected")), "split_for_retry " + label(c.get("text")));
    }
}

void segments_suite(const Json& fixture) {
    for (const Json& c : fixture.get("phrase").elements()) {
        expect(unicode::encode(normalize_phrase_punctuation(unicode::decode(c.get("text").str()))) == c.get("expected").str(),
               "phrase punctuation " + label(c.get("text")));
    }
    for (const Json& c : fixture.get("segments").elements()) {
        auto got = punctuated_segments(unicode::decode(c.get("text").str()), static_cast<std::size_t>(c.get("max_chars").integer()));
        const auto& want = c.get("expected").elements();
        bool same = got.size() == want.size();
        for (std::size_t i = 0; same && i < got.size(); ++i) {
            same = unicode::encode(got[i].first) == want[i][0].str() && got[i].second == strings(want[i][1]);
        }
        expect(same, "punctuated segments " + label(c.get("text")) + " max " + std::to_string(c.get("max_chars").integer()));
        auto marked = marked_segments(unicode::decode(c.get("text").str()), static_cast<std::size_t>(c.get("max_chars").integer()));
        const auto& tight = c.get("tight").elements();
        bool marks = marked.size() == tight.size();
        for (std::size_t i = 0; marks && i < marked.size(); ++i) marks = marked[i].tight_dash == tight[i].boolean();
        expect(marks, "tight dashes " + label(c.get("text")));
    }
}

void normalizer_suite(const Json& fixture) {
    for (const Json& c : fixture.get("cases").elements()) {
        std::string got = normalize_spoken_text(c.get("text").str(), c.get("language").str());
        expect(got == c.get("expected").str(), "normalize[" + c.get("language").str() + "] " + label(c.get("text")) + " -> " + got);
    }
}

void unicode_suite(const Json& fixture) {
    for (const Json& c : fixture.get("cases").elements()) {
        unicode::Text text = unicode::decode(c.get("text").str());
        expect(unicode::encode(unicode::lower(text)) == c.get("lower").str(), "lower " + label(c.get("text")));
        expect(unicode::encode(unicode::upper(text)) == c.get("upper").str(), "upper " + label(c.get("text")));
        expect(unicode::encode(unicode::nfc(text)) == c.get("nfc").str(), "nfc " + label(c.get("text")));
    }
}

// Graph stand-ins for the fake bundle of tests/test_runtime.py (_FakeGraphs): G2P characters become phones of the same
// letter, every span position lasts `frames_per_phone`, the flow velocity is minus its input and the vocoder returns
// frames * 512 - 256 samples of 0.1. A duration graph under another name (tests/test_timing_styles.py _TimedGraphs): a
// narrower copy of the graph (duration_predictor_<phones>) lasts like the graph itself, any other one frame more a phone.
// What the fake graphs were called with: the component, the style row (the duration graph's style_id, the pitch and flow
// graphs' delivery_mode_id; -1 where the graph has no such input), whether intensity or pace was set, the identity vector's
// first value (v5), whether the pace slot was set, the intensity and pace slots' values, and for flow calls whether the melody
// was all zero and the time.
struct FakeCall {
    std::string name;
    int64_t mode = -1;
    bool melody_zero = false;
    float time = 0.0f;
    bool present = false;
    bool pace_present = false;
    float intensity = 0.0f, pace = 0.0f;
    float identity = 0.0f;
    bool contour_zero = false;  // v5_2 flow calls: the contour input was all zero
    std::vector<float> f0;      // decoder calls that take pitch: the block pitch fed
    std::vector<float> noise;   // pitch calls: the noise input [2, bucket frames]
    int64_t frames = 0;         // pitch calls: the target's frames (the mask)
    float pitch_time = -1.0f;   // pitch calls: the time input
    bool with_delivery = false; // the graph takes the delivery inputs: all five values and which are set
    std::array<float, 5> slots{};
    std::array<bool, 5> slots_set{};
    double noise_sum = 0.0;     // flow calls: the sum of the noise input
    int64_t span = 0;           // duration calls: the span width the graph ran at
};

class FakeGraph : public Graph {
public:
    FakeGraph(std::string name, float frames_per_phone, const Json& tokenizer, std::vector<FakeCall>* log = nullptr)
        : name_(std::move(name)), frames_per_phone_(frames_per_phone), log_(log) {
        for (const auto& [symbol, id] : tokenizer.get("text_symbols").items()) text_[id.integer()] = symbol;
        for (const auto& [id, symbol] : tokenizer.get("phoneme_symbols").items()) phonemes_[symbol.str()] = std::stoll(id);
    }

    GraphOutput run(const std::vector<TensorView>& inputs) override {
        const TensorView& first = inputs.front();
        std::size_t count = 1;
        for (int64_t dim : first.shape) count *= static_cast<std::size_t>(dim);
        if (log_) {
            FakeCall call{name_};
            // The style row is the last input where the contract has one, the identity vector (v5) the one before it.
            const bool flow = name_.rfind("vector_estimator", 0) == 0, pitch = name_.rfind("pitch_estimator", 0) == 0;
            const bool duration = name_.rfind("duration_predictor", 0) == 0;
            const std::size_t plain = flow ? 17 : pitch ? 14 : duration ? 7 : 0;
            if (duration) call.span = first.shape.back();
            if (plain) {
                const uint8_t* set = static_cast<const uint8_t*>(inputs[6].data);
                call.present = std::any_of(set, set + 5, [](uint8_t value) { return value != 0; });
                call.with_delivery = true;
                for (std::size_t slot = 0; slot < 5; ++slot) {
                    call.slots[slot] = static_cast<const float*>(inputs[5].data)[slot];
                    call.slots_set[slot] = set[slot] != 0;
                }
                call.pace_present = set[1] != 0;
                call.intensity = static_cast<const float*>(inputs[5].data)[0];
                call.pace = static_cast<const float*>(inputs[5].data)[1];
                const std::size_t v5 = plain + (pitch ? 4 : 2);
                const bool with_contour = flow && inputs.size() == v5 + 1;   // v5_2: the sung contour follows the style row
                if (inputs.size() == v5 || with_contour) call.identity = *static_cast<const float*>(inputs[v5 - 2].data);
                if (inputs.size() == v5 || (flow && inputs.size() == plain + 1)) call.mode = *static_cast<const int64_t*>(inputs.back().data);
                if (with_contour) {
                    call.mode = *static_cast<const int64_t*>(inputs[v5 - 1].data);
                    std::size_t values = 1;
                    for (int64_t dim : inputs.back().shape) values *= static_cast<std::size_t>(dim);
                    const float* data = static_cast<const float*>(inputs.back().data);
                    call.contour_zero = std::all_of(data, data + values, [](float v) { return v == 0.0f; });
                }
            }
            if (flow) {
                call.time = *static_cast<const float*>(inputs[1].data);
                const TensorView& melody = inputs[16];
                std::size_t values = 1;
                for (int64_t dim : melody.shape) values *= static_cast<std::size_t>(dim);
                const float* data = static_cast<const float*>(melody.data);
                call.melody_zero = std::all_of(data, data + values, [](float v) { return v == 0.0f; });
            }
            if (pitch) {
                const float* noise = static_cast<const float*>(first.data);
                call.noise.assign(noise, noise + count);
                const uint8_t* mask = static_cast<const uint8_t*>(inputs[7].data);
                call.frames = std::count_if(mask, mask + first.shape.back(), [](uint8_t value) { return value != 0; });
                call.pitch_time = *static_cast<const float*>(inputs[1].data);
            }
            if (flow) {
                const float* noise = static_cast<const float*>(first.data);
                for (std::size_t i = 0; i < count; ++i) call.noise_sum += noise[i];
            }
            if (name_.rfind("vocoder", 0) == 0 && inputs.size() == 4) {
                const float* f0 = static_cast<const float*>(inputs[2].data);
                call.f0.assign(f0, f0 + 2 * first.shape.back());
            }
            log_->push_back(call);
        }
        if (name_.rfind("g2p", 0) == 0) return g2p(static_cast<const int64_t*>(first.data), count);
        if (name_.rfind("duration_predictor", 0) == 0) {
            const std::string rest = name_.substr(std::string("duration_predictor").size());
            const bool copy = rest.empty() || (rest.size() > 1 && rest[0] == '_' &&
                                               std::all_of(rest.begin() + 1, rest.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; }));
            return GraphOutput{first.shape, std::vector<float>(count, frames_per_phone_ + (copy ? 0.0f : 1.0f))};
        }
        if (name_ == "vector_context_encoder") return GraphOutput{{1, 512}, std::vector<float>(512, 0.0f)};
        if (name_ == "pitch_context_encoder") return GraphOutput{{1, 384}, std::vector<float>(384, 0.0f)};
        if (name_.rfind("vector_estimator", 0) == 0 || name_.rfind("pitch_estimator", 0) == 0 || name_.rfind("sung_pitch_estimator", 0) == 0) {
            const float* x = static_cast<const float*>(first.data);
            GraphOutput out{first.shape, std::vector<float>(count)};
            for (std::size_t i = 0; i < count; ++i) out.values[i] = -x[i];
            return out;
        }
        if (name_.rfind("vocoder", 0) == 0 && inputs.size() == 4) {
            // A decoder that takes pitch and noise: frames * 512 samples, each its block's pitch / 1000 plus its noise / 100.
            const int64_t samples = first.shape.back() * 512;
            const uint8_t* mask = static_cast<const uint8_t*>(inputs[1].data);
            const float* f0 = static_cast<const float*>(inputs[2].data);
            const float* noise = static_cast<const float*>(inputs[3].data);
            GraphOutput out{{1, samples}, std::vector<float>(static_cast<std::size_t>(samples), 0.0f)};
            for (int64_t i = 0; i < samples; ++i) {
                if (mask[i / 512]) out.values[static_cast<std::size_t>(i)] = f0[i / 256] / 1000.0f + noise[i] / 100.0f;
            }
            return out;
        }
        if (name_.rfind("vocoder_bigvgan", 0) == 0) {   // BigVGAN returns frames * 512 samples
            const int64_t samples = first.shape.back() * 512;
            return GraphOutput{{1, samples}, std::vector<float>(static_cast<std::size_t>(samples), 0.2f)};
        }
        const int64_t samples = first.shape.back() * 512 - 256;
        return GraphOutput{{1, samples}, std::vector<float>(static_cast<std::size_t>(samples), 0.1f)};
    }

private:
    GraphOutput g2p(const int64_t* ids, std::size_t count) const {
        std::vector<int64_t> frames;
        for (std::size_t i = 0; i < count; ++i) {
            auto it = text_.find(ids[i]);
            const std::string symbol = it == text_.end() ? "<pad>" : it->second;
            if (symbol == "<pad>" || symbol == "<en_us>") continue;
            if (symbol == "<end>") {
                frames.push_back(phonemes_.at("<end>"));
                break;
            }
            auto phone = phonemes_.find(symbol == "e" ? "o" : symbol);
            frames.push_back(phone == phonemes_.end() ? phonemes_.at("a") : phone->second);
            frames.push_back(0);  // CTC blank between characters so repeats survive
        }
        const std::size_t symbols = phonemes_.size();
        GraphOutput out{{1, static_cast<int64_t>(frames.size()), static_cast<int64_t>(symbols)}, std::vector<float>(frames.size() * symbols, -10.0f)};
        for (std::size_t i = 0; i < frames.size(); ++i) out.values[i * symbols + static_cast<std::size_t>(frames[i])] = 10.0f;
        return out;
    }

    std::string name_;
    float frames_per_phone_;
    std::vector<FakeCall>* log_;
    std::map<int64_t, std::string> text_;
    std::map<std::string, int64_t> phonemes_;
};

class FakeBackend : public Backend {
public:
    FakeBackend(float frames_per_phone, Json tokenizer, std::vector<FakeCall>* log = nullptr)
        : frames_per_phone_(frames_per_phone), tokenizer_(std::move(tokenizer)), log_(log) {}
    const char* name() const override { return "onnx"; }
    std::unique_ptr<Graph> open(const std::string& component, const Json&) override {
        return std::make_unique<FakeGraph>(component, frames_per_phone_, tokenizer_, log_);
    }

private:
    float frames_per_phone_;
    Json tokenizer_;
    std::vector<FakeCall>* log_;
};

// The fake bundle's files, written to a temporary directory for the engine to load.
struct FakeBundle {
    explicit FakeBundle(const Json& files) {
        dir = std::filesystem::temp_directory_path() /
              ("scyllasband_unit_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        for (const auto& [relative, content] : files.items()) {
            const std::filesystem::path path = dir / relative;
            std::filesystem::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            if (!content.is_null()) out << content.dump();
        }
    }
    ~FakeBundle() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }
    std::filesystem::path dir;
};

TargetCut cut_kind(const std::string& kind) {
    static const std::map<std::string, TargetCut> kinds = {{"end", TargetCut::kEnd}, {"paragraph", TargetCut::kParagraph},
                                                           {"sentence", TargetCut::kSentence}, {"clause", TargetCut::kClause},
                                                           {"word", TargetCut::kWord}};
    return kinds.at(kind);
}

// The streaming loop's choice of target ends, and the targets it speaks with fake graphs, against the Python loop.
void targets_suite(const Json& fixture) {
    for (const Json& c : fixture.get("choose").elements()) {
        std::vector<TargetCandidate> candidates;
        for (const Json& item : c.get("candidates").elements()) {
            candidates.push_back(TargetCandidate{static_cast<std::size_t>(item[0].integer()), cut_kind(item[1].str()), item[2].integer()});
        }
        const std::size_t got = choose_target(candidates, c.get("first").boolean(), c.get("shortest").integer(), c.get("longest").integer());
        expect(got == static_cast<std::size_t>(c.get("expected").integer()), "choose_target " + label(c.get("candidates")) + " -> " + std::to_string(got));
    }
    const Json& streams = fixture.get("streams");
    const FakeBundle bundle(streams.get("bundle"));
    const Json& tokenizer = streams.get("bundle").get("assets/g2p/tokenizer.json");
    for (const Json& c : streams.get("cases").elements()) {
        const std::string name = "stream '" + c.get("name").str() + "'";
        BackendOptions backend;
        backend.bundle_dir = bundle.dir.string();
        Engine engine(backend, std::make_unique<FakeBackend>(static_cast<float>(c.get("frames_per_phone").num()), tokenizer));
        Plan plan;
        for (const Json& item : c.get("chunks").elements()) {
            PlanChunk chunk;
            chunk.chunk_id = item.get("chunk_id").str();
            chunk.index = static_cast<int>(item.get("index").integer());
            chunk.record_index = static_cast<int>(item.get("record_index").integer());
            chunk.chain_id = item.get("chain_id").str();
            chunk.voice = item.get("voice").str();
            chunk.language = item.get("language").str();
            chunk.delivery = Delivery::parse(item.get("delivery").str().c_str());
            chunk.text = item.get("text").str();
            chunk.source_text = item.get("source_text").str();
            chunk.paragraph_end = item.get("paragraph_end").boolean();
            plan.chunks.push_back(std::move(chunk));
        }
        SynthesisOptions options;
        options.steps = 1;
        options.sampler = "heun";
        options.seed = 0;
        std::vector<Json> spoken;
        try {
            synthesize_plan_stream(engine, plan, options, [&](const StreamEvent& event) {
                if (event.type == StreamEvent::kAudio) spoken.push_back(event.metadata);
                return true;
            });
        } catch (const std::exception& error) {
            expect(false, name + ": " + error.what());
            continue;
        }
        const auto& want = c.get("targets").elements();
        expect(spoken.size() == want.size(), name + ": " + std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size()));
        for (std::size_t i = 0; i < std::min(spoken.size(), want.size()); ++i) {
            const Json& got = spoken[i];
            const Json& chunk = got.get("chunk");
            const bool same = chunk.get("chunk_id").str() == want[i].get("chunk_id").str() && chunk.get("text").str() == want[i].get("text").str() &&
                              chunk.get("index").integer() == want[i].get("index").integer() &&
                              strings(got.get("phones")) == strings(want[i].get("phones")) &&
                              ints(got.get("durations")) == ints(want[i].get("durations")) &&
                              got.get("latent_frames").integer() == want[i].get("latent_frames").integer() &&
                              got.get("context_before").integer() == want[i].get("context_before").integer() &&
                              got.get("context_after").integer() == want[i].get("context_after").integer() &&
                              got.get("prefix_frames").integer() == want[i].get("prefix_frames").integer() &&
                              got.get("seed").integer(-1) == want[i].get("seed").integer(-1);
            expect(same, name + " target " + std::to_string(i) + ": " + chunk.get("chunk_id").str() + " '" + chunk.get("text").str() + "', expected " +
                             want[i].get("chunk_id").str() + " '" + want[i].get("text").str() + "'");
        }
    }
}

bool same_json(const Json& a, const Json& b, double tolerance = 1e-9);

// Records planning (voices, languages, delivery forms, chains, errors) and pause_ms between chains, against the Python runtime.
void records_suite(const Json& fixture) {
    const FakeBundle bundle(fixture.get("bundle"));
    const Json& tokenizer = fixture.get("bundle").get("assets/g2p/tokenizer.json");
    BackendOptions backend;
    backend.bundle_dir = bundle.dir.string();
    Engine engine(backend, std::make_unique<FakeBackend>(1.0f, tokenizer));
    for (const Json& c : fixture.get("cases").elements()) {
        const std::string name = "records '" + c.get("name").str() + "'";
        Json got;
        std::string error;
        try {
            got = plan_records(engine, c.get("records"), c.get("normalize").boolean()).to_json();
        } catch (const std::invalid_argument& failure) {
            error = failure.what();
        }
        if (c.has("error")) {
            expect(error == c.get("error").str(), name + ": error '" + error + "', expected '" + c.get("error").str() + "'");
        } else {
            expect(error.empty() && same_json(got, c.get("plan")), name + ": " + (error.empty() ? got.dump().substr(0, 400) : error));
        }
    }
    bool refused = false;
    try {
        plan_records(engine, Json(Json::Object{}));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    expect(refused, "records must be an array");
    const Json& pause = fixture.get("pause");
    SynthesisOptions options;
    options.steps = 1;
    options.sampler = "heun";
    options.seed = 0;
    options.pause_ms = pause.get("pause_ms").num();
    std::vector<std::pair<Json, std::vector<float>>> spoken;
    synthesize_plan_stream(engine, plan_records(engine, pause.get("records")), options, [&](const StreamEvent& event) {
        if (event.type == StreamEvent::kAudio) spoken.emplace_back(event.metadata, *event.audio);
        return true;
    });
    const auto& want = pause.get("targets").elements();
    expect(spoken.size() == want.size(), "pause: " + std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size()));
    for (std::size_t i = 0; i < std::min(spoken.size(), want.size()); ++i) {
        const Json& chunk = spoken[i].first.get("chunk");
        const std::vector<float>& audio = spoken[i].second;
        int64_t zeros = 0;
        while (zeros < static_cast<int64_t>(audio.size()) && audio[static_cast<std::size_t>(zeros)] == 0.0f) ++zeros;
        expect(chunk.get("chunk_id").str() == want[i].get("chunk_id").str() && chunk.get("chain_id").str() == want[i].get("chain_id").str() &&
                   static_cast<int64_t>(audio.size()) == want[i].get("samples").integer() && zeros == want[i].get("leading_zeros").integer() &&
                   spoken[i].first.get("seed").integer() == want[i].get("seed").integer(),
               "pause target " + std::to_string(i) + ": " + chunk.get("chunk_id").str() + " " + chunk.get("chain_id").str() + " " +
                   std::to_string(audio.size()) + " samples, " + std::to_string(zeros) + " leading zeros");
    }
}

// Structural JSON equality with numbers within `tolerance` (the two sides format floats differently).
bool same_json(const Json& a, const Json& b, double tolerance) {
    if (a.is_number() && b.is_number()) return std::fabs(a.num() - b.num()) <= tolerance;
    if (a.type() != b.type()) return false;
    if (a.is_array()) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!same_json(a[i], b[i], tolerance)) return false;
        }
        return true;
    }
    if (a.is_object()) {
        if (a.size() != b.size()) return false;
        for (const auto& [key, value] : a.items()) {
            if (!b.has(key) || !same_json(value, b.get(key), tolerance)) return false;
        }
        return true;
    }
    return a.dump() == b.dump();
}

std::unique_ptr<Engine> fake_engine(const FakeBundle& bundle, const Json& files, std::vector<FakeCall>* log = nullptr, float frames_per_phone = 1.0f) {
    BackendOptions backend;
    backend.bundle_dir = bundle.dir.string();
    return std::make_unique<Engine>(backend, std::make_unique<FakeBackend>(frames_per_phone, files.get("assets/g2p/tokenizer.json"), log));
}

// The singing planner and renderer against scyllasband/singing.py on the fake v4 bundle (generate_fixtures.singing_cases).
void singing_suite(const Json& fixture) {
    for (const Json& c : fixture.get("notes").elements()) {
        const std::string name = c.get("name").str();
        bool error = false;
        std::optional<int> midi;
        try {
            midi = note_to_midi(name);
        } catch (const ScoreError&) {
            error = true;
        }
        expect(error == c.get("error").boolean(), "note_to_midi error state '" + name + "'");
        if (!error && !c.get("error").boolean()) {
            const bool rest = c.get("midi").is_null();
            expect(rest ? !midi.has_value() : (midi && *midi == c.get("midi").integer()), "note_to_midi '" + name + "'");
        }
    }
    for (const Json& c : fixture.get("names").elements()) {
        expect(midi_to_note(static_cast<int>(c.get("midi").integer())) == c.get("name").str(), "midi_to_note " + c.get("midi").dump());
    }
    for (const Json& c : fixture.get("parse").elements()) {
        const std::string name = "parse_score " + c.get("name").str();
        bool error = false;
        Json got;
        try {
            got = parse_score(c.get("score")).to_json();
        } catch (const ScoreError&) {
            error = true;
        }
        expect(error == c.get("error").boolean(), name + " error state");
        if (!error && !c.get("error").boolean()) expect(same_json(got, c.get("expected")), name + ": " + got.dump().substr(0, 200));
    }
    for (const Json& c : fixture.get("registers").elements()) {
        const std::optional<double> center = c.get("center").is_null() ? std::nullopt : std::optional<double>(c.get("center").num());
        const int got = register_shift(parse_score(c.get("score")), center);
        expect(got == c.get("shift").integer(), "register_shift " + c.get("score").get("notes").dump() + " center " + c.get("center").dump() +
                                                     " -> " + std::to_string(got));
    }
    const Json& bundles = fixture.get("bundles");
    const FakeBundle v4(bundles.get("v4")), guided(bundles.get("v4_guided")), speech(bundles.get("v4_speech")), v3(bundles.get("v3"));
    // A bundle without timing styles (controls.timing_styles) has one timing: the default is the duration_predictor graph,
    // and any named style is refused.
    for (const char* name : {"v4", "v3"}) {
        std::vector<FakeCall> log;
        auto engine = fake_engine(std::string(name) == "v4" ? v4 : v3, bundles.get(name), &log);
        bool refused = false;
        try {
            engine->timing_style("brisk");
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("declares no timing styles") != std::string::npos;
        }
        expect(engine->timing_styles().empty() && engine->default_timing_style().empty() && refused &&
                   engine->timing_style("").second == "duration_predictor" && engine->timing_style(" Default ").first.empty(),
               std::string("a ") + name + " bundle has one timing");
        std::vector<std::vector<int64_t>> timed;
        for (const char* style : {"", "default"}) {
            SynthesisOptions options;
            options.text = "hello wow.";
            options.voice = "scylla";
            options.steps = 1;
            options.seed = 0;
            options.timing_style = style;
            synthesize_stream(*engine, options, [&](const StreamEvent& event) {
                if (event.type == StreamEvent::kAudio) {
                    timed.push_back(ints(event.metadata.get("durations")));
                    expect(!event.metadata.has("timing_style"), std::string("a ") + name + " target states no timing style");
                }
                return true;
            });
        }
        bool plain_graph = !log.empty();
        for (const FakeCall& call : log) plain_graph = plain_graph && (call.name.rfind("duration_predictor", 0) != 0 || call.name == "duration_predictor");
        expect(timed.size() >= 2 && timed.size() % 2 == 0 && plain_graph &&
                   std::equal(timed.begin(), timed.begin() + static_cast<std::ptrdiff_t>(timed.size() / 2), timed.begin() + static_cast<std::ptrdiff_t>(timed.size() / 2)),
               std::string("a ") + name + " bundle is timed by its duration graph, named or not");
        refused = false;
        try {
            SynthesisOptions options;
            options.text = "hello wow.";
            options.voice = "scylla";
            options.steps = 1;
            options.timing_style = "brisk";
            synthesize_stream(*engine, options, [](const StreamEvent&) { return true; });
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, std::string("a ") + name + " bundle refuses a named timing style");
    }
    for (const Json& c : fixture.get("plans").elements()) {
        auto engine = fake_engine(v4, bundles.get("v4"));
        PlanSettings settings;
        settings.use_register = c.get("register").boolean();
        settings.transpose = static_cast<int>(c.get("transpose").integer());
        settings.pad = c.get("pad").num();
        if (!c.get("max_seconds").is_null()) settings.max_seconds = c.get("max_seconds").num();
        const std::string name = "plan " + c.get("score").get("notes").dump().substr(0, 60) + " register " + c.get("register").dump() + " transpose " +
                                 c.get("transpose").dump() + " pad " + c.get("pad").dump();
        SongPlan plan;
        bool failed = false;
        try {
            EngineSongFrontend frontend(*engine);
            plan = plan_song(parse_score(c.get("score")), frontend, "scylla", "en_us", settings);
        } catch (const std::exception& error) {
            failed = true;
            expect(!c.get("error").is_null(), name + ": " + error.what());
        }
        if (failed) continue;
        expect(c.get("error").is_null(), name + ": expected " + c.get("error").str());
        if (!c.get("error").is_null()) continue;
        expect(plan.register_shift == c.get("register_shift").integer() && plan.mode_id == c.get("mode_id").integer() &&
                   std::fabs(plan.seconds() - c.get("seconds").num()) < 1e-12, name + ": register, mode or length");
        const auto& want = c.get("phrases").elements();
        expect(plan.phrases.size() == want.size(), name + ": " + std::to_string(plan.phrases.size()) + " phrases, expected " + std::to_string(want.size()));
        for (std::size_t i = 0; i < std::min(plan.phrases.size(), want.size()); ++i) {
            const PhrasePlan& got = plan.phrases[i];
            const Json& w = want[i];
            std::vector<float> melody;
            for (const Json& value : w.get("melody").elements()) melody.push_back(static_cast<float>(value.num()));
            const std::vector<int64_t> durations(got.durations.begin(), got.durations.end()), starts(got.sentence.word_starts.begin(), got.sentence.word_starts.end());
            expect(std::fabs(got.phrase.start - w.get("start").num()) < 1e-12 && std::fabs(got.phrase.end - w.get("end").num()) < 1e-12 &&
                       got.phrase.text == w.get("text").str(), name + " phrase " + std::to_string(i) + ": times or text '" + got.phrase.text + "'");
            expect(got.sentence.phones == strings(w.get("phones")) && starts == ints(w.get("word_starts")), name + " phrase " + std::to_string(i) + ": phones");
            expect(durations == ints(w.get("durations")) && got.frames == w.get("frames").integer(), name + " phrase " + std::to_string(i) + ": durations " +
                                                                                                            Json::array_of(got.durations).dump());
            expect(got.melody == melody, name + " phrase " + std::to_string(i) + ": melody");
        }
    }
    for (const Json& c : fixture.get("sings").elements()) {
        const std::string bundle_name = c.get("bundle").str();
        const FakeBundle& bundle = bundle_name == "v4_guided" ? guided : v4;
        std::vector<FakeCall> log;
        auto engine = fake_engine(bundle, bundles.get(bundle_name), &log);
        const Json& options = c.get("options");
        SingRequest sing_options;
        sing_options.voice = "scylla";
        sing_options.language = "en_us";
        sing_options.seed = 5;
        sing_options.steps = static_cast<int>(options.get("steps").integer(0));
        sing_options.sampler = options.get("sampler").str();
        sing_options.decoder = options.get("decoder").str();
        if (options.has("guidance")) sing_options.guidance = options.get("guidance").num();
        sing_options.plan.pad = 0.02;
        sing_options.plan.transpose = static_cast<int>(options.get("transpose").integer(0));
        const std::string name = "sing " + bundle_name + " " + c.get("score").get("style").str() + " " + options.dump();
        Json metadata;
        std::vector<float> audio;
        try {
            audio = sing(*engine, parse_score(c.get("score")), sing_options, &metadata);
        } catch (const std::exception& error) {
            expect(false, name + ": " + error.what());
            continue;
        }
        // Graph calls apart from the G2P (both sides cache phonemizations their own way).
        std::vector<FakeCall> calls;
        for (const FakeCall& call : log) {
            if (call.name.rfind("g2p", 0) != 0) calls.push_back(call);
        }
        std::vector<const Json*> want_calls;
        for (const Json& call : c.get("calls").elements()) {
            if (call.get("name").str().rfind("g2p", 0) != 0) want_calls.push_back(&call);
        }
        bool same_calls = calls.size() == want_calls.size();
        for (std::size_t i = 0; same_calls && i < calls.size(); ++i) {
            const Json& w = *want_calls[i];
            same_calls = calls[i].name == w.get("name").str();
            if (same_calls && w.has("mode")) {
                same_calls = calls[i].mode == w.get("mode").integer() && calls[i].melody_zero == w.get("melody_zero").boolean() &&
                             calls[i].time == static_cast<float>(w.get("time").num());
            }
        }
        expect(same_calls, name + ": graph calls (" + std::to_string(calls.size()) + " against " + std::to_string(want_calls.size()) + ")");
        Json::Array runs;
        for (float value : audio) {
            if (!runs.empty() && static_cast<float>(runs.back()[0].num()) == value) {
                runs.back().elements()[1] = Json(runs.back()[1].integer() + 1);
            } else {
                runs.push_back(Json(Json::Array{Json(static_cast<double>(value)), Json(int64_t{1})}));
            }
        }
        expect(same_json(Json(runs), c.get("audio"), 1e-7), name + ": audio " + Json(runs).dump().substr(0, 160));
        const Json& m = c.get("metadata");
        bool same_meta = metadata.get("decoder").str() == m.get("decoder").str() && metadata.get("steps").integer() == m.get("steps").integer() &&
                         metadata.get("sampler").str() == m.get("sampler").str() && metadata.get("guidance").num() == m.get("guidance").num() &&
                         metadata.get("mode").str() == m.get("mode").str() && metadata.get("mode_id").integer() == m.get("mode_id").integer() &&
                         metadata.get("register_shift").integer() == m.get("register_shift").integer() &&
                         metadata.get("transpose").integer() == m.get("transpose").integer() && metadata.get("seconds").num() == m.get("seconds").num() &&
                         metadata.get("phrases").size() == m.get("phrases").size();
        for (std::size_t i = 0; same_meta && i < m.get("phrases").size(); ++i) {
            const Json& got = metadata.get("phrases")[i];
            const Json& w = m.get("phrases")[i];
            same_meta = got.get("text").str() == w.get("text").str() && got.get("frames").integer() == w.get("frames").integer() &&
                        got.get("bucket").integer() == w.get("bucket").integer() && got.get("seed").integer() == w.get("seed").integer() &&
                        got.get("seconds").num() == w.get("seconds").num() && ints(got.get("durations")) == ints(w.get("durations"));
        }
        expect(same_meta, name + ": metadata " + metadata.dump().substr(0, 300));
    }
    // Speech on a v4 bundle: the v3 loop's targets, with delivery mode 0 on every flow call.
    for (const Json& c : fixture.get("speech").elements()) {
        std::vector<FakeCall> log;
        auto engine = fake_engine(speech, bundles.get("v4_speech"), &log, static_cast<float>(c.get("frames_per_phone").num()));
        Plan plan;
        for (const Json& item : c.get("chunks").elements()) {
            PlanChunk chunk;
            chunk.chunk_id = item.get("chunk_id").str();
            chunk.index = static_cast<int>(item.get("index").integer());
            chunk.record_index = static_cast<int>(item.get("record_index").integer());
            chunk.chain_id = item.get("chain_id").str();
            chunk.voice = item.get("voice").str();
            chunk.language = item.get("language").str();
            chunk.delivery = Delivery::parse(item.get("delivery").str().c_str());
            chunk.text = item.get("text").str();
            chunk.source_text = item.get("source_text").str();
            chunk.paragraph_end = item.get("paragraph_end").boolean();
            plan.chunks.push_back(std::move(chunk));
        }
        SynthesisOptions options;
        options.steps = 1;
        options.sampler = "heun";
        options.seed = 0;
        std::vector<Json> spoken;
        synthesize_plan_stream(*engine, plan, options, [&](const StreamEvent& event) {
            if (event.type == StreamEvent::kAudio) spoken.push_back(event.metadata);
            return true;
        });
        const auto& want = c.get("targets").elements();
        expect(spoken.size() == want.size(), "v4 speech targets");
        for (std::size_t i = 0; i < std::min(spoken.size(), want.size()); ++i) {
            const Json& got = spoken[i];
            expect(got.get("chunk").get("chunk_id").str() == want[i].get("chunk_id").str() && strings(got.get("phones")) == strings(want[i].get("phones")) &&
                       ints(got.get("durations")) == ints(want[i].get("durations")) && got.get("latent_frames").integer() == want[i].get("latent_frames").integer() &&
                       got.get("prefix_frames").integer() == want[i].get("prefix_frames").integer() &&
                       got.get("delivery_mode").integer(-1) == want[i].get("delivery_mode").integer(),
                   "v4 speech target " + std::to_string(i));
        }
        std::set<int64_t> modes;
        for (const FakeCall& call : log) {
            if (call.name.rfind("vector_estimator", 0) == 0) modes.insert(call.mode);
        }
        expect(std::vector<int64_t>(modes.begin(), modes.end()) == ints(c.get("flow_modes")), "v4 speech feeds delivery mode 0");
    }
    // Singing info, and a spoken-only (v3) bundle that refuses to sing and never feeds a mode.
    {
        auto engine = fake_engine(v4, bundles.get("v4"));
        const Json info = singing_info(*engine);
        expect(info.get("supported").boolean() && strings(info.get("styles")) == std::vector<std::string>{"pop", "sung", "ballad"} &&
                   strings(info.get("decoders")) == std::vector<std::string>{"bigvgan", "vocos"} && info.get("default_decoder").str() == "bigvgan",
               "singing info " + info.dump());
        const Json& modes = info.get("style_modes");
        expect(modes.get("pop").str() == modes.get("sung").str() && modes.get("ballad").str() != modes.get("pop").str(),
               "v4 style modes: pop and sung are one mode, ballad another " + modes.dump());
        std::vector<FakeCall> log;
        auto spoken = fake_engine(v3, bundles.get("v3"), &log);
        expect(!singing_info(*spoken).get("supported").boolean() && strings(singing_info(*spoken).get("decoders")) == std::vector<std::string>{"vocos"},
               "v3 singing info");
        bool refused = false;
        try {
            SingRequest options;
            options.voice = "scylla";
            sing(*spoken, parse_score(fixture.get("sings")[0].get("score")), options);
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("v4") != std::string::npos;
        }
        expect(refused, "a v3 bundle refuses to sing");
        SynthesisOptions options;
        options.text = "ab ab.";
        options.voice = "scylla";
        options.steps = 1;
        options.seed = 0;
        synthesize_stream(*spoken, options, [](const StreamEvent&) { return true; });
        expect(std::all_of(log.begin(), log.end(), [](const FakeCall& call) { return call.name.rfind("vector_estimator", 0) != 0 || call.mode == -1; }),
               "v3 speech feeds no delivery mode");
        bool unknown = false;
        try {
            SingRequest options;
            options.voice = "scylla";
            options.decoder = "hifigan";
            options.plan.pad = 0.02;
            sing(*engine, parse_score(fixture.get("sings")[0].get("score")), options);
        } catch (const std::invalid_argument& error) {
            unknown = std::string(error.what()).find("no 'hifigan' decoder") != std::string::npos;
        }
        expect(unknown, "an unknown decoder is refused");
    }
    // A bundle whose BigVGAN stops below the flow's largest bucket, as the Apple bundles carry it (BigVGAN to 512 frames, the flow
    // to 1024): longer decodes are refused (never written past the bucket) and plans keep within it whichever decoder sings.
    {
        Json files = bundles.get("v4");
        Json manifest = files.get("manifest.json"), controls = manifest.get("controls"), targets = controls.get("target_buckets");
        Json buckets = targets.get("buckets");
        for (Json& bucket : buckets.elements()) {
            if (bucket.get("latent_frames").integer() <= 8) continue;
            Json kept{Json::Object{}};
            for (const auto& [key, value] : bucket.items()) {
                if (key != "vocoder_bigvgan") kept.set(key, value);
            }
            bucket = kept;
        }
        targets.set("buckets", buckets);
        controls.set("target_buckets", targets);
        manifest.set("controls", controls);
        files.set("manifest.json", manifest);
        const FakeBundle small(files);
        auto engine = fake_engine(small, files);
        EngineSongFrontend frontend(*engine);
        expect(engine->decoder_max_frames("bigvgan") == 8 && engine->decoder_max_frames("vocos") == 16 && frontend.max_phrase_frames() == 8,
               "decoder limits: bigvgan " + std::to_string(engine->decoder_max_frames("bigvgan")) + ", phrase " + std::to_string(frontend.max_phrase_frames()));
        const std::vector<float> latents(24 * 12, 0.5f);
        DecodeRequest decode;
        decode.voice = "scylla";
        decode.language = "en_us";
        decode.decoder = "bigvgan";
        bool overlong = false;
        try {
            engine->decode(latents, 12, decode);
        } catch (const OverlongError&) {
            overlong = true;
        }
        expect(overlong, "a decode longer than the decoder's largest bucket is refused");
        decode.decoder = "vocos";
        expect(engine->decode(latents, 12, decode).size() == static_cast<std::size_t>(12 * 512), "vocos decodes past BigVGAN's largest bucket");
        const Score score = parse_score(Json::parse(R"({"text": "bob wow", "bpm": 1200, "style": "pop",
            "notes": [["bob", "C4", 1], ["-", "rest", 6], ["wow", "D4", 1]]})"));
        std::vector<Json> phrases;
        for (const char* decoder : {"bigvgan", "vocos"}) {
            SingRequest request;
            request.voice = "scylla";
            request.decoder = decoder;
            request.seed = 3;
            request.plan.pad = 0.02;
            Json metadata;
            sing(*engine, score, request, &metadata);
            phrases.push_back(metadata.get("phrases"));
            for (const Json& phrase : metadata.get("phrases").elements()) {
                expect(phrase.get("frames").integer() <= 8, std::string(decoder) + " phrase within the phrase limit: " + phrase.get("frames").dump());
            }
        }
        std::vector<std::vector<int64_t>> durations[2];
        for (int k = 0; k < 2; ++k) {
            for (const Json& phrase : phrases[k].elements()) durations[k].push_back(ints(phrase.get("durations")));
        }
        expect(!durations[0].empty() && durations[0] == durations[1], "the plan does not depend on the decoder");
    }
    // The planner through a fake frontend: the phrase limit comes from the frontend, styles from its controls, and every
    // request check happens in resolve_sing_request.
    {
        class LetterFrontend : public SongFrontend {
        public:
            Phonemized phonemize(const std::string& text, const std::string&) override {
                Phonemized out;
                out.phones = {kSilencePhone};
                std::size_t word = 0;
                std::string current;
                auto flush = [&]() {
                    if (current.empty()) return;
                    if (word++ > 0) out.word_starts.push_back(static_cast<int>(out.phones.size()));
                    for (char letter : current) out.phones.push_back(std::string(1, letter));
                    out.phones.push_back(kSilencePhone);
                    current.clear();
                };
                for (char c : text) {
                    if (c == ' ') flush();
                    else current += c;
                }
                flush();
                return out;
            }
            std::string resolve_language(const std::string& voice, const std::string& language) const override {
                if (voice != "v") throw std::invalid_argument("Unknown voice '" + voice + "'");
                return language.empty() ? "en_us" : language;
            }
            const SingingControls& singing() const override { return controls; }
            int sample_rate() const override { return 24000; }
            int latent_hop() const override { return 512; }
            int64_t max_phrase_frames() const override { return limit; }
            bool has_decoder(const std::string& decoder) const override { return decoder == "vocos" || decoder == "bigvgan"; }
            std::vector<std::string> available_decoders() const override { return {"bigvgan", "vocos"}; }
            SingingControls controls;
            int64_t limit = 1024;
        };
        LetterFrontend frontend;
        frontend.controls.mode_ids = {{"spoken", 0}, {"sung", 1}, {"ballad", 3}};
        frontend.controls.modes = {"sung", "ballad"};
        frontend.controls.voice_center = {{"v", 60.0}};
        // Two 0.6 s runs a 0.3 s rest apart: one phrase with a roomy limit, two when the limit holds only one run.
        const Score song = parse_score(Json::parse(R"({"text": "bob wow bob wow", "bpm": 100, "style": "pop", "notes": [
            ["bob", "C4", 0.5], ["wow", "D4", 0.5], ["-", "rest", 0.5], ["bob", "E4", 0.5], ["wow", "G4", 0.5]]})"));
        PlanSettings settings;
        settings.max_seconds = 2.0;
        const SongPlan roomy = plan_song(song, frontend, "v", "en_us", settings);
        frontend.limit = 50;   // (50 - 2) * 512 / 24000 - 0.24 = 0.78 s
        const SongPlan tight = plan_song(song, frontend, "v", "en_us", settings);
        expect(roomy.phrases.size() == 1 && tight.phrases.size() == 2, "the frontend's phrase limit packs phrases: " +
               std::to_string(roomy.phrases.size()) + " / " + std::to_string(tight.phrases.size()));
        frontend.limit = 20;
        bool overlong = false;
        try {
            plan_song(song, frontend, "v", "en_us", settings);
        } catch (const OverlongError&) {
            overlong = true;
        }
        expect(overlong, "a phrase longer than the frontend's limit is refused");
        frontend.limit = 1024;
        auto refused = [&](const SingRequest& request, const Score& score, const std::string& needle) {
            try {
                resolve_sing_request(frontend, score, request);
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find(needle) != std::string::npos;
            }
            return false;
        };
        SingRequest request;
        request.voice = "  v ";
        const ResolvedSing resolved = resolve_sing_request(frontend, song, request);
        expect(resolved.voice == "v" && resolved.language == "en_us" && resolved.settings.decoder == "vocos" && resolved.settings.steps == 8 &&
                   resolved.settings.sampler == "heun",
               "resolved request: " + resolved.voice + " " + resolved.settings.decoder);
        SingRequest blank = request;
        blank.voice = " ";
        expect(refused(blank, song, "A voice is required"), "a blank voice is refused");
        SingRequest unknown_voice = request;
        unknown_voice.voice = "nobody";
        expect(refused(unknown_voice, song, "Unknown voice"), "an unknown voice is refused");
        SingRequest bad_decoder = request;
        bad_decoder.decoder = "hifigan";
        expect(refused(bad_decoder, song, "no 'hifigan' decoder"), "an unknown decoder is refused");
        SingRequest bad_sampler = request;
        bad_sampler.sampler = "dpm";
        expect(refused(bad_sampler, song, "Unsupported sampler"), "an unknown sampler is refused");
        frontend.controls.modes = {"sung"};
        const Score ballad = parse_score(Json::parse(R"({"bpm": 80, "style": "ballad", "notes": [["wow", "C4", 2]]})"));
        expect(refused(request, ballad, "not a singing style"), "a style the bundle does not sing is refused");
        frontend.controls.modes = {"sung", "ballad"};
        SingingControls spoken_only;
        LetterFrontend speech = frontend;
        speech.controls = spoken_only;
        bool needs_v4 = false;
        try {
            resolve_sing_request(speech, song, request);
        } catch (const std::invalid_argument& error) {
            needs_v4 = std::string(error.what()).find("v4") != std::string::npos;
        }
        expect(needs_v4, "a bundle without delivery modes refuses to sing");
    }
    // Key fit: no graphs, only the controls and the score.
    {
        SingingControls controls;
        controls.mode_ids = {{"spoken", 0}, {"sung", 1}};
        controls.voice_center = {{"v", 60.0}};
        auto score_of = [](const std::vector<std::string>& notes) {
            Json rows{Json::Array{}};
            for (const std::string& note : notes) {
                Json row{Json::Array{}};
                row.push(Json("la"));
                row.push(Json(note));
                row.push(Json(1));
                rows.push(row);
            }
            Json data{Json::Object{}};
            data.set("bpm", Json(120));
            data.set("notes", rows);
            return parse_score(data);
        };
        const SongFit fits = song_fit(controls, score_of({"C5", "C5"}), "v", 0, true);   // mean 72 -> register -12 -> 60
        expect(fits.register_shift == -12 && fits.outside_semitones == 0.0 && fits.suggested_transpose == 0 && fits.band_low == 57.0 &&
                   fits.band_high == 65.0 && fits.low_midi == 60 && fits.high_midi == 60,
               "a song in the voice's range: " + fits.to_json().dump());
        const SongFit high = song_fit(controls, score_of({"F#4", "A4"}), "v", 0, true);   // mean 67.5: -12 -> 55.5, 1.5 below the band
        expect(high.register_shift == -12 && std::fabs(high.outside_semitones - 1.5) < 1e-9 && high.suggested_transpose == 2,
               "a song between octaves: " + high.to_json().dump());
        const SongFit fixed = song_fit(controls, score_of({"C5", "C5"}), "v", 0, false);   // no register: 7 above, -6 comes nearest
        expect(fixed.register_shift == 0 && std::fabs(fixed.outside_semitones - 7.0) < 1e-9 && fixed.suggested_transpose == -6,
               "a song held in its octave: " + fixed.to_json().dump());
        const SongFit unknown = song_fit(controls, score_of({"C5"}), "nobody", 2, true);
        expect(!unknown.voice_center && unknown.register_shift == 0 && unknown.suggested_transpose == 2 && unknown.mean_midi == 74.0,
               "no centre for an unknown voice: " + unknown.to_json().dump());
    }
    // Windowed decoding: a BigVGAN stand-in whose every sample is its frame's first latent channel (0 where masked), so windows
    // stitched from the frames each keeps must equal one whole decode exactly, and run through the window's bucket only.
    {
        struct FrameGraph : Graph {
            FrameGraph(std::string name, std::vector<std::string>* calls) : name(std::move(name)), calls(calls) {}
            GraphOutput run(const std::vector<TensorView>& inputs) override {
                calls->push_back(name);
                const int64_t frames = inputs[0].shape.back();
                const float* latents = static_cast<const float*>(inputs[0].data);   // [1, latent_dim, frames]: channel 0 first
                const uint8_t* mask = static_cast<const uint8_t*>(inputs[1].data);
                GraphOutput out{{1, frames * 512}, std::vector<float>(static_cast<std::size_t>(frames * 512), 0.0f)};
                for (int64_t t = 0; t < frames; ++t) std::fill_n(out.values.begin() + t * 512, 512, mask[t] ? latents[t] : 0.0f);
                return out;
            }
            std::string name;
            std::vector<std::string>* calls;
        };
        struct WindowBackend : FakeBackend {
            WindowBackend(Json tokenizer, std::vector<std::string>* calls) : FakeBackend(1.0f, std::move(tokenizer)), calls(calls) {}
            std::unique_ptr<Graph> open(const std::string& component, const Json& spec) override {
                if (component.rfind("vocoder_bigvgan", 0) == 0) return std::make_unique<FrameGraph>(component, calls);
                return FakeBackend::open(component, spec);
            }
            std::vector<std::string>* calls;
        };
        auto with_window = [&](const char* window) {   // the v4 fake bundle's files, BigVGAN given `window` (JSON) when set
            Json files = bundles.get("v4");
            Json manifest = files.get("manifest.json"), controls = manifest.get("controls"), decoders = controls.get("decoders");
            Json bigvgan = decoders.get("bigvgan");
            if (window) bigvgan.set("window", Json::parse(window));
            decoders.set("bigvgan", bigvgan);
            controls.set("decoders", decoders);
            manifest.set("controls", controls);
            files.set("manifest.json", manifest);
            return files;
        };
        const Json plain_files = with_window(nullptr), windowed_files = with_window(R"({"frames": 8, "context": 2})");
        const FakeBundle plain_bundle(plain_files), windowed_bundle(windowed_files);
        std::vector<std::string> plain_calls, windowed_calls;
        auto open_engine = [](const FakeBundle& bundle, const Json& files, std::vector<std::string>* calls) {
            BackendOptions options;
            options.bundle_dir = bundle.dir.string();
            return std::make_unique<Engine>(options, std::make_unique<WindowBackend>(files.get("assets/g2p/tokenizer.json"), calls));
        };
        auto plain = open_engine(plain_bundle, plain_files, &plain_calls);
        auto windowed = open_engine(windowed_bundle, windowed_files, &windowed_calls);
        expect(windowed->decoders().at("bigvgan").window_frames == 8 && windowed->decoders().at("bigvgan").window_context == 2 &&
                   plain->decoders().at("bigvgan").window_frames == 0,
               "the manifest's decoder window");
        auto latents_of = [](int64_t frames, float base) {   // channel 0 counts frames up from `base`; the rest are 0.5
            std::vector<float> latents(static_cast<std::size_t>(24 * frames), 0.5f);
            for (int64_t t = 0; t < frames; ++t) latents[static_cast<std::size_t>(t)] = base + static_cast<float>(t) / 100.0f;
            return latents;
        };
        DecodeRequest decode;
        decode.voice = "scylla";
        decode.language = "en_us";
        decode.decoder = "bigvgan";
        // 13 frames in windows of 8 with 2 frames of context: keeps [0, 6), [6, 10), [10, 13).
        const std::vector<float> long_latents = latents_of(13, 0.1f);
        const std::vector<float> whole = plain->decode(long_latents, 13, decode), stitched = windowed->decode(long_latents, 13, decode);
        expect(stitched == whole && whole.size() == 13 * 512, "windows stitch to the whole decode");
        expect(windowed_calls == std::vector<std::string>(3, "vocoder_bigvgan_8") && plain_calls == std::vector<std::string>{"vocoder_bigvgan"},
               "windows run through the window's bucket only: " + std::to_string(windowed_calls.size()) + " calls");
        // With left context (speech chunks): only the target's samples come back, still the same.
        const std::vector<float> left = latents_of(5, 0.7f);
        decode.left = &left;
        decode.left_frames = 5;
        expect(windowed->decode(long_latents, 13, decode) == plain->decode(long_latents, 13, decode), "windows with left context");
        decode.left = nullptr;
        decode.left_frames = 0;
        // A decode shorter than the window is one call in the window's bucket.
        windowed_calls.clear();
        const std::vector<float> short_latents = latents_of(5, 0.3f);
        expect(windowed->decode(short_latents, 5, decode) == plain->decode(short_latents, 5, decode) &&
                   windowed_calls == std::vector<std::string>{"vocoder_bigvgan_8"},
               "a short decode in the window's bucket");
        // A bundle carrying BigVGAN only at the window's bucket: windowed, it decodes any length, so its limit is the flow's.
        {
            Json files = with_window(R"({"frames": 8, "context": 2})");
            Json manifest = files.get("manifest.json"), controls = manifest.get("controls"), targets = controls.get("target_buckets");
            Json buckets = targets.get("buckets");
            for (Json& bucket : buckets.elements()) {
                if (bucket.get("latent_frames").integer() <= 8) continue;
                Json kept{Json::Object{}};
                for (const auto& [key, value] : bucket.items()) {
                    if (key != "vocoder_bigvgan") kept.set(key, value);
                }
                bucket = kept;
            }
            targets.set("buckets", buckets);
            controls.set("target_buckets", targets);
            manifest.set("controls", controls);
            files.set("manifest.json", manifest);
            const FakeBundle bundle(files);
            std::vector<std::string> calls;
            auto engine = open_engine(bundle, files, &calls);
            EngineSongFrontend frontend(*engine);
            expect(engine->decoder_max_frames("bigvgan") == 16 && frontend.max_phrase_frames() == 16 &&
                       engine->decode(long_latents, 13, decode) == whole,
                   "a windowed decoder with one bucket decodes past it: limit " + std::to_string(engine->decoder_max_frames("bigvgan")));
        }
        // A context that leaves nothing to keep is refused, and Vocos (frames * 512 - 256 samples) cannot window.
        for (const char* bad : {R"({"frames": 8, "context": 4})"}) {
            const Json files = with_window(bad);
            const FakeBundle bundle(files);
            bool refused = false;
            try {
                std::vector<std::string> calls;
                open_engine(bundle, files, &calls);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            expect(refused, std::string("a window refused: ") + bad);
        }
#ifndef _WIN32
        setenv("SCYLLASBAND_DECODER_WINDOW", "bigvgan=8:3", 1);
        std::vector<std::string> env_calls;
        auto from_env = open_engine(plain_bundle, plain_files, &env_calls);
        setenv("SCYLLASBAND_DECODER_WINDOW", "vocos=8", 1);
        bool vocos_refused = false;
        try {
            open_engine(plain_bundle, plain_files, &env_calls);
        } catch (const std::invalid_argument&) {
            vocos_refused = true;
        }
        unsetenv("SCYLLASBAND_DECODER_WINDOW");
        expect(from_env->decoders().at("bigvgan").window_frames == 8 && from_env->decoders().at("bigvgan").window_context == 3 &&
                   from_env->decode(long_latents, 13, decode) == whole && vocos_refused,
               "SCYLLASBAND_DECODER_WINDOW sets a window; Vocos cannot window");
#endif
    }
}

// The graph calls apart from the G2P (both sides cache phonemizations their own way) against the fixture's rows.
bool same_calls(const std::vector<FakeCall>& log, const Json& want, std::string* detail) {
    std::vector<FakeCall> calls;
    for (const FakeCall& call : log) {
        if (call.name.rfind("g2p", 0) != 0) calls.push_back(call);
    }
    *detail = std::to_string(calls.size()) + " against " + std::to_string(want.size());
    if (calls.size() != want.size()) return false;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const Json& w = want[i];
        const bool same = calls[i].name == w.get("name").str() && calls[i].mode == w.get("mode").integer(-1) &&
                          (!w.has("present") || calls[i].present == w.get("present").boolean()) &&
                          (!w.has("identity") || calls[i].identity == static_cast<float>(w.get("identity").num())) &&
                          (!w.has("time") || (calls[i].melody_zero == w.get("melody_zero").boolean() && calls[i].time == static_cast<float>(w.get("time").num())));
        if (!same) {
            *detail = "call " + std::to_string(i) + " " + calls[i].name + " mode " + std::to_string(calls[i].mode) + ", expected " + w.dump();
            return false;
        }
    }
    return true;
}

Json run_lengths(const std::vector<float>& audio) {
    Json::Array runs;
    for (float value : audio) {
        if (!runs.empty() && static_cast<float>(runs.back()[0].num()) == value) {
            runs.back().elements()[1] = Json(runs.back()[1].integer() + 1);
        } else {
            runs.push_back(Json(Json::Array{Json(static_cast<double>(value)), Json(int64_t{1})}));
        }
    }
    return Json(std::move(runs));
}

// A G2P that returns the fixture's phone groups for a text (tests/test_v5.py _line_g2p), for line_phones.
class TableFrontend : public SongFrontend {
public:
    explicit TableFrontend(const Json& table) : table_(table) {}
    Phonemized phonemize(const std::string& text, const std::string&) override {
        if (!table_.has(text)) throw std::invalid_argument("no reading for '" + text + "'");
        Phonemized out;
        out.phones.push_back(kSilencePhone);
        const Json& groups = table_.get(text);
        for (std::size_t index = 0; index < groups.size(); ++index) {
            if (index) {
                out.phones.push_back(kSilencePhone);
                out.word_starts.push_back(static_cast<int>(out.phones.size()));
            }
            for (const Json& phone : groups[index].elements()) out.phones.push_back(phone.str());
        }
        out.phones.push_back("<end_stmt>");
        out.phones.push_back(kSilencePhone);
        return out;
    }
    std::string resolve_language(const std::string&, const std::string& language) const override { return language; }
    const SingingControls& singing() const override { return controls_; }
    int sample_rate() const override { return 24000; }
    int latent_hop() const override { return 512; }
    int64_t max_phrase_frames() const override { return 1024; }
    bool has_decoder(const std::string&) const override { return true; }
    std::vector<std::string> available_decoders() const override { return {"vocos"}; }

private:
    const Json& table_;
    SingingControls controls_;
};

// The v5 rules against the Python runtime on the fake v5 bundle (generate_fixtures.v5_cases).
void v5_suite(const Json& fixture) {
    for (const Json& c : fixture.get("spellings").elements()) {
        const std::string got = nonverbal_spellings(c.get("text").str(), c.get("language").str());
        expect(got == c.get("expected").str(), "nonverbal_spellings " + label(c.get("text")) + " (" + c.get("language").str() + ") -> '" + got + "'");
    }
    for (const Json& c : fixture.get("opening").elements()) {
        std::vector<int> durations, starts;
        for (int64_t value : ints(c.get("durations"))) durations.push_back(static_cast<int>(value));
        for (int64_t value : ints(c.get("sentence_starts"))) starts.push_back(static_cast<int>(value));
        const std::vector<int> got = opening_minimums(strings(c.get("phones")), durations, starts);
        expect(std::vector<int64_t>(got.begin(), got.end()) == ints(c.get("expected")), "opening_minimums " + label(c.get("phones")));
    }
    expect(opening_minimums({"<sil>", "ʌ", "̃", "ʔ", "<sil>", "ʌ", "̃", "<sil>"}, {1, 1, 0, 1, 0, 1, 0, 1}) == std::vector<int>({1, 6, 0, 1, 2, 12, 0, 1}),
           "opening_minimums: a target starts a sentence by default");

    const Json& files = fixture.get("bundles");
    std::map<std::string, std::unique_ptr<FakeBundle>> bundles;
    for (const auto& [name, content] : files.items()) bundles[name] = std::make_unique<FakeBundle>(content);
    auto open = [&](const std::string& name, std::vector<FakeCall>* log = nullptr, float frames_per_phone = 1.0f) {
        return fake_engine(*bundles.at(name), files.get(name), log, frames_per_phone);
    };

    {
        auto engine = open("default");
        expect(engine->v5() && engine->min_target_phones() == 12 && engine->spoken_mode() == 0 &&
                   engine->speech_styles() == std::vector<std::string>({"spoken", "rap"}) && engine->pause_mark() == "<nonverbal>" &&
                   engine->pitch_prefix_width() == 6 && engine->feeds_delivery_mode(),
               "the v5 bundle's settings");
        expect(engine->speech_style("") == std::make_pair(int64_t{0}, true) && engine->speech_style(" Rap ") == std::make_pair(int64_t{9}, false),
               "speech styles and their rows");
        for (const Json& c : fixture.get("phonemize").elements()) {
            const Phonemized got = engine->phonemize(c.get("text").str(), "en_us", c.get("nonverbal").boolean());
            const std::vector<int64_t> starts(got.word_starts.begin(), got.word_starts.end()),
                candidates(got.word_boundary_candidates.begin(), got.word_boundary_candidates.end());
            expect(got.phones == strings(c.get("phones")) && starts == ints(c.get("word_starts")) && candidates == ints(c.get("word_boundary_candidates")),
                   "phonemize " + label(c.get("text")) + (c.get("nonverbal").boolean() ? "" : " without the non-verbal table") + ": " +
                       Json::array_of(got.phones).dump());
        }
        auto moved = open("sung_moved");
        expect(moved->spoken_mode() == 4 && moved->speech_style("rap") == std::make_pair(int64_t{6}, false), "the rows come from the bundle");
        const Json info = singing_info(*engine);
        expect(strings(info.get("styles")) == strings(fixture.get("styles").get("sung_default")) && info.get("default_decoder").str() == "bigvgan" &&
                   info.get("guidance").num() == 3.0,
               "v5 singing info " + info.dump());
        bool every_style_has_a_mode = true;
        for (const std::string& style : strings(info.get("styles"))) every_style_has_a_mode &= !info.get("style_modes").get(style).str().empty();
        expect(every_style_has_a_mode, "v5 style modes name every style " + info.get("style_modes").dump());
        expect(singing_info(*open("sung_wave_needed")).get("default_decoder").str() == "wave" &&
                   singing_info(*open("sung_wave_spare")).get("default_decoder").str() == "vocos" &&
                   singing_info(*open("sung_floor")).get("register_floor").integer() == 41,
               "v5 singing info: the decoder the manifest names, the register floor");
    }

    for (const Json& c : fixture.get("refused").elements()) {
        const FakeBundle bundle(c.get("bundle"));
        std::string error;
        bool failed = false;
        try {
            fake_engine(bundle, c.get("bundle"));
        } catch (const std::invalid_argument& failure) {
            failed = true;
            error = failure.what();
        }
        const std::string name = "bundle '" + c.get("name").str() + "'";
        expect(failed == !c.get("error").is_null(), name + (failed ? " refused: " + error : " accepted"));
        if (failed && c.get("same_message").boolean()) expect(error == c.get("error").str(), name + ": " + error);
    }

    for (const Json& c : fixture.get("streams").elements()) {
        const std::string name = "v5 stream '" + c.get("name").str() + "'";
        std::vector<FakeCall> log;
        auto engine = open(c.get("bundle").str(), &log, static_cast<float>(c.get("frames_per_phone").num()));
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 0;
        options.style = c.get("options").get("style").str();
        options.pause_ms = c.get("options").get("pause_ms").num(0.0);
        std::vector<std::pair<Json, std::size_t>> spoken;
        std::string error;
        try {
            const Plan plan = plan_records(*engine, c.get("records"));
            expect(same_json(plan.to_json(), c.get("plan")), name + ": plan " + plan.to_json().dump().substr(0, 300));
            log.clear();
            synthesize_plan_stream(*engine, plan, options, [&](const StreamEvent& event) {
                if (event.type == StreamEvent::kAudio) spoken.emplace_back(event.metadata, event.audio->size());
                return true;
            });
        } catch (const std::invalid_argument& failure) {
            error = failure.what();
        }
        if (c.has("error") || !error.empty()) {
            expect(error == c.get("error").str(), name + ": error '" + error + "', expected '" + c.get("error").str() + "'");
            continue;
        }
        const auto& want = c.get("targets").elements();
        expect(spoken.size() == want.size(), name + ": " + std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size()));
        for (std::size_t i = 0; i < std::min(spoken.size(), want.size()); ++i) {
            const Json& got = spoken[i].first;
            const Json& w = want[i];
            bool same = got.get("chunk").get("chunk_id").str() == w.get("chunk_id").str() && got.get("chunk").get("text").str() == w.get("text").str() &&
                        strings(got.get("phones")) == strings(w.get("phones")) && ints(got.get("durations")) == ints(w.get("durations")) &&
                        static_cast<int64_t>(spoken[i].second) == w.get("samples").integer() && same_json(got.get("delivery"), w.get("delivery")) &&
                        got.get("delivery_set").boolean() == w.get("delivery_set").boolean();
            for (const char* key : {"latent_frames", "prefix_frames", "pitch_prefix_frames", "delivery_mode", "seed", "context_before", "context_after"}) {
                same = same && got.get(key).integer(-1) == w.get(key).integer(-2);
            }
            expect(same, name + " target " + std::to_string(i) + ": " + got.dump().substr(0, 500));
        }
        std::string detail;
        const bool calls = same_calls(log, c.get("calls"), &detail);
        expect(calls, name + ": graph calls (" + detail + ")");
    }

    {
        TableFrontend frontend(fixture.get("line_table"));
        for (const Json& c : fixture.get("lines").elements()) {
            const std::string name = "line_phones " + c.get("words").dump() + " (" + c.get("language").str() + ")";
            Json::Array got;
            std::string error;
            try {
                for (const std::vector<std::string>& word : line_phones(strings(c.get("words")), frontend, c.get("language").str())) got.push_back(Json::array_of(word));
            } catch (const ScoreError& failure) {
                error = failure.what();
            }
            if (c.has("error")) expect(error == c.get("error").str(), name + ": error '" + error + "'");
            else expect(error.empty() && same_json(Json(got), c.get("expected")), name + ": " + (error.empty() ? Json(got).dump() : error));
        }
    }
    expect(stressed_pronoun({"ɹ", "ˌ", "a", "ɪ"}) == std::vector<std::string>({"ɹ", "ˈ", "a", "ɪ"}) &&
               stressed_pronoun({"<sil>"}) == std::vector<std::string>({"<sil>"}) && stressed_pronoun({"ˈ", "a", "ɪ"}).size() == 3,
           "stressed_pronoun: one stress mark, the primary one");
    for (const Json& c : fixture.get("timing").elements()) {
        const std::string name = "score_durations " + c.get("phones").dump().substr(0, 80);
        std::vector<std::vector<std::string>> groups;   // null where the fixture broke the layout on purpose
        for (const Json& group : c.get("groups").elements()) groups.push_back(strings(group));
        std::vector<ScoreWord> words;
        for (const Json& word : c.get("words").elements()) {
            words.push_back(ScoreWord{word[0].str(), static_cast<double>(word[1].integer() * 512) / 24000, static_cast<double>(word[2].integer() * 512) / 24000, 1});
        }
        std::vector<int> starts;
        for (int64_t value : ints(c.get("word_starts"))) starts.push_back(static_cast<int>(value));
        if (c.get("groups").is_array()) {
            const auto [phones, layout_starts] = word_layout(groups);
            expect(phones == strings(c.get("phones")) && layout_starts == starts, "word_layout " + c.get("groups").dump().substr(0, 80));
        }
        std::vector<int> got;
        std::string error;
        try {
            got = score_durations(strings(c.get("phones")), starts, words, c.get("total").integer(), c.get("share").num(), 512, 24000);
        } catch (const ScoreError& failure) {
            error = failure.what();
        }
        if (c.has("error")) expect(error == c.get("error").str(), name + ": error '" + error + "', expected '" + c.get("error").str() + "'");
        else expect(error.empty() && std::vector<int64_t>(got.begin(), got.end()) == ints(c.get("expected")), name + ": " + Json::array_of(got).dump() + error);
    }

    for (const Json& c : fixture.get("plans").elements()) {
        auto engine = open(c.get("bundle").str());
        PlanSettings settings;
        settings.use_register = c.get("register").boolean();
        settings.transpose = static_cast<int>(c.get("transpose").integer());
        settings.pad = 0.02;
        const std::string name = "v5 plan " + c.get("bundle").str() + " " + c.get("name").str() + " register " + c.get("register").dump() + " transpose " +
                                 c.get("transpose").dump();
        SongPlan plan;
        std::string error;
        try {
            EngineSongFrontend frontend(*engine);
            plan = plan_song(parse_bundle_score(c.get("score").dump(), engine->singing()), frontend, "scylla", "en_us", settings);
        } catch (const std::runtime_error& failure) {   // a phrase longer than the fake buckets
            error = failure.what();
        } catch (const std::invalid_argument& failure) {
            error = failure.what();
            if (error.empty()) error = "error";
        }
        if (c.has("error") || !error.empty()) {
            // A phrase too long for the fake buckets words its numbers differently on the two sides; every other message is the same.
            expect(c.get("error_type").str() == "OverlongError" ? !error.empty() : error == c.get("error").str(),
                   name + ": error '" + error + "', expected '" + c.get("error").str() + "'");
            continue;
        }
        expect(plan.register_shift == c.get("register_shift").integer() && plan.mode_id == c.get("mode_id").integer() && plan.mode == c.get("mode").str() &&
                   std::fabs(plan.seconds() - c.get("seconds").num()) < 1e-12, name + ": register, mode or length");
        const auto& want = c.get("phrases").elements();
        expect(plan.phrases.size() == want.size(), name + ": " + std::to_string(plan.phrases.size()) + " phrases, expected " + std::to_string(want.size()));
        for (std::size_t i = 0; i < std::min(plan.phrases.size(), want.size()); ++i) {
            const PhrasePlan& got = plan.phrases[i];
            const Json& w = want[i];
            std::vector<float> melody;
            for (const Json& value : w.get("melody").elements()) melody.push_back(static_cast<float>(value.num()));
            std::vector<std::string> notes;
            for (const ScoreNote& note : got.phrase.notes) notes.push_back(note.name());
            const std::vector<int64_t> durations(got.durations.begin(), got.durations.end()), starts(got.sentence.word_starts.begin(), got.sentence.word_starts.end());
            expect(std::fabs(got.phrase.start - w.get("start").num()) < 1e-12 && std::fabs(got.phrase.end - w.get("end").num()) < 1e-12 &&
                       got.phrase.text == w.get("text").str() && notes == strings(w.get("notes")),
                   name + " phrase " + std::to_string(i) + ": times, text or notes '" + got.phrase.text + "'");
            expect(got.sentence.phones == strings(w.get("phones")) && starts == ints(w.get("word_starts")),
                   name + " phrase " + std::to_string(i) + ": phones " + Json::array_of(got.sentence.phones).dump());
            expect(durations == ints(w.get("durations")) && got.frames == w.get("frames").integer(),
                   name + " phrase " + std::to_string(i) + ": durations " + Json::array_of(got.durations).dump());
            expect(got.melody == melody, name + " phrase " + std::to_string(i) + ": melody");
        }
    }

    for (const Json& c : fixture.get("sings").elements()) {
        std::vector<FakeCall> log;
        auto engine = open(c.get("bundle").str(), &log);
        const Json& options = c.get("options");
        SingRequest request;
        request.voice = "scylla";
        request.language = "en_us";
        request.seed = 5;
        request.steps = static_cast<int>(options.get("steps").integer(0));
        request.sampler = options.get("sampler").str();
        request.decoder = options.get("decoder").str();
        if (options.has("guidance")) request.guidance = options.get("guidance").num();
        request.plan.pad = 0.02;
        const std::string name = "v5 sing " + c.get("bundle").str() + " " + c.get("score").get("style").str() + " " + options.dump();
        Json metadata;
        std::vector<float> audio;
        std::string error;
        try {
            audio = sing(*engine, parse_bundle_score(c.get("score").dump(), engine->singing()), request, &metadata);
        } catch (const std::invalid_argument& failure) {
            error = failure.what();
        }
        if (c.has("error") || !error.empty()) {
            expect(error == c.get("error").str(), name + ": error '" + error + "', expected '" + c.get("error").str() + "'");
            continue;
        }
        std::string detail;
        const bool calls = same_calls(log, c.get("calls"), &detail);
        expect(calls, name + ": graph calls (" + detail + ")");
        expect(same_json(run_lengths(audio), c.get("audio"), 1e-7), name + ": audio " + run_lengths(audio).dump().substr(0, 160));
        const Json& m = c.get("metadata");
        bool same_meta = metadata.get("decoder").str() == m.get("decoder").str() && metadata.get("steps").integer() == m.get("steps").integer() &&
                         metadata.get("sampler").str() == m.get("sampler").str() && metadata.get("guidance").num() == m.get("guidance").num() &&
                         metadata.get("guidance_steps").str() == m.get("guidance_steps").str() && metadata.get("mode").str() == m.get("mode").str() &&
                         metadata.get("mode_id").integer() == m.get("mode_id").integer() &&
                         metadata.get("register_shift").integer() == m.get("register_shift").integer() &&
                         metadata.get("seconds").num() == m.get("seconds").num() && metadata.get("phrases").size() == m.get("phrases").size();
        for (std::size_t i = 0; same_meta && i < m.get("phrases").size(); ++i) {
            const Json& got = metadata.get("phrases")[i];
            const Json& w = m.get("phrases")[i];
            same_meta = got.get("text").str() == w.get("text").str() && got.get("frames").integer() == w.get("frames").integer() &&
                        got.get("bucket").integer() == w.get("bucket").integer() && got.get("seed").integer() == w.get("seed").integer() &&
                        got.get("seconds").num() == w.get("seconds").num() && ints(got.get("durations")) == ints(w.get("durations"));
        }
        expect(same_meta, name + ": metadata " + metadata.dump().substr(0, 300));
    }
}

std::vector<float> floats(const Json& value) {
    std::vector<float> out;
    for (const Json& item : value.elements()) out.push_back(static_cast<float>(item.num()));
    return out;
}

bool close_to(const std::vector<float>& got, const std::vector<float>& want, double relative) {
    if (got.size() != want.size()) return false;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::abs(static_cast<double>(got[i]) - want[i]) > relative * std::max(1.0, std::abs(static_cast<double>(want[i])))) return false;
    }
    return true;
}

// A v5_2 bundle against the Python runtime on the fake bundle of tests/test_v5_2.py (generate_fixtures.v5_2_cases): pitch per
// block, the creak rule, the pitch a target keeps, what a decoder that takes pitch and noise is fed, and singing.
void v5_2_suite(const Json& fixture) {
    // The first block of a sung curve voiced from its first frame holds that frame.
    expect(close_to(sung_block_f0({220.0f, 247.0f, 262.0f}), {220.0f, 226.47f, 239.95f, 250.66f, 258.17f, 262.0f}, 1e-4), "sung blocks: the ends are held");
    for (const Json& c : fixture.get("blocks").elements()) {
        const bool sung = c.get("rule").str() == "sung";
        const std::vector<float> got = sung ? sung_block_f0(floats(c.get("hz"))) : speech_block_f0(floats(c.get("hz")));
        expect(close_to(got, floats(c.get("expected")), 2e-6), c.get("rule").str() + " blocks of " + label(c.get("hz")));
    }
    for (const Json& c : fixture.get("pitch_offsets").elements()) {
        const std::vector<float> sampled = floats(c.get("offset")), voicing = floats(c.get("voicing"));
        std::vector<double> offset(sampled.begin(), sampled.end());
        const double removed = sung_pitch_offset(offset, voicing.data(), floats(c.get("melody")), floats(c.get("base")), c.get("follow").num(),
                                                 c.get("level").boolean(), 24.0, c.get("glide").num());
        bool same = offset.size() == c.get("expected").size() && std::abs(removed - c.get("removed").num()) < 1e-12;
        for (std::size_t t = 0; same && t < offset.size(); ++t) same = std::abs(offset[t] - c.get("expected")[t].num()) < 1e-9;
        expect(same, "pitch settings: follow " + c.get("follow").dump() + (c.get("level").boolean() ? " with the level removed" : ""));
    }
    for (const Json& c : fixture.get("creak").elements()) {
        CreakRule rule;
        rule.target = c.get("rule").get("target").num();
        rule.min_median_st = c.get("rule").get("min_median_st").num();
        rule.sonorant_chars = unicode::decode(c.get("rule").get("sonorant_chars").str());
        std::vector<float> contour = floats(c.get("contour"));
        std::vector<int> durations;
        for (int64_t value : ints(c.get("durations"))) durations.push_back(static_cast<int>(value));
        const CreakRecord record = creak_trim(contour, strings(c.get("phones")), durations, rule, 6.0, 10.0, 0.5);
        const Json& want = c.get("record");
        const std::vector<float> expected = floats(c.get("expected"));
        const std::size_t T = contour.size() / 2;
        bool same = contour.size() == expected.size() && record.applied == want.get("applied").boolean() && record.measured == !want.get("share").is_null();
        for (std::size_t t = 0; same && t < T; ++t) {
            same = contour[t] == expected[t] && (contour[T + t] > 0.0f) == (expected[T + t] > 0.0f) && std::abs(contour[T + t] - expected[T + t]) <= 1e-6f;
        }
        if (same && record.measured) {
            same = std::abs(record.share - want.get("share").num()) < 6e-4 && std::abs(record.after - want.get("after").num()) < 6e-4 &&
                   std::abs(record.median_st - want.get("median_st").num()) < 6e-3;
        }
        expect(same, "creak rule on " + label(c.get("phones")) + " target " + c.get("rule").get("target").dump());
    }

    const Json& files = fixture.get("bundles");
    std::map<std::string, std::unique_ptr<FakeBundle>> bundles;
    for (const auto& [name, content] : files.items()) bundles[name] = std::make_unique<FakeBundle>(content);
    auto open = [&](const std::string& name, std::vector<FakeCall>* log = nullptr) { return fake_engine(*bundles.at(name), files.get(name), log); };
    for (const std::string& name : strings(fixture.get("refused"))) {
        bool refused = false;
        try {
            open(name);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a v5_2 bundle with " + name + " is refused");
    }

    auto engine = open("default");
    expect(engine->v5() && engine->v5_2() && engine->default_decoder() == "pulse" && engine->available_decoders() == std::vector<std::string>{"pulse"} &&
               engine->speech_styles() == std::vector<std::string>({"spoken", "rap"}) && engine->creak_rule() && engine->creak_rule()->on_by_default &&
               engine->creak_rule()->rows == std::set<int64_t>{0},
           "the v5_2 bundle's settings");
    expect(!open("no_rule")->creak_rule() && !open("rule_off")->creak_rule()->on_by_default, "bundles without the rule, or with it off by default");
    for (const Json& c : fixture.get("pitch").elements()) {
        expect(close_to(engine->speech_pitch(floats(c.get("contour")), 12, "scylla", c.get("shift").num()), floats(c.get("speech")), 2e-6),
               "speech pitch with shift " + c.get("shift").dump());
        expect(close_to(engine->sung_pitch(floats(c.get("melody")), 12), floats(c.get("sung")), 2e-6), "sung pitch");
    }
    // The decoder is fed the block pitch of the context and the target; with silent noise the fake's audio is that pitch.
    engine->set_decoder_noise([](int, uint64_t, bool, int64_t samples, float* out) { std::fill_n(out, samples, 0.0f); });
    for (const Json& c : fixture.get("decodes").elements()) {
        const int64_t frames = c.get("frames").integer(), left = c.get("left").integer();
        const std::vector<float> latents(24 * static_cast<std::size_t>(frames), 0.5f), context(24 * static_cast<std::size_t>(left), 0.25f);
        const std::vector<float> pitch = floats(c.get("pitch")), left_pitch = floats(c.get("left_pitch"));
        DecodeRequest request;
        request.voice = "scylla";
        request.language = "en_us";
        request.left = &context;
        request.left_frames = left;
        request.pitch = &pitch;
        request.left_pitch = &left_pitch;
        request.sung = c.get("sung").boolean();
        const std::vector<float> audio = engine->decode(latents, frames, request);
        std::vector<float> blocks;
        for (std::size_t i = 0; i + 255 < audio.size(); i += 256) blocks.push_back(audio[i] * 1000.0f);
        expect(static_cast<int64_t>(audio.size()) == c.get("samples").integer() && close_to(blocks, floats(c.get("blocks")), 1e-5),
               "decode of " + std::to_string(frames) + " frames after " + std::to_string(left) + (request.sung ? " (sung)" : ""));
    }
    {
        const std::vector<float> latents(24 * 3, 0.5f), pitch(3, 200.0f);
        DecodeRequest request;
        request.voice = "scylla";
        request.language = "en_us";
        bool refused = false;
        try {
            engine->decode(latents, 3, request);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a decoder that takes pitch refuses a decode without it");
        // Its noise: a seed reproduces the audio, another seed changes it.
        engine->set_decoder_noise(nullptr);
        request.pitch = &pitch;
        request.noise_seed = 11;
        const std::vector<float> first = engine->decode(latents, 3, request), again = engine->decode(latents, 3, request);
        request.noise_seed = 12;
        expect(first == again && first != engine->decode(latents, 3, request), "the decoder's noise follows its seed");
    }

    // Speech through the streaming loop: every target is frames * 512 samples, the flow is fed a zero contour, and the creak
    // rule runs unless the request or the bundle turns it off.
    auto speak = [&](const std::string& bundle, std::optional<bool> creak, uint64_t seed, std::vector<FakeCall>* log, std::vector<Json>* targets,
                     const std::string& style = "") {
        auto spoken = open(bundle, log);
        SynthesisOptions options;
        options.style = style;
        options.steps = 1;
        options.seed = seed;
        options.creak_rule = creak;
        std::vector<float> audio;
        synthesize_plan_stream(*spoken, plan_records(*spoken, fixture.get("stream").get("records")), options, [&](const StreamEvent& event) {
            if (event.type == StreamEvent::kAudio) {
                audio.insert(audio.end(), event.audio->begin(), event.audio->end());
                if (targets) targets->push_back(event.metadata);
            }
            return true;
        });
        return audio;
    };
    std::vector<FakeCall> log;
    std::vector<Json> on, off, none, asked, quiet;
    const std::vector<float> audio = speak("default", std::nullopt, 3, &log, &on);
    int64_t frames = 0;
    bool with_rule = !on.empty();
    std::vector<int64_t> target_frames;
    for (const Json& target : on) {
        frames += target.get("latent_frames").integer();
        target_frames.push_back(target.get("latent_frames").integer());
        with_rule = with_rule && target.get("creak_rule").is_object();
    }
    expect(target_frames == ints(fixture.get("stream").get("frames")) && static_cast<int64_t>(audio.size()) == frames * 512 && with_rule,
           "a spoken passage: targets, samples and the creak record");
    bool flows = false, zero = true;
    for (const FakeCall& call : log) {
        if (call.name.rfind("vector_estimator", 0) != 0) continue;
        flows = true;
        zero = zero && call.contour_zero && call.mode == 0 && call.identity == 0.25f;
    }
    expect(flows && zero, "the flow of a spoken target is fed a zero contour, the spoken row and the identity vector");
    expect(speak("default", std::nullopt, 3, nullptr, nullptr) == audio && speak("default", std::nullopt, 4, nullptr, nullptr) != audio,
           "a seed reproduces the passage");
    speak("default", false, 3, nullptr, &off);
    speak("no_rule", true, 3, nullptr, &none);
    speak("rule_off", true, 3, nullptr, &asked);
    speak("rule_off", std::nullopt, 3, nullptr, &quiet);
    auto recorded = [](const std::vector<Json>& targets) {
        return !targets.empty() && std::all_of(targets.begin(), targets.end(), [](const Json& t) { return t.get("creak_rule").is_object(); });
    };
    auto unrecorded = [](const std::vector<Json>& targets) {
        return !targets.empty() && std::all_of(targets.begin(), targets.end(), [](const Json& t) { return t.get("creak_rule").is_null(); });
    };
    expect(unrecorded(off) && unrecorded(none) && recorded(asked) && unrecorded(quiet), "the creak rule follows the request, then the bundle");

    // Rap: its own row on each graph (the duration and pitch graphs' from ids, the flow's from flow_ids), neither intensity nor
    // pace, and no creak rule.
    {
        std::vector<FakeCall> rap_log;
        std::vector<Json> rap;
        const std::vector<float> rapped = speak("default", std::nullopt, 3, &rap_log, &rap, "rap");
        const Json& rows = fixture.get("rap");
        bool same = !rap.empty() && unrecorded(rap), any_flow = false;
        int64_t rap_frames = 0;
        for (const Json& target : rap) {
            rap_frames += target.get("latent_frames").integer();
            same = same && target.get("delivery_mode").integer() == rows.get("row").integer() &&
                   target.get("flow_delivery_mode").integer() == rows.get("flow_row").integer();
        }
        for (const FakeCall& call : rap_log) {
            const bool flow = call.name.rfind("vector_estimator", 0) == 0;
            if (flow || call.name.rfind("pitch_estimator", 0) == 0 || call.name == "duration_predictor") {
                same = same && !call.present && call.mode == (flow ? rows.get("flow_row").integer() : rows.get("row").integer());
            }
            any_flow = any_flow || flow;
        }
        expect(same && any_flow && static_cast<int64_t>(rapped.size()) == rap_frames * 512, "rap takes its own row on each graph and no creak rule");
    }

    // A pace of 0 as an absent pace slot on the duration graph, where the bundle declares it
    // (controls.delivery.duration_pace_default): the pitch and flow graphs keep the slot, and so does any other pace.
    {
        Json declared = files.get("default");
        Json manifest = declared.get("manifest.json"), controls = manifest.get("controls"), delivery = controls.get("delivery");
        delivery.set("duration_pace_default", Json::parse(R"({"mode": "absent"})"));
        controls.set("delivery", delivery);
        manifest.set("controls", controls);
        declared.set("manifest.json", manifest);
        const FakeBundle bundle(declared);
        Json paced = fixture.get("stream").get("records");
        for (Json& record : paced.elements()) record.set("pace", Json(0.5));
        // {duration calls with the pace slot set, without it, other graphs' calls with it, without it}
        auto slots = [&](const FakeBundle& from, const Json& content, const Json& records) {
            std::vector<FakeCall> log;
            auto spoken = fake_engine(from, content, &log);
            SynthesisOptions options;
            options.steps = 1;
            options.seed = 3;
            synthesize_plan_stream(*spoken, plan_records(*spoken, records), options, [](const StreamEvent&) { return true; });
            std::array<int, 4> counts{};
            for (const FakeCall& call : log) {
                const bool duration = call.name == "duration_predictor";
                if (!duration && call.name.rfind("vector_estimator", 0) != 0 && call.name.rfind("pitch_estimator", 0) != 0) continue;
                if (!call.present) continue;  // a target too short for intensity and pace
                ++counts[(duration ? 0 : 2) + (call.pace_present ? 0 : 1)];
            }
            return counts;
        };
        const auto zero = slots(bundle, declared, fixture.get("stream").get("records")), half = slots(bundle, declared, paced);
        const auto plain = slots(*bundles.at("default"), files.get("default"), fixture.get("stream").get("records"));
        expect(zero[0] == 0 && zero[1] > 0 && zero[2] > 0 && zero[3] == 0, "a pace of 0 is absent on the duration graph alone where the bundle declares it");
        expect(half[0] > 0 && half[1] == 0 && half[2] > 0 && half[3] == 0, "another pace reaches every graph");
        expect(plain[0] > 0 && plain[1] == 0 && plain[2] > 0 && plain[3] == 0, "a bundle that declares nothing sends a pace of 0 as set");
    }

    // What a bundle may declare beside these (tests/test_runtime.py and tests/test_v5_2.py hold the same cases).
    auto declared = [&](const std::function<void(Json&)>& change) {
        Json content = files.get("default");
        Json manifest = content.get("manifest.json"), controls = manifest.get("controls");
        change(controls);
        manifest.set("controls", controls);
        content.set("manifest.json", manifest);
        return content;
    };
    auto within = [](Json& controls, const std::string& block, const std::string& key, const std::string& value) {
        Json inner = controls.get(block);
        inner.set(key, Json::parse(value));
        controls.set(block, inner);
    };
    // Pace as a scale of the predicted speech frames (controls.delivery.duration_pace_default {mode: "absent", scale}): the
    // duration graph never takes the pace, the frames of speech are multiplied by exp(per_unit * pace) and those of pauses
    // by the bundle's pause rule.
    {
        const Json content = declared([&](Json& controls) {
            within(controls, "delivery", "duration_pace_default", R"({"mode": "absent", "scale": {"per_unit": -0.079}})");
            controls.set("pace_pauses", Json::parse(R"({"phone": "<sil>", "per_sd": -0.13})"));
        });
        const Json plain_content = declared([&](Json& controls) { controls.set("pace_pauses", Json::parse(R"({"phone": "<sil>", "per_sd": -0.13})")); });
        const FakeBundle bundle(content), plain_bundle(plain_content);
        Sentence longer, shorter;
        longer.phones = {"<sil>", "a", "ˈ", "b", "a", "b", "<end_stmt>", "<sil>"};
        shorter.phones = {"<sil>", "a", "b", "<end_stmt>", "<sil>"};
        struct Case {
            const char* delivery;
            int speech, pause;
        };
        bool frames = true, slots = true;
        for (const Case& c : {Case{nullptr, 10, 10}, Case{"intensity=1,pace=0", 10, 10}, Case{"intensity=1,pace=2", 9, 8}, Case{"intensity=1,pace=1", 9, 9},
                              Case{"intensity=1,pace=-1", 11, 11}, Case{"intensity=1,pace=-2", 12, 13}, Case{"intensity=1,pace=9", 9, 8}}) {
            std::vector<FakeCall> log;
            auto scaled = fake_engine(bundle, content, &log, 10.0f);
            const DeliveryTensors delivery = scaled->delivery_tensors("scylla", Delivery::parse(c.delivery));
            frames = frames && scaled->durations(longer, 0, 0, delivery, 1.0) == std::vector<int>{c.pause, c.speech, 0, c.speech, c.speech, c.speech, 0, c.pause} &&
                     scaled->durations(shorter, 0, 0, delivery, 1.0) == std::vector<int>{c.pause, c.speech, c.speech, 0, c.pause};
            for (const FakeCall& call : log) slots = slots && call.name == "duration_predictor" && !call.pace_present && call.pace == 0.0f;
            slots = slots && log.size() == 2 && log[0].present && log[0].intensity == delivery.values[0] && !log[1].present;
        }
        expect(frames, "pace scales the predicted frames of speech where the bundle declares it");
        expect(slots, "and the duration graph takes the pace slot as absent at every pace");
        const DeliveryTensors fast = fake_engine(bundle, content)->delivery_tensors("scylla", Delivery::parse("pace=2"));
        expect(fake_engine(bundle, content, nullptr, 1.0f)->durations(shorter, 0, 0, fast, 1.0) == std::vector<int>{1, 1, 1, 0, 1} &&
                   fake_engine(bundle, content, nullptr, 10.0f)->durations(shorter, 0, 0, fast, 2.0) == std::vector<int>{4, 4, 4, 0, 4},
               "a scaled phone keeps one frame, and the speed multiplies on top");
        expect(fake_engine(plain_bundle, plain_content, nullptr, 10.0f)->durations(shorter, 0, 0, fast, 1.0) == std::vector<int>{8, 10, 10, 0, 8},
               "a bundle that declares nothing leaves the predicted frames of speech as they are");
        // Through the streaming loop the pitch and flow graphs take the pace as given.
        Json paced = fixture.get("stream").get("records");
        for (Json& record : paced.elements()) record.set("pace", Json(0.5));
        std::vector<FakeCall> log;
        auto spoken = fake_engine(bundle, content, &log);
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 3;
        synthesize_plan_stream(*spoken, plan_records(*spoken, paced), options, [](const StreamEvent&) { return true; });
        int durations = 0, others = 0;
        bool as_given = true;
        for (const FakeCall& call : log) {
            const bool duration = call.name == "duration_predictor";
            if (!duration && call.name.rfind("vector_estimator", 0) != 0 && call.name.rfind("pitch_estimator", 0) != 0) continue;
            if (!call.present) continue;
            ++(duration ? durations : others);
            as_given = as_given && call.pace_present == !duration && call.pace == (duration ? 0.0f : 0.1f);
        }
        expect(durations > 0 && others > 0 && as_given, "the pitch and flow graphs take the pace as given");

        // A style trained without intensity and pace: with "uncontrolled_styles" its pace is that scale alone, and the
        // graphs are fed as without it.
        const Json rap_content = declared([&](Json& controls) {
            within(controls, "delivery", "duration_pace_default", R"({"mode": "absent", "scale": {"per_unit": -0.079, "uncontrolled_styles": true}})");
            controls.set("pace_pauses", Json::parse(R"({"phone": "<sil>", "per_sd": -0.13})"));
        });
        const FakeBundle rap_bundle(rap_content);
        auto rap = fake_engine(rap_bundle, rap_content, nullptr, 10.0f);
        const int64_t row = rap->speech_style("rap").first;
        PlanChunk chunk;
        chunk.voice = "scylla";
        struct Pace {
            const char* delivery;
            int speech, pause;
        };
        bool scaled_rap = true;
        for (const Pace& c : {Pace{nullptr, 10, 10}, Pace{"pace=0", 10, 10}, Pace{"pace=2,pitch=1", 9, 8}, Pace{"pace=1", 9, 9}, Pace{"pace=-1", 11, 11},
                              Pace{"pace=-2", 12, 13}}) {
            chunk.delivery = Delivery::parse(c.delivery);
            Json resolved;
            const DeliveryTensors delivery = style_delivery(*rap, "rap", chunk, &resolved);
            const DeliveryTensors unset = rap->delivery_tensors("scylla", Delivery{});
            scaled_rap = scaled_rap && rap->durations(shorter, 0, 0, delivery, 1.0, row) == std::vector<int>{c.pause, c.speech, c.speech, 0, c.pause} &&
                         !std::any_of(delivery.present, delivery.present + 5, [](uint8_t v) { return v != 0; }) && delivery.values[1] == unset.values[1] &&
                         resolved.get("intensity").is_null() && resolved.get("pace").is_null() == (c.delivery == nullptr);
        }
        expect(scaled_rap, "the pace of a style without controls scales its durations where the bundle declares it");
        expect(rap->speech_styles_with_pace() == std::vector<std::string>({"spoken", "rap"}) &&
                   spoken->speech_styles_with_pace() == std::vector<std::string>({"spoken"}),
               "a style without controls takes a pace only where the bundle scales its durations by it");
        auto refused = [&](Engine& with, const char* delivery) {
            chunk.delivery = Delivery::parse(delivery);
            try {
                style_delivery(with, "rap", chunk);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        expect(refused(*rap, "intensity=1,pace=1") && refused(*fake_engine(bundle, content), "pace=1") && !refused(*rap, "pace=1"),
               "intensity is refused as before, and a pace where the bundle does not say so");
        Json rapped = fixture.get("stream").get("records");
        for (Json& record : rapped.elements()) record.set("pace", Json(0.5));
        auto feeds = [&](const Json& records) {
            std::vector<FakeCall> calls;
            auto spoken_rap = fake_engine(rap_bundle, rap_content, &calls);
            SynthesisOptions rap_options;
            rap_options.style = "rap";
            rap_options.steps = 1;
            rap_options.seed = 3;
            synthesize_plan_stream(*spoken_rap, plan_records(*spoken_rap, records), rap_options, [](const StreamEvent&) { return true; });
            std::vector<std::tuple<std::string, bool, float, float>> out;
            for (const FakeCall& call : calls) out.emplace_back(call.name, call.present, call.intensity, call.pace);
            return out;
        };
        const auto paced_feeds = feeds(rapped);
        expect(!paced_feeds.empty() && paced_feeds == feeds(fixture.get("stream").get("records")) &&
                   std::none_of(paced_feeds.begin(), paced_feeds.end(), [](const auto& call) { return std::get<1>(call); }),
               "and every graph is fed as without the pace");
    }
    // Intensity times the voice's scale on its way to the graphs (controls.delivery.intensity_scale).
    {
        struct Case {
            const char* scales;
            const char* delivery;
            double slot, resolved;
        };
        bool same = true;
        for (const Case& c : {Case{R"({"default": 0.5, "voices": {"scylla": 0.25}})", "intensity=2,pace=1", 0.5, 2.0},
                              Case{R"({"default": 0.5, "voices": {"ink": 0.25}})", "intensity=2,pace=1", 1.0, 2.0},
                              Case{R"({"voices": {"ink": 0.25}})", "intensity=2,pace=1", 2.0, 2.0},
                              Case{R"({"default": 0.5})", "intensity=-9", -1.0, -2.0}, Case{R"({"default": 3.0})", "intensity=2", 2.5, 2.0},
                              Case{R"({"default": 0.5})", nullptr, 0.0, 0.0}, Case{nullptr, "intensity=2", 2.0, 2.0}}) {
            const Json content = declared([&](Json& controls) {
                if (c.scales) within(controls, "delivery", "intensity_scale", c.scales);
            });
            const FakeBundle bundle(content);
            auto scaled = fake_engine(bundle, content);
            Json resolved;
            const DeliveryTensors delivery = scaled->delivery_tensors("scylla", Delivery::parse(c.delivery), &resolved);
            same = same && delivery.values[0] == static_cast<float>(c.slot / 5.0) && delivery.present[0] && delivery.present[1] &&
                   resolved.get("intensity").num(-1.0) == c.resolved && scaled->delivery_info().get("ranges").get("intensity")[1].num() == 2.0;
        }
        expect(same, "intensity reaches the graphs times the voice's scale, and requests keep their own units");
        const Json content = declared([&](Json& controls) { within(controls, "delivery", "intensity_scale", R"({"default": 0.5})"); });
        const FakeBundle bundle(content);
        Json intense = fixture.get("stream").get("records");
        for (Json& record : intense.elements()) record.set("intensity", Json(2.0));
        std::vector<FakeCall> log;
        auto spoken = fake_engine(bundle, content, &log);
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 3;
        synthesize_plan_stream(*spoken, plan_records(*spoken, intense), options, [](const StreamEvent&) { return true; });
        std::set<std::string> kinds;
        bool every = true;
        for (const FakeCall& call : log) {
            if (call.name != "duration_predictor" && call.name.rfind("vector_estimator", 0) != 0 && call.name.rfind("pitch_estimator", 0) != 0) continue;
            kinds.insert(call.name.substr(0, call.name.find('_')));
            every = every && call.intensity == 0.2f;
        }
        expect(every && kinds == std::set<std::string>({"duration", "pitch", "vector"}), "every graph that takes intensity takes the scaled value");
    }
    // The creak rule with the last stretch before a statement end left as sampled (controls.creak_rule.statement_end) and
    // decided by a list of voices (controls.creak_rule.applies).
    {
        CreakRule rule;
        rule.target = 0.2;
        rule.sonorant_chars = unicode::decode("aolw");
        const std::vector<std::string> phones = {"<sil>", "a", "b", "<sil>", "l", "ˈ", "a", "<x>", "<end_stmt>", "<sil>",
                                                 "o", "l", "<sil>", "b", "a", "l", "b", "<end_exclaim>"};
        const std::vector<int> durations = {2, 4, 1, 0, 2, 0, 4, 0, 0, 2, 4, 2, 1, 1, 4, 2, 1, 0};
        std::vector<float> sampled(2 * 30, 1.0f);
        std::fill_n(sampled.begin(), 30, 0.5f);
        for (int t : {2, 3, 4, 7, 9, 10, 11, 16, 17, 18, 19, 24, 25, 27}) sampled[30 + static_cast<std::size_t>(t)] = -1.0f;
        auto flags = [&](const CreakRule& with, CreakRecord* record) {
            std::vector<float> contour = sampled;
            *record = creak_trim(contour, phones, durations, with, 6.0, 10.0, 0.5);
            std::vector<int> unvoiced;
            for (int t = 0; t < 30; ++t) {
                if (!(contour[30 + static_cast<std::size_t>(t)] > 0.0f)) unvoiced.push_back(t);
            }
            return unvoiced;
        };
        CreakRecord record;
        const std::vector<int> whole = flags(rule, &record);
        expect(record.applied && std::abs(record.share - 14.0 / 22.0) < 1e-12 && record.skipped == 0 &&
                   std::find(whole.begin(), whole.end(), 9) == whole.end() && std::find(whole.begin(), whole.end(), 24) == whole.end(),
               "the rule on two sentences as a whole");
        rule.statement_ends = {"<end_stmt>", "<end_exclaim>"};
        expect(flags(rule, &record) == std::vector<int>({7, 9, 10, 11, 18, 19, 24, 25, 27}) && record.applied && record.skipped == 12 &&
                   std::abs(record.share - 0.7) < 1e-12 && std::abs(record.after - 0.2) < 1e-12 && std::abs(record.median_st - 13.0) < 1e-6,
               "the last stretch before each statement end is left as sampled");
        rule.statement_ends = {"<end_stmt>"};
        const std::vector<int> first = flags(rule, &record);
        expect(record.skipped == 6 && std::find(first.begin(), first.end(), 9) != first.end() && std::find(first.begin(), first.end(), 24) == first.end(),
               "only the ends the bundle names");
        rule.statement_ends = {"<end_stmt>", "<end_exclaim>"};
        std::vector<float> alone = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f};
        const std::vector<float> before = alone;
        record = creak_trim(alone, {"l", "a", "<end_stmt>"}, {2, 4, 0}, rule, 6.0, 10.0, 0.5);
        expect(alone == before && !record.measured && !record.applied && record.skipped == 6, "a target that is one such stretch has nothing left to measure");

        CreakRule floor;
        floor.target = 0.25;
        floor.sonorant_chars = unicode::decode("aolw");
        auto decided = [&](float line, std::optional<bool> applies, double target) {
            std::vector<float> contour(20, line);
            const float voicing[10] = {1, 1, -1, -1, -1, -1, 1, 1, 1, 1};
            std::copy_n(voicing, 10, contour.begin() + 10);
            CreakRule with = floor;
            with.target = target;
            return creak_trim(contour, {"a"}, {10}, with, 6.0, 10.0, 0.5, applies);
        };
        expect(!decided(-1.0f, std::nullopt, 0.25).applied && decided(-1.0f, true, 0.25).applied && std::abs(decided(-1.0f, true, 0.25).after - 0.2) < 1e-12 &&
                   decided(0.5f, std::nullopt, 0.25).applied && !decided(0.5f, false, 0.25).applied && decided(0.5f, false, 0.25).measured &&
                   !decided(-1.0f, true, 0.4).applied,
               "true or false decides the rule in place of the median test");

        // Through the streaming loop: a list of voices in place of the floor, and the record of the frames left out.
        auto records = [&](const std::string& extra, double floor_st) {
            const Json content = declared([&](Json& controls) {
                Json creak = controls.get("creak_rule");
                creak.set("min_median_st", Json(floor_st));
                const Json parts = Json::parse(extra);
                for (const auto& [key, value] : parts.items()) creak.set(key, value);
                controls.set("creak_rule", creak);
            });
            const FakeBundle bundle(content);
            auto spoken = fake_engine(bundle, content);
            SynthesisOptions options;
            options.steps = 1;
            options.seed = 3;
            std::vector<Json> out;
            synthesize_plan_stream(*spoken, plan_records(*spoken, fixture.get("stream").get("records")), options, [&](const StreamEvent& event) {
                if (event.type == StreamEvent::kAudio) out.push_back(event.metadata.get("creak_rule"));
                return true;
            });
            return out;
        };
        auto applied = [](const std::vector<Json>& all) {
            int count = 0;
            for (const Json& record : all) count += record.get("applied").boolean() ? 1 : 0;
            return count;
        };
        const std::vector<Json> plain = records("{}", 7.0);
        const int usual = applied(plain);
        expect(usual > 0 && applied(records(R"({"applies": {"by": "voice", "voices": ["scylla"]}})", 7.0)) == usual &&
                   applied(records(R"({"applies": {"by": "voice", "voices": ["ink"]}})", 7.0)) == 0 && applied(records("{}", 99.0)) == 0 &&
                   applied(records(R"({"applies": {"by": "voice", "voices": ["scylla"]}})", 99.0)) == usual &&
                   applied(records(R"({"applies": {"by": "other", "voices": []}})", 7.0)) == usual,
               "the rule runs for the voices the bundle lists");
        const std::vector<Json> spared = records(R"({"statement_end": {"skip": "last_stretch", "ends": ["<end_stmt>", "<end_exclaim>", "<end_question>"]}})", 7.0);
        int64_t skipped = 0;
        bool noted = spared.size() == plain.size() && !plain.empty();
        for (std::size_t i = 0; noted && i < spared.size(); ++i) {
            noted = spared[i].has("skipped") && !plain[i].has("skipped");
            skipped += spared[i].get("skipped").integer();
        }
        const std::vector<Json> unread = records(R"({"statement_end": {"skip": "other", "ends": ["<end_stmt>"]}})", 7.0);
        expect(noted && skipped > 0 && !unread.empty() && !unread.front().has("skipped"), "the creak record counts the frames left out at statement ends");
    }

    // The edge-silence rule: the helper against the Python one, and a rap stream whose first and last targets are faded.
    for (const Json& c : fixture.get("edges").elements()) {
        std::vector<float> faded = floats(c.get("audio"));
        std::vector<int> durations;
        for (int64_t value : ints(c.get("durations"))) durations.push_back(static_cast<int>(value));
        const auto treated = edge_silence(faded, strings(c.get("phones")), durations, c.get("lead").boolean(), c.get("tail").boolean(),
                                          c.get("ramp").integer(), 4);
        expect(treated.first == c.get("lead_samples").integer() && treated.second == c.get("tail_samples").integer() &&
                   close_to(faded, floats(c.get("expected")), 1e-6),
               "edge silence on " + label(c.get("phones")));
    }
    // carried_phase_block against engine.py's, and a decode through a decoder window: one bucket graph, the pitch each window
    // is fed (its first block carrying the phase in), and the same samples as one whole decode.
    for (const Json& c : fixture.get("phase_blocks").elements()) {
        const float got = carried_phase_block(floats(c.get("blocks")), static_cast<std::size_t>(c.get("block").integer()), c.get("step").num());
        expect(std::fabs(got - c.get("expected").num()) <= 1e-4 * std::max(1.0, std::fabs(c.get("expected").num())),
               "carried phase block " + std::to_string(c.get("block").integer()) + ": " + std::to_string(got) + " vs " + std::to_string(c.get("expected").num()));
    }
    {
        const Json& c = fixture.get("windowed");
        std::vector<FakeCall> calls;
        auto windowed = open("windowed", &calls);
        windowed->set_decoder_noise([](int, uint64_t, bool, int64_t samples, float* out) { std::fill_n(out, samples, 0.0f); });
        const int64_t frames = c.get("frames").integer(), left = c.get("left").integer();
        const std::vector<float> latents(24 * static_cast<std::size_t>(frames), 0.5f), context(24 * static_cast<std::size_t>(left), 0.25f);
        const std::vector<float> pitch = floats(c.get("pitch")), left_pitch = floats(c.get("left_pitch"));
        DecodeRequest request;
        request.voice = "scylla";
        request.language = "en_us";
        request.left = &context;
        request.left_frames = left;
        request.pitch = &pitch;
        request.left_pitch = &left_pitch;
        std::vector<float> lead;
        request.lead_samples = c.get("lead").integer();
        request.lead_out = &lead;
        const std::vector<float> audio = windowed->decode(latents, frames, request);
        std::vector<std::vector<float>> fed;
        bool one_bucket = true;
        for (const FakeCall& call : calls) {
            if (call.name.rfind("vocoder", 0) != 0) continue;
            one_bucket = one_bucket && call.name == c.get("graph").str();
            fed.push_back(call.f0);
        }
        bool same = one_bucket && fed.size() == c.get("calls").size() && static_cast<int64_t>(audio.size()) == c.get("samples").integer() &&
                    static_cast<int64_t>(lead.size()) == c.get("lead_samples").integer();
        for (std::size_t i = 0; same && i < fed.size(); ++i) same = close_to(fed[i], floats(c.get("calls")[i]), 1e-5);
        std::vector<float> blocks;
        for (std::size_t i = 0; i + 255 < audio.size(); i += 256) blocks.push_back(audio[i] * 1000.0f);
        expect(same && close_to(blocks, floats(c.get("blocks")), 1e-5), "a decode through the decoder's window");
        // The same decoder named at the window's bucket only: the bundle opens and decodes the same.
        std::vector<FakeCall> only_calls;
        auto only = open("window_only", &only_calls);
        only->set_decoder_noise([](int, uint64_t, bool, int64_t samples, float* out) { std::fill_n(out, samples, 0.0f); });
        std::vector<float> only_lead;
        request.lead_out = &only_lead;
        const std::vector<float> again = only->decode(latents, frames, request);
        bool through_window = !only_calls.empty();
        for (const FakeCall& call : only_calls) through_window = through_window && (call.name.rfind("vocoder", 0) != 0 || call.name == c.get("graph").str());
        expect(through_window && again == audio && only_lead == lead, "a windowed decoder named at its window's bucket only");
    }

    // JoinBlend against streaming.py's: what each target plays and carries over, then the passage's end.
    for (const Json& c : fixture.get("joins").elements()) {
        JoinBlend blend(c.get("hold").integer(), c.get("fade").integer());
        bool same = true;
        for (const Json& step : c.get("steps").elements()) {
            std::vector<float> audio = floats(step.get("audio"));
            const int64_t carried = blend.push(floats(step.get("lead")), audio);
            same = same && carried == step.get("carried").integer() && blend.lead() == step.get("held").integer() &&
                   close_to(audio, floats(step.get("out")), 1e-6);
        }
        std::vector<float> ending;
        blend.finish(ending);
        expect(same && close_to(ending, floats(c.get("finish")), 1e-6) && blend.lead() == 0,
               "join blend (hold " + std::to_string(c.get("hold").integer()) + ", fade " + std::to_string(c.get("fade").integer()) + ")");
    }
    {
        std::vector<Json> faded, plain, spoken_targets;
        const std::vector<float> rap_faded = speak("edges", std::nullopt, 3, nullptr, &faded, "rap");
        auto plain_engine = open("edges");
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 3;
        options.style = "rap";
        options.edge_silence = false;
        std::vector<float> rap_plain;
        synthesize_plan_stream(*plain_engine, plan_records(*plain_engine, fixture.get("stream").get("records")), options, [&](const StreamEvent& event) {
            if (event.type == StreamEvent::kAudio) {
                rap_plain.insert(rap_plain.end(), event.audio->begin(), event.audio->end());
                plain.push_back(event.metadata);
            }
            return true;
        });
        speak("edges", std::nullopt, 3, nullptr, &spoken_targets);
        const Json& want = fixture.get("edge_stream");
        bool same = faded.size() == want.size() && rap_faded.size() == rap_plain.size();
        for (std::size_t i = 0; same && i < faded.size(); ++i) {
            same = faded[i].get("edge_silence").get("lead_samples").integer(0) == want[i].get("lead_samples").integer(0) &&
                   faded[i].get("edge_silence").get("tail_samples").integer(0) == want[i].get("tail_samples").integer(0) &&
                   faded[i].get("edge_silence").is_null() == want[i].is_null();
        }
        const int64_t lead = want[0].get("lead_samples").integer(), ramp = 100;
        bool quiet = same && lead > ramp;
        for (int64_t i = 0; quiet && i < lead - ramp; ++i) quiet = rap_faded[static_cast<std::size_t>(i)] == 0.0f && rap_plain[static_cast<std::size_t>(i)] != 0.0f;
        for (std::size_t i = static_cast<std::size_t>(lead); quiet && i + 512 < rap_faded.size(); ++i) quiet = rap_faded[i] == rap_plain[i];
        auto untouched = [](const std::vector<Json>& targets) {
            return std::all_of(targets.begin(), targets.end(), [](const Json& t) { return t.get("edge_silence").is_null(); });
        };
        expect(same && quiet && untouched(plain) && untouched(spoken_targets), "edge silence on a rap stream: the first and last targets only");
    }

    // The pitch graph for singing from the score: the pitch each phrase keeps, given noise of all ones, against the Python engine.
    {
        auto graphed = open("sung_graph");
        EngineSongFrontend frontend(*graphed);
        PlanSettings settings;
        settings.pad = 0.02;
        const SongPlan plan = plan_song(parse_bundle_score(fixture.get("sing").get("score").dump(), graphed->singing()), frontend, "scylla", "en_us", settings);
        bool same = graphed->sings_from_pitch_graph() && plan.phrases.size() == fixture.get("pitch_graph").size();
        for (std::size_t i = 0; same && i < plan.phrases.size(); ++i) {
            const PhrasePlan& item = plan.phrases[i];
            const SungConditioning sung{&item.melody, plan.mode_id, 1.0, std::nullopt};
            SentenceRequest request;
            request.voice = "scylla";
            request.language = "en_us";
            request.steps = 1;
            request.sampler = "euler";
            request.durations = &item.durations;
            request.sung = &sung;
            request.noise = [](int64_t frames, float* pitch, float* flow) {
                std::fill_n(pitch, 2 * frames, 1.0f);
                std::fill_n(flow, 24 * frames, 1.0f);
            };
            const SentenceResult result = graphed->synthesize_sentence(item.sentence, request);
            const Json& want = fixture.get("pitch_graph")[i];
            same = result.metadata.get("contour_source").str() == want.get("source").str() && close_to(result.pitch, floats(want.get("pitch")), 2e-6);
        }
        expect(same, "the pitch graph gives the contour of a phrase sung from the score");
        // The pitch settings of a sung request change the sampled offset before the contour is packed.
        bool set = plan.phrases.size() == fixture.get("pitch_graph_set").size(), moved = false;
        for (std::size_t i = 0; set && i < plan.phrases.size(); ++i) {
            const PhrasePlan& item = plan.phrases[i];
            SungConditioning sung{&item.melody, plan.mode_id, 1.0, std::nullopt};
            sung.pitch_follow = 0.25;
            sung.pitch_level = true;
            SentenceRequest request;
            request.voice = "scylla";
            request.language = "en_us";
            request.steps = 1;
            request.sampler = "euler";
            request.durations = &item.durations;
            request.sung = &sung;
            request.noise = [](int64_t frames, float* pitch, float* flow) {
                std::fill_n(pitch, 2 * frames, 1.0f);
                std::fill_n(flow, 24 * frames, 1.0f);
            };
            const SentenceResult result = graphed->synthesize_sentence(item.sentence, request);
            set = close_to(result.pitch, floats(fixture.get("pitch_graph_set")[i].get("pitch")), 2e-6);
            moved = moved || !close_to(result.pitch, floats(fixture.get("pitch_graph")[i].get("pitch")), 2e-6);
        }
        expect(set && moved, "the pitch settings shape the contour the pitch graph samples");
        SingRequest out_of_range;
        out_of_range.voice = "scylla";
        out_of_range.pitch_follow = 1.5;
        bool refused = false;
        try {
            resolve_sing_request(frontend, parse_bundle_score(fixture.get("sing").get("score").dump(), graphed->singing()), out_of_range);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a pitch_follow outside 0 to 1 is refused");
        expect(singing_info(*graphed).get("pitch_settings").boolean() &&
                   !singing_info(*open("sung")).get("pitch_settings").boolean(true),
               "voices_json says where the pitch settings act");
        expect(!open("sung")->sings_from_pitch_graph(), "a bundle without the pitch graph sings from the score alone");
    }

    // Sung diction and the rules a bundle states itself (singing.diction, timing, phrase_room, phrase_fade, gap_marks).
    {
        auto stated = open("sung_stated");
        stated->set_decoder_noise([](int, uint64_t, bool, int64_t samples, float* out) { std::fill_n(out, samples, 0.0f); });
        EngineSongFrontend frontend(*stated);
        PlanSettings settings;
        settings.pad = 0.02;
        const Score score = parse_bundle_score(fixture.get("sing").get("score").dump(), stated->singing());
        const SongPlan plan = plan_song(score, frontend, "scylla", "en_us", settings);
        bool same = plan.phrases.size() == fixture.get("stated_plan").size();
        for (std::size_t i = 0; same && i < plan.phrases.size(); ++i) {
            const Json& want = fixture.get("stated_plan")[i];
            const std::vector<int>& d = plan.phrases[i].durations;
            const std::vector<int>& w = plan.phrases[i].sentence.word_starts;
            same = plan.phrases[i].sentence.phones == strings(want.get("phones")) && std::vector<int64_t>(d.begin(), d.end()) == ints(want.get("durations")) &&
                   std::vector<int64_t>(w.begin(), w.end()) == ints(want.get("word_starts")) && std::abs(plan.phrases[i].phrase.end - want.get("end").num()) < 1e-9;
        }
        SingRequest request;
        request.voice = "scylla";
        request.language = "en_us";
        request.seed = 5;
        request.plan.pad = 0.02;
        Json metadata;
        const std::vector<float> song = sing(*stated, score, request, &metadata);
        expect(same && static_cast<int64_t>(song.size()) == fixture.get("stated_samples").integer(), "sung diction and the rules a bundle states");
        auto with_rules = open("default");
        const SingingControls& declared = with_rules->singing();
        expect(declared.diction == std::vector<std::pair<std::string, std::string>>{{"ɾ", "t"}} && declared.phrase_room && declared.phrase_fade &&
                   declared.syllable_timing && declared.rest_mark == "<nonverbal>" && declared.sounded_rest_frames == 15,
               "the sung rules the bundle declares");
    }

    // The consonant fit and the beat shift against singing.consonant_fit and singing.beat_shift.
    {
        SingingControls controls;
        controls.beat_margin = 3;
        controls.fit_strip = unicode::decode(fixture.get("fits").get("strip").str());
        controls.fit_vowels = unicode::decode(fixture.get("fits").get("vowels").str());
        for (const auto& [name, members] : fixture.get("fits").get("classes").items()) controls.consonant_classes.emplace_back(name, strings(members));
        for (const auto& [name, lengths] : fixture.get("fits").get("targets").items()) {
            controls.consonant_targets[name] = {static_cast<int>(lengths[0].integer()), static_cast<int>(lengths[1].integer()), static_cast<int>(lengths[2].integer())};
        }
        for (const Json& c : fixture.get("fits").get("cases").elements()) {
            std::vector<int> durations, starts;
            for (int64_t value : ints(c.get("durations"))) durations.push_back(static_cast<int>(value));
            for (int64_t value : ints(c.get("word_starts"))) starts.push_back(static_cast<int>(value));
            const std::vector<int> fitted = consonant_fit(strings(c.get("phones")), durations, starts, controls);
            const std::vector<int> shifted = beat_shift(strings(c.get("phones")), fitted, controls);
            expect(std::vector<int64_t>(fitted.begin(), fitted.end()) == ints(c.get("fitted")) && std::vector<int64_t>(shifted.begin(), shifted.end()) == ints(c.get("shifted")),
                   "consonant fit and beat shift on " + label(c.get("phones")));
        }
    }

    // Sung phone timing with one syllable per note, against singing.score_durations given the phrase's notes.
    for (const Json& c : fixture.get("syllable_timing").elements()) {
        std::vector<ScoreWord> words;
        for (const Json& w : c.get("words").elements()) {
            ScoreWord word;
            word.text = "w";
            word.start = w[0].num();
            word.end = w[1].num();
            words.push_back(word);
        }
        std::vector<ScoreNote> notes;
        for (const Json& n : c.get("notes").elements()) {
            ScoreNote note;
            note.label = "n";
            if (n[0].is_number()) note.midi = static_cast<int>(n[0].integer());
            note.start = n[1].num();
            note.end = n[2].num();
            notes.push_back(note);
        }
        std::vector<int> starts;
        for (int64_t value : ints(c.get("word_starts"))) starts.push_back(static_cast<int>(value));
        const std::vector<int> got = score_durations(strings(c.get("phones")), starts, words, c.get("total").integer(), c.get("share").num(), 512, 24000, &notes);
        expect(std::vector<int64_t>(got.begin(), got.end()) == ints(c.get("expected")),
               "one syllable per note: " + label(c.get("phones")) + " -> " + Json::array_of(got).dump().substr(0, 120));
    }

    // Singing: the bundle's sung row, one flow call per evaluation, the decoder fed the score's melody.
    {
        const Json& c = fixture.get("sing");
        std::vector<FakeCall> calls;
        auto singer = open("sung", &calls);
        singer->set_decoder_noise([](int, uint64_t, bool, int64_t samples, float* out) { std::fill_n(out, samples, 0.0f); });
        SingRequest request;
        request.voice = "scylla";
        request.language = "en_us";
        request.seed = 5;
        request.plan.pad = 0.02;
        Json metadata;
        const Score score = parse_bundle_score(c.get("score").dump(), singer->singing());
        const std::vector<float> song = sing(*singer, score, request, &metadata);
        int64_t flow_calls = 0;
        std::set<int64_t> modes;
        bool score_only = true;
        for (const FakeCall& call : calls) {
            if (call.name.rfind("vector_estimator", 0) != 0) continue;
            ++flow_calls;
            modes.insert(call.mode);
            score_only = score_only && call.contour_zero && !call.melody_zero;
        }
        const std::vector<int64_t> want_modes = ints(c.get("modes"));
        expect(flow_calls == c.get("flow_calls").integer() && std::vector<int64_t>(modes.begin(), modes.end()) == want_modes && score_only,
               "a sung phrase: one flow call per evaluation on the sung row, from the score alone");
        expect(metadata.get("decoder").str() == c.get("decoder").str() && metadata.get("steps").integer() == c.get("steps").integer() &&
                   metadata.get("guidance").num() == c.get("guidance").num() && static_cast<int64_t>(song.size()) == c.get("samples").integer(),
               "a sung phrase: settings and length " + metadata.dump().substr(0, 200));
        // The pitch each phrase's decoder is fed: the score's melody, bridged over rests.
        SentenceRequest sentence;
        EngineSongFrontend frontend(*singer);
        PlanSettings settings;
        settings.pad = 0.02;
        const SongPlan plan = plan_song(score, frontend, "scylla", "en_us", settings);
        bool same = plan.phrases.size() == c.get("blocks").size();
        for (std::size_t i = 0; same && i < plan.phrases.size(); ++i) {
            same = close_to(sung_block_f0(singer->sung_pitch(plan.phrases[i].melody, plan.phrases[i].frames)), floats(c.get("blocks")[i]), 2e-6);
        }
        expect(same, "a sung phrase: the decoder's pitch is the score's melody");
        // The plan: room at the phrase ends and the sounded-pause mark on its long rests, as the Python planner gives them.
        bool planned = plan.phrases.size() == c.get("plan").size();
        for (std::size_t i = 0; planned && i < plan.phrases.size(); ++i) {
            const Json& want = c.get("plan")[i];
            const std::vector<int>& d = plan.phrases[i].durations;
            const std::vector<int>& w = plan.phrases[i].sentence.word_starts;
            planned = plan.phrases[i].sentence.phones == strings(want.get("phones")) && std::vector<int64_t>(d.begin(), d.end()) == ints(want.get("durations")) &&
                      std::vector<int64_t>(w.begin(), w.end()) == ints(want.get("word_starts")) && std::abs(plan.phrases[i].phrase.end - want.get("end").num()) < 1e-9;
        }
        expect(planned, "a sung plan: phrase lengths and sounded-pause marks");
        request.guidance = 3.0;
        std::string error;
        try {
            sing(*singer, score, request, &metadata);
        } catch (const std::invalid_argument& failure) {
            error = failure.what();
        }
        expect(error == c.get("guidance_error").str(), "guidance is refused: '" + error + "'");
    }
}

// A bundle's files with timing styles (controls.timing_styles): `block` as the manifest's key, a component for each name in
// `graphs` (a copy of the duration graph's), and `span_buckets` where given.
Json with_timing_styles(const Json& files, const Json& block, const std::vector<std::string>& graphs, const Json& span_buckets = Json()) {
    Json out = files, manifest = files.get("manifest.json");
    Json controls = manifest.get("controls"), components = manifest.get("components");
    for (const std::string& graph : graphs) components.set(graph, components.get("duration_predictor"));
    if (!block.is_null()) controls.set("timing_styles", block);
    if (!span_buckets.is_null()) controls.set("span_buckets", span_buckets);
    manifest.set("controls", controls);
    manifest.set("components", components);
    out.set("manifest.json", manifest);
    return out;
}

// One fixture stream spoken in `timing_style`: its targets as the fixture has them, and its graph calls once the duration
// graph `renamed` is read as duration_predictor.
bool stream_as_fixture(Engine& engine, std::vector<FakeCall>& log, const Json& c, const std::string& timing_style, const std::string& stated,
                       const std::string& renamed, std::string* detail) {
    SynthesisOptions options;
    options.steps = 1;
    options.seed = 0;
    options.timing_style = timing_style;
    std::vector<std::pair<Json, std::size_t>> spoken;
    const Plan plan = plan_records(engine, c.get("records"));
    log.clear();
    synthesize_plan_stream(engine, plan, options, [&](const StreamEvent& event) {
        if (event.type == StreamEvent::kAudio) spoken.emplace_back(event.metadata, event.audio->size());
        return true;
    });
    const auto& want = c.get("targets").elements();
    *detail = std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size());
    if (spoken.size() != want.size()) return false;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const Json& got = spoken[i].first;
        const Json& w = want[i];
        if (got.get("chunk").get("chunk_id").str() != w.get("chunk_id").str() || strings(got.get("phones")) != strings(w.get("phones")) ||
            ints(got.get("durations")) != ints(w.get("durations")) || static_cast<int64_t>(spoken[i].second) != w.get("samples").integer() ||
            got.get("latent_frames").integer(-1) != w.get("latent_frames").integer(-2) || got.get("timing_style").str() != stated ||
            got.has("timing_style") != !stated.empty()) {
            *detail = "target " + std::to_string(i) + ": " + got.dump().substr(0, 400);
            return false;
        }
    }
    std::vector<FakeCall> calls = log;
    std::size_t timed = 0;
    for (FakeCall& call : calls) {
        if (call.name.rfind("duration_predictor", 0) != 0) continue;
        ++timed;
        if (call.name != renamed) {
            *detail = "a duration call ran " + call.name + ", expected " + renamed;
            return false;
        }
        call.name = "duration_predictor";
    }
    if (timed == 0) {
        *detail = "no duration call";
        return false;
    }
    return same_calls(calls, c.get("calls"), detail);
}

// Timing styles (controls.timing_styles) on the fake v5_3 bundle: a request that names no style speaks as the fixture's
// streams do, a named style is timed by its own graph (which lasts one frame more a phone: the fixture's stream at two
// frames a phone), and the names and blocks that are refused.
void timing_styles_checks(const Json& fixture) {
    const Json& marked = fixture.get("bundles").get("marked");
    const Json block = Json::parse(R"({"default": "steady", "component": "duration_predictor", "styles": {
        "steady": {"duration_predictor": "duration_predictor"}, "brisk": {"duration_predictor": "duration_predictor_brisk"}}})");
    const Json styled_files = with_timing_styles(marked, block, {"duration_predictor_brisk"});
    const FakeBundle styled(styled_files), plain(marked);
    {
        auto engine = fake_engine(styled, styled_files);
        const auto& styles = engine->timing_styles();
        expect(styles.size() == 2 && styles[0] == std::make_pair(std::string("steady"), std::string("duration_predictor")) &&
                   styles[1] == std::make_pair(std::string("brisk"), std::string("duration_predictor_brisk")) && engine->default_timing_style() == "steady",
               "the bundle's timing styles in its order, and the default");
        for (const char* name : {"", "default", " Default ", "steady", "STEADY"}) {
            expect(engine->timing_style(name) == std::make_pair(std::string("steady"), std::string("duration_predictor")),
                   std::string("timing style '") + name + "' is the default");
        }
        expect(engine->timing_style(" Brisk ") == std::make_pair(std::string("brisk"), std::string("duration_predictor_brisk")), "a named timing style");
        std::string message;
        try {
            engine->timing_style("quick");
        } catch (const std::invalid_argument& error) {
            message = error.what();
        }
        expect(message == "Unknown timing style 'quick'; this bundle has steady, brisk (default: steady)", "an unknown timing style names the bundle's: " + message);
        auto without = fake_engine(plain, marked);
        message.clear();
        try {
            without->timing_style("brisk");
        } catch (const std::invalid_argument& error) {
            message = error.what();
        }
        expect(without->timing_styles().empty() && without->timing_style("default") == std::make_pair(std::string(), std::string("duration_predictor")) &&
                   message.find("declares no timing styles") != std::string::npos,
               "a bundle without the key has one timing: " + message);
    }
    for (const Json& c : fixture.get("streams").elements()) {
        if (c.get("bundle").str() != "marked") continue;
        const double frames = c.get("frames_per_phone").num();
        const std::string name = "timing styles, stream '" + c.get("name").str() + "'";
        std::string detail;
        for (const char* style : {"", "default", "steady"}) {
            std::vector<FakeCall> log;
            auto engine = fake_engine(styled, styled_files, &log, static_cast<float>(frames));
            expect(stream_as_fixture(*engine, log, c, style, "steady", "duration_predictor", &detail),
                   name + " in the default style ('" + style + "') is as without the key (" + detail + ")");
        }
        std::vector<FakeCall> log;
        auto without = fake_engine(plain, marked, &log, static_cast<float>(frames));
        expect(stream_as_fixture(*without, log, c, "default", "", "duration_predictor", &detail), name + " on the bundle without the key (" + detail + ")");
        bool refused = false;
        log.clear();
        try {
            stream_as_fixture(*without, log, c, "brisk", "", "duration_predictor", &detail);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused && log.empty(), name + ": a bundle without the key refuses a named style before any graph runs");
        if (frames == 2.0) {  // the style's graph at one frame a phone gives the two frames the fixture's graph gave
            auto engine = fake_engine(styled, styled_files, &log, 1.0f);
            expect(stream_as_fixture(*engine, log, c, "brisk", "brisk", "duration_predictor_brisk", &detail), name + " in the other style (" + detail + ")");
            refused = false;
            log.clear();
            try {
                stream_as_fixture(*engine, log, c, "quick", "", "duration_predictor", &detail);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            expect(refused && log.empty(), name + ": an unknown style is refused before any graph runs");
        }
    }
    {
        // A target without given durations, and the durations alone.
        std::vector<FakeCall> log;
        auto engine = fake_engine(styled, styled_files, &log);
        Sentence sentence;
        sentence.phones = {"<sil>", "a", "b", "<sil>"};
        const DeliveryTensors delivery = engine->delivery_tensors("scylla", Delivery::parse(nullptr));
        const std::vector<int> steady = engine->durations(sentence, engine->voice_index("scylla"), engine->language_index("en_us"), delivery, 1.0),
                               brisk = engine->durations(sentence, engine->voice_index("scylla"), engine->language_index("en_us"), delivery, 1.0, std::nullopt, "brisk");
        bool doubled = steady.size() == brisk.size() && !steady.empty();
        for (std::size_t i = 0; doubled && i < steady.size(); ++i) doubled = brisk[i] == 2 * steady[i];
        expect(doubled && log.size() == 2 && log[0].name == "duration_predictor" && log[1].name == "duration_predictor_brisk" && log[1].span == log[0].span,
               "the durations of a target in each timing style");
    }
    {
        // Narrower duration graphs (controls.span_buckets) are the default style's: another style runs its own graph at the
        // full span width.
        const Json narrow_files = with_timing_styles(marked, block, {"duration_predictor_brisk", "duration_predictor_32"},
                                                     Json::parse(R"([{"phones": 32, "duration_predictor": "duration_predictor_32"}])"));
        const FakeBundle narrow(narrow_files);
        std::vector<FakeCall> log;
        auto engine = fake_engine(narrow, narrow_files, &log);
        std::set<std::pair<std::string, int64_t>> ran[2];
        std::size_t index = 0;
        for (const char* style : {"", "brisk"}) {
            SynthesisOptions options;
            options.text = "ab oh.";
            options.voice = "scylla";
            options.steps = 1;
            options.seed = 0;
            options.timing_style = style;
            log.clear();
            synthesize_stream(*engine, options, [](const StreamEvent&) { return true; });
            for (const FakeCall& call : log) {
                if (call.name.rfind("duration_predictor", 0) == 0) ran[index].emplace(call.name, call.span);
            }
            ++index;
        }
        expect(ran[0] == std::set<std::pair<std::string, int64_t>>{{"duration_predictor_32", 32}} &&
                   ran[1] == std::set<std::pair<std::string, int64_t>>{{"duration_predictor_brisk", 64}},
               "narrower duration graphs are the default style's; another style runs at the full span width");
    }
    // What a bundle must give with the key.
    const std::vector<std::pair<std::string, std::string>> broken = {
        {"no styles", R"({"default": "steady", "styles": {}})"},
        {"a default that is no style", R"({"default": "quick", "styles": {"steady": {"duration_predictor": "duration_predictor"}}})"},
        {"a default on another graph", R"({"default": "brisk", "styles": {"steady": {"duration_predictor": "duration_predictor"}, "brisk": {"duration_predictor": "duration_predictor_brisk"}}})"},
        {"no default", R"({"styles": {"steady": {"duration_predictor": "duration_predictor"}}})"},
        {"another component", R"({"default": "steady", "component": "pitch_estimator", "styles": {"steady": {"duration_predictor": "duration_predictor"}}})"},
        {"a style without a graph", R"({"default": "steady", "styles": {"steady": {"duration_predictor": "duration_predictor"}, "brisk": {}}})"},
        {"a style named default", R"({"default": "steady", "styles": {"steady": {"duration_predictor": "duration_predictor"}, "default": {"duration_predictor": "duration_predictor_brisk"}}})"},
        {"a name in capitals", R"({"default": "steady", "styles": {"steady": {"duration_predictor": "duration_predictor"}, "Brisk": {"duration_predictor": "duration_predictor_brisk"}}})"},
        {"a block that is no object", R"("brisk")"}};
    auto opens = [&](const Json& files) {
        const FakeBundle bundle(files);
        try {
            fake_engine(bundle, files);
        } catch (const std::invalid_argument&) {
            return false;
        }
        return true;
    };
    for (const auto& [what, text] : broken) {
        expect(!opens(with_timing_styles(marked, Json::parse(text), {"duration_predictor_brisk"})), "timing styles with " + what + " are refused");
    }
    expect(!opens(with_timing_styles(marked, block, {})), "a timing style whose graph the bundle lacks is refused");
    {
        Json files = with_timing_styles(marked, block, {"duration_predictor_brisk"});
        Json manifest = files.get("manifest.json"), components = manifest.get("components"), graph = components.get("duration_predictor_brisk");
        graph.set("inputs", components.get("vocoder").get("inputs"));
        components.set("duration_predictor_brisk", graph);
        manifest.set("components", components);
        files.set("manifest.json", manifest);
        expect(!opens(files), "a timing style's graph takes the duration graph's inputs");
    }
    expect(opens(with_timing_styles(marked, Json::parse(R"({"default": "steady", "styles": {"steady": {"duration_predictor": "duration_predictor"}}})"), {})),
           "one style, the default, is a whole block");
}

// Non-verbal marks against the Python runtime on the fake bundle of tests/test_v5_3.py (generate_fixtures.v5_3_cases): the
// frames and events of marked phones, the bundles the contract refuses, the marks in the phones, and what speech gives the
// graphs (the duration graph's pace slot among it).
void v5_3_suite(const Json& fixture) {
    events_suite(fixture.get("events"));
    durations_suite(fixture.get("durations"));
    {
        std::map<std::string, int> token_to_id;
        for (const auto& [token, id] : fixture.get("events").get("token_to_id").items()) token_to_id[token] = static_cast<int>(id.integer());
        const auto bits = modifier_bits(token_to_id);
        expect(bits.at(kSpanMark) == fixture.get("bits").get(kSpanMark).integer() && bits.at(kSpanLong) == fixture.get("bits").get(kSpanLong).integer(),
               "the marks have their own modifier bits");
    }
    const Json& files = fixture.get("bundles");
    std::map<std::string, std::unique_ptr<FakeBundle>> bundles;
    for (const auto& [name, content] : files.items()) bundles[name] = std::make_unique<FakeBundle>(content);
    auto open = [&](const std::string& name, std::vector<FakeCall>* log = nullptr, float frames_per_phone = 1.0f) {
        return fake_engine(*bundles.at(name), files.get(name), log, frames_per_phone);
    };
    for (const std::string& name : strings(fixture.get("refused"))) {
        bool refused = false;
        try {
            open(name);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a bundle with " + name + " marks is refused");
    }
    expect(open("marked")->v5() && open("marked")->v5_2(), "a v5_3 bundle has the v5_2 graphs");
    std::map<std::string, std::unique_ptr<Engine>> engines;
    for (const Json& c : fixture.get("phonemize").elements()) {
        const std::string bundle = c.get("bundle").str();
        if (!engines.count(bundle)) engines[bundle] = open(bundle);
        const Phonemized got = engines.at(bundle)->phonemize(c.get("text").str(), "en_us", c.get("nonverbal").boolean());
        const std::vector<int64_t> starts(got.word_starts.begin(), got.word_starts.end()),
            candidates(got.word_boundary_candidates.begin(), got.word_boundary_candidates.end());
        expect(got.phones == strings(c.get("phones")) && starts == ints(c.get("word_starts")) && candidates == ints(c.get("word_boundary_candidates")),
               "phonemize " + label(c.get("text")) + " on '" + bundle + "'" + (c.get("nonverbal").boolean() ? "" : " without the non-verbal table") + ": " +
                   Json::array_of(got.phones).dump());
    }
    for (const Json& c : fixture.get("streams").elements()) {
        const std::string name = "v5_3 stream '" + c.get("name").str() + "'";
        std::vector<FakeCall> log;
        auto engine = open(c.get("bundle").str(), &log, static_cast<float>(c.get("frames_per_phone").num()));
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 0;
        std::vector<std::pair<Json, std::size_t>> spoken;
        const Plan plan = plan_records(*engine, c.get("records"));
        expect(same_json(plan.to_json(), c.get("plan")), name + ": plan " + plan.to_json().dump().substr(0, 300));
        log.clear();
        synthesize_plan_stream(*engine, plan, options, [&](const StreamEvent& event) {
            if (event.type == StreamEvent::kAudio) spoken.emplace_back(event.metadata, event.audio->size());
            return true;
        });
        const auto& want = c.get("targets").elements();
        expect(spoken.size() == want.size(), name + ": " + std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size()));
        for (std::size_t i = 0; i < std::min(spoken.size(), want.size()); ++i) {
            const Json& got = spoken[i].first;
            const Json& w = want[i];
            bool same = got.get("chunk").get("chunk_id").str() == w.get("chunk_id").str() && got.get("chunk").get("text").str() == w.get("text").str() &&
                        strings(got.get("phones")) == strings(w.get("phones")) && ints(got.get("durations")) == ints(w.get("durations")) &&
                        static_cast<int64_t>(spoken[i].second) == w.get("samples").integer();
            for (const char* key : {"latent_frames", "context_before", "context_after"}) same = same && got.get(key).integer(-1) == w.get(key).integer(-2);
            expect(same, name + " target " + std::to_string(i) + ": " + got.dump().substr(0, 500));
        }
        std::string detail;
        expect(same_calls(log, c.get("calls"), &detail), name + ": graph calls (" + detail + ")");
        std::vector<FakeCall> calls;
        for (const FakeCall& call : log) {
            if (call.name.rfind("g2p", 0) != 0) calls.push_back(call);
        }
        bool slots = calls.size() == c.get("calls").size();
        for (std::size_t i = 0; slots && i < calls.size(); ++i) {
            const Json& w = c.get("calls")[i];
            if (w.has("pace_present")) slots = calls[i].pace_present == w.get("pace_present").boolean() && calls[i].pace == static_cast<float>(w.get("pace").num());
        }
        expect(slots, name + ": the pace slot of each graph");
    }
    // The pitch graph's start noise (controls.pitch.start_noise): the rule on its own, then on the targets of a request.
    const Json& start = fixture.get("start_noise");
    for (const Json& c : start.get("rows").elements()) {
        std::vector<float> row = floats(c.get("row"));
        const std::vector<float> expected = floats(c.get("expected"));
        shape_start_noise(row.data(), row.size(), c.get("scale").num(), c.get("limit").num());
        bool same = row.size() == expected.size();
        for (std::size_t t = 0; same && t < row.size(); ++t) same = std::abs(row[t] - expected[t]) <= 1e-6f;
        expect(same, "start noise of " + std::to_string(row.size()) + " frames at scale " + c.get("scale").dump() + ", limit " + c.get("limit").dump());
    }
    {
        std::vector<float> row = {0.5f, -1.25f, 2.0f}, kept = row;
        shape_start_noise(row.data(), row.size(), 1.0, 2.0);
        shape_start_noise(row.data(), row.size(), 0.5, 0.0);
        shape_start_noise(row.data(), 0, 0.5, 2.0);
        expect(row == kept, "a scale of one, no slow cosine or no frame leaves the row untouched");
    }
    for (const std::string& name : strings(start.get("refused"))) {
        bool refused = false;
        try {
            open(name);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a bundle with the key of " + name + " is refused");
    }
    auto spoken = [&](const std::string& bundle, std::vector<FakeCall>* log) {
        auto engine = open(bundle, log);
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 5;
        std::vector<float> audio;
        const Plan plan = plan_records(*engine, start.get("records"));
        log->clear();
        synthesize_plan_stream(*engine, plan, options, [&](const StreamEvent& event) {
            if (event.type == StreamEvent::kAudio) audio.insert(audio.end(), event.audio->begin(), event.audio->end());
            return true;
        });
        return audio;
    };
    std::vector<FakeCall> plain, one, half;
    const std::vector<float> plain_audio = spoken("start_plain", &plain), one_audio = spoken("start_one", &one), half_audio = spoken("start_half", &half);
    bool as_before = plain_audio == one_audio && plain.size() == one.size();
    for (std::size_t i = 0; as_before && i < plain.size(); ++i) {
        as_before = plain[i].name == one[i].name && plain[i].noise == one[i].noise && plain[i].noise_sum == one[i].noise_sum && plain[i].f0 == one[i].f0;
    }
    expect(as_before && !plain_audio.empty(), "a start-noise scale of one speaks as a bundle without the key");
    const double scale = start.get("slow_scale").num(), seconds = start.get("slow_seconds").num();
    bool shaped = plain.size() == half.size() && plain_audio.size() == half_audio.size() && plain_audio != half_audio;
    int targets = 0;
    for (std::size_t i = 0; shaped && i < plain.size(); ++i) {
        shaped = plain[i].name == half[i].name && plain[i].frames == half[i].frames && plain[i].noise_sum == half[i].noise_sum;
        if (!shaped || plain[i].pitch_time != 0.0f) continue;   // the first call of a target's pitch graph: its start noise
        std::vector<float> want = plain[i].noise;
        shape_start_noise(want.data(), static_cast<std::size_t>(plain[i].frames), scale, 2.0 * static_cast<double>(plain[i].frames) * 512 / 24000 / seconds);
        shaped = half[i].noise == want && half[i].noise != plain[i].noise;   // the pitch row's frames alone: voicing and padding as drawn
        ++targets;
    }
    expect(shaped && targets > 2, "each spoken target starts from its own shaped pitch row, and the flow from the noise as drawn (" +
                                      std::to_string(targets) + " targets)");

    // Further delivery controls (controls.delivery.layout): what every graph is given for a request, a voice's defaults, a
    // short target, a style trained without controls, a language outside a control's list and a bundle that declares none.
    const Json& further = fixture.get("delivery_controls");
    for (const std::string& name : strings(further.get("refused"))) {
        bool refused = false;
        try {
            open(name);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a bundle with the delivery layout of " + name + " is refused");
    }
    std::size_t number = 0;
    for (const Json& c : further.get("cases").elements()) {
        const std::string name = "delivery controls case " + std::to_string(number++) + " on '" + c.get("bundle").str() + "' " + c.get("records").dump().substr(0, 120);
        std::vector<FakeCall> log;
        std::vector<Json> spoken;
        std::string error;
        Json planned;
        try {
            auto engine = open(c.get("bundle").str(), &log);
            SynthesisOptions options;
            options.steps = 1;
            options.seed = 0;
            options.style = c.get("options").get("style").str();
            const Plan plan = plan_records(*engine, c.get("records"));
            planned = plan.to_json();
            log.clear();
            synthesize_plan_stream(*engine, plan, options, [&](const StreamEvent& event) {
                if (event.type == StreamEvent::kAudio) spoken.push_back(event.metadata);
                return true;
            });
        } catch (const std::invalid_argument& failure) {
            error = failure.what();
        }
        if (c.has("error") || !error.empty()) {
            expect(error == c.get("error").str(), name + ": error '" + error + "', expected '" + c.get("error").str() + "'");
            continue;
        }
        expect(same_json(planned, c.get("plan")), name + ": plan " + planned.dump().substr(0, 300));
        const auto& want = c.get("targets").elements();
        bool same = spoken.size() == want.size();
        for (std::size_t i = 0; same && i < want.size(); ++i) {
            same = spoken[i].get("chunk").get("text").str() == want[i].get("text").str() && strings(spoken[i].get("phones")) == strings(want[i].get("phones")) &&
                   spoken[i].get("delivery").dump() == want[i].get("delivery").dump() &&
                   spoken[i].get("delivery_set").boolean() == want[i].get("delivery_set").boolean();
            if (!same) expect(false, name + " target " + std::to_string(i) + ": delivery " + spoken[i].get("delivery").dump() +
                                         (spoken[i].get("delivery_set").boolean() ? " (set)" : " (not set)") + ", expected " + want[i].get("delivery").dump() +
                                         (want[i].get("delivery_set").boolean() ? " (set)" : " (not set)"));
        }
        expect(same, name + ": " + std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size()));
        std::vector<FakeCall> calls;
        for (const FakeCall& call : log) {
            if (call.with_delivery) calls.push_back(call);
        }
        const auto& given = c.get("calls").elements();
        bool slots = calls.size() == given.size();
        std::string detail = std::to_string(calls.size()) + " calls, expected " + std::to_string(given.size());
        for (std::size_t i = 0; slots && i < given.size(); ++i) {
            slots = calls[i].name == given[i].get("name").str();
            for (std::size_t slot = 0; slots && slot < 5; ++slot) {
                slots = calls[i].slots[slot] == static_cast<float>(given[i].get("values")[slot].num()) &&
                        calls[i].slots_set[slot] == given[i].get("present")[slot].boolean();
                if (!slots) {
                    detail = "call " + std::to_string(i) + " (" + calls[i].name + ") place " + std::to_string(slot) + ": " + std::to_string(calls[i].slots[slot]) +
                             (calls[i].slots_set[slot] ? " set" : " unset") + ", expected " + given[i].get("values")[slot].dump() +
                             (given[i].get("present")[slot].boolean() ? " set" : " unset");
                }
            }
        }
        expect(slots, name + ": the delivery input of each graph (" + detail + ")");
    }
    for (const auto& [bundle, want] : further.get("info").items()) {
        const Json info = open(bundle)->delivery_info();
        Json languages = info.has("languages") ? info.get("languages") : Json(Json::Object{});
        expect(info.get("ranges").dump() == want.get("ranges").dump() && info.get("defaults").get("scylla").dump() == want.get("defaults").dump() &&
                   languages.dump() == want.get("languages").dump(),
               "delivery info of '" + bundle + "': " + info.dump().substr(0, 400));
    }
    // The first target of a chain under a phone minimum: a short opening sentence does not end the search for a sentence end.
    number = 0;
    for (const Json& c : fixture.get("first_targets").elements()) {
        const std::string name = "first target case " + std::to_string(number++) + " on '" + c.get("bundle").str() + "'";
        auto engine = open(c.get("bundle").str());
        SynthesisOptions options;
        options.steps = 1;
        options.seed = 0;
        std::vector<Json> spoken;
        synthesize_plan_stream(*engine, plan_records(*engine, c.get("records")), options, [&](const StreamEvent& event) {
            if (event.type == StreamEvent::kAudio) spoken.push_back(event.metadata);
            return true;
        });
        const auto& want = c.get("targets").elements();
        bool same = spoken.size() == want.size();
        std::string got;
        for (const Json& target : spoken) got += (got.empty() ? "" : " | ") + target.get("chunk").get("text").str().substr(0, 40) + " (" + target.get("latent_frames").dump() + ")";
        for (std::size_t i = 0; same && i < want.size(); ++i) {
            same = spoken[i].get("chunk").get("text").str() == want[i].get("text").str() && strings(spoken[i].get("phones")) == strings(want[i].get("phones")) &&
                   ints(spoken[i].get("durations")) == ints(want[i].get("durations")) &&
                   spoken[i].get("latent_frames").integer(-1) == want[i].get("latent_frames").integer(-2);
        }
        expect(same, name + ": " + std::to_string(spoken.size()) + " targets, expected " + std::to_string(want.size()) + ": " + got);
    }
    timing_styles_checks(fixture);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <events|durations|context|delivery|sentences|segments|normalizer|unicode|targets|singing|records|v5|v5_2|v5_3> <fixtures dir>\n", argv[0]);
        return 2;
    }
    const std::string suite = argv[1], dir = argv[2];
    const std::map<std::string, std::pair<std::string, std::function<void(const Json&)>>> suites = {
        {"events", {"events.json", events_suite}},       {"durations", {"durations.json", durations_suite}},
        {"context", {"context.json", context_suite}},    {"delivery", {"delivery.json", delivery_suite}},
        {"sentences", {"text.json", sentences_suite}},   {"segments", {"text.json", segments_suite}},
        {"normalizer", {"normalizer.json", normalizer_suite}}, {"unicode", {"unicode.json", unicode_suite}},
        {"targets", {"targets.json", targets_suite}}, {"singing", {"singing.json", singing_suite}},
        {"records", {"records.json", records_suite}}, {"v5", {"v5.json", v5_suite}},
        {"v5_2", {"v5_2.json", v5_2_suite}}, {"v5_3", {"v5_3.json", v5_3_suite}}};
    auto it = suites.find(suite);
    if (it == suites.end()) {
        std::fprintf(stderr, "unknown suite %s\n", suite.c_str());
        return 2;
    }
    try {
        it->second.second(Json::parse_file(dir + "/" + it->second.first));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    std::printf("%s: %d checks, %d failures\n", suite.c_str(), g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
