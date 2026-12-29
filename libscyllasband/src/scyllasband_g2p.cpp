#include "scyllasband_g2p.h"

#include "scyllasband_events.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace scyllasband {
namespace {

using namespace unicode;
constexpr std::size_t kCacheSize = 256;
const std::string kWordBoundary = "<word_boundary>";
const std::string kSilence = "<sil>";

bool is_silence(const std::string& phone) { return phone == "<sil>" || phone == "sil" || phone == "sp" || phone == "<sp>"; }

#include "scyllasband_lexicon.inc"

// lexicon.split_phones: a phone string as vocabulary tokens, longest match first; empty when any part is outside the vocabulary.
std::vector<std::string> split_lexicon_phones(const std::string& phones, const std::map<std::string, int>& vocabulary) {
    std::size_t longest = 1;
    for (const auto& item : vocabulary) longest = std::max(longest, decode(item.first).size());
    Text text = decode(phones);
    std::vector<std::string> out;
    std::size_t position = 0;
    while (position < text.size()) {
        bool found = false;
        for (std::size_t length = std::min(longest, text.size() - position); length > 0; --length) {
            std::string token = encode(text.substr(position, length));
            if (vocabulary.count(token)) {
                out.push_back(token);
                position += length;
                found = true;
                break;
            }
        }
        if (!found) return {};
    }
    return out;
}

bool skip_output_symbol(const std::string& symbol) {
    if (symbol.empty() || symbol[0] == '<' || symbol == "_") return true;
    Text text = decode(symbol);
    if (strip(text).empty()) return true;
    return std::all_of(text.begin(), text.end(), [](char32_t cp) { return is_punct_or_space(cp); });
}

bool is_internal_word_boundary(const std::vector<std::string>& phones, std::size_t index) {
    if (phones[index] != kWordBoundary || (index > 0 && phones[index - 1] == kWordBoundary)) return false;
    auto acoustic = [](const std::string& p) { return p != kWordBoundary && !is_silence(p); };
    return std::any_of(phones.begin(), phones.begin() + static_cast<std::ptrdiff_t>(index), acoustic) &&
           std::any_of(phones.begin() + static_cast<std::ptrdiff_t>(index) + 1, phones.end(), acoustic);
}

// [^\W\d_]: a word character that is neither a decimal digit nor the underscore.
bool word_letter(char32_t cp) { return is_alnum(cp) && !is_decimal(cp); }

// The last match of [^\W\d_]+(?:['’\-][^\W\d_]+)* in text.lower()
Text terminal_word(const Text& text) {
    Text lowered = lower(text), last;
    std::size_t pos = 0;
    while (pos < lowered.size()) {
        if (!word_letter(lowered[pos])) {
            ++pos;
            continue;
        }
        std::size_t end = pos;
        while (end < lowered.size() && word_letter(lowered[end])) ++end;
        while (end + 1 < lowered.size() && (lowered[end] == '\'' || lowered[end] == 0x2019 || lowered[end] == '-') && word_letter(lowered[end + 1])) {
            ++end;
            while (end < lowered.size() && word_letter(lowered[end])) ++end;
        }
        last = lowered.substr(pos, end - pos);
        pos = end;
    }
    return last;
}

std::vector<std::string> phone_list(const Json& spec, const std::string& key) {
    const Json& value = spec.is_object() ? spec.get(key) : (key == "phones" ? spec : Json());
    std::vector<std::string> out;
    if (value.is_string()) {
        for (const Text& item : split_whitespace(decode(value.str()))) out.push_back(encode(item));
    } else if (value.is_array()) {
        for (const Json& item : value.elements()) {
            std::string text = item.is_string() ? item.str() : item.dump();
            if (!text.empty()) out.push_back(text);
        }
    }
    return out;
}

int replace_subsequence(std::vector<std::string>& phones, const std::vector<std::string>& source, const std::vector<std::string>& target) {
    std::vector<std::string> out;
    int count = 0;
    std::size_t index = 0;
    while (index < phones.size()) {
        if (index + source.size() <= phones.size() && std::equal(source.begin(), source.end(), phones.begin() + static_cast<std::ptrdiff_t>(index))) {
            out.insert(out.end(), target.begin(), target.end());
            index += source.size();
            ++count;
        } else {
            out.push_back(phones[index++]);
        }
    }
    phones = std::move(out);
    return count;
}

double prob_product(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    double total = 0.0;
    for (double value : values) total += std::log(std::max(value, 1e-12));
    return std::exp(total);
}

}  // namespace

G2P::G2P(const std::string& bundle_dir, const Json& manifest, const std::map<std::string, int>& phone_to_id, Infer infer)
    : phone_to_id_(phone_to_id), infer_(std::move(infer)) {
    const Json& assets = manifest.get("assets");
    const Json& controls = manifest.get("controls");
    auto asset = [&](const std::string& key) { return bundle_dir + "/" + assets.get(key).str(); };
    Json config = Json::parse_file(asset("g2p_config"));
    Json tokenizer = Json::parse_file(asset("g2p_tokenizer"));
    language_map_ = Json::parse_file(asset("g2p_language_map"));
    if (assets.has("g2p_normalization") && !assets.get("g2p_normalization").str().empty()) {
        std::string declared = Json::parse_file(asset("g2p_normalization")).get("contract_sha256").str();
        if (!declared.empty() && declared != kSpokenTextNormalizerSha256) {
            throw std::runtime_error("Bundle spoken-text normalizer contract does not match this runtime: bundle=" + declared +
                                     " runtime=" + kSpokenTextNormalizerSha256);
        }
    }
    if (assets.has("g2p_pronunciation_overrides")) {
        try {
            overrides_ = Json::parse_file(asset("g2p_pronunciation_overrides"));
        } catch (const std::exception&) {
            overrides_ = Json(Json::Object{});  // optional asset
        }
    }
    // The runtime lexicon (lexicon.py), then the bundle's word entries (g2p_phoneme_dict), which add or replace words.
    for (const LexiconInitialism& entry : kLexiconInitialisms) {
        std::vector<std::string> phones = split_lexicon_phones(entry.phones, phone_to_id_);
        if (!phones.empty()) lexicon_initialisms_[entry.language][entry.word] = phones;
        if (entry.capitals_only) lexicon_capitals_only_[entry.language].insert(entry.word);
    }
    auto add_word = [&](const std::string& language, const std::string& word, const std::string& phones) {
        std::string key = encode(lower(strip(decode(word))));
        if (key.empty()) return;
        std::vector<std::string> split = split_lexicon_phones(phones, phone_to_id_);
        if (!split.empty()) lexicon_words_[language][key] = split;
    };
    for (const LexiconEntry& entry : kLexiconWords) add_word(entry.language, entry.word, entry.phones);
    for (const LexiconContextWord& entry : kLexiconContextWords) {
        std::vector<std::string> phones = split_lexicon_phones(entry.phones, phone_to_id_);
        if (phones.empty()) continue;
        ContextWord rule{entry.word, std::move(phones), {}, {}, entry.phrase_end};
        for (const Text& word : split_whitespace(decode(entry.after))) rule.after.insert(encode(word));
        for (const Text& word : split_whitespace(decode(entry.before))) rule.before.insert(encode(word));
        context_words_[entry.language].push_back(std::move(rule));
    }
    // A v5 model was trained on its own phones for non-verbal sounds ("Uh-uh", "Hmm", "Psst"); earlier models were not.
    const std::string contract = controls.get("graph_input_contract").str();
    if (contract == "scyllasband_measured_controls_v5" || contract == "scyllasband_measured_controls_v5_1" ||
        contract == "scyllasband_measured_controls_v5_2" || contract == "scyllasband_measured_controls_v5_3") {
        const NonverbalPhoneTable& table = nonverbal_phone_table();
        for (const auto& [word, phones] : table.words) {
            std::vector<std::vector<std::string>> parts(1);
            std::set<std::string> unknown;
            for (const Text& symbol : split_whitespace(decode(phones))) {
                const std::string phone = encode(symbol);
                if (phone == "|") {
                    parts.emplace_back();
                    continue;
                }
                if (!phone_to_id_.count(phone)) unknown.insert(phone);
                parts.back().push_back(phone);
            }
            const bool empty_part = std::any_of(parts.begin(), parts.end(), [](const std::vector<std::string>& part) { return part.empty(); });
            if (!unknown.empty() || empty_part) {
                std::string list;
                for (const std::string& phone : unknown) list += (list.empty() ? "" : " ") + phone;
                throw std::invalid_argument("Non-verbal entry '" + word + "' needs phones outside this bundle's vocabulary: " + list);
            }
            nonverbal_[word] = std::move(parts);
        }
        for (const auto& [phrase, word] : table.phrases) {
            std::vector<Text> tokens = split_whitespace(lower(decode(phrase)));
            auto entry = nonverbal_.find(word);
            if (entry == nonverbal_.end() || entry->second.size() != tokens.size()) {
                throw std::invalid_argument("Non-verbal phrase '" + phrase + "' needs an entry '" + word + "' with one part per word");
            }
            nonverbal_phrases_.emplace_back(std::move(tokens), word);
        }
        std::stable_sort(nonverbal_phrases_.begin(), nonverbal_phrases_.end(),
                         [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        nonverbal_languages_.insert(table.locales.begin(), table.locales.end());
    }
    // Optional (controls.nonverbal_marks): the mark tokens this bundle's model was trained with in front of non-verbal words;
    // no marks where the bundle turns them off (enabled false, or a default other than "typed").
    const Json& marks = controls.get("nonverbal_marks");
    if (!marks.is_null()) {
        if (!marks.is_object() || !marks.get("words").is_array() || marks.get("words").size() == 0) {
            throw std::invalid_argument("Bundle controls.nonverbal_marks must give marker.token, long.token and words");
        }
        const std::string mark = marks.get("marker").get("token").str(), long_mark = marks.get("long").get("token").str();
        if (mark != kSpanMark || long_mark != kSpanLong || !phone_to_id_.count(mark) || !phone_to_id_.count(long_mark)) {
            throw std::invalid_argument("Bundle non-verbal marks '" + mark + "' and '" + long_mark + "' must be '" + kSpanMark + "' and '" + kSpanLong +
                                        "', both in its phone vocabulary");
        }
        std::set<std::string> words, long_words;
        for (const Json& word : marks.get("words").elements()) {
            const std::string letters = span_mark_word(decode(word.str()));
            if (!letters.empty()) words.insert(letters);
        }
        for (const Json& word : marks.get("long_words").elements()) {
            const std::string letters = span_mark_word(decode(word.str()));
            if (!words.count(letters)) throw std::invalid_argument("Bundle controls.nonverbal_marks.long_words must be among its words");
            long_words.insert(letters);
        }
        const bool off = (marks.has("enabled") && !marks.get("enabled").boolean(true)) || marks.get("default").str("typed") != "typed";
        if (!off) {
            span_mark_ = mark;
            span_long_ = long_mark;
            span_words_ = std::move(words);
            span_long_words_ = std::move(long_words);
            if (!marks.get("languages").is_null()) {
                span_all_languages_ = false;
                for (const Json& language : marks.get("languages").elements()) {
                    std::string normalized = encode(lower(strip(decode(language.str()))));
                    std::replace(normalized.begin(), normalized.end(), '-', '_');
                    span_languages_.insert(normalized);
                }
            }
        }
    }
    if (assets.has("g2p_phoneme_dict")) {
        try {
            Json words = Json::parse_file(asset("g2p_phoneme_dict"));
            if (words.is_object()) {
                for (const auto& [language, entries] : words.items()) {
                    if (!entries.is_object()) continue;
                    for (const auto& [word, phones] : entries.items()) {
                        if (phones.is_string()) add_word(language, word, phones.str());
                    }
                }
            }
        } catch (const std::exception&) {
            // optional asset
        }
    }
    const Json& boundaries = controls.get("word_boundaries");
    if (boundaries.has("g2p_output_symbol")) word_boundary_symbol_ = boundaries.get("g2p_output_symbol").str(" ");
    int64_t fixed = controls.get("fixed_shapes").get("g2p_text_tokens").integer(0);
    if (fixed <= 0) fixed = config.get("fixed_text_tokens").integer(0);
    text_tokens_ = fixed > 0 ? fixed : 512;
    char_repeats_ = std::max<int>(1, static_cast<int>(tokenizer.get("char_repeats").integer(1)));
    lowercase_ = tokenizer.get("lowercase").boolean(true);
    text_pad_ = tokenizer.get("text_pad_index").integer(0);
    phoneme_pad_ = tokenizer.get("phoneme_pad_index").integer(0);
    phoneme_end_ = tokenizer.get("phoneme_end_index").integer(0);
    int64_t configured = config.get("chunk_max_chars").integer(config.get("phrase_chunk_max_chars").integer(0));
    if (configured <= 0) configured = 140;
    chunk_max_chars_ = static_cast<std::size_t>(std::min<int64_t>(configured, std::max<int64_t>(1, (text_tokens_ - 2) / char_repeats_)));
    for (const auto& [symbol, id] : tokenizer.get("text_symbols").items()) text_symbols_[symbol] = id.integer();
    for (const auto& [id, symbol] : tokenizer.get("phoneme_symbols").items()) phoneme_symbols_[std::stoll(id)] = symbol.str();
}

std::string G2P::model_language(const std::string& language) const {
    std::string normalized = encode(lower(strip(decode(language))));
    std::replace(normalized.begin(), normalized.end(), '-', '_');
    const Json& mapped = language_map_.get(normalized);
    return mapped.is_string() ? mapped.str() : normalized;
}

Phonemized G2P::phonemize(const std::string& text, const std::string& language, bool nonverbal) {
    std::string model = model_language(language);
    std::string key = model + '\x1f' + (nonverbal ? "" : "\x1e") + text;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if (it->first == key) {
            cache_.splice(cache_.begin(), cache_, it);
            return cache_.front().second;
        }
    }
    Phonemized result = run(decode(text), model, nonverbal);
    cache_.emplace_front(key, result);
    if (cache_.size() > kCacheSize) cache_.pop_back();
    return result;
}

Phonemized G2P::run(const Text& text, const std::string& language, bool nonverbal) {
    Phonemized out;
    std::vector<std::string>& phones = out.phones;
    phones.push_back(kSilence);
    std::vector<double> confidences;
    auto segments = marked_segments(text, chunk_max_chars_);
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const auto& [segment, tokens, tight] = segments[index];
        Prediction prediction = predict_segment(segment, language, nonverbal);
        confidences.push_back(prediction.confidence);
        for (const Json& item : prediction.overrides.elements()) out.pronunciation_overrides.push(item);
        for (const Json& item : prediction.repairs.elements()) out.terminal_tail_repairs.push(item);
        bool word_open = false;
        for (std::size_t position = 0; position < prediction.phones.size(); ++position) {
            const std::string& phone = prediction.phones[position];
            if (phone == kWordBoundary) {
                if (is_internal_word_boundary(prediction.phones, position)) word_open = false;
                continue;
            }
            if (is_silence(phone)) continue;
            if (!word_open) {
                if (!out.word_starts.empty() || phones.size() > 1) {
                    if (phones.back() != kSilence) {
                        out.word_boundary_candidates.push_back(static_cast<int>(phones.size()));
                        phones.push_back(kSilence);
                    }
                    out.word_starts.push_back(static_cast<int>(phones.size()));
                }
                word_open = true;
            }
            phones.push_back(phone);
        }
        if (phones.size() > 1) {
            for (const std::string& token : tokens) {
                if (!phone_to_id_.count(token)) continue;
                Json event{Json::Object{}};
                event.set("segment_index", Json(index));
                event.set("phone_index", Json(phones.size()));
                event.set("phone", Json(token));
                out.punctuation.push(std::move(event));
                phones.push_back(token);
                phones.push_back(kSilence);
                if (tight && token == "<pause_dash>") out.min_pause_phones.push_back(static_cast<int>(phones.size()) - 1);
            }
        }
        out.segments.push_back(encode(segment));
    }
    if (phones.back() != kSilence) phones.push_back(kSilence);
    if (phones.size() <= 2 && std::all_of(phones.begin(), phones.end(), is_silence)) {
        throw std::invalid_argument("G2P produced no usable Scylla's Band phone symbols");
    }
    std::set<std::string> unknown;
    for (const std::string& phone : phones) {
        if (!phone_to_id_.count(phone)) unknown.insert(phone);
    }
    if (!unknown.empty()) {
        std::string list;
        for (const std::string& phone : unknown) list += (list.empty() ? "" : ", ") + phone;
        throw std::invalid_argument("G2P produced symbols outside the phone vocabulary: " + list);
    }
    out.confidence = confidences.empty() ? 0.0 : *std::min_element(confidences.begin(), confidences.end());
    return out;
}

G2P::Prediction G2P::predict_segment(const Text& text, const std::string& language, bool nonverbal) {
    const std::string key = language + '\x1f' + (nonverbal ? "" : "\x1e") + encode(text);
    for (auto it = segment_cache_.begin(); it != segment_cache_.end(); ++it) {
        if (it->first == key) {
            segment_cache_.splice(segment_cache_.begin(), segment_cache_, it);
            return segment_cache_.front().second;
        }
    }
    Prediction prediction = predict_repaired(text, language);
    apply_lexicon(prediction, text, language, nonverbal);
    segment_cache_.emplace_front(key, prediction);
    if (segment_cache_.size() > kCacheSize) segment_cache_.pop_back();
    return prediction;
}

G2P::Prediction G2P::predict_repaired(const Text& text, const std::string& language) {
    Prediction prediction = predict_raw(text, language);
    apply_overrides(prediction, text, language);
    // Trim a short CTC tail hallucination after a correctly decoded final word.
    Text word = terminal_word(text);
    if (word.empty()) return prediction;
    std::string key = language + '\x1f' + encode(word);
    std::vector<std::string> isolated;
    bool cached = false;
    for (const auto& entry : word_cache_) {
        if (entry.first == key) {
            isolated = entry.second;
            cached = true;
            break;
        }
    }
    if (!cached) {
        Prediction alone = predict_raw(word, language);
        apply_overrides(alone, word, language);
        isolated = alone.phones;
        word_cache_.emplace_front(key, isolated);
        if (word_cache_.size() > kCacheSize) word_cache_.pop_back();
    }
    std::vector<std::string>& phrase = prediction.phones;
    if (phrase.empty() || isolated.empty()) return prediction;
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(isolated.size()), size = static_cast<std::ptrdiff_t>(phrase.size());
    for (std::ptrdiff_t start = size - count; start >= std::max<std::ptrdiff_t>(0, size - count - 2); --start) {
        if (start < 0 || !std::equal(isolated.begin(), isolated.end(), phrase.begin() + start)) continue;
        std::size_t removed = static_cast<std::size_t>(size - (start + count));
        if (removed > 0 && removed <= 2) {
            std::vector<std::string> tail(phrase.begin() + start + count, phrase.end());
            phrase.resize(static_cast<std::size_t>(start + count));
            Json repair{Json::Object{}};
            repair.set("word", Json(encode(word)));
            repair.set("phones", Json::array_of(isolated));
            repair.set("removed", Json::array_of(tail));
            prediction.repairs.push(std::move(repair));
            break;
        }
    }
    return prediction;
}

G2P::Prediction G2P::predict_raw(const Text& text, const std::string& language) {
    std::vector<int64_t> ids = encode_text(text, language);
    int64_t symbols = 0;
    std::vector<float> logits = infer_(ids, symbols);
    if (symbols <= 0 || logits.size() % static_cast<std::size_t>(symbols) != 0) throw std::runtime_error("G2P graph returned malformed logits");
    const std::size_t classes = static_cast<std::size_t>(symbols), frames = logits.size() / classes;
    Prediction out;
    std::vector<double> emitted;
    int64_t previous = -1;
    for (std::size_t frame = 0; frame < frames; ++frame) {
        const float* row = logits.data() + frame * classes;
        std::size_t best = 0;
        for (std::size_t k = 1; k < classes; ++k) {
            if (row[k] > row[best]) best = k;
        }
        const int64_t token = static_cast<int64_t>(best);
        if (token == previous) continue;
        previous = token;
        if (token == phoneme_pad_) continue;
        if (token == phoneme_end_) break;
        auto it = phoneme_symbols_.find(token);
        if (it == phoneme_symbols_.end()) continue;
        double total = 0.0;
        for (std::size_t k = 0; k < classes; ++k) total += std::exp(static_cast<double>(row[k]) - row[best]);
        double probability = 1.0 / total;
        if (it->second == word_boundary_symbol_) {
            out.phones.push_back(kWordBoundary);
            emitted.push_back(probability);
            continue;
        }
        if (skip_output_symbol(it->second)) continue;
        out.phones.push_back(it->second);
        emitted.push_back(probability);
    }
    out.confidence = prob_product(emitted);
    return out;
}

void G2P::apply_overrides(Prediction& prediction, const Text& text, const std::string& language) const {
    const Json& languages = overrides_.has("languages") ? overrides_.get("languages") : overrides_;
    const Json& raw = languages.get(language);
    if (!raw.is_object() || raw.size() == 0) return;
    std::map<std::string, Json> table;  // sorted like sorted(overrides.items())
    for (const auto& [word, spec] : raw.items()) {
        std::string key = encode(lower(strip(decode(word))));
        if (!key.empty()) table[key] = spec;
    }
    std::set<std::string> words;  // [A-Za-z]+(?:'[A-Za-z]+)?, lowercased
    for (std::size_t pos = 0; pos < text.size();) {
        if (!is_ascii_letter(text[pos])) {
            ++pos;
            continue;
        }
        std::size_t end = pos;
        while (end < text.size() && is_ascii_letter(text[end])) ++end;
        if (end + 1 < text.size() && text[end] == '\'' && is_ascii_letter(text[end + 1])) {
            ++end;
            while (end < text.size() && is_ascii_letter(text[end])) ++end;
        }
        words.insert(encode(lower(text.substr(pos, end - pos))));
        pos = end;
    }
    if (table.empty() || words.empty()) return;
    for (const auto& [word, spec] : table) {
        if (!words.count(word)) continue;
        std::vector<std::string> target = phone_list(spec, "phones"), source = phone_list(spec, "replace");
        if (target.empty() || source.empty()) continue;
        int count = replace_subsequence(prediction.phones, source, target);
        if (!count) continue;
        Json applied{Json::Object{}};
        applied.set("word", Json(word));
        applied.set("replace", Json::array_of(source));
        applied.set("phones", Json::array_of(target));
        applied.set("count", Json(count));
        prediction.overrides.push(std::move(applied));
    }
}

std::vector<std::string> G2P::lexicon_entry(const Text& token, const std::string& language, bool mixed_case) const {
    auto words = lexicon_words_.find(language);
    if (words != lexicon_words_.end()) {
        const Text lowered = lower(token);
        // The token as written, then without the quotes and brackets around it: an entry may itself begin or end with an
        // apostrophe ("'ll", "th'"), so a closing apostrophe is taken off last (lexicon.OPENING_MARKS, CLOSING_MARKS).
        auto opening = [](char32_t c) { return c == '"' || c == '\'' || c == '(' || c == '[' || c == '{'; };
        auto closing = [](char32_t c) { return c == '"' || c == ')' || c == ']' || c == '}'; };
        std::size_t first = 0, last = lowered.size(), bare = 0;
        while (first < last && opening(lowered[first])) ++first;
        while (last > first && closing(lowered[last - 1])) --last;
        bare = last;
        while (bare > first && (closing(lowered[bare - 1]) || lowered[bare - 1] == '\'')) --bare;
        for (const Text& word : {lowered, lowered.substr(first), lowered.substr(first, last - first), lowered.substr(first, bare - first)}) {
            auto it = words->second.find(encode(word));
            if (it != words->second.end()) return it->second;
        }
        // A possessive "'s" on a word entry ("Garcia's"): lexicon.possessive_phones.
        for (const Text& suffix : {Text(U"'s"), Text(U"\u2019s")}) {
            if (lowered.size() <= suffix.size() || lowered.compare(lowered.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
            auto base = words->second.find(encode(lowered.substr(0, lowered.size() - suffix.size())));
            if (base == words->second.end()) continue;
            std::vector<std::string> phones = base->second;
            std::string last;
            for (auto p = phones.rbegin(); p != phones.rend(); ++p) {
                if (*p != "ˈ" && *p != "ˌ" && *p != "ː") { last = *p; break; }
            }
            if (last == "s" || last == "z" || last == "ʃ" || last == "ʒ") { phones.push_back("ɪ"); phones.push_back("z"); }
            else if (last == "p" || last == "t" || last == "k" || last == "f" || last == "θ") phones.push_back("s");
            else phones.push_back("z");
            return phones;
        }
    }
    auto table = lexicon_initialisms_.find(language);
    if (table == lexicon_initialisms_.end()) return {};
    auto capitals_only = lexicon_capitals_only_.find(language);
    // Lexicon._initialism: a listed initialism that is never a word, in capitals or in lower case, also in text written all
    // in capitals; in capitals inside mixed-case text, one that is also a word ("US") or any other word in capitals with no
    // vowel letter, read letter by letter.
    auto initialism = [&](const Text& word) -> std::vector<std::string> {
        const Text capitals = upper(word);
        const std::string key = encode(capitals);
        auto listed = table->second.find(key);
        bool also_word = capitals_only != lexicon_capitals_only_.end() && capitals_only->second.count(key);
        if (listed != table->second.end() && !also_word && (word == capitals || word == lower(word))) return listed->second;
        if (!mixed_case || word != capitals) return {};
        listed = table->second.find(encode(word));
        if (listed != table->second.end()) return listed->second;
        if (word.size() < 2 || word.size() > kLexiconSpelledMaxLetters) return {};
        std::string phones;
        for (std::size_t i = 0; i < word.size(); ++i) {
            if (word[i] < 'A' || word[i] > 'Z' || std::string_view(kLexiconVowelLetters).find(static_cast<char>(word[i])) != std::string_view::npos) return {};
            std::string letter;
            for (const LexiconLetter& entry : kLexiconLetters) {
                if (language == entry.language && word[i] == static_cast<char32_t>(entry.letter)) letter = entry.phones;
            }
            if (letter.empty()) return {};
            std::size_t stress = letter.find("{s}");  // lexicon.initialism_phones: primary stress on the last letter
            if (stress != std::string::npos) letter.replace(stress, 3, i + 1 < word.size() ? "ˌ" : "ˈ");
            phones += letter;
        }
        return split_lexicon_phones(phones, phone_to_id_);
    };
    std::vector<std::string> exact = initialism(token);
    if (!exact.empty()) return exact;
    for (const char* suffix_utf8 : kLexiconPluralSuffixes) {  // a plural or possessive initialism: "GPUs", "CPU's"
        Text suffix = decode(suffix_utf8);
        if (token.size() < suffix.size() || token.compare(token.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
        std::vector<std::string> phones = initialism(token.substr(0, token.size() - suffix.size()));
        if (phones.empty()) continue;
        phones.push_back(kLexiconPluralPhone);
        return phones;
    }
    return {};
}

// g2p.py _apply_lexicon: replace the phones of lexicon words. When the prediction has one word group per word, each entry
// replaces its own group; otherwise (the G2P joins some function words) the text between lexicon words is predicted on its
// own and joined with the entries.
std::map<std::size_t, std::vector<std::string>> G2P::nonverbal_hits(const std::vector<Text>& tokens, const std::string& language) const {
    std::map<std::size_t, std::vector<std::string>> found;
    if (nonverbal_.empty() || !nonverbal_languages_.count(language)) return found;
    // lexicon._split_token: a token as (leading marks, word, trailing marks); quotes and brackets around a word are not part of it.
    struct Split {
        Text word;
        bool leading, trailing;
    };
    std::vector<Split> split;
    for (const Text& token : tokens) {
        std::size_t start = 0, end = token.size();
        while (start < end && !is_alnum(token[start])) ++start;
        while (end > start && !is_alnum(token[end - 1])) --end;
        split.push_back(Split{token.substr(start, end - start), start > 0, end < token.size()});
    }
    for (const auto& [phrase, word] : nonverbal_phrases_) {
        const std::size_t size = phrase.size();
        for (std::size_t start = 0; start + size <= tokens.size(); ++start) {
            bool matches = true;
            for (std::size_t k = 0; k < size && matches; ++k) {
                matches = !found.count(start + k) && lower(split[start + k].word) == phrase[k] && !(k + 1 < size && split[start + k].trailing) &&
                          !(k > 0 && split[start + k].leading);
            }
            if (!matches) continue;
            const std::vector<std::vector<std::string>>& parts = nonverbal_.at(word);
            for (std::size_t k = 0; k < size; ++k) found[start + k] = parts[k];
        }
    }
    for (std::size_t index = 0; index < split.size(); ++index) {
        const Text& core = split[index].word;
        if (found.count(index) || core.empty() || !std::all_of(core.begin(), core.end(), is_alpha)) continue;
        auto entry = nonverbal_.find(encode(lower(core)));
        if (entry == nonverbal_.end()) continue;
        std::vector<std::string> joined;
        for (const std::vector<std::string>& part : entry->second) joined.insert(joined.end(), part.begin(), part.end());
        found[index] = std::move(joined);
    }
    return found;
}

std::map<std::size_t, std::vector<std::string>> G2P::context_hits(const std::vector<Text>& tokens, const std::string& language) const {
    std::map<std::size_t, std::vector<std::string>> found;
    auto rules = context_words_.find(language);
    if (rules == context_words_.end()) return found;
    std::vector<std::string> words;  // lexicon._split_token: the word without the marks around it, in lower case
    for (const Text& token : tokens) {
        std::size_t start = 0, end = token.size();
        while (start < end && !is_alnum(token[start])) ++start;
        while (end > start && !is_alnum(token[end - 1])) --end;
        words.push_back(encode(lower(token.substr(start, end - start))));
    }
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::string previous = i > 0 ? words[i - 1] : std::string();
        const std::string following = i + 1 < words.size() ? words[i + 1] : std::string();
        for (const ContextWord& rule : rules->second) {
            if (words[i] == rule.word && (rule.after.empty() || rule.after.count(previous)) &&
                (rule.before.empty() || rule.before.count(following)) && (!rule.phrase_end || i + 1 == words.size())) {
                found[i] = rule.phones;
                break;
            }
        }
    }
    return found;
}

std::string span_mark_word(const Text& token) {
    std::string out;
    for (char32_t c : token) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c >= 'a' && c <= 'z') out.push_back(static_cast<char>(c));
    }
    return out;
}

std::map<std::size_t, std::vector<std::string>> G2P::span_mark_hits(const std::vector<Text>& tokens, const std::string& language) const {
    std::map<std::size_t, std::vector<std::string>> found;
    // "en" covers "en_us" and "en_gb" (g2p.py span_mark_language)
    if (span_words_.empty() || (!span_all_languages_ && !span_languages_.count(language) && !span_languages_.count(language.substr(0, language.find('_'))))) {
        return found;
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string word = span_mark_word(tokens[i]);
        if (!span_words_.count(word)) continue;
        found[i] = span_long_words_.count(word) ? std::vector<std::string>{span_mark_, span_long_} : std::vector<std::string>{span_mark_};
    }
    return found;
}

void G2P::apply_lexicon(Prediction& prediction, const Text& text, const std::string& language, bool nonverbal) {
    std::vector<Text> tokens = split_whitespace(text);
    bool mixed_case = std::any_of(text.begin(), text.end(), [](char32_t c) { return c >= 'a' && c <= 'z'; });  // lexicon.has_lowercase
    std::map<std::size_t, std::vector<std::string>> hits = nonverbal ? nonverbal_hits(tokens, language) : std::map<std::size_t, std::vector<std::string>>{};
    const std::map<std::size_t, std::vector<std::string>> context = context_hits(tokens, language);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (hits.count(i)) continue;
        std::vector<std::string> entry = lexicon_entry(tokens[i], language, mixed_case);
        if (!entry.empty()) {
            hits[i] = std::move(entry);
        } else if (auto rule = context.find(i); rule != context.end()) {
            hits[i] = rule->second;
        }
    }
    // g2p.py _apply_marked: a word of controls.nonverbal_marks gets its marks in front of its phones, whether or not the
    // lexicon reads it; a marked word is always one word group.
    const std::map<std::size_t, std::vector<std::string>> marks =
        nonverbal ? span_mark_hits(tokens, language) : std::map<std::size_t, std::vector<std::string>>{};
    if (hits.empty() && marks.empty()) return;
    std::set<std::size_t> touched;
    for (const auto& item : hits) touched.insert(item.first);
    for (const auto& item : marks) touched.insert(item.first);
    std::vector<std::size_t> words;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (has_alnum(tokens[i])) words.push_back(i);
    }
    std::vector<std::pair<std::size_t, std::size_t>> spans;  // lexicon.word_spans
    std::ptrdiff_t start = -1, end = -1;
    const std::vector<std::string>& phones = prediction.phones;
    for (std::size_t i = 0; i <= phones.size(); ++i) {
        if (i == phones.size() || phones[i] == kWordBoundary) {
            if (start >= 0) spans.emplace_back(static_cast<std::size_t>(start), static_cast<std::size_t>(end));
            start = end = -1;
        } else if (!is_silence(phones[i])) {
            if (start < 0) start = static_cast<std::ptrdiff_t>(i);
            end = static_cast<std::ptrdiff_t>(i) + 1;
        }
    }
    if (spans.size() == words.size()) {
        std::map<std::size_t, std::size_t> group;
        for (std::size_t k = 0; k < words.size(); ++k) group[words[k]] = k;
        for (auto it = touched.rbegin(); it != touched.rend(); ++it) {
            auto [s, e] = spans[group.at(*it)];
            if (auto hit = hits.find(*it); hit != hits.end()) {
                prediction.phones.erase(prediction.phones.begin() + static_cast<std::ptrdiff_t>(s),
                                        prediction.phones.begin() + static_cast<std::ptrdiff_t>(e));
                prediction.phones.insert(prediction.phones.begin() + static_cast<std::ptrdiff_t>(s), hit->second.begin(), hit->second.end());
            }
            if (auto mark = marks.find(*it); mark != marks.end()) {
                prediction.phones.insert(prediction.phones.begin() + static_cast<std::ptrdiff_t>(s), mark->second.begin(), mark->second.end());
            }
        }
        return;
    }
    std::vector<std::string> joined;
    std::vector<double> confidences;
    std::vector<Text> piece;
    auto flush = [&]() {
        if (piece.empty()) return;
        Text part_text;
        for (std::size_t k = 0; k < piece.size(); ++k) {
            if (k) part_text += U" ";
            part_text += piece[k];
        }
        piece.clear();
        if (!marks.empty()) {  // beside a marked word: words the G2P has no symbols for give no phones, as in the segment
            const Text work = lowercase_ ? lower(part_text) : part_text;
            std::string key;
            const bool encodable = std::any_of(work.begin(), work.end(), [&](char32_t cp) {
                key.clear();
                append_utf8(key, cp);
                return text_symbols_.count(key) > 0;
            });
            if (!encodable) return;
        }
        Prediction part = predict_segment(part_text, language, nonverbal);
        joined.insert(joined.end(), part.phones.begin(), part.phones.end());
        confidences.push_back(part.confidence);
    };
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        auto hit = hits.find(i);
        auto mark = marks.find(i);
        if (hit == hits.end() && mark == marks.end()) {
            piece.push_back(tokens[i]);
            continue;
        }
        flush();
        joined.push_back(kWordBoundary);
        if (mark != marks.end()) joined.insert(joined.end(), mark->second.begin(), mark->second.end());
        if (hit != hits.end()) {
            joined.insert(joined.end(), hit->second.begin(), hit->second.end());
        } else {  // a marked word the lexicon does not read: predicted on its own, one word group
            Prediction alone = predict_raw(tokens[i], language);
            apply_overrides(alone, tokens[i], language);
            for (const std::string& phone : alone.phones) {
                if (phone != kWordBoundary && !is_silence(phone)) joined.push_back(phone);
            }
            confidences.push_back(alone.confidence);
        }
        joined.push_back(kWordBoundary);
    }
    flush();
    prediction.phones = std::move(joined);
    prediction.confidence = confidences.empty() ? 1.0 : *std::min_element(confidences.begin(), confidences.end());
}

std::vector<int64_t> G2P::encode_text(const Text& text, const std::string& language) const {
    auto language_token = text_symbols_.find("<" + language + ">");
    if (language_token == text_symbols_.end()) throw std::invalid_argument("G2P language '" + language + "' is not supported by this bundle");
    Text work = lowercase_ ? lower(text) : text;
    std::vector<int64_t> sequence{language_token->second};
    int emitted = 0;
    std::string key;
    for (char32_t cp : work) {
        key.clear();
        append_utf8(key, cp);
        auto it = text_symbols_.find(key);
        if (it == text_symbols_.end()) continue;
        sequence.insert(sequence.end(), static_cast<std::size_t>(char_repeats_), it->second);
        ++emitted;
    }
    auto end = text_symbols_.find("<end>");
    sequence.push_back(end == text_symbols_.end() ? text_pad_ : end->second);
    if (emitted <= 0) throw std::invalid_argument("G2P text has no characters supported by this bundle");
    if (static_cast<int64_t>(sequence.size()) > text_tokens_) {
        throw std::invalid_argument("G2P input encodes to " + std::to_string(sequence.size()) + " tokens, but this bundle supports at most " +
                                    std::to_string(text_tokens_) + ". Split the text into shorter chunks.");
    }
    sequence.resize(static_cast<std::size_t>(text_tokens_), text_pad_);
    return sequence;
}

}  // namespace scyllasband
