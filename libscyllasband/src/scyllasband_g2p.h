// Text -> Scylla's Band phones in the layout the acoustic model expects (see g2p.py):
// a leading <sil>; a word-boundary <sil> between the words of a phrase; a <sil> after every punctuation
// token; a trailing <sil>. `word_starts` lists the first phone of every word after the first.
#pragma once

#include "scyllasband_json.h"
#include "scyllasband_text.h"

#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace scyllasband {

struct Phonemized {
    std::vector<std::string> phones;
    std::vector<int> word_starts;
    std::vector<int> word_boundary_candidates;
    std::vector<int> min_pause_phones;  // silences after a dash typed with no spaces around it
    Json punctuation{Json::Array{}};
    std::vector<std::string> segments;
    double confidence = 0.0;
    Json pronunciation_overrides{Json::Array{}};
    Json terminal_tail_repairs{Json::Array{}};
};

// The ASCII letters of a whitespace token, lower case: what a word of controls.nonverbal_marks is compared on (g2p.py).
std::string span_mark_word(const Text& token);

class G2P {
public:
    int64_t text_pad() const { return text_pad_; }
    // Runs the G2P graph on padded text ids [1, tokens]; returns logits [1, frames, symbols] and sets `symbols`.
    using Infer = std::function<std::vector<float>(const std::vector<int64_t>& ids, int64_t& symbols)>;

    G2P(const std::string& bundle_dir, const Json& manifest, const std::map<std::string, int>& phone_to_id, Infer infer);

    std::string model_language(const std::string& language) const;
    // `nonverbal`: false reads the text without the v5 non-verbal table (sung lyrics were labelled without it).
    Phonemized phonemize(const std::string& text, const std::string& language, bool nonverbal = true);

private:
    struct Prediction {
        std::vector<std::string> phones;
        double confidence = 0.0;
        Json overrides{Json::Array{}};
        Json repairs{Json::Array{}};
    };

    Phonemized run(const Text& text, const std::string& language, bool nonverbal);
    Prediction predict_segment(const Text& text, const std::string& language, bool nonverbal);
    Prediction predict_repaired(const Text& text, const std::string& language);
    Prediction predict_raw(const Text& text, const std::string& language);
    void apply_overrides(Prediction& prediction, const Text& text, const std::string& language) const;
    // The runtime lexicon (lexicon.py): an entry's phones, or empty. `mixed_case` is false inside text written all in capitals.
    std::vector<std::string> lexicon_entry(const Text& token, const std::string& language, bool mixed_case) const;
    // Lexicon.nonverbal_hits: {token index: phones} for the whitespace tokens that are a listed non-verbal word standing
    // alone, or part of a listed phrase (longest first; each word takes the entry's next part). Empty without the table (a
    // bundle before v5) or outside its dialects.
    std::map<std::size_t, std::vector<std::string>> nonverbal_hits(const std::vector<Text>& tokens, const std::string& language) const;
    // Lexicon.context_hits: {token index: phones} for the whitespace tokens of one phrase that a context entry reads (French
    // numbers: "vingt" in "vingt deux", a final "huit").
    std::map<std::size_t, std::vector<std::string>> context_hits(const std::vector<Text>& tokens, const std::string& language) const;
    // g2p.py _span_mark_hits: {token index: mark tokens} for the whitespace tokens that are a word of controls.nonverbal_marks.
    std::map<std::size_t, std::vector<std::string>> span_mark_hits(const std::vector<Text>& tokens, const std::string& language) const;
    void apply_lexicon(Prediction& prediction, const Text& text, const std::string& language, bool nonverbal);
    std::vector<int64_t> encode_text(const Text& text, const std::string& language) const;

    std::map<std::string, int> phone_to_id_;
    Infer infer_;
    Json language_map_;
    Json overrides_;
    std::map<std::string, std::map<std::string, std::vector<std::string>>> lexicon_words_, lexicon_initialisms_;
    std::map<std::string, std::set<std::string>> lexicon_capitals_only_;
    // Words read by context (lexicon.CONTEXT_WORDS), in order per G2P language; the first entry that applies wins.
    struct ContextWord {
        std::string word;
        std::vector<std::string> phones;
        std::set<std::string> after, before;
        bool phrase_end = false;
    };
    std::map<std::string, std::vector<ContextWord>> context_words_;
    // The v5 non-verbal table: word -> its parts, each a list of phones; the word sequences that spell such a sound, longest
    // first; the G2P languages it covers.
    std::map<std::string, std::vector<std::vector<std::string>>> nonverbal_;
    std::vector<std::pair<std::vector<Text>, std::string>> nonverbal_phrases_;
    std::set<std::string> nonverbal_languages_;
    // controls.nonverbal_marks (optional): the mark tokens, the words that take them (ASCII letters, lower case), the long
    // spellings among them, and the G2P languages the marks apply to (all when the bundle lists none).
    std::string span_mark_, span_long_;
    std::set<std::string> span_words_, span_long_words_, span_languages_;
    bool span_all_languages_ = true;
    std::map<std::string, int64_t> text_symbols_;
    std::map<int64_t, std::string> phoneme_symbols_;
    std::string word_boundary_symbol_ = " ";
    int64_t text_tokens_ = 512;
    std::size_t chunk_max_chars_ = 140;
    int char_repeats_ = 1;
    bool lowercase_ = true;
    int64_t text_pad_ = 0, phoneme_pad_ = 0, phoneme_end_ = 0;

    std::mutex mutex_;
    std::list<std::pair<std::string, Phonemized>> cache_;  // most recent first
    std::list<std::pair<std::string, std::vector<std::string>>> word_cache_;
    // Segments are predicted independently, so a text that joins already spoken sentences reuses their predictions.
    std::list<std::pair<std::string, Prediction>> segment_cache_;
};

}  // namespace scyllasband
