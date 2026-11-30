// Song planning (see singing.py): a score into the phrases the model renders, for one bundle and voice.
//
// The planner sees the bundle only through SongFrontend (its G2P, rates, limits and singing controls), never the engine,
// so it is tested with a fake frontend. For each phrase (split_phrases) it gives the phones (the bundle's G2P, one group
// per score word), integer frames per phone from the words' time spans (phone_durations: consonants share 1 - vowel_share
// of a word's frames, vowels the rest; rests and the lead-in/release become <sil> frames) and the melody input in the
// flow's layout (frame_melody: per frame (midi - midi_center) / midi_scale, the phase inside the note and 1 where a note
// sounds; zeros on rests). resolve_sing_request is the one place a request is checked (voice, language, style, decoder,
// steps, sampler, guidance); song_fit reports how a song sits in a voice's range without any graph.
//
// On a v5 bundle the lyrics are read and timed the way its sung training rows were (line_phones, word_layout,
// score_durations): the whole phrase through the G2P without the non-verbal table, cut back into the score's words, each
// word starting no earlier than the one before it ended, with the English pronoun "I" stressed.
#pragma once

#include "scyllasband_errors.h"
#include "scyllasband_events.h"
#include "scyllasband_g2p.h"
#include "scyllasband_json.h"
#include "scyllasband_score.h"
#include "scyllasband_singing_controls.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace scyllasband {

// What the planner needs from a bundle.
class SongFrontend {
public:
    virtual ~SongFrontend() = default;
    // The lyrics' phones: read without the v5 non-verbal table (sung rows were labelled without it).
    virtual Phonemized phonemize(const std::string& text, const std::string& language) = 0;
    // The language to sing `voice` in (empty `language`: the voice's default); throws for an unknown voice or language.
    virtual std::string resolve_language(const std::string& voice, const std::string& language) const = 0;
    virtual const SingingControls& singing() const = 0;
    virtual int sample_rate() const = 0;
    virtual int latent_hop() const = 0;
    // The longest phrase, in latent frames, that the bundle can both render and decode with every decoder it has here, so a
    // plan does not depend on the decoder chosen.
    virtual int64_t max_phrase_frames() const = 0;
    virtual bool has_decoder(const std::string& decoder) const = 0;
    virtual std::vector<std::string> available_decoders() const = 0;  // sorted
    // Whether `phone` is in the bundle's phone vocabulary.
    virtual bool knows_phone(const std::string& phone) const { (void)phone; return false; }
    // The decoder a preferred singing decoder the bundle lacks gives way to: the bundle's speech decoder.
    virtual std::string default_decoder() const { return "vocos"; }
};

// The delivery modes the bundle sings in (controls.delivery_modes.singing.modes; every non-spoken mode with an id when it
// lists none), and the score styles it accepts, in the order styles are listed.
std::vector<std::string> singing_modes(const SingingControls& controls);
std::vector<std::string> singing_styles(const SingingControls& controls);
// {score style: delivery mode} of the bundle. A v4 bundle sings its sung / ballad modes under the styles of style_modes()
// (pop before sung before ballad). A v5 bundle's styles are its own style rows, each its own mode, in the order of its
// table, plus its aliases.
StyleTable style_table(const SingingControls& controls);
// The score in `text` as the bundle reads it: a v5 bundle's own styles and the note "x"; the v4 styles otherwise.
Score parse_bundle_score(const std::string& text, const SingingControls& controls);
// Octaves (as semitones) that move the score into the voice's sung range (register_shift), then up by further octaves while
// its lowest note is under the bundle's register_floor.
int bundle_register_shift(const SingingControls& controls, const Score& score, const std::string& voice);

// Phones in the training layout (<sil>, word, <sil>, word, ..., <sil>) and each later word's first phone.
std::pair<std::vector<std::string>, std::vector<int>> word_phones(const std::vector<std::string>& words, SongFrontend& frontend,
                                                                  const std::string& language);
// Phones per score word as a v5 model's sung rows have them: the whole phrase is phonemized as one text (so "a" is the weak
// vowel, "to" is reduced and a linking r is kept), never one word at a time. Where the G2P returns one group per word, those
// are the words' phones. Where it joins or splits words ("on the" as one group), the phrase's phones are cut into the words
// by the cut with the least summed edit distance between each piece and that word's own phones read alone, marks aside; a
// piece is never empty, and one that starts with a length mark costs 2 more. The words read alone only guide the cut. The
// English pronoun "I" standing as its own word is stressed (stressed_pronoun). Throws ScoreError when no cut exists.
std::vector<std::vector<std::string>> line_phones(const std::vector<std::string>& words, SongFrontend& frontend, const std::string& language);
// The phones of the pronoun "I" with the primary stress mark in front of its vowel: a v5 model's sung rows have the word
// stressed ("ˈ a ɪ"); the phrase read leaves it bare ("a ɪ"). A consonant the phrase read links to it stays in front
// ("ɹ a ɪ" after "for" becomes "ɹ ˈ a ɪ"), and a secondary stress on the vowel becomes the primary one. Phones that already
// carry a primary stress are returned as they are.
std::vector<std::string> stressed_pronoun(const std::vector<std::string>& phones);
// Per-word phones in the training layout (<sil>, word, <sil>, word, ..., <sil>) and the index of each later word's first phone.
std::pair<std::vector<std::string>, std::vector<int>> word_layout(const std::vector<std::vector<std::string>>& groups);
// phone_durations as a v5 model's sung rows were timed (`phones` in the layout of word_layout). A word starts at its own
// first frame or where the word before ended, whichever is later, and takes its span or one frame per sounding phone,
// whichever is more. Its consonants take 1 - vowel_share of that equally (1 to 8 frames each, fewer while the vowels would be
// left under a frame each) and its vowels the rest; tokens that are only marks take none. The <sil> after a word runs from
// where its phones ended to the next word's start; the last one to total_frames, and at least 2 frames.
// Durations with over-long consonants cut to their class's length (singing.py consonant_fit): `targets[class]` is the frames
// as the word's first sounding phone, inside it, and as its last; the frames cut go to the first vowel after the consonant in
// its word, or to the word's last vowel. `phones` in the layout of word_layout.
std::vector<int> consonant_fit(const std::vector<std::string>& phones, const std::vector<int>& durations, const std::vector<int>& word_starts,
                               const SingingControls& controls);
// Durations with every run of consonants that leads into a vowel moved earlier by its own length (singing.py beat_shift): the
// frames come from the silence before it, or from a vowel that keeps at least controls.beat_margin frames, and go to the vowel
// after it.
std::vector<int> beat_shift(const std::vector<std::string>& phones, const std::vector<int>& durations, const SingingControls& controls);

// `notes` (the phrase's notes; v5_2 bundles): a word sung on several notes is timed one syllable per note where its vowel
// groups match its notes (a run of vowel phones is a group; while there are fewer groups than notes the longest run of three
// or more is cut after its first two): each syllable, its consonants and then its vowels, starts where the one before ended
// and runs to the next note's start (the last to the word's end; closing consonants are timed with the last syllable's), with
// the same share rule inside it. A word whose syllables do not match its notes keeps the whole-word rule.
std::vector<int> score_durations(const std::vector<std::string>& phones, const std::vector<int>& word_starts, const std::vector<ScoreWord>& words,
                                 int64_t total_frames, double vowel_share, int hop, int sample_rate, const std::vector<ScoreNote>* notes = nullptr);
bool is_vowel(const std::string& phone);
std::vector<int> phone_durations(const std::vector<std::string>& phones, const std::vector<int>& word_starts, const std::vector<ScoreWord>& words,
                                 int64_t total_frames, double vowel_share, int hop, int sample_rate);
// [frames, 3] row-major: the note's (midi - midi_center) / midi_scale, the frame's phase inside the note, 1; zeros on rests.
std::vector<float> frame_melody(const std::vector<ScoreNote>& notes, int64_t frames, int hop, int sample_rate, double midi_center, double midi_scale);

struct PhrasePlan {
    int index = 0;
    Phrase phrase;
    Sentence sentence;
    std::vector<int> durations;
    int64_t frames = 0;
    std::vector<float> melody;  // [frames, 3]
    Json to_json(bool with_melody = false) const;
};

struct SongPlan {
    Score score;  // after the transpose and the register shift
    std::string voice, language, mode;
    int64_t mode_id = 0;
    int register_shift = 0;
    int transpose = 0;
    std::vector<PhrasePlan> phrases;
    double seconds() const;
    Json to_json(bool with_melody = false) const;
};

struct PlanSettings {
    bool use_register = true;
    int transpose = 0;
    double phrase_rest = kPhraseRest;
    std::optional<double> max_seconds;  // default: what the bundle's longest phrase holds, at most kMaxPhraseSeconds
    double pad = kPhrasePad;
    std::optional<double> vowel_share;
};

// A sing request before checking.
struct SingRequest {
    std::string voice, language;   // language: empty for the voice's default
    std::optional<uint64_t> seed;  // phrase i draws from seed + i
    int steps = 0;                 // 0: the bundle's singing steps
    std::string sampler;           // empty: the bundle's singing sampler
    std::string decoder;           // empty: the bundle's singing decoder where it has its graphs, else vocos
    std::optional<double> guidance;
    // Where the bundle samples a phrase's pitch contour from the score: the share of the sampled offset from the written
    // notes that is kept (0 to 1), and whether each phrase's median offset is removed first (sung_pitch_offset).
    double pitch_follow = 1.0;
    bool pitch_level = false;
    PlanSettings plan;
};

// The settings a sung phrase renders with.
struct SingSettings {
    int steps = 8;
    std::string sampler = "heun", decoder = "vocos";
    double guidance = 1.0;
    std::string guidance_steps = "all";    // the bundle's: all, first_half or none
    std::optional<double> guidance_until;  // the flow time from which evaluations run unguided (first_half: 0.5)
};

// A checked request: the voice (stripped), its language, the parsed score (style checked against the bundle) and the
// render settings.
struct ResolvedSing {
    std::string voice, language;
    Score score;
    SingSettings settings;
};

ResolvedSing resolve_sing_request(SongFrontend& frontend, const Score& score, const SingRequest& request);
SingSettings resolve_sing_settings(const SongFrontend& frontend, const SingRequest& request);

SongPlan plan_song(const Score& score, SongFrontend& frontend, const std::string& voice, const std::string& language,
                   const PlanSettings& settings = {});

// How a song sits in a voice's range, after `transpose` and (with `use_register`) the octave register: no G2P, no graphs.
struct SongFit {
    std::optional<double> voice_center;  // MIDI
    double band_low = 0.0, band_high = 0.0;  // the band the register aims for: [center - 3, center + 5]
    int transpose = 0, register_shift = 0;
    double mean_midi = 0.0;
    int low_midi = 0, high_midi = 0;
    double outside_semitones = 0.0;  // how far the sung mean lies outside the band (0 inside it)
    int suggested_transpose = 0;     // `transpose` when the song fits; else the smallest transpose in [-6, 6] that fits (or comes nearest)
    Json to_json() const;
};

SongFit song_fit(const SingingControls& controls, const Score& score, const std::string& voice, int transpose, bool use_register);

}  // namespace scyllasband
