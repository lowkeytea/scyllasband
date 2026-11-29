// What a v4 or v5 bundle says about singing (controls.delivery_modes), read once by the engine and used by the song planner.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace scyllasband {

struct SingingControls {
    std::map<std::string, int64_t> mode_ids;  // delivery mode -> the flow's delivery_mode_id; empty: the bundle does not sing
    std::vector<std::string> modes;           // the modes it sings in (controls.delivery_modes.singing.modes)
    std::string sampler = "heun";
    int steps = 8;
    std::string decoder = "vocos";            // the preferred singing decoder
    double guidance = 1.0;
    double midi_center = 60.0, midi_scale = 24.0;  // the melody layout (note_phase_presence)
    // The MIDI pitch each voice sings around: the manifest's voice_midi_center, else the middle of the voice's spoken pitch
    // edges (which sat within 3 semitones of every voice's measured sung median).
    std::map<std::string, double> voice_center;
    // v5: the score styles are the bundle's own style rows, each its own mode, plus `aliases` (alias, style); lyrics are read
    // and timed the way its sung training rows were, and a note written "x" is a word sung with no pitch.
    bool v5 = false;
    std::vector<std::pair<std::string, std::string>> aliases;
    bool guidance_stated = false;      // the manifest gives singing.guidance (a v5 bundle must, unless the request does)
    std::string guidance_steps = "all";  // the evaluations guidance runs on: all, first_half (flow time below 0.5) or none
    // timing.syllable_per_note: a word sung on several notes is timed one syllable per note where its syllables match its notes.
    bool syllable_timing = false;
    // The planning rules a bundle declares for its sung phrases (controls.delivery_modes.singing: timing, phrase_room,
    // phrase_fade, gap_marks, diction; singing.py sung_rules). Each applies only where the bundle states it.
    bool phrase_room = false;           // phrase_room is declared
    bool to_next_phrase = false;        // a phrase runs on to the next one's start
    double last_phrase_seconds = 0.0;   // the last phrase's extra length
    bool phrase_fade = false;           // phrase_fade is declared: a phrase keeps its length and only fades at its end
    double fade_seconds = 0.03, silent_tail_seconds = 0.0;
    std::string rest_mark;              // gap_marks.token; empty: no marks
    int sounded_rest_frames = 1;
    bool mark_after_first_word = true;
    // consonant_fit {classes: {class: [phones]}, targets: {class: [initial, medial, final]}}: consonants longer than their
    // class's length give the rest to a vowel of the word. beat_shift {vowel_donor_margin_frames}: the consonants leading
    // into a vowel start early, so the vowel starts where they did.
    bool consonant_fit = false;
    std::vector<std::pair<std::string, std::vector<std::string>>> consonant_classes;
    std::map<std::string, std::array<int, 3>> consonant_targets;
    // consonant_fit.strip and vowel_first_chars, where the bundle lists them: the mark characters taken off a phone's ends,
    // and the characters a vowel starts with (empty: the planner's own tables).
    std::u32string fit_strip, fit_vowels;
    bool beat_shift = false;
    int beat_margin = 0;
    std::string beat_silence = "<sil>";
    // Sung diction: phones sung in place of others, one for one, in sung lines only.
    std::vector<std::pair<std::string, std::string>> diction;
    bool guidance_enabled = true;        // false (singing.guidance_enabled): the bundle sings without guidance, one flow call a step
    std::optional<int> register_floor;   // the lowest MIDI note the register may put a song on (singing.register_floor)
    // Whether the preferred decoder must be there (v5, unless controls.decoders marks it "required": false); otherwise a
    // preferred decoder this backend lacks gives way to vocos.
    bool decoder_required = false;

    bool enabled() const { return !mode_ids.empty(); }
};

}  // namespace scyllasband
