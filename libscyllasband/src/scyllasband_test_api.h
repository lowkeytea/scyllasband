/*
 * Internal entry points for the parity harness (tests/parity_harness.py). Not part of the public ABI.
 * Every char** / float** output is malloc'd; release it with scyllasband_test_free.
 */
#ifndef SCYLLASBAND_TEST_API_H
#define SCYLLASBAND_TEST_API_H

#include "scyllasband.h"

#ifdef __cplusplus
extern "C" {
#endif

SCYLLASBAND_API void scyllasband_test_free(void* pointer);

/* Text frontend without a runtime. */
SCYLLASBAND_API int32_t scyllasband_test_normalize(const char* text, const char* language, char** out_text);
SCYLLASBAND_API int32_t scyllasband_test_nonverbal_spellings(const char* text, const char* language, char** out_text);
SCYLLASBAND_API int32_t scyllasband_test_split_sentences(const char* text, char** out_json);
SCYLLASBAND_API int32_t scyllasband_test_punctuated_segments(const char* text, int32_t max_chars, char** out_json);
SCYLLASBAND_API int32_t scyllasband_test_unicode(const char* text, const char* operation /* "lower" | "nfc" */, char** out_text);

/* {"phones", "word_starts", "word_boundary_candidates", "punctuation", "g2p_segments"} */
SCYLLASBAND_API int32_t scyllasband_test_phonemize(ScyllasBandRuntime* runtime, const char* text, const char* language, char** out_json);

/*
 * One sentence from explicit inputs. request_json: {"phones", "word_starts", "before_ids", "after_ids", "voice", "language",
 * "delivery", "steps", "sampler", "speed", "durations" (optional: skip the duration graph); for a sung target (v4) also
 * "melody" ([frames * 3] row-major: replaces the pitch predictor), "delivery_mode", "guidance", "guidance_until" and "decoder"
 * (vocos | bigvgan); for a spoken target of a v5 bundle also "style" (its style row), "controlled" (false: intensity and pace
 * unset, as for rap), "sentence_starts", "min_pauses" and "pitch_prefix" ([2 * n] row-major: the contours rendered so far);
 * on a v5_2 bundle also "creak_rule" (true or false; unset: the bundle's default), for a sung target "contour" ([frames * 3]: its
 * pitch contour beside the score) or "pitch_follow" and "pitch_level" (the pitch settings of a sing request), "prefix_pitch" ([prefix_frames] Hz: the pitch of the prefix frames, for the decoder),
 * and "chunk_index" and "seed", which name the decoder's noise draw; on a bundle with timing styles also "timing_style" (the
 * style whose duration graph predicts the durations; unset: the bundle's default)}.
 * noise: [2 + latent_dim, noise_frames] row-major (the pitch predictor's two rows, then the flow's); noise_frames must equal the sentence's latent frames. NULL noise only
 * predicts durations. prefix: [latent_dim, prefix_frames] previously spoken latents (flow prefix and decode context).
 * out_json: {"durations", "latent_frames", "bucket", "contour" ([2 * frames]: the rendered pitch contour), "pitch" ([frames] Hz,
 * where the decoder takes pitch), ...}; out_latents
 * [latent_dim, frames]; out_audio samples.
 */
SCYLLASBAND_API int32_t scyllasband_test_synthesize_sentence(ScyllasBandRuntime* runtime, const char* request_json, const float* noise,
                                                             int64_t noise_frames, const float* prefix, int64_t prefix_frames, char** out_json,
                                                             float** out_latents, int64_t* out_latent_count, float** out_audio,
                                                             int64_t* out_sample_count);

/* Replaces the flow noise of every later synthesis on `runtime`: (chunk index, seed, has seed, latent dim, frames,
   out [latent_dim, frames], user data). NULL restores the built-in generator. A decoder that takes noise draws from the same
   source: called once more per target with latent dim 1 and the decode's sample count as frames. */
typedef void (*ScyllasBandTestNoise)(int32_t chunk_index, uint64_t seed, int32_t has_seed, int32_t latent_dim, int64_t frames, float* out,
                                     void* user_data);
SCYLLASBAND_API void scyllasband_test_set_noise(ScyllasBandRuntime* runtime, ScyllasBandTestNoise noise, void* user_data);

/* The sing plan with each phrase's melody input ("melody": [frames * 3]); singing with a test noise set draws phrase i's flow
   noise from it (chunk_index = i, the first two rows unused). */
SCYLLASBAND_API int32_t scyllasband_test_sing_plan(ScyllasBandRuntime* runtime, const ScyllasBandSingRequest* request, char** out_json);

#ifdef __cplusplus
}
#endif

#endif /* SCYLLASBAND_TEST_API_H */
