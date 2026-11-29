package org.scyllasband.android

import java.util.Locale

data class ScyllasBandVoice(
    val id: String,
    val displayName: String,
    val languages: List<String>,
    val defaultLanguage: String,
    /** What a request that leaves a control out uses for this voice (0 = the voice's own average). */
    val deliveryDefaults: ScyllasBandDelivery = ScyllasBandDelivery(intensity = 0f, pace = 0f, pitch = 0f),
)

data class ScyllasBandBundleInfo(
    val backend: String,
    val accelerator: String,
    val sampleRate: Int,
    val releaseId: String,
    val voices: List<ScyllasBandVoice>,
    /** The range the runtime clamps each control into: intensity and pace in standard deviations, pitch in semitones. */
    val deliveryRanges: Map<String, ClosedFloatingPointRange<Float>> = ScyllasBandDelivery.DEFAULT_RANGES,
    /** "scyllasband_measured_controls_v3" (speech), "_v4" or "_v5" ... "_v5_2" (speech and singing). */
    val graphContract: String = "",
    val singing: ScyllasBandSingingInfo = ScyllasBandSingingInfo(),
    /** The styles [ScyllasBandSegmentSettings.style] may speak in: "spoken" on every bundle, plus styles such as "rap". */
    val speechStyles: List<String> = listOf("spoken"),
    /** The speech styles trained with neither intensity nor pace: a segment in one of them sets neither (a pitch shift is fine). */
    val speechStylesWithoutControls: List<String> = emptyList(),
    /** The default of the bundle's creak rule, or null when the bundle declares none (see [ScyllasBand.setCreakRule]). */
    val creakRuleDefault: Boolean? = null,
    /** The default of the bundle's edge-silence rule, or null when it declares none (see [ScyllasBand.setEdgeSilence]). */
    val edgeSilenceDefault: Boolean? = null,
    /** The speech styles the edge-silence rule applies to. */
    val edgeSilenceStyles: List<String> = emptyList(),
)

/** A rule the bundle declares, as the runtime applies it to the speech requests that start after it is set. */
enum class ScyllasBandRuleSetting(internal val value: Int) {
    BUNDLE_DEFAULT(-1),
    OFF(0),
    ON(1),
}

/** The waveform decoder a sung score renders through. */
enum class ScyllasBandSingingDecoder(internal val id: String?) {
    /** The bundle's singing decoder ([ScyllasBandSingingInfo.defaultDecoder]). */
    DEFAULT(null),

    /** BigVGAN v2, on bundles that carry it: cleanest on sustained notes, and the slowest. */
    BIGVGAN("bigvgan"),

    /** Vocos, on bundles that carry it: the speech decoder ("turbo"), much faster, with some harmonic artefacts on sustained notes. */
    VOCOS("vocos"),
}

/** What a bundle can sing (v4 bundles and later); [supported] is false on a spoken-only bundle. */
data class ScyllasBandSingingInfo(
    val supported: Boolean = false,
    /** Score styles, e.g. "pop" and "ballad", or "sung" with the other style names as aliases of it. */
    val styles: List<String> = emptyList(),
    /** The mode each of [styles] sings in; styles that share a mode are names of one style. */
    val styleModes: Map<String, String> = emptyMap(),
    /** Decoders with graphs in this bundle, e.g. "bigvgan" and "vocos", or the one decoder a bundle uses for speech and singing. */
    val decoders: List<String> = emptyList(),
    /** What [ScyllasBandSingingDecoder.DEFAULT] uses. */
    val defaultDecoder: String = "vocos",
    val steps: Int = 0,
    val sampler: String = "",
    val guidance: Float = 1f,
    /** The MIDI pitch each voice sings around; a score is moved by octaves next to it. */
    val voiceMidiCenters: Map<String, Float> = emptyMap(),
    /** The band around a voice's centre, in semitones, that the octave register aims a song's mean pitch for. */
    val registerBelow: Float = -3f,
    val registerAbove: Float = 5f,
    /** The longest phrase the bundle sings in one piece; put rests (0.25 s or more) between lines. */
    val maxPhraseSeconds: Float = 10f,
) {
    val hasBigVgan: Boolean get() = "bigvgan" in decoders

    /** True when the bundle carries BigVGAN and Vocos, so a song can pick between them. */
    val hasDecoderChoice: Boolean get() = "bigvgan" in decoders && "vocos" in decoders

    /** True when pop and ballad are two styles here (not names of one). */
    val hasStyleChoice: Boolean
        get() {
            val pop = styleModes["pop"] ?: return false
            val ballad = styleModes["ballad"] ?: return false
            return pop != ballad
        }
}

/**
 * How to sing a score. [steps] 0 uses the bundle's singing steps (v4-20261106: 4); [guidance] null uses the bundle's (v4-20261106: 1, off), 1 turns it off;
 * [transpose] adds semitones to the whole score before [useRegister] moves it by octaves into the voice's sung range; phrase i
 * draws its noise from [seed] + i.
 */
data class ScyllasBandSingOptions(
    val decoder: ScyllasBandSingingDecoder = ScyllasBandSingingDecoder.DEFAULT,
    /** A decoder by name, one of [ScyllasBandSingingInfo.decoders]; when set it replaces [decoder]. */
    val decoderName: String? = null,
    val steps: Int = 0,
    val guidance: Float? = null,
    val transpose: Int = 0,
    val useRegister: Boolean = true,
    val seed: Long? = null,
) {
    init {
        require(steps >= 0) { "steps must not be negative" }
        require(guidance == null || (guidance.isFinite() && guidance > 0f)) { "guidance must be positive and finite" }
    }
}

/**
 * The song audio one sung phrase settles: samples [startSample, startSample + samples.size) of the song, final and
 * contiguous with the previous phrase's, so a player appends them in order (the rests are already silence in them). The
 * song is [songSamples] long; [samples] may be empty.
 */
class ScyllasBandSungPhrase(
    val samples: FloatArray,
    val phraseIndex: Int,
    val phraseCount: Int,
    val startSample: Int,
    val songSamples: Int,
    val text: String,
)

/** The whole song from its phrases' audio, in order (each phrase's samples follow the previous one's). */
fun joinSong(phrases: List<ScyllasBandSungPhrase>): FloatArray {
    val song = FloatArray(phrases.sumOf { it.samples.size })
    var position = 0
    for (phrase in phrases) {
        phrase.samples.copyInto(song, position)
        position += phrase.samples.size
    }
    return song
}

/** A score the runtime refused; [noteIndex] is the index of the note at fault in the score's "notes", when there is one. */
class ScyllasBandScoreException(message: String, val noteIndex: Int?) : IllegalArgumentException(message)

/** Where the LiteRT graphs run. ONNX Runtime builds always run on the CPU. */
enum class ScyllasBandAccelerator(internal val code: Int) {
    CPU(0),

    /** LiteRT GPU, with the CPU for unsupported ops. */
    GPU(1),

    /** The GPU when the graphs compile for it, else the CPU. */
    AUTO(2),
}

/**
 * How a voice delivers a line. Each control is optional; null takes the voice's default.
 *
 * - [intensity]: calm (negative) to intense (positive), in the voice's own standard deviations. The emotion itself comes from
 *   the text.
 * - [pace]: slower (negative) to faster (positive), words and pauses together, in the voice's own standard deviations.
 * - [pitch]: a shift of the voice's pitch in semitones.
 *
 * The released model supports -2 to 2 for each ([ScyllasBandBundleInfo.deliveryRanges]). [spec] is the ABI delivery string.
 */
data class ScyllasBandDelivery(
    val intensity: Float? = null,
    val pace: Float? = null,
    val pitch: Float? = null,
) {
    init {
        require(listOfNotNull(intensity, pace, pitch).all { it.isFinite() && it in MIN..MAX }) {
            "Delivery controls must be finite and within [$MIN, $MAX]"
        }
    }

    /** "intensity=1,pace=-0.5,pitch=0" for the controls that are set; "" (every voice default) when none is. */
    fun spec(): String = listOf("intensity" to intensity, "pace" to pace, "pitch" to pitch)
        .filter { it.second != null }
        .joinToString(",") { (name, value) -> "$name=${format(value!!)}" }

    companion object {
        const val MIN = -2f
        const val MAX = 2f
        val DEFAULT_RANGES: Map<String, ClosedFloatingPointRange<Float>> =
            mapOf("intensity" to MIN..MAX, "pace" to MIN..MAX, "pitch" to MIN..MAX)

        private fun format(value: Float): String =
            String.format(Locale.US, "%.2f", value).trimEnd('0').trimEnd('.').let { if (it == "-0") "0" else it }
    }
}

data class ScyllasBandSegmentSettings(
    val voiceId: String,
    val language: String,
    val delivery: ScyllasBandDelivery = ScyllasBandDelivery(),
    /** null or "spoken": plain speech; otherwise one of [ScyllasBandBundleInfo.speechStyles], such as "rap". */
    val style: String? = null,
) {
    init {
        require(voiceId.isNotBlank()) { "voiceId must not be blank" }
        require(language.isNotBlank()) { "language must not be blank" }
    }
}
