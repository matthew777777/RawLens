// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.SharedPreferences
import kotlin.math.ln

/** One of the three tone ranges the look panel edits. */
internal enum class ToneZone(val label: String) {
    SHADOWS("Shadows"), MIDTONES("Brightness"), HIGHLIGHTS("Highlights");

    companion object {
        /** Range of a displayed pixel from its sRGB-encoded luma (0..1): what the eye calls dark, middle, bright. */
        fun ofDisplayLuma(luma: Float): ToneZone = when {
            luma < 0.30f -> SHADOWS
            luma < 0.64f -> MIDTONES
            else -> HIGHLIGHTS
        }
    }
}

/**
 * Shadows, midtones and highlights of one tone mapper, each -1..1 (0 = untouched, up = brighter).
 *
 * What they do is up to the mapper, because each drives its own tone curve:
 * - AgX: slope of its log curve below / above the pivot, and the power of its look stage.
 * - Sigmoid: film response below / above middle grey, and the display grey target.
 * - ACES 2.0: the output transform is fixed, so a luminance grade in ACES log ahead of it
 *   ([gain], next to its exposure and contrast), the place ACES gives to looks.
 * - OpenDRT: its tonescale input below / above its grey point, and its grey luminance ([OpenDrt.pack]).
 *
 * Every one keeps its curve rising: tones can be compressed but never swap order.
 *
 * Highlights and shadows also steer local tone mapping, which runs before the mapper ([ltm]): the
 * mapper's curve acts in every scene, the local part where the scene exceeds the mapper's range.
 */
data class ToneZones(
    val shadows: Float = 0f,
    val midtones: Float = 0f,
    val highlights: Float = 0f,
    /** Contrast of local detail, by local tone mapping alone; not part of the mapper's curve. */
    val clarity: Float = 0f,
) {
    val neutral: Boolean get() = shadows == 0f && midtones == 0f && highlights == 0f && clarity == 0f

    fun bounded(): ToneZones {
        fun b(v: Float) = v.takeIf(Float::isFinite)?.coerceIn(-1f, 1f) ?: 0f
        return ToneZones(b(shadows), b(midtones), b(highlights), b(clarity))
    }

    /** Local tone mapping for [mapper]: all 0 = Auto; held highlights and opened shadows up to twice Auto. */
    internal fun ltm(mapper: PhotoToneMapper): LtmSettings = bounded().let {
        LtmSettings(
            strength = Ltm.autoStrength(mapper),
            highlights = 1f - it.highlights,
            shadows = 1f + it.shadows,
            localContrast = (it.clarity * CLARITY).coerceAtLeast(0f),
            detail = 1f + (it.clarity * CLARITY).coerceAtMost(0f),
        )
    }

    internal operator fun get(zone: ToneZone): Float = when (zone) {
        ToneZone.SHADOWS -> shadows
        ToneZone.MIDTONES -> midtones
        ToneZone.HIGHLIGHTS -> highlights
    }

    internal fun with(zone: ToneZone, value: Float): ToneZones = when (zone) {
        ToneZone.SHADOWS -> copy(shadows = value)
        ToneZone.MIDTONES -> copy(midtones = value)
        ToneZone.HIGHLIGHTS -> copy(highlights = value)
    }

    companion object {
        private val LN2 = ln(2.0)
        private const val BEND = 0.5f
        /** Detail contrast added or removed at the ends of the clarity slider. */
        private const val CLARITY = 0.5f

        /** The shader's zone vec4 (shadows, highlights, midtones) in [mapper]'s own units; OpenDRT's third is its grey point. */
        internal fun pack(mapper: PhotoToneMapper, zones: ToneZones, openDrt: OpenDrtSettings? = null): FloatArray = zones.bounded().let {
            when (mapper) {
                PhotoToneMapper.AGX -> floatArrayOf(it.shadows * BEND, it.highlights * BEND, agxPower(it.midtones) - 1f, 0f)
                PhotoToneMapper.SIGMOID -> floatArrayOf(it.shadows * BEND, it.highlights * BEND, 0f, 0f)
                PhotoToneMapper.ACES_2 -> floatArrayOf(it.shadows * 1.5f, it.highlights * 1.5f, it.midtones * 0.8f, 0f)
                PhotoToneMapper.OPENDRT -> floatArrayOf(it.shadows * BEND, it.highlights * BEND,
                    0.18f + (openDrt?.get(OpenDrtParam.TN_OFF) ?: 0f), 0f)
            }
        }

        private fun agxPower(midtones: Float) = Math.pow(2.0, -0.5 * midtones).toFloat()

        /**
         * Stops from middle grey, bent away from it: slope 1 at grey, easing to 1 -+ the amount far
         * away, so grey and the contrast around it stay put. CPU twin of tl_bend.
         */
        internal fun bend(stops: Float, shadows: Float, highlights: Float): Float {
            val k = if (stops < 0f) shadows else highlights
            return if (k == 0f) stops else stops + k * stops * stops / (1f + kotlin.math.abs(stops))
        }

        /** ACES grade: linear gain at luminance [y] for a [pack]ed vec4 starting at [o]. CPU twin of tl_aces_zone. */
        internal fun gain(y: Float, v: FloatArray, o: Int): Float {
            if (y <= 1e-7f || (v[o] == 0f && v[o + 1] == 0f && v[o + 2] == 0f)) return 1f
            val l = (ln(y / 0.18) / LN2).toFloat()
            val ev = v[o] * smooth(-10f, -7f, l) * (1f - smooth(-4f, 0f, l)) +
                v[o + 2] * smooth(-4f, -1f, l) * (1f - smooth(1f, 4f, l)) +
                v[o + 1] * smooth(-0.5f, 3.5f, l)
            return Math.pow(2.0, ev.toDouble()).toFloat()
        }

        private fun smooth(a: Float, b: Float, x: Float): Float {
            val t = ((x - a) / (b - a)).coerceIn(0f, 1f)
            return t * t * (3f - 2f * t)
        }

        /** Needs u_tone_look; [slot] is the vec4 that holds [pack]. */
        internal fun glsl(slot: Int) = """
#define TL_ZONES u_tone_look[$slot]
float tl_bend(float stops) {
    float k = stops < 0.0 ? TL_ZONES.x : TL_ZONES.y;
    return stops + k * stops * stops / (1.0 + abs(stops));
}
float tl_aces_zone(float y) {
    if (y <= 1e-7 || TL_ZONES.xyz == vec3(0.0)) return 1.0;
    float l = log2(y / 0.18);
    return exp2(TL_ZONES.x * smoothstep(-10.0, -7.0, l) * (1.0 - smoothstep(-4.0, 0.0, l))
        + TL_ZONES.z * smoothstep(-4.0, -1.0, l) * (1.0 - smoothstep(1.0, 4.0, l))
        + TL_ZONES.y * smoothstep(-0.5, 3.5, l));
}
""".trimIndent()
    }
}

/** Every mapper keeps its own [ToneZones], so switching mappers never carries a grade across. */
data class MapperZones(
    val agx: ToneZones = ToneZones(),
    val sigmoid: ToneZones = ToneZones(),
    val aces: ToneZones = ToneZones(),
    val openDrt: ToneZones = ToneZones(),
) {
    operator fun get(mapper: PhotoToneMapper): ToneZones = when (mapper) {
        PhotoToneMapper.AGX -> agx
        PhotoToneMapper.SIGMOID -> sigmoid
        PhotoToneMapper.ACES_2 -> aces
        PhotoToneMapper.OPENDRT -> openDrt
    }

    fun with(mapper: PhotoToneMapper, zones: ToneZones): MapperZones = when (mapper) {
        PhotoToneMapper.AGX -> copy(agx = zones)
        PhotoToneMapper.SIGMOID -> copy(sigmoid = zones)
        PhotoToneMapper.ACES_2 -> copy(aces = zones)
        PhotoToneMapper.OPENDRT -> copy(openDrt = zones)
    }

    fun bounded() = MapperZones(agx.bounded(), sigmoid.bounded(), aces.bounded(), openDrt.bounded())

    fun save(e: SharedPreferences.Editor) = PhotoToneMapper.entries.forEach { m ->
        for (z in ToneZone.entries) e.putFloat(key(m, z.name), this[m][z])
        e.putFloat(key(m, CLARITY), this[m].clarity)
    }

    companion object {
        private const val CLARITY = "clarity"
        private fun key(mapper: PhotoToneMapper, name: String) = "tone_${mapper.name.lowercase()}_${name.lowercase()}"

        fun load(p: SharedPreferences): MapperZones = PhotoToneMapper.entries.fold(MapperZones()) { all, m ->
            all.with(m, ToneZone.entries.fold(ToneZones(clarity = p.getFloat(key(m, CLARITY), 0f))) { z, zone ->
                z.with(zone, p.getFloat(key(m, zone.name), 0f)) })
        }
    }
}
