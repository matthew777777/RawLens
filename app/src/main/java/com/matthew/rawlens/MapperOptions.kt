// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.util.Locale
import kotlin.math.roundToInt

/** One control of a tone mapper, described without any view so every mapper gets the same UI. */
internal sealed class MapperOption(val label: String, val group: String) {
    /** A slider: [steps] + 1 positions over [min]..[max]. */
    class Amount(
        label: String, group: String, val min: Float, val max: Float, val steps: Int,
        val format: (Float) -> String,
        val read: (JpegOutputSettings) -> Float,
        val write: (JpegOutputSettings, Float) -> JpegOutputSettings,
    ) : MapperOption(label, group) {
        fun step(settings: JpegOutputSettings): Int =
            ((read(settings) - min) / (max - min) * steps).roundToInt().coerceIn(0, steps)
        fun value(step: Int): Float = min + (max - min) * step / steps
    }

    /** Pick one of a few; [read] gives -1 when the current values match none. */
    class Choice(
        label: String, group: String, val choices: List<String>,
        val read: (JpegOutputSettings) -> Int,
        val write: (JpegOutputSettings, Int) -> JpegOutputSettings,
    ) : MapperOption(label, group)

    class Toggle(
        label: String, group: String,
        val read: (JpegOutputSettings) -> Boolean,
        val write: (JpegOutputSettings, Boolean) -> JpegOutputSettings,
    ) : MapperOption(label, group)
}

/** Every look control of each tone mapper: the same values and ranges as Settings → Photo. */
internal object MapperOptions {
    private val percent: (Float) -> String = { "${(it * 100f).roundToInt()}%" }
    private val plain: (Float) -> String = { String.format(Locale.US, "%.2f", it) }
    private val signed: (Float) -> String = { String.format(Locale.US, "%+.2f", it) }
    private val stops: (Float) -> String = { String.format(Locale.US, "%.1f EV", it) }

    fun of(mapper: PhotoToneMapper): List<MapperOption> = when (mapper) {
        PhotoToneMapper.AGX -> agx
        PhotoToneMapper.SIGMOID -> sigmoid
        PhotoToneMapper.ACES_2 -> aces
        PhotoToneMapper.OPENDRT -> openDrt
    }

    /** The picks that set a mapper's character; the rest is fine-tuning. */
    fun presets(mapper: PhotoToneMapper): List<MapperOption> =
        of(mapper).filter { it is MapperOption.Choice && it.label == "Look" }

    /** What neither [presets] nor the Tone sliders ([ToneControl]) already offer. */
    fun fineTune(mapper: PhotoToneMapper): List<MapperOption> =
        of(mapper) - presets(mapper).toSet() - of(mapper).filter { it.label in onSliders(mapper) }.toSet()

    private fun onSliders(mapper: PhotoToneMapper): Set<String> = when (mapper) {
        PhotoToneMapper.AGX, PhotoToneMapper.ACES_2 -> setOf("Contrast", "Saturation")
        PhotoToneMapper.SIGMOID -> setOf("Contrast", "Colorfulness")
        PhotoToneMapper.OPENDRT -> setOf(OpenDrtParam.TN_CON.label, OpenDrtParam.PURITY.label)
    }

    /** The current mapper's own controls, its tone ranges included, back to default; OpenDRT returns to its chosen look preset. */
    fun reset(settings: JpegOutputSettings): JpegOutputSettings {
        val s = settings.copy(toneLook = settings.toneLook.copy(
            zones = settings.toneLook.zones.with(settings.toneMapper, ToneZones())))
        val d = JpegOutputSettings()
        val look = d.toneLook
        return when (s.toneMapper) {
            PhotoToneMapper.AGX -> s.copy(
                agxLook = d.agxLook, agxPurityBoost = d.agxPurityBoost, agxContrast = d.agxContrast,
                agxSaturation = d.agxSaturation, agxHuePreservation = d.agxHuePreservation,
                agxShadowEv = d.agxShadowEv, agxHighlightEv = d.agxHighlightEv,
                agxGamutCompression = d.agxGamutCompression, highlightShoulder = d.highlightShoulder)
            PhotoToneMapper.SIGMOID -> s.copy(toneLook = s.toneLook.copy(
                sigmoidContrast = look.sigmoidContrast, sigmoidSkew = look.sigmoidSkew,
                sigmoidWhite = look.sigmoidWhite, sigmoidBlack = look.sigmoidBlack,
                sigmoidHue = look.sigmoidHue, sigmoidColorfulness = look.sigmoidColorfulness))
            PhotoToneMapper.ACES_2 -> s.copy(toneLook = s.toneLook.copy(
                acesExposureEv = look.acesExposureEv, acesContrast = look.acesContrast, acesSaturation = look.acesSaturation))
            PhotoToneMapper.OPENDRT -> s.copy(toneLook = s.toneLook.copy(
                openDrt = OpenDrtSettings().withLook(s.toneLook.openDrt.look)))
        }
    }

    private const val AGX = "AgX"
    private val agx = listOf(
        MapperOption.Choice("Look", AGX, AgxLook.entries.map { it.label }, { it.agxLook.ordinal }) { s, i -> s.copy(agxLook = AgxLook.entries[i]) },
        MapperOption.Amount("Contrast", AGX, .5f, 1.5f, 100, percent, { it.agxContrast }) { s, v -> s.copy(agxContrast = v) },
        MapperOption.Amount("Saturation", AGX, 0f, 2f, 200, percent, { it.agxSaturation }) { s, v -> s.copy(agxSaturation = v) },
        MapperOption.Amount("Purity boost", AGX, 0f, 2f, 200, percent, { it.agxPurityBoost }) { s, v -> s.copy(agxPurityBoost = v) },
        MapperOption.Amount("Preserve hue", AGX, 0f, 1f, 100, percent, { it.agxHuePreservation }) { s, v -> s.copy(agxHuePreservation = v) },
        MapperOption.Amount("Highlight range", AGX, 3f, 10f, 70, stops, { it.agxHighlightEv }) { s, v -> s.copy(agxHighlightEv = v) },
        MapperOption.Amount("Shadow range", AGX, 4f, 14f, 100, stops, { it.agxShadowEv }) { s, v -> s.copy(agxShadowEv = v) },
        MapperOption.Amount("Highlight shoulder", AGX, 0f, 1f, 100, percent, { it.highlightShoulder }) { s, v -> s.copy(highlightShoulder = v) },
        MapperOption.Amount("Gamut compression", AGX, 0f, 1f, 100, percent, { it.agxGamutCompression }) { s, v -> s.copy(agxGamutCompression = v) },
    )

    private fun look(label: String, group: String, min: Float, max: Float, steps: Int, format: (Float) -> String,
                     read: (ToneLookSettings) -> Float, write: (ToneLookSettings, Float) -> ToneLookSettings) =
        MapperOption.Amount(label, group, min, max, steps, format, { read(it.toneLook) }) { s, v -> s.copy(toneLook = write(s.toneLook, v)) }

    private const val SIGMOID = "Sigmoid"
    private val sigmoid = listOf(
        look("Contrast", SIGMOID, .5f, 4f, 350, plain, { it.sigmoidContrast }) { t, v -> t.copy(sigmoidContrast = v) },
        look("Skew", SIGMOID, -1f, 1f, 200, signed, { it.sigmoidSkew }) { t, v -> t.copy(sigmoidSkew = v) },
        look("Colorfulness", SIGMOID, 0f, 2f, 200, percent, { it.sigmoidColorfulness }) { t, v -> t.copy(sigmoidColorfulness = v) },
        look("Preserve hue", SIGMOID, 0f, 1f, 100, percent, { it.sigmoidHue }) { t, v -> t.copy(sigmoidHue = v) },
        look("Target white", SIGMOID, .5f, 1f, 50, percent, { it.sigmoidWhite }) { t, v -> t.copy(sigmoidWhite = v) },
        look("Target black", SIGMOID, 0f, .02f, 200, { String.format(Locale.US, "%.2f%%", it * 100f) }, { it.sigmoidBlack }) { t, v -> t.copy(sigmoidBlack = v) },
    )

    private const val ACES = "ACES 2.0"
    private val aces = listOf(
        look("Exposure", ACES, -2f, 2f, 80, signed, { it.acesExposureEv }) { t, v -> t.copy(acesExposureEv = v) },
        look("Contrast", ACES, .5f, 1.5f, 100, percent, { it.acesContrast }) { t, v -> t.copy(acesContrast = v) },
        look("Saturation", ACES, 0f, 2f, 200, percent, { it.acesSaturation }) { t, v -> t.copy(acesSaturation = v) },
    )

    private fun JpegOutputSettings.odrt(change: (OpenDrtSettings) -> OpenDrtSettings) =
        copy(toneLook = toneLook.copy(openDrt = change(toneLook.openDrt)))

    private val openDrt: List<MapperOption> = listOf(
        MapperOption.Choice("Look", "Presets", OpenDrt.LOOKS.map { it.first }, { it.toneLook.openDrt.look }) { s, i -> s.odrt { it.withLook(i) } },
        MapperOption.Choice("Tonescale", "Presets", OpenDrt.TONESCALES.map { it.first }, { s ->
            OpenDrt.TONESCALES.indexOfFirst { (_, values) ->
                OpenDrt.TONESCALE_PARAMS.withIndex().all { (i, p) -> s.toneLook.openDrt[p] == values[i] }
            }
        }) { s, i -> s.odrt { it.withTonescale(i) } },
    ) + OpenDrtParam.entries.filter { !it.hidden }.map { p ->
        val choices = p.choices
        when {
            p.toggle -> MapperOption.Toggle(p.label, p.group, { it.toneLook.openDrt[p] > .5f }) { s, on -> s.odrt { it.with(p, if (on) 1f else 0f) } }
            choices != null -> MapperOption.Choice(p.label, p.group, choices, { it.toneLook.openDrt[p].roundToInt() }) { s, i -> s.odrt { it.with(p, i.toFloat()) } }
            else -> MapperOption.Amount(p.label, p.group, p.min, p.max, 1000, { String.format(Locale.US, "%.3f", it) },
                { it.toneLook.openDrt[p] }) { s, v -> s.odrt { it.with(p, v) } }
        }
    }
}
