// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.log2
import kotlin.math.pow

/**
 * The look panel's sliders, -1..1 with 0 = the mapper's default, in the order shown. Each mapper
 * stores its own values. Brightness, contrast and colour are global, in the mapper's own curve;
 * clarity is local tone mapping; highlights and shadows move both together ([ToneZones]).
 */
internal enum class ToneControl(val label: String, val zone: ToneZone?) {
    MIDTONES("Brightness", ToneZone.MIDTONES),
    CONTRAST("Contrast", null),
    HIGHLIGHTS("Highlights", ToneZone.HIGHLIGHTS),
    SHADOWS("Shadows", ToneZone.SHADOWS),
    CLARITY("Clarity", null),
    COLOUR("Colour", null);

    fun read(s: JpegOutputSettings): Float {
        val t = s.toneLook
        val v = when (this) {
            CONTRAST -> when (s.toneMapper) {
                PhotoToneMapper.AGX -> (s.agxContrast - 1f) * 2f
                PhotoToneMapper.SIGMOID -> log2(t.sigmoidContrast / SIGMOID_CONTRAST)
                PhotoToneMapper.ACES_2 -> (t.acesContrast - 1f) * 2f
                PhotoToneMapper.OPENDRT -> amount(t.openDrt[OpenDrtParam.TN_CON], lookContrast(t), OpenDrtParam.TN_CON)
            }
            COLOUR -> when (s.toneMapper) {
                PhotoToneMapper.AGX -> s.agxSaturation - 1f
                PhotoToneMapper.SIGMOID -> t.sigmoidColorfulness - 1f
                PhotoToneMapper.ACES_2 -> t.acesSaturation - 1f
                PhotoToneMapper.OPENDRT -> amount(t.openDrt[OpenDrtParam.PURITY], 1f, OpenDrtParam.PURITY)
            }
            CLARITY -> t.zones[s.toneMapper].clarity
            else -> t.zones[s.toneMapper][zone!!]
        }
        return v.coerceIn(-1f, 1f)
    }

    fun write(s: JpegOutputSettings, v: Float): JpegOutputSettings {
        val t = s.toneLook
        return when (this) {
            CONTRAST -> when (s.toneMapper) {
                PhotoToneMapper.AGX -> s.copy(agxContrast = 1f + v / 2f)
                // Half to double the default slope.
                PhotoToneMapper.SIGMOID -> s.copy(toneLook = t.copy(sigmoidContrast = SIGMOID_CONTRAST * 2f.pow(v)))
                PhotoToneMapper.ACES_2 -> s.copy(toneLook = t.copy(acesContrast = 1f + v / 2f))
                PhotoToneMapper.OPENDRT -> s.odrt(OpenDrtParam.TN_CON, v, lookContrast(t))
            }
            COLOUR -> when (s.toneMapper) {
                PhotoToneMapper.AGX -> s.copy(agxSaturation = 1f + v)
                PhotoToneMapper.SIGMOID -> s.copy(toneLook = t.copy(sigmoidColorfulness = 1f + v))
                PhotoToneMapper.ACES_2 -> s.copy(toneLook = t.copy(acesSaturation = 1f + v))
                PhotoToneMapper.OPENDRT -> s.odrt(OpenDrtParam.PURITY, v, 1f)
            }
            CLARITY -> s.copy(toneLook = t.copy(zones = t.zones.with(s.toneMapper, t.zones[s.toneMapper].copy(clarity = v))))
            else -> s.copy(toneLook = t.copy(zones = t.zones.with(s.toneMapper, t.zones[s.toneMapper].with(zone!!, v))))
        }
    }

    companion object {
        private val SIGMOID_CONTRAST = ToneLookSettings().sigmoidContrast

        fun of(zone: ToneZone): ToneControl = entries.first { it.zone == zone }

        /** All back to 0 for the current mapper; its other options stay. */
        fun reset(s: JpegOutputSettings): JpegOutputSettings = entries.fold(s) { out, c -> c.write(out, 0f) }

        /** OpenDRT's contrast belongs to the chosen look, so 0 is that look's own value. */
        private fun lookContrast(t: ToneLookSettings) = OpenDrt.preset(t.openDrt.look)[OpenDrtParam.TN_CON.ordinal]

        // Each side of 0 covers its own distance from the neutral value to the end of the range.
        private fun amount(value: Float, neutral: Float, p: OpenDrtParam) =
            if (value >= neutral) (value - neutral) / (p.max - neutral) else (value - neutral) / (neutral - p.min)

        private fun JpegOutputSettings.odrt(p: OpenDrtParam, v: Float, neutral: Float) = copy(toneLook = toneLook.copy(
            openDrt = toneLook.openDrt.with(p, neutral + v * if (v >= 0f) p.max - neutral else neutral - p.min)))
    }
}
