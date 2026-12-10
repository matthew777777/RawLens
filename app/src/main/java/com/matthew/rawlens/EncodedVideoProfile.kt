// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.MediaFormat

/**
 * Encoded Video record output profile: the final encode applied to developed
 * linear (WB/CCM/exposure-folded) sensor RGB before the YUV pack.
 *
 * All profiles share the front end (MHC demosaic, per-frame WB/CCM, LOG gain);
 * they differ only in the output transfer, gamut matrix, and container
 * signalling. The enum is the extension point for later work (further log curves, technical/creative LUTs): a new
 * profile adds a wire id, an encode branch in the two record shaders
 * (`vf_gradeyuv.comp`, `vf_mhcyuv.comp`), a CPU golden in [VfVideoGrade],
 * and container colors here.
 *
 * ACES applies a fitted filmic rendering followed by display gamma 2.4. Other
 * profiles encode the developed linear signal directly.
 */
enum class EncodedVideoProfile(
    /** Stable wire id carried in the grade params ([VfVideoGrade.packGrade] slot 17). */
    val wireId: Int,
    /** Short HUD label (right chip in Encoded Video mode). */
    val hudLabel: String,
    /** MP4 filename suffix (`_LOG` + HUD label). */
    val fileSuffix: String,
) {
    /** Ready-to-watch SDR: linear -> BT.709 OETF -> BT.709 YUV. Default. */
    BT709(0, "709", "_LOG709"),

    /** Flat log for later grading: linear sRGB -> S-Gamut3.Cine -> Sony S-Log3 -> BT.709 YUV. */
    SLOG3(1, "SLOG3", "_LOGSLOG3"),

    /** Ready-to-watch HDR: linear sRGB -> BT.2020 -> HLG OETF -> BT.2020 YUV. */
    HLG(2, "HLG", "_LOGHLG"),

    /** ACES fitted approximation -> Rec.709 / gamma 2.4. Baked look, not ACES data. */
    ACES(3, "ACES", "_LOGACES");

    /** Human-readable output description; HUD labels remain compact. */
    val description: String get() = when (this) {
        BT709 -> "BT.709"
        ACES -> "BT.709 / ACES fitted / gamma 2.4"
        SLOG3 -> "S-Gamut3.Cine / S-Log3"
        HLG -> "BT.2020 / HLG"
    }

    /** Container color signalling for the encoder format ([EncodedVideoProbe.Target]). */
    fun targetColors(): EncodedVideoProbe.Target =
        when (this) {
            BT709, SLOG3, ACES -> EncodedVideoProbe.Target(
                colorStandard = MediaFormat.COLOR_STANDARD_BT709,
                colorTransfer = MediaFormat.COLOR_TRANSFER_SDR_VIDEO,
                colorRange = MediaFormat.COLOR_RANGE_LIMITED,
            )
            HLG -> EncodedVideoProbe.Target(
                colorStandard = MediaFormat.COLOR_STANDARD_BT2020,
                colorTransfer = MediaFormat.COLOR_TRANSFER_HLG,
                colorRange = MediaFormat.COLOR_RANGE_LIMITED,
            )
        }

    /** True when [codec] at [hevcBitDepth] is 8-bit but this profile only records in 10-bit. */
    internal fun needs10Bit(codec: VideoCodec, hevcBitDepth: Int): Boolean =
        (this == SLOG3 || this == HLG) &&
            (codec == VideoCodec.H264 || (codec == VideoCodec.HEVC && hevcBitDepth == 8))

    /** Next profile in HUD cycle order (BT709 -> SLOG3 -> HLG -> ACES -> BT709). */
    fun next(): EncodedVideoProfile {
        val entries = entries
        return entries[(entries.indexOf(this) + 1) % entries.size]
    }

    companion object {
        /** Parses a persisted profile name; unknown/blank heals to [BT709]. */
        fun fromName(name: String?): EncodedVideoProfile =
            try {
                if (name.isNullOrBlank()) BT709 else valueOf(name)
            } catch (_: IllegalArgumentException) {
                BT709
            }

        /** Parses a wire id; unknown heals to [BT709]. */
        fun fromWireId(id: Int): EncodedVideoProfile =
            entries.firstOrNull { it.wireId == id } ?: BT709
    }
}
