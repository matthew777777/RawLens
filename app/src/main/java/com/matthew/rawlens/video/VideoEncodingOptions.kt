// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.SharedPreferences
import android.hardware.DataSpace
import android.media.MediaCodecInfo
import android.media.MediaFormat
import androidx.annotation.RequiresApi

/** H.264 only: what HEVC calls Main and Main 10 is its bit depth setting. */
internal enum class AvcProfile(val label: String, val codecProfile: Int) {
    HIGH("High", MediaCodecInfo.CodecProfileLevel.AVCProfileHigh),
    MAIN("Main", MediaCodecInfo.CodecProfileLevel.AVCProfileMain),
}

/** Settings of the phone's HEVC and H.264 encoder that a take keeps from start to end. */
internal data class VideoEncodingOptions(
    /** Frames keep the time the sensor took them; false = evenly spaced. Every codec. */
    val realTiming: Boolean = false,
    /** The GPU writes the encoder's own pictures, on every phone whose encoder passes the test; false = always copy. */
    val direct: Boolean = true,
    /** Seconds between frames that stand on their own; 0 = every frame. */
    val keyFrameS: Float = EncodedVideoProbe.I_FRAME_INTERVAL_S.toFloat(),
    val avcProfile: AvcProfile = AvcProfile.HIGH,
    val fullRange: Boolean = false,
) {
    val colorRange get() = if (fullRange) MediaFormat.COLOR_RANGE_FULL else MediaFormat.COLOR_RANGE_LIMITED

    companion object {
        const val KEY_REAL_TIMING = "video_real_timing"
        const val KEY_DIRECT = "video_direct_to_encoder"
        const val KEY_KEY_FRAME_S = "video_key_frame_s"
        const val KEY_AVC_PROFILE = "video_h264_profile"
        const val KEY_FULL_RANGE = "video_full_range"
        const val KEY_FRAME_MAX_S = 60f

        /** "2.50" -> "2.5", "1.00" -> "1". */
        fun keyFrameNumber(seconds: Float): String =
            java.math.BigDecimal(seconds.toString()).stripTrailingZeros().toPlainString()

        fun keyFrameLabel(seconds: Float) = when (seconds) {
            0f -> "Every frame"
            1f -> "1 second"
            else -> "${keyFrameNumber(seconds)} seconds"
        }

        /** What was typed, to a hundredth of a second and at most [KEY_FRAME_MAX_S]; null = not a number. Takes "0,5" too. */
        fun parseKeyFrame(text: String): Float? = text.trim().replace(',', '.').toFloatOrNull()
            ?.takeIf { it.isFinite() && it >= 0f }?.let { Math.round(minOf(it, KEY_FRAME_MAX_S) * 100f) / 100f }

        fun load(p: SharedPreferences): VideoEncodingOptions {
            val d = VideoEncodingOptions()
            return VideoEncodingOptions(
                p.getBoolean(KEY_REAL_TIMING, d.realTiming),
                p.getBoolean(KEY_DIRECT, d.direct),
                p.getFloat(KEY_KEY_FRAME_S, d.keyFrameS).takeIf { it in 0f..KEY_FRAME_MAX_S } ?: d.keyFrameS,
                AvcProfile.entries.firstOrNull { it.name == p.getString(KEY_AVC_PROFILE, null) } ?: d.avcProfile,
                p.getBoolean(KEY_FULL_RANGE, d.fullRange))
        }

        /** What a full-range picture for the encoder is tagged with. */
        @RequiresApi(33)
        fun fullRangeSpace(profile: EncodedVideoProfile): Int =
            if (profile == EncodedVideoProfile.HLG)
                DataSpace.pack(DataSpace.STANDARD_BT2020, DataSpace.TRANSFER_HLG, DataSpace.RANGE_FULL)
            else DataSpace.pack(DataSpace.STANDARD_BT709, DataSpace.TRANSFER_SMPTE_170M, DataSpace.RANGE_FULL)

        /** File time of the frame the sensor took [elapsedNs] into the take; [slot] is its place on the even grid. */
        fun framePtsUs(realTiming: Boolean, elapsedNs: Long, slot: Long, fps: Int): Long =
            if (realTiming) elapsedNs / 1000L else EncodedVideoRecorder.constantPtsUs(slot, fps)

        /** The file times [framePtsUs] gave the frames of a finished take. */
        fun framePtsUs(realTiming: Boolean, sensorNs: LongArray, originNs: Long, fps: Int): LongArray {
            var slot = -1L
            return LongArray(sensorNs.size) { i ->
                val elapsed = maxOf(0L, sensorNs[i] - originNs)
                slot = EncodedVideoRecorder.nextGridIndex(slot, elapsed, fps)
                framePtsUs(realTiming, elapsed, slot, fps)
            }
        }

        /** Index of the time in the rising list [times] closest to [ptsUs]. */
        fun nearest(times: LongArray, ptsUs: Long): Int {
            require(times.isNotEmpty()) { "no frames" }
            val at = times.binarySearch(ptsUs)
            if (at >= 0) return at
            val after = -at - 1
            return when {
                after == 0 -> 0
                after == times.size -> times.size - 1
                times[after] - ptsUs < ptsUs - times[after - 1] -> after
                else -> after - 1
            }
        }
    }
}
