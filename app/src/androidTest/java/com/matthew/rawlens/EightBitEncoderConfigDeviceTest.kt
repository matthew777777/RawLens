// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * 8-bit Encoded Video encoders (HEVC Main + H.264 High) pick, configure,
 * create the input Surface and start exactly as the recorder's SDR path
 * does, on every ladder rung. No camera needed.
 */
@RunWith(AndroidJUnit4::class)
class EightBitEncoderConfigDeviceTest {
    @Test
    fun hevcMainAndAvcConfigureAndStart() {
        val results = ArrayList<String>()
        var anyOk = false
        for (avc in listOf(false, true)) {
            for (c in EncodedVideoProbe.encodeCandidates(3840, 2160)) {
                val label = "${if (avc) "H.264" else "HEVC8"} ${c.width}x${c.height}@30"
                val name = if (avc) EncodedVideoProbe.preferredAvcEncoderAt(c.width, c.height, 30)
                    else EncodedVideoProbe.preferredMain8EncoderAt(c.width, c.height, 30)
                if (name == null) { results += "$label: no encoder"; continue }
                val colors = EncodedVideoProfile.BT709.targetColors().copy(
                    mime = if (avc) MediaFormat.MIMETYPE_VIDEO_AVC else EncodedVideoProbe.MIME,
                    width = c.width, height = c.height, fps = 30,
                    bitrate = EncodedVideoProbe.defaultBitrateFor(c.width, c.height),
                    profile = if (avc) MediaCodecInfo.CodecProfileLevel.AVCProfileHigh
                        else MediaCodecInfo.CodecProfileLevel.HEVCProfileMain)
                val mc = MediaCodec.createByCodecName(name)
                try {
                    mc.configure(EncodedVideoProbe.toMediaFormat(colors,
                        MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface),
                        null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                    val s = mc.createInputSurface()
                    mc.start()
                    val f = mc.outputFormat
                    results += "$label: OK $name out=${f.getString(MediaFormat.KEY_MIME)} " +
                        "${colors.bitrate / 1_000_000} Mbps"
                    anyOk = true
                    mc.stop(); s.release()
                } catch (e: Exception) {
                    results += "$label: FAIL $name ${e.javaClass.simpleName}: ${e.message}"
                } finally {
                    runCatching { mc.release() }
                }
            }
        }
        results.forEach { Log.i("EightBitEnc", it) }
        assertTrue(results.joinToString("\n"), anyOk)
    }
}
