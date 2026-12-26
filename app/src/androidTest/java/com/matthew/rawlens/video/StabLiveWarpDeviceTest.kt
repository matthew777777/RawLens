// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.util.Log
import android.hardware.HardwareBuffer
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The live stabilization warp without a camera: whole-pixel shifts must give back the very same
 * samples, in every ring buffer and again after it was rewritten (a texture cache holding the old
 * frame would show). The logged hash of a sub-pixel warp must not depend on
 * `debug.rawlens.stab_inplace` 0 (copy) or 1 (in place).
 *
 * Opt-in: `-e rawlensStabWarp true`.
 */
@RunWith(AndroidJUnit4::class)
class StabLiveWarpDeviceTest {
    @Test fun wholePixelShiftsKeepEverySample() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("rawlensStabWarp") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        fun spv(name: String) = context.assets.open("shaders/vf/$name.spv").use { it.readBytes() }
        VfVulkan.setRecordSessionNative(true, bakeLut = false, forGpuEncoder = false)
        try {
            check(VfVulkan.initNative(spv("vf_superpixel_linear")) == VfVulkan.OK)
            check(VfVulkan.setRecordDepthNative(false) == VfVulkan.OK)
            check(VfVulkan.initF16Native(spv("vf_superpixel_f16")) == VfVulkan.OK)
            check(VfVideoGrade.initGradeNative(spv("vf_videograde")) == VfVulkan.OK)
            check(VfVideoGrade.initGradeYuvNative(spv("vf_gradeyuv")) == VfVulkan.OK)
            check(VfVideoGrade.gradeLutUploadNative(VfVideoGrade.bakeLut(VfVideoGrade.DEFAULT_CONTRAST)) == VfVulkan.OK)
            for ((w, h) in listOf(3840 to 2160, 1920 to 1080, 2560 to 1440)) for (full in listOf(false, true)) oneSize(w, h, full, spv("vf_stablive"))
        } finally {
            VfVulkan.setRecordSessionNative(false, bakeLut = false, forGpuEncoder = false)
        }
    }

    /** [full] = 4:2:2 (APV, CineForm): a chroma row for every luma row. */
    private fun oneSize(w: Int, h: Int, full: Boolean, spv: ByteArray) {
        check(VfStabLive.initNative(spv, w, h, full422 = full, eightBit = false) == VfVulkan.OK)
        val mw = (w + 63) / 64 + 1
        val mh = (h + 63) / 64 + 1
        fun mesh(at: (Float, Float) -> Pair<Float, Float>) = FloatArray(mw * mh * 2).also { m ->
            for (y in 0 until mh) for (x in 0 until mw) at(x * 64f, y * 64f).let { m[2 * (y * mw + x)] = it.first; m[2 * (y * mw + x) + 1] = it.second }
        }
        // The whole frame: h rows of luma, then h/2 (4:2:2: h) rows of U,V pairs. A 4:2:2 frame is filled and
        // read as a 4:2:0 one of the same bytes, 4/3 as high.
        val rows = if (full) h * 4 / 3 else h
        val chromaRows = if (full) h else h / 2
        fun all(b: HardwareBuffer): ShortArray {
            val bytes = ByteBuffer.allocateDirect(w * rows * 3).order(ByteOrder.LITTLE_ENDIAN)
            fun from(at: Int) = (bytes.duplicate().position(at) as ByteBuffer).slice()
            check(VfEglImport.copyP010ToCodec(b, from(0), w * 2, from(w * rows * 2), w * 2, 4, from(w * rows * 2 + 2), w * 2, 4, w, rows, w * 2, w * 2) == 0)
            return ShortArray(w * rows * 3 / 2).also { bytes.asShortBuffer().get(it) }
        }
        var slot = 0
        fun warp(from: HardwareBuffer, to: HardwareBuffer, m: FloatArray): Int {
            val fd = VfStabLive.submitNative(from, to, w * 2, w * (if (full) 4 else 2), null, m, slot++ % 3)
            check(fd >= 0) { "warp $fd" }
            check(VfEglImport.awaitSyncFd(fd, 2_000)); VfEglImport.closeSyncFd(fd)
            return fd
        }
        val (dims, params) = VfVideoGrade.packGrade(intArrayOf(w, rows), floatArrayOf(0.9f, 0.6f, 0.6f, 0.3f),
            VfVideoGrade.IDENTITY_CCM, 0f, false, profile = EncodedVideoProfile.BT709)
        fun frame() = checkNotNull(if (full) VfEglImport.createLinearP210(w, h) else VfEglImport.createLinearP010(w, h))
        val ring = List(3) { frame() }
        val out = frame()
        val ramp = HardwareBuffer.create(64, 64, HardwareBuffer.RGBA_FP16, 1, HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
            HardwareBuffer.USAGE_GPU_COLOR_OUTPUT or HardwareBuffer.USAGE_CPU_WRITE_OFTEN)
        try {
            var hash = 0
            for (round in 0 until 9) {
                val src = ring[round % 3]
                check(VfEglImport.fillHalfGradient(ramp, 64, 64, 7 + 5 * round) > 0)
                repeat(2) { check(VfVideoGrade.gradeYuvBlockingNative(ramp, src, dims, intArrayOf(64, 64), params, intArrayOf(w * 2, w * 2, w, rows), 0, 1) == VfVulkan.OK) }
                val a = all(src)
                val (dx, dy) = listOf(0 to 0, 6 to -4, -10 to 8)[round / 3]
                warp(src, out, mesh { x, y -> x + dx to y + dy })
                val b = all(out)
                var worst = 0
                for (y in 16 until h - 16) for (x in 16 until w - 16)
                    worst = maxOf(worst, abs((b[y * w + x].toInt() and 0xffff) - (a[(y + dy) * w + x + dx].toInt() and 0xffff)))
                for (y in 8 until chromaRows - 8) for (x in 16 until w - 16)
                    worst = maxOf(worst, abs((b[(h + y) * w + x].toInt() and 0xffff) - (a[(h + y + (if (full) dy else dy / 2)) * w + x + dx].toInt() and 0xffff)))
                assertTrue("${w}x$h 4:2:${if (full) 2 else 0} round $round: off by ${worst shr 6} codes", worst == 0)
                warp(src, out, mesh { x, y -> x + 3.3f * sin(y / 200f) + 0.27f to y + 2.1f * sin(x / 300f) - 0.61f })
                hash = 31 * hash + all(out).contentHashCode()
            }
            // Its GPU time shows in the log line "live stab gpu".
            if (InstrumentationRegistry.getArguments().getString("bench") == "true") {
                val m = mesh { x, y -> x + 3.3f * sin(y / 200f) + 0.27f to y + 2.1f * sin(x / 300f) - 0.61f }
                repeat(250) { warp(ring[it % 3], out, m) }
            }
            Log.i("StabLiveWarpTest", "RESULT ${w}x$h 4:2:${if (full) 2 else 0} exact, sub-pixel hash $hash")
        } finally {
            ring.forEach { it.close() }; out.close(); ramp.close()
        }
    }
}
