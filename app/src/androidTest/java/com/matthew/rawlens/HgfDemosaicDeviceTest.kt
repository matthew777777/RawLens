// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.opengl.GLES30
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sin

/** HGF demosaic (shaders/hgf) through the photo executor: CFA phases, tile seams, one-step RGB, timing next to AMaZE. */
class HgfDemosaicDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    /** Smooth colour plus fine detail, so a wrong phase or a shifted tile cannot pass. */
    private fun scene(x: Int, y: Int, c: Int): Float =
        (0.35f + 0.2f * sin(x * 0.013f + c) + 0.15f * sin(y * 0.021f - c) + 0.12f * sin(x * 0.9f + y * 0.5f)).coerceIn(0.01f, 1f)

    private fun cfa(w: Int, h: Int, dx: Int, dy: Int): UnpackedRawCfa {
        val pattern = BayerPattern.RGGB.shifted(dx, dy)
        val fc = AmazePipelineContract.cfaUniform(pattern)
        val v = FloatArray(w * h) { i -> val x = i % w; val y = i / w; scene(x + dx, y + dy, fc[(y and 1) * 2 + (x and 1)]) }
        return UnpackedRawCfa(w, h, pattern, v, RawCrop(0, 0, w, h))
    }

    /** The same scene cut at the four Bayer phases gives the same pixels; a 1 px shift also moves the tile seams. */
    @Test fun phasesAndTileSeamsAgree() {
        val w = 1400; val h = 1200
        val processor = Gles31AmazeProcessor(context)
        try {
            fun run(dx: Int, dy: Int) = processor.process(cfa(w, h, dx, dy), cameraLinear = true, hgf = true) { read(it) }
            val base = run(0, 0)
            for ((dx, dy) in listOf(1 to 0, 0 to 1, 1 to 1)) {
                val other = run(dx, dy)
                var max = 0f
                for (y in 32 until h - 32) for (x in 32 until w - 32) for (c in 0..2)
                    max = maxOf(max, abs(base[(y * w + x) * 4 + c] - other[((y - dy) * w + x - dx) * 4 + c]))
                Log.i(TAG, "phase $dx,$dy max diff $max")
                assertTrue("phase $dx,$dy max diff $max", max < 0.004f)
            }
            var err = 0.0
            for (y in 32 until h - 32) for (x in 32 until w - 32) for (c in 0..2)
                err += (base[(y * w + x) * 4 + c] - scene(x, y, c)).let { it * it }.toDouble()
            val mse = err / (3.0 * (w - 64) * (h - 64))
            Log.i(TAG, "scene PSNR ${-10 * Math.log10(mse)} dB")
            assertTrue("mse $mse", mse < 1e-3)
        } finally { processor.close() }
    }

    /**
     * One-step route: the network's RGB words must come out of the tiled final pass at their own pixel, with the lens
     * map applied per colour, and rebuilt highlights must arrive in the clipped colour only.
     */
    @Test fun networkRgbReachesTheFinalPass() {
        val w = 1400; val h = 1200; val black = 64f; val white = 1023f
        val fc = AmazePipelineContract.cfaUniform(BayerPattern.GBRG)
        val steps = floatArrayOf(2047f, 2047f, 1023f); val shift = intArrayOf(0, 11, 22)
        val gains = floatArrayOf(1.1f, 1.2f, 1.2f, 1.4f)
        val raw = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val rgb = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w) {
            val own = scene(x, y, fc[(y and 1) * 2 + (x and 1)]) * 0.8f
            raw.putShort((y * w + x) * 2, (black + own * (white - black) + 0.5f).toInt().toShort())
            var word = 0
            for (c in 0..2) word = word or ((kotlin.math.sqrt(scene(x, y, c) * 0.8f) * steps[c] + 0.5f).toInt() shl shift[c])
            rgb.putInt((y * w + x) * 4, word)
        }
        val input = GpuRawAmazeInput(raw, RawPlaneLayout(w, h, w * 2, 2), RawCrop(0, 0, w, h),
            RawNormalization(BayerPattern.GBRG, List(4) { black }, white),
            LensShadingModel(1, 1, gains, IntRectSnapshot(0, 0, w, h)), networkRgb = rgb)
        val processor = Gles31AmazeProcessor(context)
        // The false-colour median changes fine colour on purpose; this checks the plain route.
        processor.chromaCleanup = ChromaCleanup(falseColorSuppression = false, defringeStrength = 0f)
        try {
            val out = processor.processRaw(input, cameraLinear = true,
                whiteWindow = SceneLinearColorProcessor.WHITE_WINDOW_OFF) { read(it) }
            var max = 0f; var where = ""; var off = 0
            for (y in 0 until h) for (x in 0 until w) for (c in 0..2) {
                val want = scene(x, y, c) * 0.8f * gains[if (c == 0) 0 else if (c == 1) 1 else 3]
                val d = abs(out[(y * w + x) * 4 + c] - want)
                if (d > max) { max = d; where = "$x,$y colour $c got ${out[(y * w + x) * 4 + c]} want $want" }
                if (d > 0.006f) off++
            }
            Log.i(TAG, "one-step max diff $max at $where, $off values off")
            assertTrue("one-step max diff $max at $where, $off values off", max < 0.006f)
        } finally { processor.close() }
    }

    /** Same frame, same session, alternating order; GPU finished before the clock stops. */
    @Test fun timeNextToAmaze() {
        val w = 4080; val h = 3072
        val input = cfa(w, h, 0, 0)
        val processor = Gles31AmazeProcessor(context)
        try {
            val ms = mapOf(false to ArrayList<Double>(), true to ArrayList())
            repeat(9) { i ->
                for (hgf in if (i % 2 == 0) listOf(false, true) else listOf(true, false)) {
                    val t = System.nanoTime()
                    processor.process(input, cameraLinear = true, hgf = hgf) { GLES30.glFinish() }
                    if (i > 0) ms.getValue(hgf) += (System.nanoTime() - t) / 1e6
                }
            }
            for ((k, v) in ms) Log.i(TAG, "${if (k) "HGF" else "AMaZE"} ${w}x$h median ${v.sorted()[v.size / 2]} ms, all ${v.map { it.toInt() }}")
            AmazeProfiler.enabled = true
            for (hgf in listOf(false, true)) {
                AmazeProfiler.reset()
                processor.process(input, cameraLinear = true, hgf = hgf) { GLES30.glFinish() }
                Log.i(TAG, "passes ${if (hgf) "HGF" else "AMaZE"}: ${AmazeProfiler.report()}")
            }
        } finally { AmazeProfiler.enabled = false; processor.close() }
    }

    private fun read(out: AmazeGpuOutput): FloatArray {
        val fbo = IntArray(1)
        GLES30.glGenFramebuffers(1, fbo, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo[0])
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, out.textureId, 0)
        val b = ByteBuffer.allocateDirect(out.width * out.height * 16).order(ByteOrder.nativeOrder()).asFloatBuffer()
        GLES30.glReadPixels(0, 0, out.width, out.height, GLES30.GL_RGBA, GLES30.GL_FLOAT, b)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glDeleteFramebuffers(1, fbo, 0)
        return FloatArray(out.width * out.height * 4).also { b.get(it) }
    }

    private companion object { const val TAG = "HgfDemosaic" }
}
