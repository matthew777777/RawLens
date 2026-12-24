package com.matthew.rawlens

import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Our Vulkan APV encoder speed (Firebase Test Lab / any phone): 4K P010,
 * noisy + smooth content, QP 20 (High) and 14 (Very high), one encoder and
 * two in parallel (the recorder runs 2). Logcat tag ApvVkSpeed.
 */
@RunWith(AndroidJUnit4::class)
class ApvVulkanSpeedDeviceTest {
    private val tag = "ApvVkSpeed"
    private val w = 3840
    private val h = 2160
    private val frames = 120

    @Test
    fun vulkanApv4k() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        Log.i(tag, "device ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} sdk=${Build.VERSION.SDK_INT}")
        for (noisy in listOf(true, false)) {
            val inputs = List(4) { i -> makeInput(i, noisy) }
            parity(ctx, inputs, noisy)
            for (zeroCopy in listOf(false, true)) for (qp in listOf(20, 14)) {
                for (parallel in listOf(1, 2)) {
                    runCatching { run(ctx, inputs, qp, parallel, noisy, zeroCopy) }
                        .onFailure { Log.w(tag, "FAILED qp=$qp par=$parallel noisy=$noisy zc=$zeroCopy: ${it.message}") }
                }
            }
            // Recorder behaviour: preset QP as the floor, preset bpp as the per-frame cap.
            if (noisy) for (preset in listOf(ApvVideoEncoder.Quality.HIGH, ApvVideoEncoder.Quality.STANDARD)) {
                for (parallel in listOf(1, 2)) {
                    runCatching { run(ctx, inputs, preset.qp, parallel, noisy, zeroCopy = true, preset = preset) }
                        .onFailure { Log.w(tag, "FAILED rate ${preset.name} par=$parallel: ${it.message}") }
                }
            }
            inputs.forEach { it.close() }
        }
    }

    /** Zero-copy input must give the same bytes as the CPU upload path, every input. */
    private fun parity(ctx: android.content.Context, inputs: List<android.hardware.HardwareBuffer>, noisy: Boolean) {
        val e = ApvVideoEncoder.open(ctx, w, h)
        val a = e.newOutputBuffer(); val b = e.newOutputBuffer()
        var same = 0
        for ((i, input) in inputs.withIndex()) {
            e.setZeroCopyInput(false)
            val na = e.encode(input, w * 2, w * 2, 20, a)
            e.setZeroCopyInput(true)
            val nb = e.encode(input, w * 2, w * 2, 20, b)
            val eq = na > 0 && na == nb && a.duplicate().apply { limit(na) } == b.duplicate().apply { limit(nb) }
            if (eq) same++ else Log.w(tag, "PARITY MISMATCH input=$i upload=$na zeroCopy=$nb")
        }
        Log.i(tag, "PARITY ${if (noisy) "noisy" else "smooth"}: $same/${inputs.size} identical (upload vs zero-copy)")
        org.junit.Assert.assertEquals("zero-copy == upload bytes", inputs.size, same)
        e.close()
    }

    private fun run(ctx: android.content.Context, inputs: List<android.hardware.HardwareBuffer>,
                    qp: Int, parallel: Int, noisy: Boolean, zeroCopy: Boolean,
                    preset: ApvVideoEncoder.Quality? = null) {
        val rate = preset?.let { ApvRateControl(it.qp, ApvRateControl.budget(it.bpp, w, h)) }
        val encs = List(parallel) { ApvVideoEncoder.open(ctx, w, h).also { it.setZeroCopyInput(zeroCopy) } }
        val outs = encs.map { it.newOutputBuffer() }
        // Warm-up (pipelines, first-use clocks).
        encs.forEachIndexed { i, e ->
            val n = e.encode(inputs[0], w * 2, w * 2, rate?.nextQp() ?: qp, outs[i])
            if (n > 0) rate?.onFrame(rate.nextQp(), n)
        }
        encs.forEach { it.times() }  // reset the stats window after warm-up
        var bytes = 0L
        var maxBytes = 0
        var bad = 0
        val t0 = SystemClock.elapsedRealtimeNanos()
        val threads = encs.mapIndexed { i, e ->
            Thread {
                var f = i
                while (f < frames) {
                    val q = rate?.nextQp() ?: qp
                    val n = e.encode(inputs[f % inputs.size], w * 2, w * 2, q, outs[i])
                    if (n > 0) rate?.onFrame(q, n)
                    synchronized(this) { if (n > 0) { bytes += n; maxBytes = maxOf(maxBytes, n) } else bad++ }
                    f += parallel
                }
            }.apply { start() }
        }
        threads.forEach { it.join() }
        val ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
        val t = encs[0].times()
        val mode = if (preset != null) "rate ${preset.name} qp>=$qp cap=${rate!!.budgetBytes / 1024}KiB endQp=${rate.nextQp()} max=${maxBytes / 1024}KiB"
            else "qp=$qp"
        Log.i(tag, "RESULT 4K ${if (noisy) "noisy" else "smooth"} ${if (zeroCopy) "zero-copy" else "upload"} $mode encoders=$parallel " +
            "${"%.1f".format(frames * 1000.0 / ms)} fps (${"%.1f".format(ms / frames)} ms/frame wall) " +
            "gpuMs=${"%.1f".format(t[0])} encMs=${"%.1f".format(t[1])} " +
            "avg=${bytes / maxOf(1, frames - bad) / 1024} KiB -> ${"%.0f".format(bytes * 8.0 * 30 / frames / 1e6)} Mbps@30 bad=$bad")
        encs.forEach { it.close() }
    }

    /** Linear P010 BLOB: noisy texture (sensor-like) or a smooth gradient. */
    private fun makeInput(i: Int, noisy: Boolean): android.hardware.HardwareBuffer {
        val hb = checkNotNull(VfEglImport.createLinearP010(w, h)) { "P010 alloc" }
        val size = w * h * 3
        val buf = ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN)
        val sb = buf.asShortBuffer()
        var r = 12345 + i * 7919
        val n = size / 2
        for (k in 0 until n) {
            val x = k % w
            val y = k / w
            val base = if (k < w * h) ((x + y + i * 16) * 1023 / (w + h)) else 512 + ((x - y) shr 4)
            var v = base
            if (noisy) {
                r = r * 1103515245 + 12345
                v += ((r ushr 20) and 127) - 64
            }
            sb.put(k, ((v.coerceIn(0, 1023)) shl 6).toShort())
        }
        check(VfEglImport.blitBytesToBlob(hb, buf, size) == 0) { "blit failed" }
        return hb
    }
}
