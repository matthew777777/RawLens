// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.rawlens.srpipeline.SrpBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Random
import java.util.stream.IntStream
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Does LK-R Lite v2 keep the colours on this phone's graphics chip? An Adreno 650 once gave green at a tenth, so whole
 * photos came out pink. The burst is made here, so the right colours are known. Runs only with `-e lkrColour true`.
 */
class LkrColourDeviceTest {
    private class Scene(val name: String, val light: Float, val a: Float, val b: Float, val tolerance: Double)

    /** Sensor colour of the scene at a place, before noise: patches of different colour with texture on them. */
    private fun colour(x: Float, y: Float, c: Int): Float {
        val patch = ((x / 97f).toInt() * 7 + (y / 83f).toInt() * 13) % 9
        val tint = TINTS[patch * 3 + c]
        val texture = 1f + 0.25f * sin(x * 0.9f + y * 0.35f) + 0.2f * sin(y * 0.11f - x * 0.05f)
        return tint * texture / WB[c]
    }

    private fun burst(s: Scene): List<ByteBuffer> = List(FRAMES) { k ->
        val shift = Random(k * 31L)
        val dx = if (k == 0) 0f else shift.nextFloat() * 5f - 2.5f
        val dy = if (k == 0) 0f else shift.nextFloat() * 5f - 2.5f
        HdrPlusVulkan.allocBuffer(SIZE.toLong() * SIZE * 2).order(ByteOrder.nativeOrder()).also { buffer ->
            val out = buffer.asShortBuffer()
            IntStream.range(0, SIZE).parallel().forEach { y ->
                val random = Random(k * 100_003L + y)
                for (x in 0 until SIZE) {
                    val v = s.light * colour(x + dx, y + dy, CFA[(y and 1) * 2 + (x and 1)])
                    val noisy = v + random.nextGaussian().toFloat() * sqrt(s.a * v + s.b)
                    out.put(y * SIZE + x, (BLACK + noisy * (WHITE - BLACK)).roundToInt().coerceIn(0, WHITE).toShort())
                }
            }
        }
    }

    @Test fun coloursStay() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("lkrColour") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        Log.i(TAG, "PHONE ${Build.MODEL} api=${Build.VERSION.SDK_INT} ${Build.HARDWARE} ${Build.BOARD}")
        LkrBridge.nativeSetCacheDir(context.codeCacheDir.absolutePath)
        LkrMerge.configureV2(context)
        val bad = ArrayList<String>()
        for (s in listOf(Scene("day", 0.5f, 2e-4f, 1e-6f, 0.03), Scene("night", 0.05f, 3e-3f, 2e-5f, 0.06))) {
            val frames = burst(s)
            try {
                for (scale in 1..2) check(s, scale, frames, bad)
            } finally { frames.forEach { runCatching { HdrPlusVulkan.freeBuffer(it) } } }
        }
        // The merge repairs a broken tile by itself; that must not hide a broken chip.
        val file = java.io.File(context.cacheDir, "lkr-colour.txt")
        val reader = ProcessBuilder("logcat", "-d", "-v", "brief", "-s", "RawLensLkr:*", "LkrV2:*").redirectErrorStream(true).redirectOutput(file).start()
        if (!reader.waitFor(5, java.util.concurrent.TimeUnit.SECONDS)) reader.destroyForcibly()
        val log = file.readLines()
        log.filter { "solve colour" in it || "declined" in it || "refuses" in it || "failed" in it || "device" in it.lowercase() }.distinct().take(12).forEach { Log.i(TAG, "LOG $it") }
        if (log.any { "BROKEN" in it }) bad += "solve colour BROKEN"
        Log.i(TAG, "RESULT ${bad.ifEmpty { listOf("colours ok") }}")
        assertTrue("wrong colours: $bad", bad.isEmpty())
    }

    /**
     * Which step breaks the colours? One process per method (`--use-orchestrator`), because the switches are read once:
     * only the switches differ, the frames are the same. `-e lkrParts true`.
     */
    private fun part(name: String, vararg switches: Pair<String, String>, v2: Boolean = true, scale: Int = 1) {
        assumeTrue(InstrumentationRegistry.getArguments().getString("lkrParts") == "true")
        switches.forEach { (k, v) -> android.system.Os.setenv(k, v, true) }
        android.system.Os.setenv("LKRV2_RES_LOG", "1", true)
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        LkrBridge.nativeSetCacheDir(context.codeCacheDir.absolutePath)
        if (v2) LkrMerge.configureV2(context)
        val s = Scene(name, 0.5f, 2e-4f, 1e-6f, 0.03)
        val frames = burst(s)
        try { check(s, scale, frames, ArrayList()) } finally { frames.forEach { runCatching { HdrPlusVulkan.freeBuffer(it) } } }
        val file = java.io.File(context.cacheDir, "lkr-part.txt")
        val reader = ProcessBuilder("logcat", "-d", "-v", "brief", "--pid=${android.os.Process.myPid()}", "-s", "RawLensLkr:*", "LkrV2:*")
            .redirectErrorStream(true).redirectOutput(file).start()
        if (!reader.waitFor(5, java.util.concurrent.TimeUnit.SECONDS)) reader.destroyForcibly()
        file.readLines().filter { "solve colour" in it || "check failed" in it || "refuses" in it || "res" in it.lowercase() && "LkrV2" in it }
            .distinct().take(8).forEach { Log.i(TAG, "PART $name: ${it.substringAfter("): ")}") }
    }

    @Test fun merge1x() = part("v2")
    @Test fun merge2x() = part("v2", scale = 2)
    @Test fun lite1x() = part("lite", v2 = false)
    @Test fun lite2x() = part("lite", v2 = false, scale = 2)
    @Test fun noTextures2x() = part("no textures", "LKRV2_TEX" to "0", scale = 2)

    private fun check(s: Scene, scale: Int, frames: List<ByteBuffer>, bad: MutableList<String>) {
        val stats = FloatArray(LkrBridge.STATS_SIZE)
        val from = SystemClock.elapsedRealtime()
        val rgb = LkrBridge.nativeMerge(frames.toTypedArray(), SIZE, SIZE, SIZE, CFA, FloatArray(4) { BLACK.toFloat() }, WHITE.toFloat(), WB,
            scale, 0, LkrMerge.Settings().overlap, null, false, stats, null, 0, 0)
        val ms = SystemClock.elapsedRealtime() - from
        val name = "${s.name} ${scale}x"
        if (rgb == null) { Log.w(TAG, "$name gave nothing"); bad += "$name gave nothing"; return }
        try {
            val out = rgb.order(ByteOrder.nativeOrder()).asFloatBuffer()
            val w = stats[LkrBridge.STAT_OUT_W].toInt()
            val cells = SIZE / CELL
            val got = DoubleArray(cells * cells * 3); val want = DoubleArray(cells * cells * 3)
            var broken = 0
            for (y in 0 until SIZE) for (x in 0 until SIZE) for (c in 0..2) {
                val cell = (y / CELL * cells + x / CELL) * 3 + c
                want[cell] += (s.light * colour(x.toFloat(), y.toFloat(), c)).toDouble()
                for (j in 0 until scale) for (i in 0 until scale) {
                    val v = out.get(((y * scale + j) * w + x * scale + i) * 3 + c)
                    if (v.isFinite()) got[cell] += v.toDouble() / (scale * scale) else broken++
                }
            }
            val ratio = DoubleArray(3) { c -> (0 until cells * cells).sumOf { got[it * 3 + c] } / (0 until cells * cells).sumOf { want[it * 3 + c] } }
            // Against the light of the scene, not the patch: noise in a nearly black patch is not a colour error.
            val worst = (0 until cells * cells * 3).maxOf { abs(got[it] - want[it]) } / (s.light * CELL * CELL)
            Log.i(TAG, "%s R=%.4f G=%.4f B=%.4f of the right colour, worst %dpx cell %.1f%%, not a number %d, %d ms".format(
                name, ratio[0], ratio[1], ratio[2], CELL, worst * 100, broken, ms))
            if (broken > 0) bad += "$name: $broken values are not numbers"
            if (ratio.any { abs(it - 1.0) > s.tolerance }) bad += "$name: " + ratio.joinToString { "%.3f".format(it) }
            if (worst > 6 * s.tolerance) bad += "$name: one cell is off by %.0f%%".format(worst * 100)
        } finally { SrpBridge.nativeFreeDirect(rgb) }
    }

    private companion object {
        const val TAG = "LkrColour"
        const val SIZE = 832
        const val CELL = 32
        const val FRAMES = 16
        const val BLACK = 64
        const val WHITE = 1023
        val CFA = intArrayOf(0, 1, 1, 2)
        val WB = floatArrayOf(2f, 1f, 1.7f)
        /** Nine patches, R G B: grey, skin, leaf, sky, red, yellow, purple, dark, white. */
        val TINTS = floatArrayOf(.4f, .4f, .4f, .7f, .5f, .4f, .2f, .4f, .15f, .3f, .5f, .8f, .8f, .15f, .12f,
            .8f, .7f, .1f, .45f, .2f, .5f, .08f, .08f, .08f, .9f, .9f, .9f)
    }
}
