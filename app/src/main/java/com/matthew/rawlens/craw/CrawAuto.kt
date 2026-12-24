// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.os.Build
import android.os.Process
import android.util.Log
import kotlin.math.roundToInt

/**
 * CRAW Auto: the lossless codec with the smallest files that this phone records in time.
 * Low-end phones ([lowEnd]) always record CRAW Live. The others are measured once per
 * app start while Auto is selected, about 0.75 s in the background, and use CRAW Dense
 * wherever it fits: mid-range phones at 30 fps, faster ones at 60 fps too.
 */
internal object CrawAuto {
    private const val TAG = "CrawAuto"
    /** "id,MP/s,...;id,MP/s,...": the last [HISTORY] measurements. */
    private const val KEY_SPEEDS = "craw_auto_speeds_v2"
    private const val START_DELAY_MS = 4_000L
    private const val HISTORY = 5

    /** Recorder worker count for the codec Auto may pick (Dense): the speeds must describe the take that uses them. */
    private val WORKERS: Int
        get() = RawVideoPerformance.workers(30, Runtime.getRuntime().availableProcessors(), CrawWriter.CODEC_DENSE)

    /** Too few fast cores for Dense next to the camera, or a chip known for it: decided by the CRAW library. */
    private val lowEnd: Boolean by lazy {
        CrawWriter.available && CrawWriter.lowEndPhone(if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE)
    }

    @Volatile private var speeds: DoubleArray? = null
    private var started = false

    /** [delayMs]: at app start, let the camera open first. [busy] = a take is running: measure after it. */
    @Synchronized
    fun measure(context: Context, delayMs: Long = START_DELAY_MS, busy: () -> Boolean) {
        if (started || !CrawWriter.available || lowEnd) return
        started = true
        val prefs = context.applicationContext.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
        val history = parseHistory(prefs.getString(KEY_SPEEDS, null))
        speeds = fastest(history)
        Thread({
            try {
                Thread.sleep(delayMs)
                if (busy()) {
                    synchronized(this) { started = false }
                    return@Thread
                }
                // The encode workers' priority; the measuring threads inherit it.
                Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY)
                val measured = parse(CrawWriter.measureSpeeds(WORKERS).joinToString(",")) ?: return@Thread
                val recent = (history + measured).takeLast(HISTORY)
                speeds = fastest(recent)
                prefs.edit().putString(KEY_SPEEDS, recent.joinToString(";") { it.joinToString(",") }).apply()
                Log.i(TAG, describe() ?: "no result")
            } catch (e: Exception) {
                Log.w(TAG, "codec speed measurement failed", e)
            }
        }, "CrawAutoMeasure").start()
    }

    /** The codec for a take of [width] x [height] sensor samples at [fps]. */
    fun choose(width: Int, height: Int, fps: Int): Int {
        if (lowEnd) return CrawWriter.CODEC_LIVE
        val known = speeds ?: return CrawWriter.CODEC_LIVE
        return CrawWriter.chooseCodec(known, width, height, fps.toDouble())
            .takeIf { it in CrawWriter.recordingCodecs } ?: CrawWriter.CODEC_LIVE
    }

    /** "CRAW Live 1500 MP/s, CRAW Dense 700 MP/s", or null before the first measurement. */
    fun describe(): String? = if (lowEnd) "always CRAW Live" else speeds?.toList()?.chunked(2)
        ?.joinToString(", ") { (id, rate) -> "${CrawWriter.codecDisplayName(id.toInt())} ${rate.roundToInt()} MP/s" }

    /**
     * The best recent speed per codec: the camera and other apps slow single measurements
     * down by a third. Old results drop out, so one lucky run does not count forever.
     */
    internal fun fastest(history: List<DoubleArray>): DoubleArray? {
        val latest = history.lastOrNull() ?: return null
        val all = history.flatMap { it.toList().chunked(2) }
        return latest.toList().chunked(2)
            .flatMap { (id, _) -> listOf(id, all.filter { it[0] == id }.maxOf { it[1] }) }.toDoubleArray()
    }

    internal fun parseHistory(text: String?): List<DoubleArray> = text?.split(";")?.mapNotNull(::parse).orEmpty()

    /** {id, MP/s, ...}; null unless complete and positive. */
    internal fun parse(text: String?): DoubleArray? = text?.split(",")?.map { it.toDoubleOrNull() ?: return null }
        ?.takeIf { v -> v.size >= 2 && v.size % 2 == 0 && v.all { it.isFinite() && it > 0.0 } }?.toDoubleArray()

    /**
     * Second guard, for heat or other load: when [high] frames wait, or frames take longer
     * than [maxEncodeMs] on average (the camera then starts to leave frames out, long
     * before the queue fills), frames use the fastest codec for at least [HOLD_MS] and until the queue has drained. Each new
     * fallback holds twice as long as the last, up to [MAX_HOLD_MS], so a phone that is
     * too slow today settles on that codec; [CALM_MS] without one resets this.
     * Encode workers ask as they start a frame, so frames already waiting benefit too.
     */
    class QueueGuard(private val high: Int, private val maxEncodeMs: Float, private val low: Int = 1) {
        private var fallback = false
        private var sinceMs = 0L
        private var holdMs = HOLD_MS
        private var encodeMs = 0f
        private var timedFrames = 0

        /** Every encoded frame's [codec] and time; only the preferred codec's times count. */
        @Synchronized fun encoded(codec: Int, preferred: Int, ms: Float) {
            if (codec != preferred || fallback) return
            timedFrames++
            encodeMs += (ms - encodeMs) / minOf(timedFrames, AVERAGE_FRAMES)
        }

        @Synchronized fun codec(preferred: Int, fastest: Int, waiting: Int, nowMs: Long): Int {
            if (fallback) {
                if (waiting <= low && nowMs - sinceMs >= holdMs) {
                    fallback = false
                    sinceMs = nowMs
                    holdMs = minOf(holdMs * 2, MAX_HOLD_MS)
                }
            } else {
                if (holdMs > HOLD_MS && nowMs - sinceMs >= CALM_MS) holdMs = HOLD_MS
                if (waiting >= high || (timedFrames >= AVERAGE_FRAMES && encodeMs > maxEncodeMs)) {
                    fallback = true
                    timedFrames = 0
                    encodeMs = 0f
                    sinceMs = nowMs
                }
            }
            return if (fallback) fastest else preferred
        }

        companion object {
            const val HOLD_MS = 1_000L
            const val MAX_HOLD_MS = 30_000L
            const val CALM_MS = 30_000L
            /** Half a second at 30 fps: the first frames of a take start on slow cores. */
            const val AVERAGE_FRAMES = 15
        }
    }
}
