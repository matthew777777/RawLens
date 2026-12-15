// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.os.Process
import android.util.Log
import kotlin.math.roundToInt

/**
 * CRAW Auto: measures how many megapixels per second this phone encodes with each
 * lossless codec, then records with the one that makes the smallest files in time.
 * Measured once per app start while Auto is selected, about 0.75 s in the
 * background. The last result is kept, for a take that starts before that.
 */
internal object CrawAuto {
    private const val TAG = "CrawAuto"
    private const val KEY_SPEEDS = "craw_auto_speeds"
    private const val START_DELAY_MS = 4_000L

    /** Recorder worker count for the codec Auto may pick (Dense): the speeds must describe the take that uses them. */
    private val WORKERS: Int
        get() = RawVideoPerformance.workers(30, Runtime.getRuntime().availableProcessors(), CrawWriter.CODEC_DENSE)

    @Volatile private var speeds: DoubleArray? = null
    private var started = false

    /** [delayMs]: at app start, let the camera open first. [busy] = a take is running: measure another time. */
    @Synchronized
    fun measure(context: Context, delayMs: Long = START_DELAY_MS, busy: () -> Boolean) {
        if (started || !CrawWriter.available) return
        started = true
        val prefs = context.applicationContext.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
        if (speeds == null) speeds = parse(prefs.getString(KEY_SPEEDS, null))
        Thread({
            try {
                Thread.sleep(delayMs)
                if (busy()) {
                    synchronized(this) { started = false }
                    return@Thread
                }
                // The encode workers' priority; the measuring threads inherit it.
                Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY)
                val measured = fastest(CrawWriter.measureSpeeds(WORKERS), speeds)
                if (parse(measured.joinToString(",")) == null) return@Thread
                speeds = measured
                prefs.edit().putString(KEY_SPEEDS, measured.joinToString(",")).apply()
                Log.i(TAG, describe() ?: "no result")
            } catch (e: Exception) {
                Log.w(TAG, "codec speed measurement failed", e)
            }
        }, "CrawAutoMeasure").start()
    }

    /** The codec for a take of [width] x [height] sensor samples at [fps]. */
    fun choose(width: Int, height: Int, fps: Int): Int {
        val known = speeds ?: return CrawWriter.CODEC_LIVE
        return CrawWriter.chooseCodec(known, width, height, fps.toDouble())
            .takeIf { it in CrawWriter.recordingCodecs } ?: CrawWriter.CODEC_LIVE
    }

    /** "CRAW Live 1500 MP/s, CRAW Dense 700 MP/s", or null before the first measurement. */
    fun describe(): String? = speeds?.toList()?.chunked(2)
        ?.joinToString(", ") { (id, rate) -> "${CrawWriter.codecDisplayName(id.toInt())} ${rate.roundToInt()} MP/s" }

    /**
     * The better speed per codec: the camera and other apps slow single measurements
     * down by a third, and [QueueGuard] covers a phone that is really slower today.
     */
    internal fun fastest(now: DoubleArray, before: DoubleArray?): DoubleArray {
        val old = before?.toList()?.chunked(2)?.associate { (id, rate) -> id to rate }.orEmpty()
        return now.toList().chunked(2).flatMap { (id, rate) -> listOf(id, maxOf(rate, old[id] ?: 0.0)) }.toDoubleArray()
    }

    /** {id, MP/s, ...} from preferences; null unless complete and positive. */
    internal fun parse(text: String?): DoubleArray? = text?.split(",")?.map { it.toDoubleOrNull() ?: return null }
        ?.takeIf { v -> v.size >= 2 && v.size % 2 == 0 && v.all { it.isFinite() && it > 0.0 } }?.toDoubleArray()

    /**
     * Second guard, for heat or other load: while the encode queue is half full,
     * frames use the fastest codec; back once it has drained. Camera thread only.
     */
    class QueueGuard(private val high: Int, private val low: Int = 1) {
        var active = false
            private set

        fun codec(preferred: Int, fastest: Int, queued: Int): Int {
            if (queued >= high) active = true else if (queued <= low) active = false
            return if (active) fastest else preferred
        }
    }
}
