// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import java.io.BufferedWriter
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/**
 * Exposure and focus of a sweep's first dot, reused by every later dot
 * (RawCameraController.beginPanoramaSweep). Written on the camera thread.
 */
internal class PanoramaSweepLock(val frames: Int, val cameraId: String?) {
    @Volatile var exposure: SensorExposure? = null
    @Volatile var focusDiopters: Float? = null
    /** Focus was on AF before the sweep and must go back to it. */
    @Volatile var restoreAf = false
}

/**
 * One panorama being shot: a folder with a `_BURST.craw` per shot, the full-rate
 * gyro.csv / accel.csv of the whole sweep (raw Android axes, boot-time ns, the
 * SENSOR_TIMESTAMP domain when `realtimeTimestamps`), and sweep.json. Everything
 * [PanoramaStitchJob] needs is in the folder, so a panorama survives the app being closed.
 */
internal class PanoramaSweep(
    context: android.content.Context,
    val dir: File,
    private val realtimeTimestamps: Boolean,
    override val guide: PanoramaGuide,
) : PanoramaOverlay.Source {
    private val motion = MotionRecorder(context, realtimeTimestamps)
    private val thread = HandlerThread("PanoramaSweepLog").apply { start() }
    private val handler = Handler(thread.looper)
    private val gyroOut: BufferedWriter = File(dir, "gyro.csv").bufferedWriter()
    private val accelOut: BufferedWriter = File(dir, "accel.csv").bufferedWriter()
    private val gyroAttitude = GyroAttitude()
    /** Smoothed turn rate (rad/s) and accelerometer (up at rest); both under [gyroAttitude]. */
    private var rate = 0.0
    private var gravity: DoubleArray? = null
    private val dots = JSONArray()
    val hasMotion: Boolean
    val dotCount: Int get() = synchronized(dots) { dots.length() }

    private val pump = object : Runnable {
        override fun run() {
            drain()
            handler.postDelayed(this, DRAIN_MS)
        }
    }

    init {
        gyroOut.write(HEADER)
        accelOut.write(HEADER)
        hasMotion = motion.start()
        handler.post(pump)
    }

    private fun drain() {
        runCatching {
            while (true) {
                val chunk = motion.drainGyro() ?: break
                synchronized(gyroAttitude) {
                    for (i in 0 until chunk.count) {
                        val x = chunk.axes[i * 3]; val y = chunk.axes[i * 3 + 1]; val z = chunk.axes[i * 3 + 2]
                        gyroAttitude.add(chunk.timestampsNs[i], x, y, z)
                        rate += 0.05 * (kotlin.math.sqrt((x * x + y * y + z * z).toDouble()) - rate)
                    }
                }
                write(gyroOut, chunk)
            }
            while (true) {
                val chunk = motion.drainAccel() ?: break
                synchronized(gyroAttitude) {
                    for (i in 0 until chunk.count) {
                        val now = DoubleArray(3) { chunk.axes[i * 3 + it].toDouble() }
                        gravity = gravity?.let { g -> DoubleArray(3) { g[it] + 0.02 * (now[it] - g[it]) } } ?: now
                    }
                }
                write(accelOut, chunk)
            }
        }.onFailure { Log.w(TAG, "motion log write failed", it) }
    }

    private fun write(out: BufferedWriter, chunk: MotionRecorder.Chunk) {
        for (i in 0 until chunk.count) {
            out.append(chunk.timestampsNs[i].toString())
            for (axis in 0 until 3) out.append(',').append(chunk.axes[i * 3 + axis].toString())
            out.append('\n')
        }
    }

    override fun attitude(): DoubleArray = synchronized(gyroAttitude) { gyroAttitude.matrix() }
    fun turnRate(): Double = synchronized(gyroAttitude) { rate }
    fun gravityUp(): DoubleArray? = synchronized(gyroAttitude) { gravity?.copyOf() }

    /** Forgets the last shot and deletes its burst. */
    fun undoDot() = synchronized(dots) {
        if (dots.length() > 0) (dots.remove(dots.length() - 1) as? JSONObject)?.let { File(dir, it.getString("file")).delete() }
        guide.undo()
    }

    /** Ends the log and deletes everything shot so far. */
    fun discard() {
        stopLog()
        dir.deleteRecursively()
    }

    fun addDot(file: File, stats: BurstCrawStore.BurstDumpStats, pressNanos: Long, orientation: Int) {
        synchronized(dots) {
            dots.put(JSONObject().put("file", file.name).put("frames", stats.framesWritten)
                .put("width", stats.width).put("height", stats.height).put("bytes", stats.fileBytes)
                .put("pressElapsedNanos", pressNanos)
                .put("deviceOrientationDegrees", orientation))
        }
    }

    private fun stopLog(): MotionRecorder.Stats {
        handler.removeCallbacks(pump)
        val stats = motion.stop()
        handler.post { drain() }
        thread.quitSafely()
        thread.join(5_000)
        gyroOut.close()
        accelOut.close()
        return stats
    }

    /** Stops the log and writes sweep.json. Call once, off the UI thread. */
    fun finish(info: JSONObject) {
        val stats = stopLog()
        val json = info.put("type", "rawlens-panorama-sweep").put("version", VERSION)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("realtimeTimestamps", realtimeTimestamps)
            .put("imuAxes", "android").put("gyroSamples", stats.gyroSamples).put("accelSamples", stats.accelSamples)
            .put("dots", synchronized(dots) { JSONArray(dots.toString()) })
        File(dir, "sweep.json").writeText(json.toString(2))
    }

    companion object {
        const val TAG = "PanoramaSweep"
        const val STAGE_SUBDIR = "panorama-sweeps"
        /** 1 was the first test recorder: no lens data, never stitched by itself. */
        private const val VERSION = 2

        fun isCurrent(dir: File): Boolean =
            runCatching { JSONObject(File(dir, "sweep.json").readText()).optInt("version") >= VERSION }.getOrDefault(false)

        /** Frames per shot; the timings we have for HDR+ and MFSRv2 are mostly 8-frame bursts. */
        const val FRAMES_PER_DOT = 8
        private const val HEADER = "timestamp_ns,x,y,z\n"
        private const val DRAIN_MS = 16L
    }
}
