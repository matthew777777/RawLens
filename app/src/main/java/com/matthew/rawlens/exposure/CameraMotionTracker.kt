// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import kotlin.math.sqrt

/** One gyroscope sample in the same boot-time domain used by Camera2 timestamps. */
internal data class GyroSample(
    val timestampNanos: Long,
    val xRadiansPerSecond: Float,
    val yRadiansPerSecond: Float,
    val zRadiansPerSecond: Float
)

/** Records a short gyroscope history in the same boot-time domain used by Camera2 timestamps. */
internal class CameraMotionTracker(context: Context) : SensorEventListener {
    private data class Sample(
        val timestampNanos: Long,
        val radiansPerSecond: Float,
        val x: Float,
        val y: Float,
        val z: Float
    )

    private val sensorManager = context.getSystemService(SensorManager::class.java)
    private val gyroscope = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        ?: sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
    private val samples = ArrayDeque<Sample>()
    @Volatile private var running = false
    @Volatile private var filteredMotion = 0f
    /** PhotonCamera Gyro.getShakiness: sum of |rate| per axis in mrad/s, filter fk = 0.8. */
    @Volatile private var shakiness = -1f
    /** The same rate averaged over about [STEADY_NANOS]: for live limits, where one tremor must not count. */
    @Volatile private var steadyShake = -1f
    private var steadyTimestamp = 0L

    fun start(handler: Handler) {
        if (running || gyroscope == null) return
        running = sensorManager?.registerListener(this, gyroscope, SensorManager.SENSOR_DELAY_GAME, handler)
            ?: false
    }

    fun stop() {
        if (running) sensorManager?.unregisterListener(this)
        running = false
        synchronized(samples) { samples.clear() }
        filteredMotion = 0f
        shakiness = -1f
        steadyShake = -1f
        steadyTimestamp = 0L
    }

    fun motionForFrame(
        timestampNanos: Long,
        exposureNanos: Long,
        rollingShutterSkewNanos: Long,
        realtimeTimestamps: Boolean
    ): Float {
        if (!running || !realtimeTimestamps) return filteredMotion
        val durationNanos = saturatingAdd(
            exposureNanos.coerceAtLeast(0L),
            rollingShutterSkewNanos.coerceAtLeast(0L)
        )
        val endNanos = saturatingAdd(timestampNanos, durationNanos)
        var total = 0f
        var count = 0
        synchronized(samples) {
            for (sample in samples) {
                if (sample.timestampNanos in timestampNanos..endNanos) {
                    total += sample.radiansPerSecond
                    count++
                }
            }
        }
        return if (count > 0) total / count else filteredMotion
    }

    fun currentMotion(): Float = filteredMotion

    /** PhotonCamera "filtered shakiness" (mrad/s, L1 over axes); -1 before the first sample. */
    fun filteredShakiness(): Float = shakiness

    /** [filteredShakiness] over about a second (that one spans ~5 samples); -1 before the first sample. */
    fun steadyShakiness(): Float = steadyShake

    /** Mean gyro rate (rad/s) of samples in [fromNanos, toNanos] (boot time), or null. */
    fun meanMotion(fromNanos: Long, toNanos: Long): Float? {
        var total = 0f
        var count = 0
        synchronized(samples) {
            for (sample in samples) if (sample.timestampNanos in fromNanos..toNanos) {
                total += sample.radiansPerSecond
                count++
            }
        }
        return if (count > 0) total / count else null
    }

    /**
     * How much the pan and tilt rates vary over the last 0.3 s (rad/s): a smooth pan and a gyroscope that is always a bit
     * off do not count. 0 without fresh readings. After RawLUX R2.0.
     */
    fun jitter(nowNanos: Long): Float = synchronized(samples) {
        val newest = samples.lastOrNull()?.timestampNanos ?: return 0f
        if (nowNanos - newest !in 0L..JITTER_FRESH_NANOS) return 0f
        var n = 0
        var sx = 0.0
        var sy = 0.0
        var squares = 0.0
        var oldest = newest
        for (i in samples.indices.reversed()) {
            val s = samples[i]
            if (newest - s.timestampNanos > JITTER_WINDOW_NANOS) break
            sx += s.x
            sy += s.y
            squares += s.x.toDouble() * s.x + s.y.toDouble() * s.y
            oldest = s.timestampNanos
            n++
        }
        if (n < 5 || newest - oldest < JITTER_WINDOW_NANOS / 2) return 0f
        sqrt(((squares - (sx * sx + sy * sy) / n) / n).coerceAtLeast(0.0)).toFloat()
    }

    /** Diagnostics for sidecar skip logging: is the sensor listener alive? */
    fun isRunning(): Boolean = running

    /** Diagnostics for sidecar skip logging: live ring depth (~3s at GAME rate). */
    fun bufferedSampleCount(): Int = synchronized(samples) { samples.size }

    /**
     * Immutable xyz snapshot covering one frame exposure plus the
     * rolling-shutter readout interval, in boot-time nanos. Empty when
     * timestamps are not realtime (no live gyro domain exists) or when no
     * samples fall in the window. Never returns the live deque itself.
     */
    fun gyroWindowForFrame(
        timestampNanos: Long,
        exposureNanos: Long,
        rollingShutterSkewNanos: Long,
        realtimeTimestamps: Boolean
    ): List<GyroSample> {
        if (!realtimeTimestamps) return emptyList()
        val durationNanos = saturatingAdd(
            exposureNanos.coerceAtLeast(0L),
            rollingShutterSkewNanos.coerceAtLeast(0L)
        )
        val endNanos = saturatingAdd(timestampNanos, durationNanos)
        synchronized(samples) {
            return samples
                .filter { it.timestampNanos in timestampNanos..endNanos }
                .map { GyroSample(it.timestampNanos, it.x, it.y, it.z) }
        }
    }

    /**
     * Desktop sidecar payload for one frame: the xyz window mapped into the
     * desktop camera frame and serialized as gyro CSV text, or null when
     * there is nothing to write (non-realtime timestamps or an empty
     * window). Callers skip the .csv file in that case; the desktop treats
     * a missing file as no-gyro and falls back to the image-only path, so
     * this never fabricates synchronization.
     *
     * Rotation parameters come from the capture ([sensorOrientationDeg] =
     * CameraCharacteristics.SENSOR_ORIENTATION, [frontFacing] = lens facing);
     * see [GyroCameraFrameMapper] for conventions and validation status.
     */
    fun gyroCsvForFrame(
        timestampNanos: Long,
        exposureNanos: Long,
        rollingShutterSkewNanos: Long,
        realtimeTimestamps: Boolean,
        sensorOrientationDeg: Int,
        frontFacing: Boolean
    ): String? {
        val window = gyroWindowForFrame(
            timestampNanos, exposureNanos, rollingShutterSkewNanos, realtimeTimestamps)
        if (window.isEmpty()) return null
        val mapped = window.map { s ->
            val (x, y, z) = GyroCameraFrameMapper.map(
                s.xRadiansPerSecond, s.yRadiansPerSecond, s.zRadiansPerSecond,
                sensorOrientationDeg, frontFacing)
            GyroSample(s.timestampNanos, x, y, z)
        }
        return GyroCsvWriter.format(mapped)
    }
    /** JVM test seam: injects one xyz sample without sensor hardware. */
    internal fun addSampleForTest(timestampNanos: Long, x: Float, y: Float, z: Float) {
        synchronized(samples) {
            val magnitude = sqrt(x * x + y * y + z * z)
            samples.addLast(Sample(timestampNanos, magnitude, x, y, z))
            val oldestAllowed = timestampNanos - HISTORY_NANOS
            while (samples.firstOrNull()?.timestampNanos?.let { it < oldestAllowed } == true) {
                samples.removeFirst()
            }
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!running || event.values.size < 3) return
        val x = event.values[0]
        val y = event.values[1]
        val z = event.values[2]
        val magnitude = sqrt(x * x + y * y + z * z)
        filteredMotion += MOTION_SMOOTHING * (magnitude - filteredMotion)
        val l1 = (kotlin.math.abs(x) + kotlin.math.abs(y) + kotlin.math.abs(z)) * 1000f
        shakiness = if (shakiness < 0f) l1 else l1 * (1f - SHAKINESS_FK) + shakiness * SHAKINESS_FK
        val dt = (event.timestamp - steadyTimestamp).coerceIn(0L, STEADY_NANOS)
        steadyShake = if (steadyShake < 0f) l1
            else steadyShake + (l1 - steadyShake) * (1.0 - kotlin.math.exp(-dt.toDouble() / STEADY_NANOS)).toFloat()
        steadyTimestamp = event.timestamp
        synchronized(samples) {
            samples.addLast(Sample(event.timestamp, magnitude, x, y, z))
            val oldestAllowed = event.timestamp - HISTORY_NANOS
            while (samples.firstOrNull()?.timestampNanos?.let { it < oldestAllowed } == true) {
                samples.removeFirst()
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun saturatingAdd(left: Long, right: Long): Long =
        if (right > 0L && left > Long.MAX_VALUE - right) Long.MAX_VALUE else left + right

    private companion object {
        const val MOTION_SMOOTHING = 0.18f
        const val SHAKINESS_FK = 0.8f
        const val STEADY_NANOS = 1_000_000_000L
        const val HISTORY_NANOS = 3_000_000_000L
        const val JITTER_WINDOW_NANOS = 300_000_000L
        const val JITTER_FRESH_NANOS = 160_000_000L
    }
}
