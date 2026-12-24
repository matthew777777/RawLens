// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread

/**
 * Rolling 200 Hz gyro and accelerometer history for still-burst CRAW files, so the motion before
 * the shutter (ZSL) is there too. After PhotonCamera's `CrawImuRecorder` (eszdman/PhotonCamera dev,
 * GPL-3.0): same bounded history, raw Android axes, frozen when the shot is taken. Runs only while
 * "Save burst as" keeps a CRAW. RAW video has its own [MotionRecorder].
 */
internal class BurstMotionLog(context: Context?) : SensorEventListener {
    /** Samples of one sensor: ascending boot-time ns and x/y/z triplets. */
    class Track(val timestampsNs: LongArray, val axes: FloatArray) {
        val count: Int get() = timestampsNs.size
    }

    class Snapshot(val gyro: Track, val accel: Track) {
        val isEmpty: Boolean get() = gyro.count == 0 && accel.count == 0
    }

    private class Ring {
        private val ts = LongArray(CAPACITY)
        private val xyz = FloatArray(CAPACITY * 3)
        private var next = 0
        private var size = 0

        @Synchronized fun clear() { next = 0; size = 0 }

        @Synchronized fun add(t: Long, x: Float, y: Float, z: Float) {
            ts[next] = t
            xyz[next * 3] = x; xyz[next * 3 + 1] = y; xyz[next * 3 + 2] = z
            next = (next + 1) % CAPACITY
            if (size < CAPACITY) size++
        }

        @Synchronized fun window(from: Long, to: Long): Track {
            val picked = (0 until size).map { (next - size + it + CAPACITY) % CAPACITY }.filter { ts[it] in from..to }
            return Track(LongArray(picked.size) { ts[picked[it]] },
                FloatArray(picked.size * 3) { xyz[picked[it / 3] * 3 + it % 3] })
        }
    }

    private val manager = context?.getSystemService(SensorManager::class.java)
    private val gyro = Ring()
    private val accel = Ring()
    @Volatile private var running = false
    private var thread: HandlerThread? = null

    @Synchronized fun start() {
        val sensors = manager ?: return
        if (running) return
        gyro.clear(); accel.clear()
        running = true
        // Not the camera thread: its frames and results must not queue behind the samples.
        val worker = HandlerThread("BurstMotionLog").also { it.start(); thread = it }
        val handler = Handler(worker.looper)
        var any = false
        for (type in intArrayOf(Sensor.TYPE_GYROSCOPE, Sensor.TYPE_ACCELEROMETER)) {
            val sensor = sensors.getDefaultSensor(type) ?: continue
            any = try {
                sensors.registerListener(this, sensor, PERIOD_US, LATENCY_US, handler)
            } catch (_: SecurityException) {   // no HIGH_SAMPLING_RATE_SENSORS on this build
                sensors.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME, handler)
            } || any
        }
        if (!any) stop()
    }

    @Synchronized fun stop() {
        if (!running) return
        running = false
        manager?.unregisterListener(this)
        thread?.quitSafely()
        thread = null
    }

    /** The samples from [fromNs] to [toNs] (boot time); null when there are none. */
    fun snapshot(fromNs: Long, toNs: Long): Snapshot? =
        Snapshot(gyro.window(fromNs, toNs), accel.window(fromNs, toNs)).takeUnless { it.isEmpty }

    override fun onSensorChanged(event: SensorEvent) {
        if (!running || event.values.size < 3) return
        record(event.sensor.type == Sensor.TYPE_GYROSCOPE, event.timestamp, event.values[0], event.values[1], event.values[2])
    }

    internal fun record(isGyro: Boolean, timestampNs: Long, x: Float, y: Float, z: Float) =
        (if (isGyro) gyro else accel).add(timestampNs, x, y, z)

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        /** 200 Hz: hand shake ends below 20 Hz, and a readout of 10 ms or more still holds samples. */
        const val PERIOD_US = 5_000
        /** Samples may arrive in small groups; shorter than a frame needs to reach the app. */
        const val LATENCY_US = 20_000
        /** Per sensor: about 40 s at 200 Hz, longer than any burst that waits for its last frame. */
        const val CAPACITY = 8192
    }
}
