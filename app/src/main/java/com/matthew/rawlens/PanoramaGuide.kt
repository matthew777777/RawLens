// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** 3-vectors and row-major 3x3 rotations for the panorama guide and stitch job. */
internal object V3 {
    fun dot(a: DoubleArray, b: DoubleArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    fun cross(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    fun unit(a: DoubleArray): DoubleArray { val n = sqrt(dot(a, a)).coerceAtLeast(1e-12); return DoubleArray(3) { a[it] / n } }
    /** [a] without its part along unit [n]. */
    fun reject(a: DoubleArray, n: DoubleArray): DoubleArray { val d = dot(a, n); return DoubleArray(3) { a[it] - d * n[it] } }
    fun mul(m: DoubleArray, v: DoubleArray) = DoubleArray(3) { m[it * 3] * v[0] + m[it * 3 + 1] * v[1] + m[it * 3 + 2] * v[2] }
    fun mulT(m: DoubleArray, v: DoubleArray) = DoubleArray(3) { m[it] * v[0] + m[it + 3] * v[1] + m[it + 6] * v[2] }
    fun mm(a: DoubleArray, b: DoubleArray) = DoubleArray(9) { i -> (0 until 3).sumOf { a[i / 3 * 3 + it] * b[it * 3 + i % 3] } }
    fun rotation(axis: DoubleArray, degrees: Double): DoubleArray {
        val t = Math.toRadians(degrees); val c = cos(t); val s = sin(t); val k = 1 - c
        val (x, y, z) = unit(axis)
        return doubleArrayOf(c + x * x * k, x * y * k - z * s, x * z * k + y * s,
            y * x * k + z * s, c + y * y * k, y * z * k - x * s, z * x * k - y * s, z * y * k + x * s, c + z * z * k)
    }
    fun angleDegrees(a: DoubleArray, b: DoubleArray) = Math.toDegrees(acos(dot(unit(a), unit(b)).coerceIn(-1.0, 1.0)))
}

/** Phone attitude (device axes to a world fixed at the first sample) from raw Android gyro samples. */
internal class GyroAttitude {
    private var w = 1.0
    private var x = 0.0
    private var y = 0.0
    private var z = 0.0
    private var lastNanos = 0L

    fun add(timestampNanos: Long, wx: Float, wy: Float, wz: Float) {
        val dt = (timestampNanos - lastNanos) * 1e-9
        val first = lastNanos == 0L
        lastNanos = timestampNanos
        if (first || dt <= 0.0 || dt > MAX_GAP_SECONDS) return
        val rate = sqrt((wx * wx + wy * wy + wz * wz).toDouble())
        if (rate < 1e-9) return
        val half = rate * dt / 2
        val s = sin(half) / rate
        val c = cos(half)
        val dx = wx * s; val dy = wy * s; val dz = wz * s
        val nw = w * c - x * dx - y * dy - z * dz
        val nx = w * dx + x * c + y * dz - z * dy
        val ny = w * dy - x * dz + y * c + z * dx
        val nz = w * dz + x * dy - y * dx + z * c
        val n = sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
        w = nw / n; x = nx / n; y = ny / n; z = nz / n
    }

    /** Device axes to world, row-major. */
    fun matrix() = doubleArrayOf(
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))

    private companion object { const val MAX_GAP_SECONDS = 0.5 }
}

/**
 * Where the next shot of a panorama goes. Device axes: x right, y up the
 * screen, z out of the screen; the back camera looks along -z. Pure, host-testable.
 *
 * Shot 1 offers four ways to sweep; shot 2 fixes the direction. Targets are
 * placed from shot 1, never from the previous shot, so aiming errors do not add up.
 */
internal class PanoramaGuide(val focal: Double, private val overlap: Double = OVERLAP) {
    enum class Way { RIGHT, LEFT, UP, DOWN }
    class Target(val way: Way, val attitude: DoubleArray)
    /** Offset from the picture centre in units of the view's long side (x right, y down); behind = off screen. */
    class Spot(val x: Double, val y: Double, val behind: Boolean)

    private val shots = ArrayList<DoubleArray>()
    /** Sweep position of each shot in steps from the first; whole numbers when it was taken on its dot. */
    private val places = ArrayList<Double>()
    private var up = doubleArrayOf(0.0, 1.0, 0.0)
    private var right = doubleArrayOf(1.0, 0.0, 0.0)
    private var steps = DoubleArray(4)
    var way: Way? = null
        private set
    val count: Int get() = shots.size
    fun last(): DoubleArray? = shots.lastOrNull()

    /** [gravityUp] = accelerometer reading in device axes (points up at rest), null when unknown. */
    fun addShot(attitude: DoubleArray, gravityUp: DoubleArray?, holdDegrees: Int) {
        if (shots.isEmpty()) start(attitude, gravityUp, holdDegrees)
        else if (way == null) way = targets().minByOrNull { V3.angleDegrees(forward(it.attitude), forward(attitude)) }?.way
        val aimed = targets().any { V3.angleDegrees(forward(it.attitude), forward(attitude)) < 2 * AIM_DEGREES }
        val chosen = way
        places += when {
            shots.isEmpty() || chosen == null -> 0.0
            aimed -> places.last() + 1
            else -> places.last() + V3.angleDegrees(forward(shots.last()), forward(attitude)) / steps[chosen.ordinal]
        }
        shots += attitude
    }

    fun undo() {
        shots.removeLastOrNull()
        places.removeLastOrNull()
        if (shots.size < 2) way = null
    }

    private fun start(a: DoubleArray, gravityUp: DoubleArray?, holdDegrees: Int) {
        val f = forward(a)
        val held = V3.mul(a, heldUp(holdDegrees))
        val g = gravityUp?.let { V3.unit(V3.mul(a, it)) }
        // Looking steeply up or down, gravity says nothing about the picture's up.
        up = if (g == null || abs(V3.dot(g, f)) > 0.85) held else g
        right = V3.unit(V3.cross(f, V3.unit(V3.reject(up, f))))
        val landscape = holdDegrees == 90 || holdDegrees == 270
        val across = stepDegrees(focal, if (landscape) 1.0 else 0.75, overlap)
        val along = stepDegrees(focal, if (landscape) 0.75 else 1.0, overlap)
        // Turning about the vertical moves a tilted camera's view by less than the turn.
        val tilt = sqrt((1 - V3.dot(up, f) * V3.dot(up, f)).coerceAtLeast(0.25))
        steps = doubleArrayOf(across / tilt, across / tilt, along, along)
    }

    private fun target(way: Way, k: Double): Target {
        val turn = steps[way.ordinal] * k
        val r = when (way) {
            Way.RIGHT -> V3.rotation(up, -turn)
            Way.LEFT -> V3.rotation(up, turn)
            Way.UP -> V3.rotation(right, turn)
            Way.DOWN -> V3.rotation(right, -turn)
        }
        return Target(way, V3.mm(r, shots[0]))
    }

    /** Next places to shoot: four after the first shot, one after that, none when the sweep is full. */
    fun targets(): List<Target> {
        if (shots.isEmpty()) return emptyList()
        val chosen = way ?: return Way.entries.map { target(it, 1.0) }
        val limit = if (chosen == Way.LEFT || chosen == Way.RIGHT) 360.0 else MAX_VERTICAL_DEGREES
        if (steps[chosen.ordinal] * (places.last() + 1) >= limit) return emptyList()
        return listOf(target(chosen, places.last() + 1))
    }

    val isFull: Boolean get() = shots.size >= 2 && targets().isEmpty()

    /** Degrees from the first shot's view to the last one's, frame included. */
    fun spanDegrees(): Int {
        val chosen = way ?: return 0
        return (steps[chosen.ordinal] * (places.last() + 1 / (1 - overlap))).toInt().coerceAtMost(360)
    }

    companion object {
        const val OVERLAP = 0.4
        const val AIM_DEGREES = 1.5
        private const val MAX_VERTICAL_DEGREES = 110.0

        fun forward(attitude: DoubleArray) = doubleArrayOf(-attitude[2], -attitude[5], -attitude[8])

        /** Up of the picture in device axes for an OrientationEventListener quarter turn. */
        fun heldUp(holdDegrees: Int): DoubleArray = when (holdDegrees) {
            90 -> doubleArrayOf(-1.0, 0.0, 0.0)
            180 -> doubleArrayOf(0.0, -1.0, 0.0)
            270 -> doubleArrayOf(1.0, 0.0, 0.0)
            else -> doubleArrayOf(0.0, 1.0, 0.0)
        }

        fun stepDegrees(focalPerLongSide: Double, sidePerLongSide: Double, overlap: Double): Double {
            if (focalPerLongSide <= 0) return 30.0
            return Math.toDegrees(2 * atan(sidePerLongSide / 2 / focalPerLongSide)) * (1 - overlap)
        }

        /** Stored-image camera axes (x right, y down, z forward) in device axes, as columns, for the back camera. */
        fun cameraInDevice(sensorOrientationDegrees: Int): DoubleArray {
            val quarter = ((sensorOrientationDegrees % 360) + 360) % 360 / 90
            val c = intArrayOf(1, 0, -1, 0)[quarter].toDouble()
            val s = intArrayOf(0, 1, 0, -1)[quarter].toDouble()
            return doubleArrayOf(c, -s, 0.0, -s, -c, 0.0, 0.0, 0.0, -1.0)
        }
    }

    /** Where a world direction shows on the portrait screen at [now]. */
    fun project(direction: DoubleArray, now: DoubleArray): Spot {
        val d = V3.mulT(now, direction)
        val depth = -d[2]
        val behind = depth < 0.2
        val z = if (behind) 0.2 else depth
        return Spot(focal * d[0] / z, -focal * d[1] / z, behind)
    }
}
