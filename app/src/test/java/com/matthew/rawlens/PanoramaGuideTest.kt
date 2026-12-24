// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PanoramaGuideTest {
    private val focal = 24.0 / 34.61
    private val identity = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    private val upright = doubleArrayOf(0.0, 9.8, 0.0)

    private fun GyroAttitude.spin(x: Float, y: Float, z: Float, from: Long) {
        for (i in 0..400) add(from + i * 2_500_000L, x, y, z)       // 1 s at 400 Hz
    }

    @Test fun `gyro turn to the right moves the view right`() {
        val a = GyroAttitude()
        // Seen from above a turn to the right is clockwise: negative about device y.
        a.spin(0f, -0.6f, 0f, 1_000_000_000L)
        val f = PanoramaGuide.forward(a.matrix())
        assertEquals(Math.sin(0.6), f[0], 1e-3)
        assertEquals(Math.toDegrees(0.6), V3.angleDegrees(f, doubleArrayOf(0.0, 0.0, -1.0)), 0.01)
    }

    @Test fun `there and back returns to the start, a gap is not integrated`() {
        val a = GyroAttitude()
        a.spin(0.5f, 0.2f, 0f, 1_000_000_000L)
        a.spin(-0.5f, -0.2f, 0f, 2_000_000_000L)
        assertArrayEquals(identity, a.matrix(), 1e-6)
        a.add(9_000_000_000L, 0f, 1f, 0f)
        assertArrayEquals(identity, a.matrix(), 1e-6)
    }

    @Test fun `first shot offers four dots on their own sides`() {
        val g = PanoramaGuide(focal)
        g.addShot(identity, upright, 0)
        val spots = g.targets().associate { it.way to g.project(PanoramaGuide.forward(it.attitude), identity) }
        assertEquals(4, spots.size)
        assertTrue(spots.getValue(PanoramaGuide.Way.RIGHT).x > 0.2)
        assertTrue(spots.getValue(PanoramaGuide.Way.LEFT).x < -0.2)
        assertTrue(spots.getValue(PanoramaGuide.Way.UP).y < -0.2)
        assertTrue(spots.getValue(PanoramaGuide.Way.DOWN).y > 0.2)
    }

    @Test fun `steps follow the way the phone is held`() {
        fun step(hold: Int, way: PanoramaGuide.Way): Double {
            val g = PanoramaGuide(focal)
            g.addShot(identity, PanoramaGuide.heldUp(hold), hold)
            return V3.angleDegrees(PanoramaGuide.forward(g.targets().first { it.way == way }.attitude), doubleArrayOf(0.0, 0.0, -1.0))
        }
        assertEquals(56.8 * 0.6, step(0, PanoramaGuide.Way.RIGHT), 0.2)
        assertEquals(71.6 * 0.6, step(90, PanoramaGuide.Way.RIGHT), 0.2)
        assertEquals(71.6 * 0.6, step(0, PanoramaGuide.Way.UP), 0.2)
        assertEquals(56.8 * 0.6, step(270, PanoramaGuide.Way.DOWN), 0.2)
    }

    @Test fun `right in landscape is right as held`() {
        // Held at 90 the picture's up is device -x, so its right is device +y.
        val g = PanoramaGuide(focal)
        g.addShot(identity, PanoramaGuide.heldUp(90), 90)
        val spot = g.project(PanoramaGuide.forward(g.targets().first { it.way == PanoramaGuide.Way.RIGHT }.attitude), identity)
        assertTrue(spot.y < -0.2)       // screen up = device +y
        assertEquals(0.0, spot.x, 1e-6)
    }

    @Test fun `second shot fixes the way, undo frees it, a full turn ends`() {
        val g = PanoramaGuide(focal)
        g.addShot(identity, upright, 0)
        g.addShot(g.targets().first { it.way == PanoramaGuide.Way.LEFT }.attitude, upright, 0)
        assertEquals(PanoramaGuide.Way.LEFT, g.way)
        assertEquals(1, g.targets().size)
        g.undo()
        assertEquals(null, g.way)
        assertEquals(4, g.targets().size)
        g.addShot(g.targets().first { it.way == PanoramaGuide.Way.RIGHT }.attitude, upright, 0)
        var shots = 2
        while (g.targets().isNotEmpty()) { g.addShot(g.targets()[0].attitude, upright, 0); shots++; assertTrue(shots < 20) }
        assertTrue(g.isFull)
        assertEquals(11, shots)         // 34.1 degree steps: ten and a bit cover 360
        assertEquals(360, g.spanDegrees())
    }

    @Test fun `a shot taken off its dot moves the next dot with it`() {
        val g = PanoramaGuide(focal)
        g.addShot(identity, upright, 0)
        val step = V3.angleDegrees(PanoramaGuide.forward(g.targets()[0].attitude), PanoramaGuide.forward(identity))
        g.addShot(V3.rotation(doubleArrayOf(0.0, 1.0, 0.0), -step / 2), upright, 0)
        val next = V3.angleDegrees(PanoramaGuide.forward(g.targets()[0].attitude), PanoramaGuide.forward(identity))
        assertEquals(step * 1.5, next, 0.01)
    }

    @Test fun `camera axes are a rotation for every sensor mount`() {
        for (o in intArrayOf(0, 90, 180, 270)) {
            val m = PanoramaGuide.cameraInDevice(o)
            val x = V3.mul(m, doubleArrayOf(1.0, 0.0, 0.0)); val y = V3.mul(m, doubleArrayOf(0.0, 1.0, 0.0)); val z = V3.mul(m, doubleArrayOf(0.0, 0.0, 1.0))
            assertArrayEquals(z, V3.cross(x, y), 1e-12)
            assertArrayEquals(doubleArrayOf(0.0, 0.0, -1.0), z, 1e-12)
        }
        // Mounted at 90: stored rows run down the portrait screen's left, columns down the screen.
        assertArrayEquals(doubleArrayOf(0.0, -1.0, 0.0), V3.mul(PanoramaGuide.cameraInDevice(90), doubleArrayOf(1.0, 0.0, 0.0)), 1e-12)
    }

    @Test fun `motion log gives the attitude at each shot in any order`() {
        val gyro = (0..800).map { PanoramaMotion.Sample(1_000_000_000L + it * 2_500_000L, 0f, -0.5f, 0f) }
        val accel = gyro.map { PanoramaMotion.Sample(it.nanos, 0f, 9.8f, 0f) }
        val m = PanoramaMotion(gyro, accel)
        val (late, early) = m.attitudes(listOf(3_000_000_000L, 1_000_000_000L))
        assertEquals(Math.toDegrees(1.0), V3.angleDegrees(PanoramaGuide.forward(late), PanoramaGuide.forward(early)), 0.1)
        assertEquals(9.8, requireNotNull(m.gravityUp(2_000_000_000L))[1], 1e-3)
        assertNotNull(m.gravityUp(1_000_000_000L))
        assertEquals(null, m.gravityUp(9_000_000_000L))
    }
}
