// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.util.Random
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.*
import org.junit.Test

class BurstOutliersTest {
    private val w = 1200
    private val h = 900
    private val green = booleanArrayOf(false, true, true, false)

    private fun frame(seed: Long, level: Double, contrast: Double, dx: Int = 0, scene: Int = 0, read: Double = 3.0): BurstOutliers.Grid {
        val random = Random(seed)
        return BurstOutliers.grid(w, h, green, FloatArray(4) { 64f }) { y, row ->
            for (x in 0 until w) {
                val u = (x + dx) / 90.0
                val v = y / 70.0
                val s = if (scene == 0) sin(u) * sin(v * 0.7 + 1) else sin(u * 0.43 + 2) * sin(v * 1.9)
                val mean = level * (1 + contrast * s)
                row[x] = (64 + mean + random.nextGaussian() * sqrt(mean + read * read)).toInt().coerceIn(0, 1023).toShort()
            }
        }
    }

    @Test fun dropsTheFrameOfAnotherScene() {
        val grids = List(6) { i -> frame(i.toLong(), 200.0, 0.6, dx = i * 6, scene = if (i == 0) 1 else 0) }
        assertEquals(listOf(1, 2, 3, 4, 5), BurstOutliers.keep(grids, 2))
    }

    @Test fun dropsACoveredLens() {
        val grids = List(5) { i -> if (i == 4) frame(4, 20.0, 0.0) else frame(i.toLong(), 200.0, 0.6) }
        assertEquals(listOf(0, 1, 2, 3), BurstOutliers.keep(grids, 2))
    }

    @Test fun keepsShakeBrightnessStepsAndNoise() {
        assertEquals(6, BurstOutliers.keep(List(6) { frame(it.toLong(), 200.0, 0.5, dx = it * 12) }, 2).size)
        assertEquals(4, BurstOutliers.keep(List(4) { frame(it.toLong(), 60.0 * (it + 1), 0.5) }, 2).size)
        for (contrast in listOf(0.0, 0.002, 0.005, 0.01, 0.02, 0.05)) for (level in listOf(2.0, 10.0, 200.0))
            assertEquals("contrast $contrast level $level", 8,
                BurstOutliers.keep(List(8) { frame(it + 100L, level, contrast) }, 2).size)
    }

    @Test fun noMajorityKeepsEverything() {
        val grids = List(4) { frame(it.toLong(), 200.0, 0.6, scene = it / 2) }
        assertEquals(4, BurstOutliers.keep(grids, 2).size)
        assertEquals(2, BurstOutliers.keep(grids.slice(listOf(0, 3)), 2).size)
    }
}
