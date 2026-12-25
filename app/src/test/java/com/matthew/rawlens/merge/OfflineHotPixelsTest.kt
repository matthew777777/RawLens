// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

class OfflineHotPixelsTest {
    // The search refuses frames with fewer than 64 sample points (one every 14 pixels).
    private val w = 192
    private val h = 144
    private val meta = OfflineBurstMetadata.synthesize("""{"sensorArrangment":"rggb","blackLevel":[64,64,64,64],"whiteLevel":1023}""",
        """{"width":$w,"height":$h,"timestamp":"1"}""", 0)

    private fun frames(n: Int, hot: List<Pair<Int, Int>>) = List(n) { i ->
        val random = Random(i)
        val pixels = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        for (k in 0 until w * h) pixels.putShort(k * 2, (200 + random.nextInt(-4, 5)).toShort())
        hot.forEach { (x, y) -> pixels.putShort((y * w + x) * 2, 1000) }
        OfflineBurstFrame(pixels, w, h, w * 2, i.toLong(), 1, 100, meta, OfflineBurstMetadata.normalizationFor(meta))
    }
    private fun OfflineBurstFrame.at(x: Int, y: Int) = pixels.getShort((y * w + x) * 2).toInt()

    @Test fun listComesBackAsSaved() {
        val json = PhotonBurstFields.sensorHotPixels("{}", CrawMetadata.hotPixels(intArrayOf(w + 3, 9 * w + 5), w, 0, h))
        assertArrayEquals(intArrayOf(w + 3, 9 * w + 5), OfflineHotPixels.saved(json, w, h)!!.indices)
        assertNull(OfflineHotPixels.saved("{}", w, h))
        assertNull(OfflineHotPixels.saved("""{"sensor":{"hot_pixels":[[$w,1],[-1,2],[3],"x"]}}""", w, h))
    }

    @Test fun savedPixelsAreRepairedInEveryFrame() {
        // Two frames: too few to find anything in the burst itself.
        val burst = frames(2, listOf(20 to 11))
        OfflineHotPixels.repair("""{"sensor":{"hot_pixels":[[20,11]]}}""", burst)
        burst.forEach { assertEquals(200.0, it.at(20, 11).toDouble(), 5.0) }
    }

    @Test fun burstWithoutAListIsSearched() {
        val burst = frames(4, listOf(20 to 11, 41 to 30))
        val before = burst[0].at(30, 30)
        OfflineHotPixels.repair("{}", burst)
        burst.forEach { for ((x, y) in listOf(20 to 11, 41 to 30)) assertEquals(200.0, it.at(x, y).toDouble(), 5.0) }
        assertEquals(before, burst[0].at(30, 30))
    }

    @Test fun switchOffLeavesTheFramesAlone() {
        val burst = frames(4, listOf(20 to 11))
        HotPixelMap.mergeFix = false
        try { OfflineHotPixels.repair("""{"sensor":{"hot_pixels":[[20,11]]}}""", burst) } finally { HotPixelMap.mergeFix = HotPixelMap.MERGE_DEFAULT }
        burst.forEach { assertEquals(1000, it.at(20, 11)) }
    }
}
