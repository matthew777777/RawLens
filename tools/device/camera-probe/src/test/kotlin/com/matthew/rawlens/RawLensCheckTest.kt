// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class RawLensCheckTest {
    private val plain = DeviceLensProfiles.Lens("W", "0")
    private val good = RawLensCheck.Seen("buffer full", 1, 60, 400, 900, null, 64.0, 1023.0, 1)

    @Test fun aGoodPhotoHasNoFaults() = assertEquals(emptyList<String>(), RawLensCheck.faults(plain, good))

    @Test fun eachFaultIsNamed() {
        fun one(s: RawLensCheck.Seen, part: String) = RawLensCheck.faults(plain, s).let { assertTrue("$it", it.size == 1 && part in it[0]) }
        one(good.copy(high = 0), "empty")
        one(good.copy(fill = "top left quarter only"), "not a full photo")
        one(good.copy(block = 2), "colour blocks")
        one(good.copy(black = 1024.0, white = 16383.0), "come out black")
        one(good.copy(high = 4000), "cut off")
        one(good.copy(clippedAt = 1023, high = 1023, white = 4095.0), "come out dark")
    }

    /** Motorola Signature, 2026-12-25: the 6x lens passed the check although it showed the 3x picture. */
    /** Xiaomi 17 Ultra 0.6D, 1.77: few bright spots, so only the very highest codes showed 12 bits. */
    @Test fun fewBrightSpotsAboveWhiteAreAFault() = assertEquals(listOf("bright parts end at 4095, but the white level is 1023: they would be cut off"),
        RawLensCheck.faults(plain, good.copy(low = 245, middle = 275, high = 821, clippedAt = 4095, black = 256.0)))

    /** Sharp SH-51D, 1.77: codes 63..71 at 269 us, ISO 50 were called a working photo. */
    @Test fun anAlmostBlackPhotoIsAFault() {
        val dark = RawLensCheck.faults(plain, good.copy(low = 63, middle = 65, high = 71)).single()
        assertEquals("the photo is almost black (codes 63..71, black is 64)", dark)
        assertEquals(emptyList<String>(), RawLensCheck.faults(plain, good.copy(low = 63, middle = 80, high = 300)))
    }

    @Test fun theLightIsMeasuredFromTheRaw() {
        assertEquals(16.0, RawLensCheck.missingLight(65, 64.0, 1023.0), 1e-9)
        assertEquals(1.0, RawLensCheck.missingLight(160, 64.0, 1024.0), 1e-9)
        assertEquals(ModeShot.Exposure(4_304_000L, 50), RawLensCheck.brighter(ModeShot.Exposure(269_000L, 50), 16.0, 50..12800))
        val night = RawLensCheck.brighter(ModeShot.Exposure(33_333_333L, 100), 8.0, 50..12800)
        assertEquals(33_333_333L, night.ns); assertEquals(800.0, night.iso.toDouble(), 1.0)
    }

    @Test fun aZoomThatNeverStartedIsAFault() {
        val six = DeviceLensProfiles.matching("motorola signature", "vantage").single().lenses.single { it.name == "6x" }
        assertTrue("did not start" in RawLensCheck.faults(six, good).single())
        assertEquals(emptyList<String>(), RawLensCheck.faults(six, good.copy(block = 2)))
    }

    @Test fun aDarkPhotoIsTriedAtALowIso() {
        val e = ModeShot.Exposure(40_000_000L, 3000)
        assertEquals(e, RawLensCheck.darkTry(1, e))
        assertEquals(ModeShot.Exposure(300_000_000L, 400), RawLensCheck.darkTry(2, e))
        assertEquals(e.copy(iso = 200), RawLensCheck.darkTry(2, e.copy(iso = 200)))
    }

    @Test fun aDarkRoomIsNoFault() {
        val lens = DeviceLensProfiles.matching("CPH2653", "OP5D55L1").single().lenses.single { it.name == "H1x" }
        val night = good.copy(block = 1, low = 61, middle = 70, high = 101, clippedAt = null, black = 64.0, white = 1023.0)
        assertTrue("almost black" in RawLensCheck.faults(lens, night).single())
        assertEquals(emptyList<String>(), RawLensCheck.faults(lens, night, dark = true))
        assertTrue(RawLensCheck.darkRoom(ModeShot.Exposure(28_174_000L, 6400)))
        assertTrue(RawLensCheck.darkRoom(ModeShot.Exposure(41_176_000L, 1600)))
        assertEquals(false, RawLensCheck.darkRoom(ModeShot.Exposure(269_000L, 50)))
    }

    @Test fun aMissingPhotoIsTriedAsInTheLensSearchFirst() {
        val all = RawLensCheck.Way.entries.toSet()
        RawLensCheck.nextRetry(emptyList())!!.let { assertEquals(all, it.ways); assertTrue(it.alone) }
        RawLensCheck.nextRetry(listOf(true))!!.let { assertEquals(all, it.ways); assertEquals(false, it.alone) }
        // Never came, or only without a viewfinder before it: single differences tell nothing.
        assertEquals(null, RawLensCheck.nextRetry(listOf(false)))
        assertEquals(null, RawLensCheck.nextRetry(listOf(true, false)))
        val came = arrayListOf(true, true)
        for (way in RawLensCheck.Way.entries) { assertEquals(setOf(way), RawLensCheck.nextRetry(came)!!.ways); came += false }
        assertEquals(null, RawLensCheck.nextRetry(came))
        assertEquals(null, RawLensCheck.nextRetry(listOf(true, true, true)))
    }

    @Test fun lensLevelsWinOverThePhones() {
        assertEquals(64.0 to 1023.0, RawLensCheck.levels(plain.copy(black = 64.0, white = 1023.0), 256.0 to 4095.0, 1.0 to 2.0))
        assertEquals(256.0 to 4095.0, RawLensCheck.levels(plain, 256.0 to 4095.0, 1.0 to 2.0))
        assertEquals(1.0 to 2.0, RawLensCheck.levels(plain, null, 1.0 to 2.0))
    }

    @Test fun thePieceIsTheCentreOnAWholeColourCell() {
        val w = 2600; val h = 1700
        val b = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until h) for (x in 0 until w) b.putShort((y * w + x) * 2, (x % 8 + y % 8 * 8).toShort())
        val p = RawLensCheck.piece(RawLensCheck.Pixels(b, w * 2, w, h))
        assertEquals(2048 to 1536, p.width to p.height)
        val d = p.data.order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(0, d.getShort(0).toInt()); assertEquals(9, d.getShort(p.stride + 2).toInt())
    }
}
