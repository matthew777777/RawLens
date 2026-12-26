// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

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

    /** Xiaomi 14 Ultra, 2.08: blurred tele photos and f-number lenses without effect passed the check. */
    @Test fun aDeadAutofocusAndAWrongApertureAreNoticed() {
        assertTrue(RawLensCheck.focusDead(setOf(0), setOf(2.457f)))
        assertTrue(RawLensCheck.focusDead(setOf(0, 6), setOf(2.457f, 2.46f)))
        assertTrue(!RawLensCheck.focusDead(setOf(0, 2), setOf(2.457f)))
        assertTrue(!RawLensCheck.focusDead(setOf(0), setOf(2.457f, 1.2f)))
        assertTrue(!RawLensCheck.focusDead(emptySet(), setOf(1f)))
        val f4 = plain.copy(entries = ReportedSettings.aperture("4.0"))
        assertEquals("the aperture stayed at f/2.0, the lens asks for f/4.0", RawLensCheck.wrongAperture(f4, 2f))
        assertEquals(null, RawLensCheck.wrongAperture(f4, 4f))
        assertEquals(null, RawLensCheck.wrongAperture(f4, null))
        assertEquals(null, RawLensCheck.wrongAperture(plain, 2f))
    }

    /** Xiaomi 14 Ultra, 2.11: the 10x lens passed with the 5x picture. */
    @Test fun aSensorModeThatDidNotStartIsNoticed() {
        val zoom = plain.copy(entries = listOf(VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, VendorKeyScope.REQUEST, "3")))
        assertTrue("mode 1" in RawLensCheck.otherMode(zoom, "1")!!)
        for (now in listOf("3", null, "not a number")) assertEquals(null, RawLensCheck.otherMode(zoom, now))
        assertEquals(null, RawLensCheck.otherMode(plain, "1"))
    }

    @Test fun theLightIsMeasuredFromTheRaw() {
        assertEquals(16.0, RawLensCheck.missingLight(65, 64.0, 1023.0), 1e-9)
        assertEquals(1.0, RawLensCheck.missingLight(160, 64.0, 1024.0), 1e-9)
        assertEquals(ModeShot.Exposure(4_304_000L, 50), RawLensCheck.brighter(ModeShot.Exposure(269_000L, 50), 16.0, 50..12800))
        val night = RawLensCheck.brighter(ModeShot.Exposure(33_333_333L, 100), 8.0, 50..12800)
        assertEquals(33_333_333L, night.ns); assertEquals(800.0, night.iso.toDouble(), 1.0)
    }

    @Test fun aZoomThatNeverStartedIsAFault() {
        val six = DeviceLensProfiles.Lens("6x", "5", quad = true, quadCheck = true, entries = listOf(
            VendorKeyEntry("org.codeaurora.qcamera3.sessionParameters.EnableInsensorZoom", VendorKeyType.INT, VendorKeyScope.REQUEST, "1"),
            VendorKeyEntry(VendorSensorModePolicy.ZOOM_RATIO, VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "2.0")))
        assertTrue("did not start" in RawLensCheck.faults(six, good).single())
        assertEquals(emptyList<String>(), RawLensCheck.faults(six, good.copy(block = 2)))
    }

    @Test fun aDarkRoomIsNoFault() {
        val lens = DeviceLensProfiles.matching("CPH2653", "OP5D55L1").single().lenses.single { it.name == "H1x" }
        val night = good.copy(block = 1, low = 61, middle = 70, high = 101, clippedAt = null, black = 64.0, white = 1023.0)
        assertTrue("almost black" in RawLensCheck.faults(lens, night).single())
        assertEquals(emptyList<String>(), RawLensCheck.faults(lens, night, dark = true))
        assertTrue(RawLensCheck.darkRoom(ModeShot.Exposure(28_174_000L, 6400)))
        assertTrue(RawLensCheck.darkRoom(ModeShot.Exposure(41_176_000L, 1600)))
        assertEquals(false, RawLensCheck.darkRoom(ModeShot.Exposure(269_000L, 50)))
        // Xiaomi 15, H23: the room as the viewfinder saw it, and the photo whose mode stops at ISO 700.
        assertTrue(RawLensCheck.darkRoom(ModeShot.Exposure(50_000_000L, 3195)))
        assertEquals(false, RawLensCheck.darkRoom(ModeShot.Exposure(50_000_000L, 700)))
    }

    /** vivo X100 Ultra, check 1.91: 9999 us, ISO 1305 in daylight, called ready by the phone and "WORKS" by us. */
    @Test fun aWhitePhotoFromAnExposureThatNeverMovedIsAFault() {
        val white = good.copy(low = 344, middle = 1023, high = 1023, clippedAt = 1023)
        assertTrue("never moved" in RawLensCheck.faults(plain, white, still = true).single())
        assertEquals(emptyList<String>(), RawLensCheck.faults(plain, white))
        assertEquals(emptyList<String>(), RawLensCheck.faults(plain, good, still = true))
    }

    /** Sharp SH-51D, check 1.89: 269 us, ISO 50 in a dark room with a lamp, called "WORKS". */
    @Test fun aLampDoesNotHideAnExposureThatNeverSettled() {
        val lamp = good.copy(low = 63, middle = 64, high = 338)
        assertTrue("never settled" in RawLensCheck.faults(plain, lamp, searching = true).single())
        assertEquals(emptyList<String>(), RawLensCheck.faults(plain, lamp))
        assertEquals(emptyList<String>(), RawLensCheck.faults(plain, lamp, dark = true, searching = true))
        assertEquals(emptyList<String>(), RawLensCheck.faults(plain, good, searching = true))
    }

    @Test fun onlyAViewfinderThatStaysAwayStartsTheWaysBack() {
        assertTrue(RawLensCheck.returnFailed("after photo 1 the viewfinder did not come back: the viewfinder session was refused"))
        assertEquals(false, RawLensCheck.returnFailed("photo 1 did not arrive")); assertEquals(false, RawLensCheck.returnFailed(null))
        val notBack = "after photo 1 the viewfinder did not come back: x"
        val photo = LensPhoto(8160, 6144, separateSession = true, preview = LensStream(640, 480, 0L, 35))
        assertEquals(RawLensCheck.Return.entries.toList(), RawLensCheck.waysBack(photo, notBack))
        assertEquals(emptyList<RawLensCheck.Return>(), RawLensCheck.waysBack(photo, null))
        // Already throws the frames away: only a quicker way is of interest, also when it works.
        val quicker = listOf(RawLensCheck.Return.SILENT, RawLensCheck.Return.ONE)
        assertEquals(quicker, RawLensCheck.waysBack(photo.copy(plainPreview = true), null))
        assertEquals(quicker, RawLensCheck.waysBack(photo.copy(plainPreview = true), notBack))
        assertEquals(emptyList<RawLensCheck.Return>(), RawLensCheck.waysBack(photo.copy(plainPreview = true), "photo 1 did not arrive"))
        assertEquals(emptyList<RawLensCheck.Return>(), RawLensCheck.waysBack(null, notBack))
        // Motorola: a burst already takes one session, so there is nothing quicker to look for.
        assertEquals(emptyList<RawLensCheck.Return>(), RawLensCheck.waysBack(photo.copy(plainPreview = true, burstInSession = true), null))
    }

    @Test fun theLensSearchTakesTheSamePhoto() {
        val lens = DeviceLensProfiles.matching("motorola signature", "vantage").single().lenses.single { it.name == "48MP" }
        val photo = RawLensCheck.searchTries(lens, afterQuad = false).single()
        assertTrue(photo.unlistedSize && photo.route.beside && photo.route.operatingMode == 0 && photo.cameraId == "2")
        assertEquals(setOf("com.lenovo.moto.quadra_cfa.do_remosaic", "com.lenovo.moto.clientapp.is_motcamera2"), photo.route.keys.map { it.name }.toSet())
        val both = RawLensCheck.searchTries(lens, afterQuad = true)
        assertEquals(listOf(32777, 0), both.map { it.route.operatingMode })
        // As RootSensorScan asks: two bytes and an int, on the request only.
        assertEquals(listOf(VendorKeyType.BYTE, VendorKeyType.BYTE, VendorKeyType.INT), both.first().route.keys.map { it.type })
        assertTrue(both.first().route.keys.all { it.scope == VendorKeyScope.REQUEST })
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
        // No single one was enough: everything but one, each of them, whatever comes of it.
        for (way in RawLensCheck.Way.entries) {
            val next = RawLensCheck.nextRetry(came)!!
            assertEquals(all - way, next.ways); assertTrue(next.text.startsWith("all but: ") && way.text in next.text); came += way.ordinal % 2 == 0
        }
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
