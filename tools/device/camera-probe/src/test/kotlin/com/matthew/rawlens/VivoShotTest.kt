// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VivoShotTest {
    private fun size(w: Int, h: Int) = VivoShot.Size2(w, h)

    @Test fun sizesStartWithTheCamerasOwn() {
        assertEquals(listOf(size(8192, 6144), size(8160, 6144)), VivoShot.sizes(size(4096, 3072), 2))
        assertEquals(listOf(size(8160, 6144), size(8192, 6144)), VivoShot.sizes(size(4080, 3072), 2))
        assertEquals(listOf(size(8160, 6120), size(8192, 6144)), VivoShot.sizes(size(4080, 3060), 2))
        assertEquals(size(16320, 12288), VivoShot.sizes(size(4080, 3072), 4).first())
    }

    @Test fun fullSizeAsksForTheRightKey() {
        fun names(times: Int) = VivoShot.ways(times).first().keys.map { it.name }.toSet()
        assertTrue("vivo.control.ai_highresolution" in names(2) && "vivo.control.ultra_highresolution" !in names(2))
        assertTrue("vivo.control.ultra_highresolution" in names(4) && "vivo.control.ai_highresolution" !in names(4))
        for (times in listOf(2, 4)) VivoShot.ways(times).let { ways ->
            assertEquals(0x100000L, ways.first().usage)
            // The same reader and keys twice would tell nothing new.
            assertEquals(ways.size, ways.map { it.usage to it.keys }.distinct().size)
        }
    }

    @Test fun proPhonesGetOnlyTheUntriedSettings() {
        for (times in listOf(2, 4)) {
            val new = VivoShot.vivoWays(times) + VivoShot.newWays(times)
            val own = VivoShot.recordedWays(times)
            assertEquals((own + new).map { it.name }, VivoShot.waysFor("V2413", times).map { it.name })
            assertEquals(own.size + VivoShot.ways(times).size + new.size, VivoShot.waysFor("V2454A", times).size)
            assertEquals(setOf("vivo.control.advance_fullsize", "vivo.control.raw_capture_type", "vivo.parameter.highResolutionDngType"), VivoShot.newWays(times).flatMap { it.fresh }.toSet())
            // Names go into the log, so each must say which try it was; one key has one value per scope.
            assertEquals(new.size, new.map { it.name }.toSet().size)
            for (way in new) { assertTrue(way.fresh.isNotEmpty()); assertEquals(way.keys.size, way.keys.map { it.name to it.scope }.toSet().size) }
        }
    }

    @Test fun vivosOwnRequestIsAsRecorded() {
        for ((times, usage, ultra) in listOf(Triple(2, "5,0,1,0,5,0", "0"), Triple(4, "4,1,0,5", "1"))) {
            val way = VivoShot.vivoWays(times).first()
            fun value(name: String) = way.keys.filter { it.name == name }.map { it.value }.distinct().single()
            assertEquals(usage, value("vivo.control.streamsUsage")); assertEquals(ultra, value("vivo.control.ultra_highresolution"))
            assertEquals("74", value("com.vivo.current_ui_module")); assertEquals("2", value("vivo.control.echo.mode"))
            assertEquals(0L, way.usage); assertEquals(VivoShot.Outputs.VIVO, way.outputs)
            (VivoShot.vivoWays(times) + VivoShot.newWays(times)).flatMap { it.keys + it.stillKeys }.forEach { it.validate() }
        }
    }

    @Test fun x300ProsOwnPhotoComesFirstAsItsCameraListedIt() {
        val ways = VivoShot.recordedWays(2)
        assertEquals(ways.first().name, VivoShot.waysFor("V2502A", 2).first().name)
        assertEquals(android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN, ways.first().usage)
        val shared = mapOf("com.vivo.current_ui_module" to "16", "vivo.control.streamsUsage" to "2,1,0", "vivo.control.session.uiSwitch_state" to "0",
            "vivo.control.ai_highresolution" to "1", "vivo.control.advance_fullsize" to "1")
        val pro = mapOf("vivo.control.is_pro_mode" to "1", "vivo.control.isCapture" to "0", "vivo.control.currentModeEx" to "256")
        val echo = "vivo.control.echo.mode"
        val sent = ways.map { way ->
            assertEquals(VivoShot.Outputs.RUNNING_JPEG, way.outputs); assertTrue(way.stillKeys.isEmpty())
            way.keys.onEach { it.validate() }.filter { it.scope == VendorKeyScope.REQUEST }.associate { it.name to it.value }
        }
        assertEquals(listOf(shared + pro + (echo to "1"), shared + (echo to "1"), shared + pro + (echo to "1"), shared + pro + (echo to "1"),
            shared + pro + (echo to "2") + ("vivo.control.is_ProRaw_on" to "1")), sent)
        assertEquals(ways.size, ways.map { it.name }.toSet().size)
        // Nobody has seen its 200 MP request.
        assertTrue(VivoShot.recordedWays(4).isEmpty())
    }

    @Test fun aWrongBlackLevelIsNoticed() {
        fun wrong(real: Int, told: Float?, white: Int) = CameraTests.blackIsWrong(List(4) { real }, told?.let { t -> List(4) { t } }, white)
        assertTrue(wrong(64, 0f, 1023)); assertTrue(!wrong(66, 64f, 1023)); assertTrue(!wrong(1030, 1024f, 16383)); assertTrue(!wrong(64, null, 1023))
    }

    @Test fun exposuresKeepTheBrightnessAndEndWithThePhonesOwn() {
        val own = ModeShot.Exposure(10_000_000L, 950); val all = VivoShot.exposures(own)
        assertEquals(own, all.last()); assertEquals(100 to 95_000_000L, all.first().let { it.iso to it.ns })
        for (e in all) assertTrue(kotlin.math.abs(e.ns * e.iso / (own.ns * own.iso).toDouble() - 1) < 0.01)
        assertEquals(100_000_000L, VivoShot.exposures(ModeShot.Exposure(30_000_000L, 3200)).first().ns)
    }

    @Test fun onlyMainAndTeleAreTried() {
        val s = android.util.Size(4096, 3072)
        fun mm(value: Int) = VivoShot.worthTrying(VivoShot.Rear("2", s, value, "x"))
        assertTrue(mm(24) && mm(85) && !mm(15))
    }

    @Test fun pieceKeepsTheColourPhase() {
        for (length in listOf(3060, 6120, 6144, 8160, 8192, 12288, 16320)) VivoShot.pieceStart(length, 2048).let {
            assertEquals(0, it % 16); assertTrue(it + 2048 <= length)
        }
        assertEquals(0, VivoShot.pieceStart(1000, 1000))
    }
}
