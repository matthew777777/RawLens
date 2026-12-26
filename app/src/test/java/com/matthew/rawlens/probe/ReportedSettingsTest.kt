// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ReportedSettingsTest {
    private val qcom = "org.codeaurora.qcamera3.sensor_meta_data.current_mode"

    private fun find(tags: Set<String>, model: String = "x", id: String = "0", size: Pair<String, String> = "4096" to "3072", facing: String = "BACK") =
        CameraDumpParser.device(id, mapOf("android.scaler.availableStreamConfigurations" to listOf("32", size.first, size.second, "OUTPUT"), "android.lens.facing" to listOf(facing))).let { d ->
            ReportedSettings.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags),
                setOf(id), emptyList(), emptyList(), emptyList(), "", emptyList()), model) }

    @Test fun nothingWithoutTheMakersKeys() {
        assertTrue(find(emptySet()).isEmpty()); assertTrue(find(setOf(qcom)).isEmpty())
        // They are asked for by name on every phone.
        assertTrue(RootSensorScan.ROUTE_TAGS.containsAll(ReportedSettings.TAGS))
    }

    @Test fun samsungGets60FramesOnEveryCamera() {
        val c = find(setOf("samsung.android.control.recordingMaxFps"), id = "2").single()
        assertEquals(60, c.fps)
        assertEquals(VendorKeyScope.SESSION to "60", c.noRoot.single().keys.single().let { it.scope to it.value })
        assertEquals(60, SensorModeProbe.profileOf(SensorModeProbe.plan(listOf(c), setOf("2")).single()).rawPreviewFps)
    }

    @Test fun xiaomiSessionsOnlyOnTheMainCameraOfASnapdragon() {
        val name = "com.xiaomi.sessionparams.clientName"
        assertEquals(listOf(0x9008, 0x9002, 0x900B, 0x900D), find(setOf(name, qcom)).map { it.noRoot.single().operatingMode })
        assertTrue(find(setOf(name, qcom), id = "3").isEmpty()); assertTrue(find(setOf(name)).isEmpty())
        assertEquals(0x900C, find(setOf(name, "xiaomi.hdr.raw.enabled")).single().noRoot.single().operatingMode)
    }

    @Test fun theFNumberIsProvenByTheLens() {
        val c = find(setOf("com.xiaomi.sessionparams.clientName", "com.xiaomi.lens.apertureMode", "com.xiaomi.sessionparams.initAperture"))
        assertEquals(listOf("f/2.8", "f/4.0"), c.map { it.feature })
        // Keys the phone does not know stay out.
        assertTrue(c.none { x -> x.noRoot.single().keys.any { it.name == "com.xiaomi.lens.aperture" } })
        ReportedSettings.aperture("4.0").forEach { it.validate() }
        val a = SensorModeProbe.plan(c, setOf("0")).last()
        fun judge(now: String?, before: String?) = SensorModeProbe.judge(a, a.size, 9, false, 30f, listOfNotNull(now?.let { ReportedSettings.APERTURE to it }).toMap(),
            SensorModeProbe.Baseline(30f, listOfNotNull(before?.let { ReportedSettings.APERTURE to it }).toMap())).first
        assertEquals(SensorModeProbe.Verdict.WORKS, judge("4.0", "1.63"))
        assertEquals(SensorModeProbe.Verdict.FAILED, judge("1.63", "1.63"))
        assertEquals(SensorModeProbe.Verdict.UNCONFIRMED, judge("4.0", null))
        assertEquals(SensorModeProbe.Verdict.UNCONFIRMED, judge(null, "1.63"))
    }

    @Test fun motorolaSetsUpAVideoStreamItNeverFills() {
        val tags = setOf(qcom, "com.lenovo.moto.clientapp.is_motcamera2", "com.lenovo.moto.clientapp.current_mode")
        val route = find(tags).single().noRoot.single()
        assertEquals(listOf(RootSensorScan.Route.Extra(640, 480, encoder = true, filled = false)), route.extras)
        assertTrue(find(tags, facing = "FRONT").isEmpty())
        // RawLens cannot run such a session yet: found, but no lens.
        assertTrue(!SensorModeProbe.usable(SensorModeProbe.plan(find(tags), setOf("0")).single()))
    }

    @Test fun pixelTeleComesLastAndNowhereElse() {
        val tags = setOf("com.google.pixel.experimental2026.comiceMode", "com.google.internal.IsCameraApp1P")
        val tele = "4032" to "3024"
        val c = find(tags, "Pixel 11 Pro", "4", tele).single()
        assertEquals(4, c.noRoot.single().keys.size); assertEquals(2, c.noRoot.single().extras.size)
        assertTrue(find(tags, "Pixel 11 Pro", "2", tele).isEmpty()); assertTrue(find(tags, "Pixel 11", "4", tele).isEmpty())
        assertTrue(find(tags, "Pixel 11 Pro Fold", "4", tele).isEmpty()); assertTrue(find(tags, "Pixel 11 Pro", "4").isEmpty())
        val other = c.copy(why = RootSensorScan.BLIND_WHY, feature = null)
        assertEquals(ReportedSettings.RISKY, SensorModeProbe.plan(listOf(c, other), setOf("4")).last().candidate.why)
    }
}
