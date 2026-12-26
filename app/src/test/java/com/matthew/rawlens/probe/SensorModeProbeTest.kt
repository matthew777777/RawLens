// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import com.matthew.rawlens.SensorModeProbe.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SensorModeProbeTest {
    private val size = MtkImgsensorElf.Size(4096, 2304)
    private val key = VendorKeyEntry("org.codeaurora.qcamera3.sensor_meta_data.current_mode", VendorKeyType.INT, VendorKeyScope.REQUEST, "9")
    private fun cand(fps: Int = 60, offered: Boolean = true, why: String = "60 fps", ids: List<String> = listOf("5", "0")) =
        RootSensorScan.Candidate("HAL id 0", 9, "4096x2304@60", why,
            listOf(RootSensorScan.Route("current_mode [9]", listOf(key)), RootSensorScan.Route("per lens", probe = false)),
            emptyList(), ids, size, fps, offered)

    @Test fun planSkipsUnprobeableRoutesAndPrefersPublicIds() {
        val p = SensorModeProbe.plan(listOf(cand()), setOf("0"))
        assertEquals(listOf("0"), p.map { it.cameraId })
        assertTrue(p.all { it.route.probe })
    }

    @Test fun verdicts() {
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val base = SensorModeProbe.Baseline(30f, mapOf("x.current_mode" to "2"))
        assertEquals(Verdict.FAILED, SensorModeProbe.judge(a, null, 0, false, 0f, emptyMap(), base).first)
        assertEquals(Verdict.FAILED, SensorModeProbe.judge(a, MtkImgsensorElf.Size(4096, 3072), 5, false, 30f, emptyMap(), base).first)
        assertEquals(Verdict.FAILED, SensorModeProbe.judge(a, size, 5, true, 30f, emptyMap(), base).first)
        // The HAL's own mode report counts; an echo of the key we set does not.
        assertEquals(Verdict.WORKS, SensorModeProbe.judge(a, size, 5, false, 59f, mapOf("x.current_mode" to "9"), base).first)
        assertEquals(Verdict.UNCONFIRMED, SensorModeProbe.judge(a, size, 5, false, 30f, mapOf(key.name to "9"), base).first)
        assertEquals(Verdict.WORKS, SensorModeProbe.judge(a, size, 40, false, 59f, emptyMap(), base).first)
        assertEquals(Verdict.UNCONFIRMED, SensorModeProbe.judge(a, size, 40, false, 30f, emptyMap(), base).first)
        val hidden = SensorModeProbe.plan(listOf(cand(fps = 15, offered = false, why = "size not offered by HAL")), setOf("0")).first()
        // Noise from a dark room is not flat, but it is no picture either (S22 Ultra, 108 MP, 2026-12-23).
        assertEquals(Verdict.UNCONFIRMED, SensorModeProbe.judge(hidden, size, 2, false, 0f, emptyMap(), null).first)
        assertEquals(Verdict.WORKS, SensorModeProbe.judge(hidden, size, 2, false, 0f, emptyMap(), base, crop = 1, picture = true).first)
    }

    @Test fun fpsAndTags() {
        val stamps = (0 until 20).map { it * 16_666_667L }
        assertEquals(60f, SensorModeProbe.measuredFps(stamps), 0.5f)
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        assertEquals("60FPS", SensorModeProbe.tagOf(a))
        fun tag(fps: Float) = SensorModeProbe.tagOf(SensorModeProbe.Outcome(a, Verdict.WORKS, "", fps = fps))
        assertEquals("60FPS", tag(59.9f))
        assertEquals("a 60 fps mode that ran at 30 is not a 60 fps lens", "MODE ${a.candidate.index}", tag(30f))
        assertEquals(60, SensorModeProbe.profileOf(a).rawPreviewFps)
    }

    @Test fun deeperCodesProveAModeButPackedBytesDoNot() {
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val base = SensorModeProbe.Baseline(30f, emptyMap(), SensorModeProbe.Levels(64, 1023, 0f))
        // Unihertz Titan 2: the 14-bit key only multiplies the 10-bit codes by 16.
        assertEquals(SensorModeProbe.Verdict.FAILED, SensorModeProbe.judge(a, size, 21, false, 12f, emptyMap(), base, SensorModeProbe.Levels(1008, 6336, 0.9f, 16)).first)
        assertEquals(SensorModeProbe.Verdict.WORKS, SensorModeProbe.judge(a, size, 21, false, 12f, emptyMap(), base, SensorModeProbe.Levels(1008, 6336, 0.9f, 1)).first)
        fun verdict(max: Int, above: Float) =
            SensorModeProbe.judge(a, size, 5, false, 30f, emptyMap(), base, SensorModeProbe.Levels(256, max, above)).first
        assertEquals(Verdict.WORKS, verdict(4095, 0.3f))
        assertEquals(Verdict.UNCONFIRMED, verdict(65535, 0.9f))
        assertEquals(Verdict.UNCONFIRMED, verdict(1030, 0.001f))
    }

    /** A made-up scene seen at [zoom] around its centre, [dx] = how far the phone moved, [gain] = exposure change. */
    private fun view(zoom: Float, dx: Float = 0f, gain: Float = 1f, seed: Int = 1): SensorModeProbe.View {
        val r = java.util.Random(seed.toLong())
        val blobs = List(60) { floatArrayOf(r.nextFloat(), r.nextFloat(), 0.02f + 0.06f * r.nextFloat(), r.nextFloat() * 400) }
        val w = SensorModeProbe.View.W; val h = SensorModeProbe.View.H
        return SensorModeProbe.View(FloatArray(w * h) { n ->
            val x = 0.5f + ((n % w + 0.5f) / w - 0.5f) / zoom + dx; val y = 0.5f + ((n / w + 0.5f) / h - 0.5f) / zoom
            64 + gain * (50 + blobs.sumOf { b -> (b[3] * Math.exp(-((x - b[0]) * (x - b[0]) + (y - b[1]) * (y - b[1])) / (2.0 * b[2] * b[2]))) }.toFloat()) + r.nextGaussian().toFloat() * 4
        })
    }

    @Test fun sensorZoomIsSeenInThePicture() {
        for (seed in 1..20) {
            val normal = view(1f, seed = seed)
            assertEquals(1, view(1f, 0.01f, 1.7f, seed).cropOf(normal))
            assertEquals(2, view(2f, 0.01f, 0.6f, seed).cropOf(normal))
            assertTrue(view(4f, 0f, 1f, seed).cropOf(normal) in setOf(0, 4))
            assertEquals(0, view(1f, seed = seed + 100).cropOf(normal)) // another scene
        }
        assertEquals(4, view(4f).cropOf(view(1f)))
        assertEquals(3, view(3f).cropOf(view(1f), asked = 3))
        assertEquals(1, view(1f).cropOf(view(1f), asked = 3))
        val flat = SensorModeProbe.View(FloatArray(SensorModeProbe.View.W * SensorModeProbe.View.H) { 64f })
        assertEquals(0, flat.cropOf(view(1f)))
    }

    @Test fun zoomAndFinerCodesAreProof() {
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val base = SensorModeProbe.Baseline(30f, emptyMap(), SensorModeProbe.Levels(1024, 16368, 0f, 16))
        fun verdict(step: Int, crop: Int) = SensorModeProbe.judge(a, size, 5, false, 30f, emptyMap(), base,
            SensorModeProbe.Levels(1024, 16000, 0f, step), crop).first
        assertEquals(Verdict.WORKS, verdict(16, 2))
        assertEquals(Verdict.WORKS, verdict(1, 1))
        assertEquals(Verdict.UNCONFIRMED, verdict(16, 1))
        assertEquals("ISZ 2x", SensorModeProbe.tagOf(SensorModeProbe.Outcome(a, Verdict.WORKS, "", crop = 2)))
    }

    /** Xiaomi 14, 2026-12-24: 14-bit camera, modes 39-41 give 10-bit codes; modes 4 and 13 stop after one frame. */
    @Test fun tenBitLevelsAndStoppedStreams() {
        val told = SensorModeProbe.Told(1025f, 16383)
        assertEquals(SensorModeProbe.Told(64f, 1023), SensorModeProbe.levelsFor(SensorModeProbe.Levels(87, 341, 0f), told))
        assertEquals(null, SensorModeProbe.levelsFor(SensorModeProbe.Levels(87, 341, 0f), SensorModeProbe.Told(64f, 1023)))
        assertEquals(null, SensorModeProbe.levelsFor(SensorModeProbe.Levels(1248, 3392, 0f, 16), told))
        // Xiaomi 14 Ultra, 50 MP on the 3.2x: 14-bit codes under 10-bit names.
        val ten = SensorModeProbe.Told(64f, 1023)
        assertEquals(1024 to 16383, SensorModeProbe.photoLevels(SensorModeProbe.Levels(1008, 10798, 0f, 2), ten))
        assertEquals(null, SensorModeProbe.photoLevels(SensorModeProbe.Levels(60, 1023, 0f), ten))
        assertEquals(null, SensorModeProbe.photoLevels(SensorModeProbe.Levels(1008, 6992, 0f, 16), told))
        // A dark frame of the 14-bit mode itself.
        assertEquals(null, SensorModeProbe.levelsFor(SensorModeProbe.Levels(1010, 1023, 0f), told))
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        assertEquals(false, SensorModeProbe.usable(SensorModeProbe.Outcome(a, Verdict.WORKS, "", frames = 1)))
        assertEquals(true, SensorModeProbe.usable(SensorModeProbe.Outcome(a, Verdict.WORKS, "", frames = 40)))
        // Hidden cameras are entered without a frame count.
        assertEquals(true, SensorModeProbe.usable(SensorModeProbe.Outcome(a, Verdict.WORKS, "")))
    }

    /** Motorola Signature: every result names the mode the sensor really ran. */
    @Test fun theSensorsOwnModeNumberDecides() {
        val a = SensorModeProbe.plan(listOf(cand(fps = 30)), setOf("0")).first() // asks for mode 9
        val key = "com.qti.sensorbps.mode_index"; val lens = "android.logicalMultiCamera.activePhysicalId"
        val base = SensorModeProbe.Baseline(30f, mapOf(key to "1", lens to "2"))
        fun verdict(mode: String, active: String = "2", crop: Int = 0) =
            SensorModeProbe.judge(a, size, 5, false, 30f, mapOf(key to mode, lens to active), base, crop = crop, picture = true).first
        assertEquals(Verdict.WORKS, verdict("9"))
        assertEquals(Verdict.UNCONFIRMED, verdict("3"))
        assertEquals(Verdict.FAILED, verdict("1"))
        assertEquals(Verdict.FAILED, verdict("1", crop = 1))
        assertEquals(Verdict.FAILED, verdict("1", active = "5", crop = 2)) // another lens is no sensor zoom
    }

    /** vivo X100 Ultra: every unlisted size is refused without vivo's own-camera permission. */
    @Test fun vivoSizesAreAskedAgainWithThePermission() {
        val full = MtkImgsensorElf.Size(8192, 6144)
        val normal = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        fun big(index: Int, video: Boolean = false, to: MtkImgsensorElf.Size = full) = normal.copy(size = to, unlistedSize = true,
            candidate = normal.candidate.copy(index = index, size = to), route = RootSensorScan.Route("r$index", video = video))
        fun forced(a: SensorModeProbe.Attempt) = a.copy(route = a.route.copy(keys = listOf(
            VendorKeyEntry("vivo.control.forceSensorMode", VendorKeyType.INT, VendorKeyScope.REQUEST, "1"))))
        val done = big(0); val open = big(11); val video43 = MtkImgsensorElf.Size(4096, 2304); val small = forced(big(8, to = video43))
        val named = forced(big(13))
        val all = listOf(normal, done, small, big(9, to = video43), open, named, big(12, video = true))
        val outcomes = listOf(SensorModeProbe.Outcome(done, Verdict.WORKS, ""), SensorModeProbe.Outcome(open, Verdict.FAILED, ""))
        val again = SensorModeProbe.withVivoGate(all, outcomes, vcf = false)
        assertEquals(listOf(named.slot, open.slot, small.slot), again.map { it.slot })
        assertTrue(again.all { it.route.vivoGate && it.route.text.endsWith("vivo permission") })
        assertEquals(listOf(true, true, false), again.map { SensorModeProbe.usable(it) }) // RawLens holds it for photos only
        assertEquals(listOf(named.slot, open.slot), SensorModeProbe.withVivoGate(all, outcomes, vcf = true).map { it.slot })
    }

    @Test fun theStableVivoRouteComesFirstAndCrashersAreNoLens() {
        val full = MtkImgsensorElf.Size(16320, 12288)
        val normal = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val key = listOf(VendorKeyEntry("vivo.control.forceSensorMode", VendorKeyType.INT, VendorKeyScope.REQUEST, "0"))
        val plain = normal.copy(size = full, unlistedSize = true, route = RootSensorScan.Route("plain", key))
        val beside = plain.copy(route = RootSensorScan.Route("beside", key, beside = true))
        assertEquals(listOf(false, true), SensorModeProbe.withVivoGate(listOf(beside, plain), emptyList(), vcf = false).map { it.route.beside })
        val works = SensorModeProbe.Outcome(plain, Verdict.WORKS, "", block = 4)
        assertTrue(SensorModeProbe.usable(works)) // 200 MP: RawLens stores 4x4 photos as 2x2 sums
        assertEquals(4, SensorModeProbe.recipeOf(works)!!.photo!!.block)
        assertTrue(!SensorModeProbe.usable(works.copy(attempt = normal))) // but has no 4x4 live view
        val crashed = works.copy(crashedAfter = true)
        assertTrue(!SensorModeProbe.usable(crashed))
        assertEquals(1, SensorModeProbe.withVivoGate(listOf(plain), listOf(crashed), vcf = true).size) // so another route is still tried
    }

    @Test fun quadPixelsAtTheBinnedSizeAreLikelyZoom() {
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        fun tag(crop: Int, block: Int) = SensorModeProbe.tagOf(SensorModeProbe.Outcome(a, Verdict.WORKS, "", fps = 30f, crop = crop, block = block))
        assertEquals("ISZ 2x?", tag(0, 2))
        assertEquals("ISZ 4x?", tag(0, 4)) // 200 MP tele, X100 Ultra mode 7
        assertEquals("ISZ 2x", tag(2, 2))
        assertTrue(tag(1, 2) != "ISZ 2x?" && tag(0, 1) != "ISZ 2x?") // the same view was seen, or binned pixels
    }

    @Test fun noiseIsNoPicture() {
        val r = java.util.Random(4)
        val noise = SensorModeProbe.View(FloatArray(SensorModeProbe.View.W * SensorModeProbe.View.H) { 65f + r.nextGaussian().toFloat() })
        assertTrue(!noise.picture)
        for (seed in 1..20) assertTrue(view(1f, seed = seed).picture)
        assertTrue(view(1f, gain = 0.05f).picture) // dim, yet a picture
    }

    @Test fun colourBlocksAreMeasured() {
        val colour = doubleArrayOf(180.0, 260.0, 262.0, 150.0)
        val r = java.util.Random(5)
        fun phases(b: Int) = DoubleArray(24 * 24) { i -> colour[(i / 24 / b % 2) * 2 + i % 24 / b % 2] + r.nextGaussian() * 8 }
        for (b in 1..4) assertEquals(b, SensorModeProbe.blockOf(phases(b)))
        assertEquals(0, SensorModeProbe.blockOf(DoubleArray(24 * 24) { 64 + r.nextGaussian() }))
    }

    @Test fun aHiddenLensIsReachedLikeInRawLens() {
        assertEquals(listOf("5", "0/5"), SensorModeProbe.routesTo("5", listOf("0")) { false })
        assertEquals(listOf("5", "0-5", "0/5"), SensorModeProbe.routesTo("5", listOf("0")) { it == "0-5" })
        assertEquals(listOf("0"), SensorModeProbe.routesTo("0", emptyList()) { true })
    }

    /** realme RMX5131, 2026-12-23. */
    @Test fun licensedKeysAndRepeatedRoutes() {
        assertTrue(SensorModeProbe.needsLicence("afterEndConfigure:608: The com.matthew.rawlens.probe uses cameraUnit but authentication fails."))
        assertTrue(!SensorModeProbe.needsLicence("session refused") && !SensorModeProbe.needsLicence(null))
        val c = cand(fps = 15)
        val once = SensorModeProbe.plan(listOf(c), setOf("0"))
        assertEquals(once.size, SensorModeProbe.plan(listOf(c, c.copy(index = 18)), setOf("0")).size)
    }

    /** Motorola Signature, 2026-12-24: which size the sensor really read. */
    @Test fun aBigBufferFromASmallModeIsNoFullSize() {
        fun s(w: Int, h: Int) = MtkImgsensorElf.Size(w, h)
        val modes = listOf(s(8000, 6000), s(4000, 3000), s(4000, 3000), s(4000, 3000), s(8000, 4500)).mapIndexed { i, z -> CameraDumpParser.SensorMode(i, z, 30) }
        val a = SensorModeProbe.plan(listOf(cand(fps = 30)), setOf("0")).first().copy(size = s(8000, 6000), unlistedSize = true)
        fun check(mode: Int) = SensorModeProbe.checkSize(SensorModeProbe.Outcome(a, Verdict.UNCONFIRMED, "",
            modeValues = mapOf("com.qti.sensorbps.mode_index" to "$mode")), modes, mapOf(3 to 14))
        assertEquals(Verdict.FAILED, check(3).verdict); assertTrue(check(3).note.contains("4000x3000 RAW14"))
        assertEquals(Verdict.UNCONFIRMED, check(4).verdict)
        assertEquals(Verdict.WORKS, check(0).verdict)
        assertEquals("", check(99).note)
        val seen = SensorModeProbe.checkSize(SensorModeProbe.Outcome(a, Verdict.UNCONFIRMED, "", details = "codes 1024..9000",
            modeValues = mapOf("com.qti.sensorbps.mode_index" to "3")), modes)
        assertTrue("a fake size still says what its pixels are", seen.note.endsWith("[codes 1024..9000]"))
    }

    @Test fun aSmallFrameInABigBufferIsRecognised() {
        assertEquals("buffer full", SensorModeProbe.layout(List(8) { 0.01f }))
        assertEquals("only the first quarter of the rows filled", SensorModeProbe.layout(listOf(0f, 0f, 1f, 1f, 1f, 1f, 1f, 1f)))
        assertEquals("only the top left corner filled", SensorModeProbe.layout(listOf(0f, 1f, 0f, 1f, 1f, 1f, 1f, 1f)))
        // realme 14 Pro+: modes 2 (centre of the sensor) and 1 (all of it), as the phone sent them.
        val size = MtkImgsensorElf.Size(4096, 3072)
        val centre = "0,0,0,0,2,0,0,0,0,0,0,0,0,8,0,0,0,6,0,0,0,16,0,0,0,12,0,0,0,0,0,0"
        assertEquals(2, SensorModeProbe.namedZoom(centre, 2, size))
        assertEquals(0, SensorModeProbe.namedZoom("0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,16,0,0,0,12,0,0,0,0,0,0", 1, size))
        assertEquals(0, SensorModeProbe.namedZoom(centre, 10, size)); assertEquals(0, SensorModeProbe.namedZoom("x", 2, size)); assertEquals(0, SensorModeProbe.namedZoom(null, 2, size))
        assertEquals("only 2 of 8 parts filled", SensorModeProbe.layout(listOf(1f, 1f, 1f, 1f, 1f, 1f, 0f, 0f)))
        // Xiaomi 14 Ultra, 50 MP photo saved without a result: 10-bit codes on a camera that lists 14 bits came out black.
        assertEquals(SensorModeProbe.Told(64f, 1023), SensorModeProbe.rangeOf(SensorModeProbe.Levels(66, 414, 0f), SensorModeProbe.Told(16383 / 16f, 16383)))
        assertTrue(SensorModeProbe.layout(listOf(0f, 0f, 0f, 0f, 0f, 0.3f, 0.6f, 0.7f)).startsWith("zeros per part"))
        // Unihertz Titan 2: "8192x6144" with the 4096x3072 picture in its corner was saved as a 50 MP lens.
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first().copy(unlistedSize = true)
        fun verdict(filled: String?) = SensorModeProbe.judge(a, a.size, 4, false, 0f, emptyMap(), null, picture = true, filled = filled).first
        assertEquals(Verdict.FAILED, verdict(SensorModeProbe.layout(listOf(0f, 1f, 0f, 1f, 1f, 1f, 1f, 1f))))
        // POCO F7: the sensor ran its 50 MP mode, the lower half stayed empty, and better routes were then skipped.
        assertEquals(Verdict.FAILED, verdict(SensorModeProbe.layout(listOf(0f, 0f, 0f, 0f, 1f, 1f, 1f, 1f))))
        // Galaxy S24 Ultra, 200 MP: 52 % zeros in every part, columns 8-15 of every 16, counted as a working lens in 1.38.
        val half = List(16) { if (it < 8) 0f else 1f }
        assertEquals("only 8 of every 16 columns filled", SensorModeProbe.layout(List(8) { 0.52f }, half))
        assertEquals("only 8 of every 16 columns filled", SensorModeProbe.layout(List(8) { 0.52f }, List(16) { (it % 2).toFloat() }))
        assertEquals("buffer full", SensorModeProbe.layout(List(8) { 0.01f }, List(16) { 0.02f }))
        assertEquals(Verdict.FAILED, verdict(SensorModeProbe.layout(List(8) { 0.52f }, half)))
        assertEquals(Verdict.UNCONFIRMED, verdict("buffer full"))
        assertEquals(Verdict.UNCONFIRMED, verdict(null))
    }

    /** Xiaomi 15 with a OnePlus system, 2026-12-24: its main DCG modes crash the camera outside session type 37379. */
    @Test fun sessionTypesComeFromThePhonesOwnLog() {
        val log = "12-23 01:02:20 operation_mode:61441,videowidth:0,videoheight:0,fps:0,logicalCameraId:0\n" +
            "12-23 08:04:39 operation_mode:37379,videowidth:0,videoheight:0,fps:30,logicalCameraId:0\n" +
            "12-23 08:04:39 Power input DXG,currentSensorMode, 20\n12-23 08:04:39 [boardSensorTemp 27046][currentPower 1906784]\n" +
            "12-23 08:04:43 Power out DXG,currentSensorMode, -1\n12-23 08:04:44 Power input DXG,currentSensorMode, 20\n"
        val seen = RootSensorScan.seenSessions(log)
        assertEquals(listOf(RootSensorScan.SeenSession("0", 37379, 20)), seen)

        val normal = MtkImgsensorElf.Size(4096, 3072); val wide = MtkImgsensorElf.Size(4096, 2560)
        val modes = listOf(CameraDumpParser.SensorMode(1, normal, 30), CameraDumpParser.SensorMode(19, wide, 30), CameraDumpParser.SensorMode(20, wide, 30))
        fun device(id: String) = CameraDumpParser.Device(id, "p", "BACK", normal, setOf(normal), emptySet(), emptyList(), emptyList(), 0, sensorModes = modes)
        fun plan(sessions: List<RootSensorScan.SeenSession>, tag: String) = SensorModeProbe.plan(RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(),
            CameraDumpParser.Dump(listOf(device("0"), device("2")), 0, emptyList(), setOf("org.codeaurora.qcamera3.sensor_meta_data.current_mode", tag)),
            setOf("0", "2"), emptyList(), emptyList(), emptyList(), "", emptyList(), sessions = sessions)), setOf("0", "2")).filter { it.candidate.index == 20 }
        for (id in listOf("0", "2")) {
            val tries = plan(seen, "xiaomi.x.y").filter { it.cameraId == id }
            assertEquals("the proven session goes first", 37379, tries.first().route.operatingMode)
            assertEquals(wide, tries.first().size)
            assertTrue(SensorModeProbe.usable(tries.first()))
            assertTrue("the CamX-table alternate 0x8031 is also tried", tries.any { it.route.operatingMode == 0x8031 })
            val padded = tries.filter { it.route.size != null }
            assertTrue(padded.isNotEmpty() && padded.all { it.size == normal && !it.unlistedSize && !SensorModeProbe.usable(it) })
            assertEquals("one mode, one lens", 1, tries.map { it.slot }.toSet().size)
        }
        // Without root nothing is known: still tried on a Xiaomi, after the plain key; never elsewhere.
        assertTrue(plan(emptyList(), "xiaomi.x.y").first().route.operatingMode == 0 && plan(emptyList(), "xiaomi.x.y").any { it.route.operatingMode == 37379 })
        assertTrue(plan(emptyList(), "com.lenovo.x").none { it.route.operatingMode == 37379 })
    }

    @Test fun theKernelNamesTheModeThatReallyRan() {
        val line = "[101206.468743] CAM_INFO: CAM-SENSOR: cam_sensor_handle_res_info: 265: Sensor[dada_sunny_ovx9100_wide_ii-0] Feature: 0x0 updated for " +
            "request id: 0, res index: 1, width: 4096, height: 3072, capability: NORMAL SHDR(1EXP) 2PD, fps: 30 "
        val one = SensorModeProbe.kernelMode(line)!!
        assertEquals(SensorModeProbe.KernelMode(1, MtkImgsensorElf.Size(4096, 3072), "NORMAL SHDR(1EXP) 2PD"), one)
        assertEquals(null, SensorModeProbe.kernelMode("CAM_INFO: CAM-SENSOR: cam_sensor_power_up: 2087"))
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val o = SensorModeProbe.Outcome(a, Verdict.WORKS, "x"); val wanted = one.copy(index = a.candidate.index)
        assertEquals(Verdict.WORKS, SensorModeProbe.checkKernel(o, emptyList()).verdict)
        assertEquals(Verdict.WORKS, SensorModeProbe.checkKernel(o, listOf(one.copy(index = 99), wanted)).verdict)
        assertEquals(Verdict.UNCONFIRMED, SensorModeProbe.checkKernel(o, listOf(one.copy(index = 99))).verdict)
        assertEquals("the picture is stronger proof", Verdict.WORKS, SensorModeProbe.checkKernel(o.copy(block = 2), listOf(one.copy(index = 99))).verdict)
    }

    @Test fun aLensCarriesItsNumberWithinTheLengthOfAName() {
        assertEquals("50MP 7", SensorModeProbe.numbered("50MP", 7))
        assertEquals("ISZ 2x? 12", SensorModeProbe.numbered("ISZ 2x?", 12))
        assertEquals("MODE 48 23", SensorModeProbe.numbered("MODE 48", 23))
        assertTrue(SensorModeProbe.numbered("?ISZ 2x?", 112).let { it.length <= VirtualLens.MAX_TAG && it.endsWith(" 112") })
    }

    /** Galaxy S21+, camera 50: 64 MP RAW is on Samsung's own list and in the mode table, and only the kind of session is unknown. */
    @Test fun aSizeOnSamsungsListIsAskedForInManyKindsOfSession() {
        val full = MtkImgsensorElf.Size(9248, 6936); val normal = MtkImgsensorElf.Size(4624, 3468)
        val d = CameraDumpParser.Device("50", "p", "BACK", normal, setOf(normal), emptySet(), emptyList(), emptyList(), 0,
            vendorRawSizes = mapOf(full to "80C10004"),
            sensorModes = listOf(CameraDumpParser.SensorMode(0, full, 15), CameraDumpParser.SensorMode(4, normal, 30)))
        val tags = setOf("samsung.android.control.shootingMode", "org.codeaurora.qcamera3.sensor_meta_data.current_mode")
        val all = SensorModeProbe.fullSizes(listOf(d), tags, mapOf("50" to SensorModeProbe.Reach("50", null, null))).filter { it.size == full }
        assertEquals("one search, and the repeated RAW apart", 1, all.filterNot { it.route.live }.map { it.slot }.distinct().size)
        assertEquals(1, all.count { it.route.live })
        assertEquals(8, all.count { "beside a screen preview" in it.route.text })
        assertEquals(4, all.count { it.route.jpeg && !it.route.marks })
        assertEquals(listOf(3, 3, 2, 2, 1, 1), all.map { it.route.company }.filter { it > 0 })
        assertEquals(8, all.count { it.route.previewKeys })
        assertEquals(17, all.count { "mark, cameraClient" in it.route.text && !it.route.previewKeys })
        assertTrue("RawLens cannot make such a session yet", all.filter { it.route.marks }.none(SensorModeProbe::usable))
        assertEquals(32, all.count { "from Samsung's list, session type" in it.route.text })
        // Each is a session of its own: one refusal must not cancel the others.
        val ways = all.filter { it.route.screen && !it.route.previewKeys }
        assertEquals(ways.size, ways.map(SensorModeProbe::sessionOf).distinct().size)
        // A key only on the photo changes nothing about the session.
        val (alone, keyed) = listOf(false, true).map { k -> all.first().let { it.copy(route = RootSensorScan.Route(if (k) "b" else "a", if (k) listOf(VendorKeyEntry("x.y", VendorKeyType.INT, VendorKeyScope.REQUEST, "1")) else emptyList())) } }
        assertEquals(SensorModeProbe.sessionOf(alone), SensorModeProbe.sessionOf(keyed))
        assertEquals(27, all.count { "from Samsung's list, shootingMode" in it.route.text })
        val plain = SensorModeProbe.fullSizes(listOf(d.copy(vendorRawSizes = emptyMap())), tags, mapOf("50" to SensorModeProbe.Reach("50", null, null)))
        assertFalse(plain.any { it.route.screen })
    }

    /** A Galaxy's second main camera, hidden until the probe opens it as Samsung's camera app. */
    @Test fun aCameraThatShowsUpLateIsAskedForItsFullSize() {
        for ((normal, want) in listOf(MtkImgsensorElf.Size(4624, 3468) to MtkImgsensorElf.Size(9248, 6936), MtkImgsensorElf.Size(4624, 3472) to MtkImgsensorElf.Size(9248, 6944))) {
            val d = CameraDumpParser.Device("50", "p", "BACK", normal, setOf(normal), emptySet(), emptyList(), emptyList(), 0)
            val all = SensorModeProbe.fullSizes(listOf(d), emptySet(), mapOf("50" to SensorModeProbe.Reach("50", null, null)))
            assertTrue(all.isNotEmpty() && all.all { it.cameraId == "50" && it.unlistedSize })
            val asked = SensorModeProbe.asCaller("com.sec.android.app.camera", all, emptyList())
            assertEquals(want, asked.first().size)
            assertTrue(asked.all { it.route.callerPackage == "com.sec.android.app.camera" })
            assertTrue(asked.all { SensorModeProbe.dangerous(it, rawHidden = false, samsung = true, exynos = true, restarts = emptySet()) })
            assertFalse(asked.any { SensorModeProbe.dangerous(it, rawHidden = false, samsung = true, exynos = false, restarts = emptySet()) })
        }
    }

    /** Xiaomi 15 (OnePlus system), 1.23: 50 MP came only from camera 2 itself, beside a preview; RAW alone only through 0/2. */
    @Test fun photosAndOrdinaryModesTakeTheirOwnWayIn() {
        val view = SensorModeProbe.View(FloatArray(SensorModeProbe.View.W * SensorModeProbe.View.H) { 100f + it % SensorModeProbe.View.W })
        fun reach(id: String, company: Boolean) = SensorModeProbe.Reach(id, SensorModeProbe.Baseline(30f, emptyMap(), view = view, company = company), null)
        assertTrue(view.picture)
        val plan = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val plain = plan.copy(route = RootSensorScan.Route("p")); val photo = plan.copy(route = RootSensorScan.Route("q", beside = true))
        val both = SensorModeProbe.best(listOf(reach("2", true), reach("0/2", false)))!!
        assertEquals("0/2", both.idFor(plain)); assertEquals("2", both.idFor(photo))
        assertEquals(listOf("0/2"), both.idsFor(plain))
        val dcg = plain.copy(cameraId = "2", route = plain.route.copy(operatingMode = 0x9203))
        assertEquals(listOf("0/2", "2"), both.idsFor(dcg))
        val alone = SensorModeProbe.best(listOf(reach("2", false), reach("0/2", false)))!!
        assertEquals("2", alone.idFor(plain)); assertEquals("2", alone.idFor(photo))
        val only = SensorModeProbe.best(listOf(reach("2", true)))!!
        assertEquals("2", only.idFor(plain)); assertEquals("2", only.idFor(photo))
        // RawLens has to run that preview as well, for ordinary lenses and for the viewfinder of a photo lens.
        for (a in listOf(plain, photo)) {
            val o = SensorModeProbe.Outcome(a, Verdict.WORKS, "", block = 1, company = true)
            val recipe = SensorModeProbe.recipeOf(o)!!
            assertEquals(LensStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888), recipe.companion)
            assertEquals(mapOf("k" to recipe), LensRecipe.parse(LensRecipe.toJson(mapOf("k" to recipe)), strict = true))
        }
    }

    /** Galaxy M35: 8160x6120 restarted the phone twice, and the photo route at the same size would have been next. */
    @Test fun sizesThatCanRestartThePhoneAreLeftOut() {
        val a = SensorModeProbe.plan(listOf(cand()), setOf("0")).first()
        val big = a.copy(unlistedSize = true); val normal = a.copy(unlistedSize = false)
        val step = "camera ${big.cameraId} ${big.size} RAW beside a preview"
        assertTrue(SensorModeProbe.dangerous(big, rawHidden = true, samsung = true, exynos = false, restarts = emptySet()))
        assertFalse(SensorModeProbe.dangerous(normal, rawHidden = true, samsung = true, exynos = false, restarts = setOf(step)))
        assertFalse(SensorModeProbe.dangerous(big, rawHidden = false, samsung = true, exynos = false, restarts = emptySet()))
        assertFalse(SensorModeProbe.dangerous(big, rawHidden = true, samsung = false, exynos = false, restarts = emptySet()))
        assertTrue(SensorModeProbe.dangerous(big, rawHidden = true, samsung = false, exynos = false, restarts = setOf("camera 9 1x1 x")))
        assertTrue(SensorModeProbe.dangerous(big, rawHidden = false, samsung = false, exynos = false, restarts = setOf(step)))
        assertFalse(SensorModeProbe.dangerous(big, rawHidden = false, samsung = false, exynos = false, restarts = setOf("camera 9 1x1 x")))
        // Galaxy S24: camera 0 did it first, then 0/5, the same sensor.
        assertTrue(SensorModeProbe.dangerous(big, rawHidden = false, samsung = true, exynos = false, restarts = setOf("camera 0/5 ${big.size} RAW")))
        assertTrue(SensorModeProbe.dangerous(big, rawHidden = false, samsung = true, exynos = true, restarts = emptySet()))
        assertFalse(SensorModeProbe.dangerous(normal, rawHidden = false, samsung = true, exynos = true, restarts = setOf(step)))
    }

    /** nubia NX713J, 1.26: the phone named mode 2 (60 fps) while frames came at 30. */
    @Test fun aFastModeMustBeFast() {
        val a = SensorModeProbe.plan(listOf(cand(fps = 60)), setOf("0")).first().copy(unlistedSize = false)
        val key = "com.qti.sensorbps.mode_index"
        fun judge(fps: Float, crop: Int = 0, attempt: SensorModeProbe.Attempt = a) = SensorModeProbe.judge(attempt, attempt.size, 30, false, fps,
            mapOf(key to "9"), SensorModeProbe.Baseline(30f, mapOf(key to "1")), crop = crop).first
        assertEquals(Verdict.UNCONFIRMED, judge(30f)); assertEquals(Verdict.WORKS, judge(60f))
        assertEquals("the picture proves it", Verdict.WORKS, judge(30f, crop = 2))
        assertEquals("not a fast mode", Verdict.WORKS, judge(30f, attempt = a.copy(candidate = cand(fps = 30))))
    }

    @Test fun otherQualcommPhonesTryTheModeOnThePhotoAlone() {
        val normal = MtkImgsensorElf.Size(4096, 3072); val full = MtkImgsensorElf.Size(8192, 6144)
        val device = CameraDumpParser.Device("0", "p", "BACK", normal, setOf(normal), emptySet(), emptyList(), emptyList(), 0,
            sensorModes = listOf(CameraDumpParser.SensorMode(0, full, 30), CameraDumpParser.SensorMode(1, normal, 30)))
        fun photos(tag: String) = SensorModeProbe.plan(RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(),
            CameraDumpParser.Dump(listOf(device), 0, emptyList(), setOf("org.codeaurora.qcamera3.sensor_meta_data.current_mode", tag)),
            setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())), setOf("0")).filter { it.route.text.endsWith("on the photo only") }
        val nubia = photos("com.zte.camera.sessionParameters.feature").single()
        assertTrue(nubia.route.beside && nubia.size == full && SensorModeProbe.usable(nubia) && nubia.route.useCase == 0L)
        assertTrue(photos("xiaomi.x.y").isEmpty() && photos("vivo.control.forceSensorMode").isEmpty())
    }

    /** Full sizes the phone refused are asked for again under another app's name, and the lens profile keeps that name. */
    @Test fun refusedSizesAreAskedForAsAnotherApp() {
        val full = SensorModeProbe.plan(listOf(cand()), setOf("0")).first().copy(size = MtkImgsensorElf.Size(8192, 6144), unlistedSize = true)
        val beside = full.copy(route = RootSensorScan.Route("b", beside = true)); val live = full.copy(route = RootSensorScan.Route("l", live = true))
        fun out(a: SensorModeProbe.Attempt, v: Verdict, note: String = "") = SensorModeProbe.Outcome(a, v, note)
        val again = SensorModeProbe.asCaller("com.android.camera", listOf(full, full, beside), listOf(out(full, Verdict.FAILED), out(beside, Verdict.FAILED)))
        assertEquals(2, again.size); assertTrue(again.all { it.route.callerPackage == "com.android.camera" && it.route.text.endsWith(" as com.android.camera") })
        assertEquals(1, SensorModeProbe.asCaller("x.y", listOf(full, beside), listOf(out(beside, Verdict.FAILED, SensorModeProbe.CRASHED))).size)
        // With root the kernel's words follow the note (Motorola Signature: crashed again under every name).
        assertEquals(1, SensorModeProbe.asCaller("x.y", listOf(full, beside), listOf(out(beside, Verdict.FAILED, SensorModeProbe.CRASHED + ". Kernel: mode 0"))).size)
        assertTrue(SensorModeProbe.asCaller("x.y", listOf(full, beside), listOf(out(beside, Verdict.WORKS))).isEmpty())
        assertTrue(SensorModeProbe.asCaller("x.y", listOf(full.copy(unlistedSize = false)), emptyList()).isEmpty())
        assertTrue(live.slot != full.slot)
        val recipe = SensorModeProbe.recipeOf(out(again.last(), Verdict.WORKS))!!
        assertEquals("com.android.camera", recipe.callerPackage)
        val one = mapOf("k" to recipe, "l" to LensRecipe(callerPackage = "a.b"))
        assertEquals(one, LensRecipe.parse(LensRecipe.toJson(one), strict = true))
        assertTrue(runCatching { LensRecipe.parse("""{"k":{"callerPackage":"no spaces, please"}}""", strict = true) }.isFailure)
    }

    @Test fun trustedAppsAreReadFromThePhone() {
        assertEquals(listOf("org.codeaurora.snapcam", "com.android.camera"), CallerNames.inProperties(
            "[ro.x]: [com.no]\n[vendor.camera.aux.packagelist]: [org.codeaurora.snapcam,com.android.camera]\n[ro.com.google.lens.oem_camera_package]: [com.android.camera]\n"))
        // Xiaomi 15, EcoInfo.json and cameracustomize.json.
        val config = """{"miviAppWhiteList": {"version": "4.0.1", "packageNames": [ {"packageName": "com.xiaomi.camera.mivi"}, {"packageName": "com.ss.android.ugc.aweme"} ]},
            "ApkFunctionType":"ScanWhitelist", "ApkTable" :["com.didi.sdk.app"], "ApkFunctionType":"Whitelist", "ApkTable" :["com.zhihu.android", "com.a.b.LoginActivity"], "z": ["com.other"]}"""
        val listed = CallerNames.inConfig(config)
        assertEquals(listOf("com.xiaomi.camera.mivi", "com.ss.android.ugc.aweme", "com.zhihu.android"), listed)
        val plan = CallerNames.plan("Xiaomi", listOf("com.android.camera"), listed, "me.x")
        assertEquals(listOf("com.android.camera", "com.ss.android.ugc.aweme", "com.xiaomi.scanner", "com.xiaomi.camera.mivi", "com.zhihu.android"), plan)
        // A switched-off name is left out and nothing new comes in for it.
        assertEquals(plan - "com.xiaomi.scanner", CallerNames.plan("Xiaomi", listOf("com.android.camera"), listed, "me.x", off = setOf("com.xiaomi.scanner")))
        assertTrue(CallerNames.plan("nubia", listOf("me.x"), emptyList(), "me.x").let { "me.x" !in it && it.size == 3 })
        assertTrue(CallerNames.inConfig("").isEmpty())
    }

    /** POCO X8 Pro, 1.79: its 50 MP photo was taken right after opening and burnt out. */
    @Test fun aListedFullSizePhotoWaitsForTheExposure() {
        val plain = RootSensorScan.Route("open camera 2 directly")
        assertTrue(SensorModeProbe.warmsUpAlone(photo = true, beside = false, unlisted = false, route = plain))
        assertFalse(SensorModeProbe.warmsUpAlone(photo = false, beside = false, unlisted = false, route = plain))
        assertFalse(SensorModeProbe.warmsUpAlone(photo = true, beside = true, unlisted = false, route = plain))
        assertFalse(SensorModeProbe.warmsUpAlone(photo = true, beside = false, unlisted = true, route = plain))
        assertFalse(SensorModeProbe.warmsUpAlone(photo = true, beside = false, unlisted = false, route = plain.copy(maxRes = true)))
    }

    /** Zenfone 9, camera 3: the normal list has no RAW, the slow one has 8192x6144. */
    @Test fun rawInTheListOfSlowSizesCounts() {
        assertEquals(listOf("8192x6144"), SensorModeProbe.bothLists({ emptyArray() }, { arrayOf("8192x6144") }))
        assertEquals(listOf("4096x3072", "8192x6144"), SensorModeProbe.bothLists({ arrayOf("4096x3072") }, { arrayOf("4096x3072", "8192x6144") }))
        assertEquals(listOf("4096x3072"), SensorModeProbe.bothLists({ arrayOf("4096x3072") }, { throw IllegalStateException() }))
        assertEquals(emptyList<String>(), SensorModeProbe.bothLists<String>({ null }, { null }))
    }
}
