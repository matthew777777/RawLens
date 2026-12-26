// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class RootSensorScanTest {
    private val sample = """
== Camera HAL device device@1.1/internal/0 (v1.2) static information: ==
  API2 camera characteristics:
      android.lens.facing (80005): byte[1]
        [BACK ]
      android.sensor.info.pixelArraySize (f0006): int32[2]
        [4080 3060 ]
      android.scaler.availableStreamConfigurations (d000a): int32[12]
        [34 4080 3060 INPUT ]
        [32 4080 3060 OUTPUT ]
        [35 1920 1080 OUTPUT ]
      com.mediatek.seamlessfeature.availableCellFullSensorIds (801e0004): int32[1]
        [0 ]
      com.xiaomi.camera.supportedfeatures.beautyMakeup (9101000e): byte[1]
        [1 ]
== Camera HAL device device@1.1/internal/3 (v1.2) static information: ==
      android.logicalMultiCamera.physicalIds (1a0000): byte[4]
        [0 2 ]
== Vendor tags: ==
    0x80000000 (gesturemode) with type 1 (int32) defined in section com.mediatek.facefeature
    0x80000001 (asdmode) with type 1 (int32) defined in section com.mediatek.facefeature
""".trimIndent()

    @Test fun parsesDumpsys() {
        val d = CameraDumpParser.parse(sample)
        assertEquals(listOf("0", "3"), d.devices.map { it.id })
        val main = d.devices[0]
        assertEquals("BACK", main.facing)
        assertEquals(MtkImgsensorElf.Size(4080, 3060), main.pixelArray)
        assertEquals(setOf(MtkImgsensorElf.Size(4080, 3060)), main.rawSizes)
        assertEquals(listOf("com.mediatek.seamlessfeature.availableCellFullSensorIds"), main.hints.map { it.first })
        assertEquals(listOf("0", "2"), d.devices[1].physicalIds)
        assertEquals(2, d.vendorTagCount)
        assertTrue("com.mediatek.facefeature.asdmode" in d.vendorTags)
    }


    /** Poco F7 cam0 (real dump excerpt): CamX table + Xiaomi vendor RAW key, binned sizes public. */
    private val f7 = """
== Camera HAL device device@1.1/internal/0 (v1.2) static information: ==
      android.lens.facing (80005): byte[1]
        [BACK ]
      android.scaler.availableStreamConfigurations (d000a): int32[4]
        [32 4096 3072 OUTPUT ]
      org.quic.camera2.sensormode.info.SensorModeTable (800d0000): int32[47]
        [15 3 8192 6144 ]
        [15 8192 6144 15 ]
        [4096 3072 30 4096 ]
        [3072 30 4096 3072 ]
        [30 8192 4608 15 ]
        [4096 2304 30 4096 ]
        [2304 30 4096 2304 ]
        [30 4096 2304 60 ]
        [4096 2560 30 4096 ]
        [2560 30 4096 2560 ]
        [60 1920 1080 120 ]
        [1920 1080 240 ]
      xiaomi.scaler.availableRawStreamConfigurations (81bc0004): int32[8]
        [32 4096 3072 0 ]
        [32 4096 2304 0 ]
== Vendor tags: ==
    0x80000000 (current_mode) with type 1 (int32) defined in section org.codeaurora.qcamera3.sensor_meta_data
""".trimIndent()

    @Test fun qualcommModeTableCandidates() {
        val dump = CameraDumpParser.parse(f7)
        val d = dump.devices.single()
        assertEquals(15, d.sensorModes.size)
        assertEquals(CameraDumpParser.SensorMode(0, MtkImgsensorElf.Size(8192, 6144), 15), d.sensorModes[0])
        assertEquals(CameraDumpParser.SensorMode(14, MtkImgsensorElf.Size(1920, 1080), 240), d.sensorModes[14])
        assertEquals("xiaomi.scaler.availableRawStreamConfigurations", d.vendorRawSizes[MtkImgsensorElf.Size(4096, 2304)])
        val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), dump, setOf("0"), emptyList(), emptyList(),
            emptyList(), "f7\n", emptyList())
        val c = RootSensorScan.candidates(inputs).associateBy { it.index }
        assertTrue(c.getValue(0).why.contains("not offered"))
        assertTrue(c.getValue(0).noRoot.joinToString { it.text }.contains("current_mode [0]"))
        assertTrue(c.getValue(0).root.joinToString().contains("exposeFullSizeForQCFA=TRUE"))
        assertTrue(c.getValue(0).noRoot.joinToString { it.text }.contains("0x100000"))
        assertTrue(c.getValue(6).why.contains("vendor key"))
        assertTrue(c.getValue(6).noRoot.joinToString { it.text }.contains("xiaomi.scaler.availableRawStreamConfigurations"))
        assertTrue(c.getValue(9).why.contains("60 fps"))
        assertTrue(2 !in c) // 4096x3072@30 is the public binned stream
        assertTrue(c.getValue(3).why.contains("same size and speed as mode 2")) // could be DCG or a crop
        println(RootSensorScan.report(inputs))
    }

    /** Full report from a folder collected on a phone: ROOTSCAN_DIR=<dir with ko/, dumpsys.txt, sensors.txt>. */
    /** Galaxy S24 Ultra, 2026-12-24: 1.38 tried the photo way only on its 200 MP mode, never on the 50 MP one beside it. */
    @Test fun a200MpSensorAlsoGetsItsFiftyMegapixelPhotos() {
        fun s(w: Int, h: Int) = MtkImgsensorElf.Size(w, h)
        val normal = s(4080, 3060)
        val modes = listOf(s(16320, 12240), s(8160, 6120), s(8000, 4500), s(4000, 3000)).mapIndexed { n, z -> CameraDumpParser.SensorMode(n, z, 30) }
        val d = CameraDumpParser.Device("0", "p", "BACK", normal, setOf(normal), emptySet(), emptyList(), emptyList(), 0, sensorModes = modes)
        val found = RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(),
            setOf("samsung.android.control.shootingMode", "samsung.android.control.adaptivePixelMode")),
            setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList()))
        fun photos(index: Int) = found.first { it.index == index }.noRoot.filter { "Galaxy" in it.text }.map { it.raw10 }
        assertEquals(listOf(false, true), photos(0))
        assertEquals(listOf(false), photos(1))
        assertEquals(emptyList<Boolean>(), photos(2))
    }

    /** Sharp SH-51D, 2026-12-24: 7936x5952 is in the mode table and in the maximum-resolution map, and 1.38 never asked for it. */
    @Test fun aMaximumResolutionSizeIsAskedForBesideAModeTable() {
        val normal = MtkImgsensorElf.Size(3968, 2976); val big = MtkImgsensorElf.Size(7936, 5952)
        val modes = listOf(big, normal).mapIndexed { n, z -> CameraDumpParser.SensorMode(n, z, 30) }
        fun plan(maxRes: Set<MtkImgsensorElf.Size>) = CameraDumpParser.Device("0", "p", "BACK", normal, setOf(normal), maxRes, emptyList(), emptyList(), 0,
            sensorModes = modes).let { d -> SensorModeProbe.plan(RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(),
                CameraDumpParser.Dump(listOf(d), 0, emptyList(), emptySet()), setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())), setOf("0")) }
        val asked = plan(setOf(big)).filter { it.route.maxRes }
        // Android's own way beside a preview and alone, and the same with the session type that picks mode 0.
        assertEquals(listOf(big, big, big), asked.map { it.size })
        assertEquals(setOf(0, 0x10000), asked.map { it.route.operatingMode }.toSet())
        assertEquals("0", SensorModeProbe.Reach("2/0", null, null).idFor(asked.first()))
        // The third run (2026-12-25) sent the photo before the exposure had settled: a preview comes first now.
        assertTrue(asked.first().route.beside)
        assertTrue(asked.any { !it.route.beside && !it.route.video })
        assertTrue(asked.filter { it.route.video }.none { SensorModeProbe.usable(it) })
        // Fourth run: one full frame. It is a photo and becomes a lens; only the photo itself carries the pixel mode.
        val works = SensorModeProbe.Outcome(asked.first(), SensorModeProbe.Verdict.WORKS, "", frames = 1)
        assertTrue(SensorModeProbe.isPhoto(works.attempt) && SensorModeProbe.usable(works))
        val photo = SensorModeProbe.recipeOf(works)!!.photo!!
        assertTrue(photo.maxResolution && photo.separateSession && photo.cpuUsage && !photo.vendorUsage && photo.preview != null)
        assertTrue(photo.stillEntries.none { it.name == "android.sensor.pixelMode" })
        assertTrue(plan(emptySet()).none { it.route.maxRes })
    }

    /** Pixel 8 Pro, 2026-12-26: 50 MP is listed as RAW10 only, and the hidden cameras open only through camera 0. */
    @Test fun aPackedMaximumResolutionIsAskedForAsRaw10() {
        fun asked(vararg formats: String) = CameraDumpParser.device("3", mapOf(
            "android.sensor.info.pixelArraySize" to listOf("4000", "3000"),
            "android.scaler.availableStreamConfigurations" to listOf("32", "4000", "3000", "OUTPUT"),
            "android.scaler.availableStreamConfigurationsMaximumResolution" to formats.flatMap { listOf(it, "8000", "6000", "OUTPUT") })).let { d ->
            SensorModeProbe.plan(RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(),
                CameraDumpParser.Dump(listOf(d), 0, emptyList(), emptySet()), setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())), setOf("0"))
        }.filter { it.route.maxRes }
        val packed = asked("37")
        assertTrue(packed.size >= 2 && packed.all { it.route.raw10 && "RAW10" in it.route.text })
        assertTrue(asked("32", "37").let { it.isNotEmpty() && it.none { a -> a.route.raw10 } })
        val behind = SensorModeProbe.Reach("0/3", null, null, direct = false)
        assertEquals(listOf("0/3"), behind.idsFor(packed.first()))
        assertEquals("3", behind.copy(direct = true).idFor(packed.first()))
        val photo = SensorModeProbe.recipeOf(SensorModeProbe.Outcome(packed.first { it.route.beside }, SensorModeProbe.Verdict.WORKS, "", frames = 1))!!.photo!!
        assertTrue(photo.format == 37 && photo.maxResolution && photo.cpuUsage && !photo.vendorUsage)
    }

    @Test fun reportFromCollectedFolder() {
        val dir = System.getenv("ROOTSCAN_DIR")?.let(::File)
        assumeTrue(dir != null && dir.isDirectory)
        val inputs = RootSensorScan.collect(dir!!, setOf("0", "1"), "test\n")
        val text = RootSensorScan.report(inputs)
        val plan = SensorModeProbe.plan(RootSensorScan.candidates(inputs), setOf("0", "1"))
        File(dir, "report-jvm.txt").writeText(text + "\n== Probe plan (${plan.size})\n" +
            plan.joinToString("\n") { "  cam ${it.cameraId} ${it.size}${if (it.unlistedSize) " unlisted" else ""}: ${it.label}" } + "\n")
        println(text)
        assertTrue(inputs.errors.toString(), inputs.errors.isEmpty())
        assertTrue(inputs.drivers.isNotEmpty() || inputs.dump?.devices.orEmpty().any { it.sensorModes.isNotEmpty() })
    }

    /** Without root a phone may show only sizes: each must become a probe-able candidate with no invented mode. */
    @Test fun sizesWithoutModeTableBecomeCandidates() {
        val vendorKey = "samsung.android.scaler.availableRawStreamConfigurations"
        val d = CameraDumpParser.device("0", mapOf(
            "android.sensor.info.pixelArraySize" to listOf("4000", "3000"),
            "android.scaler.availableStreamConfigurations" to listOf("32", "4000", "3000", "OUTPUT"),
            "android.scaler.availableStreamConfigurationsMaximumResolution" to listOf("32", "8160", "6120", "OUTPUT"),
            vendorKey to listOf("32", "4000", "2252", "0")))
        val dump = CameraDumpParser.Dump(listOf(d), 0, emptyList(),
            setOf("samsung.android.sensor.pixelMode", "vivo.control.forceSensorMode"))
        val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), dump, setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())
        val c = RootSensorScan.candidates(inputs).associateBy { it.size }
        assertEquals(setOf(MtkImgsensorElf.Size(8160, 6120), MtkImgsensorElf.Size(4000, 2252)), c.keys)
        val full = c.getValue(MtkImgsensorElf.Size(8160, 6120))
        assertTrue(full.noRoot.any { r -> r.keys.any { it.name == "android.sensor.pixelMode" && it.value == "1" } })
        assertTrue(full.noRoot.any { r -> r.keys.any { it.name == "samsung.android.sensor.pixelMode" } })
        // No number is known for this phone: only a full-size photo tries the ones other vivo phones use.
        assertTrue(c.getValue(MtkImgsensorElf.Size(4000, 2252)).noRoot.none { r -> r.keys.any { it.name == "vivo.control.forceSensorMode" } })
        assertTrue(full.noRoot.any { r -> r.beside && r.keys.any { it.name == "vivo.control.forceSensorMode" } })
        val plan = SensorModeProbe.plan(c.values.toList(), setOf("0"))
        assertTrue(plan.isNotEmpty() && plan.all { it.unlistedSize && "-1" !in it.label })
    }

    /** Unihertz Titan 2, 2026-12-25: 8192x6144 came back with the 12 MP picture in a corner. */
    @Test fun mediatekFullSizeIsAskedTogetherWithTheSensorMode() {
        val d = CameraDumpParser.device("0", mapOf("android.scaler.availableStreamConfigurations" to listOf("32", "4096", "3072", "OUTPUT")))
        fun routes(tags: Set<String>): List<RootSensorScan.Route> {
            val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags),
                setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())
            val plan = SensorModeProbe.plan(RootSensorScan.candidates(inputs), setOf("0"))
            // Told apart by the session, or a refused one would hide the next.
            assertTrue(plan.all { it.unlistedSize })
            return plan.filter { it.size == MtkImgsensorElf.Size(8192, 6144) }.map { it.route }
        }
        val seamless = "com.mediatek.seamlessfeature"; val capture = "com.mediatek.control.capture"
        val all = routes(setOf("$seamless.forceSensorMode", "$seamless.configCellFullSensorIds", "$seamless.configSensorScenarios",
            "$seamless.sensorScenario", "$capture.remosaicenable", "$capture.processRaw.enable"))
        fun List<RootSensorScan.Route>.with(name: String) = filter { r -> r.keys.any { it.name == name } }
        assertEquals(15, all.with("$seamless.forceSensorMode").size)
        assertTrue(all.with("$seamless.forceSensorMode").all { r -> r.keys.any { it.name == "$seamless.configCellFullSensorIds" } })
        val scenario = all.with("$seamless.configSensorScenarios")
        assertEquals("0,1,3", scenario.first().keys.first { it.name == "$seamless.configSensorScenarios" }.value)
        assertEquals("0,3", scenario.first().keys.single { it.name == "$seamless.sensorScenario" }.value)
        assertEquals(10, scenario.size)
        assertTrue(all.any { it.jpegShot && it.beside })
        // Older chips without the seamless keys, and other makers, get none of it.
        assertTrue(routes(setOf("$capture.remosaicenable")).none { r -> r.keys.any { seamless in it.name } })
        assertTrue(routes(setOf("samsung.android.control.shootingMode")).none { r -> r.keys.any { "mediatek" in it.name } })
    }

    @Test fun makersFullSizeKeysAreTriedAndUnknownOnesFoundByName() {
        val d = CameraDumpParser.device("0", mapOf("android.scaler.availableStreamConfigurations" to listOf("32", "4096", "3072", "OUTPUT")))
        fun routes(vararg tags: String): List<RootSensorScan.Route> {
            val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags.toSet()),
                setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())
            return SensorModeProbe.plan(RootSensorScan.candidates(inputs), setOf("0")).filter { it.size.width == 8192 || it.size.width == 16384 }.map { it.route }
        }
        val moto = routes("com.lenovo.moto.quadra_cfa.do_remosaic", "com.lenovo.moto.control.session_mode")
        assertTrue(moto.any { r -> r.keys.any { it.name.endsWith("session_mode") && it.value == "2" } && r.keys.any { it.name.endsWith("do_remosaic") } })
        assertTrue(routes("com.huawei.capture.metadata.professionalMode").any { "Huawei" in it.text })
        val xiaomi = routes("xiaomi.remosaic.enabled")
        assertTrue(xiaomi.any { it.operatingMode == 0x900E && !it.raw10 && it.useCase == 0x80103L })
        assertTrue(xiaomi.any { it.useCase == 0x80106L && it.raw10 })
        // Found by name: switches yes, facts and keys that already have a route no.
        val known = setOf("com.maker.capture.fullSizeEnable", "com.maker.highpixel.mode", "com.maker.highres.supported", "com.maker.remosaic.type",
            "xiaomi.remosaic.enabled", "com.lenovo.moto.quadra_cfa.high_resolution_sizes", "com.maker.beauty.level")
        assertEquals(listOf("com.maker.capture.fullSizeEnable", "com.maker.highpixel.mode"), RootSensorScan.unknownFullKeys(known))
        // The whole name counts, but what the last two parts say comes first. A maker's name alone says nothing.
        assertEquals(listOf("com.maker.highpixel.mode", "com.oplus.highpicture.professional.enable", "com.oplus.ultra.high.resolution.enable", "com.oplus.ultra.resolution.mode"),
            RootSensorScan.unknownFullKeys(setOf("com.oplus.ultra.resolution.mode", "com.oplus.ultra.high.resolution.enable", "com.maker.highpixel.mode",
                "com.oplus.highpicture.professional.enable", "com.oplus.highpicture.professional.exposureTime", "com.oplus.high.picturesize",
                "com.maker.video.ultra.resolution.mode", "com.remosaic.beauty.level")))
        assertTrue(routes("com.oplus.ultra.resolution.mode").any { r -> r.beside && r.keys.any { it.name == "com.oplus.ultra.resolution.mode" && it.value == "1" } })
        assertTrue(routes("com.maker.highpixel.mode").any { r -> r.beside && r.keys.any { it.name == "com.maker.highpixel.mode" && it.value == "1" } })
        assertTrue(routes("com.maker.beauty.level").none { it.keys.isNotEmpty() })
    }

    @Test fun sizesNamedByAnyMakerListAreTriedAsRaw() {
        val normal = "android.scaler.availableStreamConfigurations" to listOf("32", "4096", "3072", "OUTPUT")
        fun found(vararg keys: Pair<String, List<String>>): List<RootSensorScan.Candidate> {
            val d = CameraDumpParser.device("0", mapOf(normal, *keys))
            return RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), emptySet()),
                setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList()))
        }
        // A size no other phone has, in the three shapes makers use: width and height, a stream list for YUV, and text.
        for (list in listOf("com.huawei.device.capabilities.HighPixelCallbackStreamSize" to listOf("4096", "3072", "8224", "6176"),
            "com.vivo.scaler.availableStreamConfigurations" to listOf("35", "8224", "6176", "0", "35", "4096", "3072", "0"),
            "vivo.control.image_sizes" to listOf("8224x6176"))) {
            val first = found(list).first()
            assertEquals(MtkImgsensorElf.Size(8224, 6176), first.size)
            assertTrue(first.why, "named by ${list.first}" in first.why)
        }
        // Not a multiple of the normal RAW, or a key that is no size: only the known guesses stay.
        val guesses = found().map { it.size }
        assertTrue(guesses.isNotEmpty())
        assertEquals(guesses, found("com.maker.picture.size" to listOf("9000", "5000")).map { it.size })
        assertEquals(guesses, found("com.maker.tuning.level" to listOf("8224", "6176")).map { it.size })
        // Listed as RAW: the list itself is used, nothing is guessed.
        val raw = found("com.huawei.device.capabilities.hwCaptureRawStreamConfigurations" to listOf("32", "8224", "6176", "0"))
        assertEquals(listOf(MtkImgsensorElf.Size(8224, 6176)), raw.map { it.size })
        assertTrue("vendor key" in raw.single().why)
        // A small RAW list beside a big photo list: both.
        assertEquals(listOf(MtkImgsensorElf.Size(4096, 2304), MtkImgsensorElf.Size(8224, 6176)), found(
            "com.maker.availableRawStreamConfigurations" to listOf("32", "4096", "2304", "0"), "com.maker.photo_sizes" to listOf("8224", "6176")).map { it.size })
    }

    @Test fun modeNumbersAreTriedBlindlyOnlyWithoutATable() {
        val d = CameraDumpParser.device("0", mapOf("android.scaler.availableStreamConfigurations" to listOf("32", "4080", "3060", "OUTPUT")))
        fun inputs(tags: Set<String>) = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags),
            setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())
        val blind = RootSensorScan.blindCandidates(inputs(setOf("com.mediatek.seamlessfeature.forceSensorMode")), setOf("0"))
        assertEquals(RootSensorScan.BLIND_MODES, blind.map { it.index })
        assertEquals("0,9", blind[9].noRoot.single().keys.first().value)
        assertTrue(RootSensorScan.blindCandidates(inputs(emptySet()), setOf("0")).isEmpty())
        val transsion = setOf("com.mediatek.control.capture.remosaicenable", "com.transsion.remosaiccustomsensormode")
        assertEquals("9", RootSensorScan.blindCandidates(inputs(transsion), setOf("0"))[9].noRoot.single().keys.single().value)
        assertTrue(RootSensorScan.blindCandidates(inputs(setOf("com.mediatek.seamlessfeature.forceSensorMode")), emptySet()).isEmpty())
        // Higher numbers only where owners name them.
        assertEquals(RootSensorScan.BLIND_MODES + listOf(33, 34, 42), RootSensorScan.blindCandidates(inputs(setOf(OppoNativeFullRes.MODE_KEY)), setOf("0")).map { it.index })
        assertEquals(RootSensorScan.BLIND_MODES + 32, RootSensorScan.blindCandidates(inputs(setOf("vivo.control.forceSensorMode")), setOf("0")).map { it.index })
    }

    /** Synthetic file in the layout of the Edge 50 Pro one: a full-size mode, a binned RAW12 one and a centre crop. */
    private fun sensorModule(): ByteArray {
        val listAt = 0xcc; val names = listOf("sensorName", "resolutionInfo", "resolutionData", "streamConfiguration", "streamConfiguration", "streamConfiguration")
        val offsets = listOf(0 to 8, 16 to 16, 32 to 3 * 268, 1000 to 60, 1100 to 120, 1300 to 60)
        val data = listAt + names.size * 60
        val b = java.nio.ByteBuffer.allocate(data + 1500).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        "QTI Chromatix Header".toByteArray().copyInto(b.array())
        listOf(0xa8, 3, 0, listAt, names.size * 60, 1, data, 1500, 2, 0, 0).forEachIndexed { i, v -> b.putInt(0xa0 + 4 * i, v) }
        names.forEachIndexed { i, n ->
            val o = listAt + 60 * i
            b.putInt(o, 1001 + i).putInt(o + 48, offsets[i].first).putInt(o + 52, offsets[i].second)
            n.toByteArray().copyInto(b.array(), o + 4)
        }
        "ov50e".toByteArray().copyInto(b.array(), data)
        b.putInt(data + 16 + 8, 3).putInt(data + 16 + 12, 1003)
        fun mode(i: Int, streams: Int, id: Int, bin: Int, fps: Double) {
            val o = data + 32 + 268 * i
            b.putInt(o + 28, streams).putInt(o + 32, id).putInt(o + 64, bin).putInt(o + 68, bin).putDouble(o + 72, fps)
        }
        fun stream(at: Int, vararg v: Int) = v.forEachIndexed { i, x -> b.putInt(data + at + 8 + 4 * i, x) }
        mode(0, 1, 1004, 1, 21.8); stream(1000, 0x2b, 0, 0, 8192, 6144, 10)
        mode(1, 2, 1005, 2, 30.0); stream(1100, 0x2c, 0, 0, 4096, 3072, 12); stream(1160, 0x2b, 0, 0, 4096, 768, 10)
        mode(2, 1, 1006, 1, 30.0); stream(1300, 0x2b, 2048, 1536, 4096, 3072, 10)
        return b.array()
    }
    @Test fun qualcommSensorModuleTellsModesApart() {
        val bytes = sensorModule()
        val m = QcomSensorModule.parse(bytes)!!
        assertEquals("ov50e", m.sensor)
        assertEquals(listOf(10, 12, 10), m.modes.map { it.bits })
        assertEquals(listOf(false, true, false), m.modes.map { it.pdaf })
        assertEquals(1, m.modes[1].exposures)
        assertEquals(null, QcomSensorModule.parse(bytes.copyOf(600)))
        assertEquals(null, QcomSensorModule.parse(ByteArray(4096)))
        val full = MtkImgsensorElf.Size(8192, 6144); val binned = MtkImgsensorElf.Size(4096, 3072)
        val d = CameraDumpParser.Device("0", "p", "BACK", binned, setOf(binned), emptySet(), emptyList(), emptyList(), 0,
            sensorModes = listOf(CameraDumpParser.SensorMode(0, full, 21), CameraDumpParser.SensorMode(1, binned, 30), CameraDumpParser.SensorMode(2, binned, 30)))
        val tags = setOf("org.codeaurora.qcamera3.sensor_meta_data.current_mode", "org.codeaurora.qcamera3.sessionParameters.EnableHDRDCGMode")
        val i = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags), setOf("0"),
            emptyList(), emptyList(), emptyList(), "", emptyList(), qcomBins = listOf("a.bin" to bytes))
        val c = RootSensorScan.candidates(i).associateBy { it.index }
        assertTrue(c.getValue(1).why.contains("RAW12"))
        assertTrue(c.getValue(1).noRoot.any { it.text.contains("current_mode [1]") })
        assertTrue(c.getValue(2).why.contains("centre crop"))
        assertTrue(c.getValue(2).noRoot.none { it.text.contains("DCG") })
        assertTrue(RootSensorScan.report(i).contains("ov50e (a.bin) -> HAL id 0"))
    }
    /** 14 Ultra: the repeating full-size route is tried although a single photo already works. */
    @Test fun liveFullSizeHasItsOwnSlot() {
        val full = MtkImgsensorElf.Size(8192, 6144); val binned = MtkImgsensorElf.Size(4096, 3072)
        val d = CameraDumpParser.Device("5", "p", "BACK", binned, setOf(binned), emptySet(), emptyList(), emptyList(), 0,
            sensorModes = listOf(CameraDumpParser.SensorMode(0, full, 15), CameraDumpParser.SensorMode(1, binned, 30)))
        val i = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), setOf("xiaomi.remosaic.enabled")),
            setOf("5"), emptyList(), emptyList(), emptyList(), "", emptyList())
        val plan = SensorModeProbe.plan(RootSensorScan.candidates(i), setOf("5"))
        val live = plan.single { it.route.live }
        assertTrue(live.unlistedSize && SensorModeProbe.usable(live))
        assertTrue(plan.any { !it.route.live && it.size == full } && plan.none { !it.route.live && it.slot == live.slot })
    }
    /** 14 Ultra 3.2x: mode 8 is full size without the sensor's remosaic; it is asked for inside the sessions that work. */
    @Test fun rawPixelsAreAskedInsideXiaomisOwnSessions() {
        val full = MtkImgsensorElf.Size(8192, 6144); val binned = MtkImgsensorElf.Size(4096, 3072)
        val mode = "org.codeaurora.qcamera3.sensor_meta_data.current_mode"
        val d = CameraDumpParser.Device("4", "p", "BACK", binned, setOf(binned), emptySet(), emptyList(), emptyList(), 0, sensorModes =
            listOf(CameraDumpParser.SensorMode(0, full, 12), CameraDumpParser.SensorMode(1, binned, 30), CameraDumpParser.SensorMode(8, full, 12)))
        val plan = SensorModeProbe.plan(RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(),
            setOf("xiaomi.remosaic.enabled", mode)), setOf("4"), emptyList(), emptyList(), emptyList(), "", emptyList())), setOf("4"))
        val raw = plan.filter { "raw pixels" in it.route.text }
        assertEquals(setOf(0x9007, 0x80F3), raw.map { it.route.operatingMode }.toSet())
        assertTrue(raw.size == 2 && raw.all { a -> a.route.keys.filter { it.name == mode }.map { it.value }.toSet() == setOf("8") })
        // The same mode in the normal size: a photo to look at, never a lens.
        val zoomed = plan.single { "zoomed picture?" in it.route.text }
        assertTrue(zoomed.size == binned && !zoomed.unlistedSize && !SensorModeProbe.usable(zoomed))
        assertEquals(1, SensorModeProbe.doubtful(listOf(SensorModeProbe.Outcome(zoomed, SensorModeProbe.Verdict.WORKS, "", 9, 12f, emptyMap()))).size)
        val beside = plan.single { it.route.operatingMode == 0x80F3 && "remosaic (rawr X14U)" in it.route.text }
        assertTrue(plan.none { it !== beside && it.slot == beside.slot } && SensorModeProbe.usable(beside))
        val photo = SensorModeProbe.recipeOf(SensorModeProbe.Outcome(beside, SensorModeProbe.Verdict.WORKS, "", 1, 0f, emptyMap()))!!.photo!!
        assertTrue(photo.separateSession && photo.sessionMode == 0x80F3 && photo.settleMs > 0)
        assertEquals(LensStream(4096, 3072, 0L, android.graphics.ImageFormat.RAW_SENSOR), photo.preview)
    }
    @Test fun featuresAreAskedByTheirOwnKeys() {
        val size = MtkImgsensorElf.Size(4096, 3072)
        fun routes(tags: Set<String>, options: Map<String, List<Int>>): Map<String, RootSensorScan.Route> {
            val d = CameraDumpParser.Device("0", "p", "BACK", size, setOf(size), emptySet(), emptyList(), emptyList(), 0, options = options)
            return RootSensorScan.featureCandidates(RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags),
                setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())).flatMap { c -> c.noRoot.map { "${c.feature}: ${it.text}" to it } }.toMap()
        }
        val session = "org.codeaurora.qcamera3.sessionParameters"
        // Values read from a Xiaomi 17 Ultra: 14+10-bit in two streams and 14-bit in one.
        val q = routes(setOf("$session.EnableHDRDCGMode", "$session.numHDRexposure", "$session.EnableInsensorZoom", "xiaomi.app.module"),
            mapOf(CameraDumpParser.QCOM_DCG_MODES to listOf(658949, 3588, 0)))
        assertEquals(setOf("658949", "2"), q.entries.first { "658949" in it.key }.value.keys.map { it.value }.toSet())
        assertEquals(setOf("3588", "1"), q.entries.first { it.key.startsWith("DCG 14-bit") && "3588" in it.key }.value.keys.map { it.value }.toSet())
        val isz = q.values.first { it.operatingMode == 0x9005 }
        assertEquals(2f, isz.zoom)
        assertTrue(isz.keys.any { it.name == "xiaomi.app.module" && it.value == "163" })
        // Lapis: sensor HDR mode 64 comes from the camera's own list.
        val m = routes(setOf("com.mediatek.hdrfeature.hdrMode", "com.mediatek.hdrfeature.SessionParamhdrMode"),
            mapOf("com.mediatek.hdrfeature.availableVhdrModes" to listOf(64, 0)))
        assertTrue(m.keys.any { it.startsWith("sensor HDR 64") })
        // TECNO KL7 (Helio G99): no forceSensorMode, but older MediaTek keys.
        val g99 = routes(setOf("com.mediatek.control.capture.inSensorZoom.mode", "com.mediatek.control.capture.seamless.remosaicenable"), emptyMap())
        assertEquals(setOf(2f, 3f), g99.filterKeys { "inSensorZoom.mode" in it || "seamless.remosaic" in it }.values.map { it.zoom }.toSet())
        assertEquals(2, routes(emptySet(), emptyMap()).size) // plain zoom and CROPPED_RAW need no vendor key
    }
    @Test fun fullSizeAlsoAskedTheWayOtherAppsDoIt() {
        val d = CameraDumpParser.device("3", mapOf("android.scaler.availableStreamConfigurations" to listOf("32", "4080", "3072", "OUTPUT")))
        fun texts(vararg tags: String): List<SensorModeProbe.Attempt> = SensorModeProbe.plan(RootSensorScan.candidates(RootSensorScan.Inputs(emptyList(), emptyMap(),
            CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags.toSet()), setOf("3"), emptyList(), emptyList(), emptyList(), "", emptyList())), setOf("3"))
        val mode = "org.codeaurora.qcamera3.sensor_meta_data.current_mode"
        val client = "com.xiaomi.sessionparams.clientName"
        val xiaomi = texts(mode, "xiaomi.remosaic.enabled", client)
        val rawr = xiaomi.first { it.route.rawBeside && it.route.operatingMode == 0 }
        assertEquals(10, SensorModeProbe.profileOf(rawr).rawPreviewFps)
        SensorModeProbe.profileOf(rawr).validate()
        assertTrue(SensorModeProbe.usable(rawr))
        val shared = xiaomi.first { it.route.shared }
        assertEquals(4, shared.route.keys.size)
        assertTrue(shared.route.live && shared.route.jpeg && !shared.route.beside)
        assertTrue(!SensorModeProbe.usable(shared))
        // The two apps send no app name; the older ways keep it.
        for (a in xiaomi) assertEquals(a.route.text, a.route.nameless, a.route.keys.none { it.name == client })
        // Guessed modes get only the two proven ways, so blind tries do not pile up.
        assertEquals(2, xiaomi.filter { it.route.nameless && it.route.keys.any { k -> k.name == mode } }.groupBy { it.size to it.route.keys.first { k -> k.name == mode }.value }.values.map { it.size }.distinct().single())
        // A Mate 50 has no professionalMode key.
        assertTrue(texts("com.huawei.capture.metadata.cameraSaveRawMode").any { "Huawei cameraSaveRawMode 1" in it.route.text })
    }

    @Test fun sensorFeaturesOfAnyMakerAreFoundByName() {
        fun found(vararg names: String) = RootSensorScan.namedFeatures(names.toSet())
        assertEquals(listOf(1), found("org.codeaurora.qcamera3.sessionParameters.EnableSHDR").map { it.value })
        assertEquals(listOf("HDR" to 1, "HDR" to 2), found("org.codeaurora.qcamera3.sessionParameters.HDRMode").map { it.feature to it.value })
        assertEquals("DCG", found("com.maker.sensor.dualConversionGain").single().feature)
        assertEquals("LOFIC", found("com.maker.sensor.loficOn").single().feature)
        assertEquals("low noise", found("com.maker.sensor.lowNoiseReadout").single().feature)
        assertEquals(listOf(14, 12), found("com.mediatek.control.capture.raw.bpp").map { it.value })
        assertEquals(listOf("mode 1", "mode 2", "mode 3"), found("com.maker.control.sensormode").map { it.feature })
        for (zoom in listOf("com.maker.inSensorZoom.enable", "com.maker.capture.in_sensor_crop", "com.maker.capture.iszOn"))
            assertEquals(zoom, 2f, found(zoom).single().zoom)
        // Facts, finished pictures, video and keys that have a route of their own stay out.
        assertEquals(emptyList<Any>(), found("com.maker.hdr.supported", "com.maker.ultraHDR.enabled", "com.maker.video.hdr10mode", "com.maker.isZooming.isZooming",
            "org.quic.camera2.sensormode.info.SensorModeTable", "com.maker.hdr.hdrDetected", "xiaomi.hdr.hdrChecker", "com.maker.iso.value", "com.oplus.movie.hdr.enable",
            "org.codeaurora.qcamera3.sessionParameters.ForceSensorMode", "com.oplus.engineercamera.mipi.traversal.sensormode",
            "org.codeaurora.qcamera3.sensor_meta_data.current_mode", "com.xiaomi.sessionparams.enableLofic"))
        // Every key once before any second value, and never too many.
        val many = RootSensorScan.namedFeatures((10..40).map { "com.maker.a$it.hdrMode" }.toSet())
        assertEquals(16, many.size); assertEquals(setOf(1), many.map { it.value }.toSet())
        // They reach the plan with their key in the session and in the request.
        val d = CameraDumpParser.device("0", mapOf("android.scaler.availableStreamConfigurations" to listOf("32", "4096", "3072", "OUTPUT")))
        val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), setOf("com.maker.sensor.loficOn")),
            setOf("0"), emptyList(), emptyList(), emptyList(), "", emptyList())
        val route = SensorModeProbe.plan(RootSensorScan.featureCandidates(inputs), setOf("0")).single { "found by its name" in it.route.text }.route
        assertEquals(2, route.keys.size)
    }

    /** Real files, kept outside the repo: QCOM_BINS=folder with *sensormodule*.bin. */
    @Test fun realSensorModules() {
        val dir = System.getenv("QCOM_BINS")?.let(::File) ?: return
        val files = dir.walk().filter { it.isFile && it.name.contains("sensormodule") }.sorted().toList()
        assertTrue(files.isNotEmpty())
        for (f in files) {
            val m = QcomSensorModule.parse(f.readBytes()); assertTrue(f.path, m != null)
            println("${f.path.takeLast(80)}: ${m!!.sensor}"); m.modes.forEach { println("  $it") }
        }
    }
    @Test fun sensorModuleSizeHits() {
        val b = java.nio.ByteBuffer.allocate(64).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        b.putInt(8, 8192).putInt(12, 6144).putShort(40, 4096).putShort(42, 3072)
        val bytes = b.array()
        assertEquals(listOf("0x8"), RootSensorScan.sizeHits(bytes, MtkImgsensorElf.Size(8192, 6144)))
        assertEquals(listOf("u16@0x28"), RootSensorScan.sizeHits(bytes, MtkImgsensorElf.Size(4096, 3072)))
    }
}
