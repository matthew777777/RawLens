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
