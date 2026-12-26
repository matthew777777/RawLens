// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Parses `dumpsys media.camera` (root) into what the HAL really has: every
 * device including ones hidden from apps, RAW sizes, and vendor keys that hint
 * at modes the public API does not show (HDR, DCG, remosaic, cell crop, ...).
 */
internal object CameraDumpParser {
    data class Device(val id: String, val provider: String, val facing: String?,
        val pixelArray: MtkImgsensorElf.Size?, val rawSizes: Set<MtkImgsensorElf.Size>,
        val maxResRawSizes: Set<MtkImgsensorElf.Size>, val physicalIds: List<String>,
        val hints: List<Pair<String, String>>, val vendorKeyCount: Int,
        /** RAW sizes offered only through vendor stream keys (Xiaomi/OPPO/...), with the key that lists them. */
        val vendorRawSizes: Map<MtkImgsensorElf.Size, String> = emptyMap(),
        /** Qualcomm CamX `SensorModeTable`: every sensor mode, index = force-mode value. */
        val sensorModes: List<SensorMode> = emptyList(),
        /** Values of the [OPTION_KEYS] this camera has: which DCG, HDR and sensor-zoom choices it accepts. */
        val options: Map<String, List<Int>> = emptyMap(),
        /** 35 mm equivalent focal length, 0 = unknown. */
        val focalMm: Int = 0,
        /** The camera lists no RAW at all: [rawSizes] is the size worth a try ([SamsungRawCompatibility]). */
        val rawHidden: Boolean = false,
        /** Big sizes a vendor key names without offering them as RAW (a photo or YUV list, a plain width and height), with that key. */
        val namedSizes: Map<MtkImgsensorElf.Size, String> = emptyMap(),
        /** The [maxResRawSizes] offered only as packed RAW10: asked for as ordinary RAW, Android refuses them (Pixel 8 Pro). */
        val maxResRaw10: Set<MtkImgsensorElf.Size> = emptySet()) {
        /** Two camera ids with the same key show the same lens. */
        val lensKey: String get() = if (focalMm == 0) "id $id" else "$facing $focalMm mm $pixelArray"
    }
    data class SensorMode(val index: Int, val size: MtkImgsensorElf.Size, val fps: Int)
    /** [vendorTags] = full names (`section.name`) from the vendor tag list. */
    data class Dump(val devices: List<Device>, val vendorTagCount: Int, val vendorSections: List<String>,
        val vendorTags: Set<String> = emptySet())

    /** RAW_SENSOR, RAW_PRIVATE, RAW10, RAW12. */
    private val RAW_FORMATS = setOf(32, 36, 37, 38)
    val HINT = Regex("hdr|dcg|remosaic|cell|quad|insensorzoom|seamless|sensormode|sensorscenario|fullsize|" +
        "highres|stagger|binning|bitdepth|rawbit|14bit|12bit|superres|ultrares|maxres", RegexOption.IGNORE_CASE)

    private val SIZE_KEY = Regex("sizes?$|dimension|StreamConfigurations", RegexOption.IGNORE_CASE)

    private val DEVICE = Regex("""^== Camera HAL device (\S+) \(.*\) static information: ==""")
    private val KEY = Regex("""^ {6}([A-Za-z][\w.]*) \(([0-9a-f]+)\): (\w+)\[(\d+)]""")
    private val VALUES = Regex("""^ {8}\[(.*)]\s*$""")
    private val TAG_SECTION = Regex("""\((\S+)\) with type .* defined in section (\S+)""")

    const val QCOM_DCG_MODES = "org.codeaurora.qcamera3.supportedHDRmodes.HDRDCGModes"
    val OPTION_KEYS = listOf(QCOM_DCG_MODES, "com.mediatek.hdrfeature.availableVhdrModes", "com.mediatek.hdrfeature.availableStaggerHdrModes",
        "com.mediatek.seamlessfeature.availableSensorScenarios", "com.mediatek.seamlessfeature.availableCellCropSensorIds",
        "com.mediatek.seamlessfeature.availableCellFullSensorIds", "com.mediatek.insensorzoomfeature.insensorzoomSupportPhysicalIds")
    const val QCOM_MODE_TABLE = "org.quic.camera2.sensormode.info.SensorModeTable"

    /** `[count, stride, w, h, fps, (extra...)] x count`; empty when malformed. */
    fun modeTable(t: List<Int>): List<SensorMode> {
        if (t.size < 2) return emptyList()
        val count = t[0]; val stride = t[1]
        if (count <= 0 || stride < 3 || t.size < 2 + count * stride) return emptyList()
        return (0 until count).map { i ->
            val o = 2 + i * stride
            SensorMode(i, MtkImgsensorElf.Size(t[o], t[o + 1]), t[o + 2])
        }
    }

    fun parse(text: String): Dump {
        val devices = ArrayList<Device>()
        var current: String? = null
        var keys = LinkedHashMap<String, MutableList<String>>()
        var lastKey: String? = null
        var tagCount = 0
        val sections = LinkedHashSet<String>()
        val tags = HashSet<String>()
        fun flush() {
            val name = current ?: return
            devices += device(name, keys)
            current = null
        }
        for (line in text.lineSequence()) {
            if (line.startsWith("==")) {
                flush()
                DEVICE.find(line)?.let { current = it.groupValues[1]; keys = LinkedHashMap(); lastKey = null }
                continue
            }
            TAG_SECTION.find(line)?.let { tagCount++; sections += it.groupValues[2]; tags += it.groupValues[2] + "." + it.groupValues[1] }
            if (current == null) continue
            val k = KEY.find(line)
            if (k != null) { lastKey = k.groupValues[1]; keys[lastKey!!] = ArrayList(); continue }
            val v = VALUES.find(line)
            if (v != null) lastKey?.let { keys[it]?.addAll(v.groupValues[1].trim().split(Regex("\\s+")).filter(String::isNotEmpty)) }
            else if (!line.startsWith("        ")) lastKey = null
        }
        flush()
        return Dump(devices, tagCount, sections.toList(), tags)
    }

    /** Every width and height of more than 20 MP that stand next to each other: makers build these lists in many ways. */
    internal fun namedSizes(values: List<String>): Set<MtkImgsensorElf.Size> =
        values.flatMap { it.split('x') }.map { it.toIntOrNull() ?: 0 }.zipWithNext()
            .filter { (w, h) -> w in 4000..40_000 && h in 3000..w && w.toLong() * h > 20_000_000L }
            .map { (w, h) -> MtkImgsensorElf.Size(w, h) }.toSet()

    /** [keys] = printed values per characteristics key; also built from Camera2 when there is no root. */
    internal fun device(name: String, keys: Map<String, List<String>>): Device {
        fun sizes(key: String, formats: Set<Int> = RAW_FORMATS): Set<MtkImgsensorElf.Size> {
            val t = keys[key] ?: return emptySet()
            // Public keys print OUTPUT/INPUT; vendor copies print 0 (output) / 1 (input).
            return t.chunked(4).filter { it.size == 4 && (it[3] == "OUTPUT" || it[3] == "0") && it[0].toIntOrNull() in formats }
                .mapNotNull { c -> c[1].toIntOrNull()?.let { w -> c[2].toIntOrNull()?.let { MtkImgsensorElf.Size(w, it) } } }
                .toSet()
        }
        val pa = keys["android.sensor.info.pixelArraySize"]?.mapNotNull(String::toIntOrNull)
        val vendor = keys.keys.filter { !it.startsWith("android.") }
        val hints = vendor.filter { HINT.containsMatchIn(it) }.map { k ->
            val v = keys[k].orEmpty()
            k to (if (v.size > 16) v.take(16).joinToString(" ") + " ... (${v.size})" else v.joinToString(" "))
        }
        fun floats(key: String) = keys[key].orEmpty().flatMap { it.split('x', ' ') }.mapNotNull(String::toFloatOrNull).filter { it > 0 }
        val focal = floats("android.lens.info.availableFocalLengths").firstOrNull()
        val sensor = floats("android.sensor.info.physicalSize")
        return Device(name.substringAfterLast('/'), name.substringBeforeLast('/'),
            keys["android.lens.facing"]?.firstOrNull(),
            pa?.takeIf { it.size == 2 }?.let { MtkImgsensorElf.Size(it[0], it[1]) },
            sizes("android.scaler.availableStreamConfigurations"),
            sizes("android.scaler.availableStreamConfigurationsMaximumResolution"),
            keys["android.logicalMultiCamera.physicalIds"].orEmpty(), hints, vendor.size,
            vendor.filter { it.contains("StreamConfigurations", true) && !it.contains("Duration", true) }
                .flatMap { k -> sizes(k).map { it to k } }.toMap(),
            modeTable(keys[QCOM_MODE_TABLE].orEmpty().mapNotNull(String::toIntOrNull)),
            OPTION_KEYS.mapNotNull { k -> keys[k]?.mapNotNull(String::toIntOrNull)?.takeIf { it.isNotEmpty() }?.let { k to it } }.toMap(),
            if (focal == null || sensor.size != 2) 0 else Math.round(focal * 43.27f / Math.hypot(sensor[0].toDouble(), sensor[1].toDouble()).toFloat()),
            namedSizes = vendor.filter { SIZE_KEY.containsMatchIn(it) }.flatMap { k -> namedSizes(keys[k].orEmpty()).map { it to k } }.toMap(),
            maxResRaw10 = "android.scaler.availableStreamConfigurationsMaximumResolution".let { sizes(it, setOf(37)) - sizes(it, setOf(32)) })
    }
}
