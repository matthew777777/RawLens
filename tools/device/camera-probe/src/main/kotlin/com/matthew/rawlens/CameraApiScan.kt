// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.StreamConfigurationMap
import android.os.Build
import java.io.File

/**
 * The scan without root: what Camera2 tells an ordinary app, in the same shape as the parsed
 * `dumpsys media.camera`, so [RootSensorScan.candidates] works on either.
 */
internal object CameraApiScan {
    /** Same range as RawLens's lens discovery: vendors park hidden cameras at high numbers. */
    private const val MAX_ID = 200
    private const val STREAMS = "android.scaler.availableStreamConfigurations"
    /** Static vendor tags known from phone dumps that no key list mentions; read by name. */
    private val STATIC_TAGS = CameraDumpParser.OPTION_KEYS + listOf(CameraDumpParser.QCOM_MODE_TABLE, "xiaomi.scaler.availableRawStreamConfigurations",
        "com.xiaomi.scaler.availableStreamConfigurations", "com.xiaomi.scaler.availableSuperResolutionStreamConfigurations")
    private val TYPES = listOf(IntArray::class.java, ByteArray::class.java, FloatArray::class.java, LongArray::class.java,
        DoubleArray::class.java, Array<android.util.Rational>::class.java)
    private val RAW_FORMATS = listOf(32, 36, 37, 38)

    class Camera(val id: String, val isPublic: Boolean, val chars: CameraCharacteristics,
                 val values: Map<String, List<String>>, val native: List<NativeTags.Tag>?, val device: CameraDumpParser.Device)

    fun publicIds(context: Context): Set<String> =
        runCatching { context.getSystemService(CameraManager::class.java).cameraIdList.toSet() }.getOrDefault(emptySet())

    fun scan(context: Context, publicIds: Set<String>, onCamera: (Camera) -> Unit): List<Camera> {
        val manager = context.getSystemService(CameraManager::class.java)
        // Vendor services throw anything, Errors included, for ids they do not know.
        fun chars(id: String) = try { manager.getCameraCharacteristics(id) } catch (_: Throwable) { null }
        val ids = LinkedHashSet(publicIds)
        for (id in publicIds) ids += chars(id)?.let { runCatching { it.physicalCameraIds }.getOrNull() }.orEmpty()
        for (n in 0..MAX_ID) ids += "$n"
        val found = ids.mapNotNull { id -> chars(id)?.let { id to it } }
        val vendor = found.flatMap { (_, c) -> names(c) + registered(c) }.filterNot { it.startsWith("android.") }.toSet() +
            RootSensorScan.ROUTE_TAGS + STATIC_TAGS
        return found.map { (id, c) ->
            val values = values(c, vendor)
            // A copy of its own: the NDK rewrites the stream lists of the block it is given, and Java then finds no sizes in it.
            val native = chars(id)?.let(NativeTags::of)
            val device = CameraDumpParser.device(id, values).let { d ->
                if (d.sensorModes.isEmpty() && native != null) d.copy(sensorModes = NativeTags.modeTable(native)) else d
            }.let { d ->
                val hidden = if (d.rawSizes.isEmpty()) SensorModeProbe.hiddenRaw(c) else null
                if (hidden == null) d else d.copy(rawSizes = setOf(MtkImgsensorElf.Size(hidden.width, hidden.height)), rawHidden = true)
            }
            Camera(id, id in publicIds, c, values, native, device).also(onCamera)
        }
    }

    fun dump(cameras: List<Camera>): CameraDumpParser.Dump {
        val tags = cameras.flatMap { names(it.chars) + registered(it.chars) + it.values.keys }.filterNot { it.startsWith("android.") }.toMutableSet()
        // A tag can be defined and usable without being advertised by any camera.
        tags += RootSensorScan.ROUTE_TAGS.filter { name ->
            cameras.any { defined(it.chars, name) }
        }
        return CameraDumpParser.Dump(cameras.map { it.device }, tags.size, tags.map { it.substringBeforeLast('.') }.distinct(), tags)
    }

    /**
     * Does the phone know this tag? The camera is asked for it: only an unknown name is refused, a known one without a value
     * is just null. The tag number (hidden API) came back empty for every name on a POCO F7 with Android 17.
     */
    private fun defined(c: CameraCharacteristics, name: String): Boolean = try {
        c.get(CameraCharacteristics.Key(name, IntArray::class.java)); true
    } catch (e: IllegalArgumentException) { !unknownTag(e.message) } catch (_: Exception) { true }

    internal fun unknownTag(message: String?): Boolean = message?.contains("Could not find", ignoreCase = true) == true

    /** One text file per camera: every characteristic with its value, then the request, session and result keys. */
    fun write(cameras: List<Camera>, dir: File) {
        dir.mkdirs()
        for (cam in cameras) File(dir, "camera-${cam.id.replace('/', '_')}.txt").bufferedWriter().use { out ->
            out.appendLine("camera ${cam.id}${if (cam.isPublic) "" else " (hidden)"}")
            cam.values.toSortedMap().forEach { (k, v) -> out.appendLine("$k [${v.size}] = ${v.joinToString(" ")}") }
            val names = tagNames(cam.chars, cam.values.keys)
            out.appendLine("\n== vendor tags by number (NDK)")
            if (cam.native == null) out.appendLine("not available") else writeTags(cam.native, names, out)
            keyLists(cam.chars).forEach { (title, keys) -> out.appendLine("\n== $title"); keys.sorted().forEach(out::appendLine) }
        }
    }

    /** Tag number to name for everything the phone lets us name. */
    fun tagNames(c: CameraCharacteristics, extra: Collection<String> = emptyList()): Map<Int, String> =
        (names(c) + registered(c) + extra + RootSensorScan.ROUTE_TAGS + STATIC_TAGS).distinct().filterNot { it.startsWith("android.") }.mapNotNull { n ->
            runCatching { VendorKeyAndroid.tagOf(CaptureRequest.Key(n, Int::class.java)) }.getOrNull()?.let { it to n }
        }.toMap()

    fun writeTags(tags: List<NativeTags.Tag>, names: Map<Int, String>, out: java.io.Writer) = tags.forEach {
        out.appendLine("${VendorKeyAndroid.tagHex(it.id)} ${names[it.id] ?: "(unnamed)"} ${it.type}[${it.values.size}] = ${it.values.joinToString(" ")}")
    }

    /** Every vendor key the camera service registered. Hidden API: empty where Android blocks it. */
    private fun registered(c: CameraCharacteristics): List<String> = runCatching {
        val native = c.javaClass.getDeclaredMethod("getNativeCopy").apply { isAccessible = true }.invoke(c)!!
        val all = native.javaClass.getDeclaredMethod("getAllVendorKeys", Class::class.java).apply { isAccessible = true }
        listOf(CameraCharacteristics.Key::class.java, CaptureRequest.Key::class.java, android.hardware.camera2.CaptureResult.Key::class.java)
            .flatMap { (all.invoke(native, it) as? List<*>).orEmpty() }
            .mapNotNull { it?.javaClass?.getMethod("getName")?.invoke(it) as? String }
    }.getOrDefault(emptyList())

    private fun keyLists(c: CameraCharacteristics): Map<String, List<String>> = mapOf(
        "request keys" to runCatching { c.availableCaptureRequestKeys.orEmpty().map { it.name } }.getOrDefault(emptyList()),
        "session keys" to runCatching { c.availableSessionKeys.orEmpty().map { it.name } }.getOrDefault(emptyList()),
        "physical request keys" to runCatching { c.availablePhysicalCameraRequestKeys.orEmpty().map { it.name } }.getOrDefault(emptyList()),
        "result keys" to runCatching { c.availableCaptureResultKeys.orEmpty().map { it.name } }.getOrDefault(emptyList()))

    private fun names(c: CameraCharacteristics): List<String> =
        runCatching { c.keys.map { it.name } }.getOrDefault(emptyList()) + keyLists(c).values.flatten()

    private fun values(c: CameraCharacteristics, vendor: Set<String>): Map<String, List<String>> {
        val out = LinkedHashMap<String, List<String>>()
        for (k in runCatching { c.keys }.getOrDefault(emptyList())) {
            val v = try { c.get(k) } catch (_: Throwable) { null } ?: continue
            out[k.name] = tokens(v)
        }
        // Asked by name, a camera also answers for tags it does not list: hidden sizes and mode tables sit there.
        for (name in vendor) if (name !in out) byName(c, name)?.let { out[name] = tokens(it) }
        // CameraDumpParser reads these three as dumpsys prints them, not as Camera2 objects.
        read(c, CameraCharacteristics.LENS_FACING)?.let {
            out["android.lens.facing"] = listOf(when (it) { 0 -> "FRONT"; 1 -> "BACK"; else -> "EXTERNAL" })
        }
        read(c, CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.let {
            out["android.sensor.info.pixelArraySize"] = listOf("${it.width}", "${it.height}")
        }
        out["android.logicalMultiCamera.physicalIds"] = runCatching { c.physicalCameraIds.toList() }.getOrDefault(emptyList())
        out[STREAMS] = rawStreams(read(c, CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP))
        if (Build.VERSION.SDK_INT >= 31) out[STREAMS + "MaximumResolution"] =
            rawStreams(read(c, CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION))
        return out
    }

    private fun <T> read(c: CameraCharacteristics, key: CameraCharacteristics.Key<T>): T? =
        try { c.get(key) } catch (_: Throwable) { null }

    private fun byName(c: CameraCharacteristics, name: String): Any? {
        for (type in TYPES) try {
            return c.get(CameraCharacteristics.Key(name, type))
        } catch (_: Throwable) { /* wrong type, or a tag this phone does not define */ }
        return null
    }

    private fun rawStreams(map: StreamConfigurationMap?): List<String> = RAW_FORMATS.flatMap { f ->
        // High-resolution sizes are the ones too slow for the normal list: full-size RAW often sits there.
        val sizes = listOf(runCatching { map?.getOutputSizes(f) }.getOrNull(), runCatching { map?.getHighResolutionOutputSizes(f) }.getOrNull())
        sizes.flatMap { it.orEmpty().toList() }.distinct().flatMap { listOf("$f", "${it.width}", "${it.height}", "OUTPUT") }
    }

    fun tokens(v: Any): List<String> = when (v) {
        is IntArray -> v.map(Int::toString)
        is ByteArray -> v.map(Byte::toString)
        is LongArray -> v.map(Long::toString)
        is FloatArray -> v.map(Float::toString)
        is DoubleArray -> v.map(Double::toString)
        is BooleanArray -> v.map(Boolean::toString)
        is Array<*> -> v.map(Any?::toString)
        else -> listOf(v.toString())
    }
}
