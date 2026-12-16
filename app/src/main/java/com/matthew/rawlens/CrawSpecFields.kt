// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.json.JSONArray
import org.json.JSONObject

/**
 * The key names and nesting of the CRAW specification (SPEC 2 META, SPEC 3
 * per-frame JSON), as plain maps. RawLens also keeps its older flat keys:
 * its offline merge and earlier readers use them, and spec readers ignore
 * keys they do not know.
 */
internal object CrawSpecFields {
    private val CFA = listOf("RGGB", "GRBG", "GBRG", "BGGR")

    /** 3x3 matrices are row-major `[numerator, denominator]` pairs, as in DNG. */
    class Sensor(
        /** Size of the stored frames (after crop and binning), not of the sensor. */
        val width: Int, val height: Int,
        val bitDepth: Int, val cfa: Int, val black: List<Int>, val white: Int,
        val matrices: Map<String, List<List<Int>>?>,
        val illuminant1: Int?, val illuminant2: Int?, val realtime: Boolean
    )

    fun container(
        generator: String, make: String, model: String, cameraId: String?, sensor: Sensor,
        facing: String, focalLengths: List<Float>?, apertures: List<Float>?,
        /** Null for stills, which have no frame rate. */
        fps: Int?, audioRate: Int, audioChannels: Int, audioFloat: Boolean
    ): Map<String, Any> = buildMap {
        put("generator", generator)
        put("camera", present("make" to make, "model" to model, "camera_id" to cameraId))
        put("sensor", present(
            "width" to sensor.width, "height" to sensor.height, "bit_depth" to sensor.bitDepth,
            "cfa" to CFA[sensor.cfa], "black_level" to sensor.black, "white_level" to sensor.white,
            "illuminant1" to sensor.illuminant1, "illuminant2" to sensor.illuminant2,
            "timestamp_source" to if (sensor.realtime) "REALTIME" else "UNKNOWN"
        ) + present(*sensor.matrices.map { it.key to it.value }.toTypedArray()))
        put("lens", present("facing" to facing, "focal_lengths" to focalLengths, "apertures" to apertures))
        if (fps != null && fps > 0) put("video", mapOf("fps_num" to fps, "fps_den" to 1))
        if (audioRate > 0) put("audio", mapOf("sample_rate" to audioRate, "channels" to audioChannels,
            "format" to if (audioFloat) "F32" else "S16"))
    }

    /**
     * Per-frame keys. [noiseProfile] is the flat S0,O0,S1,O1,... list in cell
     * order; `iso` and `aperture` already have their spec names.
     */
    fun frame(exposureNs: Any?, frameDurationNs: Any?, focusDistance: Any?,
              gains: FloatArray?, noiseProfile: DoubleArray?): Map<String, Any> = present(
        "exposure_ns" to exposureNs,
        "frame_duration_ns" to frameDurationNs,
        "focus_distance" to focusDistance,
        "awb_gains" to gains?.takeIf { g -> g.size == 4 && g.all { it.isFinite() && it > 0f } }?.map { it.toDouble() },
        "noise_profile" to noisePairs(noiseProfile)
    )

    /** `[[S, O] x 4]`; one HAL pair stands for all cells. Null when the spec has no form for it. */
    fun noisePairs(flat: DoubleArray?): List<List<Double>>? {
        if (flat == null || flat.any { !it.isFinite() || it < 0.0 }) return null
        return when (flat.size) {
            8 -> List(4) { listOf(flat[2 * it], flat[2 * it + 1]) }
            2 -> List(4) { listOf(flat[0], flat[1]) }
            else -> null
        }
    }

    /** Writes [fields] into [json]; nested objects are merged with those already there. */
    fun writeTo(json: JSONObject, fields: Map<String, Any>) {
        fields.forEach { (name, value) ->
            if (value is Map<*, *>) {
                val target = json.optJSONObject(name) ?: JSONObject()
                value.forEach { (key, member) -> target.put(key as String, jsonValue(member!!)) }
                json.put(name, target)
            } else json.put(name, jsonValue(value))
        }
    }

    private fun jsonValue(value: Any): Any = when (value) {
        is List<*> -> JSONArray().also { array -> value.forEach { array.put(jsonValue(it!!)) } }
        // Shortest decimal text, so 1.8f is stored as 1.8.
        is Float -> value.toString().toDouble()
        else -> value
    }

    /** The members that have a value; NaN and infinity cannot be stored as JSON. */
    private fun present(vararg members: Pair<String, Any?>): Map<String, Any> = buildMap {
        members.forEach { (name, value) ->
            if (value != null && (value !is Number || value.toDouble().isFinite())) put(name, value)
        }
    }
}
