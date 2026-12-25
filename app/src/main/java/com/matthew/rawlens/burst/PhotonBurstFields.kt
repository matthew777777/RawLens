// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Still-burst CRAW fields named as PhotonCamera writes them (main branch,
 * 2026-12-14, `ImageSaver.saveBurstCraw` + `BurstCrawMetadata`): frames
 * are stored in timestamp order and each carries `photon_merge_index`
 * (its position in the live merge, reference = 0, -1 = not merged), so an
 * offline replay restores the merge the shutter ran. The container keeps
 * `frameCount`, `capture_datetime` and the reference `photon_anchor`.
 */
internal object PhotonBurstFields {
    const val MERGE_INDEX = "photon_merge_index"

    fun container(json: String, frameCount: Int, captureMillis: Long, anchor: JSONObject): String =
        JSONObject(json).apply {
            put("frameCount", frameCount)
            put("capture_datetime", SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.ROOT).format(Date(captureMillis)))
            put("photon_anchor", anchor)
        }.toString()

    private val CFA = listOf("RGGB", "GRBG", "GBRG", "BGGR")

    /**
     * PhotonCamera `photon_burst_version` 1 calibration (`BurstReprocessor.readMeta`):
     * `sensor` (cfa, size, levels, neutral, ProPhoto matrices, RGB noise, gain map),
     * `video.rotation`, `camera` and `lens`, all from the merge reference [anchor].
     */
    fun photonSensor(json: String, c: CameraCharacteristics, anchor: BufferedRawFrame, width: Int, height: Int,
                     cfa: Int, white: Int, rotation: Int, cameraId: String?): String {
        val r = anchor.result
        val neutral = r.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.map { it.toFloat() }?.toFloatArray()
            ?: return json
        val toProPhoto = PhotonColor.sensorToProPhoto(c, neutral,
            r.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.toImmutableDoubles()?.toDoubleArray()) ?: return json
        val black = r.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.takeIf { it.size == 4 }
            ?: c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p ->
                floatArrayOf(p.getOffsetForIndex(0, 0).toFloat(), p.getOffsetForIndex(1, 0).toFloat(),
                    p.getOffsetForIndex(0, 1).toFloat(), p.getOffsetForIndex(1, 1).toFloat())
            } ?: return json
        val root = JSONObject(json)
        val sensor = (root.optJSONObject("sensor") ?: JSONObject())
            .put("cfa", CFA[cfa]).put("width", width).put("height", height).put("white_level", white)
            .put("black_level", JSONArray(black.map { it.toDouble() }))
            .put("white_point", JSONArray(neutral.map { it.toDouble() }))
            .put("sensor_to_intermediate", JSONArray(toProPhoto.map { it.toDouble() }))
            .put("intermediate_to_srgb", JSONArray(PhotonColor.proPhotoToSrgb().map { it.toDouble() }))
        rgbNoise(r.get(CaptureResult.SENSOR_NOISE_PROFILE), cfa)?.let {
            sensor.put("photon_noise_profile", JSONArray(it.toList()))
        }
        r.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)?.let { map ->
            if (map.columnCount >= 1 && map.rowCount >= 1 && map.columnCount * map.rowCount <= 65536) {
                val gains = FloatArray(map.gainFactorCount).also { map.copyGainFactors(it, 0) }
                LensShadingStrength.apply(gains)
                if (gains.all { it > 0f && it <= 65504f }) sensor.put("gain_map", JSONArray(gains.map { it.toDouble() }))
                    .put("gain_map_width", map.columnCount).put("gain_map_height", map.rowCount)
            }
        }
        root.put("sensor", sensor)
        root.put("photon_burst_version", 1)
        root.put("video", (root.optJSONObject("video") ?: JSONObject()).put("rotation", rotation))
        root.put("camera", (root.optJSONObject("camera") ?: JSONObject())
            .put("make", android.os.Build.MANUFACTURER).put("model", android.os.Build.MODEL)
            .apply { if (cameraId != null) put("camera_id", cameraId) })
        val lens = root.optJSONObject("lens") ?: JSONObject()
        r.get(CaptureResult.LENS_APERTURE)?.let { lens.put("aperture", it.toString()) }
        r.get(CaptureResult.LENS_FOCAL_LENGTH)?.let { lens.put("focal_length", it.toString()) }
        root.put("lens", lens)
        return root.toString()
    }

    /** HAL per-CFA-site (S, O) pairs -> PhotonCamera's RGB model [S_r, O_r, S_g, O_g, S_b, O_b]. */
    internal fun rgbNoise(pairs: Array<android.util.Pair<Double, Double>>?, cfa: Int): DoubleArray? {
        if (pairs == null || pairs.isEmpty()) return null
        if (pairs.size != 4) return pairs[0].let { p -> doubleArrayOf(p.first, p.second, p.first, p.second, p.first, p.second) }
        // Site order is the CFA layout; red/blue positions per arrangement.
        val (ri, bi) = when (cfa) { 0 -> 0 to 3; 1 -> 1 to 2; 2 -> 2 to 1; else -> 3 to 0 }
        val g = (0 until 4).filter { it != ri && it != bi }
        return doubleArrayOf(pairs[ri].first, pairs[ri].second,
            (pairs[g[0]].first + pairs[g[1]].first) / 2, (pairs[g[0]].second + pairs[g[1]].second) / 2,
            pairs[bi].first, pairs[bi].second).takeIf { v -> v.all { it.isFinite() } }
    }

    fun exposure(frame: BufferedRawFrame): JSONObject {
        val ts = frame.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: frame.timestampNanos
        return JSONObject().put("sensor_timestamp_ns", ts).put("timestamp", ts)
            .put("exposure_ns", frame.result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L)
            .put("iso", frame.result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0)
    }

    /**
     * PhotonCamera `layer_mpy`: how much brighter a frame was exposed than the darkest frame of the
     * burst (exposure time x ISO). 1 for an equal burst; HAL rounding (under 1/6 EV) counts as equal.
     */
    internal fun layers(exposures: List<Double>): List<Double> {
        val darkest = exposures.filter { it > 0.0 }.minOrNull() ?: return exposures.map { 1.0 }
        return exposures.map { e -> (e / darkest).takeIf { it > SAME_EXPOSURE } ?: 1.0 }
    }

    private val SAME_EXPOSURE = Math.pow(2.0, 1.0 / 6.0)

    /** Adds the known bad pixels ([list], CRAW SPEC 2.2) to the container's `sensor` block. */
    fun sensorHotPixels(json: String, list: String?): String {
        if (list == null) return json
        val root = JSONObject(json)
        root.put("sensor", (root.optJSONObject("sensor") ?: JSONObject()).put("hot_pixels", JSONArray(list)))
        return root.toString()
    }

    fun frame(json: String, frame: BufferedRawFrame, originNs: Long, mergeIndex: Int?, layer: Double = 1.0): String =
        JSONObject(json).apply {
            val e = exposure(frame)
            put("capture_offset_ns", maxOf(0L, e.getLong("timestamp") - originNs))
            put("exposure_ns", e.getLong("exposure_ns"))
            put("layer_mpy", layer)
            if (mergeIndex != null) put(MERGE_INDEX, mergeIndex)
        }.toString()

    /** Merge index of one stored frame's JSON, or -1 when absent. */
    fun mergeIndex(frameJson: String?): Int =
        frameJson?.let { runCatching { JSONObject(it).optInt(MERGE_INDEX, -1) }.getOrNull() } ?: -1
}
