// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.camera2.CaptureResult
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

    fun exposure(frame: BufferedRawFrame): JSONObject {
        val ts = frame.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: frame.timestampNanos
        return JSONObject().put("sensor_timestamp_ns", ts).put("timestamp", ts)
            .put("exposure_ns", frame.result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L)
            .put("iso", frame.result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0)
    }

    fun frame(json: String, frame: BufferedRawFrame, originNs: Long, mergeIndex: Int?): String =
        JSONObject(json).apply {
            val e = exposure(frame)
            put("capture_offset_ns", maxOf(0L, e.getLong("timestamp") - originNs))
            put("exposure_ns", e.getLong("exposure_ns"))
            put("layer_mpy", 1.0)
            if (mergeIndex != null) put(MERGE_INDEX, mergeIndex)
        }.toString()

    /** Merge index of one stored frame's JSON, or -1 when absent. */
    fun mergeIndex(frameJson: String?): Int =
        frameJson?.let { runCatching { JSONObject(it).optInt(MERGE_INDEX, -1) }.getOrNull() } ?: -1
}
