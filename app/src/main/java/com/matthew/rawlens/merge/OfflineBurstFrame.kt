// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import org.json.JSONObject

/**
 * One decoded `_BURST.craw` frame ready for offline merge: row-major
 * uint16 Bayer pixels plus metadata synthesized from the container and
 * frame JSON (no Camera2 result exists offline, so [RawFrameMetadata] is
 * built directly; unknown HAL tags stay null exactly like an unreported
 * key on a live capture).
 */
internal data class OfflineBurstFrame(
    val pixels: ByteBuffer,
    val width: Int,
    val height: Int,
    val rowStride: Int,
    /** Recording-relative timestamp (ns); consistent within one take. */
    val timestampNanos: Long,
    val exposureNanos: Long,
    val sensitivityIso: Int,
    val metadata: RawFrameMetadata,
    val normalization: RawNormalization,
    /** Position in the live merge (reference = 0), -1 when unknown or not merged. */
    val mergeIndex: Int = -1
)

/** Hot pixels of a saved burst, repaired as in the live merge ([MergeInputs]). */
internal object OfflineHotPixels {
    /** The container's `sensor.hot_pixels` ([PhotonBurstFields.sensorHotPixels]) that lie inside the frame; null when there are none. */
    fun saved(containerJson: String, width: Int, height: Int): HotPixelMap.Entry? {
        val list = runCatching { JSONObject(containerJson).optJSONObject("sensor")?.optJSONArray("hot_pixels") }.getOrNull() ?: return null
        val indices = (0 until list.length()).mapNotNull { i ->
            val point = list.optJSONArray(i)?.takeIf { it.length() >= 2 } ?: return@mapNotNull null
            val x = point.optInt(0, -1)
            val y = point.optInt(1, -1)
            if (x in 0 until width && y in 0 until height) y * width + x else null
        }.distinct().sorted().toIntArray()
        return if (indices.isEmpty()) null else HotPixelMap.Entry(width, height, 2, indices)
    }

    /**
     * Repairs the decoded frames in place: first the saved list, then what this burst shows itself (older bursts have no
     * list). Never adds to the phone's own map: the burst may come from another phone.
     */
    fun repair(containerJson: String, frames: List<OfflineBurstFrame>) {
        if (!HotPixelMap.mergeFix || frames.isEmpty()) return
        val views = frames.map {
            RawImageView(it.width, it.height, android.graphics.ImageFormat.RAW_SENSOR, it.timestampNanos, null, it.pixels, it.rowStride, 2, 1)
        }
        val known = saved(containerJson, views[0].width, views[0].height)
        if (known != null) views.forEach { HotPixelMap.patch(it, known) }
        runCatching { HotPixelMap.learnFromBurst(views, "offline", known?.period ?: 2, handheld = false) }
            .onFailure { android.util.Log.w("RawLensHotPixels", "offline burst: search skipped", it) }
    }
}

internal object OfflineBurstMetadata {
    /**
     * Builds the merge-time metadata for one decoded frame. Throws
     * IllegalArgumentException when the JSON lacks required keys.
     */
    fun synthesize(
        containerJson: String,
        frameJson: String,
        frameIndex: Int,
        cameraId: String = "unknown",
        exifOrientation: Int? = null
    ): RawFrameMetadata {
        val container = JSONObject(containerJson)
        val frame = JSONObject(frameJson)
        val width = frame.getInt("width")
        val height = frame.getInt("height")
        val pattern = cfaFrom(container.getString("sensorArrangment"))
        val blackArray = container.getJSONArray("blackLevel")
        require(blackArray.length() == 4) { "Container blackLevel needs 4 entries" }
        val blacks = List(4) { blackArray.getDouble(it).toFloat() }
        val white = container.getInt("whiteLevel").toFloat()
        require(blacks.all { white > it }) { "White level must exceed black levels" }
        val neutral = frame.optJSONArray("asShotNeutral")?.let { array ->
            DoubleArray(array.length()) { array.getDouble(it) }
        }
        val timestamp = frame.getString("timestamp").toLong()
        val shadingMap = lensShadingSnapshot(frame, pattern)
        val color = staticColor(container, frame)
        return RawFrameMetadata(
            cameraId = cameraId,
            timestampNanos = timestamp,
            frameNumber = frameIndex.toLong(),
            imageWidth = width,
            imageHeight = height,
            imageCrop = IntRectSnapshot(0, 0, width, height),
            rawPlaneCount = 1,
            rawPlaneRowStride = width * 2,
            rawPlanePixelStride = 2,
            exifOrientation = exifOrientation ?: resolveOrientation(
                frame.optInt("exifOrientation", 0), container.optInt("exifOrientation", 0),
                container.optInt("sensorOrientation", 0),
                container.optInt("deviceOrientationDegrees", 0),
                container.optString("lensFacing", "back") == "front"
            ),
            sensorOrientationDegrees = container.optInt("sensorOrientation", 0),
            sensitivityIso = frame.optInt("iso", 0).takeIf { it > 0 },
            exposureTimeNanos = frame.optLong("exposureTime", 0L).takeIf { it > 0 },
            frameDurationNanos = null,
            rollingShutterSkewNanos = null,
            cfaPattern = pattern,
            rawDevelopmentUnsupportedReason = null,
            blackLevels = ImmutableFloatValues(blacks.toFloatArray()),
            blackLevelSource = BlackLevelSource.STATIC,
            whiteLevel = white,
            whiteLevelSource = WhiteLevelSource.STATIC,
            pixelArraySize = width to height,
            activeArray = IntRectSnapshot(0, 0, width, height),
            preCorrectionActiveArray = null,
            rawCropRegion = null,
            bufferGeometry = RawBufferGeometry.Supported(
                sensorOriginX = 0,
                sensorOriginY = 0,
                processingCrop = RawCrop(0, 0, width, height),
                provenance = "craw-offline"
            ),
            lensShadingAlreadyApplied = false,
            lensShadingMap = shadingMap,
            hotPixels = emptyList(),
            wbGains = null,
            neutralColorPoint = neutral?.let(::ImmutableDoubleValues),
            colorCorrectionTransform = null,
            colorMatrix1 = color.colorMatrix1,
            colorMatrix2 = color.colorMatrix2,
            cameraCalibration1 = color.calibration1,
            cameraCalibration2 = color.calibration2,
            forwardMatrix1 = color.forwardMatrix1,
            forwardMatrix2 = color.forwardMatrix2,
            referenceIlluminant1 = color.illuminant1,
            referenceIlluminant2 = color.illuminant2,
            // Per-frame Camera2 profile when the take recorded it (CrawMetadata.frame);
            // older takes have none and the merge logs its constant fallback.
            noiseProfile = frame.optJSONArray("noiseProfile")?.let { array ->
                DoubleArray(array.length()) { array.getDouble(it) }
            }?.takeIf { it.size in listOf(2, 6, 8) && it.all(Double::isFinite) }?.let(::ImmutableDoubleValues),
            sensorReadoutProfile = frame.optString("sensorReadoutProfile", "").ifBlank {
                container.optString("sensorReadoutProfile", "") }.takeIf { it.isNotBlank() },
            sensorPixelMode = null,
            rawBinningFactorUsed = false,
            activePhysicalCameraId = null,
            aperture = frame.optDouble("aperture", Double.NaN).toFloat().takeIf { it.isFinite() && it > 0f },
            focalLengthMm = frame.optDouble("focalLengthMm", Double.NaN).toFloat().takeIf { it.isFinite() && it > 0f },
            focusDistanceM = frame.optDouble("focusDistanceDiopters", Double.NaN)
                .takeIf { it.isFinite() && it > 0.0 }?.let { (1.0 / it).toFloat() },
            flashFired = if (frame.has("flashState")) frame.getInt("flashState").let { it == 3 || it == 4 } else null,
            aeMode = if (frame.has("aeMode")) frame.getInt("aeMode") else null,
            awbMode = if (frame.has("awbMode")) frame.getInt("awbMode") else null,
            exposureCompensationEv = if (frame.has("exposureCompensationSteps")) {
                (frame.getInt("exposureCompensationSteps") *
                    container.optDouble("exposureCompensationStep", Double.NaN)).takeIf(Double::isFinite)
            } else null,
            digitalZoomRatio = frame.optDouble("digitalZoomRatio", Double.NaN).toFloat()
                .takeIf { it.isFinite() && it >= 1f && container.optBoolean("zoomRatioIsDigital", false) }
        )
    }

    /**
     * Parses the optional per-frame `lensShadingMapWidth` /
     * `lensShadingMapHeight` / `lensShadingMap` triplet (four nested
     * R, Gr, Gb, B planes, cf. `CrawLensShading.toFrameJson`)
     * into Camera2 map order. Strictly validated (extents, plane
     * counts, finite gains >= 1.0 as `LensShadingModel` requires);
     * any defect nulls the map (no android Log here: this path runs in
     * plain JVM unit tests), leaving the frame to merge uncorrected
     * exactly as before.
     */
    private fun lensShadingSnapshot(frame: JSONObject, pattern: BayerPattern): LensShadingSnapshot? {
        if (!frame.has("lensShadingMapWidth") || !frame.has("lensShadingMapHeight")
            || !frame.has("lensShadingMap")
        ) return null
        // Any defect nulls the map, leaving the frame to merge
        // uncorrected exactly as before.
        return try {
            val columns = frame.getInt("lensShadingMapWidth")
            val rows = frame.getInt("lensShadingMapHeight")
            val planes = frame.getJSONArray("lensShadingMap")
            buildSnapshot(columns, rows, pattern, List(planes.length()) { ch ->
                val plane = planes.getJSONArray(ch)
                List(plane.length()) { i -> plane.getDouble(i) }
            })
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Pure core of [lensShadingSnapshot] (plain-JVM testable; the JSON
     * shell above stays a trivial projection because android stubs
     * return defaults under unit tests). Interleaves the four nested
     * R, Gr, Gb, B planes into Camera2 map order based on frame CFA; throws on any
     * shape/value defect.
     */
    fun buildSnapshot(columns: Int, rows: Int, pattern: BayerPattern, planes: List<List<Double>>): LensShadingSnapshot {
        require(rows in 1..CrawLensShading.MAX_EXTENT
            && columns in 1..CrawLensShading.MAX_EXTENT) {
            "lens-shading grid extents out of range ($columns x $rows)"
        }
        require(planes.size == 4) { "lens-shading map needs 4 planes" }
        val points = Math.multiplyExact(rows, columns)
        val gains = FloatArray(Math.multiplyExact(points, 4))
        val redOnEvenRow = pattern.colorAt(0, 0) == CfaColor.RED || pattern.colorAt(1, 0) == CfaColor.RED
        for (ch in 0 until 4) {
            val plane = planes[ch]
            require(plane.size == points) { "lens-shading plane $ch size mismatch" }
            val channel = if (!redOnEvenRow && ch in 1..2) 3 - ch else ch
            for (i in 0 until points) gains[i * 4 + channel] = plane[i].toFloat()
        }
        require(gains.all { it.isFinite() && it >= 1f }) {
            "lens-shading gains must be finite and at least 1.0"
        }
        return LensShadingSnapshot(rows, columns, ImmutableFloatValues(gains))
    }

    /** Old bursts stored only the sensor mount; assume an upright phone for those. */
    internal fun resolveOrientation(
        frameExif: Int, containerExif: Int, sensorDegrees: Int,
        deviceDegrees: Int = 0, frontFacing: Boolean = false
    ): Int = frameExif.takeIf { it in 1..8 }
        ?: containerExif.takeIf { it in 1..8 }
        ?: CaptureOrientation.exif(sensorDegrees, deviceDegrees, frontFacing)

    fun cfaFrom(sensorArrangement: String): BayerPattern = when (sensorArrangement.lowercase()) {
        "rggb" -> BayerPattern.RGGB
        "grbg" -> BayerPattern.GRBG
        "gbrg" -> BayerPattern.GBRG
        "bggr" -> BayerPattern.BGGR
        else -> throw IllegalArgumentException("Unknown sensor arrangement $sensorArrangement")
    }

    fun normalizationFor(metadata: RawFrameMetadata): RawNormalization =
        metadata.normalizationOrNull()
            ?: throw IllegalStateException("Offline frame has no black/white levels")

    /** The take's colours; older takes of Pixels up to the 7 series hold plain sRGB, repaired like an opened DNG. */
    private fun staticColor(container: JSONObject, frame: JSONObject): CameraColorRepair.StaticColor {
        val model = container.optJSONObject("camera")?.optString("model").orEmpty().ifBlank {
            container.optString("UniqueCameraModel").let { it.substring(it.indexOf("Pixel").coerceAtLeast(0)) } }
        val focal = frame.optDouble("focalLengthMm", Double.NaN).takeIf { it.isFinite() && it > 0 }
            ?: container.optJSONObject("lens")?.optJSONArray("focal_lengths")?.optDouble(0)?.takeIf { it.isFinite() && it > 0 }
        return CameraColorRepair.ofDng(CameraColorRepair.StaticColor(
            matrix("colorMatrix1", container), matrix("colorMatrix2", container),
            matrix("calibrationMatrix1", container), matrix("calibrationMatrix2", container),
            matrix("forwardMatrix1", container), matrix("forwardMatrix2", container),
            container.optInt("referenceIlluminant1", 0).takeIf { it > 0 },
            container.optInt("referenceIlluminant2", 0).takeIf { it > 0 }), model.trim(), focal?.toFloat())
    }

    private fun matrix(name: String, container: JSONObject): ImmutableDoubleValues? =
        if (!container.has(name)) null else container.getJSONArray(name).let { array ->
            require(array.length() == 9) { "Container $name needs 9 entries" }
            // CRAW stores getElement(column, row) in row-major order. Live Camera2
            // snapshots use column-major order; match that boundary so development
            // and DNG writers each perform their existing single conversion.
            ImmutableDoubleValues(DoubleArray(9) { index ->
                array.getDouble((index % 3) * 3 + index / 3)
            })
        }
}
