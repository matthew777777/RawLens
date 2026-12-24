// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Streaming CFA DNG export of the 200 MP 4x4 readout after its remosaic to Bayer. */
object LapisHexaDng {
    const val ALGORITHM = "RawLens HGF-U 4x4 network"
    const val FALLBACK_ALGORITHM = "rawr-49b013db/Hexadeca-sum-Quad-Detail"

    /** Built while the camera Image is still open (the factory reads its plane geometry). */
    @JvmStatic
    fun metadata(image: Image, characteristics: CameraCharacteristics, result: TotalCaptureResult,
                 exifOrientation: Int): Any =
        RawFrameMetadataFactory.capture("0", image, characteristics, result, exifOrientation).let { m ->
            val map = RawShadingCalibration.readoutMap(m.lensShadingMap)
            m.copy(sensorReadoutProfile = "200to50-rawr49b013db", lensShadingMap = map,
                lensShadingAlreadyApplied = RawShadingCalibration.alreadyApplied(map, m.lensShadingAlreadyApplied))
        }

    @JvmStatic
    fun recordShading(report: org.json.JSONObject, metadata: Any) {
        val m = metadata as RawFrameMetadata
        report.put("lensShadingMapAvailable", m.lensShadingMap != null)
            .put("lensShadingAlreadyApplied", m.lensShadingAlreadyApplied)
        m.lensShadingMap?.let {
            report.put("lensShadingMapRows", it.rows).put("lensShadingMapColumns", it.columns)
                .put("lensShadingMapMax", it.gains.toList().maxOrNull())
        }
    }

    /** Small cross-process sidecar; matrices use the existing offline-merge contract. */
    @JvmStatic
    fun writeDevelopMetadata(file: File, metadata: Any, width: Int, height: Int, black: Float) {
        val m = metadata as RawFrameMetadata
        val container = org.json.JSONObject().put("sensorArrangment", "gbrg")
            .put("blackLevel", org.json.JSONArray(listOf(black * 4, black * 4, black * 4, black * 4))).put("whiteLevel", 4092)
        fun matrix(key: String, v: ImmutableDoubleValues?) {
            v?.let { container.put(key, org.json.JSONArray(List(9) { i -> it[(i % 3) * 3 + i / 3] })) }
        }
        matrix("colorMatrix1", m.colorMatrix1); matrix("colorMatrix2", m.colorMatrix2)
        matrix("calibrationMatrix1", m.cameraCalibration1); matrix("calibrationMatrix2", m.cameraCalibration2)
        matrix("forwardMatrix1", m.forwardMatrix1); matrix("forwardMatrix2", m.forwardMatrix2)
        m.referenceIlluminant1?.let { container.put("referenceIlluminant1", it) }
        m.referenceIlluminant2?.let { container.put("referenceIlluminant2", it) }
        val frame = org.json.JSONObject().put("width", width).put("height", height)
            .put("timestamp", m.timestampNanos.toString()).put("exifOrientation", m.exifOrientation)
        frame.put("sensorReadoutProfile", "200to50-rawr49b013db")
        frame.put("lensShadingAlreadyApplied", m.lensShadingAlreadyApplied)
        RawShadingCalibration.readoutMap(m.lensShadingMap)?.takeUnless { m.lensShadingAlreadyApplied }?.let { map ->
            frame.put("lensShadingMapWidth", map.columns).put("lensShadingMapHeight", map.rows)
                .put("lensShadingMap", org.json.JSONArray(List(4) { channel ->
                    org.json.JSONArray(List(map.rows * map.columns) { point -> map.gains[point * 4 + channel] })
                }))
        }
        m.neutralColorPoint?.let { frame.put("asShotNeutral", org.json.JSONArray(it.toDoubleArray().toList())) }
        m.sensitivityIso?.let { frame.put("iso", it) }
        m.exposureTimeNanos?.let { frame.put("exposureTime", it) }
        m.aperture?.let { frame.put("aperture", it) }
        m.focalLengthMm?.let { frame.put("focalLengthMm", it) }
        m.focusDistanceM?.takeIf { it > 0f }?.let { frame.put("focusDistanceDiopters", 1f / it) }
        file.writeText(org.json.JSONObject().put("container", container).put("frame", frame).toString())
    }

    internal fun fields(metadata: RawFrameMetadata, width: Int, height: Int, black: Float,
                        description: String, captureTime: Long): TiffFields {
        val base = HdrPlusDngWriter.buildFields(BayerPattern.GBRG, metadata, null, DngCompression.UNCOMPRESSED)
        return TiffFields().apply {
            base.payloads.forEachIndexed { index, bytes ->
                val tag = base.descriptors[index * 3]
                if (tag != 50714 && tag != 50717) this.tag(tag, base.descriptors[index * 3 + 1], bytes)
            }
            ascii(270, description)
            ascii(306, DngExifDirectory.dateTime(captureTime))
            rationals(50714, DoubleArray(4) { black.toDouble() * 4 })
            longs(50717, 4092)
            longs(50829, 0, 0, height, width)
            rationals(50719, doubleArrayOf(0.0, 0.0))
            rationals(50720, doubleArrayOf(width.toDouble(), height.toDouble()))
            bytes(50710, byteArrayOf(0, 1, 2))
            shorts(50711, 1)
            RawShadingCalibration.readoutMap(metadata.lensShadingMap)
                ?.takeUnless { metadata.lensShadingAlreadyApplied }?.let { map ->
                    // Same full field of view after 2x reduction. Normalized map coordinates
                    // survive; only the output Bayer bounds change. No second sensor crop.
                    undefined(51009, TinyDngMetadata.gainMap(map, BayerPattern.GBRG,
                        RawCrop(0, 0, width, height), 0))
                }
        }
    }

    /**
     * Original 200 MP readout, no conversion: 16320x12240 10-bit samples with their real 4x4 GBRG
     * block CFA, stated as an 8x8 CFARepeatPattern (DNG SDK maximum, so Adobe readers open it).
     * For our own merges (MFSR / LK-R Lite merge these samples directly) and archival.
     */
    @JvmStatic
    fun writeOriginal(file: File, raw16: ByteBuffer, width: Int, height: Int, metadata: Any,
                      timestampNs: Long, black: Float, index: Int, count: Int) {
        val m = metadata as RawFrameMetadata
        require(width % 8 == 0 && height % 8 == 0 && raw16.capacity().toLong() >= width.toLong() * height * 2)
        val time = System.currentTimeMillis()
        val description = "Original 200 MP readout ${width}x${height} RAW10, 4x4 GBRG block CFA (8x8 pattern), " +
            "no remosaic; black=$black, white=1023; frame ${index + 1}/$count, timestamp=$timestampNs ns; " +
            "lens shading not applied and not stored."
        val gbrg = arrayOf(intArrayOf(1, 2), intArrayOf(0, 1))
        val base = HdrPlusDngWriter.buildFields(BayerPattern.GBRG, m, null, DngCompression.UNCOMPRESSED)
        val skip = setOf(33421, 33422, 50714, 50717, 50713, 50829, 50719, 50720, 51009, 51008, 51022)
        val fields = TiffFields().apply {
            base.payloads.forEachIndexed { i, bytes ->
                val tag = base.descriptors[i * 3]
                if (tag !in skip) this.tag(tag, base.descriptors[i * 3 + 1], bytes)
            }
            ascii(270, description)
            ascii(306, DngExifDirectory.dateTime(time))
            shorts(33421, 8, 8)
            bytes(33422, ByteArray(64) { gbrg[(it / 8 / 4) and 1][(it % 8 / 4) and 1].toByte() })
            shorts(50713, 1, 1)
            rationals(50714, doubleArrayOf(black.toDouble()))
            longs(50717, 1023)
            longs(50829, 0, 0, height, width)
            rationals(50719, doubleArrayOf(0.0, 0.0))
            rationals(50720, doubleArrayOf(width.toDouble(), height.toDouble()))
        }
        val rowsPerStrip = 32
        FileOutputStream(file).use { out ->
            TinyDngImageWriter.write(out, width, height, 1, 16, 1, 32803, rowsPerStrip,
                fields, DngExifDirectory.fields(m, time),
                null, (height + rowsPerStrip - 1) / rowsPerStrip) { strip ->
                val y = strip * rowsPerStrip
                val bytes = ByteArray(width * minOf(rowsPerStrip, height - y) * 2)
                raw16.duplicate().apply { position(y * width * 2); get(bytes) }
                bytes
            }
            out.fd.sync()
        }
    }

    /**
     * Own sensor zoom: the output covers the centre 1/zoom of the field, so the shading map is
     * resampled to that region (bilinear, same grid size) and the focal length scaled.
     */
    @JvmStatic
    fun zoomed(metadata: Any, zoom: Int): Any {
        val m = metadata as RawFrameMetadata
        if (zoom <= 1) return m
        val map = RawShadingCalibration.readoutMap(m.lensShadingMap)
        val cropped = map?.let { src ->
            val out = FloatArray(src.rows * src.columns * 4)
            fun at(r: Int, c: Int, ch: Int) = src.gains[(r * src.columns + c) * 4 + ch]
            for (r in 0 until src.rows) for (c in 0 until src.columns) {
                // Map point centres span the full field; take the same lattice over the centre crop.
                val fy = (if (src.rows > 1) r.toFloat() / (src.rows - 1) else 0.5f)
                    .let { 0.5f + (it - 0.5f) / zoom } * (src.rows - 1)
                val fx = (if (src.columns > 1) c.toFloat() / (src.columns - 1) else 0.5f)
                    .let { 0.5f + (it - 0.5f) / zoom } * (src.columns - 1)
                val y0 = fy.toInt().coerceIn(0, maxOf(0, src.rows - 2)); val x0 = fx.toInt().coerceIn(0, maxOf(0, src.columns - 2))
                val y1 = minOf(y0 + 1, src.rows - 1); val x1 = minOf(x0 + 1, src.columns - 1)
                val ty = (fy - y0).coerceIn(0f, 1f); val tx = (fx - x0).coerceIn(0f, 1f)
                for (ch in 0 until 4) out[(r * src.columns + c) * 4 + ch] =
                    (at(y0, x0, ch) * (1 - tx) + at(y0, x1, ch) * tx) * (1 - ty) +
                    (at(y1, x0, ch) * (1 - tx) + at(y1, x1, ch) * tx) * ty
            }
            LensShadingSnapshot(src.rows, src.columns, ImmutableFloatValues(out))
        }
        return m.copy(lensShadingMap = cropped ?: m.lensShadingMap,
            focalLengthMm = m.focalLengthMm?.let { it * zoom })
    }

    @JvmStatic
    fun write(file: File, bayer16: ByteBuffer, width: Int, height: Int, metadata: Any,
              timestampNs: Long, black: Float, phaseFit: Boolean, zoom: Int = 1, learned: Boolean = true) {
        val m = metadata as RawFrameMetadata
        require(width > 0 && height > 0 && bayer16.capacity().toLong() >= width.toLong() * height * 2)
        val time = System.currentTimeMillis()
        val description = "${if (learned) ALGORITHM else FALLBACK_ALGORITHM}; source 16320x12240 RAW10, 4x4 GBRG; " +
            (if (learned) when (zoom) {
                4 -> "own 4x sensor zoom: centre ${width}x${height} crop at full resolution, DN x4; "
                2 -> "own 2x sensor zoom: centre ${width * 2}x${height * 2} crop, network RGB 2x2 mean, then GBRG CFA; "
                else -> "network RGB 2x2 mean, then ${width}x${height} GBRG CFA; "
            } else when (zoom) {
                4 -> "own 4x sensor zoom: centre ${width}x${height} crop, rawr High 4x4-block remosaic, DN x4; "
                2 -> "own 2x sensor zoom: centre ${width * 2}x${height * 2} crop, exact 2x2 same-colour sums to Quad, Detail remosaic to ${width}x${height}; "
                else -> "exact 2x2 same-colour sums to Quad; Detail remosaic to ${width}x${height} GBRG CFA; "
            }) +
            "phase fit=$phaseFit; x4 source code scale, black=${black * 4}, white=4092; " +
            "reference timestamp=$timestampNs ns; single frame; shading=" +
            (if (m.lensShadingMap != null && !m.lensShadingAlreadyApplied) "matched-frame GainMap opcode" else
                if (m.lensShadingAlreadyApplied) "already applied" else "map unavailable") +
            "; distortion calibration unavailable."
        val rowsPerStrip = 64
        FileOutputStream(file).use { out ->
            TinyDngImageWriter.write(out, width, height, 1, 16, 1, 32803, rowsPerStrip,
                fields(m, width, height, black, description, time), DngExifDirectory.fields(m, time),
                null, (height + rowsPerStrip - 1) / rowsPerStrip) { strip ->
                val y = strip * rowsPerStrip
                val bytes = ByteArray(width * minOf(rowsPerStrip, height - y) * 2)
                bayer16.duplicate().apply { position(y * width * 2); get(bytes) }
                bytes
            }
            out.fd.sync()
        }
    }
}
