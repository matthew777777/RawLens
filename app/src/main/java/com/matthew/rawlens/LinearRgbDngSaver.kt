// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.ContentValues
import android.content.Context
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import java.io.IOException

/**
 * Prompt 5B publication for the Linear RGB prime DNG. Separate from the
 * source-Bayer [DngSaver], which is frozen: pending MediaStore insert, stream
 * the writer output, publish on success, and delete the incomplete entry on
 * every failure so no half-written DNG is ever visible.
 */
class LinearRgbDngSaver(private val context: Context) {
    fun saveLinearRgb(
        image: MergedLinearRgb,
        metadata: RawFrameMetadata,
        provenance: MergeProvenance,
        captureId: Long = System.currentTimeMillis(),
        gps: GpsLocation? = null,
        noiseProfileOverride: DoubleArray? = null
    ): String = publish(captureId, metadata.exifOrientation) {
        LinearRgbDngWriter.write(it, image, metadata, provenance, gps, noiseProfileOverride, captureId)
    }

    /**
     * Same publication through [LinearRgbDngWriter.writeStriped] (pixel-
     * identical to [saveLinearRgb]): samples are read band by band from
     * [rgb], interleaved RGB in a native buffer, so no frame-sized heap copy
     * is made (C11: ~150 MB at 12 MP for MFSR).
     */
    fun saveLinearRgbStriped(
        width: Int,
        height: Int,
        rgb: java.nio.FloatBuffer,
        metadata: RawFrameMetadata,
        provenance: MergeProvenance,
        captureId: Long = System.currentTimeMillis(),
        gps: GpsLocation? = null,
        noiseProfileOverride: DoubleArray? = null,
        white: Float = 1f,
        /** Exposure-bracket merge ([MfsrMerge.MfsrResult.hdrBracket]): 32-bit float DNG, full range. */
        floatHdr: Boolean = false
    ): String {
        require(rgb.capacity() >= Math.multiplyExact(Math.multiplyExact(width, height), 3)) { "RGB buffer too small" }
        val chosen = context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE)
            .getBoolean(KEY_LOSSLESS_JPEG, false)
        // Float (HDR bracket) files have no lossless JPEG mode; the writer keeps them uncompressed.
        val losslessJpeg = chosen || (!floatHdr && LargeDngCompression.applies(context, width.toLong() * height, false))
        // Embedded preview: without one, phone galleries / messengers decode the whole merged file.
        val preview = if (!DngPreview.enabled(context)) null else runCatching {
            DngPreview.jpeg(DngPreview.renderLinear(width, height, rgb, metadata.neutralColorPoint?.toDoubleArray(), white))
        }.onFailure { Log.w(LOG_TAG, "Linear RGB DNG preview render skipped", it) }.getOrNull()
        return publish(captureId, metadata.exifOrientation, seekable = losslessJpeg, preview = preview) { out ->
            LinearRgbDngWriter.writeStriped(out, width, height, metadata, provenance, gps,
                noiseProfileOverride = noiseProfileOverride, captureTimeMillis = captureId, white = white,
                losslessJpeg = losslessJpeg, floatHdr = floatHdr,
                extraHead = preview?.let { DngPreview.tailBytes(it.third.size) } ?: 0) { startY, rows, band ->
                val src = rgb.duplicate()
                src.position(startY * width * 3)
                src.get(band, 0, rows * width * 3)
            }
        }
    }

    /** Linear RGB DNG read band by band through [fill] (panorama canvas); lossless JPEG as for other merges. */
    fun saveBands(
        width: Int,
        height: Int,
        metadata: RawFrameMetadata,
        provenance: MergeProvenance,
        displayName: String,
        captureId: Long,
        gps: GpsLocation? = null,
        fill: (startY: Int, rows: Int, rgb: FloatArray) -> Unit
    ): String {
        val losslessJpeg = context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE)
            .getBoolean(KEY_LOSSLESS_JPEG, false) || LargeDngCompression.applies(context, width.toLong() * height, false)
        return publish(captureId, metadata.exifOrientation, seekable = losslessJpeg, displayName = displayName) { out ->
            LinearRgbDngWriter.writeStriped(out, width, height, metadata, provenance, gps,
                captureTimeMillis = captureId, losslessJpeg = losslessJpeg, fillRgbStrip = fill)
        }
    }

    private fun publish(
        captureId: Long,
        exifOrientation: Int,
        seekable: Boolean = false,
        preview: Triple<Int, Int, ByteArray>? = null,
        displayName: String = CaptureFileNames.linearRgbDng(captureId),
        writeTo: (java.io.OutputStream) -> Unit
    ): String {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
            put(MediaStore.Images.Media.RELATIVE_PATH, "DCIM/RawLens")
            put(MediaStore.Images.Media.DATE_TAKEN, captureId)
            put(MediaStore.Images.Media.ORIENTATION, CaptureOrientation.degreesFromExif(exifOrientation))
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("Could not create Linear RGB DNG media entry")
        try {
            val output = if (seekable) {
                resolver.openFileDescriptor(uri, "rw")?.let { ParcelFileDescriptor.AutoCloseOutputStream(it) }
            } else {
                resolver.openOutputStream(uri, "w")
            } ?: throw IOException("Could not open Linear RGB DNG output stream")
            output.use(writeTo)
            preview?.let { (pw, ph, jpeg) ->
                runCatching {
                    resolver.openFileDescriptor(uri, "rw")?.use { DngPreview.appendToFile(it.fileDescriptor, jpeg, pw, ph) }
                }.onFailure { Log.w(LOG_TAG, "Linear RGB DNG preview skipped for $displayName", it) }
            }
            values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) throw IOException("Could not publish Linear RGB DNG")
            Log.i(LOG_TAG, "Linear RGB prime DNG saved=$displayName")
            return displayName
        } catch (failure: Exception) {
            resolver.delete(uri, null, null)
            throw failure
        }
    }

    companion object {
        internal const val KEY_LOSSLESS_JPEG = "linear_rgb_dng_lossless_jpeg"
        private const val LOG_TAG = "RawLensDng"
    }
}
