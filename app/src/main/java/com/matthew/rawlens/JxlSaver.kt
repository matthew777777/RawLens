// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CaptureResult
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.provider.MediaStore
import java.io.IOException

/**
 * Pending-MediaStore JPEG XL writer. Every failure deletes its unpublished entry.
 *
 * Metadata: `androidx.exifinterface` cannot parse or write JXL, so — unlike
 * [JpegSaver] — capture metadata is embedded at encode time as `Exif` / `xml `
 * BMFF boxes (darktable parity, see `src/imageio/format/jxl.c`), built by
 * [JxlMetadataBoxes] with the same tag values the JPEG path writes.
 */
class JxlSaver(private val context: Context) {
    @Throws(IOException::class)
    /**
     * Takes ownership of [developed]: its pixels are released here, before the encode.
     *
     * @param result live capture result for the AWB EXIF tag;
     * null for offline merges, which carry no Camera2 result (the tag is omitted).
     */
    fun save(
        developed: DevelopedJxl,
        metadata: RawFrameMetadata,
        result: CaptureResult?,
        captureTimeMillis: Long = System.currentTimeMillis(),
        typeSuffix: String? = null,
        gps: GpsLocation? = null,
        // Burst folder grouping, mirrors JpegSaver.save: null keeps flat.
        subfolder: String? = null,
        sourceCamera: Pair<String?, String?>? = null,
        onPublished: ((Uri) -> Unit)? = null
    ): String = OutputCrop.crop(developed, OutputCrop.factor(metadata)).use { developed ->
        saveOwned(developed, metadata, result, captureTimeMillis, typeSuffix, gps, subfolder, sourceCamera, onPublished)
    }

    private fun saveOwned(
        developed: DevelopedJxl,
        metadata: RawFrameMetadata,
        result: CaptureResult?,
        captureTimeMillis: Long,
        typeSuffix: String?,
        gps: GpsLocation?,
        subfolder: String?,
        sourceCamera: Pair<String?, String?>?,
        onPublished: ((Uri) -> Unit)?
    ): String {
        val startedAt = SystemClock.elapsedRealtime()
        val settings = developed.settings.resolved()
        val frame = FrameBorder.prefs(context)
        val frameInfo = if (frame.active) FrameBorder.info(context, metadata, gps, captureTimeMillis, sourceCamera, frame) else null
        val storedOrientation = metadata.exifOrientation
        // A framed file is written upright, so its tags say orientation 1.
        @Suppress("NAME_SHADOWING")
        val metadata = if (frameInfo != null) metadata.copy(exifOrientation = 1) else metadata
        val displayName = CaptureFileNames.fileName(captureTimeMillis, typeSuffix, EXTENSION)
        if (subfolder != null) BurstSidecar.requireSubfolder(subfolder)
        val relativePath = if (subfolder != null) "DCIM/RawLens/$subfolder" else "DCIM/RawLens"
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
            put(MediaStore.MediaColumns.MIME_TYPE, MIME_TYPE)
            put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
            put(MediaStore.MediaColumns.DATE_TAKEN, captureTimeMillis)
            // Galleries cannot EXIF-parse JXL (like ExifInterface), so they
            // depend on this column; omitting it shows portrait shots sideways.
            put(MediaStore.Images.Media.ORIENTATION, exifOrientationDegrees(metadata.exifOrientation))
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = insertPendingOutput(values, subfolder)
        val insertedAt = SystemClock.elapsedRealtime()
        var rgb: java.nio.ByteBuffer? = null
        var outW = developed.width
        var outH = developed.height
        try {
            val framed = FrameBorder.applyHalfRgba(
                developed.halfRgba, developed.width, developed.height, storedOrientation,
                settings.hdrTransfer == JxlHdrTransfer.PQ, frame,
                frameInfo
            ) { HdrPlusVulkan.allocBuffer(it.toLong()) }
            outW = framed?.second ?: developed.width
            outH = framed?.third ?: developed.height
            try {
                rgb = JxlPixelPack.packRgb(
                    framed?.first ?: developed.halfRgba, outW, outH, settings
                ) { HdrPlusVulkan.allocBuffer(it.toLong()) }
            } finally {
                framed?.first?.let(HdrPlusVulkan::freeBuffer)
            }
            // Gallery seat thumbnail: Android cannot decode JPEG XL itself.
            CaptureThumbCache.saveFromHalfRgba(context, uri, developed.halfRgba, developed.width,
                developed.height, exifOrientationDegrees(storedOrientation))
            // Free before libjxl makes its own copies.
            developed.close()
            val packedAt = SystemClock.elapsedRealtime()
            val boxes = JxlMetadataBoxes.build(
                metadata = metadata,
                awbAuto = result?.get(CaptureResult.CONTROL_AWB_MODE)?.let {
                    it == CaptureResult.CONTROL_AWB_MODE_AUTO
                },
                captureTimeMillis = captureTimeMillis,
                displayP3 = settings.displayP3,
                gps = gps,
                make = if (sourceCamera == null) Build.MANUFACTURER else sourceCamera.first.orEmpty(),
                model = if (sourceCamera == null) Build.MODEL else sourceCamera.second.orEmpty(),
                hdrPq = settings.hdrTransfer == JxlHdrTransfer.PQ,
                outputWidth = outW,
                outputHeight = outH
            )
            resolver.openFileDescriptor(uri, "rw")?.use { descriptor ->
                NativeJxlEncoder.encode(
                    rgb, outW, outH,
                    descriptor, settings,
                    iccProfile = ByteArray(0),
                    exif = boxes.exif,
                    xmp = boxes.xmp,
                    orientation = metadata.exifOrientation
                )
            } ?: throw IOException("Could not open JXL output descriptor")
            val encodedAt = SystemClock.elapsedRealtime()

            values.clear()
            values.put(MediaStore.MediaColumns.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) {
                throw IOException("Could not publish pending JXL media entry")
            }
            val publishedAt = SystemClock.elapsedRealtime()
            Log.i(
                LOG_TAG,
                "JXL save ${outW}x${outH} " +
                    "${settings.bitDepth.label} ${settings.pixelType.label} " +
                    "${settings.hdrTransfer.label} q=${settings.quality} " +
                    "effort=${settings.effort} tier=${settings.decodingSpeed}: " +
                    "insert=${insertedAt - startedAt}ms pack=${packedAt - insertedAt}ms " +
                    "encode=${encodedAt - packedAt}ms publish=${publishedAt - encodedAt}ms " +
                    "total=${publishedAt - startedAt}ms"
            )
            onPublished?.invoke(uri)
            return displayName
        } catch (failure: Throwable) {
            resolver.delete(uri, null, null)
            throw failure
        } finally {
            rgb?.let(HdrPlusVulkan::freeBuffer)
        }
    }

    private fun insertPendingOutput(values: ContentValues, subfolder: String?): Uri {
        val resolver = context.contentResolver
        val uri = try {
            resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        } catch (failure: IllegalArgumentException) {
            if (failure.message != "Unsupported MIME type $MIME_TYPE") throw failure

            // The Downloads collection accepts MIME types absent from Android's extension map.
            val relativePath = if (subfolder != null) "Download/RawLens/$subfolder" else "Download/RawLens"
            val downloadValues = ContentValues(values).apply {
                put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
                remove(MediaStore.Images.Media.ORIENTATION)
            }
            Log.i(LOG_TAG, "MediaStore Images rejected $MIME_TYPE; saving to $relativePath")
            resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, downloadValues)
        }
        return uri ?: throw IOException("Could not create pending JXL media entry")
    }

    companion object {
        const val EXTENSION = "jxl"
        const val MIME_TYPE = "image/jxl"
        private const val LOG_TAG = "RawLensDevelop"

        /** MediaStore wants degrees; EXIF/JXL carry the 1..8 orientation code. */
        internal fun exifOrientationDegrees(orientation: Int): Int = when (orientation) {
            3 -> 180
            6 -> 90
            8 -> 270
            else -> 0
        }
    }
}
