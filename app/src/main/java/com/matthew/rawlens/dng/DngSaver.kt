// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.media.Image
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.nio.ByteOrder

/**
 * Writes RAW_SENSOR as DNG while keeping DNG serialization separate from RawLens JPEG development.
 *
 * Android's official Camera2 DngCreator is the default because it owns the Camera2 -> DNG metadata
 * translation (NoiseProfile, ActiveArea, CFA, OpcodeList2/GainMap, hot pixels, etc). The patched
 * TinyDNG path is retained as an explicit diagnostic/fallback backend.
 */
class DngSaver(private val context: Context) {
    /**
     * @param sixteenBit selects the 16-bit normalized writer
     *   ([HdrPlusDngWriter]) instead of the 32-bit float writer
     *   ([FloatCfaDngWriter]). HDR+ merges use 16-bit; fusion/SR keep
     *   32-bit float.
     * @param hdrPlusProvenance merge facts for the 16-bit path's
     *   ImageDescription block; ignored by the 32-bit path.
     * @param description ImageDescription for the 32-bit path; null omits
     *   it. Ignored by the 16-bit path (provenance owns that block).
     */
    fun saveMerged(cfa: UnpackedRawCfa, metadata: RawFrameMetadata,
                   captureId: Long = System.currentTimeMillis(),
                   gps: GpsLocation? = null,
                   displayName: String? = null,
                   sixteenBit: Boolean = false,
                   hdrPlusProvenance: HdrPlusProvenance? = null,
                   baselineExposureEv: Double? = null,
                   description: String? = null,
                   dngCompression: DngCompression = DngCompression.UNCOMPRESSED): String {
        val resolvedName = displayName ?: CaptureFileNames.hdrDng(captureId)
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, resolvedName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
            put(MediaStore.Images.Media.RELATIVE_PATH, "DCIM/RawLens")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("Could not create HDR DNG media entry")
        try {
            val mergedCompression =
                if (sixteenBit) dngCompression else DngCompression.UNCOMPRESSED
            openDngOutput(uri, mergedCompression)?.use {
                if (sixteenBit) HdrPlusDngWriter.write(it, cfa, metadata, gps,
                    captureTimeMillis = captureId, provenance = hdrPlusProvenance,
                    compression = mergedCompression)
                else FloatCfaDngWriter.write(it, cfa, metadata, gps,
                    baselineExposureEv = baselineExposureEv, description = description,
                    captureTimeMillis = captureId)
            } ?: throw IOException("Could not open HDR DNG output stream")
            values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) throw IOException("Could not publish HDR DNG")
            return resolvedName
        } catch (failure: Exception) {
            resolver.delete(uri, null, null)
            throw failure
        }
    }

    /**
     * @param dngCompression Selects the encoding for integer CFA samples.
     * Both compressed formats use TinyDNG. Lossless JPEG also supports
     * packed frames by unpacking the native sensor codes to 16-bit storage.
     * Capture and GPS directories are appended before publication.
     */
    @Throws(IOException::class)
    internal fun save(
        image: Image,
        characteristics: CameraCharacteristics,
        result: CaptureResult,
        orientation: Int,
        userOverrides: DngMetadataOverrides = DngMetadataOverrides(),
        metadata: RawFrameMetadata,
        backend: DngWriterBackend = DngWriterBackend.DEFAULT,
        fileNameSuffix: String? = null,
        captureId: Long = System.currentTimeMillis(),
        gps: GpsLocation? = null,
        // Burst folder grouping: null keeps the legacy flat DCIM/RawLens
        // layout; non-null must pass BurstSidecar.requireSubfolder and
        // places this frame under DCIM/RawLens/<subfolder>/.
        subfolder: String? = null,
        dngCompression: DngCompression = DngCompression.UNCOMPRESSED,
        /** CPU copy to read instead of [image], whose planes may be unreadable or already released. */
        raw: RawImageView? = null
    ): String {
        val view = raw ?: RawImageView.of(image)
        check(orientation == metadata.exifOrientation) { "DNG orientation snapshot mismatch" }
        // DngCreator writes the HAL's placeholder sRGB ForwardMatrix (OPPO Find X9 Ultra):
        // patch in the repaired colour set unless the user pinned their own matrices.
        val overrides = CameraColorRepair.of(characteristics, metadata.colorCorrectionTransform?.toDoubleArray()).let { sc ->
            val reportedFm1 = characteristics.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1).toImmutableDoubles()
            val reportedCm1 = characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1).toImmutableDoubles()
            val repaired = sc.forwardMatrix1?.toDoubleArray()?.toList() != reportedFm1?.toDoubleArray()?.toList() ||
                sc.colorMatrix1?.toDoubleArray()?.toList() != reportedCm1?.toDoubleArray()?.toList()
            if (!repaired) userOverrides
            else userOverrides.copy(
                colorMatrix1 = userOverrides.colorMatrix1 ?: sc.colorMatrix1?.toRowMajorList(),
                colorMatrix2 = userOverrides.colorMatrix2 ?: sc.colorMatrix2?.toRowMajorList(),
                cameraCalibration1 = userOverrides.cameraCalibration1 ?: sc.calibration1?.toRowMajorList(),
                cameraCalibration2 = userOverrides.cameraCalibration2 ?: sc.calibration2?.toRowMajorList(),
                forwardMatrix1 = userOverrides.forwardMatrix1 ?: sc.forwardMatrix1?.toRowMajorList(),
                forwardMatrix2 = userOverrides.forwardMatrix2 ?: sc.forwardMatrix2?.toRowMajorList())
        }
        overrides.validate()
        if (subfolder != null) BurstSidecar.requireSubfolder(subfolder)

        val displayName = if (fileNameSuffix.isNullOrBlank()) {
            CaptureFileNames.singleDng(captureId)
        } else {
            CaptureFileNames.fileName(captureId, fileNameSuffix, "dng")
        }
        val resolver = context.contentResolver
        val relativePath = if (subfolder != null) "DCIM/RawLens/$subfolder" else "DCIM/RawLens"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
            put(MediaStore.Images.Media.RELATIVE_PATH, relativePath)
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("Could not create media entry")

        // Sampled levels mean the HAL's reported pair was unusable: the
        // platform writer would bake that garbage into the tags (or throw),
        // while TinyDNG consumes the repaired metadata. Reroute unless the
        // user pinned both level tags deliberately (their patch fixes the
        // platform file afterwards).
        val levelsSampled = metadata.blackLevelSource == BlackLevelSource.SAMPLED ||
            metadata.whiteLevelSource == WhiteLevelSource.SAMPLED
        val userPinnedLevels = overrides.blackLevels != null && overrides.whiteLevel != null
        val preCorrection = characteristics.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        val pixelArray = characteristics.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val platformGeometryMatches = PlatformDngCompatibility.matches(
            view.width, view.height, preCorrection?.width(), preCorrection?.height(),
            pixelArray?.width, pixelArray?.height)
        val effectiveBackend = if (view.quadBayer) {
            // Quad-Bayer still: only TinyDNG writes the 4x4 CFA.
            DngWriterBackend.TINY_DNG
        } else if (backend == DngWriterBackend.SHADED_FLOAT) {
            backend
        } else if (metadata.sensorReadoutProfile != null) {
            // The source frame carries verified mode geometry; Camera2's maximum-resolution
            // declaration still describes the unrelated 200MP sensor coordinate space.
            DngWriterBackend.TINY_DNG
        } else if (LensShadingStrength.modified && backend != DngWriterBackend.TINY_DNG) {
            // DngCreator copies the HAL lens-shading map verbatim; the user changed its strength.
            DngWriterBackend.TINY_DNG
        } else if (!platformGeometryMatches && backend != DngWriterBackend.TINY_DNG) {
            Log.w(LOG_TAG, "RAW ${view.width}x${view.height} differs from platform DNG sensor dimensions; forcing TinyDNG for $displayName")
            DngWriterBackend.TINY_DNG
        } else if (levelsSampled && !userPinnedLevels && backend != DngWriterBackend.TINY_DNG) {
            Log.w(LOG_TAG, "HAL black/white levels unusable (sampled black=" +
                "${metadata.blackLevels?.toList()?.joinToString(",")} white=${metadata.whiteLevel}); " +
                "forcing TinyDNG backend for $displayName")
            DngWriterBackend.TINY_DNG
        } else if (ProfileLensDistortion.forCamera(metadata.cameraId) != null &&
            backend != DngWriterBackend.TINY_DNG) {
            // DngCreator writes only Camera2's (zero) distortion; TinyDNG carries the profile warp.
            DngWriterBackend.TINY_DNG
        } else if (metadata.whiteBalanceFallback && backend != DngWriterBackend.TINY_DNG) {
            // DngCreator copies the HAL's NaN AsShotNeutral (no AWB on this
            // stream); TinyDNG writes the gray-world estimate instead.
            Log.w(LOG_TAG, "HAL reported no white balance; forcing TinyDNG backend with estimated " +
                "neutral=${metadata.neutralColorPoint?.toDoubleArray()?.joinToString(",")} for $displayName")
            DngWriterBackend.TINY_DNG
        } else backend

        // Lossless JPEG stores the native codes of packed frames. The
        // original packed export path uses the 16-bit HDR+ writer.
        val packedFormat = PackedRawFormat.ofInt(view.format)
        if (dngCompression == DngCompression.JXL && packedFormat != null) {
            Log.w(LOG_TAG, "JXL DNG compression needs the single-frame path; " +
                "packed frame $displayName stays uncompressed")
        }
        val compression = when {
            effectiveBackend == DngWriterBackend.SHADED_FLOAT -> DngCompression.UNCOMPRESSED
            packedFormat != null && dngCompression == DngCompression.JXL -> DngCompression.UNCOMPRESSED
            else -> dngCompression
        }
        val compressionBackend = if (compression != DngCompression.UNCOMPRESSED) {
            DngWriterBackend.TINY_DNG
        } else effectiveBackend
        try {
            val actualBackend = if (effectiveBackend == DngWriterBackend.SHADED_FLOAT) {
                resolver.openOutputStream(uri, "w")?.use { output ->
                    ShadedFloatDngWriter.write(output,requireNotNull(view.buffer),view.rowStride,view.pixelStride,
                        view.format,metadata,overrides,gps,captureId)
                } ?: throw IOException("Could not open DNG output stream")
                DngWriterBackend.SHADED_FLOAT
            } else if (packedFormat != null && compression != DngCompression.LOSSLESS_JPEG) {
                savePackedCfa(uri, view, metadata, gps, overrides, displayName)
                DngWriterBackend.TINY_DNG
            } else when (compressionBackend) {
                DngWriterBackend.ANDROID -> {
                    resolver.openOutputStream(uri, "w")?.use { output ->
                        writeAndroid(output, image, raw, characteristics, result, orientation, gps)
                    } ?: throw IOException("Could not open DNG output stream")
                    DngWriterBackend.ANDROID
                }

                DngWriterBackend.TINY_DNG -> {
                    openDngOutput(uri, compression)?.use { output ->
                        NativeDngWriter.write(output, view, metadata, result, overrides,
                            jxl = compression == DngCompression.JXL,
                            losslessJpeg = compression == DngCompression.LOSSLESS_JPEG)
                    } ?: throw IOException("Could not open DNG output stream")
                    DngWriterBackend.TINY_DNG
                }

                DngWriterBackend.AUTO -> writeAuto(
                    uri = uri,
                    image = image,
                    raw = raw,
                    view = view,
                    characteristics = characteristics,
                    result = result,
                    orientation = orientation,
                    overrides = overrides,
                    metadata = metadata,
                    gps = gps
                )
                DngWriterBackend.SHADED_FLOAT -> error("Compatibility writer handled above")
            }
            DngCaptureMetadata.apply(context, uri, metadata, captureId, gps)

            // Android DngCreator deliberately follows device Camera2 metadata. Preserve RawLens'
            // optional calibration editor by patching only already-declared tags after writing.
            // TinyDNG already consumed these overrides while constructing its tags, so do not patch
            // it a second time.
            if (actualBackend == DngWriterBackend.ANDROID && !overrides.isEmpty()) {
                DngMetadataPatcher.apply(context, uri, overrides)
            }

            // TinyDNG stills carry no thumbnail, so galleries showed black or "can't open". Not for
            // packed saves (they have one), nor files near Android's 100 MB RAW read window, where the
            // moved IFD0 would hide Orientation. A failure never fails the save.
            if (actualBackend == DngWriterBackend.TINY_DNG && DngPreview.enabled(context)) runCatching {
                resolver.openFileDescriptor(uri, "rw")?.use { file ->
                    if (file.statSize in 1..PREVIEW_MAX_FILE_BYTES &&
                        (packedFormat == null || compression == DngCompression.LOSSLESS_JPEG)) {
                        DngPreview.renderRaw(view, metadata)?.let { render ->
                            val (pw, ph, jpeg) = DngPreview.jpeg(render)
                            DngPreview.appendToFile(file.fileDescriptor, jpeg, pw, ph)
                        }
                    }
                }
            }.onFailure { Log.w(LOG_TAG, "DNG preview skipped for $displayName", it) }

            if (result.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP) == null &&
                characteristics.get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED) != true
            ) {
                Log.w(LOG_TAG, "DNG saved without a lens-shading map; HAL did not return one")
            }

            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) {
                throw IOException("Could not publish pending DNG media entry")
            }
            Log.i(LOG_TAG, "DNG requestedBackend=$backend actualBackend=$actualBackend" +
                (packedFormat?.let { " packed=${it.name}" } ?: "") +
                " compression=${compression.preferenceValue}" + " saved=$displayName")
            return displayName
        } catch (failure: Exception) {
            resolver.delete(uri, null, null)
            throw failure
        }
    }

    /**
     * Packed single-frame save: unpacks to CFA through the bridge, then the
     * 16-bit HDR+ writer (GPS-capable). User calibration overrides patch the
     * file afterwards; a patch failure warns but never fails the save.
     */
    private fun savePackedCfa(
        uri: android.net.Uri,
        view: RawImageView,
        metadata: RawFrameMetadata,
        gps: GpsLocation?,
        overrides: DngMetadataOverrides,
        displayName: String
    ) {
        val normalization = metadata.normalizationOrNull()
            ?: throw IOException("Packed DNG normalization metadata is missing")
        val cfa = RawPackedUnpacker.unpackFrameNormalized(
            requireNotNull(view.buffer), view.width, view.height,
            view.rowStride, view.pixelStride, view.format, normalization,
            byteOrder = ByteOrder.LITTLE_ENDIAN
        )
        val dngBytes = java.io.ByteArrayOutputStream().also {
            HdrPlusDngWriter.write(it, cfa, metadata, gps)
        }.toByteArray()
        // Galleries show the embedded preview, not the RAW: without one the
        // GT 7 Pro's packed DNGs looked black. A preview failure never fails the save.
        val withPreview = if (!DngPreview.enabled(context)) dngBytes else runCatching {
            val (pw, ph, jpeg) = DngPreview.jpeg(cfa, metadata.neutralColorPoint?.toDoubleArray())
            DngPreview.append(dngBytes, jpeg, pw, ph)
        }.onFailure { Log.w(LOG_TAG, "DNG preview skipped for $displayName", it) }.getOrDefault(dngBytes)
        context.contentResolver.openOutputStream(uri, "w")?.use { output ->
            output.write(withPreview)
        } ?: throw IOException("Could not open DNG output stream")
        // The payload is normalized (BlackLevel 4096 / WhiteLevel 65535) and
        // already used the user's levels via [normalization]. Patching those
        // native-code levels (e.g. 64/1023) over it broke every packed DNG
        // with custom levels: white clipped at 1023, black 0 tinted pink.
        // Only the colour/noise calibration still applies as tags.
        val tagOverrides = overrides.copy(blackLevels = null, whiteLevel = null)
        if (!tagOverrides.isEmpty()) {
            runCatching { DngMetadataPatcher.apply(context, uri, tagOverrides) }
                .onFailure { Log.w(LOG_TAG, "Packed DNG calibration patch skipped for $displayName", it) }
        }
    }

    private fun openDngOutput(uri: Uri, compression: DngCompression): OutputStream? {
        val resolver = context.contentResolver
        return if (compression == DngCompression.LOSSLESS_JPEG) {
            resolver.openFileDescriptor(uri, "rw")?.let { ParcelFileDescriptor.AutoCloseOutputStream(it) }
        } else {
            resolver.openOutputStream(uri, "w")
        }
    }

    private fun writeAndroid(
        output: java.io.OutputStream,
        image: Image,
        raw: RawImageView?,
        characteristics: CameraCharacteristics,
        result: CaptureResult,
        orientation: Int,
        gps: GpsLocation?
    ) {
        // Some OEM DngCreator implementations throw AssertionError for rejected
        // metadata. Convert only that platform assertion to a recoverable save error;
        // AUTO can then retry in its fresh output, and explicit ANDROID cannot kill the app.
        try {
            DngCreator(characteristics, result).use { creator ->
                creator.setOrientation(orientation)
                creator.setDescription("RawLens • Android Camera2 DngCreator")
                gps?.let { creator.setLocation(it.toAndroidLocation()) }
                if (raw == null) creator.writeImage(output, image)
                else creator.writeByteBuffer(output, android.util.Size(raw.width, raw.height),
                    requireNotNull(raw.buffer).duplicate().also { it.rewind() }, 0L)
            }
        } catch (failure: AssertionError) {
            throw IOException("Android DNG writer rejected RAW metadata: ${failure.message}", failure)
        }
    }

    /**
     * AUTO must not fall back into a stream containing a partially-written Android DNG. Write the
     * platform attempt to a temporary file first, then copy it atomically into the pending media
     * item. If platform metadata is rejected, TinyDNG writes directly into the still-empty item.
     */
    private fun writeAuto(
        uri: android.net.Uri,
        image: Image,
        raw: RawImageView?,
        view: RawImageView,
        characteristics: CameraCharacteristics,
        result: CaptureResult,
        orientation: Int,
        overrides: DngMetadataOverrides,
        metadata: RawFrameMetadata,
        gps: GpsLocation?
    ): DngWriterBackend {
        val resolver = context.contentResolver
        val temp = File.createTempFile("rawlens_android_dng_", ".dng", context.cacheDir)
        try {
            try {
                FileOutputStream(temp).use { output ->
                    writeAndroid(output, image, raw, characteristics, result, orientation, gps)
                }
                resolver.openOutputStream(uri, "w")?.use { destination ->
                    FileInputStream(temp).use { source -> source.copyTo(destination, COPY_BUFFER_BYTES) }
                } ?: throw IOException("Could not open DNG output stream")
                Log.i(LOG_TAG, "AUTO selected Android Camera2 DngCreator")
                return DngWriterBackend.ANDROID
            } catch (platformFailure: Exception) {
                Log.w(
                    LOG_TAG,
                    "Android DngCreator failed in AUTO; retrying patched TinyDNG: " +
                        (platformFailure.message ?: platformFailure.javaClass.simpleName),
                    platformFailure
                )
                resolver.openOutputStream(uri, "w")?.use { output ->
                    NativeDngWriter.write(output, view, metadata, result, overrides)
                } ?: throw IOException("Could not open DNG output stream for TinyDNG fallback")
                return DngWriterBackend.TINY_DNG
            }
        } finally {
            if (!temp.delete()) Log.w(LOG_TAG, "Could not delete AUTO DNG temp file: ${temp.name}")
        }
    }

    private companion object {
        const val LOG_TAG = "RawLensDng"
        const val COPY_BUFFER_BYTES = 1024 * 1024
        const val PREVIEW_MAX_FILE_BYTES = 95_000_000L
    }
}
