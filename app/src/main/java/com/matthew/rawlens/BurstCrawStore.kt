// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.net.Uri
import android.os.FileUtils
import android.os.ParcelFileDescriptor
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID

/**
 * Offline-merge burst takes: one shutter tap dumps the whole ZSL ring to
 * `IMG_<ts>_BURST.craw` (container `recordingType=BURST`), stored apart
 * from RAW video and excluded from video lists.
 *
 * Phase 1 covers capture-side storage + listing. Pixel decode for the
 * offline MFSR/HDR+ runs arrives with the vendored ContainerReader JNI;
 * listings until then rely on the container footer (frame count) plus
 * file size, never a full decode.
 */
internal object BurstCrawStore {
    private const val TAG = "RawLensCamera"
    const val RECORDING_TYPE_BURST = "BURST"
    const val STAGE_SUBDIR = "raw-bursts"

    /**
     * MIME for every burst publish. MediaStore.Video rejects the custom
     * `video/x-craw` type on Xiaomi and other providers ("Unsupported MIME
     * type video/x-craw", logcat 2026-12-13); PhotonCamera's dev-branch
     * `BurstArchiveStore` likewise publishes `.craw` archives as
     * `application/octet-stream` through the folder grant.
     */
    const val MIME_TYPE = "application/octet-stream"

    data class BurstDumpStats(
        val framesWritten: Int,
        val fileBytes: Long,
        val width: Int,
        val height: Int,
        val durationMs: Long
    )

    data class BurstTake(
        val file: File,
        val frameCount: Int,
        val fileBytes: Long,
        val lastModified: Long
    )

    fun isBurstFile(file: File): Boolean {
        if (!file.isFile) return false
        if (file.extension != "craw") return false
        val stem = file.nameWithoutExtension.uppercase(java.util.Locale.US)
        return stem.endsWith("_${CaptureFileNames.TYPE_BURST}")
    }

    fun burstFileName(captureTimeMillis: Long): String =
        CaptureFileNames.burstCraw(captureTimeMillis)

    /**
     * Closed burst takes eligible for the Merges list, oldest first.
     * Same footer gate as video takes; the actively-dumping [active] file
     * is excluded. Pure filesystem scan, host-testable.
     */
    fun stagedBursts(stageDir: File, active: File? = null): List<File> {
        val files = stageDir.listFiles() ?: return emptyList()
        val activePath = active?.absolutePath
        return files.filter { file ->
            file.isFile && file.extension == "craw" && isBurstFile(file) &&
                file.length() > 0 && file.absolutePath != activePath &&
                hasValidFooter(file)
        }.sortedBy { it.lastModified() }
    }

    /**
     * Listing rows with footer frame counts. Files that fail the footer
     * gate are omitted (unfinalized dumps are never offered for merge).
     */
    fun listTakes(stageDir: File, active: File? = null): List<BurstTake> =
        stagedBursts(stageDir, active).mapNotNull { file ->
            val count = footerFrameCount(file) ?: return@mapNotNull null
            BurstTake(file, count, file.length(), file.lastModified())
        }

    fun hasValidFooter(file: File): Boolean = footerFrameCount(file) != null

    /** Frame count of a cleanly closed .CRAW take, or null when unclosed/invalid. */
    internal fun footerFrameCount(file: File): Int? = CrawFormat.closedFrameCount(file)

    fun payloadBound(width: Int, height: Int): Int = CrawFormat.payloadBound(width, height)

    /**
     * Encodes [frames] (timestamp order) into [output] as a BURST container.
     * Pixels come from `frame.view()` (the staged copy when present, else
     * the live Image), so the same writer serves burst-only dumps and the
     * archive-alongside-a-photo export from merge inputs. With
     * [releaseImages] (the burst-only paths) image ownership transfers:
     * every frame image is released exactly once, on success or failure.
     * Without it the caller keeps ownership (the merge job reads/releases
     * the frames itself) and this only reads them. Timestamps must be
     * unique (the ZSL ring dedups); a regression aborts the dump rather
     * than writing an unreadable file.
     */
    fun writeZslRingToCraw(
        frames: List<BufferedRawFrame>,
        characteristics: CameraCharacteristics,
        realtimeTimestamps: Boolean,
        output: File,
        deviceOrientationDegrees: Int = 0,
        boundPhysicalId: String? = null,
        releaseImages: Boolean = true,
        /**
         * The frames in the order the merge used them, reference first
         * (PhotonCamera `photon_merge_index`). Frames are still stored in
         * timestamp order; each records its merge index (-1 = not merged) so
         * an offline replay restores the live merge. Null: plain ring dump.
         */
        mergeOrder: List<BufferedRawFrame>? = null,
        captureTimeMillis: Long = System.currentTimeMillis()
    ): BurstDumpStats {
        require(frames.isNotEmpty()) { "Empty ZSL ring" }
        val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        val bitDepth = CrawWriter.bitDepthFor(LapisRootSession.storageWhite(characteristics))
        require(cfa != null && cfa in 0..3) { "CRAW requires a Bayer sensor" }
        val ordered = frames.sortedBy { it.timestampNanos }
        val originNs = ordered.first().timestampNanos
        val width = ordered.first().view().width
        val height = ordered.first().view().height
        require(width % 2 == 0 && height % 4 == 0) {
            "Encoder requires even width and height % 4 == 0, got ${width}x$height"
        }
        // Verified Lapis maps cover the current readout. Standard Camera2
        // maps cover the active array, so require a matching full-frame extent.
        val verifiedReadout = LapisRootSession.spec(characteristics)?.takeIf {
            it.metadataVerified && it.width == width && it.height == height
        }
        val shadingArea = if (verifiedReadout != null) IntRectSnapshot(0, 0, width, height)
        else characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            ?.let { IntRectSnapshot(it.left, it.top, it.right, it.bottom) }
            ?.takeIf { it.width == width && it.height == height }
        val orientation =
            characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val exifOrientation = CaptureOrientation.exif(orientation, deviceOrientationDegrees,
            characteristics.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT)
        val baseJson = "{\"UniqueCameraModel\":\"${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}\"," +
            "\"width\":$width,\"height\":$height," +
            "\"crop\":\"FULL\",\"sensorOrientation\":$orientation,\"exifOrientation\":$exifOrientation,\"deviceOrientationDegrees\":$deviceOrientationDegrees,\"encoder\":\"RawLens-Burst\"}"
        val mergeIndex = mergeOrder?.let { order ->
            ordered.associateWith { frame -> order.indexOfFirst { it === frame } }
        }
        val anchor = mergeOrder?.firstOrNull() ?: ordered.first()
        val containerJson = PhotonBurstFields.container(CrawMetadata.container(
            baseJson, characteristics, realtimeTimestamps,
            audioRate = 0, audioChannels = 0, motion = false,
            orientation = orientation, recordingType = RECORDING_TYPE_BURST,
            storedWidth = width, storedHeight = height, cameraId = boundPhysicalId
        ), frameCount = ordered.size, captureMillis = captureTimeMillis, anchor = PhotonBurstFields.exposure(anchor)).let { json ->
            runCatching {
                PhotonBurstFields.photonSensor(json, characteristics, anchor, width, height, cfa,
                    LapisRootSession.storageWhite(characteristics) ?: 1023,
                    when (exifOrientation) { 6 -> 90; 3 -> 180; 8 -> 270; else -> 0 }, boundPhysicalId)
            }.getOrElse { Log.w(TAG, "PhotonCamera sensor block skipped", it); json }
        }
        val startedMs = System.currentTimeMillis()
        val handle = CrawWriter.open(output.absolutePath, containerJson)
        var lastRel = Long.MIN_VALUE
        var written = 0
        // The LSHD chunk (CRAW SPEC 4) the next frames refer to.
        var lastShading: CrawLensShading.Grid? = null
        var lastShadingId = 0
        try {
            val dst = ByteBuffer.allocateDirect(payloadBound(width, height))
                .order(ByteOrder.nativeOrder())
            for (frame in ordered) {
                try {
                    val view = frame.view()
                    require(view.width == width && view.height == height) {
                        "Mixed burst geometry ${view.width}x${view.height} != ${width}x$height"
                    }
                    require(view.pixelStride == 2 && view.buffer != null) {
                        "Packed RAW10 ZSL plane unsupported for BURST dump"
                    }
                    val absTs: Long = frame.result.get(CaptureResult.SENSOR_TIMESTAMP)
                        ?: frame.timestampNanos
                    val relTs = maxOf(0L, absTs - originNs)
                    require(relTs > lastRel) { "Non-increasing burst timestamp" }
                    val shading = shadingArea?.let { frameShading(frame, boundPhysicalId, cfa, it) }
                    if (shading != null && !CrawLensShading.sameMap(shading, lastShading)) {
                        CrawWriter.writeShading(handle, relTs, lastShadingId + 1, shading)
                        lastShadingId++
                        lastShading = shading
                    }
                    val shadingJson = if (shading != null) ",\"lshd_ref\":$lastShadingId" else ""
                    val baseJson = "{\"width\":$width,\"height\":$height," +
                        "\"codec\":\"${CrawWriter.codecName(CrawWriter.CODEC_DENSE)}\",\"timestamp\":$absTs,\"crop\":\"FULL\"$shadingJson}"
                    val frameJson = PhotonBurstFields.frame(CrawMetadata.frame(baseJson, frame.result, originNs),
                        frame, originNs, mergeIndex?.get(frame))
                    dst.clear()
                    val src = requireNotNull(view.buffer)
                    val bytes = CrawWriter.encodeFrame(
                        src, src.remaining(), width, height, view.rowStride,
                        0, height, dst, false, cfa, bitDepth, CrawWriter.CODEC_DENSE
                    )
                    dst.flip()
                    if (written == 0) CrawWriter.previewPictures(
                        src, src.remaining(), width, view.rowStride, 0, height, cfa, characteristics, frameJson,
                        when (exifOrientation) { 6 -> 90; 3 -> 180; 8 -> 270; else -> 0 }
                    )?.let { CrawWriter.writeThumbnails(handle, relTs, it) }
                    CrawWriter.writeFrame(handle, dst, bytes, relTs, frameJson)
                    lastRel = relTs
                    written++
                } finally {
                    if (releaseImages) RawImageOwnership.release(frame.image)
                }
            }
        } catch (failure: Exception) {
            try { CrawWriter.close(handle) } catch (_: Exception) { }
            throw failure
        }
        CrawWriter.close(handle)
        return BurstDumpStats(
            framesWritten = written,
            fileBytes = output.length(),
            width = width,
            height = height,
            durationMs = System.currentTimeMillis() - startedMs
        )
    }

    private fun frameShading(
        frame: BufferedRawFrame,
        boundPhysicalId: String?,
        cfa: Int,
        area: IntRectSnapshot
    ): CrawLensShading.Grid? {
        val result = frame.result
        if (frame.metadataApproximate || result.get(CaptureResult.SENSOR_TIMESTAMP) != frame.timestampNanos) {
            return null
        }
        val physicalId = RawFrameMetadataFactory.previewPhysicalId(result, boundPhysicalId)
        val key = CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP
        val map = physicalCaptureResult(result, physicalId)?.get(key) ?: result.get(key) ?: return null
        if (map.rowCount !in 1..CrawLensShading.MAX_EXTENT || map.columnCount !in 1..CrawLensShading.MAX_EXTENT) {
            return null
        }
        val factors = FloatArray(map.gainFactorCount)
        map.copyGainFactors(factors, 0)
                LensShadingStrength.apply(factors)
        val snapshot = LensShadingSnapshot(map.rowCount, map.columnCount, ImmutableFloatValues(factors))
        return CrawLensShading.resample(snapshot, cfa, area, area.width, area.height, 0, area.height)
    }

    /**
     * Publishes one closed burst take to `Download/RawLens/Bursts` via
     * MediaStore Downloads with an octet-stream MIME, mirroring
     * [RawVideoSaver.save]: MediaStore.Video rejects the custom
     * `video/x-craw` MIME ("Unsupported MIME type video/x-craw" on Xiaomi,
     * logcat 2026-12-13), and DCIM is unreachable without the folder grant
     * (see [publishViaTree], the PhotonCamera-style primary route). Stage
     * source is deleted on success and always retained on failure.
     */
    fun publishToBursts(resolver: ContentResolver, source: File): RawVideoSaver.Saved {
        val expected = source.length()
        require(source.isFile && expected > 0) { "Missing or empty burst take" }
        require(isBurstFile(source)) { "Not a burst take: ${source.name}" }
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, source.name)
            put(MediaStore.Downloads.MIME_TYPE, MIME_TYPE)
            put(MediaStore.Downloads.RELATIVE_PATH, "Download/RawLens/Bursts")
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("Could not create burst take in Download/RawLens/Bursts")
        try {
            val descriptor = resolver.openFileDescriptor(uri, "w")
                ?: throw IOException("Could not open burst destination")
            ParcelFileDescriptor.AutoCloseOutputStream(descriptor).use { output ->
                FileInputStream(source).use { input ->
                    // Kernel-assisted copy (userspace pumping is too slow here).
                    val copied = FileUtils.copy(input.fd, output.fd)
                    if (copied != expected || source.length() != expected) {
                        throw IOException("Incomplete burst copy ($copied/$expected)")
                    }
                }
                output.fd.sync()
                // Some document providers cannot report a size (statSize == -1).
                val destinationSize = descriptor.statSize
                if (destinationSize >= 0 && destinationSize != expected) {
                    throw IOException("Burst size mismatch")
                }
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) {
                throw IOException("Could not publish burst take")
            }
        } catch (failure: Exception) {
            try { resolver.delete(uri, null, null) } catch (_: Exception) {
            }
            throw failure
        }
        return RawVideoSaver.Saved(uri, source.delete())
    }

    /**
     * Publishes one closed burst take through the granted photo-folder
     * tree, PhotonCamera dev-branch style (`BurstArchiveStore.publish`):
     * the copy lands as an octet-stream `.burst-<uuid>.pending` document
     * and is renamed to its final `_BURST.craw` name only after the copy
     * is synced and size-checked, so interrupted exports never show up
     * as takes. Lands under `RawLens/Bursts/` next to the DNGs. Name
     * collisions get a `_<n>` infix before `_BURST` so the result still
     * passes [isBurstFile].
     */
    fun publishViaTree(context: Context, treeUri: Uri, source: File): RawVideoSaver.Saved {
        val expected = source.length()
        require(source.isFile && expected > 0) { "Missing or empty burst take" }
        require(isBurstFile(source)) { "Not a burst take: ${source.name}" }
        if (!SidecarTreeAccess.hasWriteAccess(context, treeUri)) {
            throw IOException("No write access to granted folder")
        }
        val resolver = context.contentResolver
        val treePath = try {
            DocumentsContract.getTreeDocumentId(treeUri)
        } catch (failure: Exception) {
            throw IOException("Unreadable burst folder grant", failure)
        }
        val suffix = treePath.substringAfter(':', "")
        var dirId = treePath
        if (suffix == "DCIM" || suffix == "DCIM/" || suffix.endsWith("/DCIM") ||
            suffix.endsWith("/DCIM/")
        ) {
            dirId = findOrCreateDir(resolver, treeUri, dirId, "RawLens")
        }
        // Mirror saveViaTree: DCIM -> RawLens/, else the grant root; bursts
        // then land in a Bursts/ subfolder unless the grant already is one.
        if (!suffix.trimEnd('/').endsWith("Bursts")) {
            dirId = findOrCreateDir(resolver, treeUri, dirId, "Bursts")
        }
        val fileUri = try {
            DocumentsContract.createDocument(
                resolver, DocumentsContract.buildDocumentUriUsingTree(treeUri, dirId),
                MIME_TYPE, ".burst-${UUID.randomUUID()}.pending"
            ) ?: throw IOException("Could not create burst take in granted folder")
        } catch (failure: IOException) {
            throw failure
        } catch (failure: Exception) {
            throw IOException("Could not create burst take in granted folder", failure)
        }
        try {
            val descriptor = resolver.openFileDescriptor(fileUri, "w")
                ?: throw IOException("Could not open granted-folder destination")
            ParcelFileDescriptor.AutoCloseOutputStream(descriptor).use { output ->
                FileInputStream(source).use { input ->
                    // Kernel-assisted copy like [publishToBursts].
                    val copied = FileUtils.copy(input.fd, output.fd)
                    if (copied != expected || source.length() != expected) {
                        throw IOException("Incomplete burst copy ($copied/$expected)")
                    }
                }
                output.fd.sync()
                // Some document providers cannot report a size (statSize == -1).
                val destinationSize = descriptor.statSize
                if (destinationSize >= 0 && destinationSize != expected) {
                    throw IOException("Burst size mismatch")
                }
            }
            // Publish only now that the copy is durable: rename the pending
            // document to its final name (collisions keep the _BURST ending).
            var name = source.name
            var suffix = 1
            val stem = source.nameWithoutExtension.removeSuffix("_BURST")
            while (findChildId(resolver, treeUri, dirId, name) != null) {
                name = "${stem}_${suffix}_BURST.craw"
                suffix++
            }
            val published = DocumentsContract.renameDocument(resolver, fileUri, name)
                ?: throw IOException("Could not publish burst take in granted folder")
            return RawVideoSaver.Saved(published, source.delete())
        } catch (failure: Exception) {
            try { DocumentsContract.deleteDocument(resolver, fileUri) } catch (_: Exception) {
            }
            if (failure is IOException) throw failure
            throw IOException("Granted-folder burst copy failed", failure)
        }
    }

    /**
     * Publishes one closed burst take wherever it can land, in order:
     * the granted photo folder via SAF ([publishViaTree], landing in
     * `DCIM/RawLens/Bursts` next to the DNGs like PhotonCamera), then
     * MediaStore Downloads ([publishToBursts]) when no grant exists or
     * the tree refuses. The staged source is deleted only after a
     * verified copy; when both routes fail the caller keeps the staged
     * original, which the Merges screen still lists.
     */
    fun publishAnywhere(context: Context, source: File): RawVideoSaver.Saved {
        val tree = SidecarTreeAccess.savedTreeUri(context)
        if (tree != null) {
            try {
                val saved = publishViaTree(context, tree, source)
                Log.i(TAG, "burst exported via tree uri=${saved.uri} sourceRemoved=${saved.sourceRemoved}")
                return saved
            } catch (failure: Exception) {
                Log.w(TAG, "burst tree export failed, trying Downloads", failure)
            }
        }
        try {
            val saved = publishToBursts(context.contentResolver, source)
            Log.i(TAG, "burst exported uri=${saved.uri} sourceRemoved=${saved.sourceRemoved}")
            return saved
        } catch (failure: Exception) {
            Log.w(
                TAG,
                "burst export failed; original retained at ${source.absolutePath} " +
                    "(grant photo folder under Settings for SAF fallback)",
                failure
            )
            throw failure
        }
    }

    private fun findOrCreateDir(
        resolver: ContentResolver,
        treeUri: Uri,
        parentId: String,
        name: String,
    ): String {
        findChildId(resolver, treeUri, parentId, name)?.let { return it }
        val created = DocumentsContract.createDocument(
            resolver, DocumentsContract.buildDocumentUriUsingTree(treeUri, parentId),
            DocumentsContract.Document.MIME_TYPE_DIR, name
        ) ?: throw IOException("Could not create burst dir $name")
        return DocumentsContract.getDocumentId(created)
    }

    private fun findChildId(
        resolver: ContentResolver,
        treeUri: Uri,
        parentId: String,
        displayName: String,
    ): String? {
        resolver.query(
            DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentId),
            arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME
            ),
            null, null, null
        )?.use { cursor ->
            val idCol = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
            val nameCol = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
            if (idCol < 0 || nameCol < 0) return null
            while (cursor.moveToNext()) {
                if (cursor.getString(nameCol) == displayName) return cursor.getString(idCol)
            }
        }
        return null
    }
}
