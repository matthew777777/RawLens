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
import com.rawlens.srpipeline.SrpBridge
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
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
        captureTimeMillis: Long = System.currentTimeMillis(),
        /** Gyro + accelerometer over the burst, frozen at the shot; null = not recorded. */
        motion: BurstMotionLog.Snapshot? = null,
        /** The phone's saved bad-pixel map; ignored when its size is not the stored frame's. */
        hotPixels: HotPixelMap.Entry? = null,
        /** Exposure mode, EV dial and focus point of the press, for the offline merge. */
        press: PressDevelop? = null
    ): BurstDumpStats {
        val released = BooleanArray(frames.size)
        try {
            return write(frames, characteristics, realtimeTimestamps, output, deviceOrientationDegrees, boundPhysicalId,
                mergeOrder, captureTimeMillis, motion?.takeIf { realtimeTimestamps }, hotPixels, press) { frame ->
                if (releaseImages) {
                    released[frames.indexOfFirst { it === frame }] = true
                    RawImageOwnership.release(frame.image)
                }
            }
        } finally {
            // A failure part-way must not keep the remaining camera buffers.
            if (releaseImages) frames.forEachIndexed { i, frame -> if (!released[i]) RawImageOwnership.release(frame.image) }
        }
    }

    private class Encoded(val payload: ByteBuffer, val bytes: Int, val preview: Array<ByteArray>?)

    /** Frame encoders at work at once; each holds one payload buffer, so few on small phones. */
    private fun encoders(frames: Int): Int =
        (Runtime.getRuntime().availableProcessors() / 2).coerceIn(1, 4).coerceAtMost(frames)

    private fun write(
        frames: List<BufferedRawFrame>, characteristics: CameraCharacteristics, realtimeTimestamps: Boolean, output: File,
        deviceOrientationDegrees: Int, boundPhysicalId: String?, mergeOrder: List<BufferedRawFrame>?,
        captureTimeMillis: Long, motion: BurstMotionLog.Snapshot?, hotPixels: HotPixelMap.Entry?,
        press: PressDevelop?, onEncoded: (BufferedRawFrame) -> Unit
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
        // A binned frame ([PhotoBinning]) covers the whole array at half size: same map, no crop.
        val binned = ordered.first().view().binned
        fun stored(full: Int) = if (binned) (full and 3.inv()) / 2 else full
        val shadingArea = if (verifiedReadout != null) IntRectSnapshot(0, 0, width, height)
        else characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            ?.let { IntRectSnapshot(it.left, it.top, it.right, it.bottom) }
            ?.takeIf { stored(it.width) == width && stored(it.height) == height }
        val orientation =
            characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val exifOrientation = CaptureOrientation.exif(orientation, deviceOrientationDegrees,
            characteristics.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT)
        val baseJson = "{\"UniqueCameraModel\":\"${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}\"," +
            "\"width\":$width,\"height\":$height," +
            "\"crop\":\"FULL\",\"sensorOrientation\":$orientation,\"exifOrientation\":$exifOrientation,\"deviceOrientationDegrees\":$deviceOrientationDegrees,\"encoder\":\"RawLens-Burst\"" +
            (press?.let { ",\"${PressDevelop.KEY}\":${it.toJson()}" } ?: "") + "}"
        val mergeIndex = mergeOrder?.let { order ->
            ordered.associateWith { frame -> order.indexOfFirst { it === frame } }
        }
        val anchor = mergeOrder?.firstOrNull() ?: ordered.first()
        val containerJson = PhotonBurstFields.container(CrawMetadata.container(
            baseJson, characteristics, realtimeTimestamps,
            audioRate = 0, audioChannels = 0, motion = motion != null,
            orientation = orientation, recordingType = RECORDING_TYPE_BURST,
            storedWidth = width, storedHeight = height, cameraId = boundPhysicalId,
            colorTransform = anchor.result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.toImmutableDoubles()?.toDoubleArray()
        ), frameCount = ordered.size, captureMillis = captureTimeMillis, anchor = PhotonBurstFields.exposure(anchor)).let { json ->
            runCatching {
                PhotonBurstFields.photonSensor(json, characteristics, anchor, width, height, cfa,
                    LapisRootSession.storageWhite(characteristics) ?: 1023,
                    when (exifOrientation) { 6 -> 90; 3 -> 180; 8 -> 270; else -> 0 }, boundPhysicalId)
            }.getOrElse { Log.w(TAG, "PhotonCamera sensor block skipped", it); json }
        }.let { json ->
            val list = hotPixels?.takeIf { !binned && it.width == width && it.height == height }
                ?.let { CrawMetadata.hotPixels(it.indices, width, 0, height) }
            PhotonBurstFields.sensorHotPixels(json, list)
        }
        val layers = PhotonBurstFields.layers(ordered.map { frame ->
            val e = PhotonBurstFields.exposure(frame)
            e.getLong("exposure_ns").toDouble() * e.getInt("iso")
        })
        val pixelArray = characteristics.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val halPixelsMatch = !binned && pixelArray?.width == width && pixelArray.height == height
        val startedMs = System.currentTimeMillis()
        val handle = CrawWriter.open(output.absolutePath, containerJson)
        var lastRel = Long.MIN_VALUE
        var written = 0
        // The LSHD chunk (CRAW SPEC 4) the next frames refer to.
        var lastShading: CrawLensShading.Grid? = null
        var lastShadingId = 0
        val rotation = when (exifOrientation) { 6 -> 90; 3 -> 180; 8 -> 270; else -> 0 }
        // Frames encode side by side (PhotonCamera splits each frame into tiles instead) and are
        // written in time order here; one payload buffer per encoder bounds the memory.
        val workers = encoders(ordered.size)
        SrpBridge.loadLibrary()
        val pool = Executors.newFixedThreadPool(workers) { r -> Thread(r, "RawLensBurstCraw").apply { isDaemon = true } }
        val payloads = ArrayList<ByteBuffer>()   // native memory, so a short Java heap cannot stop the save
        val free = ArrayDeque<ByteBuffer>()
        val running = ArrayDeque<Future<Encoded>>()
        var submitted = 0
        try {
            repeat(workers) { SrpBridge.nativeAllocDirect(payloadBound(width, height).toLong())?.let { payloads += it } }
            check(payloads.isNotEmpty()) { "No memory to encode the burst" }
            free += payloads
            for ((index, frame) in ordered.withIndex()) {
                while (submitted < ordered.size && free.isNotEmpty()) {
                    val next = ordered[submitted]
                    val first = submitted++ == 0
                    val dst = free.removeFirst()
                    running += pool.submit(Callable {
                        encode(next, width, height, cfa, bitDepth, dst) { src, stride ->
                            // A burst without a preview is still good; never lose the frames to one.
                            if (!first) null else runCatching {
                                val base = frameBase(width, height, sensorNanos(next))
                                CrawWriter.previewPictures(src, src.remaining(), width, stride, 0, height, cfa,
                                    characteristics, CrawMetadata.frame(base, next.result, originNs, characteristics), rotation)
                            }.onFailure { Log.w(TAG, "burst preview skipped", it) }.getOrNull()
                        }
                    })
                }
                val encoded = try { running.removeFirst().get() } catch (failure: ExecutionException) {
                    throw IllegalStateException("BURST frame encode failed", failure.cause ?: failure)
                }
                val absTs = sensorNanos(frame)
                val relTs = maxOf(0L, absTs - originNs)
                require(relTs > lastRel) { "Non-increasing burst timestamp" }
                val shading = shadingArea?.let { frameShading(frame, boundPhysicalId, cfa, it) }
                if (shading != null && !CrawLensShading.sameMap(shading, lastShading)) {
                    CrawWriter.writeShading(handle, relTs, lastShadingId + 1, shading)
                    lastShadingId++
                    lastShading = shading
                }
                val shadingJson = if (shading != null) ",\"lshd_ref\":$lastShadingId" else ""
                val base = frameBase(width, height, absTs, shadingJson)
                val halPixels = if (halPixelsMatch) frame.result.get(CaptureResult.STATISTICS_HOT_PIXEL_MAP)
                    ?.filter { it.x in 0 until width && it.y in 0 until height }
                    ?.map { it.y * width + it.x }?.distinct()?.sorted()?.toIntArray() else null
                val frameJson = CrawMetadata.withMember(
                    PhotonBurstFields.frame(CrawMetadata.frame(base, frame.result, originNs, characteristics),
                        frame, originNs, mergeIndex?.get(frame), layers[index]),
                    "hot_pixels", halPixels?.let { CrawMetadata.hotPixels(it, width, 0, height) })
                encoded.preview?.let { CrawWriter.writeThumbnails(handle, relTs, it) }
                CrawWriter.writeFrame(handle, encoded.payload, encoded.bytes, relTs, frameJson)
                free += encoded.payload
                onEncoded(frame)
                lastRel = relTs
                written++
            }
            motion?.let { writeMotion(handle, it, originNs) }
        } catch (failure: Exception) {
            // The encoders still read camera or staged memory: wait before the caller frees it.
            stopEncoders(pool)
            try { CrawWriter.close(handle) } catch (_: Exception) { }
            throw failure
        } finally {
            stopEncoders(pool)
            payloads.forEach(SrpBridge::nativeFreeDirect)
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

    private fun sensorNanos(frame: BufferedRawFrame): Long =
        frame.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: frame.timestampNanos

    /** What [CrawMetadata.frame] needs to know of a stored frame; [extra] = more members, comma first. */
    internal fun frameBase(width: Int, height: Int, timestampNanos: Long, extra: String = ""): String =
        "{\"width\":$width,\"height\":$height," +
            "\"codec\":\"${CrawWriter.codecName(CrawWriter.CODEC_DENSE)}\",\"timestamp\":$timestampNanos,\"crop\":\"FULL\"$extra}"

    private fun stopEncoders(pool: ExecutorService) {
        pool.shutdownNow()
        var interrupted = false
        while (true) try {
            if (pool.awaitTermination(1, TimeUnit.SECONDS)) break
        } catch (_: InterruptedException) { interrupted = true }
        if (interrupted) Thread.currentThread().interrupt()
    }

    /** One frame into [dst]; a packed RAW10/12/14 plane is unpacked first (no sample changes). */
    private fun encode(
        frame: BufferedRawFrame, width: Int, height: Int, cfa: Int, bitDepth: Int, dst: ByteBuffer,
        preview: (ByteBuffer, Int) -> Array<ByteArray>?
    ): Encoded {
        val view = frame.view()
        require(view.width == width && view.height == height) {
            "Mixed burst geometry ${view.width}x${view.height} != ${width}x$height"
        }
        val packed = PackedRawFormat.ofInt(view.format)
        require(view.buffer != null && (packed != null || view.pixelStride == 2)) { "Unsupported RAW plane for BURST dump" }
        val unpacked = packed?.let(view::unpackPackedForMerge)
        try {
            val src = (unpacked ?: view.buffer).duplicate()
            val stride = if (unpacked != null) width * 2 else view.rowStride
            dst.clear()
            val bytes = CrawWriter.encodeFrame(
                src, src.remaining(), width, height, stride, 0, height, dst, false, cfa, bitDepth, CrawWriter.CODEC_DENSE)
            dst.flip()
            return Encoded(dst, bytes, preview(src, stride))
        } finally {
            unpacked?.let(SrpBridge::nativeFreeDirect)
        }
    }

    /** IMU_ chunks on the frames' clock; samples before the first frame are left out. */
    private fun writeMotion(handle: Long, motion: BurstMotionLog.Snapshot, originNs: Long) {
        for ((track, gyro) in listOf(motion.gyro to true, motion.accel to false)) {
            val rebased = rebase(track, originNs)
            if (rebased.count == 0) continue
            try {
                if (gyro) CrawWriter.writeGyro(handle, rebased.timestampsNs, rebased.axes, rebased.count)
                else CrawWriter.writeAccel(handle, rebased.timestampsNs, rebased.axes, rebased.count)
            } catch (failure: Exception) {
                Log.w(TAG, "burst motion not written", failure)   // the frames are still good
            }
        }
    }

    internal fun rebase(track: BurstMotionLog.Track, originNs: Long): BurstMotionLog.Track {
        val first = track.timestampsNs.indexOfFirst { it >= originNs }.takeIf { it >= 0 } ?: track.count
        return BurstMotionLog.Track(LongArray(track.count - first) { track.timestampsNs[first + it] - originNs },
            track.axes.copyOfRange(first * 3, track.count * 3))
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
