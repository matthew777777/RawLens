// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer

/**
 * Writer for Cinematic RAW Studio (.CRAW) takes: lossless RAW video and
 * burst containers (encoder: third_party/craw, Apache-2.0; JNI:
 * cpp/craw_writer_jni.cpp, library `rawLensCraw`).
 *
 * Threading: the handle is confined to the recorder's single committer
 * thread (all [writeFrame]/[writeAudio]/[writeGyro]/[writeAccel]/[close]
 * calls); [encodeFrame] runs on any number of worker threads.
 */
internal object CrawWriter {
    /** True when the native encoder loaded (false on host JVM tests). */
    val available: Boolean by lazy {
        try {
            System.loadLibrary("rawLensCraw")
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun open(path: String, containerMetadataJson: String): Long {
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val handle = try {
            containerOpen(path, containerMetadataJson)
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("CRAW writer missing", e)
        }
        if (handle == 0L) throw IllegalStateException("ContainerWriter failed to open $path")
        return handle
    }

    /** Native writer duplicates this descriptor; caller retains ownership. */
    fun openFd(fd: Int, containerMetadataJson: String): Long {
        check(available) { "CRAW writer unavailable" }
        return containerOpenFd(fd, containerMetadataJson).also {
            check(it != 0L) { "Could not open recording destination" }
        }
    }

    /**
     * Encode one RAW16 frame into [destination] (position advanced by the
     * payload size). Worker-thread safe. Returns the payload byte count;
     * negative native codes become exceptions (-3 = destination too small).
     * With [bin], the frame is binned to half resolution (lossy by nature):
     * [binRgb] true demosaics once into a half-res RGB cell frame (SPEC 3.8,
     * best quality, no re-demosaic fringes); false remosaics that RGB to a
     * half-res Bayer mosaic (cheap: a quarter of the samples). [cfa] is the
     * Camera2 color-filter arrangement (0..3).
     * [bitDepth] comes from SENSOR_INFO_WHITE_LEVEL ([bitDepthFor]); a sample
     * above it falls back to 16-bit coding, so encoding stays lossless.
     * [noise] is for [CODEC_LIVE_VL] only; without it that codec is lossless too.
     */
    fun encodeFrame(
        source: ByteBuffer, size: Int, width: Int, height: Int, stride: Int,
        cropTop: Int, cropHeight: Int, destination: ByteBuffer,
        bin: Boolean, cfa: Int, bitDepth: Int = 16, codec: Int = CODEC_LIVE,
        binRgb: Boolean = true, noise: CrawNoiseTracker.Frame? = null
    ): Int {
        checkFrameGeometry(width, height, cropTop, cropHeight, bin, cfa)
        require(source.isDirect && destination.isDirect) {
            "CrawWriter needs direct buffers"
        }
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val dstOffset = destination.position()
        val written = try {
            containerEncodeFrame(
                source, source.position(), size, width, height, stride,
                cropTop, cropHeight, bin, binRgb, cfa, bitDepth.coerceIn(1, 16), codec,
                destination, dstOffset, destination.remaining(), noise?.native
            )
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("CRAW encoder missing", e)
        } finally {
            noise?.finish()
        }
        if (written < 0) throw IllegalStateException("encodeFrame failed: code=$written")
        destination.position(dstOffset + written)
        return written
    }

    /**
     * Commit one encoded payload to the container. Committer-thread only:
     * [timestampNs] must be strictly increasing across calls on a handle
     * (the recorder's reorder buffer guarantees capture order).
     */
    fun writeFrame(
        handle: Long, payload: ByteBuffer, bytes: Int, timestampNs: Long, frameJson: String
    ) {
        require(bytes > 0) { "Empty payload" }
        require(payload.isDirect) { "CrawWriter needs a direct buffer" }
        require(payload.remaining() >= bytes) {
            "Payload holds ${payload.remaining()}, needs $bytes"
        }
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val written = try {
            containerWriteFrame(
                handle, payload, payload.position(), bytes, timestampNs, frameJson
            )
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("CRAW writer missing", e)
        }
        if (written < 0) throw IllegalStateException("writeFrame failed: code=$written")
    }

    /** Menu value for CRAW Auto ([CrawAuto]); never a codec in a file. */
    const val CODEC_AUTO = 0
    /** CRAW Balanced (legacy CRAW-Fast): deprecated; numeric ID stays 1. */
    const val CODEC_FAST = 1
    /** CRAW Live (legacy Live v2): current recording mode, numeric ID 3. */
    const val CODEC_LIVE = 3
    /** What a new install records with, and what a retired codec in the settings becomes. */
    const val DEFAULT_CODEC = CODEC_AUTO
    /** CRAW Live v1 — Legacy: deprecated, numeric ID 2. */
    const val CODEC_LIVE_V1 = 2
    /** CRAW Dense: the smallest lossless files. */
    const val CODEC_DENSE = 5
    /** CRAW Live VL: visually lossless; rounding follows the noise model of [CrawNoiseTracker]. */
    const val CODEC_LIVE_VL = 6

    /** RAW Lite (experimental, [RawLiteEncoder]): frames made by the phone's video chip. No CRAW codec, so never in [recordingCodecs]. */
    const val CODEC_RAW_LITE = 100

    /**
     * Codec IDs offered for recording, fastest first: the library's list
     * (craw::kCodecs), so tools/video/sync_craw.sh updates the menu.
     */
    val recordingCodecs: List<Int> by lazy { if (available) codecIds().toList() else listOf(CODEC_LIVE) }

    /** [recordingCodecs] plus CRAW Auto, and RAW Lite where the phone can make it. */
    val menuCodecs: List<Int> by lazy {
        listOf(CODEC_AUTO) + recordingCodecs +
            if (available && android.os.Build.VERSION.SDK_INT >= 33 && RawLiteEncoder.hardware != null) listOf(CODEC_RAW_LITE) else emptyList()
    }

    /** A stored menu value that is still offered, else CRAW Auto. */
    fun normalizeCodec(stored: Int): Int = if (stored in menuCodecs) stored else DEFAULT_CODEC

    /** Legacy serialization names, retained for recorded frame metadata. */
    fun codecName(codec: Int): String = when (codec) {
        CODEC_FAST -> "CRAW-Fast"
        CODEC_LIVE_V1 -> "CRAW-Live v1"
        CODEC_LIVE -> "CRAW-Live v2"
        else -> codecDisplayName(codec)
    }

    /** User-facing labels only; do not serialize these in place of [codecName]. */
    fun codecDisplayName(codec: Int): String = if (codec == CODEC_RAW_LITE) "RAW Lite — Experimental" else if (available) codecLabel(codec) else "CRAW codec $codec"

    /** Bits needed for samples up to [whiteLevel] (Camera2 SENSOR_INFO_WHITE_LEVEL). */
    fun bitDepthFor(whiteLevel: Int?): Int =
        if (whiteLevel == null || whiteLevel <= 0) 16 else (32 - Integer.numberOfLeadingZeros(whiteLevel)).coerceIn(1, 16)

    private fun checkFrameGeometry(
        width: Int, height: Int, cropTop: Int, cropHeight: Int, bin: Boolean, cfa: Int
    ) {
        require(width > 0 && height > 0 && width % 2 == 0) { "Bad extent ${width}x$height" }
        require(height % 4 == 0) { "Encoder requires height % 4 == 0, got $height" }
        require(cropTop >= 0 && cropTop % 2 == 0) { "cropTop must be even, got $cropTop" }
        require(cropHeight > 0 && cropTop + cropHeight <= height) {
            "Bad crop top=$cropTop height=$cropHeight for h=$height"
        }
        require(cfa in 0..3) { "Bad CFA arrangement $cfa" }
        if (bin) {
            require(width % 4 == 0) { "Binning requires width % 4 == 0, got $width" }
            require(cropHeight % 8 == 0) {
                "Binning requires cropHeight % 8 == 0, got $cropHeight"
            }
        }
    }

    fun close(handle: Long) {
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val code = try {
            containerClose(handle)
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("CRAW writer missing", e)
        }
        if (code != 0) throw IllegalStateException("containerClose failed: code=$code")
    }

    /**
     * Append one audio chunk with [channels] interleaved channels (1 or 2) at
     * [sampleRate]: little-endian float32 (AUDI format F32) when [float], else
     * int16 (S16). [samples] holds `frames * channels` samples; [timestampNs]
     * is the first frame's time on the video frame timeline (recording-
     * relative ns). Returns bytes written.
     */
    fun writeAudio(
        handle: Long, samples: ByteBuffer, frames: Int, channels: Int, timestampNs: Long,
        sampleRate: Int = AudioPcmRecorder.SAMPLE_RATE, float: Boolean = false
    ): Int {
        require(frames > 0) { "Empty audio chunk" }
        require(channels == 1 || channels == 2) { "Bad channel count $channels" }
        require(samples.isDirect) { "CrawWriter needs a direct buffer" }
        val need = frames * channels * (if (float) 4 else 2)
        require(samples.remaining() >= need) {
            "Audio buffer holds ${samples.remaining()}, needs $need"
        }
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val written = try {
            containerWriteAudio(
                handle, samples, samples.position(), frames, channels, sampleRate, float, timestampNs
            )
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("CRAW writer missing", e)
        }
        if (written < 0) throw IllegalStateException("writeAudio failed: code=$written")
        return written
    }

    /**
     * Append motion samples: [count] samples, [timestampsNs] length [count],
     * [axes] length `count * 3` (x/y/z triplets). The writer may buffer
     * and coalesce them (at most one chunk per sensor per committed frame
     * plus a trailing chunk at close). Gyro axes are rad/s in
     * the camera frame (map with [GyroCameraFrameMapper] before calling);
     * accel axes are m/s^2 including gravity, platform convention.
     * Timestamps are boot-time ns on the video frame timeline, ascending.
     * Returns samples written.
     */
    /**
     * Append a lens-shading / vignetting map as an LSHD chunk with [id]; frames
     * refer to it with `"lshd_ref": id`. [grid] gains are four per point in
     * colour order (R, Gr, Gb, B), as [CrawLensShading.Grid]. Committer thread only.
     */
    fun writeShading(handle: Long, timestampNs: Long, id: Int, grid: CrawLensShading.Grid) {
        require(grid.gains.size == grid.columns * grid.rows * 4) { "Lens-shading gain count mismatch" }
        require(grid.columns in 1..CrawLensShading.MAX_EXTENT && grid.rows in 1..CrawLensShading.MAX_EXTENT) {
            "Lens-shading grid extents out of range"
        }
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val code = containerWriteShading(handle, timestampNs, id, grid.columns, grid.rows, grid.gains)
        if (code < 0) throw IllegalStateException("writeShading failed: code=$code")
    }

    /**
     * Small upright sRGB pictures of one frame for galleries (~12 ms, so once per
     * take), or null when they cannot be made: a JPEG for any gallery and the same
     * RGB values as CRAW Dense for apps with a CRAW decoder. [frameJson] supplies the white
     * balance; [orientation] is clockwise degrees to upright. Worker-thread safe.
     */
    fun previewPictures(
        source: ByteBuffer, size: Int, width: Int, stride: Int, cropTop: Int, cropHeight: Int, cfa: Int,
        chars: android.hardware.camera2.CameraCharacteristics, frameJson: String, orientation: Int = 0
    ): Array<ByteArray>? = runCatching {
        val levels = DoubleArray(17)
        for (i in 0 until 4) levels[i] = LapisRootSession.storageBlack(chars, i).toDouble()
        levels[4] = (LapisRootSession.storageWhite(chars) ?: return null).toDouble()
        org.json.JSONObject(frameJson).optJSONArray("asShotNeutral")?.let { n ->
            if (n.length() == 3) for (i in 0 until 3) levels[5 + i] = n.getDouble(i)
        }
        daylightMatrix(chars)?.let { m -> for (i in 0 until 9) levels[8 + i] = m.getElement(i % 3, i / 3).toDouble() }
        val skip = cropTop * stride
        renderPreview(source, source.position() + skip, size - skip, width, cropHeight, stride, cfa, levels, orientation)
    }.onFailure { android.util.Log.w("CrawWriter", "preview skipped: ${it.message}") }.getOrNull()

    /** XYZ-to-sensor matrix of the illuminant that is not tungsten (A = 17, tungsten 3, studio 24). */
    private fun daylightMatrix(chars: android.hardware.camera2.CameraCharacteristics) =
        CameraColorRepair.transforms(chars, CameraColorRepair.recentTransform(chars)).let { color ->
            color.colorMatrix2?.takeIf { color.illuminant1 in listOf(3, 17, 24) } ?: color.colorMatrix1
        }

    /** Store [pictures] as the take's previews (THMB). Committer thread, before the first frame; failure is only logged. */
    fun writeThumbnails(handle: Long, timestampNs: Long, pictures: Array<ByteArray>) {
        for (picture in pictures) {
            val code = containerWriteThumbnail(handle, timestampNs, picture)
            if (code < 0) android.util.Log.w("CrawWriter", "preview not written: code=$code")
        }
    }

    fun writeGyro(handle: Long, timestampsNs: LongArray, axes: FloatArray, count: Int): Int =
        writeMotion(handle, timestampsNs, axes, count, gyro = true)

    fun writeAccel(handle: Long, timestampsNs: LongArray, axes: FloatArray, count: Int): Int =
        writeMotion(handle, timestampsNs, axes, count, gyro = false)

    private fun writeMotion(
        handle: Long, timestampsNs: LongArray, axes: FloatArray, count: Int, gyro: Boolean
    ): Int {
        require(count > 0) { "Empty motion chunk" }
        require(timestampsNs.size >= count) { "timestamps hold ${timestampsNs.size}, need $count" }
        require(axes.size >= count * 3) { "axes hold ${axes.size}, need ${count * 3}" }
        if (!available) throw IllegalStateException("CRAW writer unavailable")
        val written = try {
            if (gyro) containerWriteGyro(handle, timestampsNs, axes, count)
            else containerWriteAccel(handle, timestampsNs, axes, count)
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("CRAW writer missing", e)
        }
        if (written < 0) throw IllegalStateException("writeMotion failed: code=$written")
        return written
    }

    /** [bytes] of zeroed memory outside the Java heap, taken page by page as it is written; null when refused. */
    external fun payloadMap(bytes: Int): ByteBuffer?

    /** Frees a [payloadMap] buffer, which must not be used afterwards. */
    external fun payloadUnmap(buffer: ByteBuffer)

    /** Allocates disk space behind the end of a file without changing its size ([RecordingSpace]). */
    external fun reserveSpace(fd: Int, offset: Long, bytes: Long): Boolean

    /** Frees what [reserveSpace] allocated behind the end of the file. */
    external fun releaseSpace(fd: Int): Boolean

    private external fun codecIds(): IntArray

    private external fun codecLabel(codec: Int): String

    /** CRAW Auto: {id, MP/s, ...} for [workers] threads; blocks for about 0.75 s. */
    external fun measureSpeeds(workers: Int): DoubleArray

    /** CRAW Auto: whether this phone should always record CRAW Live. [soc] = Build.SOC_MODEL. */
    external fun lowEndPhone(soc: String): Boolean

    /** The codec with the smallest files that [speeds] can encode in time. */
    external fun chooseCodec(speeds: DoubleArray, width: Int, height: Int, fps: Double): Int

    external fun containerOpenFd(fd: Int, metadataJson: String): Long

    external fun containerOpen(path: String, metadataJson: String): Long

    external fun containerEncodeFrame(
        src: ByteBuffer, srcOffset: Int, size: Int,
        w: Int, h: Int, stride: Int, cropTop: Int, cropHeight: Int,
        bin: Boolean, binRgb: Boolean, cfa: Int, bitDepth: Int, codec: Int,
        dst: ByteBuffer, dstOffset: Int, dstCapacity: Int, noise: DoubleArray?
    ): Int

    external fun containerWriteFrame(
        handle: Long, payload: ByteBuffer, payloadOffset: Int, payloadBytes: Int,
        timestampNs: Long, frameJson: String
    ): Int

    external fun containerWriteAudio(
        handle: Long, samples: ByteBuffer, offset: Int, frames: Int, channels: Int,
        sampleRate: Int, float: Boolean, timestampNs: Long
    ): Int

    external fun containerWriteGyro(
        handle: Long, timestampsNs: LongArray, axes: FloatArray, count: Int
    ): Int

    external fun containerWriteAccel(
        handle: Long, timestampsNs: LongArray, axes: FloatArray, count: Int
    ): Int

    external fun containerWriteShading(
        handle: Long, timestampNs: Long, id: Int, columns: Int, rows: Int, gains: FloatArray
    ): Int

    private external fun renderPreview(
        src: ByteBuffer, srcOffset: Int, size: Int, w: Int, h: Int, stride: Int, cfa: Int,
        levels: DoubleArray, orientation: Int
    ): Array<ByteArray>?

    private external fun containerWriteThumbnail(handle: Long, timestampNs: Long, picture: ByteArray): Int

    external fun containerClose(handle: Long): Int
}
