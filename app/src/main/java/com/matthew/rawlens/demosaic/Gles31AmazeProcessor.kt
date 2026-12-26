// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLES31
import android.os.SystemClock
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Working-space domain of an [AmazeGpuOutput] texture. */
enum class AmazeColorDomain {
    /** Scene-linear ACEScg (default; what the JPEG develop consumes). */
    ACESCG,
    /** Pre-WB camera-linear RGB (wavelet denoise input domain). */
    CAMERA_LINEAR
}

data class AmazeGpuOutput(
    val textureId: Int,
    val width: Int,
    val height: Int,
    val internalFormat: AmazeTextureFormat = AmazeTextureFormat.RGBA16F,
    val gainmapTextureId: Int = 0,
    val colorDomain: AmazeColorDomain = AmazeColorDomain.ACESCG
)

/**
 * Headless GLES 3.1 executor for PhotonCamera's AMaZE compute graph. The output callback runs
 * synchronously on the calling thread while the owning EGL context and RGBA16F texture are alive.
 */
class Gles31AmazeProcessor(
    context: Context,
    private val maxGpuBytes: Long = DEFAULT_MAX_GPU_BYTES
) {
    private val appContext = context.applicationContext
    // RawDevelopmentCoordinator is confined to RawCameraController's one writer thread. Keeping
    // this session there avoids recreating EGL and recompiling all thirteen AMaZE programs for
    // every JPEG, while executor-owned full-resolution textures remain per-frame.
    private var processingSession: ProcessingSession? = null
    private var processingThread: Thread? = null

    fun probe(width: Int, height: Int): AmazeCapability = EglComputeContext().use {
        AmazePipelineContract.evaluate(queryLimits(), width, height, maxGpuBytes)
    }

    /** Must be called from the same serial worker that owns [process]. */
    fun close() {
        try { rcdCfa?.close() } catch (_: Exception) {}
        rcdCfa = null
        releaseRcdOutputs()
        val session = processingSession ?: return
        check(processingThread === Thread.currentThread()) {
            "AMaZE processing session must be closed by its owning worker thread"
        }
        // Best-effort per step: after a GPU fault the context is lost and any step may throw,
        // but the dead session must still be dropped so the next develop builds a fresh one.
        fun step(block: () -> Unit) = try { block() } catch (e: Exception) {
            Log.w(LOG_TAG, "AMaZE session close step failed", e)
        }
        try {
            step { session.egl.makeCurrent() }
            step { session.textures.close() }
            step { session.uploads.close() }
            step { session.programs.close() }
            step { session.egl.close() }
        } finally {
            processingSession = null
            processingThread = null
        }
        MemoryLeakDiagnostics.sample("amaze-session-closed")
    }

    fun <T> process(
        input: UnpackedRawCfa,
        clipPoint: Float = 1f,
        cameraToAcescgColumnMajor: FloatArray = IDENTITY_MATRIX,
        cameraWhiteNormalized: FloatArray = UNIT_WHITE,
        fusedOutputSettings: JpegOutputSettings? = null,
        whiteWindow: FloatArray = floatArrayOf(
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_START,
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_END
        ),
        cameraLinear: Boolean = false,
        luma: RawLumaResidual? = null,
        hgf: Boolean = false,
        /** Own estimate of the mosaic's noise (never the DNG profile); picks the HGF weights and feeds the network. */
        hgfNoise: RawNoiseEstimate? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        AmazePipelineContract.validateInput(input)
        return processInput(
            CpuAmazeInput(input), clipPoint, cameraToAcescgColumnMajor, cameraWhiteNormalized,
            fusedOutputSettings, whiteWindow, cameraLinear, luma, hgf, hgfNoise, consume
        )
    }

    fun <T> processRaw(
        input: GpuRawAmazeInput,
        clipPoint: Float = 1f,
        cameraToAcescgColumnMajor: FloatArray = IDENTITY_MATRIX,
        cameraWhiteNormalized: FloatArray = UNIT_WHITE,
        fusedOutputSettings: JpegOutputSettings? = null,
        whiteWindow: FloatArray = floatArrayOf(
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_START,
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_END
        ),
        cameraLinear: Boolean = false,
        luma: RawLumaResidual? = null,
        hgf: Boolean = false,
        /** Own estimate of the mosaic's noise (never the DNG profile); picks the HGF weights and feeds the network. */
        hgfNoise: RawNoiseEstimate? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(input.width >= 4 && input.height >= 4 && input.width % 2 == 0 && input.height % 2 == 0) {
            "AMaZE requires an even Bayer crop of at least 4x4 pixels"
        }
        return processInput(
            DirectRawAmazeInput(input), clipPoint, cameraToAcescgColumnMajor, cameraWhiteNormalized,
            fusedOutputSettings, whiteWindow, cameraLinear, luma, hgf, hgfNoise, consume
        )
    }

    /** PhotonCamera-derived Quad-Bayer demosaic, retaining every input pixel. */
    fun <T> processQuadBayer(
        input: QuadBayerFrame,
        cameraToAcescgColumnMajor: FloatArray = IDENTITY_MATRIX,
        cameraWhiteNormalized: FloatArray = UNIT_WHITE,
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(input.samples.width >= 4 && input.samples.height >= 4)
        require(input.samples.values.size == input.samples.width * input.samples.height)
        return processInput(QuadInput(input), 1f, cameraToAcescgColumnMajor,
            cameraWhiteNormalized, null, consume = consume)
    }

    /**
     * RCD still demosaic via the Vulkan bridge: CFA codes upload to a
     * BLOB, 4 RCD modes (blocking fd waits; the JPEG worker is a
     * background thread), EGL-import of the RGB back into this session,
     * then the RCD tail (negative clip, sensor-white desaturation,
     * camera-to-ACEScg) so downstream sees the same scene-linear
     * contract as AMaZE. Any failure throws: the coordinator falls back
     * to AMaZE. Same serial worker confinement as [process].
     */
    fun <T> processRcdRaw(
        input: GpuRawAmazeInput,
        cameraToAcescgColumnMajor: FloatArray = IDENTITY_MATRIX,
        cameraWhiteNormalized: FloatArray = UNIT_WHITE,
        cameraLinear: Boolean = false,
        luma: RawLumaResidual? = null,
        whiteWindow: FloatArray = floatArrayOf(0.70f, 0.99f),
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(input.width >= 4 && input.height >= 4 && input.width % 2 == 0 && input.height % 2 == 0) {
            "RCD requires an even Bayer crop of at least 4x4 pixels"
        }
        // Full-plane upload (single blit, sensor pitch): RCD's own crop
        // origin then addresses the crop, so channels/levels stay
        // sensor-indexed exactly like the video path.
        val planeBytes = input.layout.rowStride * input.layout.height
        val plane = if (input.buffer.isDirect) {
            input.buffer.duplicate().order(ByteOrder.nativeOrder())
        } else {
            val copy = ByteBuffer.allocateDirect(input.buffer.remaining()).order(ByteOrder.nativeOrder())
            copy.put(input.buffer.duplicate())
            copy.flip()
            copy
        }
        require(plane.remaining() >= planeBytes) { "RAW plane truncated for its stride" }
        // Slice to position 0: GetDirectBufferAddress ignores position.
        val direct = plane.slice().order(ByteOrder.nativeOrder())
        val norm = input.normalization
        return processRcdCore(
            width = input.width,
            height = input.height,
            codes = direct,
            byteCount = planeBytes,
            pitch = input.layout.rowStride / 2,
            left = input.sensorCropLeft,
            top = input.sensorCropTop,
            channels = VfRcd.channelsFromPattern(norm.sensorPattern),
            levels = FloatArray(4) { norm.blackLevels[it] },
            white = norm.whiteLevel,
            cameraToAcescgColumnMajor = cameraToAcescgColumnMajor,
            cameraWhiteNormalized = cameraWhiteNormalized,
            cameraLinear = cameraLinear,
            luma = luma,
            whiteWindow = whiteWindow,
            // Raw codes reach RCD unshaded: the tail applies the lens map (WYSIWYG with
            // the viewfinder and the exposure meter, which both shade).
            rgbLens = input.lensShading?.let { RgbLensShading(it, input.sensorCropLeft, input.sensorCropTop) },
            consume = consume
        )
    }

    /**
     * RCD over normalized float32 CFA, preserving reconstructed above-white
     * values. Direct array-to-BLOB upload avoids Java staging and uint16 clipping.
     */
    fun <T> processRcdCfa(
        input: UnpackedRawCfa,
        cameraToAcescgColumnMajor: FloatArray = IDENTITY_MATRIX,
        cameraWhiteNormalized: FloatArray = UNIT_WHITE,
        cameraLinear: Boolean = false,
        luma: RawLumaResidual? = null,
        whiteWindow: FloatArray = floatArrayOf(0.70f, 0.99f),
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(input.width >= 4 && input.height >= 4 && input.width % 2 == 0 && input.height % 2 == 0) {
            "RCD requires an even Bayer crop of at least 4x4 pixels"
        }
        require(input.values.size == input.width * input.height) {
            "CFA values size mismatch"
        }
        val bytes = input.width * input.height * 4
        return processRcdCore(
            width = input.width,
            height = input.height,
            codes = null,
            floatCfa = input.values,
            byteCount = bytes,
            pitch = input.width,
            left = 0,
            top = 0,
            channels = VfRcd.channelsFromPattern(input.pattern),
            levels = FloatArray(4),
            white = 1f,
            cameraToAcescgColumnMajor = cameraToAcescgColumnMajor,
            cameraWhiteNormalized = cameraWhiteNormalized,
            cameraLinear = cameraLinear,
            luma = luma,
            whiteWindow = whiteWindow,
            consume = consume
        )
    }

    private fun <T> processRcdCore(
        width: Int,
        height: Int,
        codes: ByteBuffer?,
        byteCount: Int,
        pitch: Int,
        left: Int,
        top: Int,
        channels: IntArray,
        levels: FloatArray,
        white: Float,
        cameraToAcescgColumnMajor: FloatArray,
        cameraWhiteNormalized: FloatArray,
        cameraLinear: Boolean,
        luma: RawLumaResidual?,
        whiteWindow: FloatArray,
        floatCfa: FloatArray? = null,
        rgbLens: RgbLensShading? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(cameraToAcescgColumnMajor.size == 9 && cameraToAcescgColumnMajor.all(Float::isFinite)) {
            "Camera-to-ACEScg matrix must contain nine finite values"
        }
        require(cameraWhiteNormalized.size == 3 &&
            cameraWhiteNormalized.all { it.isFinite() && it >= 0f } &&
            cameraWhiteNormalized.maxOrNull()!! > 0f
        ) {
            "Camera neutral white must contain three finite non-negative values with a positive peak"
        }
        ensureRcdVulkan()
        require(byteCount % 2 == 0 && byteCount > 0) { "RCD CFA bytes must be positive uint16" }
        // BLOB holds exactly the caller's bytes (full-plane at sensor
        // pitch for raw, tight crop for unpacked CFA): 1D width in bytes.
        // B4 (docs/refactor/vf-native-study.md): one reusable BLOB per size.
        // The native import cache acquires every buffer it sees, so a fresh
        // BLOB per photo stayed pinned (~24 MB each, up to the 24-entry cap)
        // after close(); reusing it keeps one import alive and makes every
        // later photo a cache hit. Modes are waited below, so the previous
        // photo's GPU reads are done before the next blit overwrites it.
        if (width > RCD_MAX_EDGE || height > RCD_MAX_EDGE) return processRcdTiled(
            width, height, codes, byteCount, pitch, left, top, channels, levels, white,
            cameraToAcescgColumnMajor, cameraWhiteNormalized, cameraLinear, luma, whiteWindow,
            floatCfa, rgbLens, consume
        )
        val cfa = rcdCfaFor(byteCount)
        try {
            val uploaded = if (floatCfa != null) VfEglImport.blitFloatsToBlob(cfa, floatCfa)
            else VfEglImport.blitBytesToBlob(cfa, requireNotNull(codes), byteCount)
            if (uploaded != 0) {
                throw UnsupportedOperationException("RCD CFA upload failed")
            }
            // B5: the native output cache acquires every RGB/scratch buffer and
            // has no eviction, so a fresh RGBA16F pair per photo (~192 MB at
            // 12 MP) stayed pinned for the session. One pair per size, reused.
            val (rgb, scratch) = rcdOutputsFor(width, height)
            try {
                runRcdModes(cfa, rgb, scratch, width, height, left, top, channels, pitch, levels, white, floatCfa != null)
                return rcdTail(
                    rgb, width, height, cameraToAcescgColumnMajor, cameraWhiteNormalized,
                    cameraLinear, luma, whiteWindow, rgbLens, consume
                )
            } finally {
                // rgb/scratch are reused across photos (rcdOutputsFor).
            }
        } finally {
            // cfa is reused across photos (rcdCfaFor) and released in close().
        }
    }

    /**
     * RCD past the Vulkan 4096 edge limit (50 MP = 8160x6120): equal-size tiles with a
     * [RCD_HALO] overlap (4 modes x +-4 stencil = 16 px reach) run the unchanged Vulkan
     * RCD on the shared CFA blob (origin = tile), each tile's halo-free core is copied
     * into one full-frame RGB texture, and rcd_final then runs once on it, so chroma
     * cleanup and the luma residual see no seams. Tile RGB buffers are ~1/4 of the frame.
     */
    private fun <T> processRcdTiled(
        width: Int, height: Int, codes: ByteBuffer?, byteCount: Int, pitch: Int, left: Int, top: Int,
        channels: IntArray, levels: FloatArray, white: Float,
        cameraToAcescgColumnMajor: FloatArray, cameraWhiteNormalized: FloatArray, cameraLinear: Boolean,
        luma: RawLumaResidual?, whiteWindow: FloatArray, floatCfa: FloatArray?, rgbLens: RgbLensShading?,
        consume: (AmazeGpuOutput) -> T
    ): T {
        val started = System.nanoTime()
        fun axis(size: Int): Triple<Int, Int, Int> {
            if (size <= RCD_MAX_EDGE) return Triple(size, size, 1)
            val core = RCD_MAX_EDGE - 2 * RCD_HALO
            val count = (size + core - 1) / core
            val step = (((size + count - 1) / count) + 1) and 1.inv()
            val tile = minOf(size, step + 2 * RCD_HALO)
            return Triple(tile, step, count)
        }
        val (tw, stepX, nx) = axis(width)
        val (th, stepY, ny) = axis(height)
        val cfa = rcdCfaFor(byteCount)
        val uploaded = if (floatCfa != null) VfEglImport.blitFloatsToBlob(cfa, floatCfa)
        else VfEglImport.blitBytesToBlob(cfa, requireNotNull(codes), byteCount)
        if (uploaded != 0) throw UnsupportedOperationException("RCD CFA upload failed")
        val uploadMs = (System.nanoTime() - started) / 1_000_000
        val (rgb, scratch) = rcdOutputsFor(tw, th)
        val session = processingSession()
        return session.egl.run {
            makeCurrent()
            val assembled = session.textures.acquire(width, height, GLES30.GL_RGBA16F)
            val eglImage = VfEglImport.createEGLImage(rgb)
            require(eglImage != 0L) { "RCD RGB EGL import failed" }
            val importId = IntArray(1).also { GLES31.glGenTextures(1, it, 0) }[0]
            try {
                check(importId != 0) { "RCD import texture alloc failed" }
                GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, importId)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
                check(VfEglImport.bindEGLImageToTexture2D(eglImage, importId) == 0) { "RCD EGL bind failed" }
                val copy = session.programs.get("rcd/rcd_copy.glsl")
                val copyLens = RCD_COPY_LENS && rgbLens?.model?.alreadyApplied == false
                fun loc(name: String) = GLES31.glGetUniformLocation(copy, name).also {
                    check(it >= 0) { "rcd_copy uniform '$name' is missing" }
                }
                for (iy in 0 until ny) for (ix in 0 until nx) {
                    // Core [i*step, min(size,(i+1)*step)); tile start clamped inside the frame.
                    val cx = ix * stepX; val cy = iy * stepY
                    val cw = minOf(width, cx + stepX) - cx; val ch = minOf(height, cy + stepY) - cy
                    if (cw <= 0 || ch <= 0) continue
                    val x0 = (cx - RCD_HALO).coerceIn(0, width - tw)
                    val y0 = (cy - RCD_HALO).coerceIn(0, height - th)
                    runRcdModes(cfa, rgb, scratch, tw, th, left + x0, top + y0, channels, pitch, levels, white, floatCfa != null)
                    GLES31.glUseProgram(copy)
                    GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
                    GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, importId)
                    GLES31.glUniform1i(loc("u_rgb"), 0)
                    GLES31.glUniform2i(loc("u_src"), cx - x0, cy - y0)
                    GLES31.glUniform2i(loc("u_dst"), cx, cy)
                    GLES31.glUniform2i(loc("u_size"), cw, ch)
                    GLES31.glBindImageTexture(0, assembled.id, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
                    withLuma(session, copy, 1, 1, null, if (copyLens) rgbLens else null) {
                        GLES31.glDispatchCompute((cw + 7) / 8, (ch + 7) / 8, 1)
                        GLES31.glMemoryBarrier(GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
                    }
                    // The next tile's Vulkan RCD overwrites the shared tile buffer.
                    GLES31.glFinish()
                }
                checkGl("RCD tiles")
                val tilesAt = System.nanoTime()
                runCatching { VfRcd.rcdTimingNative() }.getOrNull()?.let {
                    Log.i(LOG_TAG, "RCD last tile GPU ms per mode: ${it.joinToString { v -> "%.1f".format(v) }}")
                }
                Log.i(LOG_TAG, "RCD tiled ${width}x$height: ${nx}x$ny tiles ${tw}x$th " +
                    "upload=${uploadMs}ms total=${(tilesAt - started) / 1_000_000}ms")
                rcdFinal(session, assembled.id, width, height, cameraToAcescgColumnMajor,
                    cameraWhiteNormalized, cameraLinear, luma, whiteWindow, if (copyLens) null else rgbLens) { out ->
                    if (AmazeProfiler.enabled) GLES31.glFinish()
                    val finalAt = System.nanoTime()
                    consume(out).also {
                        Log.i(LOG_TAG, "RCD tail: final=${(finalAt - tilesAt) / 1_000_000}ms " +
                            "output=${(System.nanoTime() - finalAt) / 1_000_000}ms")
                    }
                }
            } finally {
                GlDelete.textures(1, intArrayOf(importId), 0)
                VfEglImport.destroyEGLImage(eglImage)
                session.textures.release(assembled)
            }
        }
    }

    /**
     * The four RCD modes submitted back to back: each mode's command buffer opens with
     * compute-to-compute barriers on its images (A8, as the Encoded Video path relies on),
     * so only the last mode is waited on. Was one CPU round trip per mode.
     */
    private fun runRcdModes(
        cfa: android.hardware.HardwareBuffer, rgb: android.hardware.HardwareBuffer,
        scratch: android.hardware.HardwareBuffer, width: Int, height: Int, left: Int, top: Int,
        channels: IntArray, pitch: Int, levels: FloatArray, white: Float, floatInput: Boolean
    ) {
        if (!RCD_PIPELINED) {
            for (mode in 0..3) waitRcd(submitRcd(cfa, rgb, scratch, width, height, left, top, channels, pitch, levels, white, floatInput, mode), mode)
            return
        }
        val fds = IntArray(4) { -1 }
        try {
            for (mode in 0..3) fds[mode] = submitRcd(cfa, rgb, scratch, width, height, left, top, channels, pitch, levels, white, floatInput, mode)
            val last = fds[3]; fds[3] = -1
            waitRcd(last, 3)
        } finally {
            fds.forEach { if (it >= 0) try { VfEglImport.closeSyncFd(it) } catch (_: Exception) {} }
        }
    }

    private fun submitRcd(
        cfa: android.hardware.HardwareBuffer, rgb: android.hardware.HardwareBuffer,
        scratch: android.hardware.HardwareBuffer, width: Int, height: Int, left: Int, top: Int,
        channels: IntArray, pitch: Int, levels: FloatArray, white: Float, floatInput: Boolean, mode: Int
    ): Int {
        val (ip, fp) = VfRcd.packRcd(width, height, left, top, channels, pitch, mode, levels, white)
        if (floatInput) ip[9] = ip[9] or 16
        val fd = VfRcd.rcdSubmitNative(cfa, rgb, scratch, ip, fp, 0)
        if (fd < 0) throw UnsupportedOperationException("RCD mode $mode submit failed ($fd)")
        return fd
    }

    private fun waitRcd(fd: Int, mode: Int) {
        try {
            if (!waitSyncFd(fd, 30_000L)) throw UnsupportedOperationException("RCD mode $mode GPU wedge")
        } finally {
            try { VfEglImport.closeSyncFd(fd) } catch (_: Exception) {}
        }
    }

    private var rcdRgb: android.hardware.HardwareBuffer? = null
    private var rcdScratch: android.hardware.HardwareBuffer? = null
    private var rcdOutW = 0
    private var rcdOutH = 0
    @Volatile private var rcdDataBufferRefused = false

    private fun rcdOutputsFor(
        width: Int,
        height: Int,
    ): Pair<android.hardware.HardwareBuffer, android.hardware.HardwareBuffer> {
        val rgb = rcdRgb
        val scratch = rcdScratch
        if (rgb != null && scratch != null && !rgb.isClosed && !scratch.isClosed &&
            rcdOutW == width && rcdOutH == height
        ) {
            return rgb to scratch
        }
        releaseRcdOutputs()
        val base = android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
            android.hardware.HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
        // Gralloc 4.0 (Adreno 610 class) refuses GPU_DATA_BUFFER on non-BLOB formats
        // ("not supported prior to gralloc 4.1"). A linear colour-buffer stand-in was
        // tried and imports, but on Adreno 610 the Vulkan storage-image writes land in
        // a layout GL does not read back (black frame, green edges, 30 MB JXL). No safe
        // RCD output exists there: refuse, and the caller falls back to AMaZE.
        if (rcdDataBufferRefused) {
            throw UnsupportedOperationException("RCD needs GPU_DATA_BUFFER (gralloc >= 4.1)")
        }
        val usage = base or android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER
        val freshRgb = try {
            android.hardware.HardwareBuffer.create(
                width, height, android.hardware.HardwareBuffer.RGBA_FP16, 1, usage
            )
        } catch (e: IllegalArgumentException) {
            rcdDataBufferRefused = true
            Log.w(LOG_TAG, "RCD RGBA_FP16 GPU_DATA_BUFFER refused by gralloc; RCD off, AMaZE used")
            throw UnsupportedOperationException("RCD needs GPU_DATA_BUFFER (gralloc >= 4.1)", e)
        }
        val freshScratch = try {
            android.hardware.HardwareBuffer.create(
                width, height, android.hardware.HardwareBuffer.RGBA_FP16, 1, usage
            )
        } catch (e: Exception) {
            freshRgb.close()
            throw e
        }
        rcdRgb = freshRgb
        rcdScratch = freshScratch
        rcdOutW = width
        rcdOutH = height
        return freshRgb to freshScratch
    }

    private fun releaseRcdOutputs() {
        try { rcdRgb?.close() } catch (_: Exception) {}
        try { rcdScratch?.close() } catch (_: Exception) {}
        rcdRgb = null
        rcdScratch = null
    }

    private var rcdCfa: android.hardware.HardwareBuffer? = null
    private var rcdCfaBytes = 0

    private fun rcdCfaFor(byteCount: Int): android.hardware.HardwareBuffer {
        rcdCfa?.let { if (rcdCfaBytes == byteCount && !it.isClosed) return it }
        try { rcdCfa?.close() } catch (_: Exception) {}
        rcdCfa = null
        val fresh = VfEglImport.createBlobBayerInput(byteCount / 2, 1)
            ?: throw UnsupportedOperationException("RCD CFA buffer allocate failed")
        rcdCfa = fresh
        rcdCfaBytes = byteCount
        return fresh
    }

    /**
     * RCD tail on this session: EGL-import the Vulkan RGB, run
     * rcd_final (negative clip + sensor-white desaturation +
     * camera-to-ACEScg), hand the RGBA16F scene-linear texture to
     * [consume]. Mirrors the AMaZE output lifecycle (output released
     * after consume returns).
     */
    private fun <T> rcdTail(
        rgb: android.hardware.HardwareBuffer,
        width: Int,
        height: Int,
        cameraToAcescgColumnMajor: FloatArray,
        cameraWhiteNormalized: FloatArray,
        cameraLinear: Boolean,
        luma: RawLumaResidual?,
        whiteWindow: FloatArray,
        rgbLens: RgbLensShading? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        val session = processingSession()
        return session.egl.run {
            makeCurrent()
            val eglImage = VfEglImport.createEGLImage(rgb)
            require(eglImage != 0L) { "RCD RGB EGL import failed" }
            try {
                val importId = IntArray(1).also { GLES31.glGenTextures(1, it, 0) }[0]
                check(importId != 0) { "RCD import texture alloc failed" }
                try {
                    GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, importId)
                    GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
                    GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
                    val bindErr = VfEglImport.bindEGLImageToTexture2D(eglImage, importId)
                    check(bindErr == 0) { "RCD EGL bind failed ($bindErr)" }
                    rcdFinal(session, importId, width, height, cameraToAcescgColumnMajor,
                        cameraWhiteNormalized, cameraLinear, luma, whiteWindow, rgbLens, consume)
                } finally {
                    GlDelete.textures(1, intArrayOf(importId), 0)
                }
            } finally {
                VfEglImport.destroyEGLImage(eglImage)
            }
        }
    }


    /** rcd_final on a camera-RGB texture [srcId] (EGL import, or the assembled tiles), then [consume]. */
    private fun <T> rcdFinal(
        session: ProcessingSession, srcId: Int, width: Int, height: Int,
        cameraToAcescgColumnMajor: FloatArray, cameraWhiteNormalized: FloatArray, cameraLinear: Boolean,
        luma: RawLumaResidual?, whiteWindow: FloatArray, rgbLens: RgbLensShading?,
        consume: (AmazeGpuOutput) -> T
    ): T {
        val program = session.programs.get("rcd/rcd_final.glsl")
        val output = session.textures.acquire(width, height, GLES30.GL_RGBA16F)
        return try {
            GLES31.glUseProgram(program)
            GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, srcId)
            GLES31.glUniform1i(
                GLES31.glGetUniformLocation(program, "u_rgb").also {
                    check(it >= 0) { "rcd_final uniform 'u_rgb' is missing" }
                }, 0
            )
            GLES31.glUniform2i(
                GLES31.glGetUniformLocation(program, "u_outsize").also {
                    check(it >= 0) { "rcd_final uniform 'u_outsize' is missing" }
                }, width, height
            )
            val matrix = session.uploads.floats(9)
            matrix.put(cameraToAcescgColumnMajor).flip()
            GLES31.glUniformMatrix3fv(
                GLES31.glGetUniformLocation(program, "u_camera_to_acescg").also {
                    check(it >= 0) { "rcd_final uniform 'u_camera_to_acescg' is missing" }
                }, 1, false, matrix
            )
            GLES31.glUniform3f(
                GLES31.glGetUniformLocation(program, "u_camera_white_normalized").also {
                    check(it >= 0) { "rcd_final uniform 'u_camera_white_normalized' is missing" }
                }, cameraWhiteNormalized[0], cameraWhiteNormalized[1], cameraWhiteNormalized[2]
            )
            GLES31.glUniform2f(GLES31.glGetUniformLocation(program, "u_white_window"), whiteWindow[0], whiteWindow[1])
            GLES31.glUniform1f(GLES31.glGetUniformLocation(program, "u_white_scale"), 1f)
            GLES31.glUniform1i(
                GLES31.glGetUniformLocation(program, "u_camera_linear").also {
                    check(it >= 0) { "rcd_final uniform 'u_camera_linear' is missing" }
                }, if (cameraLinear) 1 else 0
            )
            bindChromaCleanup(program)
            withLuma(session, program, width, height, luma, rgbLens) {
            GLES31.glBindImageTexture(
                0, output.id, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F
            )
            val gx = AmazePipelineContract.LOCAL_SIZE_X
            val gy = AmazePipelineContract.LOCAL_SIZE_Y
            GLES31.glDispatchCompute((width + gx - 1) / gx, (height + gy - 1) / gy, 1)
            GLES31.glMemoryBarrier(
                GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_TEXTURE_FETCH_BARRIER_BIT
            )
            }
            checkGl("RCD tail dispatch")
            consume(
                AmazeGpuOutput(
                    output.id, width, height, AmazeTextureFormat.RGBA16F,
                    colorDomain = if (cameraLinear) AmazeColorDomain.CAMERA_LINEAR
                    else AmazeColorDomain.ACESCG
                )
            )
        } finally {
            session.textures.release(output)
        }
    }

    /**
     * Sharp-merge tail: host RGB float (SR merge output, camera-native
     * linear, top row first) uploads to an RGB32F texture, then the same
     * rcd_final pass (negative clip + sensor-white desaturation +
     * camera-to-ACEScg) hands the RGBA16F scene-linear texture to
     * [consume]. This is the Amaze bypass: identical color contract to
     * [rcdTail] with no demosaic, so the JPEG develop downstream sees
     * the same scene-linear frame. Same serial worker confinement as
     * [process]. Any failure throws: the coordinator falls back to the
     * DNG-only save.
     */
    fun <T> processMfsrRgb(
        rgb: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        cameraToAcescgColumnMajor: FloatArray,
        cameraWhiteNormalized: FloatArray,
        cameraLinear: Boolean = false,
        /** LK-R HDR merge: level of the sensor clip in [rgb] (> 1); 1 for normal merges. */
        whiteScale: Float = 1f,
        /** The clipped channels are rebuilt: no fade to white near the clip, as for a rebuilt Bayer frame. */
        keepHighlights: Boolean = false,
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(width >= 2 && height >= 2) { "Sharp RGB needs positive dimensions" }
        require(cameraToAcescgColumnMajor.size == 9 && cameraToAcescgColumnMajor.all(Float::isFinite)) {
            "Camera-to-ACEScg matrix must contain nine finite values"
        }
        require(cameraWhiteNormalized.size == 3 &&
            cameraWhiteNormalized.all { it.isFinite() && it >= 0f } &&
            cameraWhiteNormalized.maxOrNull()!! > 0f
        ) {
            "Camera neutral white must contain three finite non-negative values with a positive peak"
        }
        require(rgb.isDirect && rgb.order() == java.nio.ByteOrder.nativeOrder()) {
            "Sharp RGB must be a native-order direct buffer"
        }
        require(rgb.capacity() >= width * height * 3 * 4) {
            "Sharp RGB buffer too small for ${width}x$height triplets"
        }
        val session = processingSession()
        return session.egl.run {
            makeCurrent()
            val uploadId = IntArray(1).also { GLES31.glGenTextures(1, it, 0) }[0]
            check(uploadId != 0) { "Sharp RGB upload texture alloc failed" }
            try {
                GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, uploadId)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
                rgb.rewind()
                GLES31.glTexImage2D(
                    GLES31.GL_TEXTURE_2D, 0, GLES30.GL_RGB32F, width, height, 0,
                    GLES31.GL_RGB, GLES31.GL_FLOAT, rgb
                )
                checkGl("Sharp RGB upload")
                val program = session.programs.get("rcd/rcd_final.glsl")
                val output = session.textures.acquire(width, height, GLES30.GL_RGBA16F)
                try {
                    GLES31.glUseProgram(program)
                    GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
                    GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, uploadId)
                    GLES31.glUniform1i(
                        GLES31.glGetUniformLocation(program, "u_rgb").also {
                            check(it >= 0) { "rcd_final uniform 'u_rgb' is missing" }
                        }, 0 // TEXTURE0 holds the uploaded RGB
                    )
                    GLES31.glUniform2i(
                        GLES31.glGetUniformLocation(program, "u_outsize").also {
                            check(it >= 0) { "rcd_final uniform 'u_outsize' is missing" }
                        }, width, height
                    )
                    val matrix = session.uploads.floats(9)
                    matrix.put(cameraToAcescgColumnMajor).flip()
                    GLES31.glUniformMatrix3fv(
                        GLES31.glGetUniformLocation(program, "u_camera_to_acescg").also {
                            check(it >= 0) { "rcd_final uniform 'u_camera_to_acescg' is missing" }
                        }, 1, false, matrix
                    )
                    GLES31.glUniform3f(
                        GLES31.glGetUniformLocation(program, "u_camera_white_normalized").also {
                            check(it >= 0) { "rcd_final uniform 'u_camera_white_normalized' is missing" }
                        }, cameraWhiteNormalized[0], cameraWhiteNormalized[1], cameraWhiteNormalized[2]
                    )
                    val window = if (keepHighlights) SceneLinearColorProcessor.WHITE_WINDOW_OFF else floatArrayOf(0.70f, 0.99f)
                    GLES31.glUniform2f(GLES31.glGetUniformLocation(program, "u_white_window"), window[0], window[1])
                    GLES31.glUniform1f(GLES31.glGetUniformLocation(program, "u_white_scale"), whiteScale)
                    GLES31.glUniform1i(
                        GLES31.glGetUniformLocation(program, "u_camera_linear").also {
                            check(it >= 0) { "rcd_final uniform 'u_camera_linear' is missing" }
                        }, if (cameraLinear) 1 else 0
                    )
                    bindChromaCleanup(program)
                    withLuma(session, program, width, height, null) {
                    GLES31.glBindImageTexture(
                        0, output.id, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F
                    )
                    val gx = AmazePipelineContract.LOCAL_SIZE_X
                    val gy = AmazePipelineContract.LOCAL_SIZE_Y
                    GLES31.glDispatchCompute((width + gx - 1) / gx, (height + gy - 1) / gy, 1)
                    GLES31.glMemoryBarrier(
                        GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_TEXTURE_FETCH_BARRIER_BIT
                    )
                    }
                    checkGl("Sharp tail dispatch")
                    consume(
                        AmazeGpuOutput(
                            output.id, width, height, AmazeTextureFormat.RGBA16F,
                            colorDomain = if (cameraLinear) AmazeColorDomain.CAMERA_LINEAR else AmazeColorDomain.ACESCG
                        )
                    )
                } finally {
                    session.textures.release(output)
                }
            } finally {
                GlDelete.textures(1, intArrayOf(uploadId), 0)
            }
        }
    }

    /**
     * Reads an RGBA16F output texture back to a direct RGBA16F ByteBuffer
     * (W*H*8 bytes, texture row order: image top row first, matching the
     * demosaic output layout, so re-upload round-trips exactly). Capture
     * sharpening input. With nativeOwned=true the caller must free the returned buffer
     * with HdrPlusVulkan.freeBuffer after use. Must run
     * on this session's worker while its EGL context is current (i.e. from
     * a [process]/[processRaw]/[processRcdRaw]/[processRcdCfa] consume
     * callback). Throws when half-float color buffers are unsupported.
     */
    fun readbackHalfFloat(output: AmazeGpuOutput, nativeOwned: Boolean = false): ByteBuffer {
        require(output.internalFormat == AmazeTextureFormat.RGBA16F) {
            "Half-float readback needs an RGBA16F output"
        }
        processingSession()
        check(processingThread === Thread.currentThread()) {
            "Half-float readback must stay on the AMaZE worker thread"
        }
        return readbackHalfFloatCurrentContext(output, nativeOwned)
    }

    /** Read the caller-owned current context before switching to the AMaZE worker context. */
    internal fun readbackHalfFloatCurrentContext(output: AmazeGpuOutput, nativeOwned: Boolean = false): ByteBuffer {
        require(output.internalFormat == AmazeTextureFormat.RGBA16F)
        val limits = queryLimits()
        check(limits.halfFloatColorBuffer) {
            "Half-float color buffers unsupported (${limits.versionString})"
        }
        val bytes = output.width * output.height * 8
        // Full-resolution production taps use explicitly freed native storage; ART
        // charges allocateDirect against the Java heap even for GPU staging.
        val pixels = (if (nativeOwned) HdrPlusVulkan.allocBuffer(bytes.toLong())
            else ByteBuffer.allocateDirect(bytes)).order(ByteOrder.nativeOrder())
        try {
            val fbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
            check(fbo != 0) { "Could not allocate half-float readback framebuffer" }
            try {
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
                GLES30.glFramebufferTexture2D(
                    GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                    GLES30.GL_TEXTURE_2D, output.textureId, 0
                )
                check(GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) ==
                    GLES30.GL_FRAMEBUFFER_COMPLETE) {
                    "Half-float readback framebuffer is incomplete"
                }
                GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 2)
                try {
                    GLES30.glReadPixels(
                        0, 0, output.width, output.height,
                        GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, pixels
                    )
                } finally {
                    GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 4)
                }
                checkGl("half-float readback")
            } finally {
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
                GLES30.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
            }
            return pixels
        } catch (failure: Throwable) {
            if (nativeOwned) HdrPlusVulkan.freeBuffer(pixels)
            throw failure
        }
    }

    /**
     * Uploads a camera-linear RGBA16F buffer and converts it to scene-linear
     * ACEScg with [cameraToAcescgColumnMajor] (the same folded matrix the
     * demosaic finals use), adding the RAW denoiser's [luma] grain. Hands an ACEScg [AmazeGpuOutput]
     * texture to [consume], released afterwards. Same worker/context
     * confinement as [readbackHalfFloat].
     */
    fun <T> transformCameraLinear(
        camera: ByteBuffer,
        width: Int,
        height: Int,
        cameraToAcescgColumnMajor: FloatArray,
        luma: RawLumaResidual? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(cameraToAcescgColumnMajor.size == 9) { "Camera-to-ACEScg matrix needs 9 values" }
        val session = processingSession()
        check(processingThread === Thread.currentThread()) {
            "Camera-linear transform must stay on the AMaZE worker thread"
        }
        val input = session.textures.acquire(width, height, GLES30.GL_RGBA16F)
        val output = session.textures.acquire(width, height, GLES30.GL_RGBA16F)
        try {
            input.uploadRgba16f(camera)
            dispatchToAcescg(session, input.id, output, width, height, cameraToAcescgColumnMajor, luma)
            return consume(
                AmazeGpuOutput(output.id, width, height, AmazeTextureFormat.RGBA16F)
            )
        } finally {
            session.textures.release(output)
            session.textures.release(input)
        }
    }

    /** Cross-context bridge for the live merged-image renderer; restores the caller's context. */
    internal fun <T> transformCameraLinearFromExternalContext(
        camera: ByteBuffer, width: Int, height: Int, matrix: FloatArray,
        consume: (AmazeGpuOutput) -> T
    ): T {
        val display = EGL14.eglGetCurrentDisplay()
        val draw = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW)
        val read = EGL14.eglGetCurrentSurface(EGL14.EGL_READ)
        val context = EGL14.eglGetCurrentContext()
        try {
            processingSession().egl.makeCurrent()
            return transformCameraLinear(camera, width, height, matrix, null, consume)
        } finally {
            check(EGL14.eglMakeCurrent(display, draw, read, context)) { "Could not restore merged EGL context" }
        }
    }

    /**
     * Post-demosaic chroma cleanup fused into every final pass (amaze/cleanup.glsl).
     * Set by the coordinator from the JPEG output settings before each develop.
     */
    @Volatile
    var chromaCleanup: ChromaCleanup = ChromaCleanup()

    private fun bindChromaCleanup(program: Int) {
        val cleanup = chromaCleanup
        GLES31.glUniform1i(
            GLES31.glGetUniformLocation(program, "u_fc_median"),
            if (cleanup.falseColorSuppression) 1 else 0
        )
        GLES31.glUniform1f(GLES31.glGetUniformLocation(program, "u_defringe"), cleanup.defringeStrength)
    }

    /** Raw-GLES dispatch of amaze/to_acescg.glsl (mirrors the rcdTail style). */
    private fun dispatchToAcescg(
        session: ProcessingSession,
        inputTextureId: Int,
        output: GlTexture,
        width: Int,
        height: Int,
        cameraToAcescgColumnMajor: FloatArray,
        luma: RawLumaResidual?
    ) {
        val program = session.programs.get("amaze/to_acescg.glsl")
        GLES31.glUseProgram(program)
        GLES31.glUniform2i(
            GLES31.glGetUniformLocation(program, "u_outsize").also {
                check(it >= 0) { "to_acescg uniform 'u_outsize' is missing" }
            }, width, height
        )
        val matrix = session.uploads.floats(9)
        matrix.put(cameraToAcescgColumnMajor).flip()
        GLES31.glUniformMatrix3fv(
            GLES31.glGetUniformLocation(program, "u_camera_to_acescg").also {
                check(it >= 0) { "to_acescg uniform 'u_camera_to_acescg' is missing" }
            }, 1, false, matrix
        )
        withLuma(session, program, width, height, luma) {
            GLES31.glBindImageTexture(
                0, inputTextureId, 0, false, 0, GLES31.GL_READ_ONLY, GLES30.GL_RGBA16F
            )
            GLES31.glBindImageTexture(
                1, output.id, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F
            )
            GLES31.glDispatchCompute(
                (width + AmazePipelineContract.LOCAL_SIZE_X - 1) / AmazePipelineContract.LOCAL_SIZE_X,
                (height + AmazePipelineContract.LOCAL_SIZE_Y - 1) / AmazePipelineContract.LOCAL_SIZE_Y,
                1
            )
            GLES31.glMemoryBarrier(
                GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_TEXTURE_FETCH_BARRIER_BIT
            )
            checkGl("camera-linear to ACEScg")
        }
    }

    /** Binds shaders/amaze/luma.glsl of [program] (texture units 2 and 3) around [dispatch]. */
    private inline fun withLuma(
        session: ProcessingSession, program: Int, width: Int, height: Int, luma: RawLumaResidual?,
        rgbLens: RgbLensShading? = null, dispatch: () -> Unit
    ) {
        val uniforms = LumaUniforms(luma, rgbLens)
        // Texture creation binds to the active unit: never the caller's unit 0.
        GLES31.glActiveTexture(GLES31.GL_TEXTURE2)
        val residual = session.textures.acquire(if (luma != null) width else 1, if (luma != null) height else 1, GLES30.GL_R16F)
        val gains = session.textures.acquire(uniforms.lens?.columns ?: 1, uniforms.lens?.rows ?: 1, GLES30.GL_RGBA32F)
        try {
            if (luma != null) residual.uploadR16f(luma.values, luma.stride, luma.cropLeft, luma.cropTop)
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, residual.id)
            GLES31.glActiveTexture(GLES31.GL_TEXTURE3)
            gains.uploadRgba32f(uniforms.gains, session.uploads)
            GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
            GLES31.glUniform1i(GLES31.glGetUniformLocation(program, "u_luma"), 2)
            GLES31.glUniform1i(GLES31.glGetUniformLocation(program, "u_lens"), 3)
            uniforms.bind(program)
            dispatch()
        } finally {
            session.textures.release(gains)
            session.textures.release(residual)
        }
    }

    /** Scalar uniforms of shaders/amaze/luma.glsl. */
    private class LumaUniforms(private val luma: RawLumaResidual?, private val rgbLens: RgbLensShading? = null) {
        private val rgbModel = rgbLens?.model?.takeUnless { it.alreadyApplied }
        // A shaded RCD RGB and its luma residual share one map (as AMaZE shades both).
        val lens = rgbModel ?: luma?.lensShading?.takeUnless { it.alreadyApplied }
        val gains: FloatArray get() = lens?.gains ?: floatArrayOf(1f, 1f, 1f, 1f)
        fun bind(program: Int) {
            fun at(name: String) = GLES31.glGetUniformLocation(program, name)
            GLES31.glUniform1i(at("u_apply_luma"), if (luma != null) 1 else 0)
            GLES31.glUniform1i(at("u_apply_lens"), if (lens != null) 1 else 0)
            GLES31.glUniform1i(at("u_rgb_lens"), if (rgbModel != null) 1 else 0)
            val wb = luma?.wb ?: floatArrayOf(1f, 1f, 1f)
            GLES31.glUniform3f(at("u_inv_wb"), 1f / wb[0], 1f / wb[1], 1f / wb[2])
            GLES31.glUniform2i(at("u_sensor_origin"),
                if (rgbModel != null) rgbLens!!.sensorLeft else luma?.sensorCropLeft ?: 0,
                if (rgbModel != null) rgbLens!!.sensorTop else luma?.sensorCropTop ?: 0)
            val active = lens?.activeArray ?: IntRectSnapshot(0, 0, 1, 1)
            GLES31.glUniform4i(at("u_active"), active.left, active.top, active.right, active.bottom)
        }
    }

    /** Idempotent Vulkan RCD bring-up (viewfinder usually already owns the device). */
    private fun ensureRcdVulkan() {
        val spv = appContext.assets.open("shaders/vf/vf_superpixel_linear.spv").use { it.readBytes() }
        VfVulkan.setPipelineCachePathNative(
            VulkanPipelineCache.pathFor(appContext.cacheDir, VulkanPipelineCache.HOST_VF))
        check(VfVulkan.initNative(spv) == VfVulkan.OK) { "RCD vulkan init failed" }
        val gradespv = appContext.assets.open("shaders/vf/vf_videograde.spv").use { it.readBytes() }
        check(VfVideoGrade.initGradeNative(gradespv) == VfVulkan.OK) { "RCD grade init failed" }
        val rcdF16 = runCatching {
            Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
                .invoke(null, "debug.rawlens.rcdf16") as String
        }.getOrNull() == "1"
        val rcdspv = appContext.assets.open(VfRcd.rcdAsset(rcdF16)).use { it.readBytes() }
        check(VfRcd.initRcdNative(rcdspv) == VfVulkan.OK) { "RCD pipeline init failed" }
    }

    private fun waitSyncFd(fd: Int, timeoutMs: Long): Boolean {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (SystemClock.elapsedRealtime() < deadline) {
            if (VfEglImport.pollSyncFd(fd)) return true
            Thread.sleep(2)
        }
        return VfEglImport.pollSyncFd(fd)
    }

    private fun <T> processInput(
        input: AmazeInput,
        clipPoint: Float,
        cameraToAcescgColumnMajor: FloatArray,
        cameraWhiteNormalized: FloatArray,
        fusedOutputSettings: JpegOutputSettings?,
        whiteWindow: FloatArray = floatArrayOf(
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_START,
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_END
        ),
        cameraLinear: Boolean = false,
        luma: RawLumaResidual? = null,
        hgf: Boolean = false,
        hgfNoise: RawNoiseEstimate? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        repeat(HUNG_RETRIES) {
            try {
                return processOnce(input, clipPoint, cameraToAcescgColumnMajor, cameraWhiteNormalized, fusedOutputSettings, whiteWindow,
                    cameraLinear, luma, hgf, hgfNoise, consume)
            } catch (hung: GpuHungException) {
                // Thrown before [consume]. The old context is not closed: any call on it would block for good.
                Log.w(LOG_TAG, "developing again in a new GL context", hung)
                processingSession = null
                processingThread = null
            }
        }
        return processOnce(input, clipPoint, cameraToAcescgColumnMajor, cameraWhiteNormalized, fusedOutputSettings, whiteWindow,
            cameraLinear, luma, hgf, hgfNoise, consume)
    }

    private fun <T> processOnce(
        input: AmazeInput,
        clipPoint: Float,
        cameraToAcescgColumnMajor: FloatArray,
        cameraWhiteNormalized: FloatArray,
        fusedOutputSettings: JpegOutputSettings?,
        whiteWindow: FloatArray = floatArrayOf(
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_START,
            SceneLinearColorProcessor.WHITE_WINDOW_LDR_END
        ),
        cameraLinear: Boolean = false,
        luma: RawLumaResidual? = null,
        hgf: Boolean = false,
        /** Own estimate of the mosaic's noise (never the DNG profile); picks the HGF weights and feeds the network. */
        hgfNoise: RawNoiseEstimate? = null,
        consume: (AmazeGpuOutput) -> T
    ): T {
        require(clipPoint.isFinite() && clipPoint > 0f) { "AMaZE clip point must be finite and positive" }
        require(whiteWindow.size == 2 && whiteWindow.all(Float::isFinite) &&
            whiteWindow[0] < whiteWindow[1]
        ) { "AMaZE white window must be two finite values with start < end" }
        require(cameraToAcescgColumnMajor.size == 9 && cameraToAcescgColumnMajor.all(Float::isFinite)) {
            "Camera-to-ACEScg matrix must contain nine finite values"
        }
        require(cameraWhiteNormalized.size == 3 &&
            cameraWhiteNormalized.all { it.isFinite() && it >= 0f } &&
            cameraWhiteNormalized.maxOrNull()!! > 0f
        ) {
            "Camera neutral white must contain three finite non-negative values with a positive peak"
        }
        require(!cameraLinear || fusedOutputSettings == null) {
            "Camera-linear output needs the unfused RGBA16F path (wavelet input domain)"
        }
        require(!cameraLinear || input !is QuadInput) {
            "Camera-linear output is not supported on the Quad-Bayer graph yet"
        }
        MemoryLeakDiagnostics.sample("amaze-capture-start", extra = "${input.width}x${input.height}")
        val session = processingSession()
        return session.egl.run {
            makeCurrent()
            if (input is QuadInput) {
                // Full-frame normalized CFA + green + RGBA16F; AMaZE tile scratch
                // is lazy and is never allocated by the Quad-Bayer graph.
                val quadBytes = input.width.toLong() * input.height * 16L
                require(quadBytes <= maxGpuBytes) { "Quad-Bayer needs $quadBytes GPU bytes, above budget $maxGpuBytes" }
            }
            val capability = AmazePipelineContract.evaluate(
                queryLimits(), input.width, input.height,
                maxGpuBytes - if (luma != null) input.width.toLong() * input.height * 2L else 0L,
                fusedOutput = fusedOutputSettings != null, gainmap = fusedOutputSettings?.ultraHdr == true
            )
            if (capability is AmazeCapability.Unsupported) {
                throw UnsupportedOperationException(capability.reason)
            }
            val startedAt = SystemClock.elapsedRealtime()
            val hitsBefore = session.textures.hits
            val missesBefore = session.textures.misses
            val result = AmazeExecutor(
                input,
                clipPoint,
                cameraToAcescgColumnMajor,
                cameraWhiteNormalized,
                fusedOutputSettings?.resolvedForPlatform(),
                whiteWindow,
                cameraLinear,
                luma.takeUnless { cameraLinear },
                session.programs,
                session.textures,
                session.uploads,
                chromaCleanup,
                hgf,
                hgfNoise
            ).use { executor ->
                val preparedAt = SystemClock.elapsedRealtime()
                executor.run()
                checkGl("AMaZE dispatch sequence")
                val submittedAt = SystemClock.elapsedRealtime()
                // Downstream full-frame stages need only the RGBA16F result. Release the R32F
                // upload and fixed AMaZE scratch before allocating encoded output/readback.
                // GL object deletion/reuse is command-ordered, so a blocking glFinish is not
                // needed here. The final glReadPixels is the one unavoidable synchronization.
                executor.releaseIntermediates()
                if (GlDelete.hung) throw GpuHungException()
                val result = consume(
                    AmazeGpuOutput(
                        executor.output.id,
                        input.width,
                        input.height,
                        if (executor.fusedOutput) AmazeTextureFormat.RGBA8 else AmazeTextureFormat.RGBA16F,
                        executor.gainmapOutput?.id ?: 0,
                        if (cameraLinear) AmazeColorDomain.CAMERA_LINEAR else AmazeColorDomain.ACESCG
                    )
                )
                val completedAt = SystemClock.elapsedRealtime()
                Log.i(
                    LOG_TAG,
                    "${if ((input as? DirectRawAmazeInput)?.raw?.networkRgb != null) "HGF one-step" else if (hgf) "HGF" else "AMaZE"} ${input.width}x${input.height}: prepareCpu=${preparedAt - startedAt}ms " +
                        "submitCpu=${submittedAt - preparedAt}ms downstream=${completedAt - submittedAt}ms " +
                        "textureHits=${session.textures.hits - hitsBefore} " +
                        "textureMisses=${session.textures.misses - missesBefore} " +
                        "retained=${session.textures.retainedBytes}B"
                )
                result
            }
            MemoryLeakDiagnostics.amazeCapture()
            MemoryLeakDiagnostics.sample("amaze-frame-released")
            result
        }
    }

    internal fun makeProcessingContextCurrent() { processingSession?.egl?.makeCurrent() }

    private fun processingSession(): ProcessingSession {
        val thread = Thread.currentThread()
        val previousThread = processingThread
        check(previousThread == null || previousThread === thread) {
            "AMaZE processing session must stay on its owning worker thread"
        }
        return processingSession ?: ProcessingSession(
            EglComputeContext(),
            ProgramCache(appContext),
            TexturePool(MAX_RETAINED_TEXTURE_BYTES),
            UploadBuffers()
        ).also {
            processingThread = thread
            processingSession = it
        }
    }

    private fun queryLimits(): AmazeGpuLimits {
        fun integer(name: Int): Int = IntArray(1).also { GLES30.glGetIntegerv(name, it, 0) }[0]
        fun indexed(name: Int, index: Int): Int =
            IntArray(1).also { GLES30.glGetIntegeri_v(name, index, it, 0) }[0]
        val extensions = GLES20.glGetString(GLES20.GL_EXTENSIONS).orEmpty()
        return AmazeGpuLimits(
            majorVersion = integer(GLES30.GL_MAJOR_VERSION),
            minorVersion = integer(GLES30.GL_MINOR_VERSION),
            maxTextureSize = integer(GLES20.GL_MAX_TEXTURE_SIZE),
            maxImageUnits = integer(GLES31.GL_MAX_IMAGE_UNITS),
            maxWorkGroupInvocations = integer(GLES31.GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS),
            maxWorkGroupSizeX = indexed(GLES31.GL_MAX_COMPUTE_WORK_GROUP_SIZE, 0),
            maxWorkGroupSizeY = indexed(GLES31.GL_MAX_COMPUTE_WORK_GROUP_SIZE, 1),
            halfFloatColorBuffer = "GL_EXT_color_buffer_float" in extensions ||
                "GL_EXT_color_buffer_half_float" in extensions,
            versionString = GLES20.glGetString(GLES20.GL_VERSION).orEmpty()
        )
    }

    private sealed interface AmazeInput {
        val width: Int
        val height: Int
        val pattern: BayerPattern
    }

    private data class CpuAmazeInput(val cfa: UnpackedRawCfa) : AmazeInput {
        override val width: Int get() = cfa.width
        override val height: Int get() = cfa.height
        override val pattern: BayerPattern get() = cfa.pattern
    }

    private data class DirectRawAmazeInput(val raw: GpuRawAmazeInput) : AmazeInput {
        override val width: Int get() = raw.width
        override val height: Int get() = raw.height
        override val pattern: BayerPattern get() = raw.pattern
    }

    private data class QuadInput(val frame: QuadBayerFrame) : AmazeInput {
        override val width get() = frame.samples.width
        override val height get() = frame.samples.height
        override val pattern get() = frame.sensorPattern
    }

    private class AmazeExecutor(
        private val input: AmazeInput,
        private val clipPoint: Float,
        private val cameraToAcescgColumnMajor: FloatArray,
        private val cameraWhiteNormalized: FloatArray,
        private val fusedSettings: JpegOutputSettings?,
        private val whiteWindow: FloatArray,
        private val cameraLinear: Boolean,
        private val luma: RawLumaResidual?,
        private val programs: ProgramCache,
        private val texturePool: TexturePool,
        private val uploadBuffers: UploadBuffers,
        private val chromaCleanup: ChromaCleanup,
        /** HGF network (tools/demosaic/hgf) instead of the AMaZE passes; same input, final pass and output. */
        private val hgf: Boolean,
        hgfNoise: RawNoiseEstimate?
    ) : Closeable {
        private val networkRaw = (input as? DirectRawAmazeInput)?.raw?.takeIf { it.networkRgb != null }
        private val textures = ArrayList<GlTexture>()
        private val window = AmazePipelineContract.WINDOW
        private val cfaUniform = AmazePipelineContract.cfaUniform(input.pattern)

        // RawTherapee documents AMaZE's CFA input as already white-balanced.  Feeding
        // unbalanced sensor channels makes its adaptive colour-ratio/variance tests see
        // the sensor's normal R/G/B sensitivity difference as chroma structure, which
        // shows up as magenta/yellow zippering and coloured "noise" in flat areas.
        //
        // Normalize the balance so no channel is amplified above the normalized RAW white
        // point.  For AsShotNeutral ~= (0.50, 1.0, 0.67), this is approximately
        // (1.0, 0.50, 0.75), making a neutral CFA neutral before AMaZE without clipping.
        private val demosaicBalance: FloatArray = run {
            val safe = FloatArray(3) { cameraWhiteNormalized[it].coerceAtLeast(1e-6f) }
            val minNeutral = minOf(safe[0], safe[1], safe[2])
            FloatArray(3) { minNeutral / safe[it] }
        }

        /** HGF-U weight set and network noise input, in the balanced units the shaders see. */
        private val hgfChoice = HgfWeights.choose(hgfNoise, demosaicBalance[1], HgfNoise.level.scale)

        // Pre-balancing is a change of camera-space basis D.  Compensate with M*D^-1
        // after demosaic so the final ACEScg transform remains colorimetrically identical.
        private val demosaicCameraToAcescg: FloatArray = cameraToAcescgColumnMajor.copyOf().also { m ->
            for (column in 0..2) {
                val inv = 1f / demosaicBalance[column]
                for (row in 0..2) m[column * 3 + row] *= inv
            }
        }

        // In the balanced CFA basis the measured camera neutral is achromatic by design.
        private val demosaicCameraWhiteNormalized: FloatArray = run {
            val w = FloatArray(3) { cameraWhiteNormalized[it] * demosaicBalance[it] }
            val peak = maxOf(w[0], w[1], w[2]).coerceAtLeast(1e-6f)
            FloatArray(3) { w[it] / peak }
        }

        private val inputTexture = texture(input.width, input.height, GLES30.GL_R32F).also {
            when (input) {
                is CpuAmazeInput -> it.uploadR32f(input.cfa.values, uploadBuffers)
                is QuadInput -> it.uploadR32f(input.frame.samples.values, uploadBuffers)
                is DirectRawAmazeInput -> preprocessRaw(input.raw, it)
            }
        }
        private val lumaUniforms = LumaUniforms(luma)
        private val lumaTexture = texture(if (luma != null) input.width else 1, if (luma != null) input.height else 1,
            GLES30.GL_R16F).also { t -> luma?.let { t.uploadR16f(it.values, it.stride, it.cropLeft, it.cropTop) } }
        private val lumaLens = texture(lumaUniforms.lens?.columns ?: 1, lumaUniforms.lens?.rows ?: 1, GLES30.GL_RGBA32F)
            .also { it.uploadRgba32f(lumaUniforms.gains, uploadBuffers) }
        private val rawOutput = if (fusedSettings == null) {
            texture(input.width, input.height, GLES30.GL_RGBA16F)
        } else null
        private val encodedOutput = if (fusedSettings != null) {
            texture(input.width, input.height, GLES30.GL_RGBA8)
        } else null
        val gainmapOutput = if (fusedSettings?.ultraHdr == true) {
            texture(ceilDiv(input.width, GAINMAP_DOWNSCALE), ceilDiv(input.height, GAINMAP_DOWNSCALE), GLES30.GL_RGBA8)
        } else null
        /** Fills the gain-map slot the shader declares: Samsung's Xclipse driver crashes when it is empty (Galaxy A56). */
        private val unusedGainmap = if (fusedSettings != null && gainmapOutput == null) {
            texture(1, 1, GLES30.GL_RGBA8)
        } else null
        val fusedOutput: Boolean get() = encodedOutput != null
        val output: GlTexture get() = encodedOutput ?: requireNotNull(rawOutput)
        // Scratch by lifetime, not by name: a slot is rewritten once its last reader ran. R/B-only
        // planes live at half width (the C++ half grid).
        private val cfa by lazy { scalar() }
        private val grad by lazy { vector() }
        private val slotB by lazy { vector() }
        private val slotC by lazy { vector() }
        private val slotD by lazy { vector() }
        private val half0 by lazy { halfScalar() }
        private val half1 by lazy { halfScalar() }
        private val nyq2 by lazy { halfScalar() }
        private val rbpm by lazy { halfVector() }
        private val pmrbint by lazy { halfVector() }
        private val cdA get() = slotB       // gradcd -> bound
        private val cdB get() = slotC       // gradcd -> bound
        private val cd2 get() = slotD       // bound -> nyqref
        private val greenD get() = slotB    // green -> nyqref
        private val greenD2 get() = slotC   // nyqref -> gcorr
        private val greenD3 get() = slotB   // gcorr -> chroma
        private val dgrb01 get() = slotC    // chroma -> final
        private val hvwt get() = half0      // hvwt -> area
        private val nyqTest get() = half1   // hvwt -> nyq2
        private val hvwt2 get() = half1     // area -> green
        private val hvwt3 get() = half0     // green -> final
        private fun preprocessRaw(raw: GpuRawAmazeInput, destination: GlTexture) {
            val codes = texture(raw.width, raw.height, GLES30.GL_R16UI)
            val uploadStart = System.nanoTime()
            codes.uploadRaw16(raw.buffer, raw.layout, raw.crop)
            android.util.Log.i("RawLensDevelop", "AMaZE raw upload ${raw.width}x${raw.height}: " +
                "${(System.nanoTime() - uploadStart) / 1_000_000}ms")
            val model = raw.lensShading
            val gainRows = model?.rows ?: 1
            val gainColumns = model?.columns ?: 1
            val gains = texture(gainColumns, gainRows, GLES30.GL_RGBA32F)
            gains.uploadRgba32f(
                model?.gains ?: floatArrayOf(1f, 1f, 1f, 1f), uploadBuffers
            )
            val localBlack = FloatArray(4) { index ->
                raw.normalization.blackAt(
                    raw.sensorCropLeft + (index and 1),
                    raw.sensorCropTop + (index shr 1)
                )
            }
            val active = model?.activeArray ?: IntRectSnapshot(0, 0, 1, 1)
            BoundProgram(programs.get("raw/preprocess.glsl")).apply {
                unsignedSampler("u_raw", codes)
                sampler("u_lens", gains)
                ivec2("u_size", raw.width, raw.height)
                ivec2("u_sensor_origin", raw.sensorCropLeft, raw.sensorCropTop)
                ivec4("u_fc", cfaUniform)
                vec4("u_black", localBlack)
                float("u_white", raw.normalization.whiteLevel)
                ivec2("u_lens_size", gainColumns, gainRows)
                ivec4("u_active", intArrayOf(active.left, active.top, active.right, active.bottom))
                integer("u_apply_lens", if (model != null && !model.alreadyApplied) 1 else 0)
                image(0, destination, GLES30.GL_R32F)
                dispatch(raw.width, raw.height)
            }
            raw.opposedBalance?.let {
                val guide = raw.highlightGuide
                if (guide == null) opposedRaw(raw, codes, gains, localBlack, active, it, destination)
                else if (guide.rgba.isNotEmpty()) guidedHighlights(raw, guide, codes, gains, localBlack, active, it, destination)
            }
            GlDelete.submit()
            releaseTexture(codes)
            releaseTexture(gains)
        }

        /** [HighlightNet]'s answer applied in place on the shaded CFA [destination]. */
        private fun guidedHighlights(
            raw: GpuRawAmazeInput, guide: HighlightNet.Guide, codes: GlTexture, gains: GlTexture, black: FloatArray,
            active: IntRectSnapshot, balance: FloatArray, destination: GlTexture
        ) {
            val field = texture(guide.width, guide.height, GLES30.GL_RGBA32F)
            try {
                field.uploadRgba32f(guide.rgba, uploadBuffers)
                val model = raw.lensShading
                BoundProgram(programs.get("raw/highlight_net.glsl")).apply {
                    unsignedSampler("u_raw", codes)
                    sampler("u_lens", gains)
                    sampler("u_guide", field)
                    ivec2("u_guide_size", guide.width, guide.height)
                    float("u_block", guide.block.toFloat())
                    ivec2("u_size", raw.width, raw.height)
                    ivec2("u_sensor_origin", raw.sensorCropLeft, raw.sensorCropTop)
                    ivec4("u_fc", cfaUniform)
                    vec4("u_black", black)
                    float("u_white", raw.normalization.whiteLevel)
                    ivec2("u_lens_size", model?.columns ?: 1, model?.rows ?: 1)
                    ivec4("u_active", intArrayOf(active.left, active.top, active.right, active.bottom))
                    integer("u_apply_lens", if (model != null && !model.alreadyApplied) 1 else 0)
                    vec3("u_balance", balance)
                    imageReadWrite(0, destination, GLES30.GL_R32F)
                    dispatch(raw.width, raw.height)
                }
            } finally {
                releaseTexture(field)
            }
        }

        /**
         * Opposed highlights in place on the shaded CFA [destination], straight from the sensor
         * [codes]: no CPU float plane (the CPU path ran a 50 MP frame out of Java heap).
         */
        private fun opposedRaw(
            raw: GpuRawAmazeInput, codes: GlTexture, gains: GlTexture, black: FloatArray,
            active: IntRectSnapshot, balance: FloatArray, destination: GlTexture
        ) {
            val started = System.nanoTime()
            val w = raw.width; val h = raw.height
            val mw = w / 3; val mh = h / 3
            if (mw < 7 || mh < 7) return
            val segs = (w + OPPOSED_SEGMENT - 1) / OPPOSED_SEGMENT
            val mask = texture(mw, mh, GLES30.GL_R32UI)
            val dilated = texture(mw, mh, GLES30.GL_R32UI)
            val seg = texture(segs * 3, h, GLES30.GL_RGBA32F)
            val ssbo = IntArray(1)
            GLES31.glGenBuffers(1, ssbo, 0)
            try {
                GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbo[0])
                GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, (h * 12 + 4) * 4, null, GLES31.GL_DYNAMIC_COPY)
                GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbo[0])
                val model = raw.lensShading
                fun pass(mode: Int, chroma: FloatArray, roi: IntArray, gx: Int, gy: Int) =
                    BoundProgram(programs.get("raw/opposed.glsl")).apply {
                        unsignedSampler("u_raw", codes)
                        sampler("u_lens", gains)
                        sampler("u_seg", seg)
                        ivec2("u_size", w, h)
                        ivec2("u_sensor_origin", raw.sensorCropLeft, raw.sensorCropTop)
                        ivec4("u_fc", cfaUniform)
                        vec4("u_black", black)
                        float("u_white", raw.normalization.whiteLevel)
                        ivec2("u_lens_size", model?.columns ?: 1, model?.rows ?: 1)
                        ivec4("u_active", intArrayOf(active.left, active.top, active.right, active.bottom))
                        integer("u_apply_lens", if (model != null && !model.alreadyApplied) 1 else 0)
                        integer("u_mode", mode)
                        vec3("u_balance", balance)
                        vec3("u_chroma", chroma)
                        ivec4("u_roi", roi)
                        imageReadWrite(0, destination, GLES30.GL_R32F)
                        imageReadWrite(1, mask, GLES30.GL_R32UI)
                        imageReadWrite(2, dilated, GLES30.GL_R32UI)
                        image(3, seg, GLES30.GL_RGBA32F)
                        dispatch(gx, gy)
                    }
                val none = IntArray(4)
                pass(0, FloatArray(3), none, mw, mh)
                pass(1, FloatArray(3), none, mw, mh)
                pass(2, FloatArray(3), none, segs, h)
                pass(3, FloatArray(3), none, 1, h)
                // Reduce + rebuild stay on the GPU: no readback stall, so the CPU queues AMaZE
                // while these run (the map waited ~170-225 ms at 50 MP).
                GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
                pass(5, FloatArray(3), none, 1, 1)
                GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
                pass(6, FloatArray(3), intArrayOf(0, 0, w, h), w, h)
                GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
                if (AmazeProfiler.enabled) GLES31.glFinish()
                android.util.Log.i("RawLensDevelop", "Opposed GPU ${w}x$h queued " +
                    "${(System.nanoTime() - started) / 1_000_000}ms")
            } finally {
                GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, 0)
                GlDelete.buffers(1, ssbo, 0)
                releaseTexture(seg)
                releaseTexture(dilated)
                releaseTexture(mask)
            }
        }

        fun run() {
            if (input is QuadInput) {
                runQuad(input.frame)
                return
            }
            if (networkRaw != null) arrayOf(hgfRgb, networkTile, networkLens)
            else if (hgf) arrayOf(hgfA, hgfB, hgfRgb) else prepareTileScratch()
            val source = inputTexture
            for (tileY in 0 until ceilDiv(input.height, AmazePipelineContract.TILE)) {
                for (tileX in 0 until ceilDiv(input.width, AmazePipelineContract.TILE)) {
                    if (networkRaw != null) runNetworkTile(networkRaw, tileX * AmazePipelineContract.TILE, tileY * AmazePipelineContract.TILE, source)
                    else if (hgf) runHgfTile(tileX * AmazePipelineContract.TILE, tileY * AmazePipelineContract.TILE, source)
                    else runTile(tileX * AmazePipelineContract.TILE, tileY * AmazePipelineContract.TILE, source)
                    // One GPU submission per tile. Unflushed, the whole frame (12 tiles x ~20
                    // passes at 12 MP) reaches KGSL as one command at the first fence; on
                    // Adreno 610 that ran >2 s, tripped the GPU fault ("IOCTL_KGSL_GPU_COMMAND
                    // failed: errno 35") and lost the context. glFlush does not block; PowerVR waits here.
                    GlDelete.submit()
                }
            }
            // The fused output is read back via FBO/glReadPixels. Make the tile image stores
            // visible to the framebuffer path explicitly, mirroring the unfused AgX pass, rather
            // than relying on the readback to imply the barrier.
            GLES31.glMemoryBarrier(
                GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_FRAMEBUFFER_BARRIER_BIT
            )
        }

        private fun runQuad(frame: QuadBayerFrame) {
            val green = texture(input.width, input.height, GLES30.GL_R32F)
            fun bind(asset: String) = BoundProgram(programs.get(asset)).apply {
                sampler("u_raw", inputTexture)
                ivec2("u_size", input.width, input.height)
                ivec2("u_origin", frame.samples.sensorCropLeft, frame.samples.sensorCropTop)
                ivec4("u_fc", cfaUniform)
                vec3("u_balance", demosaicBalance)
            }
            bind("quad/green.glsl").apply {
                image(0, green, GLES30.GL_R32F)
                dispatch(input.width, input.height)
            }
            bind("quad/color.glsl").apply {
                sampler("u_green", green)
                mat3("u_camera_to_acescg", demosaicCameraToAcescg)
                vec3("u_camera_white_normalized", demosaicCameraWhiteNormalized)
                image(0, requireNotNull(rawOutput), GLES30.GL_RGBA16F)
                dispatch(input.width, input.height)
            }
        }

        fun releaseIntermediates() {
            textures.filter { it !== output && it !== gainmapOutput }.asReversed().forEach(::releaseTexture)
        }

        /**
         * Allocates the whole tile working set before the first dispatch (the pre-quad-bayer
         * order): texture allocation binds the new texture to the active sampler unit, so it must
         * never interleave with passes that have samplers bound. Deferred sampler binding in
         * [BoundProgram] already makes mid-pass allocation harmless; this additionally keeps the
         * ~110 MB commit out of the dispatch stream. Pool hits make it free on warm frames, and the
         * Quad-Bayer graph never calls it, so it still allocates no AMaZE scratch.
         */
        private fun prepareTileScratch() {
            arrayOf(cfa, grad, slotB, slotC, slotD, half0, half1, nyq2, rbpm, pmrbint)
        }

        private val hgfA by lazy { texture(HGF_CELLS, HGF_CELLS, GLES30.GL_RGBA16F, HGF_LAYERS + 1) }
        private val hgfB by lazy { texture(HGF_CELLS, HGF_CELLS, GLES30.GL_RGBA16F, HGF_LAYERS) }
        private val hgfRgb by lazy { texture(2 * HGF_CELLS, 2 * HGF_CELLS, GLES30.GL_RGBA16F) }

        private val networkTile by lazy {
            val side = AmazePipelineContract.TILE + 2 * NETWORK_HALO
            texture(minOf(side, input.width), minOf(side, input.height), GLES30.GL_R32UI)
        }
        private val networkLens by lazy {
            val model = networkRaw?.lensShading
            texture(model?.columns ?: 1, model?.rows ?: 1, GLES30.GL_RGBA32F).also {
                it.uploadRgba32f(model?.gains ?: floatArrayOf(1f, 1f, 1f, 1f), uploadBuffers)
            }
        }

        /** One tile of the RGB the network already made (one-step HGF-U): upload, lens shading, highlights, final pass. */
        private fun runNetworkTile(raw: GpuRawAmazeInput, originX: Int, originY: Int, source: GlTexture) {
            val tileWidth = minOf(AmazePipelineContract.TILE, input.width - originX)
            val tileHeight = minOf(AmazePipelineContract.TILE, input.height - originY)
            // The window slides inwards at the right and bottom edge, so the upload always fills the texture.
            val left = (originX - NETWORK_HALO).coerceIn(0, input.width - networkTile.width)
            val top = (originY - NETWORK_HALO).coerceIn(0, input.height - networkTile.height)
            networkTile.uploadR32ui(requireNotNull(raw.networkRgb), raw.layout.width, raw.crop.left + left, raw.crop.top + top)
            val model = raw.lensShading
            val active = model?.activeArray ?: IntRectSnapshot(0, 0, 1, 1)
            BoundProgram(programs.get("raw/network_rgb.glsl")).apply {
                unsignedSampler("u_rgb", networkTile)
                sampler("u_cfa", source)
                sampler("u_lens", networkLens)
                ivec2("u_size", input.width, input.height)
                ivec2("u_window", tileWidth + 2 * NETWORK_HALO, tileHeight + 2 * NETWORK_HALO)
                ivec2("u_origin", originX - NETWORK_HALO, originY - NETWORK_HALO)
                ivec2("u_upload", left, top)
                ivec2("u_sensor_origin", raw.sensorCropLeft, raw.sensorCropTop)
                ivec4("u_fc", cfaUniform)
                ivec2("u_lens_size", model?.columns ?: 1, model?.rows ?: 1)
                ivec4("u_active", intArrayOf(active.left, active.top, active.right, active.bottom))
                integer("u_apply_lens", if (model != null && !model.alreadyApplied) 1 else 0)
                integer("u_rebuilt", if (raw.opposedBalance != null) 1 else 0)
                vec3("u_balance", demosaicBalance)
                image(0, hgfRgb, GLES30.GL_RGBA16F)
                dispatch(tileWidth + 2 * NETWORK_HALO, tileHeight + 2 * NETWORK_HALO)
            }
            runFinal(originX, originY, tileWidth, tileHeight, NETWORK_HALO, NETWORK_HALO)
        }

        /**
         * One tile through the HGF network: RAW -> head -> blocks (A/B ping-pong) -> RGB window ->
         * the shared final pass. Cells must start on red, so the window moves by the CFA phase.
         */
        private fun runHgfTile(originX: Int, originY: Int, source: GlTexture) {
            val tileWidth = minOf(AmazePipelineContract.TILE, input.width - originX)
            val tileHeight = minOf(AmazePipelineContract.TILE, input.height - originY)
            val red = cfaUniform.indexOf(0)
            val innerX = HGF_HALO - (red and 1)
            val innerY = HGF_HALO - (red shr 1)
            val cellsX = ceilDiv(tileWidth + 2 * HGF_HALO, 2)
            val cellsY = ceilDiv(tileHeight + 2 * HGF_HALO, 2)
            fun hgfPass(name: String, output: GlTexture, block: BoundProgram.() -> Unit) = timed("${hgfChoice.assetDir}/$name.glsl") {
                BoundProgram(programs.get("${hgfChoice.assetDir}/$name.glsl")).apply {
                    ivec2("u_size", cellsX, cellsY)
                    block()
                    image(0, output, GLES30.GL_RGBA16F)
                    dispatch(cellsX, cellsY)
                }
            }
            hgfPass("head", hgfA) {
                sampler("u_raw", source)
                ivec2("u_raw_size", input.width, input.height)
                ivec2("u_origin", originX - innerX, originY - innerY)
                vec3("u_balance", demosaicBalance)
                noise(hgfChoice.noise)
            }
            repeat(HGF_BLOCKS) { k ->
                hgfPass("block$k", if (k % 2 == 0) hgfB else hgfA) { sampler("u_src", if (k % 2 == 0) hgfA else hgfB) }
            }
            hgfPass("tail", hgfRgb) { sampler("u_src", hgfA); noise(hgfChoice.noise) }
            runFinal(originX, originY, tileWidth, tileHeight, innerX, innerY)
        }

        private fun runTile(originX: Int, originY: Int, source: GlTexture) {
            val tileWidth = minOf(AmazePipelineContract.TILE, input.width - originX)
            val tileHeight = minOf(AmazePipelineContract.TILE, input.height - originY)
            pass("amaze/pad.glsl") {
                sampler("u_in", source)
                ivec2("u_insize", input.width, input.height)
                ivec4("u_fc", cfaUniform)
                vec3("u_demosaic_balance", demosaicBalance)
                ivec2(
                    "u_off",
                    originX - AmazePipelineContract.BORDER - AmazePipelineContract.PAD,
                    originY - AmazePipelineContract.BORDER - AmazePipelineContract.PAD
                )
                image(0, cfa, GLES30.GL_R32F)
                dispatch(window, window)
            }
            pass("amaze/gradcd.glsl") {
                sampler("u_cfa", cfa)
                image(0, grad, vecFormat)
                image(1, cdA, vecFormat)
                image(2, cdB, vecFormat)
                dispatch(window, window)
            }
            val half = window / 2
            pass("amaze/bound.glsl") {
                sampler("u_cda", cdA); sampler("u_cfa", cfa); sampler("u_cdb", cdB)
                image(0, cd2, vecFormat); dispatch(window, window)
            }
            pass("amaze/hvwt.glsl") {
                sampler("u_cd2", cd2); sampler("u_grad", grad)
                image(0, hvwt, GLES30.GL_R32F); image(1, nyqTest, GLES30.GL_R32F)
                dispatch(half, window)
            }
            pass("amaze/nyq2.glsl") {
                sampler("u_nyqtest", nyqTest); image(0, nyq2, GLES30.GL_R32F)
                dispatch(half, window)
            }
            pass("amaze/area.glsl") {
                sampler("u_cfa", cfa); sampler("u_nyq2", nyq2); sampler("u_hvwt", hvwt)
                image(0, hvwt2, GLES30.GL_R32F); dispatch(half, window)
            }
            pass("amaze/green.glsl") {
                sampler("u_cfa", cfa); sampler("u_hvwt", hvwt2); sampler("u_cd2", cd2)
                sampler("u_nyq2", nyq2); image(0, greenD, vecFormat)
                image(1, hvwt3, GLES30.GL_R32F); dispatch(window, window)
            }
            pass("amaze/nyqref.glsl") {
                sampler("u_cfa", cfa); sampler("u_gd", greenD); sampler("u_cd2", cd2)
                sampler("u_nyq2", nyq2); image(0, greenD2, vecFormat)
                dispatch(window, window)
            }
            pass("amaze/rbpm.glsl") {
                sampler("u_cfa", cfa); image(0, rbpm, vecFormat)
                dispatch(half, window)
            }
            pass("amaze/pmrbint.glsl") {
                sampler("u_cfa", cfa); sampler("u_rbpm", rbpm)
                image(0, pmrbint, vecFormat); dispatch(half, window)
            }
            pass("amaze/gcorr.glsl") {
                sampler("u_pmrbint", pmrbint); sampler("u_gd2", greenD2); sampler("u_hvwt", hvwt3)
                sampler("u_grad", grad); sampler("u_cfa", cfa)
                image(0, greenD3, vecFormat); dispatch(window, window)
            }
            pass("amaze/chroma.glsl") {
                sampler("u_gd3", greenD3); image(0, dgrb01, vecFormat)
                dispatch(window, window)
            }
            runFinal(originX, originY, tileWidth, tileHeight,
                AmazePipelineContract.PAD + AmazePipelineContract.BORDER, AmazePipelineContract.PAD + AmazePipelineContract.BORDER)
        }

        /** Cleanup, highlight blend, colour and (fused) display output; HGF feeds it finished RGB. */
        private fun runFinal(originX: Int, originY: Int, tileWidth: Int, tileHeight: Int, innerX: Int, innerY: Int) {
            val finalAsset = if (fusedSettings == null) "amaze/final.glsl" else "amaze/final_display.glsl"
            val finalProgram = BoundProgram(programs.get(finalAsset, fusedSettings?.toneMapper, rgbInput = hgf || networkRaw != null)).apply {
                if (!hgf && networkRaw == null) ivec4("u_fc", cfaUniform)
                mat3("u_camera_to_acescg", demosaicCameraToAcescg)
                vec3("u_camera_white_normalized", demosaicCameraWhiteNormalized)
                vec2("u_white_window", whiteWindow)
                integer("u_fc_median", if (chromaCleanup.falseColorSuppression) 1 else 0)
                float("u_defringe", chromaCleanup.defringeStrength)
                if (fusedSettings == null) {
                    integer("u_camera_linear", if (cameraLinear) 1 else 0)
                }
                vec3(
                    "u_demosaic_unbalance",
                    FloatArray(3) { 1f / demosaicBalance[it].coerceAtLeast(1e-6f) }
                )
                ivec2("u_inner", innerX, innerY)
                ivec2("u_outsize", tileWidth, tileHeight)
                ivec2("u_outoff", originX, originY)
                if (hgf || networkRaw != null) sampler("u_chroma", hgfRgb) else { sampler("u_chroma", dgrb01); sampler("u_hvwt", hvwt3) }
                sampler("u_luma", lumaTexture); sampler("u_lens", lumaLens)
                lumaUniforms.bind(id)
            }
            if (fusedSettings == null) {
                finalProgram.image(0, requireNotNull(rawOutput), GLES30.GL_RGBA16F)
            } else {
                val settings = requireNotNull(fusedSettings)
                // Declared but unused in final_display.glsl: Adreno strips it
                // (OnePlus 13 2.4.67 every save failed), Mali keeps it.
                finalProgram.ivec2Optional("u_output_size", input.width, input.height)
                finalProgram.integer("u_display_p3", if (settings.displayP3) 1 else 0)
                finalProgram.integer("u_basic", settings.toneMapper.shaderMode)
                finalProgram.toneLook = ToneLook.values(settings)
                programs.bindPhotoLut(finalProgram.id, settings.photoLut)
                finalProgram.float("u_agx_purity_boost", settings.agxPurityBoost)
                finalProgram.integer("u_agx_punchy", if (settings.agxLook == AgxLook.PUNCHY) 1 else 0)
                finalProgram.float("u_agx_contrast", settings.agxContrast)
                finalProgram.float("u_agx_saturation", settings.agxSaturation)
                finalProgram.float("u_agx_hue_preservation", settings.agxHuePreservation)
                finalProgram.float("u_agx_shadow_ev", settings.effectiveAgxShadowEv)
                finalProgram.float("u_agx_highlight_ev", settings.agxHighlightEv)
                finalProgram.float("u_agx_gamut_compression", settings.agxGamutCompression)
                finalProgram.float("u_highlight_shoulder", settings.resolvedForPlatform().highlightShoulder)
                finalProgram.vec2("u_camera_tone", floatArrayOf(settings.shadowLift, settings.highlightRecovery))
                // RAWR-parity gain-map encode (declarations arrive via the
                // agx_output import slice of agx_srgb8.glsl).
                val resolvedFused = settings.resolvedForPlatform()
                finalProgram.float("u_hdr_exposure", resolvedFused.hdrExposure)
                finalProgram.float("u_gainmap_min_log2", resolvedFused.gainMapMinLog2)
                finalProgram.float("u_gainmap_max_log2", resolvedFused.gainMapMaxLog2)
                finalProgram.float("u_gainmap_gamma", resolvedFused.gainmapGamma)
                finalProgram.float("u_gainmap_offset_sdr", resolvedFused.gainmapOffsetSdr)
                finalProgram.float("u_gainmap_offset_hdr", resolvedFused.gainmapOffsetHdr)
                finalProgram.float("u_sat_protect", resolvedFused.satProtect)
                finalProgram.integer("u_multi_channel", if (resolvedFused.multiChannelMap) 1 else 0)
                finalProgram.integer("u_write_gainmap", if (gainmapOutput != null) 1 else 0)
                finalProgram.image(0, requireNotNull(encodedOutput), GLES30.GL_RGBA8)
                (gainmapOutput ?: unusedGainmap)?.let { finalProgram.image(1, it, GLES30.GL_RGBA8) }
            }
            timed(finalAsset) { finalProgram.dispatch(tileWidth, tileHeight) }
        }

        private inline fun timed(asset: String, block: () -> Unit) {
            if (!AmazeProfiler.enabled) return block()
            GLES31.glFinish()
            val t0 = System.nanoTime()
            block()
            GLES31.glFinish()
            AmazeProfiler.add(asset, (System.nanoTime() - t0) / 1e6)
        }

        private inline fun pass(
            asset: String,
            block: BoundProgram.() -> Unit
        ) {
            val bound = BoundProgram(programs.get(asset))
            val uniforms = AmazePipelineContract.uniformsFor(asset)
            if (AmazeUniform.SIZE in uniforms) bound.ivec2("u_size", window, window)
            if (AmazeUniform.CFA_PHASE in uniforms) bound.ivec4("u_fc", cfaUniform)
            // u_clip lives in the balanced working basis (pad.glsl already
            // applied demosaicBalance), so the RT clip_pt semantics need the
            // balance minimum folded in — see balancedClipPoint. Binding the
            // raw clipPoint here disables the highlight guards for
            // single-channel clipping (purple highlight halos).
            if (AmazeUniform.CLIP_POINT in uniforms) {
                bound.float(
                    "u_clip",
                    AmazePipelineContract.balancedClipPoint(clipPoint, demosaicBalance)
                )
            }
            timed(asset) { bound.block() }
        }

        private fun scalar() = texture(window, window, GLES30.GL_R32F)
        // PhotonCamera vulkan-branch idea: RGBA intermediates in half precision halve the
        // bandwidth that bounds these passes (debug.rawlens.amazef16 1).
        private val vecFormat = if (AMAZE_F16) GLES30.GL_RGBA16F else GLES30.GL_RGBA32F
        private fun vector() = texture(window, window, vecFormat)
        private fun halfScalar() = texture(window / 2, window, GLES30.GL_R32F)
        private fun halfVector() = texture(window / 2, window, vecFormat)
        private fun texture(width: Int, height: Int, format: Int, layers: Int = 1): GlTexture =
            texturePool.acquire(width, height, format, layers).also(textures::add)

        private fun releaseTexture(texture: GlTexture) {
            if (textures.remove(texture)) texturePool.release(texture)
        }

        override fun close() {
            textures.asReversed().toList().forEach(::releaseTexture)
        }

        private inner class BoundProgram(val id: Int) {
            private var toneMode: Int? = null
            var toneLook: FloatArray = ToneLook.DEFAULT
            private val pendingSamplers = ArrayList<Pair<String, GlTexture>>(4)

            init {
                GLES31.glUseProgram(id)
            }

            fun sampler(name: String, texture: GlTexture) {
                // Recorded, not bound: texture arguments evaluated later in this pass (notably
                // image() targets) may lazily allocate, and allocation binds the new texture to
                // the active unit — binding here would let such an allocation silently rebind this
                // sampler to uninitialized memory. All samplers bind at dispatch(), in call order.
                pendingSamplers += name to texture
            }

            fun unsignedSampler(name: String, texture: GlTexture) = sampler(name, texture)

            fun image(unit: Int, texture: GlTexture, format: Int) {
                GLES31.glBindImageTexture(unit, texture.id, 0, texture.layers > 1, 0, GLES31.GL_WRITE_ONLY, format)
            }

            fun imageRead(unit: Int, texture: GlTexture, format: Int) {
                GLES31.glBindImageTexture(unit, texture.id, 0, false, 0, GLES31.GL_READ_ONLY, format)
            }

            fun imageReadWrite(unit: Int, texture: GlTexture, format: Int) {
                GLES31.glBindImageTexture(unit, texture.id, 0, false, 0, GLES31.GL_READ_WRITE, format)
            }

            fun ivec2(name: String, x: Int, y: Int) = GLES31.glUniform2i(location(name), x, y)
            /** For uniforms a driver may optimise away: a missing location is a no-op. */
            fun ivec2Optional(name: String, x: Int, y: Int) {
                val loc = GLES31.glGetUniformLocation(id, name)
                if (loc >= 0) GLES31.glUniform2i(loc, x, y)
            }
            fun ivec4(name: String, values: IntArray) =
                GLES31.glUniform4i(location(name), values[0], values[1], values[2], values[3])
            fun float(name: String, value: Float) = GLES31.glUniform1f(location(name), value)
            fun integer(name: String, value: Int) {
                GLES31.glUniform1i(location(name), value)
                if (name == "u_basic") toneMode = value
            }
            fun vec4(name: String, values: FloatArray) =
                GLES31.glUniform4f(location(name), values[0], values[1], values[2], values[3])
            fun vec3(name: String, values: FloatArray) =
                GLES31.glUniform3f(location(name), values[0], values[1], values[2])
            fun vec2(name: String, values: FloatArray) =
                GLES31.glUniform2f(location(name), values[0], values[1])
            /** The clean HGF set ignores the noise input (zero weights), and drivers then remove the uniform. */
            fun noise(values: FloatArray) {
                val at = GLES31.glGetUniformLocation(id, "u_noise")
                if (at >= 0) GLES31.glUniform2f(at, values[0], values[1])
            }
            fun mat3(name: String, columnMajor: FloatArray) =
                GLES31.glUniformMatrix3fv(location(name), 1, false, columnMajor, 0)

            fun dispatch(width: Int, height: Int) {
                // Bind samplers last, after every texture argument (and its lazy allocation) has
                // settled, so no allocation in this pass can disturb sampler bindings.
                pendingSamplers.forEachIndexed { unit, (name, texture) ->
                    GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + unit)
                    GLES31.glBindTexture(texture.target, texture.id)
                    GLES31.glUniform1i(location(name), unit)
                }
                toneMode?.let { programs.bindAces2(id, it, toneLook) }
                GLES31.glDispatchCompute(
                    ceilDiv(width, AmazePipelineContract.LOCAL_SIZE_X),
                    ceilDiv(height, AmazePipelineContract.LOCAL_SIZE_Y),
                    1
                )
                GLES31.glMemoryBarrier(
                    GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_TEXTURE_FETCH_BARRIER_BIT
                )
            }

            private fun location(name: String): Int = GLES31.glGetUniformLocation(id, name).also {
                check(it >= 0 || PhotoToneMapper.ownsUniform(name)) { "AMaZE shader uniform '$name' is missing" }
            }
        }

        private fun ceilDiv(value: Int, divisor: Int): Int = (value + divisor - 1) / divisor
    }

    internal class ProgramCache(private val context: Context, private val slicedDispatch: Boolean = false) : Closeable {
        private val aces2 = Aces2Gl()
        private val photoLut = PhotoLutGl()
        fun bindPhotoLut(id: Int, lut: PhotoLutLook?) = photoLut.bind(id, lut)
        fun bindAces2(id: Int, mode: Int, look: FloatArray) = aces2.bind(id, mode, look)
        private val programs = LinkedHashMap<String, Int>()
        private val common by lazy { read("shaders/utils/import_amaze.glsl") }
        private val lumaCommon by lazy { read("shaders/amaze/luma.glsl") }
        private val cleanupCommon by lazy { read("shaders/amaze/cleanup.glsl") }
        private val agxOutputCommon by lazy {
            val source = read("shaders/display/agx_srgb8.glsl").replace("// PHOTO_CUBE", PhotoLutGl.glsl)
            source.substring(
                source.indexOf("uniform highp int u_basic;").also { check(it >= 0) },
                source.indexOf("void main()").also { check(it >= 0) }
            )
        }

        /** [mapper]: for shaders with the display transform, build only that one. */
        fun get(asset: String, mapper: PhotoToneMapper? = null, rgbInput: Boolean = false): Int = programs.getOrPut(
            (if (mapper == null) asset else "$asset@$mapper") + if (rgbInput) "@rgb" else ""
        ) {
            val body = (if (rgbInput) "#define RGB_INPUT\n" else "").plus(read("shaders/$asset"))
                .replace("#import amaze", common)
                .replace("#import quad", if ("quad/" in asset) read("shaders/quad/common.glsl") else "")
                .replace("#import agx_output", agxOutputCommon)
                .replace("#import cleanup", cleanupCommon)
                .replace("#import luma", lumaCommon)
                .let { mapper?.specialize(it) ?: it }
            val sized = if (AMAZE_F16 && asset.startsWith("amaze/")) body.replace("rgba32f", "rgba16f") else body
            val source = if (sized.startsWith("#version")) sized else "#version 310 es\n$sized"
            compile(if (slicedDispatch) GpuScheduling.shaderSource(source) else source, asset)
        }.also(GLES31::glUseProgram)

        private fun read(path: String): String =
            context.assets.open(path).bufferedReader().use { it.readText().replace("// SIGMOID_FUNCTIONS", CameraToneBalance.glsl + "\n" + SigmoidDisplayTransform.glsl + "\n" + Aces2DisplayTransform.glsl) }

        private fun compile(source: String, name: String): Int {
            val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
            check(shader != 0) { "Could not allocate compute shader for $name" }
            GLES31.glShaderSource(shader, source)
            GLES31.glCompileShader(shader)
            val status = IntArray(1)
            GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES31.glGetShaderInfoLog(shader)
                GLES31.glDeleteShader(shader)
                error("AMaZE shader compile failed for $name: $log")
            }
            val program = GLES31.glCreateProgram()
            GLES31.glAttachShader(program, shader)
            GLES31.glLinkProgram(program)
            GLES31.glDeleteShader(shader)
            GLES31.glGetProgramiv(program, GLES31.GL_LINK_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES31.glGetProgramInfoLog(program)
                GLES31.glDeleteProgram(program)
                error("AMaZE shader link failed for $name: $log")
            }
            MemoryLeakDiagnostics.glProgramAllocated()
            return program
        }

        override fun close() {
            aces2.close()
            photoLut.close()
            programs.values.forEach {
                GLES31.glDeleteProgram(it)
                MemoryLeakDiagnostics.glProgramReleased()
            }
            programs.clear()
        }
    }

    internal class GlTexture(
        val width: Int,
        val height: Int,
        val internalFormat: Int,
        val layers: Int = 1
    ) : Closeable {
        val target: Int = if (layers > 1) GLES30.GL_TEXTURE_2D_ARRAY else GLES20.GL_TEXTURE_2D
        val byteSize: Long = width.toLong() * height * layers * when (internalFormat) {
            GLES30.GL_R32F -> 4L
            GLES30.GL_R32UI -> 4L
            GLES30.GL_RGBA16F -> 8L
            GLES30.GL_RGBA32F -> 16L
            GLES30.GL_R16UI -> 2L
            GLES30.GL_R16F -> 2L
            GLES30.GL_RGBA8 -> 4L
            else -> error("Unsupported pooled texture format 0x${internalFormat.toString(16)}")
        }
        val id: Int = IntArray(1).also { GLES31.glGenTextures(1, it, 0) }[0]
        private var closed = false

        init {
            check(id != 0) { "Could not allocate AMaZE texture" }
            GLES31.glBindTexture(target, id)
            GLES31.glTexParameteri(target, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
            GLES31.glTexParameteri(target, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
            GLES31.glTexParameteri(target, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
            GLES31.glTexParameteri(target, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
            if (layers > 1) GLES30.glTexStorage3D(target, 1, internalFormat, width, height, layers)
            else GLES31.glTexStorage2D(target, 1, internalFormat, width, height)
            checkGl("texture allocation")
            MemoryLeakDiagnostics.glTextureAllocated(byteSize)
        }

        fun uploadR32f(values: FloatArray, uploads: UploadBuffers) {
            require(internalFormat == GLES30.GL_R32F && values.size == width * height)
            val buffer = uploads.floats(values.size)
            buffer.put(values).flip()
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
            GLES31.glTexSubImage2D(
                GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height,
                GLES31.GL_RED, GLES31.GL_FLOAT, buffer
            )
            checkGl("CFA upload")
        }

        fun uploadRgba16f(source: ByteBuffer) {
            require(internalFormat == GLES30.GL_RGBA16F && source.remaining() >= width * height * 8)
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
            GLES31.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 2)
            try {
                GLES31.glTexSubImage2D(
                    GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height,
                    GLES31.GL_RGBA, GLES31.GL_HALF_FLOAT, source
                )
            } finally {
                GLES31.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
            }
            checkGl("RGBA16F upload")
        }

        /** Window of a tight plane of 32-bit words with [stride] words per row. */
        fun uploadR32ui(source: ByteBuffer, stride: Int, left: Int, top: Int) {
            require(internalFormat == GLES30.GL_R32UI && left >= 0 && top >= 0 && left + width <= stride)
            val input = source.duplicate().order(ByteOrder.nativeOrder())
            input.position((top * stride + left) * 4)
            require(input.remaining() >= ((height - 1) * stride + width) * 4) { "Network RGB is truncated" }
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
            GLES31.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, stride)
            try {
                GLES31.glTexSubImage2D(GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height,
                    GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_INT, input)
            } finally {
                GLES31.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, 0)
            }
            checkGl("network RGB upload")
        }

        /** Crop of a half-float plane with [stride] values per row. */
        fun uploadR16f(source: ByteBuffer, stride: Int, left: Int, top: Int) {
            require(internalFormat == GLES30.GL_R16F && left >= 0 && top >= 0 && left + width <= stride)
            val input = source.duplicate().order(ByteOrder.nativeOrder())
            input.position((top * stride + left) * 2)
            require(input.remaining() >= ((height - 1) * stride + width) * 2) { "Luma residual is truncated" }
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
            GLES31.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 2)
            GLES31.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, stride)
            try {
                GLES31.glTexSubImage2D(GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height,
                    GLES30.GL_RED, GLES30.GL_HALF_FLOAT, input)
            } finally {
                GLES31.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, 0)
                GLES31.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
            }
            checkGl("luma residual upload")
        }

        fun uploadRgba32f(values: FloatArray, uploads: UploadBuffers) {
            require(internalFormat == GLES30.GL_RGBA32F && values.size == width * height * 4)
            val buffer = uploads.floats(values.size)
            buffer.put(values).flip()
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
            GLES31.glTexSubImage2D(
                GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height,
                GLES31.GL_RGBA, GLES31.GL_FLOAT, buffer
            )
            checkGl("lens-shading map upload")
        }

        fun uploadRaw16(source: ByteBuffer, layout: RawPlaneLayout, crop: RawCrop) {
            require(internalFormat == GLES30.GL_R16UI && width == crop.width && height == crop.height)
            val input = source.duplicate().order(ByteOrder.nativeOrder())
            val origin = input.position()
            val offset = origin + crop.top * layout.rowStride + crop.left * layout.pixelStride
            val lastByte = offset.toLong() +
                (crop.height - 1).toLong() * layout.rowStride +
                (crop.width - 1).toLong() * layout.pixelStride + Short.SIZE_BYTES
            require(lastByte <= input.limit().toLong()) { "RAW_SENSOR buffer is truncated" }
            input.position(offset)
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
            GLES31.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 2)
            GLES31.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, layout.rowStride / Short.SIZE_BYTES)
            try {
                GLES31.glTexSubImage2D(
                    GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height,
                    GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_SHORT, input
                )
            } finally {
                GLES31.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, 0)
                GLES31.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
            }
            checkGl("packed RAW upload")
        }

        override fun close() {
            if (closed) return
            closed = true
            GlDelete.textures(1, intArrayOf(id), 0)
            MemoryLeakDiagnostics.glTextureReleased(byteSize)
        }
    }

    /** Retains only AMaZE's resolution-independent tile scratch; full-frame textures never linger. */
    private class TexturePool(private val maxRetainedBytes: Long) : Closeable {
        private val available = ArrayList<GlTexture>()
        var retainedBytes: Long = 0L
            private set
        var hits: Long = 0L
            private set
        var misses: Long = 0L
            private set

        fun acquire(width: Int, height: Int, format: Int, layers: Int = 1): GlTexture {
            val index = available.indexOfFirst {
                it.width == width && it.height == height && it.internalFormat == format && it.layers == layers
            }
            if (index >= 0) {
                hits++
                return available.removeAt(index).also { retainedBytes -= it.byteSize }
            }
            misses++
            return GlTexture(width, height, format, layers)
        }

        fun release(texture: GlTexture) {
            val fixedTileScratch = (texture.width == AmazePipelineContract.WINDOW ||
                texture.width == AmazePipelineContract.WINDOW / 2) &&
                texture.height == AmazePipelineContract.WINDOW &&
                (texture.internalFormat == GLES30.GL_R32F ||
                    texture.internalFormat == GLES30.GL_RGBA32F) ||
                texture.layers > 1
            if (fixedTileScratch && texture.byteSize <= maxRetainedBytes - retainedBytes) {
                available += texture
                retainedBytes += texture.byteSize
            } else {
                texture.close()
            }
        }

        override fun close() {
            available.asReversed().forEach(GlTexture::close)
            available.clear()
            retainedBytes = 0L
        }
    }

    internal class EglComputeContext : Closeable {
        private val display: EGLDisplay
        private val surface: EGLSurface
        private val context: EGLContext

        init {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            check(display != EGL14.EGL_NO_DISPLAY) { "No EGL display" }
            val versions = IntArray(2)
            check(EGL14.eglInitialize(display, versions, 0, versions, 1)) { "EGL initialization failed" }
            val config = chooseConfig(display)
            context = EGL14.eglCreateContext(
                display,
                config,
                EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE),
                0
            )
            check(context != EGL14.EGL_NO_CONTEXT) { "Could not create GLES 3 context" }
            surface = EGL14.eglCreatePbufferSurface(
                display,
                config,
                intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE),
                0
            )
            check(surface != EGL14.EGL_NO_SURFACE) { "Could not create EGL pbuffer" }
            makeCurrent()
            GlDelete.newContext()
            MemoryLeakDiagnostics.eglContextAllocated()
        }

        fun makeCurrent() {
            check(EGL14.eglMakeCurrent(display, surface, surface, context)) {
                "Could not make AMaZE EGL context current"
            }
        }

        private fun chooseConfig(display: EGLDisplay): EGLConfig {
            val attributes = intArrayOf(
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val count = IntArray(1)
            check(EGL14.eglChooseConfig(display, attributes, 0, configs, 0, 1, count, 0) && count[0] > 0) {
                "No EGL config supports GLES 3 pbuffer processing"
            }
            return checkNotNull(configs[0])
        }

        override fun close() {
            EGL14.eglMakeCurrent(
                display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT
            )
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
            MemoryLeakDiagnostics.eglContextReleased()
        }

        private companion object {
            const val EGL_OPENGL_ES3_BIT_KHR = 0x0040
        }
    }

    private companion object {
        const val DEFAULT_MAX_GPU_BYTES = 768L * 1024L * 1024L
        // Six R32F plus ten RGBA32F 1120² scratch textures total ~220 MB. They are released
        // when the camera closes/backgrounds; full-resolution sensor/output textures are excluded.
        const val MAX_RETAINED_TEXTURE_BYTES = 256L * 1024L * 1024L
        const val GAINMAP_DOWNSCALE = 4
        const val HUNG_RETRIES = 2
        const val LOG_TAG = "RawLensDevelop"
        val UNIT_WHITE = floatArrayOf(1f, 1f, 1f)
        val IDENTITY_MATRIX = floatArrayOf(
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
        )

        fun checkGl(operation: String) {
            val error = GLES31.glGetError()
            check(error == GLES31.GL_NO_ERROR) {
                "$operation failed with GLES error 0x${error.toString(16)}"
            }
        }
    }

    private class ProcessingSession(
        val egl: EglComputeContext,
        val programs: ProgramCache,
        val textures: TexturePool,
        val uploads: UploadBuffers
    )
}

/**
 * Opt-in per-pass AMaZE timing for device profiling tests: when [enabled],
 * every pass is bracketed by glFinish and its wall time is summed per shader
 * asset. Off in the app (no extra GPU syncs).
 */
internal object AmazeProfiler {
    @Volatile var enabled = false
    private val totals = LinkedHashMap<String, Double>()
    private val counts = LinkedHashMap<String, Int>()

    @Synchronized fun add(asset: String, ms: Double) {
        totals[asset] = (totals[asset] ?: 0.0) + ms
        counts[asset] = (counts[asset] ?: 0) + 1
    }

    @Synchronized fun reset() {
        totals.clear()
        counts.clear()
    }

    @Synchronized fun report(): String = totals.entries
        .sortedByDescending { it.value }
        .joinToString("; ") { "${it.key} ${"%.0f".format(it.value)}ms x${counts[it.key]}" }
}

/** Lens-shading map applied to direct-RAW RCD output, with the crop's sensor origin. */
internal class RgbLensShading(val model: LensShadingModel, val sensorLeft: Int, val sensorTop: Int)

/** Row segment of shaders/raw/opposed.glsl mode 2 (keep in sync with SEG). */
private const val OPPOSED_SEGMENT = 512

/**
 * HGF-U tile window (shaders/hgf and shaders/hgf_noisy, generated by tools/demosaic/hgf/gpu/gen_gles_u.py). Each pass reaches one
 * 2x2 cell: 9 cells, plus 2 px for the chroma cleanup and 1 px of CFA phase = 21 px of halo needed.
 */
private const val HGF_HALO = 24
private const val HGF_BLOCKS = 8
private const val NETWORK_HALO = 4  // the final pass reads 2 pixels around the tile
/** RGBA layers of one feature map; array A carries one more, the packed sqrt mosaic. */
private const val HGF_LAYERS = 7  // network width 28 / 4
private val HGF_CELLS = AmazePipelineContract.TILE / 2 + HGF_HALO

/** Vulkan RCD edge limit (VFVK_MAX_EDGE) and tile overlap for [Gles31AmazeProcessor] tiled RCD. */
private const val RCD_VULKAN_EDGE = 4096
/** Test hook: `setprop debug.rawlens.rcdtile N` forces smaller tiles (seam checks). */
private val RCD_MAX_EDGE: Int
    get() = runCatching {
        (Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
            .invoke(null, "debug.rawlens.rcdtile") as String).toInt()
    }.getOrNull()?.takeIf { it in 256..RCD_VULKAN_EDGE }?.and(1.inv()) ?: RCD_VULKAN_EDGE
private const val RCD_HALO = 32
/** A/B: `setprop debug.rawlens.rcdpipe 0` restores one CPU wait per RCD mode. */
private val RCD_PIPELINED: Boolean
    get() = runCatching {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
            .invoke(null, "debug.rawlens.rcdpipe") as String
    }.getOrNull() != "0"
/** A/B: `setprop debug.rawlens.rcdcopylens 0` shades in rcd_final (per neighbour fetch) again. */
private val RCD_COPY_LENS: Boolean
    get() = runCatching {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
            .invoke(null, "debug.rawlens.rcdcopylens") as String
    }.getOrNull() != "0"
private val AMAZE_F16: Boolean get() = AmazePipelineContract.HALF_VECTORS
