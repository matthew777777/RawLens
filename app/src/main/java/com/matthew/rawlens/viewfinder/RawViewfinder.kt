// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.media.Image
import android.opengl.EGL14
import android.opengl.EGLExt
import android.opengl.GLES20.*
import android.opengl.GLES30
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.AttributeSet
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/** Quad-sampling geometry for one viewfinder offer: even-aligned origin, even step. */
internal data class VfQuadGeometry(
    val left: Int,
    val top: Int,
    val width: Int,
    val height: Int,
    val step: Int
)

/** Geometry is expressed in the portrait-locked preview's coordinates, not handset orientation. */
internal object RawPreviewGeometry {
    fun sensorPoint(x: Float, y: Float, rotation: Int, mirrored: Boolean): Pair<Float, Float> {
        val u = if (mirrored) 1f - x else x
        return when (rotation) {
            90 -> y to 1f - u
            180 -> 1f - u to 1f - y
            270 -> 1f - y to u
            else -> u to y
        }
    }

    /**
     * Exact inverse of [sensorPoint]: normalized sensor coordinates back to
     * normalized view coordinates. Face boxes (sensor space) reach the overlay
     * through this so they land where a tap at the same spot would meter.
     */
    fun viewPoint(su: Float, sv: Float, rotation: Int, mirrored: Boolean): Pair<Float, Float> {
        fun unmirror(u: Float): Float = if (mirrored) 1f - u else u
        return when (rotation) {
            90 -> unmirror(1f - sv) to su
            180 -> unmirror(1f - su) to 1f - sv
            270 -> unmirror(sv) to 1f - su
            else -> unmirror(su) to sv
        }
    }

    fun channels(cfa: Int): IntArray = when (cfa) {
        0 -> intArrayOf(0, 1, 2, 3) // RGGB: R, Gr, Gb, B
        1 -> intArrayOf(1, 0, 3, 2) // GRBG
        2 -> intArrayOf(2, 3, 0, 1) // GBRG
        3 -> intArrayOf(3, 2, 1, 0) // BGGR
        else -> throw IllegalArgumentException("Unsupported Bayer layout $cfa")
    }

    /**
     * Quad grid covering [crop] (or the full frame) at roughly [longEdge] px:
     * the step is the smallest even integer holding the budget (2 minimum),
     * so output extents stay at or under the budget on every sensor size.
     * Steps in whole groups of 4 start on one too: the GPU then averages two quads
     * (samplesPairs), and must not switch that on and off while a zoom moves the crop.
     */
    fun quadGeometry(imageWidth: Int, imageHeight: Int, crop: Rect?, longEdge: Int): VfQuadGeometry {
        val evenLeft = ((crop?.left ?: 0).coerceIn(0, imageWidth - 2) / 2) * 2
        val top = ((crop?.top ?: 0).coerceIn(0, imageHeight - 2) / 2) * 2
        val right = (crop?.right ?: imageWidth).coerceIn(evenLeft + 2, imageWidth)
        val bottom = (crop?.bottom ?: imageHeight).coerceIn(top + 2, imageHeight)
        val step = max(2, ((max(right - evenLeft, bottom - top) + longEdge - 1) / longEdge + 1) / 2 * 2)
        val left = if (step % 4 == 0) evenLeft / 4 * 4 else evenLeft
        // Even output extents: odd widths (e.g. 409x307 at 480p on 12 MP) leave a
        // half-texel edge column that some Adreno drivers sample as a bright/colored
        // line at the display border. Round down (never up past the crop).
        val width = ((right - evenLeft) / step / 2 * 2).coerceAtLeast(2)
        val height = ((bottom - top) / step / 2 * 2).coerceAtLeast(2)
        return VfQuadGeometry(left, top, width, height, step)
    }
}

/**
 * Input-signal reading for Vulkan tier probation: buffer peak plus the levels
 * that judge it. A strong signal with a black tier output latches the tier.
 */
internal data class VfInputSignal(val dataMax: Int, val black: Int, val white: Int, val mean: Long = 0)

/** Snapshot for the RAW viewfinder debug overlay. All sizes are in pixels. */
data class RawVfStats(
    val fps: Float,
    val frameMs: Float,
    val vfWidth: Int,
    val vfHeight: Int,
    val rawWidth: Int,
    val rawHeight: Int,
    val glActive: Boolean,
    val starved: Boolean,
    /** Bounded-wait skips (record owns the queue): diagnosing, not failing. */
    val busySkips: Long,
    /** True when the last rendered frame took the zero-copy GPU path (false = NEON CPU). */
    val gpu: Boolean = false,
    /** Tonemap actually rendered: true = calibrated JPEG/AgX, false = RAW/Reinhard. */
    val jpeg: Boolean = false,
    /** Adaptive preview EV applied by the JPEG tonemap (0 in RAW mode). */
    val exposureEv: Float = 0f,
    /** Engine override selected by tapping the RAW VF debug overlay. */
    val engine: VfEngineMode = VfEngineMode.AUTO,
    /** Not OFF: the ISP makes the picture. */
    val lowPower: LowPowerVf = LowPowerVf.OFF
)

/**
 * Three reusable sampled-Bayer buffers; one latest pending frame. Never owns a camera Image.
 *
 * A [SurfaceView] (not TextureView) so the GPU phase owns the present path: the EGL window
 * surface talks directly to SurfaceFlinger, eglSwapBuffers never round-trips through a
 * SurfaceTexture, and an EGL fence guards the previous frame so the CPU never waits on the
 * GPU. Overlay geometry is unchanged: MainActivity sizes this view from the system preview
 * rect (syncGuideOverlayToViewfinder), so guide/metering overlays keep their alignment.
 */
class RawViewfinder @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    SurfaceView(context, attrs), SurfaceHolder.Callback, VfEngine, PeakingSurface {
    /**
     * Per-frame WYSIWYG snapshot shared by the NEON CPU and GPU paths: same WB gains,
     * same CCM, same calibrated camera-to-ACEScg JPEG color, same JPEG flag + 7 AgX
     * params, copied from volatiles in offer() so a settings change never tears a
     * frame in flight.
     */
    private interface FrameState {
        val gains: FloatArray
        val matrix: FloatArray
        /** Calibrated JPEG color: GLSL column-major camera-to-ACEScg (no EV folded). */
        val camToAces: FloatArray
        /** Camera-space neutral white for JPEG highlight neutralization. */
        val camWhite: FloatArray
        var displayP3: Boolean
        var jpeg: Boolean
        var photoLut: PhotoLutLook?
        /** Encoded Video look shown instead of the photo pipeline; null in photo modes. */
        var video: VideoVfLook?
        var exposureEv: Float
        var basicTone: Int
        var agxPunchy: Float
        var agxContrast: Float
        var agxSaturation: Float
        var agxPurity: Float
        var agxHue: Float
        var agxShadowEv: Float
        var agxHighlightEv: Float
        var agxGamut: Float
        var shadowLift: Float
        var highlightRecovery: Float
        var highlightShoulder: Float
        var toneLook: FloatArray
        var rotation: Int
        var mirrored: Boolean
        var timestamp: Long
        // Zero-copy lens-shading (vignetting) snapshot: tiny HAL gain map packed as
        // a single RGBA16F texture and applied with one hardware-filtered fetch in
        // shader, so the Bayer buffer itself is never copied. Null gains or
        // lensApply=false keeps the identity path.
        var lensGains: FloatArray?
        var lensRows: Int
        var lensCols: Int
        var lensLeft: Int
        var lensTop: Int
        var lensRight: Int
        var lensBottom: Int
        var lensApply: Boolean
        // Quad geometry in sensor coordinates for the lens lookup (NEON path needs it
        // explicitly; the GPU path already carries left/top/step).
        var quadLeft: Int
        var quadTop: Int
        var quadStep: Int
        /** Quad-relative row of canonical Gr: the G-even/G-odd swap tests this parity. */
        var lensGreenRow: Int
        /** The part of the picture to show, and the part this frame holds. */
        var view: VfView
    }

    /**
     * Zero-copy GPU frame: owns a HardwareBuffer reference and a controller image lease,
     * plus the crop geometry and unpack constants the Bayer shader needs. Small enough
     * to allocate per frame; latest-only queueing closes superseded buffers.
     */
    private class GpuFrame(val buffer: android.hardware.HardwareBuffer, private val lease: AutoCloseable) : FrameState, AutoCloseable {
        override fun close() { try { buffer.close() } finally { lease.close() } }
        // CPU-plane upload bytes for the packed/BLOB fallback tier: a rowStride*height
        // slice of the plane buffer, valid while the lease holds the image open.
        var planeBytes: java.nio.ByteBuffer? = null
        var planeByteCount: Int = 0
        /** [planeBytes] is missing because nobody needed it ([VfCpuRows]), not because the camera has none. */
        var rowsLeftOut = false
        /** Not from [buffer]: a Vulkan route gives the camera its frame back before the picture is finished. */
        var rawWidth = 0
        var rawHeight = 0
        /** How light this very frame is, when it was sampled. */
        var signal: VfInputSignal? = null
        /** Camera-packed RAW10: [pitch] is in bytes and only the RAW10 shader may read [buffer]. */
        var raw10 = false
        var width = 0
        var height = 0
        var left = 0
        var top = 0
        var step = 2
        var pitch = 0
        val channels = IntArray(4)
        val levels = FloatArray(4)
        var white = 1023f
        var epoch = 0L
        override val gains = FloatArray(4) { 1f }
        override val matrix = FloatArray(9)
        override val camToAces = FloatArray(9)
        override val camWhite = FloatArray(3) { 1f }
        override var displayP3 = false
        override var jpeg = false
        override var photoLut: PhotoLutLook? = null
        override var video: VideoVfLook? = null
        override var exposureEv = 0f
        override var basicTone = 0
        override var agxPunchy = 0f
        override var agxContrast = 1f
        override var agxSaturation = 1f
        override var agxPurity = 1f
        override var agxHue = 0f
        override var agxShadowEv = 10f
        override var agxHighlightEv = 6.5f
        override var agxGamut = 0f
        override var shadowLift = CameraToneBalance.DEFAULT_SHADOW_LIFT
        override var highlightRecovery = 0f
        override var highlightShoulder = 1f
        override var toneLook: FloatArray = ToneLook.DEFAULT
        override var rotation = 0
        override var mirrored = false
        override var timestamp = 0L
        override var lensGains: FloatArray? = null
        override var lensRows = 1
        override var lensCols = 1
        override var lensLeft = 0
        override var lensTop = 0
        override var lensRight = 1
        override var lensBottom = 1
        override var lensApply = false
        override var quadLeft = 0
        override var quadTop = 0
        override var quadStep = 2
        override var lensGreenRow = 0
        override var view = VfView.FULL
    }

    private class Frame : FrameState {
        // Sized from the sampler contract (square worst case): buffer and validator
        // can never disagree about the maximum extent.
        // GPU-only sessions never use CPU pixels. Keep the same fallback capacity,
        // but avoid retaining three unused 4.45 MiB direct buffers at startup.
        val pixels: ByteBuffer by lazy {
            ByteBuffer.allocateDirect(VfCpuNeon.MAX_EDGE * VfCpuNeon.MAX_EDGE * 8)
                .order(ByteOrder.nativeOrder())
        }
        var width = 0
        var height = 0
        var halfOutput = false
        var epoch = 0L
        override var timestamp = 0L
        override var rotation = 0
        override var mirrored = false
        override val gains = FloatArray(4) { 1f }
        override val matrix = FloatArray(9)
        override val camToAces = FloatArray(9)
        override val camWhite = FloatArray(3) { 1f }
        // Calibrated scene-referred JPEG snapshot: same color math as the saved
        // JPEG on the superpixel. Copied from volatiles in offer() so a settings
        // change never tears a frame.
        override var displayP3 = false
        override var jpeg = false
        override var photoLut: PhotoLutLook? = null
        override var video: VideoVfLook? = null
        override var exposureEv = 0f
        override var basicTone = 0
        override var agxPunchy = 0f
        override var agxContrast = 1f
        override var agxSaturation = 1f
        override var agxPurity = 1f
        override var agxHue = 0f
        override var agxShadowEv = 10f
        override var agxHighlightEv = 6.5f
        override var agxGamut = 0f
        override var shadowLift = CameraToneBalance.DEFAULT_SHADOW_LIFT
        override var highlightRecovery = 0f
        override var highlightShoulder = 1f
        override var toneLook: FloatArray = ToneLook.DEFAULT
        override var lensGains: FloatArray? = null
        override var lensRows = 1
        override var lensCols = 1
        override var lensLeft = 0
        override var lensTop = 0
        override var lensRight = 1
        override var lensBottom = 1
        override var lensApply = false
        override var quadLeft = 0
        override var quadTop = 0
        override var quadStep = 2
        override var lensGreenRow = 0
        override var view = VfView.FULL
    }
    /** Digital zoom of the preview: the shown part is sampled from the RAW frame, not enlarged afterwards. Any thread. */
    @Volatile var zoom = 1f
        set(value) { field = if (value.isFinite()) value.coerceIn(1f, VfView.MAX_ZOOM) else 1f }
    /** Hold the picture still on long lenses ([SteadyView]). Any thread. */
    @Volatile var steady = false
    /** Zoom and shift (in screen directions) of the picture on screen: zoom, x, y. For taps and overlays. */
    @Volatile internal var shown = floatArrayOf(1f, 0f, 0f)
        private set
    /** Main thread: a picture with another zoom is on screen, so the overlays must be placed again. */
    var onShownZoom: (() -> Unit)? = null
    @Volatile override var peaking: PeakingRequest? = null
    @Volatile override var drawsPeaking = true
        private set
    private val surfacePeaking = SurfacePeaking()
    private val zoomLoad = VfZoomLoad()
    /** Camera thread only, as [offeredView]. */
    private val steadyView = SteadyView()
    private var focalFor: CameraCharacteristics? = null
    private var focalMm = 0f
    private var offeredView = VfView.FULL

    private val lock = Any()
    private val free = ArrayDeque<Frame>().apply { repeat(3) { add(Frame()) } }
    private var pending: Frame? = null
    /** Latest zero-copy frame; superseded entries are closed, never queued. Guarded by [lock]. */
    private var gpuPending: GpuFrame? = null
    /** Sticky NEON fallback after repeated GPU failures; reset per session. */
    /** Photo B&W preview: luma-folded colour matrices (see snapshotRenderState). */
    @Volatile var monoPreview = false
    @Volatile private var gpuDisabledForSession = false
    /**
     * The Bayer program needs one pass and no intermediate picture, but many drivers refuse the import,
     * read black or read wrong. So it takes over only after it drew the same picture as the two-pass
     * path from the same frame ([tryOnePass]). Verdict per RAW buffer shape; GL worker only.
     */
    private val onePassVerdicts = HashMap<String, Boolean>()
    private var onePassTrialIn = ONE_PASS_TRIAL_FRAMES
    private var onePassTrialGap = ONE_PASS_TRIAL_FRAMES
    private val onePassPrefs by lazy { context.getSharedPreferences("vf_one_pass", Context.MODE_PRIVATE) }

    /** The one-pass program reads the camera's rows as a storage buffer, not as a texture. GL worker only. */
    private var bufferReads = false
    /** The driver refused, or drew something else: this view stays with the texture program. */
    private var bufferReadsRefused = false
    /** This GPU's driver must not see a one-pass draw at all ([VfGpuImport.onePassSafe]). GL worker only. */
    private var onePassBlocked = false
    /** [VfGpuImport.rawTextureSafe] of this GPU: without it the CPU follows when Vulkan is lost. GL worker only. */
    private var rawTextureSafe = false
    /** Surface size on which [bufferReads] is exact, kept for the next start; written by the GL worker. */
    @Volatile private var onePassPresent: VfPresentSize.Size? = null

    private fun turned(frame: GpuFrame) =
        if (frame.rotation % 180 == 0) VfPresentSize.Size(frame.width, frame.height) else VfPresentSize.Size(frame.height, frame.width)

    private fun rawBytes(frame: GpuFrame) = frame.pitch * (if (frame.raw10) 1L else 2L) * frame.rawHeight

    /** The surface has exactly this frame's size: only then can the two pictures be compared. */
    private fun onePassExact(frame: GpuFrame) =
        !bufferReads || VfPresentSize.Size(viewportWidth, viewportHeight) == turned(frame)

    /** The storage buffer read has one sample per pixel: the surface must fit, and nothing may bend the picture. */
    private fun onePassFits(frame: GpuFrame): Boolean = if (frame.view != VfView.FULL) false   // it cannot blend neighbours
        else if (!bufferReads) !frame.raw10 else
        lensDistortion == null && (frame.raw10 || frame.pitch % 2 == 0) && rawBytes(frame) % 8 == 0L &&
            VfPresentSize.matches(VfPresentSize.Size(viewportWidth, viewportHeight), turned(frame))

    /** Asks for the surface that fits when the whole sensor is shown. A zoomed picture keeps two passes. */
    private fun wantOnePassSurface(frame: GpuFrame) {
        if (!bufferReads || lensDistortion != null || frame.video != null || onePassVerdicts[onePassKey(frame)] == false) return
        if (frame.width * frame.step < frame.rawWidth * 0.98f || onePassExact(frame)) return
        val size = VfPresentSize.forFrame(width, height, frame.width, frame.height, frame.rotation) ?: return
        if (size == onePassPresent) return
        // Adreno refuses buffers without GPU_DATA_BUFFER usage: find out before the surface changes.
        if (!VfEglImport.bindRawBuffer(frame.buffer, rawBytes(frame))) {
            // Before gralloc 4.1 (Galaxy S22) no RAW buffer has that usage, but Adreno reads RAW16 as a texture.
            return refuseOnePass(onePassKey(frame), "no storage buffer with this reader")
        }
        onePassPresent = size
        schedulePresentResize()
    }

    private fun onePassKey(frame: GpuFrame) =
        (if (bufferReads) "buffer/" else "") +
            (if (frame.buffer.usage and android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER != 0L) "data/" else "") + "${frame.buffer.width}x${frame.buffer.height}/${frame.pitch}/${frame.buffer.format}/${frame.step}/${QuadCrop.activeOrder}"

    /** This phone's driver and app version: a failed one-pass draw is not tried again, not even after a restart. */
    private val onePassBuild = "${android.os.Build.FINGERPRINT}/${BuildConfig.VERSION_CODE}"

    /** A one-pass draw broke the GL session. Repeating it would stall the whole phone's graphics. GL worker only. */
    private fun banOnePass(key: String) {
        onePassVerdicts[key] = false
        if (!bufferReads) return
        onePassPrefs.edit().putString("failed", onePassBuild).commit()
        bufferReadsRefused = true
        onePassPresent = null
        schedulePresentResize()
        Log.w("RawViewfinder", "VF one-pass RAW draw failed ($key); two passes from now on")
    }

    private fun refuseOnePass(key: String, why: String) {
        onePassVerdicts[key] = false
        Log.i("RawViewfinder", "VF one-pass RAW not possible here ($why, $key); two passes")
        if (bufferReads) {
            // Some drivers may still make a texture of the same buffer.
            bufferReadsRefused = true
            onePassPresent = null
            schedulePresentResize()
            VfEglImport.releaseRawBuffers()
            android.opengl.GLES20.glDeleteProgram(gpuProgram)
            android.opengl.GLES20.glDeleteTextures(1, intArrayOf(gpuBayerTexture), 0)
            initializeGpuProgram()
        }
    }

    /** Is this frame, about to be drawn with two passes, the one to test the single pass on? */
    private fun onePassTrialDue(frame: GpuFrame): Boolean {
        if (!glEs3 || onePassBlocked || gpuProgram == 0 || gpuDisabledForSession || frame.video != null || !onePassFits(frame) || !onePassExact(frame)) return false
        val key = onePassKey(frame)
        if (key in onePassVerdicts || --onePassTrialIn > 0) return false
        // A dark view cannot be judged: ask again, but less and less often (the test reads the picture back).
        onePassTrialGap = (onePassTrialGap * 2).coerceAtMost(ONE_PASS_TRIAL_MAX_GAP)
        onePassTrialIn = onePassTrialGap
        // Still set from an earlier run: the driver took the app down during the trial.
        if (onePassPrefs.getString("trying", null) == android.os.Build.FINGERPRINT) {
            refuseOnePass(key, "crashed before")
            return false
        }
        return true
    }

    /** Mean colour of each block of the drawn, not yet shown, picture. */
    private fun readBlocks(): FloatArray {
        val w = viewportWidth
        val h = viewportHeight
        val out = java.nio.ByteBuffer.allocateDirect(w * h * 4)
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, out)
        return OnePassCheck.blocks(out, w, h)
    }

    /**
     * Right after the two-pass draw of [frame], before the swap: draws it again in one pass and compares.
     * False when the picture on the back buffer is not fit to show. Leaves the GL program changed.
     */
    private fun tryOnePass(frame: GpuFrame, singleQuads: Boolean): Boolean {
        val key = onePassKey(frame)
        // Without the tone LUT yet, or on a dark or flat view, equal pictures prove nothing: later.
        if (frame.jpeg && !jpegBound) return true
        val wanted = readBlocks()
        if (!OnePassCheck.telling(wanted)) return true
        onePassPrefs.edit().putString("trying", android.os.Build.FINGERPRINT).commit()
        var image = 0L
        try {
            while (glGetError() != GL_NO_ERROR) Unit
            if (!bufferReads) {
                image = runCatching { VfEglImport.rawImage(frame.buffer) }.getOrDefault(0L)
                if (image == 0L) { refuseOnePass(key, "import"); return true }
            }
            // A draw the GPU drops must not pass with the two-pass picture still in the buffer.
            glClearColor(1f, 0f, 1f, 1f)
            glClear(GL_COLOR_BUFFER_BIT)
            val bindError = bindBayer(frame, image)
            if (bindError != GL_NO_ERROR) { refuseOnePass(key, "bind=$bindError"); return false }
            // The upload tiers show one quad per pixel. Averaging two halves the noise that black clips, so a dark
            // picture gets darker (Galaxy S25: 8 of 255) though both readings are right.
            if (singleQuads) glUniform1i(gpuPairsLoc, 0)
            drawBayer(frame)
            val got = readBlocks()
            glFinish()   // A GPU fault shows as an error only after the work is done.
            val error = glGetError()
            if (error != GL_NO_ERROR) { banOnePass(key); error("one-pass trial: GL 0x${error.toString(16)}") }
            val off = OnePassCheck.difference(wanted, got)
            if (!OnePassCheck.same(wanted, got)) { refuseOnePass(key, "picture differs by $off"); return false }
            onePassVerdicts[key] = true
            Log.i("RawViewfinder", "VF one-pass RAW active ($key, differs by $off)")
            return true
        } finally {
            glFinish()
            onePassPrefs.edit().remove("trying").commit()
        }
    }
    /** GL-worker-only consecutive GPU failure count driving [gpuDisabledForSession]. */
    private var consecutiveGpuFailures = 0
    private var gpuActiveLogged = false
    /** The route whose finished picture was seen to be lit ([VfScreenCheck]). Reset per session. */
    @Volatile private var screenCheckedRoute: String? = null
    private var screenBlackFrames = 0
    private var lastFallbackReason = ""
    private var stridesLogged = false
    private var vfDiagLogged = false
    private var vfSanitizeLogged = false
    /** 0 = nothing yet, 1 = first-frame colour line logged, 2 = settled line logged. */
    private var vfColorDiagStage = 0
    private var vfColorDiagFirstMs = 0L
    /** Gray-world WB for streams whose HAL runs no AWB; camera thread only. */
    private val wbFallback = RawWhiteBalanceFallback.Tracker()
    /** Neutral [snapshotRenderState] renders with instead of the HAL's, or null. */
    private var wbFallbackNeutral: DoubleArray? = null
    private var wbFallbackLogged = false
    /** True while display levels fall back to the data-driven replacement. Reset per session. */
    @Volatile private var vfLevelsFallbackActive = false
    /** Sticky Vulkan skip after repeated compute failures; reset per session. */
    @Volatile private var vulkanDisabledForSession = false
    /**
     * GL-worker-only consecutive failure count per Vulkan sub-tier (indexed by
     * [VulkanTier.ordinal]). Per tier, not shared: a frame presented by a
     * lower tier must not reset a broken upper tier, or that tier is retried
     * (and fails) on every frame forever (realme GT 7 Pro: zero-copy and
     * bridge import failed twice per frame for whole sessions).
     */
    private val consecutiveVulkanFailures = IntArray(5)
    /**
     * Vulkan sub-tier latches (zero-copy import / plane upload / gpu-copy
     * staging), set on the GL worker by explicit failures or the black-output
     * probe. All three latched implies [vulkanDisabledForSession]. Volatile:
     * reset on the camera thread by [invalidateSession]. Reset per session.
     */
    @Volatile private var vulkanZeroCopyDisabled = false
    @Volatile private var vulkanBridgeDisabled = false
    @Volatile private var vulkanPlaneDisabled = false
    @Volatile private var vulkanCopyDisabled = false
    /** Sampled-image tier latches (primary on Adreno+Mali). GL worker only. */
    @Volatile private var vulkanImageDisabled = false
    private var vulkanImageVerified = false
    private var vulkanImageReady = false
    /** Black-output probation verdicts; a verified tier skips probing. GL worker only. */
    private var vulkanZeroCopyVerified = false
    private var vulkanBridgeVerified = false
    private var vulkanPlaneVerified = false
    private var vulkanCopyVerified = false
    /** Copy tier has dispatched at least once (gates its probation). GL worker only. */
    private var vulkanCopyActive = false
    /** Plane tier has dispatched at least once (gates its probation). GL worker only. */
    private var vulkanBridgeActive = false
    private var vulkanPlaneActive = false
    /** Zero-copy tier has dispatched at least once (gates its probation). GL worker only. */
    private var vulkanZeroCopyActive = false
    /** Latest input-signal reading for tier probation. Camera writes, GL worker reads. */
    /** Light reading of the frame being offered, null when it was not sampled. Camera thread only. */
    private var vfInputSignal: VfInputSignal? = null
    private var lastInputProbeMs = 0L
    /** Light reading of the very frame being drawn: an older one would call a just covered lens a black route. GL worker only. */
    private var drawnSignal: VfInputSignal? = null
    /** Cleared once every Vulkan tier is verified or latched (or never used). */
    @Volatile private var vfProbeInputSignal = true
    private var vulkanInitialized = false
    private var vulkanExport: android.hardware.HardwareBuffer? = null
    private var vulkanExportWidth = 0
    private var vulkanExportHeight = 0
    /**
     * Cached EGLImage for [vulkanExport]: the export buffer is stable
     * across frames, so one image serves every Vulkan-tier draw instead
     * of create/bind/destroy gralloc churn per frame (same pixels — the
     * image wraps the buffer, whose contents refresh every dispatch).
     * Identity-keyed: any export realloc/poison drop swaps the buffer and
     * must drop this first. GL worker only.
     */
    private var exportEglImage = 0L
    private var exportEglSource: android.hardware.HardwareBuffer? = null
    /** Recovery re-probe pending on the worker; at most one is ever scheduled. GL worker only. */
    private var vulkanRecoverPosted = false
    /** Session the pending recovery belongs to; stale recoveries stand down. GL worker only. */
    private var vulkanRecoverEpoch = -1L
    /** Current recovery backoff; reset by the next rendered Vulkan frame. GL worker only. */
    private var vulkanRecoverDelayMs = VfGpuImport.VULKAN_RECOVER_INITIAL_DELAY_MS
    private val vulkanRecoverRunnable = Runnable { recoverVulkan() }
    private val thread = HandlerThread("RawViewfinderGL", android.os.Process.THREAD_PRIORITY_DISPLAY).apply { start() }
    private val worker = Handler(thread.looper)
    private var epoch = 0L
    private var lastSample = 0L
    /** Next due time for the throttled `raw-vf-preview` memory sample. Camera thread only. */
    private var memSampleNextMs = 0L
    @Volatile var targetLongEdge = VfResolution.MAX
        private set
    /**
     * WYSIWYG render mode. False = raw-clean Reinhard preview (DNG_ONLY).
     * True = calibrated scene-referred JPEG preview: the save-path color math
     * (neutralize -> EV -> camera-to-ACEScg -> AgX -> sRGB/P3 -> OETF -> dither)
     * on the sampled superpixel, tracking [JpegOutputSettings]. Never ISP YUV.
     */
    @Volatile var renderJpeg = false
        private set
    /**
     * Engine override switched by tapping the RAW VF debug overlay. AUTO runs
     * zero-copy GPU with automatic fallback down the chain (gpu-copy, EGL, then
     * the native NEON sampler); GPU/CPU force one engine. Volatile: written from
     * the UI thread, read on camera.
     */
    @Volatile var engineMode: VfEngineMode = VfEngineMode.AUTO
        private set
    @Volatile private var basicTone = 0
    @Volatile private var agxPunchy = 0f
    @Volatile private var agxContrast = 1f
    @Volatile private var agxSaturation = 1f
    @Volatile private var agxPurity = 1f
    @Volatile private var agxHue = 0f
    @Volatile private var agxShadowEv = 10f
    @Volatile private var agxHighlightEv = 6.5f
    @Volatile private var agxGamut = 0f
    @Volatile private var shadowLift = CameraToneBalance.DEFAULT_SHADOW_LIFT
    @Volatile private var highlightRecovery = 0f
    /** Clipped highlights look roughly like the photo will ([VfGpuImport]); follows the photo setting. */
    @Volatile private var rebuildHighlights = true
    @Volatile private var highlightShoulder = 1f
    @Volatile private var toneLook: FloatArray = ToneLook.DEFAULT
    @Volatile private var previewMiddleGreyTarget = 0.18
    @Volatile private var previewSkyProtection = SceneExposureModel.SKY_PROTECTION_DEFAULT
    @Volatile private var previewUseNetwork = true
    @Volatile private var previewNightLook = 1.0
    @Volatile private var previewBiasEv = 0.0
    @Volatile private var previewMaxLiftEv = SceneExposureModel.EV_MAX
    /** Preview center weight, mirroring the save-path meter (see [setAgx]). */
    @Volatile private var previewCenterWeight = 0f
    /** Tap-to-meter vote center (null = region center). See [VfEngine.setMeteringFocus]. */
    @Volatile private var previewFocusX: Float? = null
    @Volatile private var previewFocusY: Float? = null
    /** Display P3 JPEG target, mirrored so the VF shows the saved output gamut. */
    @Volatile private var previewP3 = false
    /** Calibrated color cache; snapshotRenderState runs on the camera thread only. */
    private val calibratedColorCache = VfCalibratedColorCache()
    /** Static DNG calibration, re-read only when the characteristics identity changes. */
    private var calibColor: CameraColorRepair.StaticColor? = null
    private var calibStaticMats: List<DoubleArray?> = listOf(null, null, null, null, null, null)
    private var calibIlluminant1: Int? = null
    private var calibIlluminant2: Int? = null
    /**
     * Applied adaptive preview EV (correction × strength, per-frame smoothed):
     * the JPEG tonemap multiplies scene-linear rgb by exp2 of this, exactly
     * where the save path applies its development exposure. Always 0 in RAW
     * mode. Ramps toward [targetPreviewEv] every offered frame so pans glide
     * instead of stepping at the 2 Hz estimator cadence.
     */
    @Volatile private var previewExposureEv = 0f
    /** Latest 2 Hz estimator output; camera thread only. */
    private var targetPreviewEv = 0f
    /** Smoothed calibrated color the JPEG uniforms sample; camera thread only. */
    private val smoothCamToAces = FloatArray(9)
    private val smoothCamWhite = FloatArray(3) { 1f }
    private var smoothColorSeeded = false
    private var lastSmoothMs = 0L
    /** Save-path strength rule (AUTO/ZSL = auto?1:0, PROGRAM = slider, MANUAL = 0). */
    @Volatile private var previewExposureStrength = 0f
    /** Scratch for the 2 Hz preview-EV estimate; camera thread only. */
    private val previewEvWorkspace = AdaptiveDevelopmentExposure.workspace()
    private var lastPreviewEvMs = 0L
    private var previewEvSeeded = false
    /** log2 of the PROGRAM sensor exposure [previewExposureEv] belongs to; NaN = not PROGRAM-driven. Camera thread only. */
    private var previewProgramEv = Double.NaN
    private val flashLog = VfFlashLog()
    private var flashMean = 0.0
    private var flashLoggedMs = 0L
    @Volatile private var sampleIntervalMs = VfResolution.RATE_FULL_MS
    /**
     * Floor for [sampleIntervalMs]: 30 fps normally, raised by record mode
     * (10 fps) or power-save mode (15 fps) via [updateRateFloor].
     * Volatile: written from the UI thread, read on the camera thread.
     */
    @Volatile private var minSampleIntervalMs = VfResolution.RATE_FULL_MS
    /**
     * True while a Encoded Video take owns the shared Vulkan queue: the VF
     * drops to 480p @<=10 fps so record submits never wait on a VF
     * dispatch (submit-side mutex + shared-queue GPU time are the
     * contention; the VF fence wait itself runs unlocked). Saved edge
     * restores on exit. Any thread.
     */
    @Volatile private var recordMode = false
    /**
     * Power-save mode (system battery saver): the VF drops to 15 fps at most
     * 640 long edge. Composes with [recordMode] (record wins); the user edge
     * is never mutated, the cap applies in offer(). Any thread.
     */
    @Volatile private var powerSave = false
    private var savedLongEdge = VfResolution.MAX
    /**
     * True from the moment an offer posts a draw until that draw finishes
     * (latest-only: at most one queued + one running). Lets a recorder
     * skip offers while the worker is busy instead of churning superseded
     * frames through gralloc leases. Any thread.
     */
    @Volatile private var vfWorkOutstanding = false
    private var lastSlowOfferLogMs = 0L
    private var lastSlowRenderLogMs = 0L
    /** Field-telemetry cadence gate for [noteFrameRendered]; GL worker only. */
    private var lastVfStatsLogMs = 0L
    override var onStarvation: (() -> Unit)? = null

    /** Settled dark floors are impossible for this RAW_SENSOR stream (camera thread). */
    var onBlackMismatch: (() -> Unit)? = null
    private var recoveryAttempts = 0
    private var recoverySinceMs = SystemClock.elapsedRealtime()
    @Volatile private var lastDisplayed = 0L
    /** First camera image of this session: a slow camera start is not a viewfinder failure. 0 = none yet. */
    @Volatile private var firstOfferMs = 0L
    @Volatile private var expectedIntervalMs = 33L
    @Volatile private var retryAfterMs = 0L
    // Debug-overlay stats: written on camera + GL threads, read on camera handler.
    @Volatile private var statRawWidth = 0
    @Volatile private var statRawHeight = 0
    @Volatile private var statVfWidth = 0
    @Volatile private var statVfHeight = 0
    @Volatile private var statFps = 0f
    @Volatile private var statFrameMs = 0f
    @Volatile private var statGlActive = false
    @Volatile private var statStarved = false
    @Volatile private var statGpuPath = false
    private var frameIntervalsMs = FloatArray(10)
    private var frameIntervalCount = 0
    private var lastRenderedTimestamp = 0L
    private var copyAccumMs = 0f
    private var copySamples = 0
    // Sampler-only NEON cost accounting (camera thread only, see noteNeonSample).
    private var neonAccumNs = 0L
    private var neonSamples = 0
    private var lastNeonLogMs = 0L
    private var display = EGL14.EGL_NO_DISPLAY
    private var eglContext = EGL14.EGL_NO_CONTEXT
    private var surface = EGL14.EGL_NO_SURFACE
    private var window: Surface? = null
    /** Set on the GL worker when the holder surface exists; read on the camera thread. */
    @Volatile private var hasSurface = false
    /**
     * GL sync fence for the previously presented frame (2 frames in flight). EGL fence
     * syncs are @hide, so this uses the public GLES30 equivalent, which needs an ES3
     * context — initializeGl falls back to ES2 with the guard off. Guarded by the GL
     * worker thread only.
     */
    private var previousFence: Long? = null
    /** Written on the GL worker at init; read on the camera thread for path selection. */
    @Volatile private var glEs3 = false
    private var fencesEnabled = true
    private var fenceUnsupportedLogged = false
    /** Watchdog hides stale frames; a SurfaceView ignores View alpha, so hide = clear. */
    @Volatile private var stallCleared = false
    private var program = 0
    private var texture = 0
    /** ESSL 3.00 program + R16UI texture for the zero-copy path; 0 when unavailable. */
    private var gpuProgram = 0
    private var gpuBayerTexture = 0
    private var gpuPitchLoc = -1
    private var gpuRaw10Loc = -1
    private var gpuPairsLoc = -1
    /** Import texture for the Vulkan superpixel export buffer (RGBA8, CPU program). */
    private var vkTexture = 0
    private var gpuGainsLoc = -1
    private var gpuColorLoc = -1
    private var gpuCamToAcesLoc = -1
    private var gpuCameraWhiteLoc = -1
    private var gpuDisplayP3Loc = -1
    private var gpuPositionLoc = -1
    private var gpuUvLoc = -1
    private var gpuJpegLoc = -1
    private val aces2 = Aces2Gl()
    /** Baked JPEG-preview tone pipeline (one LUT fetch per pixel for every tone mapper). */
    private val toneLutGl = VfToneLutGl(context.cacheDir)

    // Local tone mapping, shared with the saved photo ([GlesLtm], [Ltm]): the display program draws
    // the scene-linear frame into a small RGBA16F target (u_jpeg 2), the grid is reduced and solved
    // there, and the display pass applies the gain. The shadow noise comes from the RAW plane
    // (camera thread), the night from the preview meter: both as the saved photo measures them.
    @Volatile private var ltmEnabled = false
    @Volatile private var ltmMapper: PhotoToneMapper? = null
    /** The mapper's own Highlights, Shadows and Clarity, the same ones the saved photo uses ([GlesLtm.photoSettings]). */
    @Volatile private var ltmSettings = LtmSettings()
    @Volatile private var ltmWindow: Ltm.Window? = null
    @Volatile private var ltmNoise = Float.NaN
    @Volatile private var ltmNight = 0f
    private val ltmScene = DoubleArray(1)
    private var lastLtmNoiseMs = 0L
    // GL worker only.
    private var ltm: GlesLtm? = null
    private var ltmSupported = false
    private var ltmFailed = false
    private var ltmSeeded = false
    private var ltmSolved: LtmSettings? = null
    private var ltmFbo = 0
    private var ltmTarget = 0
    private var ltmTargetW = 0
    private var ltmTargetH = 0
    private var ltmLoc = -1
    private var gpuLtmLoc = -1
    /** The draw being set up has the JPEG (tone LUT) branch on. */
    private var jpegBound = false
    private val photoLutGl = PhotoLutGl()
    @Volatile private var previewPhotoLut: PhotoLutLook? = null
    @Volatile private var videoLook: VideoVfLook? = null
    @Volatile private var wbOverrideNeutral: DoubleArray? = null
    @Volatile private var wbOverrideGains: FloatArray? = null

    override fun setWbOverride(neutral: DoubleArray?, gains: FloatArray?) {
        wbOverrideNeutral = neutral?.copyOf()
        wbOverrideGains = gains?.copyOf()
    }
    private var gpuBasicToneLoc = -1
    private var gpuAgxPunchyLoc = -1
    private var gpuAgxContrastLoc = -1
    private var gpuAgxSaturationLoc = -1
    private var gpuAgxPurityLoc = -1
    private var gpuAgxHueLoc = -1
    private var gpuAgxShadowEvLoc = -1
    private var gpuAgxHighlightEvLoc = -1
    private var gpuAgxGamutLoc = -1
    private var gpuHighlightShoulderLoc = -1
    private var gpuExposureEvLoc = -1
    private var gpuHighlightsLoc = -1
    private var gpuBayerLoc = -1
    private var gpuQuadBaseLoc = -1
    private var gpuFrameSizeLoc = -1
    private var gpuStepLoc = -1
    private var gpuChansLoc = -1
    private var gpuBlackQLoc = -1
    private var gpuDenQLoc = -1
    private var gpuLensLoc = -1
    private var gpuLensSizeLoc = -1
    private var gpuLensActiveLoc = -1
    private var gpuApplyLensLoc = -1
    private var gpuLensGreenRowLoc = -1
    // Cached GL locations: string lookups once per link, not once per frame.
    private var gainsLoc = -1
    private var colorLoc = -1
    private var camToAcesLoc = -1
    private var cameraWhiteLoc = -1
    private var displayP3Loc = -1
    private var positionLoc = -1
    private var uvLoc = -1
    private var jpegLoc = -1
    private var videoLoc = -1
    private var videoToneLoc = -1
    private var gpuVideoLoc = -1
    private var gpuVideoToneLoc = -1
    private var basicToneLoc = -1
    private var agxPunchyLoc = -1
    private var agxContrastLoc = -1
    private var agxSaturationLoc = -1
    private var agxPurityLoc = -1
    private var agxHueLoc = -1
    private var agxShadowEvLoc = -1
    private var agxHighlightEvLoc = -1
    private var agxGamutLoc = -1
    private var cameraToneLoc = -1
    private var gpuCameraToneLoc = -1
    private var highlightShoulderLoc = -1
    private var exposureEvLoc = -1
    private var highlightsLoc = -1
    private var lensLoc = -1
    private var lensSizeLoc = -1
    private var lensActiveLoc = -1
    private var applyLensLoc = -1
    private var lensGreenRowLoc = -1
    private var quadBaseLoc = -1
    private var frameSizeLoc = -1
    private var stepLoc = -1
    /** Tiny single-RGBA16F lens-shading map texture (1x1 identity when unavailable).
     * Packed half-float, LINEAR + CLAMP_TO_EDGE so the fixed-function sampler does
     * the bilinear interpolation: one fetch per display texel (Mali-friendly, 8
     * bytes/texel vs 16 for RGBA32F). ES3 only; ES2 keeps the identity path. */
    private var lensTexture = 0
    private var lensTexCols = 0
    private var lensTexRows = 0
    private var lensUploadLogged = false
    /** Last uploaded map identity: texture id + size + content key. GL worker only. */
    private var lensUpTexture = 0
    private var lensUpCols = 0
    private var lensUpRows = 0
    private var lensUpHash = 0L
    /** Last camera-thread lens snapshot, reused while the HAL map is unchanged. */
    private var lensCacheHash = 0L
    private var lensCacheSnapshot: VfLensSnapshot? = null
    /** 1 Hz re-verify gate for the cached snapshot (camera thread only). */
    private var lensRecheckMs = 0L
    private var lensRecheckChars: CameraCharacteristics? = null
    // Allocated RGBA storage: reuse via glTexSubImage2D when size is unchanged.
    private var texHalfOutput = false
    private var texWidth = 0
    private var texHeight = 0
    private var viewportWidth = 1
    private var viewportHeight = 1
    /**
     * WYSIWYG content rect (surface pixels): the aspect-fill cover rect,
     * which spans the surface and overflows it symmetrically on the cropped
     * axis. Fires [onContentRectChanged] on the GL worker only when the
     * rect actually moves, so overlays (grid, taps, faces, peaking) can
     * align to the picture instead of the surface.
     */
    var onContentRectChanged: ((VfContentGeometry) -> Unit)? = null
    private var lastContentRect = Rect()
    private val vertices = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        .apply { put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0) }
    private val coordinates = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private var coordinateRotation = Int.MIN_VALUE
    /** Undistortion mesh ([setLensDistortion]): GL_TRIANGLES over a [MESH_COLS] x [MESH_ROWS] grid. */
    @Volatile private var lensDistortion: ProfileLensDistortion.Rational? = null
    private var meshFor: List<Any>? = null
    private var meshPositions: java.nio.FloatBuffer? = null
    private var meshCoordinates: java.nio.FloatBuffer? = null
    private var quadVertexCount = 4
    private var quadDrawMode = GL_TRIANGLE_STRIP
    private var coordinateMirrored = false
    private var coordinateView = VfView.FULL
    private var presentBufferWidth = 0
    private var presentBufferHeight = 0
    // UI thread only: a fixed-size surface is compositor-scaled to the View.
    // Avoid tonemapping every physical screen pixel after RAW was downsampled.
    private val resizePresent = Runnable {
        if (width > 0 && height > 0) {
            val edge = VfResolution.effectiveEdge(targetLongEdge, recordMode, powerSave)
            val size = presentSize(edge)
            if (size.width != presentBufferWidth || size.height != presentBufferHeight) {
                presentBufferWidth = size.width
                presentBufferHeight = size.height
                holder.setFixedSize(size.width, size.height)
                Log.i("RawViewfinder", "VF present buffer ${size.width}x${size.height} layout=${width}x$height")
            }
        }
    }

    /** UI thread. The one-pass surface while it still suits the layout, also straight after a start. */
    private fun presentSize(edge: Int): VfPresentSize.Size {
        val usual = VfPresentSize.forLayout(width, height, edge)
        val key = "present/${usual.width}x${usual.height}"
        val kept = onePassPresent
        if (kept == null) {
            if (bufferReadsRefused) { onePassPrefs.edit().remove(key).apply(); return usual }
            val (w, h) = onePassPrefs.getString(key, null)?.split("x")?.mapNotNull { it.toIntOrNull() }
                ?.takeIf { it.size == 2 } ?: return usual
            return VfPresentSize.forFrame(width, height, w, h, 0)?.takeIf { maxOf(it.width, it.height) <= edge } ?: usual
        }
        val size = VfPresentSize.forFrame(width, height, kept.width, kept.height, 0)
            ?.takeIf { maxOf(it.width, it.height) <= edge } ?: return usual
        onePassPrefs.edit().putString(key, "${size.width}x${size.height}").apply()
        return size
    }

    private fun schedulePresentResize() {
        removeCallbacks(resizePresent)
        post(resizePresent)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        resizePresent.run()
    }
    @Volatile private var monitoringSuspended = false

    override fun setMonitoringSuspended(active: Boolean) {
        monitoringSuspended = active
        if (!active) {
            lastDisplayed = SystemClock.elapsedRealtime()
            recoverySinceMs = lastDisplayed
            recoveryAttempts = 0
        }
    }

    private val watch = object : Runnable {
        override fun run() {
            val now = SystemClock.elapsedRealtime()
            val limit = max(2000L, expectedIntervalMs * 3)
            if (monitoringSuspended) {
                if (isAttachedToWindow) postDelayed(this, 250)
                return
            }
            if (now - lastDisplayed > limit) {
                if (alpha != 0f) alpha = 0f
                statGlActive = false
                // The surface layer ignores View alpha: actively clear to black once per
                // stall episode so a stale frame never masquerades as a live viewfinder.
                if (!stallCleared) {
                    stallCleared = true
                    worker.post(clear)
                }
                if (lastDisplayed != 0L) statStarved = true
                if (VfStarvation.gaveUp(now, recoverySinceMs, firstOfferMs, limit) && recoveryAttempts < 4) {
                    recoverySinceMs = now
                    recoveryAttempts++
                    onStarvation?.invoke()
                }
            } else {
                recoveryAttempts = 0
                recoverySinceMs = now
            }
            if (isAttachedToWindow) postDelayed(this, 250)
        }
    }
    init {
        // RGBA_8888 matches the EGL window config below; set before the surface is created.
        // Default Z-order (surface behind the window) is load-bearing: guide/metering
        // overlays and controls draw in the window above the VF surface hole.
        holder.setFormat(PixelFormat.RGBA_8888)
        // Above the ISP preview SurfaceView (still below the window's overlays/controls).
        setZOrderMediaOverlay(true)
        holder.addCallback(this)
        if (alpha != 0f) alpha = 0f
    }
    override fun onAttachedToWindow() { super.onAttachedToWindow(); post(watch) }
    override fun onDetachedFromWindow() {
        removeCallbacks(watch)
        // The activity disposes before the window detaches: the GL thread is gone by then.
        if (!disposed) invalidateSession()
        super.onDetachedFromWindow()
    }
    private var disposed = false
    override fun dispose() { removeCallbacks(resizePresent); invalidateSession(); disposed = true; MemoryLeakDiagnostics.sampleAsync("raw-vf-disposed"); worker.post { worker.removeCallbacks(vulkanRecoverRunnable); releaseGl(); thread.quitSafely() } }

    override fun invalidateSession() {
        // A queued draw that never runs (dispose) must not pin the idle gate.
        vfWorkOutstanding = false
        synchronized(lock) {
            epoch++
            pending?.let(free::addLast)
            pending = null
            gpuPending?.close()
            gpuPending = null
            lastSample = 0
            lastDisplayed = 0
            firstOfferMs = 0
            frameIntervalCount = 0
            lastRenderedTimestamp = 0L
            copyAccumMs = 0f
            copySamples = 0
        }
        statRawWidth = 0
        statRawHeight = 0
        statVfWidth = 0
        statVfHeight = 0
        statFps = 0f
        statFrameMs = 0f
        statGlActive = false
        statStarved = false
        statGpuPath = false
        previewExposureEv = 0f
        targetPreviewEv = 0f
        previewEvSeeded = false
        previewProgramEv = Double.NaN
        smoothColorSeeded = false
        lastSmoothMs = 0L
        lastPairedResult = null
        lastPairedChars = null
        lastPreviewEvMs = 0L
        lensCacheHash = 0L
        lensCacheSnapshot = null
        lensRecheckMs = 0L
        lensRecheckChars = null
        // Session-scoped stickiness only: a new session re-probes the GPU path so a
        // transient gralloc storm never pins the viewfinder to the NEON copy forever.
        gpuDisabledForSession = false
        consecutiveGpuFailures = 0
        vulkanDisabledForSession = false
        consecutiveVulkanFailures.fill(0)
        worker.removeCallbacks(vulkanRecoverRunnable)
        vulkanRecoverPosted = false
        vulkanRecoverDelayMs = VfGpuImport.VULKAN_RECOVER_INITIAL_DELAY_MS
        gpuActiveLogged = false
        screenCheckedRoute = null
        screenBlackFrames = 0
        lastFallbackReason = ""
        stridesLogged = false
        vfDiagLogged = false
        vfSanitizeLogged = false
        vfColorDiagStage = 0
        wbFallback.reset()
        wbFallbackNeutral = null
        wbFallbackLogged = false
        vfLevelsFallbackActive = false
        raw10ChecksLeft = RAW10_CHECKS
        raw10CheckIn = 0
        vulkanZeroCopyDisabled = false
        vulkanBridgeDisabled = false
        vulkanPlaneDisabled = false
        vulkanCopyDisabled = false
        vulkanImageDisabled = false
        vulkanImageVerified = false
        vulkanZeroCopyVerified = false
        vulkanBridgeVerified = false
        vulkanPlaneVerified = false
        vulkanCopyVerified = false
        vulkanCopyActive = false
        vulkanBridgeActive = false
        vulkanPlaneActive = false
        vulkanZeroCopyActive = false
        vfInputSignal = null
        vfProbeInputSignal = true
        cpuRows.ask()
        // Evict cached Vulkan imports (session buffers are gone); the export buffer
        // and device persist and are re-imported on demand.
        worker.post {
            if (VfEglImport.available) VfEglImport.releaseRawBuffers()
            try {
                VfVulkan.resetNative()
            } catch (_: Exception) {
                // Best effort: native state rebuilds on next use.
            }
        }
        post { if (alpha != 0f) alpha = 0f; recoveryAttempts = 0; recoverySinceMs = SystemClock.elapsedRealtime() }
    }

    /** Latest sampled sizes, frame rate and render cost for the debug overlay. */
    override fun ltmLive(): LtmLive? {
        val mapper = ltmMapper
        if (!ltmEnabled || !renderJpeg || mapper == null) return null
        return LtmLive(mapper, ltmSettings, ltmNight, ltmNoise, LtmLive.luma(smoothCamToAces, previewExposureEv))
    }

    override fun snapshot(): RawVfStats {
        val now = SystemClock.elapsedRealtime()
        val limit = max(2000L, expectedIntervalMs * 3)
        val active = statGlActive && now - lastDisplayed < limit
        return RawVfStats(
            fps = statFps,
            frameMs = statFrameMs,
            vfWidth = statVfWidth,
            vfHeight = statVfHeight,
            rawWidth = statRawWidth,
            rawHeight = statRawHeight,
            glActive = active,
            starved = statStarved || !active,
            busySkips = vulkanBusySkips,
            gpu = statGpuPath,
            jpeg = renderJpeg,
            exposureEv = previewExposureEv,
            engine = engineMode
        )
    }

    override fun expectFrameInterval(nanos: Long) {
        expectedIntervalMs = (nanos / 1_000_000L).coerceAtLeast(16L)
    }

    /** Selectable VF resolution (long edge, 480/640/960/1080). Applies to the next sampled frame. */
    override fun setTargetLongEdge(longEdge: Int) {
        targetLongEdge = longEdge.coerceIn(VfResolution.MIN, VfResolution.MAX)
        schedulePresentResize()
    }

    /**
     * Encoded Video record throttle: 480p + 10 fps ceiling while a take owns
     * the shared Vulkan queue, previous edge restored on exit. Record
     * submits and VF dispatches serialize on one native mutex, so a
     * full-rate VF steals record frames (PTS gaps = visible stutter when
     * panning) and renders choppily itself behind 4K fused dispatches.
     * Safe to call from any thread; idempotent.
     */
    override fun setRecordMode(active: Boolean) {
        if (recordMode == active) return
        recordMode = active
        if (active) {
            savedLongEdge = targetLongEdge
            targetLongEdge = VfResolution.MIN
            updateRateFloor()
            Log.i("RawViewfinder", "VF record mode on (480p @<=10fps)")
        } else {
            targetLongEdge = savedLongEdge.coerceIn(VfResolution.MIN, VfResolution.MAX)
            updateRateFloor()
            Log.i("RawViewfinder", "VF record mode off (edge=$targetLongEdge)")
        }
        schedulePresentResize()
    }

    /**
     * Power-save throttle: 15 fps at most 640 long edge while the system
     * battery saver is on. Record mode wins when both are active. The user
     * edge is untouched; the cap applies per offer. Safe from any thread.
     */
    override fun setPowerSave(active: Boolean) {
        if (powerSave == active) return
        powerSave = active
        updateRateFloor()
        schedulePresentResize()
        Log.i("RawViewfinder", "VF power-save ${if (active) "on (<=640p @<=15fps)" else "off"}")
    }

    /** Recompute the offer-rate floor from record/power-save policy. Any thread. */
    private fun updateRateFloor() {
        val floor = VfResolution.rateFloorMs(recordMode, powerSave)
        minSampleIntervalMs = floor
        sampleIntervalMs = maxOf(sampleIntervalMs, floor)
        if (!recordMode && !powerSave) sampleIntervalMs = floor
    }

    /**
     * True when the worker has no draw queued or running: recorders offer
     * only then, so a slow render never stacks superseded frames behind
     * it. Latest-only semantics make the skip free. Any thread.
     */
    fun isIdleForOffer(): Boolean =
        !vfWorkOutstanding && synchronized(lock) { pending == null && gpuPending == null }

    /** Switch the tonemap without touching the stream. Safe to call from any thread. */
    override fun setRenderJpeg(jpeg: Boolean) {
        renderJpeg = jpeg
    }

    /** Show the Encoded Video grade instead of the photo look (null = photo). Any thread. */
    internal fun setVideoLook(look: VideoVfLook?) {
        videoLook = look
    }

    /** Force one engine (overlay tap) without touching the stream. Safe from any thread. */
    override fun setEngineMode(mode: VfEngineMode) {
        if (engineMode == mode) return
        engineMode = mode
        lastFallbackReason = ""
        Log.i("RawViewfinder", "VF engine override: ${mode.name}")
    }

    /** Adaptive preview-EV strength pushed by the controller (same rule as saves). */
    override fun setPreviewExposureStrength(strength: Float, biasEv: Double, maxLiftEv: Double) {
        previewExposureStrength = strength.coerceIn(0f, 1f)
        previewBiasEv = if (biasEv.isFinite()) biasEv else 0.0
        previewMaxLiftEv = if (maxLiftEv.isNaN()) SceneExposureModel.EV_MAX else maxLiftEv
    }

    /**
     * Live-link AgX sliders to the JPEG preview. Only volatile writes; the next sampled
     * frame carries the snapshot so a change never tears a frame in flight.
     * Safe to call from any thread.
     */
    override fun setAgx(settings: JpegOutputSettings) {
        val resolved = settings.resolvedForPlatform()
        basicTone = resolved.toneMapper.shaderMode
        agxPunchy = if (resolved.agxLook == AgxLook.PUNCHY) 1f else 0f
        agxContrast = resolved.agxContrast
        agxSaturation = resolved.agxSaturation
        agxPurity = resolved.agxPurityBoost
        agxHue = resolved.agxHuePreservation
        agxShadowEv = resolved.effectiveAgxShadowEv
        agxHighlightEv = resolved.agxHighlightEv
        agxGamut = resolved.agxGamutCompression
        highlightShoulder = resolved.highlightShoulder
        toneLook = ToneLook.values(resolved)
        previewPhotoLut = resolved.photoLut
        toneLutGl.request(VfToneLutGl.toneOnly(resolved))
        shadowLift = resolved.shadowLift
        highlightRecovery = resolved.highlightRecovery
        rebuildHighlights = resolved.hlReconstruction
        // Single source of truth with the save-path meter: the broad guard is
        // re-solved under these AgX settings and the shoulder is carried over,
        // so the preview EV matches the saved JPEG EV.
        val meterTuning = AdaptiveExposureTuning.fromOutputSettings(settings)
        previewMiddleGreyTarget = meterTuning.middleGreyTarget
        previewSkyProtection = meterTuning.skyProtection
        previewUseNetwork = meterTuning.useNetwork
        previewNightLook = meterTuning.nightLook
        previewCenterWeight = meterTuning.centerWeight
        previewP3 = resolved.displayP3
        ltmSettings = GlesLtm.photoSettings(resolved)
        ltmEnabled = resolved.localToneMapping
        val mapper = resolved.toneMapper
        if (resolved.localToneMapping && ltmMapper != mapper) {
            ltmMapper = mapper
            ltmWindow = null
            LTM_WINDOW_EXECUTOR.execute {
                Ltm.window(mapper).let { if (ltmMapper == mapper) ltmWindow = it }
                // The look panel switches mappers live: have the others ready (each is cached).
                PhotoToneMapper.entries.forEach { Ltm.window(it) }
            }
        }
    }

    override fun setMeteringFocus(x: Float?, y: Float?) {
        previewFocusX = x
        previewFocusY = y
    }

    /** Called inline on the camera handler. All plane access ends before this method returns. */
    @Volatile private var sensorLevels = DngMetadataOverrides()

    override fun setSensorLevels(overrides: DngMetadataOverrides) {
        sensorLevels = overrides
    }

    private val packedPreview = RawPackedUnpacker.PreviewPlaneReader()

    /**
     * Last paired result and the characteristics it belongs to. A frame offered
     * before its result (session start, lens switch, request rebuild on tap)
     * used to read as "HAL reported no white balance" and render that one
     * frame with a gray-world guess, then snap back to HAL WB on the next:
     * green flashes on realme GT 7 Pro. Such frames now reuse the last result
     * of the same camera. Camera thread only; cleared per session.
     */
    private var lastPairedResult: CaptureResult? = null
    private var lastPairedChars: CameraCharacteristics? = null

    /** ISO and shutter of the next offered image when its own result is not in yet; null = read the result. Camera thread. */
    var frameExposure: Pair<Int, Long>? = null
    private fun frameIso(c: CameraCharacteristics, result: CaptureResult?): Int? =
        frameExposure?.first ?: LapisRootSession.realIso(c, result?.get(CaptureResult.SENSOR_SENSITIVITY))
    private fun frameNanos(result: CaptureResult?): Long? =
        frameExposure?.second ?: result?.get(CaptureResult.SENSOR_EXPOSURE_TIME)

    private val cpuRows = VfCpuRows()

    override fun offer(image: Image, c: CameraCharacteristics, offeredResult: CaptureResult?) {
        val result = if (offeredResult != null) {
            lastPairedResult = offeredResult
            lastPairedChars = c
            offeredResult
        } else lastPairedResult.takeIf { lastPairedChars === c }
        val now = SystemClock.elapsedRealtime()
        if (firstOfferMs == 0L) firstOfferMs = now
        if (!hasSurface || now < retryAfterMs) return
        synchronized(lock) {
            if (now - lastSample < sampleIntervalMs) return
            lastSample = now
        }
        MemoryLeakDiagnostics.vfFrame()
        // PSS reads every frame would cost milliseconds at 30 fps; one sample per 30 s of
        // live preview is enough to attribute growth to the viewfinder in a session log.
        if (now >= memSampleNextMs) {
            memSampleNextMs = now + MemoryLeakDiagnostics.PERIODIC_INTERVAL_MS
            // Debug.getMemoryInfo takes 30-80 ms: on the camera thread it dropped a VF frame
            // every 30 s. Sample on a background thread instead.
            val extra = "vf=${statVfWidth}x${statVfHeight} gpu=$statGpuPath engine=$engineMode"
            Thread({
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                runCatching { MemoryLeakDiagnostics.sample("raw-vf-preview", extra = extra) }
            }, "vf-mem-sample").apply { isDaemon = true }.start()
        }
        try {
            // Only what reads the rows on the CPU may touch this: see [VfCpuRows].
            val plane by lazy(LazyThreadSafetyMode.NONE) { image.planes[0] }
            val layout = cpuRows.layout(listOf(synchronized(lock) { epoch }, c, image.width, image.height, image.format)) {
                plane.rowStride to plane.pixelStride
            }
            if (!stridesLogged) {
                stridesLogged = true
                Log.i("RawViewfinder", "VF raw strides pixelStride=${layout.pixelStride} " +
                    "rowStride=${layout.rowStride} w=${image.width} h=${image.height}")
            }
            val packed = PackedRawFormat.ofInt(image.format)
            if (packed == null && (layout.rowStride <= 0 || layout.pixelStride <= 0)) return
            // Packed RAW: the picture is sampled from the camera's rows in place. The meters below run
            // a few times a second at most and get a RAW16 copy, made when the first of them asks.
            // A Quad crop lens rearranges the whole frame first, so it always needs the copy.
            val direct = packed?.takeIf { QuadCrop.activeOrder < 0 }
            val copied = lazy(LazyThreadSafetyMode.NONE) {
                if (packed == null) plane.buffer else
                    packedPreview.unpack(plane.buffer, image.width, image.height, plane.rowStride, packed)
            }
            val rowStride = if (packed == null) layout.rowStride else image.width * 2
            val pixelStride = if (packed == null) layout.pixelStride else 2
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            val crop = LapisRootSession.previewCrop(c, result?.get(CaptureResult.SCALER_CROP_REGION) ?: active, image.width, image.height)
            val longEdge = VfResolution.effectiveEdge(targetLongEdge, recordMode, powerSave)
            // The meters keep looking at the whole picture; only what is drawn follows the zoom.
            val meterGeo = RawPreviewGeometry.quadGeometry(image.width, image.height, crop, longEdge)
            val viewZoom = zoom
            fun zoomed(full: VfQuadGeometry, edge: Int): VfQuadGeometry = if (viewZoom <= 1f) full else {
                val part = VfView.crop(full, viewZoom)
                RawPreviewGeometry.quadGeometry(image.width, image.height, Rect(part[0], part[1], part[2], part[3]), edge)
            }
            val gpuGeo = zoomed(meterGeo, VfView.longEdge(longEdge, viewZoom, !powerSave && !recordMode && zoomLoad.allows(now)))
            statRawWidth = image.width
            statRawHeight = image.height
            statStarved = false
            val cfaInt = c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0
            val channels = RawPreviewGeometry.channels(cfaInt)
            // The first frame can come before its result. The static levels are the 10-bit ones,
            // so a root DCG14 readout needs its own or that frame shows far too bright.
            val dynamicBlack = result?.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
            val dynamicWhite = result?.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
            val halWhite = (dynamicWhite
                ?: LapisRootSession.storageWhite(c) ?: 1023).toFloat()
            val halLevels = FloatArray(4) { i -> dynamicBlack?.get(i) ?: LapisRootSession.storageBlack(c, i).toFloat() }
            val (reportedLevels, reportedWhite) = VfLevels.calibrated(halLevels, halWhite, sensorLevels)
            val levelsSane = VfLevels.isSane(reportedLevels, reportedWhite)
            // Tier black-output probation needs a fresh input-signal reading
            // until every Vulkan tier is verified or latched; then sampling
            // stops (zero steady-state cost). CPU override never probes, but
            // the first-frame diagnostic always samples, as does an insane
            // reported-levels fallback (its data-driven replacement needs a
            // fresh sample every frame it is active).
            // In the dark no reading can settle it: once the picture is stable, look again only now and then.
            val probing = packed == null && engineMode != VfEngineMode.CPU && vfProbeInputSignal && VfVulkan.available &&
                (cpuRows.wanted || now - lastInputProbeMs >= INPUT_PROBE_MS)
            if (probing) lastInputProbeMs = now
            val inputSample = if (probing || !vfDiagLogged || !levelsSane) {
                try {
                    sampleRawCodes(copied.value, rowStride, pixelStride, image.width, image.height)
                } catch (_: Exception) {
                    null
                }
            } else null
            // Multi-mode HALs (Vivo X300 Ultra default mode) report unusable
            // levels (white=0 or white <= black): toFixedQ6 would throw and
            // hide the VF, or clamp every code to 0 behind an INCONCLUSIVE
            // probe. Derive display levels from the sampled data instead.
            val (levels, white, levelsFallback) = if (levelsSane) {
                Triple(reportedLevels, reportedWhite, false)
            } else if (inputSample != null) {
                val (fbLevels, fbWhite) = VfLevels.fallbackFromSample(inputSample.first, inputSample.second)
                Triple(fbLevels, fbWhite, true)
            } else {
                val (fbLevels, fbWhite) = VfLevels.lastResort()
                Triple(fbLevels, fbWhite, true)
            }
            if (levelsFallback != vfLevelsFallbackActive) {
                vfLevelsFallbackActive = levelsFallback
                if (levelsFallback) {
                    Log.w("RawViewfinder", "VF levels fallback: reported black=${reportedLevels.joinToString(",")} white=$reportedWhite unusable; " +
                        "data-driven black=${levels.joinToString(",")} white=$white")
                } else {
                    Log.i("RawViewfinder", "VF levels recovered to reported black=${levels.joinToString(",")} white=$white")
                }
            }
            val lensSnap = snapshotLens(c, result, image.width, image.height)
            val steadyNow = followScene({ plane }, layout, packed, c, meterGeo, viewZoom, channels, levels, white, now)
            fun view(geo: VfQuadGeometry) = VfView.of(meterGeo, geo, if (steadyNow) viewZoom * SteadyView.ZOOM else viewZoom,
                if (steadyNow) steadyView.dx / viewZoom else 0f, if (steadyNow) steadyView.dy / viewZoom else 0f)
            offeredView = view(gpuGeo)
            vfInputSignal = if (probing) inputSignalFromSample(inputSample, levels, white) else null
            if (!vfDiagLogged) {
                vfDiagLogged = true
                logFirstFrameDiag(plane, image.width, image.height, cfaInt, channels,
                    reportedLevels, reportedWhite, levels, white, levelsFallback, gpuGeo, inputSample)
            }
            // Unity HAL gains + NaN neutral (direct-opened Xiaomi aux lenses)
            // render green: estimate WB from this frame's Bayer data instead.
            val halGains = result?.get(CaptureResult.COLOR_CORRECTION_GAINS)
            val halNeutral = result?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
            wbFallbackNeutral = wbFallback.update(now, RawWhiteBalanceFallback.halAwbMissing(
                halNeutral?.let { n -> DoubleArray(n.size) { n[it].toDouble() } },
                halGains?.let { floatArrayOf(it.red, it.greenEven, it.greenOdd, it.blue) }
            )) {
                runCatching {
                    RawWhiteBalanceFallback.estimateDetailed(copied.value, rowStride, pixelStride,
                        image.width, image.height, cfaInt, levels, white, RawWhiteBalanceFallback.locusFor(c),
                        RawWhiteBalanceFallback.exposureEv100(frameNanos(result),
                            frameIso(c, result), result?.get(CaptureResult.LENS_APERTURE)))
                }.getOrNull()
            }
            if (wbFallbackNeutral != null && !wbFallbackLogged) {
                wbFallbackLogged = true
                Log.w("RawLensColor", "VF HAL reported no white balance; gray-world neutral=" +
                    ColorDiagnostics.values(wbFallbackNeutral))
            }
            // Colour inputs on the first frame and again once AWB has had
            // time to converge: two lines per session, zero cost after.
            if (vfColorDiagStage == 0) {
                vfColorDiagStage = 1
                vfColorDiagFirstMs = now
                logColorDiag("first", c, result)
                logChannelFloor("first", copied.value, rowStride, pixelStride, image.width, image.height, channels, levels)
            } else if (vfColorDiagStage == 1 && now - vfColorDiagFirstMs >= VF_COLOR_DIAG_SETTLE_MS) {
                vfColorDiagStage = 2
                logColorDiag("settled", c, result)
                if (logChannelFloor("settled", copied.value, rowStride, pixelStride, image.width, image.height, channels, levels)) {
                    onBlackMismatch?.invoke()
                }
            }
            flashMean = if (packed != null || DigitalGain.programStillTotal <= 0.0) 0.0 else runCatching {
                sampleRawCodes(copied.value, rowStride, pixelStride, image.width, image.height, meanScale = 256)
            }.getOrNull()?.let { (it.third / 256.0 - levels.average()) / (white - levels.average()) } ?: 0.0
            // Coarse 2 Hz statistic on the user geometry; the grid stride
            // adapts, so the CPU cap below does not skew it.
            updatePreviewExposure({ copied.value }, rowStride, pixelStride, meterGeo.left, meterGeo.top, meterGeo.width, meterGeo.height, meterGeo.step, levels, white, now, lensSnap,
                CaptureExposure.of(frameIso(c, result),
                    frameNanos(result), result?.get(CaptureResult.LENS_APERTURE))?.ev100,
                channels,
                (frameIso(c, result) ?: 0).toDouble() *
                    (frameNanos(result) ?: 0L))
            // Each path samples its own geometry: the GPU renders the full
            // user setting, the NEON fallback caps at CPU_MAX so it holds
            // 30 fps instead of crawling at ~3 fps on 1080. The overlay stats
            // track whichever path actually rendered this offer.
            // RAW10 on the GPU: read in place by its own shader; whatever refuses it leaves the CPU path below.
            if (direct == PackedRawFormat.RAW10 && engineMode != VfEngineMode.CPU && raw10GpuViable() &&
                offerGpu(image, { plane }, layout, c, result, now, gpuGeo.left, gpuGeo.top, gpuGeo.width, gpuGeo.height, gpuGeo.step,
                    channels, levels, white, lensSnap, raw10 = true)) {
                statVfWidth = gpuGeo.width
                statVfHeight = gpuGeo.height
                return
            }
            when (if (packed != null) VfEngineMode.CPU else engineMode) {
                VfEngineMode.CPU -> {
                    val whole = RawPreviewGeometry.quadGeometry(
                        image.width, image.height, crop, minOf(longEdge, VfResolution.CPU_MAX))
                    val geo = zoomed(whole, minOf(longEdge, VfResolution.CPU_MAX))
                    offeredView = if (geo == whole && !steadyNow) VfView.FULL else view(geo)
                    statVfWidth = geo.width
                    statVfHeight = geo.height
                    offerCpu(if (direct != null) plane.buffer else copied.value, if (direct != null) plane.rowStride else rowStride,
                        pixelStride, c, result, now, geo.left, geo.top, geo.width, geo.height, geo.step, channels, levels, white, lensSnap, direct)
                }
                VfEngineMode.GPU -> {
                    statVfWidth = gpuGeo.width
                    statVfHeight = gpuGeo.height
                    // Forced GPU never falls back: a dead zero-copy path shows as
                    // starved so the overlay A/B comparison stays honest.
                    offerGpu(image, { plane }, layout, c, result, now, gpuGeo.left, gpuGeo.top, gpuGeo.width, gpuGeo.height, gpuGeo.step, channels, levels, white, lensSnap)
                }
                VfEngineMode.AUTO, VfEngineMode.BGU, VfEngineMode.BGU_CPU -> {
                    // BGU modes never reach the legacy engine (the controller
                    // maps them); treat as AUTO defensively so the when
                    // stays total.
                    statVfWidth = gpuGeo.width
                    statVfHeight = gpuGeo.height
                    if (offerGpu(image, { plane }, layout, c, result, now, gpuGeo.left, gpuGeo.top, gpuGeo.width, gpuGeo.height, gpuGeo.step, channels, levels, white, lensSnap)) return
                    val whole = RawPreviewGeometry.quadGeometry(
                        image.width, image.height, crop, minOf(longEdge, VfResolution.CPU_MAX))
                    val geo = zoomed(whole, minOf(longEdge, VfResolution.CPU_MAX))
                    offeredView = if (geo == whole && !steadyNow) VfView.FULL else view(geo)
                    statVfWidth = geo.width
                    statVfHeight = geo.height
                    offerCpu(if (direct != null) plane.buffer else copied.value, if (direct != null) plane.rowStride else rowStride,
                        pixelStride, c, result, now, geo.left, geo.top, geo.width, geo.height, geo.step, channels, levels, white, lensSnap, direct)
                }
            }
        } catch (failure: Exception) {
            retryAfterMs = now + 2000L
            post { if (alpha != 0f) alpha = 0f }
            Log.w("RawViewfinder", "RAW sampling failed; hidden system preview stream continues", failure)
        }
    }

    /**
     * First-frame field diagnostic: the render inputs (black/white levels, CFA
     * mapping, geometry) plus a tiny CPU sample of the actual buffer codes, so
     * a black viewfinder is attributable to data (all codes at black), levels
     * (black above signal), or the GPU tier (sane values, black output).
     * Camera thread only; failures log as unavailable and never hide the VF.
     */
    private fun logFirstFrameDiag(
        plane: Image.Plane, width: Int, height: Int,
        cfa: Int, channels: IntArray,
        reportedLevels: FloatArray, reportedWhite: Float,
        levels: FloatArray, white: Float, levelsFallback: Boolean,
        geo: VfQuadGeometry, sample: Triple<Int, Int, Long>?
    ) {
        val pitch = if (plane.pixelStride > 0) plane.rowStride / plane.pixelStride else -1
        val data = sample?.let { "dataMin=${it.first} dataMax=${it.second} dataMean=${it.third}" }
            ?: "dataSample=failed"
        val levelNote = if (levelsFallback) {
            "reportedBlack=${reportedLevels.joinToString(",")} reportedWhite=$reportedWhite " +
                "fallbackBlack=${levels.joinToString(",")} fallbackWhite=$white"
        } else {
            "black=${levels.joinToString(",")} white=$white"
        }
        Log.i("RawViewfinder",
            "VF first frame raw=${width}x$height cfa=$cfa chans=${channels.joinToString(",")} " +
                "pitch=$pitch $levelNote " +
                "geom=(${geo.left},${geo.top} ${geo.width}x${geo.height} s${geo.step}) $data")
    }

    /**
     * VF colour inputs: the viewfinder renders from the logical result, so
     * that is the used set; physical sub-results are listed for comparison
     * with the save path, which reads physical-first.
     */
    private fun logColorDiag(stage: String, c: CameraCharacteristics, result: CaptureResult?) {
        runCatching {
            val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                ?.joinToString(",") ?: "-"
            if (result == null) {
                Log.i("RawLensColor", "VF color $stage focal=$focal jpeg=$renderJpeg result=none")
                return
            }
            val used = result.colorDiag("used(logical)")
            val (physicalHeader, physicalColors) = result.physicalColorDiags()
            Log.i("RawLensColor", ColorDiagnostics.format(
                "VF color $stage", "focal=$focal jpeg=$renderJpeg $physicalHeader " +
                    "grayWorldWb=${ColorDiagnostics.values(wbFallbackNeutral)}",
                used, physicalColors, c.colorStatics(used)))
        }.onFailure { Log.w("RawLensColor", "VF color diag failed: ${it.message}") }
    }

    /**
     * Coarse min/max/mean over ~3k buffer codes; absolute reads only. Null
     * when the plane layout is unusable (hostile strides, empty buffer) or
     * nothing was readable, instead of throwing: the tier probe and the
     * levels fallback treat a null sample as "no signal yet".
     */
    private fun sampleRawCodes(
        buffer: ByteBuffer, rowStride: Int, pixelStride: Int, width: Int, height: Int, meanScale: Int = 1
    ): Triple<Int, Int, Long>? {
        if (pixelStride <= 0 || rowStride < 0 || width <= 0 || height <= 0) return null
        // Last readable u16 offset (absolute gets are limit-bounded);
        // every sample stays at or below it even when the HAL's stride
        // claims exceed the buffer's backing store.
        val lastReadable = buffer.limit() - 2
        if (lastReadable < 0) return null
        var min = Int.MAX_VALUE
        var max = Int.MIN_VALUE
        var sum = 0L
        var n = 0L
        val stepX = maxOf(1, width / 64)
        val stepY = maxOf(1, height / 48)
        var y = 0
        while (y < height) {
            val rowBase = y.toLong() * rowStride.toLong()
            if (rowBase > lastReadable) break
            var x = 0
            while (x < width) {
                val offset = rowBase + x.toLong() * pixelStride.toLong()
                if (offset > lastReadable) break
                val code = buffer.getShort(offset.toInt()).toInt() and 0xffff
                if (code < min) min = code
                if (code > max) max = code
                sum += code
                n++
                x += stepX
            }
            y += stepY
        }
        if (n == 0L) return null
        return Triple(min, max, sum * meanScale / n)
    }

    /**
     * Field diagnostic for tinted shadows (realme GT 7 Pro green shadows with
     * sane-looking 64/1023 levels): per-CFA-channel p1/p5/p50 codes over a
     * quad-aligned grid, printed in R,Gr,Gb,B order next to the black in use.
     * [sampleRawCodes] steps by even offsets, so it only ever sees the top-left
     * site. A dark floor that differs per channel (e.g. G p1 above R/B p1 in
     * a dim scene) shows a per-channel black mismatch; equal floors clear the
     * levels. Two lines per session (first/settled), camera thread only.
     */
    private fun logChannelFloor(
        stage: String, buffer: ByteBuffer, rowStride: Int, pixelStride: Int,
        width: Int, height: Int, channels: IntArray, levels: FloatArray
    ): Boolean = runCatching {
        run {
            if (pixelStride <= 0 || rowStride <= 0 || width < 2 || height < 2) return@run false
            val lastReadable = buffer.limit() - 2
            val stepX = maxOf(2, (width / 96) and 1.inv())
            val stepY = maxOf(2, (height / 72) and 1.inv())
            val perSite = Array(4) { IntArray(((width + stepX - 1) / stepX) * ((height + stepY - 1) / stepY)) }
            var n = 0
            var y = 0
            while (y + 1 < height) {
                var x = 0
                while (x + 1 < width) {
                    val base = y.toLong() * rowStride + x.toLong() * pixelStride
                    val last = base + rowStride + pixelStride
                    if (last > lastReadable) break
                    perSite[0][n] = buffer.getShort(base.toInt()).toInt() and 0xffff
                    perSite[1][n] = buffer.getShort((base + pixelStride).toInt()).toInt() and 0xffff
                    perSite[2][n] = buffer.getShort((base + rowStride).toInt()).toInt() and 0xffff
                    perSite[3][n] = buffer.getShort(last.toInt()).toInt() and 0xffff
                    n++
                    x += stepX
                }
                y += stepY
            }
            if (n < 16) return@run false
            fun pct(sorted: IntArray, p: Double) = sorted[((n - 1) * p).toInt()]
            val names = arrayOf("R", "Gr", "Gb", "B")
            val parts = (0..3).map { ch ->
                val site = channels[ch]
                val sorted = perSite[site].copyOf(n).also { it.sort() }
                "${names[ch]}=${pct(sorted, 0.01)}/${pct(sorted, 0.05)}/${pct(sorted, 0.5)}" +
                    "(blk ${String.format(java.util.Locale.US, "%.1f", levels[site])})"
            }
            Log.i("RawLensLevels", "VF channel floor $stage p1/p5/p50 n=$n ${parts.joinToString(" ")}")
            val p1 = IntArray(4); val p5 = IntArray(4); val blk = FloatArray(4)
            for (ch in 0..3) {
                val sorted = perSite[channels[ch]].copyOf(n).also { it.sort() }
                p1[ch] = pct(sorted, 0.01); p5[ch] = pct(sorted, 0.05); blk[ch] = levels[channels[ch]]
            }
            SessionStreamSelection.rawSensorBlackMismatch(p1, p5, blk)
        }
    }.getOrDefault(false)

    /**
     * Zero-copy branch: hand the gralloc [HardwareBuffer] reference to the GL worker,
     * which imports it as an EGLImage and samples the Bayer quad in the fragment
     * shader. A controller lease keeps the camera Image acquired until GPU reads
     * finish; holding a HardwareBuffer reference alone cannot prevent HAL reuse.
     * Returns false to fall through to the NEON sampler.
     */
    /** Tiny per-frame lens-shading snapshot: HAL map bytes stay on the camera thread,
     * the GL worker only uploads the small float texture. Null model = identity. */
    private class VfLensSnapshot(
        val gains: FloatArray?,
        val rows: Int,
        val cols: Int,
        val left: Int,
        val top: Int,
        val right: Int,
        val bottom: Int,
        val apply: Boolean,
        val model: LensShadingModel?,
        val pattern: BayerPattern?
    ) {
        companion object {
            val IDENTITY = VfLensSnapshot(null, 1, 1, 0, 0, 1, 1, false, null, null)
        }
    }

    private fun snapshotLens(
        c: CameraCharacteristics, result: CaptureResult?, imageWidth: Int, imageHeight: Int
    ): VfLensSnapshot {
        val readout = LapisRootSession.spec(c)?.takeIf {
            it.metadataVerified && it.width == imageWidth && it.height == imageHeight
        }
        // SENSOR_INFO_LENS_SHADING_APPLIED only describes sensor-side correction.
        // A returned map still describes residual correction (as in the save path).
        // 1 Hz re-verify: skip the per-frame gain-copy + content hash while a
        // snapshot is cached. Active bounds are session-invariant for one
        // characteristics instance, so the cached verdict stays exact.
        val cachedSnap = lensCacheSnapshot
        if (cachedSnap != null && !VfGpuImport.shouldRecheckLensMap(
                SystemClock.elapsedRealtime(), lensRecheckMs,
                lensRecheckChars === c, hasCached = true
            )
        ) {
            return cachedSnap
        }
        // Verified root sessions return a residual map for the actual readout.
        // Match the save path: span the complete buffer, including in-sensor
        // crop modes, rather than stretching/cropping it using stale stock bounds.
        val active = if (readout != null) Rect(0, 0, imageWidth, imageHeight)
            else c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val left = active?.left ?: 0
        val top = active?.top ?: 0
        val right = active?.right ?: imageWidth
        val bottom = active?.bottom ?: imageHeight
        val map = try {
            result?.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
        } catch (_: Exception) {
            null
        } ?: return VfLensSnapshot(null, 1, 1, left, top, right, bottom, false, null, null)
        return try {
            val rows = map.rowCount
            val cols = map.columnCount
            if (rows <= 0 || cols <= 0) return VfLensSnapshot(null, 1, 1, left, top, right, bottom, false, null, null)
            val gains = FloatArray(map.gainFactorCount)
            map.copyGainFactors(gains, 0)
                LensShadingStrength.apply(gains)
            if (gains.size != rows * cols * 4 || gains.any { !it.isFinite() || it < 1f }) {
                return VfLensSnapshot(null, 1, 1, left, top, right, bottom, false, null, null)
            }
            // The HAL map is static per session: reuse the cached snapshot (gains
            // array + model) while size, content and active bounds are unchanged
            // instead of reallocating on every camera-thread frame.
            val hash = VfGpuImport.lensContentKey(cols, rows, gains)
            lensRecheckMs = SystemClock.elapsedRealtime()
            lensRecheckChars = c
            val cached = lensCacheSnapshot
            if (hash == lensCacheHash && cached != null && cached.apply &&
                cached.left == left && cached.top == top &&
                cached.right == right && cached.bottom == bottom
            ) {
                return cached
            }
            val cfaInt = c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
            val pattern = try {
                if (cfaInt == null) null else BayerPattern.fromCamera2(cfaInt)
            } catch (_: Exception) {
                null
            }
            val model = try {
                LensShadingModel(rows, cols, gains, IntRectSnapshot(left, top, right, bottom), false)
            } catch (_: Exception) {
                null
            }
            VfLensSnapshot(gains, rows, cols, left, top, right, bottom, model != null, model, pattern)
                .also { lensCacheHash = hash; lensCacheSnapshot = it }
        } catch (_: Exception) {
            VfLensSnapshot(null, 1, 1, left, top, right, bottom, false, null, null)
        }
    }

    private fun FrameState.applyLens(lens: VfLensSnapshot, left: Int, top: Int, step: Int) {
        if (lens.apply && lens.gains != null) {
            lensGains = lens.gains
            lensRows = lens.rows
            lensCols = lens.cols
            lensApply = true
        } else {
            lensGains = null
            lensRows = 1
            lensCols = 1
            lensApply = false
        }
        lensLeft = lens.left
        lensTop = lens.top
        lensRight = lens.right
        lensBottom = lens.bottom
        quadLeft = left
        quadTop = top
        quadStep = step
    }

    /** Feeds [steadyView] on a long lens; false when the viewfinder is not to be held still. Camera thread. */
    private fun followScene(
        plane: () -> Image.Plane, layout: VfCpuRows.Layout, packed: PackedRawFormat?, c: CameraCharacteristics,
        full: VfQuadGeometry, zoom: Float, channels: IntArray, levels: FloatArray, white: Float, now: Long
    ): Boolean {
        if (!steady || recordMode || videoLook != null || QuadCrop.activeOrder >= 0 ||
            packed == null && layout.pixelStride != 2) return false.also { steadyView.reset() }
        if (focalFor !== c) {
            focalFor = c
            focalMm = if (c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT) 0f
                else VfLensFocal.of(c) ?: 0f
        }
        if (focalMm * zoom < SteadyView.MIN_FOCAL_MM) return false.also { steadyView.reset() }
        // The rows are read where they lie, a few thousand places of them.
        val rows = plane()
        val source = rows.buffer.duplicate().order(ByteOrder.nativeOrder())
        val base = source.position()
        val stride = rows.rowStride
        val ax = channels[1] % 2
        val ay = channels[1] / 2
        val bx = channels[2] % 2
        val by = channels[2] / 2
        val black = levels[1] + levels[2]
        val gain = 1f / (2f * white - black).coerceAtLeast(1f)
        val greens = if (packed == null) SteadyView.Greens { x, y ->
            val a = source.getShort(base + (y + ay) * stride + (x + ax) * 2).toInt() and 0xffff
            val b = source.getShort(base + (y + by) * stride + (x + bx) * 2).toInt() and 0xffff
            (a + b - black) * gain
        } else SteadyView.Greens { x, y ->
            (RawPackedUnpacker.pointCode(source, base + (y + ay) * stride, x + ax, packed) +
                RawPackedUnpacker.pointCode(source, base + (y + by) * stride, x + bx, packed) - black) * gain
        }
        val w = full.width * full.step
        val h = full.height * full.step
        val vw = (w / zoom).toInt()
        val vh = (h / zoom).toInt()
        steadyView.next(full.left + (w - vw) / 2, full.top + (h - vh) / 2, vw, vh, now, listOf(c, full, zoom, packed), greens)
        return true
    }

    private fun offerGpu(
        image: Image, rows: () -> Image.Plane, layout: VfCpuRows.Layout, c: CameraCharacteristics, result: CaptureResult?,
        now: Long, left: Int, top: Int, width: Int, height: Int, step: Int,
        channels: IntArray, levels: FloatArray, white: Float, lens: VfLensSnapshot, raw10: Boolean = false
    ): Boolean {
        // Vulkan tier needs no ES3 (it renders through the ESSL 1.00 program); the
        // EGL-direct tier needs the ES3 Bayer program. Either routes to gpuDraw.
        val vulkanViable = VfVulkan.available && !vulkanDisabledForSession
        val eligibility = VfGpuImport.checkEligible(
            layout.pixelStride, layout.rowStride, image.width,
            glEs3, VfEglImport.available, gpuDisabledForSession
        )
        if (!raw10 && !vulkanViable && !eligibility.eligible) {
            logFallbackOnce(eligibility.reason)
            return false
        }
        val buffer = try {
            image.hardwareBuffer
        } catch (_: Exception) {
            null
        }
        if (buffer == null) {
            logFallbackOnce("hardware-buffer-null")
            return false
        }
        val lease = RawImageOwnership.borrow(image) ?: run {
            buffer.close()
            return false
        }
        val frame = GpuFrame(buffer, lease)
        try {
            frame.width = width
            if (!cpuRows.wanted) frame.rowsLeftOut = true else runCatching {
                val plane = rows()
                val bytes = (plane.rowStride.toLong() * image.height).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                if (bytes > 0 && bytes <= plane.buffer.remaining()) {
                    val view = plane.buffer.duplicate()
                    view.position(plane.buffer.position())
                    view.limit(plane.buffer.position() + bytes)
                    frame.planeBytes = view.slice().order(plane.buffer.order())
                    frame.planeByteCount = bytes
                }
            }
            frame.height = height
            frame.left = left
            frame.top = top
            frame.step = step
            frame.raw10 = raw10
            frame.pitch = if (raw10) layout.rowStride else layout.rowStride / layout.pixelStride
            channels.copyInto(frame.channels)
            levels.copyInto(frame.levels)
            frame.white = white
            frame.signal = vfInputSignal
            frame.rawWidth = image.width
            frame.rawHeight = image.height
            snapshotRenderState(c, result, channels, frame, now)
            frame.applyLens(lens, left, top, step)
            frame.view = offeredView
            frame.timestamp = now
            // Leave camera-handler time for metadata, shutter and timeout callbacks on
            // slower devices. Rendering stays latest-only instead of building latency.
            noteSampleCost(now, throttleCpuCopy = false)
            synchronized(lock) {
                frame.epoch = epoch
                // Only one path renders: a GPU frame supersedes any queued CPU frame.
                pending?.let(free::addLast)
                pending = null
                gpuPending?.close()
                gpuPending = frame
            }
            worker.removeCallbacks(gpuDraw)
            worker.post(gpuDraw)
            vfWorkOutstanding = true
            return true
        } catch (failure: Exception) {
            frame.close()
            throw failure
        }
    }

    /** Packed RAW10 has one GPU tier, the camera buffer read in place; without it the CPU samples. */
    private fun raw10GpuViable() = VfVulkan.available && !vulkanDisabledForSession && !vulkanZeroCopyDisabled

    /** RAW10 pictures still to compare with the CPU's reading. GL worker; reset per session on the camera thread. */
    @Volatile private var raw10ChecksLeft = RAW10_CHECKS
    @Volatile private var raw10CheckIn = 0

    /**
     * The GPU cannot map this phone's RAW10 buffers (gralloc before 4.1 refuses GPU_DATA_BUFFER on them; OnePlus
     * Nord CE 3 Lite, Adreno 619): the rows go through [raw10Copy], one copy per frame. GL worker only.
     */
    private var raw10Copies = false
    private var raw10Copy: android.hardware.HardwareBuffer? = null
    private var raw10CopyBytes = 0

    /** This frame's rows in a buffer of our own that the GPU reads. The dispatch waits, so one is enough. */
    private fun copyRaw10(frame: GpuFrame): android.hardware.HardwareBuffer? {
        val plane = frame.planeBytes ?: return null
        val bytes = frame.planeByteCount
        if (bytes <= 0) return null
        // Whole rows: the HAL's plane may end before the last row's padding.
        val size = maxOf(bytes, frame.pitch * frame.buffer.height)
        if (raw10Copy == null || raw10CopyBytes != size) {
            raw10Copy?.close()
            raw10Copy = VfEglImport.createBlobBayerInput(frame.pitch, (size / frame.pitch + 2) / 2)
            raw10CopyBytes = size
        }
        return raw10Copy?.takeIf { VfEglImport.blitRowsToBlob(it, plane, bytes, frame.pitch, frame.top, frame.step, frame.height) == 0 }
    }

    private val glesPlane = GlesRawPlane()
    private var glesPlaneMarked = false

    private fun glesPlaneDue(frame: GpuFrame) = glEs3 && adreno && !onePassBlocked && !glesPlane.refused &&
        (if (frame.raw10) raw10Copies else vulkanZeroCopyDisabled) && rawBytes(frame) % 8 == 0L

    /** This frame's picture is still compared with, or made from, the rows the CPU sees. GL worker only. */
    private fun readsRows(frame: GpuFrame) = (frame.raw10 && (raw10Copies || raw10ChecksLeft > 0)) ||
        (glesPlane.checking && glesPlaneDue(frame))

    /** [GlesRawPlane]'s texture of [frame], or 0 where Vulkan reads the camera itself or GLES cannot. GL worker only. */
    private fun drawGlesPlane(frame: GpuFrame): Int {
        if (!glesPlaneDue(frame)) return 0
        // Still set from an earlier run: the driver took the app down here.
        if (!glesPlaneMarked && glesPlane.draws == 0) {
            if (onePassPrefs.getString("plane_trying", null) == onePassBuild || !storageReadsPossible()) return 0
            glesPlaneMarked = true
            onePassPrefs.edit().putString("plane_trying", onePassBuild).commit()
        }
        val texture = glesPlane.draw(frame.buffer, rawBytes(frame), GlesRawPlane.Input(
            frame.width, frame.height, frame.left, frame.top, frame.step, frame.pitch, frame.raw10, frame.channels, frame.levels, frame.white
        ), frame.planeBytes)
        if (glesPlaneMarked && (texture == 0 || glesPlane.draws >= GLES_PLANE_SAFE_DRAWS)) clearGlesPlaneMark()
        return texture
    }

    private fun clearGlesPlaneMark() {
        if (!glesPlaneMarked) return
        glesPlaneMarked = false
        onePassPrefs.edit().remove("plane_trying").apply()
    }

    /** RAW10 buffers are opened by their memory file ([VfVulkan.raw10ByFileNative]). GL worker only. */
    private var raw10File = false
    private var raw10FileMarked = false

    /**
     * Adreno 650 / 660 drivers refuse a RAW10 buffer in Vulkan and GLES, but map its memory file. Only there: the
     * import bends the Vulkan rules, so a marker outlives a crash and the first pictures are compared.
     */
    private fun startRaw10File(frame: GpuFrame): Boolean {
        if (raw10File || !adreno || onePassPrefs.getString("raw10_file", null) == onePassBuild) return false
        if (glEs3 && VfEglImport.bindRawBuffer(frame.buffer, rawBytes(frame))) return false   // GLES reads it by the rules.
        onePassPrefs.edit().putString("raw10_file", onePassBuild).commit()
        raw10FileMarked = true
        raw10File = true
        VfVulkan.raw10ByFileNative(true)
        return true
    }

    /** The marker of [startRaw10File] stays only when the way failed. */
    private fun clearRaw10FileMark() {
        if (!raw10FileMarked) return
        raw10FileMarked = false
        onePassPrefs.edit().remove("raw10_file").apply()
    }

    private fun copyRaw10FromNow(why: String) {
        if (raw10File) {
            raw10FileMarked = false
            onePassPrefs.edit().putString("raw10_file", onePassBuild).apply()
            VfVulkan.raw10ByFileNative(false)
        }
        raw10File = false
        raw10Copies = true
        Log.i("RawViewfinder", "VF RAW10 buffer not readable by the GPU ($why); copying the rows")
    }

    /** Vulkan reads the packed camera rows into the export. True: the export is fit to show. GL worker only. */
    private fun drawRaw10(frame: GpuFrame): Boolean {
        var code = runVulkanSuperpixel(frame, VulkanTier.BUFFER)
        if (code == VfVulkan.INPUT_IMPORT_FAILED && !raw10Copies) {
            if (startRaw10File(frame)) code = runVulkanSuperpixel(frame, VulkanTier.BUFFER)
            if (code == VfVulkan.INPUT_IMPORT_FAILED) {
                copyRaw10FromNow("import refused")
                code = runVulkanSuperpixel(frame, VulkanTier.BUFFER)
            }
        }
        if (code == VfVulkan.BUSY) { noteVulkanBusy(); return false }
        if (code != VfVulkan.OK || vulkanExport == null) {
            noteVulkanFailure(VfVulkan.describe(code), VulkanTier.BUFFER)
            return false
        }
        if (raw10ChecksLeft <= 0 || raw10CheckIn-- > 0) return true
        // The export may still be on its way to the screen from the last frame.
        glFinish()
        val plane = frame.planeBytes
        val (iparams, fparams) = superpixelParams(frame)
        return when (val verdict = if (plane == null) -1 else
            VfVulkan.checkRaw10Native(plane, frame.planeByteCount, iparams, fparams)) {
            1 -> {
                if (--raw10ChecksLeft == 0) {
                    clearRaw10FileMark()
                    Log.i("RawViewfinder", "VF RAW10 on the GPU verified (${frame.width}x${frame.height}, " +
                        "${if (raw10Copies) "copied rows" else if (raw10File) "camera memory by file" else "camera memory"})")
                }
                true
            }
            // Dark or flat: a wrong read could hide in it. Show it and look again in a second.
            2 -> { raw10CheckIn = RAW10_RECHECK_FRAMES; true }
            else -> if (raw10File) {
                copyRaw10FromNow(if (verdict == 0) "picture differs" else "picture not checkable")
                raw10ChecksLeft = RAW10_CHECKS
                drawRaw10(frame)
            } else {
                latchVulkanSubTier(VulkanTier.BUFFER, if (verdict == 0) "raw10-differs" else "raw10-uncheckable")
                false
            }
        }
    }

    /** NEON CPU fallback: native-sampled superpixel; lens shading stays in-shader. */
    private fun offerCpu(
        buffer: ByteBuffer, rowStride: Int, pixelStride: Int, c: CameraCharacteristics, result: CaptureResult?,
        now: Long, left: Int, top: Int, width: Int, height: Int, step: Int,
        channels: IntArray, levels: FloatArray, white: Float, lens: VfLensSnapshot, packed: PackedRawFormat?
    ) {
        val frame = synchronized(lock) {
            // Replace pending before borrowing: a slow renderer never builds a queue.
            pending?.let(free::addLast)
            pending = null
            // A CPU frame supersedes any queued GPU frame: only one path renders.
            gpuPending?.close()
            gpuPending = null
            if (free.isEmpty()) return
            free.removeFirst().also { it.epoch = epoch }
        }
        try {
            frame.width = width
            frame.height = height
            frame.pixels.clear()
            frame.halfOutput = glEs3
            val copyStartedNs = System.nanoTime()
            VfCpuNeon.copy(buffer, rowStride, pixelStride, left, top,
                width, height, step, channels, levels, white, frame.pixels, halfOutput = frame.halfOutput, packed = packed)
            noteNeonSample(copyStartedNs, width, height)
            snapshotRenderState(c, result, channels, frame, now)
            frame.applyLens(lens, left, top, step)
            frame.view = offeredView
            frame.timestamp = now
            // Leave camera-handler time for metadata, shutter and timeout callbacks on
            // slower devices. Rendering stays latest-only instead of building latency.
            noteSampleCost(now)
            synchronized(lock) {
                if (frame.epoch != epoch) { free.addLast(frame); return }
                pending?.let(free::addLast)
                pending = frame
            }
            worker.removeCallbacks(draw)
            worker.post(draw)
            vfWorkOutstanding = true
        } catch (failure: Exception) {
            synchronized(lock) { free.addLast(frame) }
            throw failure
        }
    }

    private fun logFallbackOnce(reason: String) {
        if (reason == lastFallbackReason) return
        lastFallbackReason = reason
        Log.i("RawViewfinder", "VF NEON fallback: $reason")
    }

    /**
     * Sampler-only cost accounting for the NEON fallback: [noteSampleCost]
     * covers the whole offer (lens snapshot, EV estimate), this isolates the
     * native copy so field logs show which half regressed. Camera thread only.
     */
    private fun noteNeonSample(copyStartedNs: Long, width: Int, height: Int) {
        neonAccumNs += System.nanoTime() - copyStartedNs
        neonSamples++
        val now = SystemClock.elapsedRealtime()
        if (now - lastNeonLogMs < NEON_LOG_INTERVAL_MS || neonSamples == 0) return
        lastNeonLogMs = now
        val avgMs = neonAccumNs / 1_000_000f / neonSamples
        Log.i("RawViewfinder", String.format(java.util.Locale.US,
            "NEON sample: avg %.1f ms over %d frames (%dx%d)",
            avgMs, neonSamples, width, height))
        neonAccumNs = 0L
        neonSamples = 0
    }

    /**
     * PROGRAM, shutter priority and night show every frame at the exposure a still
     * would get now ([DigitalGain.viewfinderGainFor]), so a new exposure shows at
     * once, while the adaptive EV was metered on an older one and followed up to
     * half a second later: the picture got too bright, then dark again. Move the EV
     * the opposite way in the same frame; the next reading confirms it.
     */
    private fun followProgramExposure() {
        // Without the digital gain: saves meter the plain RAW and add that gain on top.
        val total = DigitalGain.programSensorTotal
        val ev = if (total > 0.0 && DigitalGain.requestedIso == null) kotlin.math.log2(total) else Double.NaN
        val moved = ev - previewProgramEv
        previewProgramEv = ev
        if (!previewEvSeeded || !moved.isFinite() || moved == 0.0) return
        val shift = (moved * previewExposureStrength).toFloat()
        targetPreviewEv = (targetPreviewEv - shift).coerceIn(-MAX_PREVIEW_EV, MAX_PREVIEW_EV)
        previewExposureEv = (previewExposureEv - shift).coerceIn(-MAX_PREVIEW_EV, MAX_PREVIEW_EV)
    }

    /**
     * 2 Hz adaptive preview-EV refresh: the same percentile statistic the saved
     * JPEG uses, on a coarse grid (≤4096 samples, sub-millisecond). Writes the
     * target only; snapshotRenderState ramps the applied value toward it every
     * offered frame so pans glide instead of stepping. Camera thread only.
     */
    private fun updatePreviewExposure(
        plane: () -> ByteBuffer, rowStride: Int, pixelStride: Int, left: Int, top: Int, width: Int, height: Int, step: Int,
        levels: FloatArray, white: Float, now: Long, lens: VfLensSnapshot = VfLensSnapshot.IDENTITY,
        ev100: Double? = null, channels: IntArray? = null,
        /** ISO x ns the frame was taken with; 0 = unknown. */
        frameTotal: Double = 0.0
    ) {
        val strength = previewExposureStrength
        if (!renderJpeg || strength <= 0f) {
            if (previewExposureEv != 0f) previewExposureEv = 0f
            targetPreviewEv = 0f
            previewEvSeeded = false
            smoothColorSeeded = false
            return
        }
        if (now - lastPreviewEvMs < PREVIEW_EV_INTERVAL_MS) return
        lastPreviewEvMs = now
        val tuning = AdaptiveExposureTuning(
            // Takes meter for neutral grey: the photo offset belongs to the photo tone curve.
            middleGreyTarget = if (videoLook != null) 0.18 else previewMiddleGreyTarget,
            skyProtection = previewSkyProtection,
            useNetwork = previewUseNetwork,
            nightLook = previewNightLook,
            biasEv = previewBiasEv,
            maxLiftEv = previewMaxLiftEv,
            centerWeight = previewCenterWeight,
            focusX = previewFocusX,
            focusY = previewFocusY
        ).bounded()
        val buffer = plane()
        val correction = VfGpuImport.estimatePreviewCorrectionEv(
            buffer, rowStride, pixelStride,
            left, top, width, height, step, levels, white, previewEvWorkspace,
            lens = lens.model, pattern = lens.pattern, tuning = tuning, ev100 = ev100, sceneOut = ltmScene
        )
        if (ltmEnabled) updateLtmInputs(buffer, rowStride, pixelStride, left, top, width, height, step, levels, white, channels, now)
        if (!correction.isFinite()) return
        followProgramExposure()
        // The frame may still carry an older exposure than the one shown: refer the reading to the latter.
        val behind = if (previewProgramEv.isFinite() && frameTotal > 0.0)
            kotlin.math.log2(frameTotal) - previewProgramEv else 0.0
        val applied = ((correction + behind) * strength).toFloat().coerceIn(-MAX_PREVIEW_EV, MAX_PREVIEW_EV)
        targetPreviewEv = if (!previewEvSeeded) applied
            else AdaptiveDevelopmentExposure.chaseToward(targetPreviewEv, applied, PREVIEW_EV_DEADBAND)
        if (!previewEvSeeded) {
            // Snap on seed: no startup ramp from 0 on session/mode entry.
            previewEvSeeded = true
            previewExposureEv = applied
        }
    }

    /** Camera thread, at the preview meter's pace: LTM night now, LTM shadow noise every second. */
    private fun updateLtmInputs(
        buffer: ByteBuffer, rowStride: Int, pixelStride: Int, left: Int, top: Int, width: Int, height: Int, step: Int,
        levels: FloatArray, white: Float, channels: IntArray?, now: Long
    ) {
        ltmNight = Ltm.night(ltmScene[0], previewNightLook.toFloat())
        if (channels == null || now - lastLtmNoiseMs < LTM_NOISE_INTERVAL_MS) return
        lastLtmNoiseMs = now
        val luma = LtmLive.luma(smoothCamToAces, previewExposureEv)
        if (luma.all { it == 0f }) return
        val noise = runCatching {
            VfGpuImport.estimateLtmNoise(buffer, rowStride, pixelStride, left, top, width, height, step,
                levels, white, channels, luma)
        }.getOrDefault(Float.NaN)
        if (noise.isFinite()) ltmNoise = if (ltmNoise.isFinite()) ltmNoise + (noise - ltmNoise) * 0.5f else noise
    }

    /**
     * GL worker, right before the display draw of [prog] (uniforms and quad already set): the
     * scene-linear pre-pass, reduce and solve, then the display pass with the gain. Any failure
     * turns LTM off for this GL session and leaves the draw as it was.
     */
    private fun ltmPrepass(prog: Int, jpegLoc: Int, flagLoc: Int, positionLoc: Int, uvLoc: Int,
                           frameW: Int, frameH: Int, restoreQuad: () -> Unit) {
        if (flagLoc < 0) return
        val window = ltmWindow
        if (!ltmEnabled || !jpegBound || !ltmSupported || ltmFailed || window == null || ltmMapper == null) {
            glUniform1i(flagLoc, 0)
            ltmSeeded = false
            return
        }
        val viewport = IntArray(4)
        try {
            ensureLtmTarget(frameW, frameH)
            glGetIntegerv(GL_VIEWPORT, viewport, 0)
            glBindFramebuffer(GL_FRAMEBUFFER, ltmFbo)
            glViewport(0, 0, ltmTargetW, ltmTargetH)
            glUniform1i(jpegLoc, 2)
            glUniform1i(flagLoc, 0)
            // Target row y must hold frame v = (y + 0.5) / h: the grid stores row r from target rows
            // r * cell and the display pass reads it back at frame v. Rotation 0 puts v = 1 on the
            // bottom vertex (target row 0) and mirrors the whole field; 180 + mirror = (u, 1 - v).
            bindQuadAttribs(positionLoc, uvLoc, 180, true, warp = false)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glViewport(viewport[0], viewport[1], viewport[2], viewport[3])
            val engine = ltm ?: GlesLtm(GlesLtm.load(context.assets)).also { ltm = it }
            engine.prepare(ltmTargetW, ltmTargetH)
            engine.reduce(ltmTarget)
            // Ease scene changes; a slider the user moves shows at once.
            val look = ltmSettings
            engine.solve(window, look, ltmNight,
                noise = ltmNoise, blend = if (ltmSeeded && look == ltmSolved) LTM_CURVE_BLEND else 1f)
            ltmSolved = look
            ltmSeeded = true
            glUseProgram(prog)
            glUniform1i(jpegLoc, 1)
            engine.bindApply(prog, GlesLtm.AB_UNIT, GlesLtm.CURVE_UNIT)
            // The grid spans the whole frame: the display pass passes frame uv.
            glUniform2f(glGetUniformLocation(prog, "u_ltm_scale"), 1f, 1f)
            glUniform1i(flagLoc, 1)
        } catch (failure: Exception) {
            ltmFailed = true
            Log.w("RawViewfinder", "VF local tone mapping failed; off for this session", failure)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            if (viewport[2] > 0) glViewport(viewport[0], viewport[1], viewport[2], viewport[3])
            glUseProgram(prog)
            glUniform1i(jpegLoc, 1)
            glUniform1i(flagLoc, 0)
        }
        restoreQuad()
    }

    /** Scene-linear target: long edge [LTM_TARGET_EDGE], 4 px per grid cell, frame aspect. */
    private fun ensureLtmTarget(frameW: Int, frameH: Int) {
        val long = maxOf(frameW, frameH).coerceAtLeast(1)
        fun edge(v: Int) = (Math.round(LTM_TARGET_EDGE.toFloat() * v / long / 4f) * 4).coerceAtLeast(16)
        val w = edge(frameW)
        val h = edge(frameH)
        if (w == ltmTargetW && h == ltmTargetH && ltmFbo != 0) return
        releaseLtmTarget()
        val ids = IntArray(1)
        glGenTextures(1, ids, 0); ltmTarget = ids[0]
        // Spare unit, unbound after: the target never sits on a sampler unit (feedback loop).
        glActiveTexture(GL_TEXTURE0 + GlesLtm.SCRATCH_UNIT)
        glBindTexture(GL_TEXTURE_2D, ltmTarget)
        GLES30.glTexStorage2D(GL_TEXTURE_2D, 1, GLES30.GL_RGBA16F, w, h)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glBindTexture(GL_TEXTURE_2D, 0)
        glActiveTexture(GL_TEXTURE0)
        glGenFramebuffers(1, ids, 0); ltmFbo = ids[0]
        glBindFramebuffer(GL_FRAMEBUFFER, ltmFbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ltmTarget, 0)
        val status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glActiveTexture(GL_TEXTURE0)
        check(status == GL_FRAMEBUFFER_COMPLETE) { "LTM target incomplete 0x${status.toString(16)}" }
        ltmTargetW = w
        ltmTargetH = h
    }

    private fun releaseLtmTarget() {
        if (ltmFbo != 0) glDeleteFramebuffers(1, intArrayOf(ltmFbo), 0)
        if (ltmTarget != 0) glDeleteTextures(1, intArrayOf(ltmTarget), 0)
        ltmFbo = 0; ltmTarget = 0; ltmTargetW = 0; ltmTargetH = 0
    }

    /** ES 3.1 compute and a renderable half-float target. */
    private fun ltmCapable(): Boolean {
        val version = glGetString(GL_VERSION) ?: return false
        val m = Regex("OpenGL ES (\\d+)\\.(\\d+)").find(version) ?: return false
        val major = m.groupValues[1].toInt(); val minor = m.groupValues[2].toInt()
        if (major < 3 || (major == 3 && minor < 1)) return false
        if (major == 3 && minor >= 2) return true
        val ext = glGetString(GL_EXTENSIONS) ?: return false
        return "GL_EXT_color_buffer_half_float" in ext || "GL_EXT_color_buffer_float" in ext
    }

    private var videoCcmFor: CameraCharacteristics? = null
    private var videoStaticCcm: FloatArray? = null
    private var videoLiveCcmRejected = false

    /**
     * The matrix a take would use ([EncodedVideoRecorder] takeCcm): the HAL's while it keeps white
     * white, else the calibrated one. Without it a phone whose HAL reports none would show the
     * video look through an identity matrix. Camera thread only.
     */
    private fun repairVideoMatrix(c: CameraCharacteristics, result: CaptureResult?, out: FrameState) {
        if (videoCcmFor !== c) {
            videoCcmFor = c
            videoLiveCcmRejected = false
            videoStaticCcm = EncodedVideoColor.readForwardPair(c)?.let {
                EncodedVideoColor.staticCcm(it.fm1, it.fm2, it.illuminant1, it.illuminant2)
            }
        }
        val live = FloatArray(9) { out.matrix[it % 3 * 3 + it / 3] } // column-major to row-major
        if (result?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM) != null && !videoLiveCcmRejected) {
            val gains = floatArrayOf(out.gains[0], (out.gains[1] + out.gains[2]) / 2f, out.gains[3])
            val neutral = result.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
                ?.let { n -> FloatArray(n.size) { n[it].toFloat() } }
            if (EncodedVideoColor.liveCcmUsable(live, gains, neutral)) return
            videoLiveCcmRejected = true
        }
        val ccm = videoStaticCcm ?: EncodedVideoColor.whitePreserving(live) ?: return
        for (row in 0..2) for (col in 0..2) out.matrix[col * 3 + row] = ccm[row * 3 + col]
    }

    /** Shared WYSIWYG snapshot: identical gains/matrix/JPEG/AgX for both paths. */
    private fun snapshotRenderState(
        c: CameraCharacteristics, result: CaptureResult?, channels: IntArray, out: FrameState, now: Long
    ) {
        val fallbackNeutral = wbFallbackNeutral
        val gains = result?.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val overrideNeutral = wbOverrideNeutral
        val overrideGains = wbOverrideGains
        val fallbackGains = overrideGains ?: fallbackNeutral?.let(RawWhiteBalanceFallback::gainsFor)
        val rawGains = if (fallbackGains != null) fallbackGains.copyOf() else floatArrayOf(
            gains?.red ?: 1f,
            (if (channels[1] / 2 == 0) gains?.greenEven else gains?.greenOdd) ?: 1f,
            (if (channels[2] / 2 == 0) gains?.greenEven else gains?.greenOdd) ?: 1f,
            gains?.blue ?: 1f
        ).let { if (overrideGains == null) AutoWbBias.gains(c, it) else it }
        var sanitized = false
        for (i in 0..3) {
            val clean = sanitizeWbGain(rawGains[i])
            if (clean != rawGains[i]) sanitized = true
            out.gains[i] = clean
        }
        val matrix = result?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        for (row in 0..2) for (col in 0..2) {
            val identity = if (row == col) 1f else 0f
            val raw = matrix?.getElement(col, row)?.toFloat() ?: identity
            val clean = sanitizeCcmElement(raw, identity)
            if (clean != raw) sanitized = true
            out.matrix[col * 3 + row] = clean
        }
        // A bogus HAL value here poisons every presented frame (NaN renders
        // black on Adreno), so a trigger is worth one field-diagnostic line.
        if (sanitized && !vfSanitizeLogged) {
            vfSanitizeLogged = true
            Log.w("RawViewfinder", "VF sanitized non-finite render gains/matrix (gains=${rawGains.joinToString(",")})")
        }
        // Calibrated JPEG color from the same characteristics/result keys the save
        // path freezes into RawFrameMetadata. Skipped entirely in RAW mode (the
        // Reinhard branch never samples these uniforms); in JPEG mode the static
        // DNG matrices re-read only when the characteristics identity changes and
        // the cache re-resolves only when the neutral/gains actually move, so the
        // steady-state cost is one result lookup plus small-array comparisons.
        // out.gains/out.matrix above are the sanitized HAL values the fallback needs.
        if (renderJpeg) {
            // Same instance while nothing changed; a phone with plain sRGB matrices follows its frames.
            val color = CameraColorRepair.of(c, matrix?.toImmutableDoubles()?.toDoubleArray())
            if (color !== calibColor) {
                calibColor = color
                calibStaticMats = listOf(color.calibration1, color.calibration2, color.forwardMatrix1, color.forwardMatrix2,
                    color.colorMatrix1, color.colorMatrix2).map { it?.toDoubleArray() }
                calibIlluminant1 = color.illuminant1
                calibIlluminant2 = color.illuminant2
            }
            val neutralNow = overrideNeutral?.copyOf() ?: (fallbackNeutral?.copyOf()
                ?: result?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.let { rationals ->
                    DoubleArray(rationals.size) { rationals[it].toDouble() }
                })?.let { AutoWbBias.neutral(c, it) }
            val gainsSensor = overrideGains ?: (fallbackGains
                ?: gains?.let { floatArrayOf(it.red, it.greenEven, it.greenOdd, it.blue) })
                ?.let { AutoWbBias.gains(c, it) }
            val calibrated = calibratedColorCache.resolve(
                calibStaticMats, calibIlluminant1, calibIlluminant2,
                neutralNow, gainsSensor, out.gains, out.matrix
            )
            // Per-frame approach toward the 2 Hz EV target and the AWB-gated
            // color target: pans ramp continuously instead of stepping.
            val dtMs = if (lastSmoothMs == 0L) 0L else (now - lastSmoothMs).coerceIn(0L, 1000L)
            lastSmoothMs = now
            followProgramExposure()
            if (previewEvSeeded) {
                previewExposureEv = VfGpuImport.smoothToward(previewExposureEv, targetPreviewEv, dtMs, PREVIEW_EV_TAU_MS)
            }
            if (!smoothColorSeeded) {
                smoothColorSeeded = true
                calibrated.cameraToAcescgColumnMajor.copyInto(smoothCamToAces)
                calibrated.cameraWhiteNormalized.copyInto(smoothCamWhite)
            } else {
                for (i in 0..8) smoothCamToAces[i] = VfGpuImport.smoothToward(
                    smoothCamToAces[i], calibrated.cameraToAcescgColumnMajor[i], dtMs)
                for (i in 0..2) smoothCamWhite[i] = VfGpuImport.smoothToward(
                    smoothCamWhite[i], calibrated.cameraWhiteNormalized[i], dtMs)
            }
            smoothCamToAces.copyInto(out.camToAces)
            smoothCamWhite.copyInto(out.camWhite)
        }
        val video = videoLook.takeIf { renderJpeg }
        if (video != null) repairVideoMatrix(c, result, out)
        // B&W photo mode: project every matrix row onto luma so the existing
        // shaders output grey. Zero extra GPU work (no pass, no branch).
        // Digital gain past the sensor ISO max (manual or PROGRAM AE): show it
        // in both preview modes so the VF matches the saved still.
        // PROGRAM also folds in the residual to the still's exposure (rawr), so
        // sensor steps and request latency never show; it may be below 1.
        val digitalGain = DigitalGain.viewfinderGainFor(frameIso(c, result),
            frameNanos(result),
            LapisRootSession.isoRange(c)?.upper)
        if (digitalGain != 1f && !renderJpeg) for (i in out.matrix.indices) out.matrix[i] *= digitalGain
        if (monoPreview && video == null) {
            foldLuma(out.matrix, LUMA_709)
            foldLuma(out.camToAces, LUMA_AP1)
        }
        // Snapshot the WYSIWYG render state with the frame so AgX slider moves
        // and RAW/JPEG switches never tear a frame in flight.
        out.jpeg = renderJpeg
        out.video = video
        out.photoLut = if (video != null) video.lut else previewPhotoLut
        out.displayP3 = previewP3 && video == null
        out.lensGreenRow = VfGpuImport.lensGreenRow(channels)
        out.exposureEv = previewExposureEv +
            (if (digitalGain > 0f) (kotlin.math.ln(digitalGain.toDouble()) / kotlin.math.ln(2.0)).toFloat() else 0f)
        // Log takes carry the gain alone: the recorder does not meter them.
        if (video != null) out.exposureEv = video.gainEv + (if (video.log) 0f else out.exposureEv)
        flashLog.add(flashMean, out.exposureEv.toDouble(), frameIso(c, result),
            frameNanos(result))?.takeIf { now - flashLoggedMs > 500 }?.let {
            flashLoggedMs = now
            Log.w("RawViewfinder", "VF flash: $it")
        }
        out.basicTone = basicTone
        out.agxPunchy = agxPunchy
        out.agxContrast = agxContrast
        out.agxSaturation = agxSaturation
        out.agxPurity = agxPurity
        out.agxHue = agxHue
        out.agxShadowEv = agxShadowEv
        out.agxHighlightEv = agxHighlightEv
        out.agxGamut = agxGamut
        out.highlightShoulder = highlightShoulder
        out.toneLook = toneLook
        out.shadowLift = shadowLift
        out.highlightRecovery = highlightRecovery
        out.rotation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        out.mirrored = c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
        expectFrameInterval(maxOf(result?.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L,
            frameNanos(result) ?: 0L))
    }

    /** Shared camera-thread cost accounting driving the debug overlay and throttle. */
    private fun noteSampleCost(now: Long, throttleCpuCopy: Boolean = true) {
        val costMs = (SystemClock.elapsedRealtime() - now).toFloat()
        if (costMs >= 34f && now - lastSlowOfferLogMs >= 1000L) {
            lastSlowOfferLogMs = now
            Log.i("RawViewfinder", "Slow RAW offer: ${costMs}ms interval=${sampleIntervalMs}ms")
        }
        copyAccumMs += costMs
        copySamples++
        if (copySamples >= 10) {
            statFrameMs = copyAccumMs / copySamples
            copyAccumMs = 0f
            copySamples = 0
        } else if (statFrameMs == 0f) {
            statFrameMs = costMs
        }
        // 30 Hz budget: floor sits just under the 33.3 ms camera period so a
        // 30 fps stream locks every frame; back off only when the copy itself
        // exceeds it. Previously max(34, copy*2) capped at ~15-25 fps.
        // Record/power-save modes raise the floor (never lowered here).
        sampleIntervalMs = if (throttleCpuCopy) max(minSampleIntervalMs, (SystemClock.elapsedRealtime() - now) * 2)
        else minSampleIntervalMs
    }

    /**
     * 2 frames in flight, shared by both paths: if the GPU is still presenting the
     * previous frame and a newer frame is already pending, the caller drops this one —
     * the worker never blocks behind the GPU and the camera thread never waits on a
     * swap. Non-blocking poll only. Runs on the GL worker.
     */
    private fun shouldDropForFence(): Boolean {
        val fence = previousFence
        if (!fencesEnabled || fence == null) return false
        val wait = GLES30.glClientWaitSync(fence, GLES30.GL_SYNC_FLUSH_COMMANDS_BIT, 0L)
        return (wait == GLES30.GL_TIMEOUT_EXPIRED || wait == GLES30.GL_WAIT_FAILED) &&
            synchronized(lock) { pending != null || gpuPending != null }
    }

    /** Shared present accounting: FPS average, active flags and reveal. GL worker only. */
    private fun noteFrameRendered(frameEpoch: Long, gpu: Boolean) {
        val renderNow = SystemClock.elapsedRealtime()
        if (lastRenderedTimestamp != 0L) {
            val delta = (renderNow - lastRenderedTimestamp).toFloat().coerceIn(1f, 5000f)
            frameIntervalsMs[frameIntervalCount % frameIntervalsMs.size] = delta
            frameIntervalCount++
            val n = minOf(frameIntervalCount, frameIntervalsMs.size)
            var sum = 0f
            for (i in 0 until n) sum += frameIntervalsMs[i]
            val avg = sum / n
            if (avg > 0f) statFps = 1000f / avg
        }
        lastRenderedTimestamp = renderNow
        statGlActive = true
        statStarved = false
        statGpuPath = gpu
        // Field telemetry for fps-drop diagnosis: rendered cadence next to the
        // camera's own interval separates app-side drops from a slow sensor
        // (long night exposures deliver <30 fps no viewfinder can exceed).
        if (renderNow - lastVfStatsLogMs >= VF_STATS_LOG_INTERVAL_MS) {
            lastVfStatsLogMs = renderNow
            Log.i("RawViewfinder", String.format(java.util.Locale.US,
                "VF stats: fps=%.1f gpu=%b jpeg=%b engine=%s vf=%dx%d camInterval=%dms",
                statFps, gpu, renderJpeg, engineMode.name,
                statVfWidth, statVfHeight, expectedIntervalMs))
        }
        stallCleared = false
        post { if (frameEpoch == synchronized(lock) { epoch } && SystemClock.elapsedRealtime() - lastDisplayed < max(2000L, expectedIntervalMs * 3) && alpha != 1f) alpha = 1f }
    }

    /** CPU-program tonemap uniforms shared by the CPU path and the Vulkan tier. */
    private fun applyCpuTonemap(state: FrameState, width: Int, height: Int) {
        glUniform4fv(gainsLoc, 1, state.gains, 0)
        glUniformMatrix3fv(colorLoc, 1, false, state.matrix, 0)
        glUniformMatrix3fv(camToAcesLoc, 1, false, state.camToAces, 0)
        glUniform3fv(cameraWhiteLoc, 1, state.camWhite, 0)
        glUniform1i(displayP3Loc, if (state.displayP3) 1 else 0)
        // JPEG preview needs the baked LUT; until the first bake lands, show the RAW preview.
        if (glEs3) photoLutGl.bind(program, state.photoLut)
        jpegBound = state.jpeg && state.video == null && toneLutGl.bind(program, TONE_LUT_UNIT, glEs3)
        glUniform1i(jpegLoc, if (jpegBound) 1 else 0)
        state.video?.bind(jpegLoc, videoLoc, videoToneLoc)
        glUniform1f(exposureEvLoc, state.exposureEv)
        glUniform1f(highlightsLoc, if (rebuildHighlights) 1f else 0f)
        glUniform1i(basicToneLoc, state.basicTone)
        aces2.bind(program, state.basicTone, state.toneLook)
        android.opengl.GLES20.glUniform2f(cameraToneLoc, state.shadowLift, state.highlightRecovery)
        glUniform1f(agxPunchyLoc, state.agxPunchy)
        glUniform1f(agxContrastLoc, state.agxContrast)
        glUniform1f(agxSaturationLoc, state.agxSaturation)
        glUniform1f(agxPurityLoc, state.agxPurity)
        glUniform1f(agxHueLoc, state.agxHue)
        glUniform1f(agxShadowEvLoc, state.agxShadowEv)
        glUniform1f(agxHighlightEvLoc, state.agxHighlightEv)
        glUniform1f(agxGamutLoc, state.agxGamut)
        glUniform1f(highlightShoulderLoc, state.highlightShoulder)
        bindLens(state, width, height)
    }

    /**
     * Hardware-accelerated lens-shading bind for the CPU program (also used by the
     * Vulkan tier, which renders through this program). Uploads the tiny RGBA16F
     * map when the per-frame snapshot changed size/content class, binds it to unit
     * 1 for the single hardware-filtered fetch, and pushes the quad geometry the
     * lens UV remap needs. Zero-copy is preserved: only this ~4 KB sidecar moves.
     * GL worker only.
     */
    private fun bindLens(state: FrameState, width: Int, height: Int) {
        val active = state.lensApply && glEs3 && lensTexture != 0 &&
            state.lensGains != null && state.lensCols > 0 && state.lensRows > 0
        if (active) uploadLensTexture(state)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, lensTexture)
        glActiveTexture(GL_TEXTURE0)
        glUniform1i(lensLoc, 1)
        glUniform2i(lensSizeLoc, state.lensCols, state.lensRows)
        glUniform4i(
            lensActiveLoc, state.lensLeft, state.lensTop,
            state.lensRight, state.lensBottom
        )
        glUniform1i(applyLensLoc, if (active) 1 else 0)
        glUniform1i(lensGreenRowLoc, state.lensGreenRow)
        glUniform2i(quadBaseLoc, state.quadLeft, state.quadTop)
        glUniform2i(frameSizeLoc, width, height)
        glUniform1i(stepLoc, state.quadStep)
    }

    /**
     * Upload the frame's lens map into the shared RGBA16F texture. GL worker only.
     * Two invariants: the bind/upload runs on texture unit 1 (unit 0 holds the
     * image at every call site — binding here used to white out the VF), and
     * uploads happen only when the map identity changes (the HAL map is static
     * per session; per-frame uploads stall the pipeline and heat the phone).
     */
    private fun uploadLensTexture(state: FrameState) {
        val gains = state.lensGains ?: return
        val cols = state.lensCols
        val rows = state.lensRows
        if (cols <= 0 || rows <= 0 || gains.size != cols * rows * 4) return
        val hash = VfGpuImport.lensContentKey(cols, rows, gains)
        if (lensTexture == lensUpTexture && cols == lensUpCols && rows == lensUpRows && hash == lensUpHash) return
        glActiveTexture(GL_TEXTURE1)
        try {
            val half = VfGpuImport.packLensHalf(gains)
            val bytes = ByteBuffer.allocateDirect(half.size * 2).order(ByteOrder.nativeOrder())
            bytes.asShortBuffer().put(half)
            bytes.position(0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lensTexture)
            if (cols != lensTexCols || rows != lensTexRows) {
                GLES30.glTexImage2D(
                    GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, cols, rows, 0,
                    GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, bytes
                )
                lensTexCols = cols
                lensTexRows = rows
            } else {
                GLES30.glTexSubImage2D(
                    GLES30.GL_TEXTURE_2D, 0, 0, 0, cols, rows,
                    GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, bytes
                )
            }
            lensUpTexture = lensTexture
            lensUpCols = cols
            lensUpRows = rows
            lensUpHash = hash
            if (!lensUploadLogged) {
                lensUploadLogged = true
                Log.i("RawViewfinder", "VF lens-shading RGBA16F active ${cols}x$rows")
            }
        } catch (failure: Exception) {
            Log.w("RawViewfinder", "VF lens upload failed; identity covers", failure)
        } finally {
            glActiveTexture(GL_TEXTURE0)
        }
    }

    /** Same single-fetch hardware bind for the ESSL 3.00 Bayer program. GL worker only. */
    private fun bindGpuLens(frame: GpuFrame) {
        val active = frame.lensApply && glEs3 && lensTexture != 0 &&
            frame.lensGains != null && frame.lensCols > 0 && frame.lensRows > 0
        if (active) uploadLensTexture(frame)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, lensTexture)
        glActiveTexture(GL_TEXTURE0)
        glUniform1i(gpuLensLoc, 1)
        glUniform2i(gpuLensSizeLoc, frame.lensCols, frame.lensRows)
        glUniform4i(
            gpuLensActiveLoc, frame.lensLeft, frame.lensTop,
            frame.lensRight, frame.lensBottom
        )
        glUniform1i(gpuApplyLensLoc, if (active) 1 else 0)
        glUniform1i(gpuLensGreenRowLoc, frame.lensGreenRow)
    }

    /**
     * Aspect-fill present viewport: the frame keeps its display aspect
     * (rotation swaps axes) and spans the surface edge to edge, cropping
     * the overflow symmetrically — no bars, no stretch. glClear is
     * viewport-scissored, so the viewport resets to the full surface before
     * the (first-frame) clear. GL worker only.
     */
    private fun coverPresentViewport(state: FrameState, sampledW: Int, sampledH: Int) {
        val rotation = state.rotation
        // A zoomed frame is a rounded piece: the whole picture's shape keeps the view from moving with the zoom.
        val frameW = state.view.shapeWidth.takeIf { it > 0 } ?: sampledW
        val frameH = state.view.shapeHeight.takeIf { it > 0 } ?: sampledH
        // The window can take its new size only after a swap: a size read once at
        // init would leave the picture in a corner of the surface.
        eglWindowSize(display, surface)?.let { (w, h) -> viewportWidth = w; viewportHeight = h }
        glViewport(0, 0, viewportWidth, viewportHeight)
        glClearColor(0f, 0f, 0f, 1f)
        glClear(GL_COLOR_BUFFER_BIT)
        val f = VfAspectFit.fill(viewportWidth, viewportHeight, frameW, frameH, rotation)
        glViewport(f[0], f[1], f[2], f[3])
        val rect = Rect(f[0], f[1], f[0] + f[2], f[1] + f[3])
        if (rect != lastContentRect) {
            lastContentRect.set(rect)
            try {
                onContentRectChanged?.invoke(VfContentGeometry(Rect(rect), frameW, frameH, rotation))
            } catch (_: Exception) {
                // A failing listener must never break the present path.
            }
        }
    }

    override fun setLensDistortion(cal: ProfileLensDistortion.Rational?) { lensDistortion = cal }

    /**
     * Mesh warp: regular display positions, UVs = where the corrected picture's point sits in the
     * distorted frame. Zero per-pixel cost; 32 x 24 cells stay within ~2 px at 4096 wide.
     */
    private fun bindMeshAttribs(position: Int, uv: Int, rotation: Int, mirrored: Boolean,
                                cal: ProfileLensDistortion.Rational, view: VfView) {
        val key = listOf(cal, rotation, mirrored, view)
        if (meshFor != key) {
            val count = MESH_COLS * MESH_ROWS * 6
            val pos = meshPositions ?: ByteBuffer.allocateDirect(count * 8).order(ByteOrder.nativeOrder())
                .asFloatBuffer().also { meshPositions = it }
            val tex = meshCoordinates ?: ByteBuffer.allocateDirect(count * 8).order(ByteOrder.nativeOrder())
                .asFloatBuffer().also { meshCoordinates = it }
            pos.clear(); tex.clear()
            fun vertex(i: Int, j: Int) {
                val x = i.toFloat() / MESH_COLS
                val y = j.toFloat() / MESH_ROWS
                // Same corner convention as the quad: view (x, y down) -> clip (2x-1, 1-2y).
                pos.put(2f * x - 1f).put(1f - 2f * y)
                val (u, v) = RawPreviewGeometry.sensorPoint(x, y, rotation, mirrored)
                val (su, sv) = ProfileLensDistortion.sourceUv(cal, view.u(u).toDouble(), view.v(v).toDouble())
                tex.put(view.frameU(su.toFloat())).put(view.frameV(sv.toFloat()))
            }
            for (j in 0 until MESH_ROWS) for (i in 0 until MESH_COLS) {
                vertex(i, j); vertex(i + 1, j); vertex(i, j + 1)
                vertex(i + 1, j); vertex(i + 1, j + 1); vertex(i, j + 1)
            }
            pos.flip(); tex.flip()
            meshFor = key
        }
        val pos = meshPositions!!; val tex = meshCoordinates!!
        pos.position(0); tex.position(0)
        glEnableVertexAttribArray(position); glEnableVertexAttribArray(uv)
        glVertexAttribPointer(position, 2, GL_FLOAT, false, 0, pos)
        glVertexAttribPointer(uv, 2, GL_FLOAT, false, 0, tex)
        quadVertexCount = MESH_COLS * MESH_ROWS * 6
        quadDrawMode = GL_TRIANGLES
    }

    /** Draws what the last [bindQuadAttribs] bound (quad or undistortion mesh). */
    private fun drawQuad() = glDrawArrays(quadDrawMode, 0, quadVertexCount)

    /** Rotation/mirror UVs + fullscreen quad attribs. GL worker only. [warp] = lens mesh if calibrated. */
    private fun bindQuadAttribs(position: Int, uv: Int, rotation: Int, mirrored: Boolean, warp: Boolean = true,
                                view: VfView = VfView.FULL) {
        val cal = lensDistortion
        if (warp && cal != null) {
            bindMeshAttribs(position, uv, rotation, mirrored, cal, view)
            return
        }
        quadVertexCount = 4
        quadDrawMode = GL_TRIANGLE_STRIP
        // UVs depend only on orientation and view. Reuse the same eight floats between
        // changes instead of allocating a list and Pairs on every preview frame.
        if (coordinateRotation != rotation || coordinateMirrored != mirrored || coordinateView != view) {
            coordinates.clear()
            for ((x, y) in listOf(0f to 1f, 1f to 1f, 0f to 0f, 1f to 0f)) {
                val point = RawPreviewGeometry.sensorPoint(x, y, rotation, mirrored)
                coordinates.put(view.frameU(view.u(point.first))).put(view.frameV(view.v(point.second)))
            }
            coordinates.flip()
            coordinateRotation = rotation
            coordinateMirrored = mirrored
            coordinateView = view
        }
        // Rewind every draw: some drivers advance the NIO position on
        // glVertexAttribPointer, which would shift the quad/UVs to the display
        // border on the second frame onward.
        vertices.position(0)
        coordinates.position(0)
        glEnableVertexAttribArray(position); glEnableVertexAttribArray(uv)
        glVertexAttribPointer(position, 2, GL_FLOAT, false, 0, vertices)
        glVertexAttribPointer(uv, 2, GL_FLOAT, false, 0, coordinates)
    }

    /** Preserve the actual failure code: short-circuit checks hid whether
     * rendering failed or EGL lost the display surface/context. */
    private fun checkPresent() {
        val glError = glGetError()
        check(glError == GL_NO_ERROR) { "VF GL draw failed: 0x${glError.toString(16)}" }
        if (!EGL14.eglSwapBuffers(display, surface)) {
            val eglError = EGL14.eglGetError()
            error("VF EGL swap failed: 0x${eglError.toString(16)}")
        }
    }

    /** Shared GL-failure handling: hide until retry, keep the session alive. */
    private fun noteGlFailure(tag: String, failure: Exception) {
        // A draw already queued when the SurfaceView went away (engine
        // override taps toggle its visibility) swaps onto a dead surface
        // (EGL_BAD_SURFACE). Not a GPU fault: drop GL state without the
        // retry penalty, the next surfaceCreated starts clean.
        if (!hasSurface) {
            Log.i("RawViewfinder", "$tag after surface teardown; ignored (${failure.message})")
            releaseGl()
            return
        }
        Log.w("RawViewfinder", "$tag; hiding VF until retry (system preview stays hidden)", failure)
        retryAfterMs = SystemClock.elapsedRealtime() + 2000L
        statGlActive = false
        statStarved = true
        releaseGl()
        post { if (alpha != 0f) alpha = 0f }
    }

    private val draw = Runnable {
        val frame = synchronized(lock) { pending.also { pending = null } } ?: return@Runnable
        try {
            if (frame.epoch != synchronized(lock) { epoch } || window == null || !hasSurface) return@Runnable
            if (surface == EGL14.EGL_NO_SURFACE) initializeGl(window!!)
            // Dropped frame carries no new cost sample; the queued draw
            // already covers the newer pending frame.
            if (shouldDropForFence()) return@Runnable
            coverPresentViewport(frame, frame.width, frame.height)
            glUseProgram(program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, texture)
            // Reuse storage when size is unchanged: avoids per-frame realloc stalls.
            // Uses GLES20 glTexSubImage2D / glTexImage2D via static imports.
            if (frame.width != texWidth || frame.height != texHeight || frame.halfOutput != texHalfOutput) {
                glTexImage2D(GL_TEXTURE_2D, 0, if (frame.halfOutput) GLES30.GL_RGBA16F else GL_RGBA, frame.width, frame.height, 0, GL_RGBA, if (frame.halfOutput) GLES30.GL_HALF_FLOAT else GL_UNSIGNED_BYTE, frame.pixels)
                texHalfOutput = frame.halfOutput
                texWidth = frame.width
                texHeight = frame.height
            } else {
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, frame.width, frame.height, GL_RGBA, if (frame.halfOutput) GLES30.GL_HALF_FLOAT else GL_UNSIGNED_BYTE, frame.pixels)
            }
            applyCpuTonemap(frame, frame.width, frame.height)
            bindQuadAttribs(positionLoc, uvLoc, frame.rotation, frame.mirrored, view = frame.view)
            ltmPrepass(program, jpegLoc, ltmLoc, positionLoc, uvLoc, frame.width, frame.height) {
                bindQuadAttribs(positionLoc, uvLoc, frame.rotation, frame.mirrored, view = frame.view)
            }
            drawQuad()
            drawPeaking()
            checkPresent()
            insertFrameFence()
            synchronized(lock) { if (frame.epoch == epoch) lastDisplayed = frame.timestamp }
            noteShown(frame)
            noteFrameRendered(frame.epoch, gpu = false)
        } catch (failure: Exception) {
            noteGlFailure("GL failed", failure)
        } finally {
            vfWorkOutstanding = false
            synchronized(lock) { free.addLast(frame) }
        }
    }

    /**
     * GPU present, three tiers. Tier 1 (primary): Vulkan superpixel compute into
     * the export buffer, EGL-imported and rendered through the ESSL 1.00 tonemap
     * program — first zero-copy (imported HAL buffer), then gpu-copy (staging
     * memcpy) when zero-copy fails or probes black. Tier 2: direct EGL import of
     * the HAL buffer through the Bayer program (HALs where that import works).
     * Any failure falls back down the chain to the NEON sampler, same frame when
     * possible, so a broken tier never shows a black viewfinder. The controller
     * defers Image.close until our frame lease closes. Runs on the GL worker.
     */
    private val gpuDraw = Runnable {
        val drawStarted = SystemClock.elapsedRealtime()
        var computeMs = 0L
        var drewOnePass = false
        val frame = synchronized(lock) { gpuPending.also { gpuPending = null } } ?: return@Runnable
        drawnSignal = frame.signal
        try {
            if (frame.epoch != synchronized(lock) { epoch } || window == null || !hasSurface) return@Runnable
            if (surface == EGL14.EGL_NO_SURFACE) initializeGl(window!!)
            if (shouldDropForFence()) return@Runnable
            var importBuffer: android.hardware.HardwareBuffer? = null
            var bayer = false
            var vkCopy = false
            var vkPlane = false
            var vkBridge = false
            var vkImage = false
            val onePass = glEs3 && gpuProgram != 0 && !gpuDisabledForSession && onePassFits(frame) && onePassVerdicts[onePassKey(frame)] == true
            drewOnePass = onePass
            if (!onePass && frame.rowsLeftOut && readsRows(frame)) { cpuRows.ask(); return@Runnable }
            if (!onePass) wantOnePassSurface(frame)
            val trial = !onePass && onePassTrialDue(frame)
            if (onePass) {
                importBuffer = frame.buffer
                bayer = true
            }
            // Vulkan refused the camera's buffer (Adreno 830): GLES reads the same memory.
            val glesTexture = if (onePass) 0 else drawGlesPlane(frame)
            if (glesTexture != 0) importBuffer = frame.buffer
            if (frame.raw10 && importBuffer == null) {
                val computeStarted = SystemClock.elapsedRealtime()
                // No other tier reads packed rows: the next frame goes to the CPU once this one is given up.
                if (!drawRaw10(frame)) return@Runnable
                importBuffer = vulkanExport
                computeMs = SystemClock.elapsedRealtime() - computeStarted
            }
            // Primary: sampled R16_UINT image import. Adreno-safe
            // zero-copy; rejection or black output advances the ladder.
            if (importBuffer == null && !vulkanDisabledForSession && !vulkanImageDisabled) {
                val computeStarted = SystemClock.elapsedRealtime()
                val code = runVulkanSuperpixel(frame, VulkanTier.IMAGE)
                computeMs = SystemClock.elapsedRealtime() - computeStarted
                if (code == VfVulkan.BUSY) {
                    noteVulkanBusy()
                    return@Runnable
                }
                if (code == VfVulkan.OK && vulkanExport != null) {
                    if (probeImageTier()) {
                        importBuffer = vulkanExport
                        vkImage = true
                    }
                } else {
                    noteImageFailure(code)
                }
            }
            if (importBuffer == null && !vulkanDisabledForSession && !vulkanZeroCopyDisabled) {
                if (!vulkanZeroCopyVerified) {
                    // First zero-copy dispatch needs a fresh input signal for
                    // its probation (a latched image tier clears probing).
                    vulkanZeroCopyActive = true
                    vfProbeInputSignal = true
                }
                val computeStarted = SystemClock.elapsedRealtime()
                val code = runVulkanSuperpixel(frame, copy = false)
                computeMs = SystemClock.elapsedRealtime() - computeStarted
                if (code == VfVulkan.BUSY) {
                    // Bounded-wait backpressure (record dispatches own the
                    // queue): skip the frame, keep the tier. Must NOT fall
                    // through (the copy tier shares the queue: BUSY too; EGL
                    // is the wrong path for a healthy session) or count as a
                    // failure (no quarantine).
                    noteVulkanBusy()
                    return@Runnable
                }
                if (code == VfVulkan.OK && vulkanExport != null) {
                    if (probeVulkanTier(VulkanTier.BUFFER)) importBuffer = vulkanExport
                } else {
                    noteVulkanFailure(VfVulkan.describe(code), VulkanTier.BUFFER)
                }
            }
            // TRANSFER bridge-copy: the copy engine reads the imported camera
            // allocation into an owned R16 image — zero CPU copies even where
            // direct compute reads misbehave. Below the direct-read tiers,
            // above the CPU-touching uploads.
            if (importBuffer == null && !vulkanDisabledForSession && !vulkanBridgeDisabled) {
                if (!vulkanBridgeVerified) {
                    // First bridge dispatch needs a fresh input signal for its
                    // probation (an earlier tier may have cleared probing already).
                    vulkanBridgeActive = true
                    vfProbeInputSignal = true
                }
                val computeStarted = SystemClock.elapsedRealtime()
                val code = runVulkanSuperpixel(frame, VulkanTier.BRIDGE)
                computeMs = SystemClock.elapsedRealtime() - computeStarted
                if (code == VfVulkan.BUSY) {
                    // Same backpressure gate as the zero-copy tier above.
                    noteVulkanBusy()
                    return@Runnable
                }
                if (code == VfVulkan.OK && vulkanExport != null) {
                    if (probeVulkanTier(VulkanTier.BRIDGE)) {
                        importBuffer = vulkanExport
                        vkBridge = true
                    }
                } else {
                    noteVulkanFailure(VfVulkan.describe(code), VulkanTier.BRIDGE)
                }
            }
            if (importBuffer == null && !vulkanDisabledForSession && !vulkanPlaneDisabled) {
                if (frame.rowsLeftOut) { cpuRows.ask(); return@Runnable }
                if (!vulkanPlaneVerified) {
                    // First plane dispatch needs a fresh input signal for its
                    // probation (an earlier tier may have cleared probing already).
                    vulkanPlaneActive = true
                    vfProbeInputSignal = true
                }
                val computeStarted = SystemClock.elapsedRealtime()
                val code = runVulkanSuperpixel(frame, VulkanTier.PLANE)
                computeMs = SystemClock.elapsedRealtime() - computeStarted
                if (code == VfVulkan.BUSY) {
                    // Same backpressure gate as the zero-copy tier above.
                    noteVulkanBusy()
                    return@Runnable
                }
                if (code == VfVulkan.OK && vulkanExport != null) {
                    if (probeVulkanTier(VulkanTier.PLANE)) {
                        importBuffer = vulkanExport
                        vkPlane = true
                    }
                } else {
                    noteVulkanFailure(VfVulkan.describe(code), VulkanTier.PLANE)
                }
            }
            if (importBuffer == null && !vulkanDisabledForSession && !vulkanCopyDisabled) {
                if (!vulkanCopyVerified) {
                    // First copy dispatch needs a fresh input signal for its
                    // probation (zero-copy may have cleared probing already).
                    vulkanCopyActive = true
                    vfProbeInputSignal = true
                }
                val computeStarted = SystemClock.elapsedRealtime()
                val code = runVulkanSuperpixel(frame, copy = true)
                computeMs = SystemClock.elapsedRealtime() - computeStarted
                if (code == VfVulkan.BUSY) {
                    // Same backpressure gate as the zero-copy tier above.
                    noteVulkanBusy()
                    return@Runnable
                }
                if (code == VfVulkan.OK && vulkanExport != null) {
                    if (probeVulkanTier(VulkanTier.COPY)) {
                        importBuffer = vulkanExport
                        vkCopy = true
                    }
                } else {
                    noteVulkanFailure(VfVulkan.describe(code), VulkanTier.COPY)
                }
            }
            if (importBuffer == null && rawTextureSafe && glEs3 && gpuProgram != 0 && !gpuDisabledForSession) {
                importBuffer = frame.buffer
                bayer = true
            }
            if (importBuffer == null) {
                noteGpuFailure("no-gpu-tier")
                return@Runnable
            }
            if (!bayer && importBuffer === vulkanExport && !trial) {
                // The Vulkan compute fence-waited inside runVulkanSuperpixel,
                // so the HAL input and its camera lease are fully consumed:
                // GL samples only the export from here. Releasing now
                // instead of after present shortens the gralloc hold by the
                // GL+EGL+swap tail (~10-30ms) and relieves the BufferQueue
                // pressure behind the Mali unlock-error storms. Bayer frames
                // keep the buffer through the draw (GL samples it directly).
                // Idempotent with the outer finally (lease + buffer closes).
                try {
                    frame.close()
                } catch (_: Exception) {
                    // Best effort: the outer finally closes again.
                }
            }
            // The Vulkan export buffer is stable: reuse its cached EGLImage.
            // The camera's own buffers keep theirs too (VfEglImport.rawImage).
            val cacheable = !bayer && importBuffer === vulkanExport
            // EGL failures attribute to the presenting Vulkan tier (image
            // presents count as zero-copy: the sampled tier keeps no failure
            // counter of its own).
            val route = if (glesTexture != 0) "gles-plane" else if (bayer && bufferReads) "one-pass buffer" else if (bayer) "egl" else if (vkCopy) "vulkan-copy" else if (vkPlane) "vulkan-plane" else if (vkBridge) "vulkan-bridge" else if (vkImage) "vulkan-image" else if (frame.raw10) "vulkan-raw10" else "vulkan-zero"
            val presentedTier = if (vkCopy) VulkanTier.COPY else if (vkPlane) VulkanTier.PLANE else if (vkBridge) VulkanTier.BRIDGE else VulkanTier.BUFFER
            var eglImage = 0L
            var ownsEglImage = true
            if (glesTexture != 0 || bayer && bufferReads) {
                ownsEglImage = false
            } else if (cacheable && exportEglSource === importBuffer && exportEglImage != 0L) {
                eglImage = exportEglImage
                ownsEglImage = false
            } else {
                if (bayer) ownsEglImage = false
                eglImage = try {
                    if (bayer) VfEglImport.rawImage(importBuffer) else VfEglImport.createEGLImage(importBuffer)
                } catch (_: Exception) {
                    0L
                }
                if (eglImage == 0L) {
                    if (onePass) refuseOnePass(onePassKey(frame), "import")
                    else if (bayer) noteGpuFailure("egl-import") else noteVulkanFailure("egl-import", presentedTier)
                    return@Runnable
                }
                if (cacheable) {
                    dropExportEglImage()
                    exportEglSource = importBuffer
                    exportEglImage = eglImage
                    ownsEglImage = false
                }
            }
            try {
                val toneStarted = SystemClock.elapsedRealtime()
                coverPresentViewport(frame, frame.width, frame.height)
                if (!bayer) {
                    glUseProgram(program)
                    glActiveTexture(GL_TEXTURE0)
                    val bindError = if (glesTexture == 0) VfEglImport.bindEGLImageToTexture2D(eglImage, vkTexture) else {
                        glBindTexture(GL_TEXTURE_2D, glesTexture)
                        GL_NO_ERROR
                    }
                    if (bindError != GL_NO_ERROR) {
                        // A stale cached image binds dirty once: drop it so the
                        // next frame recreates, then fail down the tier chain.
                        if (!ownsEglImage) dropExportEglImage()
                        noteVulkanFailure("egl-bind=$bindError", presentedTier)
                        return@Runnable
                    }
                    applyCpuTonemap(frame, frame.width, frame.height)
                    bindQuadAttribs(positionLoc, uvLoc, frame.rotation, frame.mirrored, view = frame.view)
                } else {
                    val bindError = bindBayer(frame, eglImage)
                    if (bindError != GL_NO_ERROR) {
                        VfEglImport.releaseRawBuffers()   // a stale image must not fail every frame
                        if (onePass) refuseOnePass(onePassKey(frame), "bind=$bindError") else noteGpuFailure("egl-bind=$bindError")
                        return@Runnable
                    }
                }
                if (bayer) drawBayer(frame) else {
                    ltmPrepass(program, jpegLoc, ltmLoc, positionLoc, uvLoc, frame.width, frame.height) {
                        bindQuadAttribs(positionLoc, uvLoc, frame.rotation, frame.mirrored, view = frame.view)
                    }
                    drawQuad()
                    if (trial && !tryOnePass(frame, singleQuads = vkPlane || vkCopy)) return@Runnable
                }
                if (route in VfScreenCheck.breakRoutes) { glClearColor(0f, 0f, 0f, 1f); glClear(GL_COLOR_BUFFER_BIT) }
                if (!trial && !screenLit(frame, route)) {
                    if (screenBlackFrames >= VfScreenCheck.STRIKES) {
                        screenBlackFrames = 0
                        Log.w("RawViewfinder", "VF $route shows black although the camera sees light; next route")
                        when {
                            onePass -> refuseOnePass(onePassKey(frame), "black picture")
                            glesTexture != 0 -> glesPlane.refuse("black picture")
                            bayer -> gpuDisabledForSession = true
                            vkImage -> vulkanImageDisabled = true
                            else -> latchVulkanSubTier(presentedTier, "black picture")
                        }
                    }
                    return@Runnable
                }
                // Both imports need completion before destroying their EGLImage.
                // The Vulkan export is a SINGLE reusable buffer: its next compute
                // dispatch must not overwrite pixels still sampled by this GL draw.
                // So this waits for the GPU, but hands the picture over first: the display has its own fence.
                val toneMs = SystemClock.elapsedRealtime() - toneStarted
                drawPeaking()
                checkPresent()
                insertFrameFence()
                awaitFrame()
                val swapMs = SystemClock.elapsedRealtime() - toneStarted - toneMs
                synchronized(lock) { if (frame.epoch == epoch) lastDisplayed = frame.timestamp }
                noteShown(frame)
                if (bayer) consecutiveGpuFailures = 0 else if (glesTexture == 0) {
                    consecutiveVulkanFailures[presentedTier.ordinal] = 0
                    // A rendered frame proves the device healthy: repeated
                    // fail/recover cycles keep backing off, recovery resets here.
                    vulkanRecoverDelayMs = VfGpuImport.VULKAN_RECOVER_INITIAL_DELAY_MS
                }
                if (!gpuActiveLogged) {
                    gpuActiveLogged = true
                    Log.i("RawViewfinder", "VF GPU active ($route)")
                }
                cpuRows.shown(usedRows = vkPlane || (!onePass && readsRows(frame)))
                noteFrameRendered(frame.epoch, gpu = true)
                val drawFinished = SystemClock.elapsedRealtime()
                val drawMs = drawFinished - drawStarted
                if (frame.view.zoom > 1f && maxOf(frame.width, frame.height) > targetLongEdge) zoomLoad.drawn(drawFinished, drawMs)
                if (drawMs >= 34L && drawFinished - lastSlowRenderLogMs >= 1000L) {
                    lastSlowRenderLogMs = drawFinished
                    Log.i("RawViewfinder", "Slow RAW draw: total=${drawMs}ms compute=${computeMs}ms tone=${toneMs}ms swap=${swapMs}ms age=${drawStarted - frame.timestamp}ms")
                }
            } finally {
                // Cached export images outlive the draw (destroyed on export
                // realloc/poison, bind failure, or GL teardown); per-frame
                // images destroy here, as before.
                if (ownsEglImage) {
                    try {
                        VfEglImport.destroyEGLImage(eglImage)
                    } catch (_: Exception) {
                        // Best effort: the import is already fully consumed.
                    }
                }
            }
        } catch (failure: Exception) {
            if (drewOnePass && hasSurface) banOnePass(onePassKey(frame))
            noteGlFailure("GPU GL failed", failure)
        } finally {
            vfWorkOutstanding = false
            try {
                frame.close()
            } catch (_: Exception) {
                // Best effort: the gralloc reference is already accounted.
            }
        }
    }

    /** Focus peaking on the finished picture, whichever way it was drawn. GL worker, right before it is shown. */
    private fun drawPeaking() {
        val request = peaking ?: return
        if (MergeGpuQuiet.active || MergeGpuQuiet.light) return
        if (glEs3) surfacePeaking.draw(request, viewportWidth, viewportHeight)
        if (!glEs3 || surfacePeaking.failed) drawsPeaking = false
    }

    private fun noteShown(state: FrameState) {
        val view = state.view
        val (x, y) = RawPreviewGeometry.viewPoint(0.5f + view.dx, 0.5f + view.dy, state.rotation, state.mirrored)
        val before = shown[0]
        shown = floatArrayOf(view.zoom, x - 0.5f, y - 0.5f)
        if (before != view.zoom) post { onShownZoom?.invoke() }
    }

    /** Selects the Bayer program for [frame], read through [eglImage]. Returns the GL error of the bind. */
    private fun bindBayer(frame: GpuFrame, eglImage: Long): Int {
        glUseProgram(gpuProgram)
        glActiveTexture(GL_TEXTURE0)
        if (bufferReads) {
            if (!VfEglImport.bindRawBuffer(frame.buffer, rawBytes(frame))) return android.opengl.GLES20.GL_INVALID_OPERATION
            glUniform1i(gpuPitchLoc, frame.pitch)
            glUniform1i(gpuRaw10Loc, if (frame.raw10) 1 else 0)
            // One sample per pixel; what a slightly larger frame has too much is cut on both sides.
            val size = turned(frame)
            if (frame.view == VfView.FULL && VfPresentSize.matches(VfPresentSize.Size(viewportWidth, viewportHeight), size)) {
                glViewport((viewportWidth - size.width) / 2, (viewportHeight - size.height) / 2, size.width, size.height)
            }
        } else {
            val bindError = VfEglImport.bindEGLImageToTexture2D(eglImage, gpuBayerTexture)
            if (bindError != GL_NO_ERROR) return bindError
            glUniform1i(gpuBayerLoc, 0)
        }
        // The rule of samplesPairs in vf_vulkan_vf_viewfinder.inc; a texture has no pitch to align.
        val grid = frame.left or frame.step or (if (bufferReads && !frame.raw10) frame.pitch else 0)
        glUniform1i(gpuPairsLoc, if (frame.step >= 4 && grid and 3 == 0) 1 else 0)
        glUniform2i(gpuQuadBaseLoc, frame.left, frame.top)
        glUniform2i(gpuFrameSizeLoc, frame.width, frame.height)
        glUniform1i(gpuStepLoc, frame.step)
        glUniform4i(gpuChansLoc, frame.channels[0], frame.channels[1], frame.channels[2], frame.channels[3])
        val (blackQ, denQ) = VfLevels.toFixedQ6(frame.levels, frame.white)
        glUniform4i(gpuBlackQLoc, blackQ[0], blackQ[1], blackQ[2], blackQ[3])
        glUniform4i(gpuDenQLoc, denQ[0], denQ[1], denQ[2], denQ[3])
        glUniform4fv(gpuGainsLoc, 1, frame.gains, 0)
        glUniformMatrix3fv(gpuColorLoc, 1, false, frame.matrix, 0)
        glUniformMatrix3fv(gpuCamToAcesLoc, 1, false, frame.camToAces, 0)
        glUniform3fv(gpuCameraWhiteLoc, 1, frame.camWhite, 0)
        glUniform1i(gpuDisplayP3Loc, if (frame.displayP3) 1 else 0)
        photoLutGl.bind(gpuProgram, frame.photoLut)
        jpegBound = frame.jpeg && frame.video == null && toneLutGl.bind(gpuProgram, TONE_LUT_UNIT, glEs3)
        glUniform1i(gpuJpegLoc, if (jpegBound) 1 else 0)
        frame.video?.bind(gpuJpegLoc, gpuVideoLoc, gpuVideoToneLoc)
        glUniform1i(gpuBasicToneLoc, frame.basicTone)
        aces2.bind(gpuProgram, frame.basicTone, frame.toneLook)
        android.opengl.GLES20.glUniform2f(gpuCameraToneLoc, frame.shadowLift, frame.highlightRecovery)
        glUniform1f(gpuAgxPunchyLoc, frame.agxPunchy)
        glUniform1f(gpuAgxContrastLoc, frame.agxContrast)
        glUniform1f(gpuAgxSaturationLoc, frame.agxSaturation)
        glUniform1f(gpuAgxPurityLoc, frame.agxPurity)
        glUniform1f(gpuAgxHueLoc, frame.agxHue)
        glUniform1f(gpuAgxShadowEvLoc, frame.agxShadowEv)
        glUniform1f(gpuAgxHighlightEvLoc, frame.agxHighlightEv)
        glUniform1f(gpuAgxGamutLoc, frame.agxGamut)
        glUniform1f(gpuHighlightShoulderLoc, frame.highlightShoulder)
        glUniform1f(gpuExposureEvLoc, frame.exposureEv)
        glUniform1f(gpuHighlightsLoc, if (rebuildHighlights) 1f else 0f)
        bindGpuLens(frame)
        bindQuadAttribs(gpuPositionLoc, gpuUvLoc, frame.rotation, frame.mirrored, view = frame.view)
        return GL_NO_ERROR
    }

    /** RAW to screen in one pass, after [bindBayer]. */
    private fun drawBayer(frame: GpuFrame) {
        ltmPrepass(gpuProgram, gpuJpegLoc, gpuLtmLoc, gpuPositionLoc, gpuUvLoc, frame.width, frame.height) {
            bindQuadAttribs(gpuPositionLoc, gpuUvLoc, frame.rotation, frame.mirrored, view = frame.view)
        }
        drawQuad()
    }

    /**
     * Drop the cached export EGLImage (stale buffer, bind failure, or GL
     * teardown). Best effort; GL worker only.
     */
    private fun dropExportEglImage() {
        val image = exportEglImage
        exportEglImage = 0L
        exportEglSource = null
        if (image != 0L) {
            try {
                VfEglImport.destroyEGLImage(image)
            } catch (_: Exception) {
                // Best effort: the display may already be gone.
            }
        }
    }

    /**
     * Black-output probation for a Vulkan tier that just dispatched OK. Returns
     * true to present the export, false when the tier latched broken (the caller
     * falls through to the next tier in the same frame, so no black frame is
     * ever shown). Verified tiers skip probing entirely. GL worker only.
     */
    private fun probeVulkanTier(tier: VulkanTier): Boolean {
        if (tier == VulkanTier.BUFFER && vulkanZeroCopyVerified) return true
        if (tier == VulkanTier.BRIDGE && vulkanBridgeVerified) return true
        if (tier == VulkanTier.PLANE && vulkanPlaneVerified) return true
        if (tier == VulkanTier.COPY && vulkanCopyVerified) return true
        val name = vulkanTierName(tier)
        val signal = drawnSignal ?: return true // input sample not arrived yet: present, keep probing
        // A dark input cannot convict any output. Keep sampling the input so
        // probation resumes in light, without draining GL or CPU-locking the
        // GPU export on every frame behind a lens cap/in a dark scene.
        if (probeVfTierOutput(signal.dataMax, signal.black, signal.white, 255) == VfTierProbe.INCONCLUSIVE) return true
        // Compute fence already waited; drain queued GL so the export sample
        // cannot race the previous frame's tonemap read. Probation only.
        glFinish()
        val outputMax = try {
            VfVulkan.sampleOutputNative()
        } catch (_: Exception) {
            -1
        }
        if (outputMax < 0) {
            // Export not CPU-lockable: probation can never conclude; assume
            // healthy so this costs one warning instead of a glFinish per frame.
            Log.w("RawViewfinder", "VF $name output unsampleable; assuming healthy")
            markVulkanTierVerified(tier)
            maybeClearInputProbe()
            return true
        }
        return when (probeVfTierOutput(signal.dataMax, signal.black, signal.white, outputMax)) {
            VfTierProbe.VERIFIED -> {
                markVulkanTierVerified(tier)
                maybeClearInputProbe()
                Log.i("RawViewfinder", "VF $name verified (outputMax=$outputMax)")
                true
            }
            // Dark scene or lens cap: present (correct output either way), keep probing.
            VfTierProbe.INCONCLUSIVE -> true
            // Zoomed in, the picture can be a dark part of a light scene.
            VfTierProbe.BROKEN -> if (zoom > 1f) true else {
                Log.w("RawViewfinder", "VF $name black output (inputMax=${signal.dataMax} outputMax=$outputMax); advancing tier")
                latchVulkanSubTier(tier, "black-output")
                false
            }
        }
    }

    /** False: the finished, not yet shown, picture of a new [route] is black and should not be. GL worker only. */
    private fun screenLit(frame: GpuFrame, route: String): Boolean {
        if (route == screenCheckedRoute) return true
        // The next frames bring a fresh light reading for this route.
        screenCheckedRoute = null
        vfProbeInputSignal = true
        val signal = drawnSignal ?: return true
        // Zoomed in, the picture can be a dark part of a light scene.
        if (!VfScreenCheck.telling(signal) || frame.width * frame.step < frame.rawWidth * 0.9f) return true
        val out = java.nio.ByteBuffer.allocateDirect(viewportWidth * viewportHeight * 4)
        glReadPixels(0, 0, viewportWidth, viewportHeight, GL_RGBA, GL_UNSIGNED_BYTE, out)
        if (VfScreenCheck.black(out, viewportWidth, viewportHeight)) {
            screenBlackFrames++
            cpuRows.ask()   // The next frames bring a light reading each.
            return false
        }
        screenBlackFrames = 0
        screenCheckedRoute = route
        maybeClearInputProbe()
        return true
    }

    /** Log label for a Vulkan sub-tier (the sampled tier probes separately). */
    private fun vulkanTierName(tier: VulkanTier): String = when (tier) {
        VulkanTier.IMAGE -> "image"
        VulkanTier.BUFFER -> "zero-copy"
        VulkanTier.BRIDGE -> "bridge-copy"
        VulkanTier.PLANE -> "plane-upload"
        VulkanTier.COPY -> "gpu-copy"
    }

    /** Mark one Vulkan sub-tier verified (probation concluded). GL worker only. */
    private fun markVulkanTierVerified(tier: VulkanTier) {
        when (tier) {
            VulkanTier.BUFFER -> vulkanZeroCopyVerified = true
            VulkanTier.BRIDGE -> vulkanBridgeVerified = true
            VulkanTier.PLANE -> vulkanPlaneVerified = true
            VulkanTier.COPY -> vulkanCopyVerified = true
            VulkanTier.IMAGE -> Unit
        }
    }

    /** Latch one Vulkan sub-tier dead for the session. Never schedules recovery. */
    private fun latchVulkanSubTier(tier: VulkanTier, reason: String) {
        val name = vulkanTierName(tier)
        when (tier) {
            VulkanTier.BUFFER -> vulkanZeroCopyDisabled = true
            VulkanTier.BRIDGE -> vulkanBridgeDisabled = true
            VulkanTier.PLANE -> vulkanPlaneDisabled = true
            VulkanTier.COPY -> vulkanCopyDisabled = true
            VulkanTier.IMAGE -> Unit
        }
        consecutiveVulkanFailures[tier.ordinal] = 0
        maybeClearInputProbe()
        if (vulkanZeroCopyDisabled && vulkanBridgeDisabled && vulkanPlaneDisabled && vulkanCopyDisabled) {
            if (!vulkanDisabledForSession) {
                vulkanDisabledForSession = true
                Log.w("RawViewfinder", "VF Vulkan failed ($reason); EGL/NEON cover for session")
            }
        } else {
            Log.w("RawViewfinder", "VF Vulkan $name failed ($reason); trying next tier")
        }
    }

    private fun maybeClearInputProbe() {
        // A sub-tier only needs a signal once it actually dispatches (its
        // rung re-arms probing); a healthy image session stops probing after
        // one verified frame, and tiers behind a healthy tier never run.
        val imageResolved = vulkanImageVerified || vulkanImageDisabled
        val zeroResolved = vulkanZeroCopyVerified || vulkanZeroCopyDisabled || !vulkanZeroCopyActive
        val bridgeResolved = vulkanBridgeVerified || vulkanBridgeDisabled || !vulkanBridgeActive
        val planeResolved = vulkanPlaneVerified || vulkanPlaneDisabled || !vulkanPlaneActive
        val copyResolved = vulkanCopyVerified || vulkanCopyDisabled || !vulkanCopyActive
        if (imageResolved && zeroResolved && bridgeResolved && planeResolved && copyResolved &&
            screenCheckedRoute != null) vfProbeInputSignal = false
    }

    private enum class VulkanTier { IMAGE, BUFFER, BRIDGE, PLANE, COPY }

    /** Vulkan tier: lazy init + export buffer + superpixel dispatch. GL worker only. */
    private fun runVulkanSuperpixel(frame: GpuFrame, copy: Boolean): Int =
        runVulkanSuperpixel(frame, if (copy) VulkanTier.COPY else VulkanTier.BUFFER)

    // ADPF: dispatch + fence wait per preview frame against a 60 fps budget, so
    // the OS lifts CPU/GPU-feeding clocks before the viewfinder drops frames.
    private val vfHint = AdpfFrameHint(context, AdpfHint.frameNs(60))

    private fun runVulkanSuperpixel(frame: GpuFrame, tier: VulkanTier): Int =
        vfHint.measure { runVulkanSuperpixelUnhinted(frame, tier) }

    private fun runVulkanSuperpixelUnhinted(frame: GpuFrame, tier: VulkanTier): Int {
        if (!vulkanInitialized) {
            val spv = loadVulkanSpv() ?: return VfVulkan.PIPELINE_FAILED
            val code = try {
                VfVulkan.setPipelineCachePathNative(
                    VulkanPipelineCache.pathFor(context.cacheDir, VulkanPipelineCache.HOST_VF))
                VfVulkan.initNative(spv)
            } catch (_: Exception) {
                VfVulkan.DEVICE_FAILED
            }
            if (code != VfVulkan.OK) return code
            vulkanInitialized = true
            Log.i("RawViewfinder", "VF Vulkan ready")
        }
        // The bridge rung runs the same img pipeline (owned R16 target), so it
        // needs the same lazy pipeline init — the image tier may have been
        // quirk-skipped without ever running.
        if ((tier == VulkanTier.IMAGE || tier == VulkanTier.BRIDGE) && !vulkanImageReady) {
            val imgSpv = loadVulkanImageSpv() ?: return VfVulkan.IMAGE_UNSUPPORTED
            val imgCode = try {
                VfVulkan.initImageNative(imgSpv)
            } catch (_: Exception) {
                VfVulkan.IMAGE_UNSUPPORTED
            }
            if (imgCode != VfVulkan.OK) return imgCode
            vulkanImageReady = true
            Log.i("RawViewfinder", "VF Vulkan image tier ready")
        }
        if (vulkanExport == null || vulkanExportWidth != frame.width || vulkanExportHeight != frame.height) {
            // The cached EGLImage wraps the old buffer: drop it before the
            // buffer swaps, so the next draw imports the new one.
            dropExportEglImage()
            try {
                vulkanExport?.close()
            } catch (_: Exception) {
            }
            vulkanExport = null
            vulkanExport = try {
                android.hardware.HardwareBuffer.create(
                    frame.width, frame.height,
                    android.hardware.HardwareBuffer.RGBA_FP16, 1,
                    android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
                        android.hardware.HardwareBuffer.USAGE_GPU_COLOR_OUTPUT or
                        // Tier black-output probe locks the export on probation frames only.
                        android.hardware.HardwareBuffer.USAGE_CPU_READ_RARELY
                )
            } catch (_: Exception) {
                null
            } ?: return VfVulkan.OUTPUT_IMPORT_FAILED
            vulkanExportWidth = frame.width
            vulkanExportHeight = frame.height
        }
        val export = vulkanExport ?: return VfVulkan.OUTPUT_IMPORT_FAILED
        // Re-import after session resets evicted native state (native no-op when cached).
        val ensure = try {
            VfVulkan.ensureOutputNative(export)
        } catch (_: Exception) {
            VfVulkan.OUTPUT_IMPORT_FAILED
        }
        if (ensure != VfVulkan.OK) {
            // A poisoned export buffer never recovers: drop it so next frame reallocates.
            if (exportEglSource === export) dropExportEglImage()
            try {
                export.close()
            } catch (_: Exception) {
            }
            if (vulkanExport === export) vulkanExport = null
            return ensure
        }
        val (iparams, fparams) = superpixelParams(frame)
        return try {
            if (frame.raw10) {
                val input = if (raw10Copies) copyRaw10(frame) ?: return VfVulkan.COPY_UPLOAD_FAILED else frame.buffer
                val drawn = VfVulkan.computeRaw10Native(input, iparams, fparams)
                if (drawn != VfVulkan.PIPELINE_FAILED) return drawn
                // First use, or the device was rebuilt since.
                val made = VfVulkan.initRaw10Native(
                    context.assets.open("shaders/vf/vf_superpixel_raw10.spv").use { it.readBytes() })
                return if (made == VfVulkan.OK) VfVulkan.computeRaw10Native(input, iparams, fparams) else made
            }
            val (blackQ, denQ) = VfLevels.toFixedQ6(frame.levels, frame.white)
            val (lutMax, lutBytes) = VfLevels.lutFor(blackQ, denQ)
            val upload = VfVulkan.uploadLutNative(lutMax, lutBytes)
            if (upload != VfVulkan.OK) return upload
            when (tier) {
                VulkanTier.IMAGE -> VfVulkan.computeImageNative(frame.buffer, iparams, fparams)
                VulkanTier.BUFFER -> VfVulkan.computeNative(frame.buffer, iparams, fparams)
                VulkanTier.BRIDGE -> VfVulkan.computeBridgeNative(frame.buffer, iparams, fparams)
                VulkanTier.PLANE -> {
                    val plane = frame.planeBytes
                    if (plane == null || frame.planeByteCount <= 0) return VfVulkan.COPY_UPLOAD_FAILED
                    VfVulkan.computePlaneNative(plane, frame.planeByteCount, iparams, fparams)
                }
                VulkanTier.COPY -> VfVulkan.computeCopyNative(frame.buffer, iparams, fparams)
            }
        } catch (_: Exception) {
            VfVulkan.SUBMIT_FAILED
        }
    }

    private fun superpixelParams(frame: GpuFrame) = VfVulkan.packParams(
        frame.channels, frame.left, frame.top, frame.width, frame.height, frame.step,
        frame.pitch, frame.levels, frame.white
    )

    /** Bounded-wait backpressure: count + occasional line, never a failure. GL worker only. */
    private var vulkanBusySkips = 0L

    private fun noteVulkanBusy() {
        vulkanBusySkips++
        if (vulkanBusySkips % 60L == 1L) {
            Log.i("RawViewfinder", "VF Vulkan busy-skipped $vulkanBusySkips frames (gpu slow)")
        }
    }

    /** Vulkan sub-tier failure: warn, and skip the sub-tier after repeated failures. */
    private fun noteVulkanFailure(reason: String, tier: VulkanTier) {
        val failures = ++consecutiveVulkanFailures[tier.ordinal]
        if (VfVulkan.shouldDisableImmediately(reason) ||
            failures >= VfGpuImport.MAX_CONSECUTIVE_FAILURES
        ) {
            latchVulkanSubTier(tier, reason)
            if (VfVulkan.shouldRecover(reason)) scheduleVulkanRecovery()
        } else {
            Log.w("RawViewfinder", "VF Vulkan frame failed ($reason); trying next tier")
        }
    }

    /**
     * Schedule a device-recreation re-probe after the session latch. A fence
     * timeout or submit failure during a GPU storm (e.g. an SR merge) can
     * wedge the queue or lose the device; without this the latch — and every
     * later session re-probe against the dead device — fails forever and the
     * viewfinder sits on the NEON copy. Recovery runs only when the
     * device worked before, so devices without Vulkan never spin. GL worker only.
     */
    private fun scheduleVulkanRecovery() {
        if (vulkanRecoverPosted || !VfVulkan.available || !vulkanInitialized) return
        vulkanRecoverPosted = true
        vulkanRecoverEpoch = synchronized(lock) { epoch }
        worker.postDelayed(vulkanRecoverRunnable, vulkanRecoverDelayMs)
    }

    /** Rate-limited device recreation; success unlatches the tiers. GL worker only. */
    private fun recoverVulkan() {
        vulkanRecoverPosted = false
        val currentEpoch = synchronized(lock) { epoch }
        if (vulkanRecoverEpoch != currentEpoch ||
            (!vulkanDisabledForSession && !vulkanZeroCopyDisabled && !vulkanBridgeDisabled && !vulkanPlaneDisabled && !vulkanCopyDisabled)
        ) return
        // Imports are dropped by the reinit and re-created on demand; the
        // Kotlin export buffer stays valid and is simply re-imported.
        val spv = loadVulkanSpv() ?: return
        val code = try {
            VfVulkan.reinitNative(spv)
        } catch (_: Exception) {
            VfVulkan.DEVICE_FAILED
        }
        if (code != VfVulkan.OK) {
            vulkanRecoverDelayMs = VfGpuImport.nextVulkanRecoverDelayMs(vulkanRecoverDelayMs)
            scheduleVulkanRecovery()
            return
        }
        // Successful creation alone does not prove the queue can render.
        // Back off the next cycle too; only a presented Vulkan frame resets it.
        vulkanRecoverDelayMs = VfGpuImport.nextVulkanRecoverDelayMs(vulkanRecoverDelayMs)
        consecutiveVulkanFailures.fill(0)
        vulkanDisabledForSession = false
        vulkanZeroCopyDisabled = false
        vulkanBridgeDisabled = false
        vulkanPlaneDisabled = false
        vulkanCopyDisabled = false
        vulkanImageDisabled = false
        vulkanImageVerified = false
        vulkanImageReady = false
        vulkanZeroCopyVerified = false
        vulkanBridgeVerified = false
        vulkanPlaneVerified = false
        vulkanCopyVerified = false
        vulkanCopyActive = false
        vulkanBridgeActive = false
        vulkanPlaneActive = false
        vulkanZeroCopyActive = false
        vfProbeInputSignal = true
        Log.i("RawViewfinder", "VF Vulkan recovered; re-probing zero-copy")
    }

    private fun loadVulkanImageSpv(): ByteArray? = try {
        context.assets.open("shaders/vf/vf_superpixel_img_linear.spv").use { it.readBytes() }
    } catch (e: Exception) {
        Log.w("RawViewfinder", "VF Vulkan image SPIR-V missing", e)
        null
    }

    private var adreno = false
    /** Black-output probation for the sampled-image tier. GL worker only. */
    private fun probeImageTier(): Boolean {
        if (vulkanImageVerified) return true
        val signal = drawnSignal ?: return true
        if (probeVfTierOutput(signal.dataMax, signal.black, signal.white, 255) == VfTierProbe.INCONCLUSIVE) return true
        glFinish()
        val outputMax = try {
            VfVulkan.sampleOutputNative()
        } catch (_: Exception) {
            -1
        }
        if (outputMax < 0) {
            vulkanImageVerified = true
            maybeClearInputProbe()
            return true
        }
        return when (probeVfTierOutput(signal.dataMax, signal.black, signal.white, outputMax)) {
            VfTierProbe.VERIFIED -> {
                vulkanImageVerified = true
                maybeClearInputProbe()
                Log.i("RawViewfinder", "VF image tier verified (outputMax=$outputMax)")
                true
            }
            VfTierProbe.INCONCLUSIVE -> true
            VfTierProbe.BROKEN -> if (zoom > 1f) true else {
                Log.w("RawViewfinder", "VF image tier black output (inputMax=${signal.dataMax} outputMax=$outputMax); advancing tier")
                vulkanImageDisabled = true
                maybeClearInputProbe()
                false
            }
        }
    }

    private fun noteImageFailure(code: Int) {
        if (code == VfVulkan.IMAGE_UNSUPPORTED || code == VfVulkan.DEVICE_LOST) {
            vulkanImageDisabled = true
            Log.w("RawViewfinder", "VF image tier unsupported (${VfVulkan.describe(code)}); trying the next GPU route")
            maybeClearInputProbe()
        } else {
            noteVulkanFailure(VfVulkan.describe(code), VulkanTier.BUFFER)
            if (vulkanZeroCopyDisabled) vulkanImageDisabled = true
        }
    }

    /** SPIR-V bytes for Vulkan bring-up; null when the asset is missing. GL worker only. */
    private fun loadVulkanSpv(): ByteArray? = try {
        context.assets.open("shaders/vf/vf_superpixel_linear.spv").use { it.readBytes() }
    } catch (e: Exception) {
        Log.w("RawViewfinder", "VF Vulkan SPIR-V missing", e)
        null
    }

    /** GPU import failure: warn, and stick to the NEON copy after repeated failures. */
    private fun noteGpuFailure(reason: String) {
        consecutiveGpuFailures++
        if (consecutiveGpuFailures >= VfGpuImport.MAX_CONSECUTIVE_FAILURES && !gpuDisabledForSession) {
            gpuDisabledForSession = true
            Log.w("RawViewfinder", "VF GPU failed ($reason); sticking to NEON copy for session")
        } else {
            Log.w("RawViewfinder", "VF GPU frame failed ($reason); NEON fallback covers")
        }
    }

    /** Returns once the GPU is done with the presented frame. A fault in it throws. GL worker only. */
    private fun awaitFrame() {
        val done = previousFence?.let {
            GLES30.glClientWaitSync(it, GLES30.GL_SYNC_FLUSH_COMMANDS_BIT, FRAME_WAIT_NS)
        }
        if (done != GLES30.GL_ALREADY_SIGNALED && done != GLES30.GL_CONDITION_SATISFIED) glFinish()
        val glError = glGetError()
        check(glError == GL_NO_ERROR) { "VF GPU work failed: 0x${glError.toString(16)}" }
    }

    /**
     * Retire the previous frame's fence and insert a new one behind this present, so the
     * next draw can poll (never block on) GPU progress. Runs on the GL worker only.
     */
    private fun insertFrameFence() {
        previousFence?.let { GLES30.glDeleteSync(it) }
        previousFence = null
        if (!glEs3 || !fencesEnabled) return
        val fence = try {
            GLES30.glFenceSync(GLES30.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
        } catch (_: Exception) {
            null
        }
        if (fence == null || fence == 0L) {
            fencesEnabled = false
            if (!fenceUnsupportedLogged) {
                fenceUnsupportedLogged = true
                Log.i("RawViewfinder", "VF fence unsupported; frames-in-flight guard off (drop-only pending)")
            }
            return
        }
        previousFence = fence
    }

    /** Stall hide for a SurfaceView: clear the surface layer to black (View alpha is ignored). */
    private val clear = Runnable {
        try {
            if (surface == EGL14.EGL_NO_SURFACE || !hasSurface) return@Runnable
            glClearColor(0f, 0f, 0f, 1f)
            glClear(GL_COLOR_BUFFER_BIT)
            EGL14.eglSwapBuffers(display, surface)
        } catch (failure: Exception) {
            Log.w("RawViewfinder", "VF stall clear failed; hiding VF until retry", failure)
            retryAfterMs = SystemClock.elapsedRealtime() + 2000L
            statGlActive = false
            statStarved = true
            releaseGl()
            post { if (alpha != 0f) alpha = 0f }
        }
    }

    private fun initializeGl(target: Surface) {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(EGL14.eglInitialize(display, IntArray(2), 0, IntArray(2), 0))
        // ES3 first (public GL sync fences for the frames-in-flight guard), ES2 as the
        // fallback with the guard off. ESSL 1.00 shaders run unchanged on both.
        glEs3 = false
        for (version in intArrayOf(3, 2)) {
            val bit = if (version == 3) EGLExt.EGL_OPENGL_ES3_BIT_KHR else EGL14.EGL_OPENGL_ES2_BIT
            val configs = arrayOfNulls<android.opengl.EGLConfig>(1)
            val attrs = intArrayOf(EGL14.EGL_RENDERABLE_TYPE, bit, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT,
                EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8, EGL14.EGL_NONE)
            if (!EGL14.eglChooseConfig(display, attrs, 0, configs, 0, 1, IntArray(1), 0)) continue
            eglContext = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, vfContextAttribs(display, version), 0)
            if (eglContext == EGL14.EGL_NO_CONTEXT) continue
            surface = EGL14.eglCreateWindowSurface(display, configs[0], target, intArrayOf(EGL14.EGL_NONE), 0)
            if (surface == EGL14.EGL_NO_SURFACE) {
                EGL14.eglDestroyContext(display, eglContext)
                eglContext = EGL14.EGL_NO_CONTEXT
                continue
            }
            if (!EGL14.eglMakeCurrent(display, surface, surface, eglContext)) {
                EGL14.eglDestroySurface(display, surface)
                EGL14.eglDestroyContext(display, eglContext)
                surface = EGL14.EGL_NO_SURFACE
                eglContext = EGL14.EGL_NO_CONTEXT
                continue
            }
            glEs3 = version == 3
            break
        }
        check(surface != EGL14.EGL_NO_SURFACE && eglContext != EGL14.EGL_NO_CONTEXT) { "VF EGL init failed (ES3+ES2)" }
        Log.i("RawViewfinder", "VF GL ES" + if (glEs3) "3 (fences on)" else "2 fallback (fences off)")
        try {
            val surfWidth = IntArray(1); val surfHeight = IntArray(1)
            EGL14.eglQuerySurface(display, surface, EGL14.EGL_WIDTH, surfWidth, 0)
            EGL14.eglQuerySurface(display, surface, EGL14.EGL_HEIGHT, surfHeight, 0)
            if (surfWidth[0] != viewportWidth || surfHeight[0] != viewportHeight) {
                Log.w("RawViewfinder", "VF EGL size ${surfWidth[0]}x${surfHeight[0]} != viewport ${viewportWidth}x$viewportHeight; syncing viewport")
                viewportWidth = surfWidth[0].coerceAtLeast(1)
                viewportHeight = surfHeight[0].coerceAtLeast(1)
            } else {
                Log.i("RawViewfinder", "VF EGL surface ${surfWidth[0]}x${surfHeight[0]} matches viewport")
            }
        } catch (_: Exception) {
        }
        // Let SurfaceFlinger pace this window. swapInterval=0 flooded the Mali
        // BLAST queue during SR work, producing NO_BUFFER_AVAILABLE/fence storms.
        check(EGL14.eglSwapInterval(display, 1)) { "VF swap interval setup failed" }
        target.hintCameraFrameRate()
        Log.i("RawViewfinder", "VF vsync-paced present (swapInterval=1)")
        fun shader(type: Int, source: String): Int {
            val id = glCreateShader(type)
            glShaderSource(id, source); glCompileShader(id)
            val status = IntArray(1); glGetShaderiv(id, GL_COMPILE_STATUS, status, 0)
            check(status[0] != 0) { glGetShaderInfoLog(id) }
            return id
        }
        val vertex = shader(GL_VERTEX_SHADER, if (glEs3) VfGpuImport.gpuVertexShader() else "attribute vec2 position; attribute vec2 uv; varying vec2 tex; void main(){ tex=uv; gl_Position=vec4(position,0.,1.); }")
        val fragment = shader(GL_FRAGMENT_SHADER, VfGpuImport.cpuFragmentShader(glEs3))
        program = glCreateProgram(); glAttachShader(program, vertex); glAttachShader(program, fragment); glLinkProgram(program)
        glDeleteShader(vertex); glDeleteShader(fragment)
        val linked = IntArray(1); glGetProgramiv(program, GL_LINK_STATUS, linked, 0); check(linked[0] != 0)
        // Cache once per link: the tonemap runs highp where the fragment shader
        // supports it so the JPEG branch matches save-path AgX bit-shape.
        gainsLoc = glGetUniformLocation(program, "gains")
        colorLoc = glGetUniformLocation(program, "color")
        camToAcesLoc = glGetUniformLocation(program, "u_camToAces")
        cameraWhiteLoc = glGetUniformLocation(program, "u_cameraWhite")
        displayP3Loc = glGetUniformLocation(program, "u_displayP3")
        positionLoc = glGetAttribLocation(program, "position")
        uvLoc = glGetAttribLocation(program, "uv")
        jpegLoc = glGetUniformLocation(program, "u_jpeg")
        videoLoc = glGetUniformLocation(program, "u_video")
        videoToneLoc = glGetUniformLocation(program, "u_videoTone")
        basicToneLoc = glGetUniformLocation(program, "u_basic")
        agxPunchyLoc = glGetUniformLocation(program, "u_agxPunchy")
        agxContrastLoc = glGetUniformLocation(program, "u_agxContrast")
        agxSaturationLoc = glGetUniformLocation(program, "u_agxSaturation")
        agxPurityLoc = glGetUniformLocation(program, "u_agxPurity")
        agxHueLoc = glGetUniformLocation(program, "u_agxHue")
        agxShadowEvLoc = glGetUniformLocation(program, "u_agxShadowEv")
        agxHighlightEvLoc = glGetUniformLocation(program, "u_agxHighlightEv")
        agxGamutLoc = glGetUniformLocation(program, "u_agxGamut")
        cameraToneLoc = glGetUniformLocation(program, "u_camera_tone")
        highlightShoulderLoc = glGetUniformLocation(program, "u_highlightShoulder")
        exposureEvLoc = glGetUniformLocation(program, "u_exposureEv")
        highlightsLoc = glGetUniformLocation(program, "u_hl")
        lensLoc = glGetUniformLocation(program, "u_lens")
        lensSizeLoc = glGetUniformLocation(program, "u_lensSize")
        lensActiveLoc = glGetUniformLocation(program, "u_lensActive")
        applyLensLoc = glGetUniformLocation(program, "u_applyLens")
        lensGreenRowLoc = glGetUniformLocation(program, "u_lensGreenRow")
        quadBaseLoc = glGetUniformLocation(program, "u_quadBase")
        frameSizeLoc = glGetUniformLocation(program, "u_frameSize")
        stepLoc = glGetUniformLocation(program, "u_step")
        ltmLoc = glGetUniformLocation(program, "u_ltm")
        ltmSupported = ltmLoc >= 0 && ltmCapable()
        ltmFailed = false
        ltmSeeded = false
        if (ltmLoc >= 0) ltmSamplers(program, ltmLoc)
        // Tone uniforms (AgX/ACES/look/display P3) moved into the baked VfToneLut.
        check(gainsLoc >= 0 && colorLoc >= 0 && camToAcesLoc >= 0 && cameraWhiteLoc >= 0 &&
            positionLoc >= 0 && uvLoc >= 0 &&
            jpegLoc >= 0 &&
            exposureEvLoc >= 0 &&
            lensLoc >= 0 && lensSizeLoc >= 0 && lensActiveLoc >= 0 && applyLensLoc >= 0 &&
            lensGreenRowLoc >= 0 &&
            quadBaseLoc >= 0 && frameSizeLoc >= 0 && stepLoc >= 0) { "VF uniforms missing" }
        texWidth = 0
        texHeight = 0
        val ids = IntArray(1); glGenTextures(1, ids, 0); texture = ids[0]
        glBindTexture(GL_TEXTURE_2D, texture)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glGenTextures(1, ids, 0); vkTexture = ids[0]
        glBindTexture(GL_TEXTURE_2D, vkTexture)
        // LINEAR matches the CPU path's filtering exactly (WYSIWYG parity).
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        // Single RGBA16F lens map: hardware LINEAR does the bilinear interpolation
        // (one fetch per display texel). 1x1 identity until the first map arrives.
        // ES2 has no filterable half-float target, so the lens path stays off there.
        lensTexture = 0
        lensTexCols = 0
        lensTexRows = 0
        if (glEs3) {
            try {
                glGenTextures(1, ids, 0); lensTexture = ids[0]
                glBindTexture(GL_TEXTURE_2D, lensTexture)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
                val one = ByteBuffer.allocateDirect(8).order(ByteOrder.nativeOrder())
                one.asShortBuffer().put(shortArrayOf(0x3c00, 0x3c00, 0x3c00, 0x3c00))
                one.position(0)
                GLES30.glTexImage2D(
                    GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, 1, 1, 0,
                    GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, one
                )
                lensTexCols = 1
                lensTexRows = 1
            } catch (failure: Exception) {
                Log.w("RawViewfinder", "VF lens texture unavailable; identity covers", failure)
                lensTexture = 0
            }
        }
        initializeGpuProgram()
    }

    /**
     * Compile the ESSL 3.00 zero-copy program and create its R16UI texture. Soft failure:
     * any compile/link error disables the GPU path and the NEON sampler covers. Runs on
     * the GL worker during [initializeGl].
     */
    private fun initializeGpuProgram() {
        gpuProgram = 0
        gpuBayerTexture = 0
        bufferReads = false
        if (!glEs3) return
        val renderer = glGetString(android.opengl.GLES20.GL_RENDERER)
        onePassBlocked = !VfGpuImport.onePassSafe(renderer)
        rawTextureSafe = VfGpuImport.rawTextureSafe(renderer)
        adreno = VfGpuImport.isAdreno(renderer)
        if (onePassBlocked && !bufferReadsRefused) {
            bufferReadsRefused = true
            Log.i("RawViewfinder", "VF one-pass RAW off on $renderer; two passes")
        }
        if (!bufferReadsRefused && onePassPrefs.getString("failed", null) != onePassBuild && storageReadsPossible()) {
            bufferReads = true
            if (buildGpuProgram()) return
            bufferReads = false
        }
        buildGpuProgram()
    }

    /** ES 3.1 with storage buffers in fragment shaders, and camera memory as one of them. */
    private fun storageReadsPossible(): Boolean {
        val m = Regex("OpenGL ES (\\d+)\\.(\\d+)").find(glGetString(GL_VERSION) ?: return false) ?: return false
        if (m.groupValues[1].toInt() * 10 + m.groupValues[2].toInt() < 31) return false
        val blocks = IntArray(1)
        glGetIntegerv(android.opengl.GLES31.GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, blocks, 0)
        val slots = IntArray(1)
        glGetIntegerv(android.opengl.GLES31.GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, slots, 0)
        return blocks[0] > 0 && slots[0] > VfEglImport.RAW_BINDING && "GL_EXT_external_buffer" in (glGetString(GL_EXTENSIONS) ?: "")
    }

    private fun buildGpuProgram(): Boolean {
        try {
            fun shader(type: Int, source: String): Int {
                val id = glCreateShader(type)
                glShaderSource(id, source); glCompileShader(id)
                val status = IntArray(1); glGetShaderiv(id, GL_COMPILE_STATUS, status, 0)
                check(status[0] != 0) { glGetShaderInfoLog(id) }
                return id
            }
            val vertex = shader(GL_VERTEX_SHADER, VfGpuImport.gpuVertexShader(es31 = bufferReads))
            val fragment = shader(GL_FRAGMENT_SHADER, VfGpuImport.gpuFragmentShader(fromBuffer = bufferReads))
            val id = glCreateProgram()
            glAttachShader(id, vertex); glAttachShader(id, fragment); glLinkProgram(id)
            glDeleteShader(vertex); glDeleteShader(fragment)
            val linked = IntArray(1); glGetProgramiv(id, GL_LINK_STATUS, linked, 0); check(linked[0] != 0)
            gpuGainsLoc = glGetUniformLocation(id, "gains")
            gpuColorLoc = glGetUniformLocation(id, "color")
            gpuCamToAcesLoc = glGetUniformLocation(id, "u_camToAces")
            gpuCameraWhiteLoc = glGetUniformLocation(id, "u_cameraWhite")
            gpuDisplayP3Loc = glGetUniformLocation(id, "u_displayP3")
            gpuPositionLoc = glGetAttribLocation(id, "position")
            gpuUvLoc = glGetAttribLocation(id, "uv")
            gpuJpegLoc = glGetUniformLocation(id, "u_jpeg")
            gpuVideoLoc = glGetUniformLocation(id, "u_video")
            gpuVideoToneLoc = glGetUniformLocation(id, "u_videoTone")
            gpuBasicToneLoc = glGetUniformLocation(id, "u_basic")
            gpuAgxPunchyLoc = glGetUniformLocation(id, "u_agxPunchy")
            gpuAgxContrastLoc = glGetUniformLocation(id, "u_agxContrast")
            gpuAgxSaturationLoc = glGetUniformLocation(id, "u_agxSaturation")
            gpuAgxPurityLoc = glGetUniformLocation(id, "u_agxPurity")
            gpuAgxHueLoc = glGetUniformLocation(id, "u_agxHue")
            gpuAgxShadowEvLoc = glGetUniformLocation(id, "u_agxShadowEv")
            gpuAgxHighlightEvLoc = glGetUniformLocation(id, "u_agxHighlightEv")
            gpuAgxGamutLoc = glGetUniformLocation(id, "u_agxGamut")
            gpuCameraToneLoc = glGetUniformLocation(id, "u_camera_tone")
            gpuHighlightShoulderLoc = glGetUniformLocation(id, "u_highlightShoulder")
            gpuExposureEvLoc = glGetUniformLocation(id, "u_exposureEv")
            gpuHighlightsLoc = glGetUniformLocation(id, "u_hl")
            gpuBayerLoc = glGetUniformLocation(id, "u_bayer")
            gpuPitchLoc = glGetUniformLocation(id, "u_pitch")
            gpuRaw10Loc = glGetUniformLocation(id, "u_raw10")
            gpuPairsLoc = glGetUniformLocation(id, "u_pairs")
            gpuQuadBaseLoc = glGetUniformLocation(id, "u_quadBase")
            gpuFrameSizeLoc = glGetUniformLocation(id, "u_frameSize")
            gpuStepLoc = glGetUniformLocation(id, "u_step")
            gpuChansLoc = glGetUniformLocation(id, "u_chans")
            gpuBlackQLoc = glGetUniformLocation(id, "u_blackQ")
            gpuDenQLoc = glGetUniformLocation(id, "u_denQ")
            gpuLensLoc = glGetUniformLocation(id, "u_lens")
            gpuLensSizeLoc = glGetUniformLocation(id, "u_lensSize")
            gpuLensActiveLoc = glGetUniformLocation(id, "u_lensActive")
            gpuApplyLensLoc = glGetUniformLocation(id, "u_applyLens")
            gpuLensGreenRowLoc = glGetUniformLocation(id, "u_lensGreenRow")
            gpuLtmLoc = glGetUniformLocation(id, "u_ltm")
            if (gpuLtmLoc >= 0) ltmSamplers(id, gpuLtmLoc)
            check(gpuGainsLoc >= 0 && gpuColorLoc >= 0 && gpuCamToAcesLoc >= 0 && gpuCameraWhiteLoc >= 0 &&
                gpuPositionLoc >= 0 && gpuUvLoc >= 0 &&
                gpuJpegLoc >= 0 &&
                gpuExposureEvLoc >= 0 &&
                gpuPairsLoc >= 0 && (gpuBayerLoc >= 0 || (bufferReads && gpuPitchLoc >= 0 && gpuRaw10Loc >= 0)) && gpuQuadBaseLoc >= 0 && gpuFrameSizeLoc >= 0 && gpuStepLoc >= 0 &&
                gpuChansLoc >= 0 && gpuBlackQLoc >= 0 && gpuDenQLoc >= 0 &&
                gpuLensLoc >= 0 && gpuLensSizeLoc >= 0 && gpuLensActiveLoc >= 0 && gpuApplyLensLoc >= 0 &&
                gpuLensGreenRowLoc >= 0) { "VF GPU uniforms missing" }
            // Sampler types must use separate units even when the JPEG branch is off.
            glUseProgram(id)
            glUniform1i(glGetUniformLocation(id, "u_toneLut"), TONE_LUT_UNIT)
            glUseProgram(0)
            gpuProgram = id
            val ids = IntArray(1); glGenTextures(1, ids, 0); gpuBayerTexture = ids[0]
            glBindTexture(GL_TEXTURE_2D, gpuBayerTexture)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            Log.i("RawViewfinder", "VF GPU program ready" + if (bufferReads) " (RAW as storage buffer)" else "")
            return true
        } catch (failure: Exception) {
            Log.w("RawViewfinder", "VF GPU program failed; NEON fallback covers", failure)
            gpuProgram = 0
            gpuBayerTexture = 0
            return false
        }
    }

    /** LTM samplers on their own units (never unit 0's sampler type), off until a frame turns it on. */
    private fun ltmSamplers(prog: Int, flagLoc: Int) {
        glUseProgram(prog)
        glUniform1i(glGetUniformLocation(prog, "u_ltm_ab"), GlesLtm.AB_UNIT)
        glUniform1i(glGetUniformLocation(prog, "u_ltm_curve"), GlesLtm.CURVE_UNIT)
        glUniform1i(flagLoc, 0)
        glUseProgram(0)
    }

    private fun releaseGl() {
        runCatching { surfacePeaking.release() }
        aces2.close()
        toneLutGl.close()
        runCatching { ltm?.close(); releaseLtmTarget() }
        ltm = null
        ltmSupported = false
        ltmLoc = -1
        gpuLtmLoc = -1
        photoLutGl.close()
        // Runs on the GL worker: release native Vulkan imports first, then our refs.
        vfHint.close()
        try {
            VfVulkan.resetNative()
        } catch (_: Exception) {
            // Best effort: the GL context is going away regardless.
        }
        // Drop the cached EGLImage before its buffer and display go away.
        dropExportEglImage()
        try {
            vulkanExport?.close()
        } catch (_: Exception) {
        }
        vulkanExport = null
        vulkanExportWidth = 0
        vulkanExportHeight = 0
        raw10Copy?.close()
        raw10Copy = null
        if (display != EGL14.EGL_NO_DISPLAY) {
            previousFence?.let {
                try {
                    GLES30.glDeleteSync(it)
                } catch (_: Exception) {
                    // Best effort: the display is going away regardless.
                }
            }
            previousFence = null
            glesPlane.close()
            clearGlesPlaneMark()
            if (VfEglImport.available) VfEglImport.releaseRawBuffers()
            bufferReads = false
            glEs3 = false
            fencesEnabled = true
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
            if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, eglContext)
            EGL14.eglTerminate(display)
            EGL14.eglReleaseThread()
        }
        surface = EGL14.EGL_NO_SURFACE; eglContext = EGL14.EGL_NO_CONTEXT; display = EGL14.EGL_NO_DISPLAY
        gainsLoc = -1; colorLoc = -1; camToAcesLoc = -1; cameraWhiteLoc = -1; displayP3Loc = -1
        positionLoc = -1; uvLoc = -1
        jpegLoc = -1; basicToneLoc = -1; agxPunchyLoc = -1; agxContrastLoc = -1; agxSaturationLoc = -1; agxPurityLoc = -1
        agxHueLoc = -1; agxShadowEvLoc = -1; agxHighlightEvLoc = -1; agxGamutLoc = -1
        cameraToneLoc = -1
        gpuCameraToneLoc = -1
        highlightShoulderLoc = -1
        exposureEvLoc = -1
        highlightsLoc = -1
        lensLoc = -1; lensSizeLoc = -1; lensActiveLoc = -1; applyLensLoc = -1; lensGreenRowLoc = -1
        quadBaseLoc = -1; frameSizeLoc = -1; stepLoc = -1
        lensTexture = 0; lensTexCols = 0; lensTexRows = 0
        lensUpTexture = 0; lensUpCols = 0; lensUpRows = 0; lensUpHash = 0L
        texWidth = 0; texHeight = 0
        gpuProgram = 0; gpuBayerTexture = 0; vkTexture = 0
        gpuGainsLoc = -1; gpuColorLoc = -1; gpuCamToAcesLoc = -1; gpuCameraWhiteLoc = -1
        gpuDisplayP3Loc = -1; gpuPositionLoc = -1; gpuUvLoc = -1
        gpuJpegLoc = -1; gpuBasicToneLoc = -1; gpuAgxPunchyLoc = -1; gpuAgxContrastLoc = -1; gpuAgxSaturationLoc = -1; gpuAgxPurityLoc = -1
        gpuAgxHueLoc = -1; gpuAgxShadowEvLoc = -1; gpuAgxHighlightEvLoc = -1; gpuAgxGamutLoc = -1
        gpuHighlightShoulderLoc = -1
        gpuExposureEvLoc = -1
        gpuHighlightsLoc = -1
        gpuBayerLoc = -1; gpuQuadBaseLoc = -1; gpuFrameSizeLoc = -1; gpuStepLoc = -1
        gpuChansLoc = -1; gpuBlackQLoc = -1; gpuDenQLoc = -1
        gpuLensLoc = -1; gpuLensSizeLoc = -1; gpuLensActiveLoc = -1; gpuApplyLensLoc = -1; gpuLensGreenRowLoc = -1
    }

    companion object {
        private const val MESH_COLS = 32
        private const val MESH_ROWS = 24
        /** Texture unit of the VF tone LUT (0 = frame, 1 = lens shading). */
        private const val TONE_LUT_UNIT = 2
        /**
         * Long edge of the LTM scene target: 4 px per cell of the 128 grid, one for each of its 16 taps.
         * This pass reads the RAW a second time; 1024 cost four times as much for the same picture.
         */
        private const val LTM_TARGET_EDGE = 512
        /** Per-frame ease of the LTM curve toward the new frame's: ~0.15 s at 30 fps. */
        private const val LTM_CURVE_BLEND = 0.2f
        private const val LTM_NOISE_INTERVAL_MS = 1000L
        private val LTM_WINDOW_EXECUTOR = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "VfLtmWindow").apply { isDaemon = true; priority = Thread.MIN_PRIORITY }
        }
        // WYSIWYG fragment shaders (CPU ESSL 1.00 + GPU ESSL 3.00) are composed from
        // shared pieces in VfGpuImport so both paths run the identical tonemap tail:
        // u_jpeg == 0 is the raw-clean Reinhard preview (+1 EV) with hardware
        // lens-shading, otherwise the calibrated save-path AgX preview tracking
        // JpegOutputSettings. No AMaZE detail, denoise or grain: those stay save-only.
        /** Preview-EV refresh cadence: the percentile statistic is stable at 2 Hz. */
        private const val PREVIEW_EV_INTERVAL_MS = 500L
        /** Slower than the colour smoothing: close to the meter interval, so its readings blend into one ramp. */
        private const val PREVIEW_EV_TAU_MS = 350f
        /** Meter noise the shown brightness ignores (same as the BGU viewfinder). */
        private const val PREVIEW_EV_DEADBAND = 0.05f
        /** Save-path adaptive correction bound (AdaptiveDevelopmentExposure). */
        /** Same range the save path applies, so a night lift is not cut short in the VF. */
        private const val MAX_PREVIEW_EV = AdaptiveDevelopmentExposure.MAX_CORRECTION_EV.toFloat()
        /** NEON sampler average cadence: one line per 5 s of fallback frames. */
        private const val NEON_LOG_INTERVAL_MS = 5000L
        /** VF stats telemetry cadence: one fps/mode line per 10 s of preview. */
        private const val VF_STATS_LOG_INTERVAL_MS = 10000L
        /** Delay before the second VF colour line: AWB converges within ~1-2 s. */
        private const val VF_COLOR_DIAG_SETTLE_MS = 3000L
        /** Record-mode offer floor lives in [VfResolution] power policy (10 fps). */
        @Deprecated("Use VfResolution.RATE_RECORD_MS", ReplaceWith("VfResolution.RATE_RECORD_MS"))
        const val RECORD_SAMPLE_INTERVAL_MS = 100L
        /** Two-pass frames before (and between) tries of the single pass. */
        private const val ONE_PASS_TRIAL_FRAMES = 30
        private const val GLES_PLANE_SAFE_DRAWS = 90
        private const val ONE_PASS_TRIAL_MAX_GAP = 1800
        private const val RAW10_CHECKS = 5
        private const val INPUT_PROBE_MS = 500L
        private const val FRAME_WAIT_NS = 200_000_000L
        private const val RAW10_RECHECK_FRAMES = 30

        /**
         * WB gains multiply the signal: a non-finite or negative HAL value
         * would poison the frame (NaN renders black on Adreno). Unity fallback.
         */
        internal fun sanitizeWbGain(value: Float): Float =
            if (value.isFinite() && value >= 0f) value else 1f

        /** CCM elements may be negative (off-diagonals); only non-finite is rejected. */
        private val LUMA_709 = floatArrayOf(0.2126f, 0.7152f, 0.0722f)
        private val LUMA_AP1 = floatArrayOf(0.2722287f, 0.6740818f, 0.0536895f)

        /** Column-major 3x3 [m] := 1 * lumaᵀ * m, in place: every output row becomes Y. */
        internal fun foldLuma(m: FloatArray, luma: FloatArray) {
            for (col in 0..2) {
                val y = luma[0] * m[col * 3] + luma[1] * m[col * 3 + 1] + luma[2] * m[col * 3 + 2]
                m[col * 3] = y; m[col * 3 + 1] = y; m[col * 3 + 2] = y
            }
        }

        internal fun sanitizeCcmElement(value: Float, identity: Float): Float =
            if (value.isFinite()) value else identity

        /** Black-output probe verdict for a Vulkan tier. */
        internal enum class VfTierProbe { VERIFIED, INCONCLUSIVE, BROKEN }

        /**
         * Input-signal reading for tier black-output probation from a raw-code
         * sample triple (min, max, mean). The probe convicts on
         * strong input + black output, so the signal carries the MAXIMUM
         * sample: feeding the minimum (which sits at black level in every
         * scene, dark or bright) wedges every verdict at INCONCLUSIVE, and
         * a black tier then presents forever while the next tier in the
         * chain never engages. Null sample (sampler threw) yields null and
         * the caller keeps the previous signal.
         */
        internal fun inputSignalFromSample(
            sample: Triple<Int, Int, Long>?, levels: FloatArray, white: Float
        ): VfInputSignal? {
            sample ?: return null
            var blackMax = 0f
            for (b in levels) if (b > blackMax) blackMax = b
            return VfInputSignal(sample.second, blackMax.toInt(), white.toInt(), sample.third)
        }

        /**
         * Tri-state tier probe. Strong input + black output = BROKEN (latch the
         * tier and advance in the same frame). Weak input = INCONCLUSIVE (dark
         * scene or lens cap: present, keep probing — never latch, never verify).
         * Strong input + lit output = VERIFIED (probe no more). The margins are
         * wide on purpose: a working tier turns 12.5% input signal into far
         * more than 2/255 linear output, and a broken import reads exact zeros.
         */
        internal fun probeVfTierOutput(inputMax: Int, black: Int, white: Int, outputMax: Int): VfTierProbe {
            val range = white - black
            if (range <= 0 || inputMax - black <= range / 8) return VfTierProbe.INCONCLUSIVE
            return if (outputMax <= 2) VfTierProbe.BROKEN else VfTierProbe.VERIFIED
        }
    }
    override fun surfaceCreated(holder: SurfaceHolder) {
        worker.post {
            releaseGl()
            window = holder.surface
            val frame = holder.surfaceFrame
            viewportWidth = frame.width().coerceAtLeast(1)
            viewportHeight = frame.height().coerceAtLeast(1)
            hasSurface = holder.surface.isValid
            Log.i("RawViewfinder", "VF surface created ${viewportWidth}x$viewportHeight")
        }
    }
    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        worker.post {
            val newWidth = width.coerceAtLeast(1)
            val newHeight = height.coerceAtLeast(1)
            if (newWidth != viewportWidth || newHeight != viewportHeight) {
                Log.i("RawViewfinder", "VF surface changed ${viewportWidth}x$viewportHeight -> ${newWidth}x$newHeight")
                viewportWidth = newWidth
                viewportHeight = newHeight
                // EGL window surfaces do not reliably track SurfaceView size changes on
                // all drivers (stale 1080x2400 buffers after layout to 1080x1613 displace
                // the image with a viewport mismatch). Recreate so the next draw binds
                // the new size instead of rendering into a stale surface.
                if (surface != EGL14.EGL_NO_SURFACE) {
                    releaseGl()
                }
            }
            window = holder.surface
            hasSurface = holder.surface.isValid
        }
    }
    override fun surfaceDestroyed(holder: SurfaceHolder) {
        // Status string via invalidateSession (overlay goes inactive/starved) + logcat here.
        // The framework owns the Surface: never release it, just drop GL state. The camera
        // session (ImageReader targets) is untouched — only VF display pauses.
        Log.w("RawViewfinder", "VF surface lost; hiding VF until surface returns")
        // Flag first so a draw already queued on the worker skips or treats
        // its swap failure as teardown, not as a GPU fault.
        hasSurface = false
        invalidateSession()
        worker.post { hasSurface = false; window = null; releaseGl() }
    }
}
