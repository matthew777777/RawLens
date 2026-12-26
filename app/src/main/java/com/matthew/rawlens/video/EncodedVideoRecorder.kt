// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import androidx.media3.muxer.MediaMuxerCompat
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.os.SystemClock
import android.util.Size
import android.view.Surface
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/** Encoded-video demosaic choices. Still-photo RCD is independent. */
enum class VideoDemosaic(val label: String) {
    /**
     * Default. Ratio-corrected V/H green (vf_dualgreen) + local colour
     * ratios with a false-colour guard; the native side runs
     * MHC wherever its pipelines are unavailable.
     */
    DUALGREEN("DualGreen"),
    MHC("MHC"),
    SUPER("Super pixel");

    fun next(): VideoDemosaic = when (this) {
        DUALGREEN -> MHC
        MHC -> SUPER
        SUPER -> DUALGREEN
    }

    companion object {
        /** No choice saved, unknown values and retired RCD use the default, DualGreen. */
        fun fromPreference(value: String?): VideoDemosaic =
            entries.firstOrNull { it.name == value } ?: DUALGREEN
    }
}

/**
 * Encoded Video recorder: sensor RAW -> fused Vulkan MHC demosaic + log
 * grade in one dispatch (per-frame WB/CCM from the capture result;
 * superpixel fallback when fused is unavailable) -> HW HEVC Main10 ->
 * MP4. Encoder input uses the independently retained staging/copy path.
 *
 * Ownership per frame mirrors the viewfinder contract: adopt into
 * [RawImageOwnership], borrow a GPU lease, release the camera ref up front
 * (native close deferred to lease close), submit the GPU chain, and retain
 * the lease until its completion fence signals on the delivery worker. The take
 * monitor shows the staged encode pixels (one tiny P010->RGBA8 dispatch
 * per frame, same-queue ordered behind the encode) instead of a
 * separately-demosaiced viewfinder: no second full-res dispatch contends
 * with the record submits, and the monitor IS the encode (LOG gain and
 * grade moves show live). Preview is best-effort and never gates the
 * encode: every skip degrades to an older monitor frame.
 *
 * The encoder runs its input Surface + a drain thread feeding the [TakeMuxer] (Media3 MP4; MOV for CineForm).
 * Video + audio are recorded; full-take gyro is captured when [stabEnabled]
 * for the post-record Vulkan warp pass ([StabSidecar]).
 */
class EncodedVideoRecorder internal constructor(
    private val cameraManager: CameraManager,
    private val cameraId: String,
    private val appContext: Context,
    /** Redmi DCG14 root lease handed over from the preview; released at teardown. */
    private val lapisLease: LapisRecordingLease? = null,
    /** The viewfinder's running session, recorded from as it is when it fits the take; closed at teardown. */
    private var liveSession: LiveVideoSession? = null,
) {
    /** Optional location frozen by the caller when the take starts. */
    var captureGps: GpsLocation? = null

    data class Stats(
        val sensorSize: String,
        val cropRect: String,
        val exportSize: String,        val framesAcquired: Int,
        val framesGraded: Int,
        val framesDropped: Int,
        val resultMiss: Int,
        val staleResults: Int,
        /** Frames fully wait-free (submit + fd handoff, zero CPU stall). */
        val waitFreeFrames: Int,
        /** Frames that fell back to a blocking submit (should be ~0). */
        val fallbackWaits: Int,
        /** Frames via the fused MHC+grade path (vs superpixel fallback). */
        val fusedFrames: Int,
        /** Retired video RCD count; always zero, retained for stats compatibility. */
        val rcdFrames: Int,
        /** Graded frames with the HAL lens-shading (vignetting) map applied. */
        val shadedFrames: Int,
        /**
         * CPU cost per frame (submits + blit setup). The GPU executes
         * overlapped and is NOT in this number; small here proves the CPU
         * never stalls on it (blocking era: ~9ms).
         */
        val cpuChainMsAvg: Float,
        /** Worst single-frame CPU chain this take (spike hunter for drops). */
        val cpuChainMsMax: Float,
        /** Frames whose CPU chain exceeded the 33.4ms frame (each one drops the next camera image). */
        val overBudgetFrames: Int,
        /** Worst full camera-thread occupancy per frame (adopt + chain): the true drop predictor. */
        val cycleMsMax: Float,
        /** Frames whose full occupancy exceeded the 33.4ms frame. */
        val cycleOverBudget: Int,
        /** Head frames dropped before the first capture result (expected warm-up, not mid-take loss). */
        val headDroppedFrames: Int,
        /** Frames with a monitor preview submitted (best-effort; skips never affect the encode). */
        val previewFrames: Int,
        /** Graded frames whose monitor preview was skipped (busy worker/surface/pipeline). */
        val previewSkipped: Int,
        /** Deepest record backlog seen (sheds only beyond RecordPressure.queueDepth). */
        val maxBacklogDepth: Int,
        /** Dumb-copy cost per frame (the only CPU pixel work). */
        val copyMsAvg: Float,
        /** Worst single-frame copy this take (DRAM contention hunter). */
        val copyMsMax: Float,
        /** GPU queue time still outstanding at worker arrival (avg). */
        val fenceWaitMsAvg: Float,
        /** Worst single-frame fence wait (GPU-bound proof when high). */
        val fenceWaitMsMax: Float,
        /** True when P010 direct input is active (true 10-bit content). */
        val true10Bit: Boolean,
        /** Frames dropped for lack of a free codec input buffer. */
        val inputStarved: Int,
        /** Frames queued with stale/zero pixels after a submit failure. */
        val degradedFrames: Int,
        /** Unexpected frame-path exceptions (must stay 0; see onFrame). */
        val frameErrors: Int,
        val audioChunks: Int,
        val audioFrames: Long,
        val audioDropped: Int,
        val hasAudio: Boolean,
        /** Legacy AAC counter; zero for uncompressed PCM recordings. */
        val aacBytes: Long,
        /** PCM chunks written to the container. */
        val audioOutBufs: Int,
        val outputBuffers: Int,
        val outputBytes: Long,
        val fileBytes: Long,
        /** PowerManager thermal status sampled at start (0=none). */
        val thermalStatus: Int,
        /** True when heat forced a cheaper rung/step/path. */
        val heatDegraded: Boolean,
        /** Output profile name for this take (BT709/SLOG3/HLG). */
        val profile: String,
        /** True when a gyro sidecar was captured + written for the warp pass. */
        val hasStabGyro: Boolean,
        /** Gyro samples in the sidecar (0 when [hasStabGyro] is false). */
        val stabGyroSamples: Long,
    )

    var bitrate: Int = EncodedVideoProbe.BITRATE
    var fps: Int = EncodedVideoProbe.FPS
    var width: Int = EncodedVideoProbe.WIDTH
    var height: Int = EncodedVideoProbe.HEIGHT
    /**
     * Grade lift in EV (default 0: the developed chain renders metered
     * exposure correctly — 18% gray lands at 46% — so no lift is needed;
     * the slider in the video HUD adjusts live). Volatile: the HUD
     * writes on the UI thread, the camera thread reads per frame.
     */
    @Volatile var exposureEv: Float = 0f

    /**
     * Scene meter settings for [VideoAutoBrightness] (null = off): the take gets
     * the brightness the viewfinder showed. Log takes ignore it (the footage is
     * graded later) and manual exposure pauses it. Set before [start].
     */
    internal var autoBrightness: AdaptiveExposureTuning? = null
    private var brightness: VideoAutoBrightness? = null
    private var brightnessWorkspace: AdaptiveDevelopmentExposure.Workspace? = null
    private var brightnessLens: LensShadingModel? = null
    private var brightnessLogs = 0
    /** [exposureEv] plus the auto brightness of the frame being submitted. Camera thread. */
    private var frameExposureEv = 0f

    /**
     * Called once during [stop], as soon as the camera and the GPU are free and
     * while the file is still being finished, so the viewfinder can come back
     * early. Not called for stabilized takes (the warp needs the GPU next).
     */
    internal var onCameraReleased: (() -> Unit)? = null
    /** True when this take records from the handed-over viewfinder session. */
    internal var usesLiveSession = false
        private set

    /** User grade saturation (1 = neutral), folded into the CCM per frame; live. */
    @Volatile var saturation: Float = VfVideoGrade.DEFAULT_SATURATION

    /** User grade vibrance (0 = neutral), applied in the record shader; live. */
    @Volatile var vibrance: Float = VfVideoGrade.DEFAULT_VIBRANCE
    /** User grade brilliance (0 = neutral), applied in the record shader; live. */
    @Volatile var brilliance: Float = VfVideoGrade.DEFAULT_BRILLIANCE
    /** Look panel contrast / highlights / shadows, live like the rest of the grade. */
    @Volatile var tone: VideoTone = VideoTone()

    /**
     * Display rotation written to the MP4 (0/90/180/270, clockwise), frozen
     * at take start from the device orientation. Frames are encoded in
     * sensor orientation, so players need this tkhd matrix to show them upright.
     */
    var orientationHintDegrees: Int = 0
    /**
     * Output profile for the take (BT709/SLOG3/HLG). Decided at take
     * start (the encoder format is fixed then); the HUD toggle applies
     * to the next take. Read into [sessionProfile] in [start].
     */
    @Volatile var recordingCrop: VideoCrop = VideoCrop.WIDE_16_9
    @Volatile var recordingProfile: EncodedVideoProfile = EncodedVideoProfile.BT709
    /** Optional user-owned S-Gamut3.Cine/S-Log3 -> SDR Rec.709 cube, frozen per take. */
    internal var recordLut: CubeLut? = null
    internal var recordLutIntensity: Float = 1f
    /** Test-only timing of submission backpressure; disabled in normal recording. */
    internal var diagnoseFrameStages = false
    private var diagnosticCaptureTimestamp = 0L
    private var diagnosticImageTimestamp = 0L
    private var diagnosticRawFrames = 0
    private var sessionRecordLut: CubeLut? = null
    private var sessionLutIntensity = 1f
    private val outputProfile get() = if (sessionRecordLut != null) EncodedVideoProfile.BT709 else sessionProfile
    /** Effective profile for this take (snapshot of [recordingProfile]). */
    private var sessionProfile: EncodedVideoProfile = EncodedVideoProfile.BT709
    /**
     * Take monitor: the camera thread submits one tiny P010->RGBA8
     * preview dispatch per graded frame (same-queue ordered behind the
     * encode) and hands the buffer + completion fd to this view, which
     * presents it on its own GL worker. Best-effort and never gating:
     * null (or a busy worker/surface) only skips monitor frames, the
     * encode is unaffected. No RAW-viewfinder fan-out runs during a
     * Encoded Video take, so no second full-res dispatch contends with the
     * record submits.
     */
    @Volatile private var previewView: EncodedVideoPreviewView? = null

    fun attachPreviewDisplay(view: EncodedVideoPreviewView?) {
        previewView = view
    }
    /** Resolution ladder rung (sensor pixels; encoder output stays 4K). */
    var rung: EncodedVideoLadder.Rung = EncodedVideoLadder.Rung.FULL
    /**
     * Superpixel stride (2 = every quad, 4 = every 4th quad): compute-side
     * scaling with identical FOV, for sensors with no binned RAW sizes.
     * Superpixel-fallback path only; MHC always demosaics the full crop.
     */
    var computeStep: Int = 2
    /**
     * Demosaic preference (default fused MHC+grade). False forces the
     * superpixel fallback: A/B lever and field escape hatch. Session
     * setup still falls back automatically when fused is unavailable.
     */
    var preferMhc: Boolean = true
    /**
     * Demosaic backend for the take (default [VideoDemosaic.DUALGREEN]).
     * Decided at take start like [recordingProfile]; the Video tab applies
     * to the next take. MHC initialization failure falls back to superpixel.
     */
    @Volatile var videoDemosaic: VideoDemosaic = VideoDemosaic.DUALGREEN

    /** DualGreen false-colour guard for the take (Video tab, default on). */
    @Volatile var dualGreenGuard: Boolean = true

    /** Encoded-video codec for the take: HEVC (MediaCodec) or APV (our Vulkan encoder). */
    @Volatile var videoCodec: VideoCodec = VideoCodec.HEVC

    /** HEVC 10-bit Master take: [bitrate] is the Master rate, not clamped to the advertised cap. */
    @Volatile var masterBitrate: Boolean = false

    /**
     * User-chosen bitrate (Video tab "Custom", HEVC and H.264): [bitrate] is
     * the user's rate, clamped only to [EncodedVideoProbe.CUSTOM_MAX_MBPS]
     * (or the advertised cap if higher), like Master.
     */
    @Volatile var customBitrate: Boolean = false

    /** Timing, hand-over, key frames, H.264 profile and levels (Video tab). Decided at take start. */
    @Volatile internal var encoding: VideoEncodingOptions = VideoEncodingOptions()

    /** This take's codes are full range: asked for, and the pictures reach the encoder as YUV. */
    private var fullRangeTake = false

    /** User picked 8-bit HEVC: skip the 10-bit rungs, go straight to the SDR/EGL encoder. */
    @Volatile var force8Bit: Boolean = false

    /** APV fixed-QP quality preset (APV takes only). */
    @Volatile var apvQuality: ApvVideoEncoder.Quality = ApvVideoEncoder.Quality.HIGH

    /** CineForm quality level (CineForm takes only). */
    @Volatile var cfhdQuality: CfhdVideoEncoder.Quality = CfhdVideoEncoder.Quality.FILM_SCAN_1
    /** Internal validation only; deliberately absent from preferences and the UI.
     * Requires later Android quality/cadence acceptance before public selection.
     */
    internal var validatePublicPhotoRcd: Boolean = false
    internal var validatePublicPhotoRcdOptimized: Boolean = false
    internal var validatePublicPhotoRcdResponseCache: Boolean = false
    internal var validatePublicPhotoRcdTiled: Boolean = false
    internal var validatePublicPhotoRcdImages: Boolean = false
    internal var validatePhotoRcdRecordingCandidate: Boolean = false
    internal var validatePhotoRcdBakedStages: Boolean = false
    internal var validatePhotoRcdPackedCells: Boolean = false
    internal var validatePhotoRcdDirectRaw: Boolean = false
    internal var validatePhotoRcdRequirementsInput: Boolean = false
    internal var validatePhotoRcdGpuWriter: Boolean = false
    internal var validatePhotoRcdNormalizeOnce: Boolean = false
    internal var validatePhotoRcdSharedFinal: Boolean = false
    internal var validatePhotoRcdTileLocal: Boolean = false
    internal var validatePhotoRcdFrameGlobal: Boolean = false
    /** Frame-global RCD grades and packs P010 inside its final pass (no RGB intermediate). */
    internal var validatePhotoRcdFusedGrade: Boolean = false
    internal var validatePhotoRcdGpuImage: Boolean = false
    internal var validatePhotoRcdReconstructionScale: Int = 1
    internal var photoRcdTrace: PhotoRcdRecordingTrace? = null
    private var photoRcdRenderer: PhotoRcdRenderer? = null
    private val publicPhotoRcdFrames = AtomicInteger(0)
    /**
     * Lens-shading (vignetting) correction (default on): the per-frame
     * HAL gain map multiplies demosaiced RGB pre-WB, like the
     * viewfinder. False records raw sensor falloff (A/B lever; also
     * skipped automatically when the HAL pre-applies shading).
     */
    var correctShading: Boolean = true
    /**
     * Heat escape hatch (default on): at SEVERE+ the take degrades one
     * rung/step instead of wedging. False pins the requested config
     * (tests use this for determinism under heat).
     */
    var allowThermalDegrade: Boolean = true

    private var camThread: HandlerThread? = null
    private var camHandler: Handler? = null
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var sensorPreview: ImageReader? = null
    /** Sensor mode only this take uses; set before start. The camera's normal mode when null. */
    internal var sensorMode: SensorVideoMode? = null
    private var sensorRun: SensorVideoRun? = null
    private var rawSize: Size? = null
    private var exportSize: Size? = null
    private var cropRect: EncodedVideoLadder.Crop? = null
    private var chars: CameraCharacteristics? = null
    /** Static calibration CCM baked once per start(); null when unavailable. */
    private var staticCcm: FloatArray? = null
    /** Live HAL transform found to contain white balance; holds for the take so colour never jumps. */
    private var liveCcmRejected = false
    private var channels: IntArray = intArrayOf(0, 1, 2, 3)

    private var codec: MediaCodec? = null

    // APV take: copy workers encode the P010 staging on our Vulkan encoder,
    // the ordered gate queues samples, the drain thread muxes them. MediaCodec
    // is not created. Output buffers are pooled (Media3 copies on write).
    private var apvEncoder: ApvVideoEncoder? = null
    /** Per-frame QP: preset QP as the floor, preset bpp as the per-frame cap. */
    @Volatile private var apvRate: ApvRateControl? = null
    /** CineForm take: same path as APV (copy-worker encode, ordered samples, drain), MOV container. */
    private var cfhdEncoder: CfhdVideoEncoder? = null
    /** Our own GPU encoder (APV or CineForm) instead of MediaCodec; the apv* queues serve both. */
    private val apvMode get() = apvEncoder != null || cfhdEncoder != null
    private val apvPool = LinkedBlockingQueue<java.nio.ByteBuffer>()
    private class ApvSample(val data: java.nio.ByteBuffer?, val size: Int, val ptsUs: Long)
    private val apvSamples = LinkedBlockingQueue<ApvSample>()
    private val apvEos = ApvSample(null, 0, Long.MIN_VALUE)
    private val apvLogNs = java.util.concurrent.atomic.AtomicLong(0L)

    /** Once a second: CineForm per-stage timing window (logcat tag $TAG, "CFHD perf"). */
    private fun logCfhdPerf(enc: CfhdVideoEncoder) {
        val now = android.os.SystemClock.elapsedRealtimeNanos()
        val last = apvLogNs.get()
        if (last != 0L && now - last < 1_000_000_000L) return
        if (!apvLogNs.compareAndSet(last, now)) return
        if (last == 0L) return
        val t = enc.times()
        if (t.size < 13 || t[2] <= 0f) return
        Log.i(TAG, ("CFHD perf %.0ffps slots=%.0f contended=%.0f | avg/max ms wait %.1f/%.1f " +
            "upload %.1f/%.1f encode %.1f/%.1f (gpu %.1f/%.1f) | job %.1f/%.1f " +
            "dropped=%d starved=%d pool=%d muxQ=%d | %s %s").format(
            t[2] * 1e9f / (now - last), t[4], t[3], t[5], t[9], t[6], t[10], t[7], t[11], t[8], t[12],
            copyMsAvg, copyMsMax, dropped.get(), inputStarved.get(), apvPool.size, apvSamples.size,
            cfhdQuality.label, CfhdVideoEncoder.stageSummary(t)))
    }

    /** Once a second: APV per-stage timing window (logcat tag $TAG, "APV perf"). */
    private fun logApvPerf(enc: ApvVideoEncoder) {
        val now = android.os.SystemClock.elapsedRealtimeNanos()
        val last = apvLogNs.get()
        if (last != 0L && now - last < 1_000_000_000L) return
        if (!apvLogNs.compareAndSet(last, now)) return
        if (last == 0L) return
        val t = enc.times()
        if (t.size < 15 || t[2] <= 0f) return
        Log.i(TAG, ("APV perf %.0ffps slots=%.0f contended=%.0f | avg/max ms wait %.1f/%.1f " +
            "upload %.1f/%.1f encode %.1f/%.1f (gpu %.1f/%.1f) out %.1f/%.1f | job %.1f/%.1f " +
            "dropped=%d starved=%d pool=%d muxQ=%d | qp=%d pace=%d").format(
            t[2] * 1e9f / (now - last), t[4], t[3], t[5], t[10], t[6], t[11], t[7], t[12], t[9], t[14],
            t[8], t[13], copyMsAvg, copyMsMax, dropped.get(), inputStarved.get(), apvPool.size, apvSamples.size,
            apvRate?.nextQp() ?: apvQuality.qp, apvRate?.paceQp ?: 0))
    }
    /** True when this take feeds the encoder through a P010 ImageWriter (Surface-only encoders). */
    internal var preferRcdGpuWriter = false // Compatibility test lever; GPU writer is retired.
    @Volatile private var gpuWriterMode = false
    /** This take started with the GPU writing the encoder's own pictures (it may have fallen back since). */
    @Volatile private var zeroCopyTake = false
    private var encoderLayout: EncoderLayout? = null

    /** This take's encoder takes 8-bit pictures (NV12) written by the GPU; [eightBitMode] is the older way over EGL. */
    private var nv12Take = false
    /** The develop shaders now loaded write NV12. With live stabilization only the warp does, so they stay 10-bit. */
    private var gpuOut8 = false
    private var gpuStagesFor: Pair<EncodedVideoLadder.Crop, Boolean>? = null
    /** Tests: true / false forces zero copy on or off; null = the phone's default. */
    internal var zeroCopyOverride: Boolean? = null
    /** Tests of the fallback: 0 = refused at the start, n = breaks after n frames, -1 = off. */
    internal var zeroCopyFailAfter = -1
    private val zeroCopyFrames = AtomicInteger(0)
    private var writerMode = false
    private var imageWriter: ImageWriter? = null
    private var writerSurface: Surface? = null
    /** True on the 8-bit SDR fallback (Main profile + EGL present of converted RGBA8). */
    private var eightBitMode = false
    private var sdrEgl: EglPusher? = null
    private var sdrSurface: Surface? = null
    private var sdrProgram = 0
    private var sdrTexture = 0
    private var sdrQuad: java.nio.FloatBuffer? = null
    @Volatile private var sdrEglCurrent = false
    @Volatile private var sdrConvertFailed = false
    private var muxer: TakeMuxer? = null
    private var videoTrack: Int = -1
    private var audioTrack: Int = -1
    @Volatile private var videoFormat: MediaFormat? = null
    /** Drain thread: the encoder's output format carries csd-0 (parameter sets). */
    /** Track format complete: codec config known (CineForm needs none: every sample is self-contained). */
    private val videoFormatHasCsd get() = videoFormat?.let {
        it.containsKey("csd-0") || it.getString(MediaFormat.KEY_MIME) == CfhdVideoEncoder.MIME
    } == true
    @Volatile private var audioFormat: MediaFormat? = null
    private var muxerStarted = false
    /** True when this take carries an audio track (decided at start). */
    @Volatile private var audioRequired = false
    private var drainThread: Thread? = null
    private val draining = AtomicBoolean(false)
    private var eosSeen = CountDownLatch(1)
    @Volatile private var drainDeadlineMs = Long.MAX_VALUE
    /** Set false before [start] to record silent video without asking for the mic. */
    var audioEnabled: Boolean = true
    /**
     * Uncompressed audio: PCM16 48 kHz stereo straight into the MP4 (the
     * pre-AAC behaviour, bfa3f1a8). Off = AAC-LC (social uploads accept it;
     * raw PCM in MP4 breaks audio on some uploaders). Set before start().
     */
    var uncompressedAudio: Boolean = false
    /**
     * Set false before [start] to skip gyro capture (OG-only takes).
     * When true, full-take gyro + the queued-frame timestamp table are
     * captured and [stop] writes the warp sidecar next to the MP4.
     */
    var stabEnabled: Boolean = true
    /**
     * Photo-tile handoff: sensor exposure/WB/focus shared with photo modes.
     * Digital LOG gain stays on [exposureEv]; these fields drive the sensor.
     * Set before [start] via [configureVideoManual]; live tweaks go through
     * [setVideoManualControl] which rebuilds the repeating request.
     */
    @Volatile var monitoringSuspended: Boolean = false
    @Volatile var focusPeakingEnabled: Boolean = false
    @Volatile var onFocusPeaking: ((FocusPeakingFrame?) -> Unit)? = null
    private val recordingPeaking = RecordingFocusPeaking()
    @Volatile internal var rawExposureSettings = RawExposureAssistSettings(spotMeter = false)
        set(value) { field = value; recordingExposure.configure(value) }
    @Volatile internal var onRawExposureAssist: ((RawExposureAssistFrame?) -> Unit)? = null
    private val recordingExposure = RawExposureAssist(appContext) { onRawExposureAssist?.invoke(it) }

    @Volatile var videoManual: VideoManualSnapshot = VideoManualSnapshot()
    var videoLocks: VideoRecordLocks = VideoRecordLocks()
    var videoMeteredIso: Int = 100
    var videoMeteredShutterNanos: Long = 10_000_000L
    var videoMeteredFocus: Float? = null
    /** Exposure of the newest frame, for the on-screen readout only; 0 until a result arrives. */
    @Volatile var liveIso = 0
        private set
    @Volatile var liveShutterNanos = 0L
        private set

    fun configureVideoManual(
        snapshot: VideoManualSnapshot,
        meteredIso: Int,
        meteredShutterNanos: Long,
        meteredFocus: Float?,
        locks: VideoRecordLocks,
    ) {
        videoManual = snapshot
        videoMeteredIso = meteredIso
        videoMeteredShutterNanos = meteredShutterNanos
        videoMeteredFocus = meteredFocus
        videoLocks = locks
    }

    private var pcm: AudioPcmRecorder? = null
    /** PCM16 -> AAC-LC stage; its packets are what reaches the muxer. */
    @Volatile private var aac: AacAudioEncoder? = null
    /** One encoded audio packet (AAC-LC) waiting for the drain thread to mux it. */
    private data class AudioSample(val data: java.nio.ByteBuffer, val ptsUs: Long)
    private var audioStartUs = Long.MIN_VALUE
    private var audioCapturedFrames = 0L
    private val muxAudioQueue =
        ArrayBlockingQueue<AudioSample>(256)
    private val audioChunks = AtomicInteger(0)
    private val audioFrames = AtomicLong(0)
    private val audioDropped = AtomicInteger(0)
    private val audioOutBufs = AtomicInteger(0)
    @Volatile private var hasAudioStream = false
    @Volatile private var aacBytesOut = 0L
    // Stab gyro capture (post-record warp pass): full-take MotionRecorder
    // (same class the CRAW path uses) + the queued-frame sensor-ts
    // table. The table appends in queueReady — the ONLY point that sees
    // exactly the queued frames in order (the gate advances past starved
    // copies, so submit order would misalign the warp by every starve).
    private var stabMotion: MotionRecorder? = null
    @Volatile private var stabTableArmed = false
    /** Stabilize while recording: one file, no pass after the take. Needs [stabEnabled]. */
    var stabLiveRequested = false
    /** Non-null while this take is stabilized live. Camera thread, then the stop thread. */
    private var stabLive: StabLiveStage? = null
    /** The take asked for live stabilization and is being recorded without it. */
    @Volatile var stabLiveUnavailable = false
        private set
    private val stabFrameTs = ArrayList<Long>()
    private var stabFocalMm = 0f
    private var stabSensorWMm = 0f
    private var stabSensorHMm = 0f
    private var stabOrientation = 0
    private var stabFront = false
    private var stabGyroSamples = 0L
    // Sidecar v2 (StabPlanner): per-frame row timing + lens calibration,
    // keyed by SENSOR_TIMESTAMP from the capture callback (camera thread),
    // joined to the queued-frame table at stop. Static calibration below.
    private class StabFrameMeta(val exposureNs: Long, val skewNs: Long, val intrinsics: FloatArray?)
    private val stabFrameMeta = HashMap<Long, StabFrameMeta>()
    private val stabOis = ArrayList<StabSidecar.OisSample>()
    private var stabLensIntrinsics: FloatArray? = null
    private var stabLensDistortion: FloatArray? = null
    private var stabPreCorr: android.graphics.Rect? = null
    private var stabActive: android.graphics.Rect? = null

    private data class Slot(
        var export: HardwareBufferRef? = null,
        var rawUpload: HardwareBufferRef? = null,
        var p010: HardwareBufferRef? = null,
        var preview: HardwareBufferRef? = null,
        /** Full-res RGBA8 convert target (8-bit SDR fallback takes only). */
        var rgb8: HardwareBufferRef? = null,
        var fd: Int = -1,
        var ptsUs: Long = 0L,
        // Copy-worker handoff: the camera thread awaits the previous
        // job, then replaces this with a fresh latch before enqueueing.
        var jobDone: CountDownLatch = CountDownLatch(0),
        // Monitor-present handoff: the camera thread only submits a
        // preview when the previous present released this (else it
        // skips — the encode never waits on the monitor), then
        // replaces it with a fresh latch the view counts down after
        // its sampling completes (glFinish), before slot reuse.
        var previewDone: CountDownLatch = CountDownLatch(0),
    )
    private val slots = arrayOf(Slot(), Slot(), Slot())
    private var rawImportFallback = EncodedRawImportFallback()
    // RAW staging tiers under the plane-upload fallback (camera AHB not
    // importable, e.g. Adreno 825): 1 = GPU reads the Image plane's own CPU
    // mapping, 2 = multi-threaded copy into a mapped GPU buffer. 0 = not yet
    // staged this take; rawStageOff = both failed, use the BLOB upload.
    private var rawStageOff = false
    // The GPU copies the camera rows (RawGpuCopy): tried before the CPU tiers. Checks left against the CPU's rows.
    private var rawGpuCopyOff = false
    private var rawGpuCopyChecks = 0
    private var rawStageTier = 0
    /** Tier 1 in use: each job drops its import at its fence, before the Image closes. */
    @Volatile private var rawStageHost = false
    // OUR P010 staging layout (allocator-described, submit-validated).
    private var ourYStrideB: Int = 0
    private var ourUvStrideB: Int = 0
    // Codec input layout (plane metadata, CPU-visible; no AHB needed).
    // Published last by discovery (volatile): a non-zero value means every
    // codec layout field below and p010Size are already visible to the other
    // copy worker.
    @Volatile private var yStrideB: Int = 0
    private var uvStrideB: Int = 0
    private var vStrideB: Int = 0
    private var yPxStrideB: Int = 0
    private var uvPxStrideB: Int = 0
    private var vPxStrideB: Int = 0
    // ImageWriter input layout (writer path only; discovered from the first writer image).
    @Volatile private var wyStrideB: Int = 0 // published last, like yStrideB
    private var wuvStrideB: Int = 0
    private var wvStrideB: Int = 0
    private var wyPxStrideB: Int = 0
    private var wuvPxStrideB: Int = 0
    private var wvPxStrideB: Int = 0
    private var p010Size: Int = 0
    private val layoutLock = Any()
    private var frameCounter: Long = 0L
    private var lastQueuedPts: Long = Long.MIN_VALUE
    private var queues: Int = 0

    private val captureResults = VideoResultWindow<CaptureResult>()
    private data class PendingResultFrame(val reader: ImageReader, val image: Image, val deadlineMs: Long)
    /** Camera thread blocked on a slot's previous job (ms): sum, max, frames that waited over 1 ms. */
    private var slotWaitMs = 0f; private var slotWaitMsMax = 0f; private var slotWaits = 0
    // Camera-thread owned. Hold depth follows the measured result lag
    // ([VideoResultLag]), capped so READER_GPU_RESERVE images stay free for GPU work.
    private val pendingResultFrames = java.util.ArrayDeque<PendingResultFrame>()
    private var resultLag = VideoResultLag(AdpfHint.frameNs(30))
    private var warmStart = RecordWarmStart(30)
    private var readerImages = RecordPressure.READER_BASE
    /** Frames waiting for the recorder thin out the monitor and overlays first (camera thread). */
    private val pressure = RecordPressure()
    private var pressureEnabled = true
    private var overlayTick = 0
    private val resultDrain = Runnable { drainPendingResults() }
    /** Reused by [refreshVideoRequest]; a null callback there silently ended result pairing. */
    private var repeatingCallback: CameraCaptureSession.CaptureCallback? = null

    @Volatile private var accepting: Boolean = false
    @Volatile private var timeOriginNs: Long = Long.MIN_VALUE
    private val acquired = AtomicInteger(0)
    private val graded = AtomicInteger(0)
    private val dropped = AtomicInteger(0)
    private val resultMiss = AtomicInteger(0)
    private val staleResults = AtomicInteger(0)
    private val waitFree = AtomicInteger(0)
    private val fallbackWaits = AtomicInteger(0)
    private val fusedCount = AtomicInteger(0)
    /** Session demosaic path (decided in start; fused unless unavailable). */
    private var useFused = false
    /** Fused take runs DualGreen (native confirmed), else MHC. */
    private var fusedDualGreen = false
    /** This take's staging is P210 (true 4:2:2 for our APV encoder). */
    private var chroma422 = false
    @Volatile private var gpuSessionPinned = false
    @Volatile private var heatThermalStatus: Int = 0
    @Volatile private var heatDegraded: Boolean = false
    /** Effective compute step for this take (heat may raise it above [computeStep]). */
    private var sessionStep: Int = 2
    private val inputStarved = AtomicInteger(0)
    private val degradedFrames = AtomicInteger(0)
    private val frameErrors = AtomicInteger(0)
    private val shadedCount = AtomicInteger(0)
    /** Cached HAL lens-shading map (content-keyed; the HAL map is session-static). */
    private var shadeKey = 0L
    private var shadeDims: IntArray? = null
    private var shadeGains: ShortArray? = null
    private var shadeHalApplied = false
    private var shadeLogged = false
    @Volatile private var cpuChainMsAvg = 0f
    @Volatile private var cpuChainMsMax = 0f
    private val overBudget = AtomicInteger(0)
    @Volatile private var cycleMsMax = 0f
    private val cycleOverBudget = AtomicInteger(0)
    /** Head warm-up drops (pre-result gate); excluded from [dropped] mid-take health. */
    private val headDropped = AtomicInteger(0)
    /** Monitor previews submitted / skipped (best-effort; never gates the encode). */
    private val previewCount = AtomicInteger(0)
    private val previewSkipped = AtomicInteger(0)
    /** Session preview state (decided in start; disabled gracefully on any failure). */
    private var previewEnabled = false
    /**
     * Above 30 fps the monitor shows every other graded frame (the file
     * keeps every frame): half the preview dispatches and GL presents
     * beside a record kernel that fills most of the 16.7 ms budget
     * (utalpt/rawr 674076c4). debug.rawlens.rec_monitor_all=1 shows every frame.
     */
    private var monitorEveryOther = false
    private var monitorTick = 0L
    private val monitorThrottled = AtomicInteger(0)
    private var previewWidth = 0
    private var previewHeight = 0
    private var previewBox = VfRecordPreview.PREVIEW_BOX
    private var previewRotation = 0
    private var previewMirrored = false
    private var previewErrorLogged = false
    @Volatile private var maxBacklogDepth = 0
    @Volatile private var copyMsAvg = 0f
    @Volatile private var copyMsMax = 0f
    @Volatile private var fenceWaitMsAvg = 0f
    @Volatile private var fenceWaitMsMax = 0f
    /** Encoder latency EMA (queueInputBuffer -> drained output with the same PTS). */
    @Volatile private var encLatencyMsAvg = 0f
    /** Muxer writeSampleData cost EMA (storage-write busy fraction input). */
    @Volatile private var muxWriteMsAvg = 0f
    /**
     * Queue timestamps by PTS for encode-latency (gate thread writes,
     * drain thread reads+removes; capped: full takes must not grow it).
     */
    private val queuedPtsNs = LinkedHashMap<Long, Long>()
    private val queuedPtsLock = Any()
    @Volatile private var true10Bit = false
    private val outBufs = AtomicInteger(0)
    /** MediaCodec name of the current HEVC take (quirk memory key). */
    @Volatile private var activeCodecName = ""
    /** Set when this take failed as 10-bit HEVC and marked the device: the caller restarts in 8-bit. */
    @Volatile var hevc10FellBack = false
        private set
    private val outBytes = AtomicLong(0)
    /**
     * First muxed video sample time (elapsedRealtimeNanos): the output-fps
     * window starts here, not at take start — camera/encoder bring-up (~1.5s
     * of dead time before the first output) would otherwise read as a
     * permanent ~20% fps deficit on the overlay.
     */
    @Volatile private var firstOutNs = 0L

    /**
     * Trailing muxed-sample timestamps (elapsedRealtimeNanos) for the HUD
     * output-fps estimate: the drain thread appends per muxed sample, [snapshot]
     * copies out under the same lock. A cumulative average since the first
     * sample dilutes a sustained slowdown more every minute (a take that
     * drops to 20 fps at minute three still reads ~29); the trailing-window
     * rate tracks the current cadence and decays honestly when muxing stalls.
     */
    private val muxTimesLock = Any()
    private val muxTimes = LongArray(MUX_TIMES_CAP)
    private var muxTimesHead = 0
    private var muxTimesCount = 0

    /** Drain-thread record of one muxed video sample at [w1] (after writeSampleData). */
    private fun recordMuxedSample(w1: Long) {
        if (firstOutNs == 0L) firstOutNs = w1
        synchronized(muxTimesLock) {
            muxTimes[muxTimesHead] = w1
            muxTimesHead = (muxTimesHead + 1) % MUX_TIMES_CAP
            if (muxTimesCount < MUX_TIMES_CAP) muxTimesCount++
        }
        outBufs.incrementAndGet()
    }

    /** Chronological copy of the trailing mux timestamps, for [snapshot]. */
    private fun muxTimesSnapshot(): LongArray = synchronized(muxTimesLock) {
        val out = LongArray(muxTimesCount)
        val oldest = (muxTimesHead - muxTimesCount + MUX_TIMES_CAP) % MUX_TIMES_CAP
        for (i in 0 until muxTimesCount) out[i] = muxTimes[(oldest + i) % MUX_TIMES_CAP]
        out
    }
    private var outputFile: File? = null
    private var directOutput: DirectRecordingOutput? = null
    @Volatile private var writeFailure: Exception? = null
    @Volatile var onRecordingError: ((String) -> Unit)? = null
    private val recordingErrorSent = java.util.concurrent.atomic.AtomicBoolean(false)
    private var lastStorageCheckMs = 0L

    private fun recordingBytes(): Long = runCatching {
        directOutput?.bytes() ?: outputFile?.length() ?: 0L
    }.getOrDefault(0L)

    /** Per-device memory of an HEVC encoder that cannot take 10-bit input. */
    object Hevc10Quirk {
        private const val QUIRK_PREFS = "encoded_video_quirks"
        private const val KEY_HEVC10_BROKEN = "hevc10_broken_codec"
        fun hevc10BrokenCodec(ctx: android.content.Context): String? =
            ctx.getSharedPreferences(QUIRK_PREFS, android.content.Context.MODE_PRIVATE)
                .getString(KEY_HEVC10_BROKEN, null)
        fun hevc10Broken(ctx: android.content.Context): Boolean = hevc10BrokenCodec(ctx) != null
        fun markHevc10Broken(ctx: android.content.Context, codec: String) {
            ctx.getSharedPreferences(QUIRK_PREFS, android.content.Context.MODE_PRIVATE)
                .edit().putString(KEY_HEVC10_BROKEN, codec.ifBlank { "unknown" }).apply()
        }
        fun clearHevc10Broken(ctx: android.content.Context) {
            ctx.getSharedPreferences(QUIRK_PREFS, android.content.Context.MODE_PRIVATE)
                .edit().remove(KEY_HEVC10_BROKEN).apply()
            EncoderMemory.forgetCopyTrials(ctx)
        }
    }

    private fun failRecording(error: Exception) {
        if (!recordingErrorSent.compareAndSet(false, true)) return
        writeFailure = error
        accepting = false
        try { onRecordingError?.invoke(error.message ?: "Recording destination failed") } catch (_: Exception) {}
    }
    private var startRealtimeMs: Long = 0L

    fun start(output: File) {
        directOutput = null
        startInternal(output)
    }

    internal fun start(output: DirectRecordingOutput) {
        directOutput = output
        startInternal(null)
    }

    private fun startInternal(output: File?) {
        EncodedVideoBreadcrumb.mark(appContext, "start")
        MemoryLeakDiagnostics.sampleAsync("encoded_video-start")
        check(device == null) { "Already started" }
        try {
            startTake(output)
        } catch (e: Exception) {
            abortStart()
            throw e
        }
    }

    /**
     * Start-failure cleanup (V1, docs/refactor/video-study.md): a throw after
     * the copy workers start (no 10-bit encoder, P010 allocation, Vulkan
     * init) used to leave both copy threads polling forever plus the codec,
     * muxer, drain thread and audio. Same order as [stop] without the EOS
     * flush; every step tolerates state that was never created.
     */
    private fun abortStart() {
        accepting = false
        stopAudio()
        stopCopyWorker()
        for (s in slots) {
            if (s.fd != -1) {
                try { VfEglImport.closeSyncFd(s.fd) } catch (_: Exception) {}
                s.fd = -1
            }
        }
        draining.set(false)
        try { drainThread?.join(10_000) } catch (_: InterruptedException) {}
        drainThread = null
        val mux = muxer
        muxer = null
        try { mux?.release() } catch (_: Exception) {}
        muxerStarted = false
        teardown()
        outputFile?.let { if (it.exists() && it.length() == 0L) it.delete() }
        // A refused start is not a crash: clear the stage like stop() does.
        EncodedVideoBreadcrumb.clear(appContext)
    }

    private fun startTake(output: File?) {
        // DCG14 is a fixed 30 fps sensor scenario; other rates would break the root mode.
        lapisLease?.spec?.let { fps = it.recordingFps(fps) }
        sensorMode?.let { fps = it.fps }
        require(fps in listOf(24,30,60)) { "take fps must be 24, 30 or 60 (got $fps)" }
        require(VfEglImport.available) { "rawLensVfEgl native library unavailable" }
        require(VfVulkan.available) { "Vulkan bridge unavailable" }
        synchronized(retainedWriterJobs) {
            val iterator=retainedWriterJobs.iterator()
            while(iterator.hasNext()) {
                val job=iterator.next()
                if(VfEglImport.awaitSyncFd(job.fd,0)) {
                    VfEglImport.closeSyncFd(job.fd)
                    runCatching { job.rawLease.close() };runCatching { job.writerImage?.close() };runCatching { job.p010.close() }
                    iterator.remove()
                }
            }
            check(retainedWriterJobs.isEmpty()) { "Previous encoder writer GPU work remains incomplete" }
        }
        resetTakeState(output)
        // ~100 ms of AudioRecord + AAC setup, independent of the rest: run it alongside.
        audioStarter = Thread({
            try { startAudio() } catch (e: Exception) { audioStartFailure = e }
        }, "EncodedVideoAudioStart").apply { start() }
        val geometry = resolveGeometry()
        // Never encode wider than the sensor crop. A crop narrower than the
        // request (8 MP ultrawide 3264x1836 vs 4K) has no detail to fill it
        // and runs the generic per-pixel upscale shader: on the Mali-G615
        // that took ~21 fps and kept the HIGH-priority record queue saturated,
        // which starved the UI renderer and froze the app. Step down to the
        // largest ladder rung that fits the crop instead.
        EncodedVideoProbe.ENCODE_LADDER.firstOrNull { it.width <= geometry.crop.width }
            ?.takeIf { geometry.crop.width < width && it.width < width }
            ?.let {
                Log.i(TAG, "encode ${width}w > crop ${geometry.crop.width}w; capped to ${it.width}w")
                width = it.width
            }
        VfVulkan.setRecordSessionNative(true, bakeLut = sessionRecordLut != null, forGpuEncoder = videoCodec.isOwnGpu)
        gpuSessionPinned = true
        gpuOut8 = !(stabEnabled && stabLiveRequested) && ZeroCopyPlan.expects8Bit(appContext, videoCodec, force8Bit,
            sessionProfile, width, height, fps, zeroCopyAsked(), encoding.direct)
        try {
            initGpuStages(geometry.crop, geometry.preferMhc)
        } catch (e: IllegalStateException) {
            if (!gpuOut8) throw e
            Log.w(TAG, "8-bit pictures from the GPU unavailable: ${e.message}")
            gpuOut8 = false
            initGpuStages(geometry.crop, geometry.preferMhc)
        }
        val ring = if (stabEnabled && stabLiveRequested && photoRcdRenderer == null)
            StabLiveStage.Ring(width, height, fps, wantsChroma422(), spareMemoryBytes()) else null
        try {
            startEncoder()
            check(loadGpuStages(nv12Take && ring == null)) { "recorder GPU stages failed" }
            allocateBuffers(geometry.export)
        } catch (e: Throwable) {
            ring?.close()
            throw e
        }
        startStabLive(ring)
        // Stabilization refused after all: the develop pass writes the encoder's pictures itself.
        if (nv12Take && stabLive == null) check(loadGpuStages(true)) { "recorder GPU stages failed" }
        startStreams(output, geometry.chars, geometry.size)
    }

    /** Swaps the develop shaders between P010 and NV12; false = the GPU cannot, the old ones are back. */
    private fun loadGpuStages(eightBit: Boolean): Boolean {
        if (gpuOut8 == eightBit) return true
        val (crop, preferMhc) = checkNotNull(gpuStagesFor)
        val t0 = SystemClock.elapsedRealtime()
        return try {
            gpuOut8 = eightBit
            initGpuStages(crop, preferMhc)
            Log.i(TAG, "GPU stages now ${if (eightBit) 8 else 10}-bit in ${SystemClock.elapsedRealtime() - t0} ms")
            true
        } catch (e: Exception) {
            Log.w(TAG, "${if (eightBit) 8 else 10}-bit GPU stages failed: ${e.message}")
            gpuOut8 = !eightBit
            initGpuStages(crop, preferMhc)
            false
        }
    }

    /** Strides of our own buffers for what the develop shaders write now. */
    private fun ownStrides() = if (gpuOut8) EncoderLayout.ownNv12(width, height).strides(width, height)
        else intArrayOf(ourYStrideB, ourUvStrideB, width, height)

    private fun wantsChroma422() = (videoCodec == VideoCodec.APV || videoCodec == VideoCodec.CINEFORM) &&
        useFused && photoRcdRenderer == null

    /** Live stabilization for this take; any refusal records it unstabilized. */
    private fun startStabLive(ring: StabLiveStage.Ring?) {
        stabLive = null
        stabLiveUnavailable = false
        previewView?.setCrop(0.0) // the view outlives takes
        if (!stabEnabled || !stabLiveRequested) { ring?.close(); return }
        val raw = rawSize
        val crop = cropRect
        // Photo RCD is a validation path whose frames never pass our staging.
        if (raw != null && crop != null && photoRcdRenderer == null) {
            val take = StabSidecar.Take(stabHeader(raw, crop), LongArray(0), emptyList(), buildStabExtras(LongArray(0), emptyList()))
            stabLive = StabLiveStage.create(appContext, take, "${videoRoute.openCameraId}/$cameraId/${raw.width}x${raw.height}",
                stabMotion, chroma422, ourYStrideB, ourUvStrideB, spareMemoryBytes(), ring, eightBit = nv12Take)
        } else ring?.close()
        stabLiveUnavailable = stabLive == null
        if (stabLive != null) previewView?.setCrop(StabLive.CROP_MARGIN)
    }

    private fun stabHeader(raw: Size, crop: EncodedVideoLadder.Crop) = StabSidecar.Header(
        fps = fps, encodeW = width, encodeH = height,
        timeOriginNs = timeOriginNs,
        sensorOrientationDeg = stabOrientation, frontFacing = stabFront,
        // A video mode reads only its own rows, so the rolling shutter runs over those alone.
        focalMm = stabFocalMm, sensorWMm = stabSensorWMm * raw.width / (sensorMode?.sensorWidth ?: raw.width),
        sensorHMm = stabSensorHMm * (sensorMode?.rows ?: raw.height) / (sensorMode?.sensorHeight ?: raw.height),
        sensorW = raw.width, sensorH = sensorMode?.rows ?: raw.height,
        cropLeft = crop.left, cropTop = crop.top,
        cropW = crop.width, cropH = crop.height,
        mapperVersion = GyroCameraFrameMapper.MAPPER_VERSION,
        realTiming = encoding.realTiming, fullRange = fullRangeTake, keyFrameS = encoding.keyFrameS
    )

    /** Stage outputs [startTake] threads into the later stages. */
    private class TakeGeometry(
        val chars: CameraCharacteristics,
        val size: Size,
        val crop: EncodedVideoLadder.Crop,
        val export: EncodedVideoLadder.RawSize,
        val preferMhc: Boolean,
    )

    /** Stage 1: zero every per-take counter and buffer field. */
    private fun resetTakeState(output: File?) {
        outputFile = output
        if (output?.exists() == true) output.delete()
        writeFailure = null
        recordingErrorSent.set(false)
        lastStorageCheckMs = 0L
        directOutput?.let {
            check(it.freeBytes() >= RawVideoRecorder.STORAGE_RESERVE_BYTES) { "Recording destination is full" }
        }
        startRealtimeMs = SystemClock.elapsedRealtime()
        resultLag = VideoResultLag(AdpfHint.frameNs(fps))
        warmStart = RecordWarmStart(fps)
        slotWaitMs = 0f; slotWaitMsMax = 0f; slotWaits = 0
        acquired.set(0); graded.set(0); dropped.set(0); resultMiss.set(0)
        diagnosticCaptureTimestamp = 0L; diagnosticImageTimestamp = 0L
        diagnosticRawFrames = 0
        staleResults.set(0); waitFree.set(0); fallbackWaits.set(0)
        inputStarved.set(0); degradedFrames.set(0); frameErrors.set(0)
        shadedCount.set(0)
        shadeKey = 0L; shadeDims = null; shadeGains = null; shadeLogged = false
        true10Bit = false
        writerMode = false; imageWriter = null; writerSurface = null
        gpuWriterMode = false; zeroCopyTake = false; zeroCopyFrames.set(0)
        nv12Take = false; encoderLayout = null
        eightBitMode = false; sdrEgl = null; sdrSurface = null
        sdrProgram = 0; sdrTexture = 0; sdrQuad = null
        sdrEglCurrent = false; sdrConvertFailed = false
        yStrideB = 0; uvStrideB = 0; vStrideB = 0
        yPxStrideB = 0; uvPxStrideB = 0; vPxStrideB = 0
        wyStrideB = 0; wuvStrideB = 0; wvStrideB = 0
        wyPxStrideB = 0; wuvPxStrideB = 0; wvPxStrideB = 0
        ourYStrideB = 0; ourUvStrideB = 0
        p010Size = 0; frameCounter = 0L
        rawImportFallback = EncodedRawImportFallback()
        rawStageOff = false; rawStageTier = 0; rawStageHost = false
        lastQueuedPts = Long.MIN_VALUE; queues = 0
        copyMsAvg = 0f
        copyMsMax = 0f
        encLatencyMsAvg = 0f; muxWriteMsAvg = 0f
        synchronized(queuedPtsLock) { queuedPtsNs.clear() }
        fenceWaitMsAvg = 0f
        fenceWaitMsMax = 0f
        cpuChainMsMax = 0f; overBudget.set(0)
        cycleMsMax = 0f; cycleOverBudget.set(0)
        headDropped.set(0); previewCount.set(0); previewSkipped.set(0)
        previewEnabled = false; previewErrorLogged = false
        gridIndex = -1L
        audioStartFailure = null
        brightnessLens = null; brightnessLogs = 0; frameExposureEv = exposureEv
        maxBacklogDepth = 0
        for (s in slots) {
            s.fd = -1; s.ptsUs = 0L; s.jobDone = CountDownLatch(0)
            s.previewDone = CountDownLatch(0)
        }
        startCopyWorker()
        outBufs.set(0); outBytes.set(0); firstOutNs = 0L
        synchronized(muxTimesLock) { muxTimesHead = 0; muxTimesCount = 0 }
        audioChunks.set(0); audioFrames.set(0); audioDropped.set(0); audioOutBufs.set(0)
        audioRequired = false; hasAudioStream = false; aacBytesOut = 0L
        audioTrack = -1
        videoFormat = null; audioFormat = null
        muxAudioQueue.clear()
        timeOriginNs = Long.MIN_VALUE
        videoTrack = -1; muxerStarted = false
        heatThermalStatus = 0; heatDegraded = false
        sessionProfile = recordingProfile
        sessionRecordLut = recordLut
        sessionLutIntensity = recordLutIntensity
        require(sessionRecordLut == null || sessionProfile == EncodedVideoProfile.SLOG3) {
            "Recorded LUT input must be S-Gamut3.Cine/S-Log3"
        }
        require(sessionLutIntensity.isFinite() && sessionLutIntensity in 0f..1f)
        val metered = autoBrightness != null && sessionProfile != EncodedVideoProfile.SLOG3
        brightness = if (metered) VideoAutoBrightness() else null
        brightnessWorkspace = if (metered) AdaptiveDevelopmentExposure.workspace() else null
        captureResults.clear()
        eosSeen = CountDownLatch(1)
        drainDeadlineMs = Long.MAX_VALUE
    }

    /** Stage 2: characteristics, colour, thermal ladder, crop and export size. */
    private fun resolveGeometry(): TakeGeometry {
        val c = videoRoute.characteristics
        lapisLease?.let { LapisRootSession.bind(c, it.spec) }
        sensorMode?.let { SensorVideoMode.bind(c, it) }
        chars = c
        // Static CCM floor: per-frame COLOR_CORRECTION results usually miss
        // on the record path, and the old identity fallback rendered as a
        // cyan/green overcast. Bake once from the calibration matrices.
        staticCcm = EncodedVideoColor.readForwardPair(c)?.let { pair ->
            EncodedVideoColor.staticCcm(pair.fm1, pair.fm2, pair.illuminant1, pair.illuminant2)
        }
        Log.i(
            TAG, "static CCM: " + (staticCcm?.let {
                "baked @${EncodedVideoColor.STATIC_CCT_KELVIN.toInt()}K " +
                    "[${it.joinToString(", ") { v -> "%.3f".format(v) }}]"
            } ?: "unavailable (no ForwardMatrix pair) -> identity")
        )
        liveCcmRejected = false
        channels = RawPreviewGeometry.channels(
            c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0
        )
        previewRotation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        previewMirrored =
            c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
        shadeHalApplied =
            c.get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED) == true
        Log.i(TAG, "lens shading: " + when {
            !correctShading -> "disabled by flag (raw falloff)"
            shadeHalApplied -> "HAL pre-applied; apply any residual live map"
            else -> "live HAL map (first frame arms it)"
        })
        startStabMotion(c)
        // CameraManager may retain stock stream tables across the root HAL restart.
        // The owned lease supplies exact dimensions; the worker still verifies the live driver.
        val rawSizes = (lapisLease?.spec?.let { Size(it.width, it.height) } ?: sensorMode?.let { Size(it.width, it.height) })?.let(::listOf)
            ?: c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.getOutputSizes(ImageFormat.RAW_SENSOR)
            ?.toList()
            ?.takeIf { it.isNotEmpty() }
            // Hidden-RAW Samsung (M35): the map omits RAW_SENSOR; use the photo trial size.
            ?: SamsungRawCompatibility.trialSize(c)?.let { listOf(it) }
            ?: error("No RAW_SENSOR sizes")
        Log.i(TAG, "sensor RAW sizes: ${rawSizes.sortedByDescending { it.width * it.height }
            .joinToString { "${it.width}x${it.height}" }}")
        heatThermalStatus = try {
            appContext.getSystemService(PowerManager::class.java)?.currentThermalStatus
                ?: PowerManager.THERMAL_STATUS_NONE
        } catch (_: Exception) {
            PowerManager.THERMAL_STATUS_NONE
        }
        var effRung = rung
        var effStep = computeStep
        var effPreferMhc = preferMhc
        if (allowThermalDegrade && heatThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE) {
            val decision = EncodedVideoLadder.heatDegrade(
                rawSizes.map { EncodedVideoLadder.RawSize(it.width, it.height) },
                effRung, effStep, effPreferMhc
            )
            effRung = decision.rung
            effStep = decision.step
            effPreferMhc = decision.preferMhc
            heatDegraded = effRung != rung || effStep != computeStep || effPreferMhc != preferMhc
            Log.w(TAG, "thermal policy: thermal=$heatThermalStatus degraded=$heatDegraded rung=${rung.label}->${effRung.label} " +
                "step=$computeStep->$effStep mhc=$preferMhc->$effPreferMhc")
        }
        // DCG14 exists only at its verified readout; any other RAW size is not that mode.
        val size = lapisLease?.spec?.let { spec ->
            rawSizes.firstOrNull { it.width == spec.width && it.height == spec.height }
                ?: error("DCG14 RAW size ${spec.width}x${spec.height} unavailable")
        } ?: EncodedVideoLadder.resolve(rawSizes, effRung)
        Log.i(TAG, "ladder rung=${effRung.label} selected=${size.width}x${size.height} " +
            "(${"%.2f".format(EncodedVideoLadder.megapixels(size))} MP)")
        require(size.width % 2 == 0 && size.height % 2 == 0) { "Odd sensor size ${size.width}x${size.height}" }
        require(effStep >= 2 && effStep % 2 == 0) { "computeStep must be even and >= 2" }
        rawSize = size
        val crop = EncodedVideoLadder.encodedVideoCrop(size.width, sensorMode?.rows ?: size.height, recordingCrop)
        cropRect = crop
        // Compute region at the encode aspect (16:9 crops or open gate): the blit stretches
        // texture->surface, so correct aspect comes from the region.
        val export = EncodedVideoLadder.exportDims(
            EncodedVideoLadder.RawSize(crop.width, crop.height), effStep
        )
        exportSize = Size(export.width, export.height)
        sessionStep = effStep
        Log.i(TAG, "compute step=$effStep crop=${crop.width}x${crop.height}@(${crop.left},${crop.top}) " +
            "export=${export.width}x${export.height}")
        return TakeGeometry(c, size, crop, export, effPreferMhc)
    }

    /** Stage 3: Vulkan demosaic/grade pipelines and the take monitor. */
    private fun initGpuStages(crop: EncodedVideoLadder.Crop, effPreferMhc: Boolean) {
        gpuStagesFor = crop to effPreferMhc
        // Vulkan pipelines (idempotent; shared device with the viewfinder).
        val spv = appContext.assets.open("shaders/vf/vf_superpixel_linear.spv").use { it.readBytes() }
        val f16spv = appContext.assets.open("shaders/vf/vf_superpixel_f16.spv").use { it.readBytes() }
        val bakeLut = sessionRecordLut != null
        val yuvspv = appContext.assets.open(VfVideoGrade.recordAsset("shaders/vf/vf_gradeyuv.spv", bakeLut, gpuOut8)).use { it.readBytes() }
        val gradespv = appContext.assets.open("shaders/vf/vf_videograde.spv").use { it.readBytes() }
        VfVulkan.setPipelineCachePathNative(
            VulkanPipelineCache.pathFor(appContext.cacheDir, VulkanPipelineCache.HOST_VF))
        check(VfVulkan.initNative(spv) == VfVulkan.OK) { "vulkan init failed" }
        check(VfVulkan.setRecordDepthNative(gpuOut8) == VfVulkan.OK) { "no 16-bit stores" }
        val cube = sessionRecordLut
        check(VfVideoGrade.recordCubeUploadNative(cube?.rgbaHalfBits(), cube?.size ?: 0,
            cube?.gpuParameters(sessionLutIntensity)) == VfVulkan.OK) { "Recorded LUT upload failed" }
        check(VfVulkan.initF16Native(f16spv) == VfVulkan.OK) { "f16 init failed" }
        // Grade init first: twin command buffers + isolated sets live with
        // it and the yuv submit reuses them.
        check(VfVideoGrade.initGradeNative(gradespv) == VfVulkan.OK) { "grade init failed" }
        check(VfVideoGrade.initGradeYuvNative(yuvspv) == VfVulkan.OK) { "grade-yuv init failed" }
        // Fused MHC+grade record stage (after grade: its twins live
        // with grade init). Failure is never fatal: the take falls back
        // to the superpixel path below.
        useFused = false
        fusedDualGreen = false
        fusedCount.set(0)
        publicPhotoRcdFrames.set(0)
        fun tryInitFused(): Boolean {
            return try {
                // fp32 even where f16 math is supported: measured on the
                // Mali test phone (MT6878) the f16 twin is SLOWER, 4K fused
                // 34.9-35.0 ms vs 33.1-34.1 ms (and MHC-only 31.5 vs 26.4).
                // Re-enable per GPU only with a measurement that wins.
                val asset = VfVideoGrade.recordAsset(VfVideoGrade.fusedAsset(f16Math = false), bakeLut, gpuOut8)
                Log.i(TAG, "fused asset $asset")
                val fusedspv = appContext.assets.open(asset).use { it.readBytes() }
                if (VfVideoGrade.initFusedYuvNative(fusedspv) == VfVulkan.OK) {
                    useFused = true
                    // DualGreen rides the same fused path; the native side
                    // keeps MHC green where its pipelines are unavailable.
                    val wantDg = videoDemosaic == VideoDemosaic.DUALGREEN
                    val dg = try { VfVideoGrade.setDualGreenNative(wantDg) } catch (e: LinkageError) { 0 }
                    fusedDualGreen = dg == 1
                    try { VfVideoGrade.setDualGreenGuardNative(dualGreenGuard) } catch (e: LinkageError) { }
                    if (dg == 1 && !dualGreenGuard) Log.i(TAG, "DualGreen false-colour guard off (user setting)")
                    Log.i(TAG, "record demosaic ${if (dg == 1) "DualGreen" else "MHC"} (requested ${videoDemosaic.label})")
                    if (wantDg && dg != 1) Log.w(TAG, "DualGreen requested but unavailable " +
                        "(pipelines not ready or debug.rawlens.dualgreen=0); recording MHC")
                    true
                } else {
                    Log.w(TAG, "fused init failed; superpixel fallback")
                    false
                }
            } catch (e: Exception) {
                Log.w(TAG, "fused unavailable (${e.message}); superpixel fallback")
                false
            }
        }
        if (!effPreferMhc) {
            Log.i(TAG, "superpixel forced (preferMhc=$preferMhc heatDegraded=$heatDegraded)")
        } else if (videoDemosaic == VideoDemosaic.SUPER) {
            // User-chosen binning: the base superpixel + grade-YUV pipelines
            // above are the whole path, nothing more to init.
            Log.i(TAG, "superpixel selected")
        } else {
            tryInitFused()
        }
        if (validatePublicPhotoRcd && effPreferMhc && videoDemosaic == VideoDemosaic.MHC && useFused) {
            photoRcdRenderer = try {
                PhotoRcdRenderer.open(appContext, validatePublicPhotoRcdOptimized,validatePublicPhotoRcdResponseCache,validatePublicPhotoRcdTiled,validatePublicPhotoRcdImages,validatePhotoRcdRecordingCandidate,validatePhotoRcdBakedStages,validatePhotoRcdPackedCells,validatePhotoRcdDirectRaw,validatePhotoRcdRequirementsInput,validatePhotoRcdReconstructionScale,validatePhotoRcdNormalizeOnce,validatePhotoRcdSharedFinal,validatePhotoRcdTileLocal,validatePhotoRcdGpuImage,validatePhotoRcdFrameGlobal)
            } catch (e: Exception) {
                Log.w(TAG, "public photo RCD unavailable; retaining ${if (useFused) "MHC" else "SUPER"} (${e.message})")
                null
            } catch (e: LinkageError) {
                Log.w(TAG, "public photo RCD native unavailable; retaining MHC/SUPER", e)
                null
            }
            if (photoRcdRenderer != null && validatePhotoRcdFrameGlobal) {
                // gradeYuv point-samples the RCD frame at the export size.
                photoRcdRenderer?.setOutputSampling(width, height)
            }
            if (photoRcdRenderer != null) {
                Log.i(TAG, "public photo RCD validation: synchronous FP32 baseline + separate grade/P010; performance unqualified")
            }
        }
        Log.i(
            TAG, "demosaic path=" + when {
                photoRcdRenderer != null -> "public-photo-rcd-validation"
                useFused -> if (fusedDualGreen) "fused-dualgreen" else "fused-mhcyuv"
                else -> "superpixel-fallback"
            }
        )
        // The monitor consumes already baked pixels; never apply the input LUT twice.
        previewView?.configureMonitor(outputProfile)
        // Upload one neutral warp LUT BEFORE the camera streams (creation
        // + upload ≈ 17ms). The record shaders ignore the fetch (direct
        // encode, no look) but the native gate requires the upload; the
        // binding is reserved for upcoming LUT support. Best-effort.
        try {
            val urc = VfVideoGrade.gradeLutUploadNative(VfVideoGrade.bakeLut(VfVideoGrade.DEFAULT_CONTRAST))
            if (urc != VfVulkan.OK) Log.w(TAG, "lut pre-warm failed ($urc)")
        } catch (e: Exception) {
            Log.w(TAG, "lut pre-warm failed (${e.message})")
        }
        // Record-preview stage (take monitor): P010 staging -> small RGBA8.
        // Best-effort like the monitor itself — any failure here only
        // disables the monitor, the encode is unaffected. Preview dims are
        // derived after encode-size negotiation below.
        try {
            val pvspv = appContext.assets.open(VfVideoGrade.recordAsset("shaders/vf/vf_p010preview.spv", false, gpuOut8)).use { it.readBytes() }
            if (VfRecordPreview.initPreviewNative(pvspv) == VfVulkan.OK) {
                previewEnabled = true
            } else {
                Log.w(TAG, "preview init failed; monitor off")
            }
        } catch (e: Exception) {
            Log.w(TAG, "preview unavailable (${e.message}); monitor off")
            previewEnabled = false
        }
    }

    /** Stage 4: negotiate and start the HEVC encoder (10-bit, then 8-bit SDR). */
    private fun startEncoder() {
        // True 4:2:2 only on our Vulkan APV encoder fed by the fused record
        // shader (DualGreen/MHC). HEVC, Android APV and superpixel takes stay
        // P010 4:2:0. Always set: the native switch outlives the take.
        chroma422 = wantsChroma422()
        VfVideoGrade.setChroma422Native(chroma422)
        // Video range until an encoder is found: the encoder tests compare against it.
        fullRangeTake = false
        VfVideoGrade.setFullRangeNative(false)
        if (videoCodec == VideoCodec.APV) {
            startApvEncoder()
            return
        }
        if (videoCodec == VideoCodec.CINEFORM) {
            startCfhdEncoder()
            return
        }
        if (videoCodec == VideoCodec.APV_ANDROID) {
            startAndroidApvEncoder()
            return
        }
        // True-10-bit encoder, two input modes (RAWR parity):
        // DIRECT_P010 writes the codec's own P010 input images, and
        // IMAGE_WRITER feeds P010 through an ImageWriter over the codec
        // Surface for Surface-only encoders (no EGL surface — the
        // recordable configs top out at 8-bit). Per ladder rung, prefer
        // direct; MediaCodec.configure (plus the writer build) is the
        // final gate.
        val gate = cropRect ?: error("geometry not resolved")
        height = EncodedVideoLadder.encodedVideoHeight(width, recordingCrop, gate.width, gate.height)
        bitrate = EncodedVideoProbe.clampedBitrate(bitrate,
            if (customBitrate) maxOf(EncodedVideoProbe.maxBitrateMbps, EncodedVideoProbe.CUSTOM_MAX_MBPS)
            else if (masterBitrate) maxOf(EncodedVideoProbe.maxBitrateMbps, EncodedVideoProbe.MASTER_MAX_MBPS)
            else EncodedVideoProbe.maxBitrateMbps)
        if (customBitrate) Log.i(TAG, "custom bitrate ${bitrate / 1_000_000} Mbps " +
            "(advertised cap ${EncodedVideoProbe.maxBitrateMbps})")
        else if (masterBitrate) Log.i(TAG, "HEVC Master bitrate ${bitrate / 1_000_000} Mbps " +
            "(advertised cap ${EncodedVideoProbe.maxBitrateMbps})")
        val writerAllowed = EncodedVideoProbe.writerPathAvailable()
        val tried = ArrayList<String>()
        var mc: MediaCodec? = null
        var codecName = ""
        var inputMode = EncodedVideoProbe.EncoderInputMode.DIRECT_P010
        var encoderStarted = false
        var failed10 = ""
        val avc = videoCodec == VideoCodec.H264
        val sdrProfile = sessionProfile in listOf(EncodedVideoProfile.BT709, EncodedVideoProfile.ACES)
        val learned8 = !avc && !force8Bit && sdrProfile && Hevc10Quirk.hevc10Broken(appContext)
        val want8 = avc || force8Bit || learned8
        if (learned8) Log.w(TAG, "HEVC 10-bit failed on this device before (${Hevc10Quirk.hevc10BrokenCodec(appContext)}); recording 8-bit")
        if (want8) tried += if (learned8) "HEVC 10-bit known broken" else "user chose ${if (avc) "H.264" else "HEVC"} 8-bit"
        for (candidate in if (want8) emptyList() else EncodedVideoProbe.encodeCandidates(width, height)) {
            val cw = candidate.width
            val ch = candidate.height
            val colors = outputProfile.targetColors()
                .copy(width = cw, height = ch, fps = fps, bitrate = bitrate,
                    colorRange = encoding.colorRange, iFrameIntervalS = encoding.keyFrameS)
            // Advertised picks first; the force pick (any HW encoder covering
            // the rung, regardless of advertised profile) follows because
            // drivers under-report: MTK advertises [Main] yet configures
            // Main10 and emits Main10 output. Configure is the final gate.
            val forceName = EncodedVideoProbe.preferredForce10EncoderAt(cw, ch, fps)
            val directTry = EncodedVideoProbe.preferredP010EncoderAt(cw, ch, fps)
                ?: forceName
            val surfaceTry =
                if (writerAllowed) {
                    EncodedVideoProbe.preferredHwEncoderAt(cw, ch, fps) ?: forceName
                } else null
            val requestGpuWriter = validatePublicPhotoRcd && validatePhotoRcdGpuWriter &&
                writerAllowed && surfaceTry != null && EncodedVideoProbe.gpuWriterStorageLayoutSupported(surfaceTry)
            var attempt: MediaCodec? = null
            // Zero copy first. Any refusal continues below as if it had never been tried.
            if (surfaceTry != null && wantsZeroCopy(surfaceTry)) {
                attempt = startZeroCopyEncoder(surfaceTry, colors)
                if (attempt != null) {
                    codecName = surfaceTry
                    inputMode = EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER
                    encoderStarted = true
                    zeroCopyTake = true
                }
            }
            if (attempt == null && directTry != null && !(requestGpuWriter && writerAllowed) &&
                !worksIn10Bit(directTry, colors, EncodedVideoProbe.EncoderInputMode.DIRECT_P010)) {
                tried += "$directTry direct-P010: failed its test"
                failed10 = directTry
            } else if (attempt == null && directTry != null && !(requestGpuWriter && writerAllowed)) {
                val configured = MediaCodec.createByCodecName(directTry)
                var directOk = false
                try {
                    EncodedVideoProbe.configureRecording(configured, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010)
                    // Some Qualcomm drivers (ASUS AI2202, c2.qti.hevc) accept
                    // the P010 configure but fail start() with NO_MEMORY
                    // ("Converter init failed"): start here so that refusal
                    // also falls through to the Surface/ImageWriter path.
                    configured.start()
                    encoderStarted = true
                    directOk = true
                } catch (e: Exception) {
                    tried += "$directTry@${cw}x$ch direct-P010: ${e.message}"
                    runCatching { configured.release() }
                }
                if (directOk) {
                    attempt = configured
                    codecName = directTry
                } else {
                    // Direct P010 refused: try the Surface/ImageWriter path
                    // on the same rung before dropping to the next rung.
                    attempt = null
                }
            }
            if (attempt == null && surfaceTry != null && !requestGpuWriter &&
                !worksIn10Bit(surfaceTry, colors, EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER)) {
                tried += "$surfaceTry writer: failed its test"
                failed10 = surfaceTry
                continue
            }
            if (attempt == null && surfaceTry != null) {
                val configured = MediaCodec.createByCodecName(surfaceTry)
                var surface: Surface? = null
                try {
                    EncodedVideoProbe.configureRecording(configured, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                    // Lint-visible API-33 guard (ImageWriter.Builder is
                    // API 33+): writerAllowed above already excludes
                    // older releases, so this never fires.
                    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
                        throw IllegalStateException("ImageWriter P010 needs API 33+")
                    }
                    surface = configured.createInputSurface()
                    imageWriter = ImageWriter.Builder(surface)
                        .setImageFormat(ImageFormat.YCBCR_P010)
                        .setMaxImages(EncodedVideoProbe.WRITER_MAX_IMAGES)
                        .setUsage(if (requestGpuWriter)
                            android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER or
                                android.hardware.HardwareBuffer.USAGE_VIDEO_ENCODE or
                                android.hardware.HardwareBuffer.USAGE_CPU_WRITE_OFTEN or
                                android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN
                            else EncodedVideoProbe.WRITER_P010_USAGE)
                        .build()
                    writerSurface = surface
                } catch (e: Exception) {
                    tried += "$surfaceTry@${cw}x$ch writer: ${e.message}"
                    runCatching { imageWriter?.close() }
                    imageWriter = null
                    runCatching { surface?.release() }
                    writerSurface = null
                    runCatching { configured.release() }
                    // A device that cannot expose tightly packed encoder buffers
                    // retains the validated direct-P010 staging/copy path.
                    if (requestGpuWriter && directTry != null) {
                        val direct = MediaCodec.createByCodecName(directTry)
                        try {
                            EncodedVideoProbe.configureRecording(direct, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010)
                            attempt = direct
                            codecName = directTry
                            inputMode = EncodedVideoProbe.EncoderInputMode.DIRECT_P010
                        } catch (fallback: Exception) {
                            tried += "$directTry direct fallback: ${fallback.message}"
                            runCatching { direct.release() }
                            continue
                        }
                    } else continue
                }
                if (imageWriter != null) {
                    attempt = configured
                    codecName = surfaceTry
                    inputMode = EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER
                }
            }
            if (attempt == null) {
                if (directTry == null && surfaceTry == null) {
                    tried += if (!writerAllowed)
                        "${cw}x$ch@${fps}fps: no P010 encoder (ImageWriter needs API 33+)"
                    else
                        "${cw}x$ch@${fps}fps: no HW HEVC encoder"
                }
                continue
            }
            if (cw != width || ch != height) {
                Log.w(TAG, "encode fallback ${width}x$height -> ${cw}x$ch (${tried.joinToString("; ")})")
            }
            width = cw
            height = ch
            mc = attempt
            break
        }
        // 8-bit SDR fallback (BT709 takes only: S-Log3/HLG need 10-bit):
        // Main-profile Surface encoder + P010->RGBA8 convert + EGL
        // present, walked over the same ladder after the 10-bit rungs.
        if (mc == null && sessionProfile in listOf(EncodedVideoProfile.BT709, EncodedVideoProfile.ACES)) {
            for (candidate in EncodedVideoProbe.encodeCandidates(width, height)) {
                val cw = candidate.width
                val ch = candidate.height
                val name = if (avc) EncodedVideoProbe.preferredAvcEncoderAt(cw, ch, fps)
                    else EncodedVideoProbe.preferredMain8EncoderAt(cw, ch, fps)
                if (name == null) {
                    tried += "${cw}x$ch@${fps}fps: no HW ${if (avc) "H.264" else "Main"} encoder"
                    continue
                }
                val colors = outputProfile.targetColors()
                    .copy(
                        mime = if (avc) MediaFormat.MIMETYPE_VIDEO_AVC else EncodedVideoProbe.MIME,
                        width = cw, height = ch, fps = fps, bitrate = bitrate,
                        profile = if (avc) encoding.avcProfile.codecProfile
                            else MediaCodecInfo.CodecProfileLevel.HEVCProfileMain,
                        colorRange = encoding.colorRange, iFrameIntervalS = encoding.keyFrameS
                    )
                // The GPU writes the encoder's own 8-bit pictures. Any refusal goes on below, over EGL.
                val direct = if (wantsZeroCopy(name, eightBit = true)) startZeroCopyEncoder(name, colors, eightBit = true) else null
                if (direct != null) {
                    if (cw != width || ch != height) Log.w(TAG, "encode fallback ${width}x$height -> ${cw}x$ch (${tried.joinToString("; ")})")
                    width = cw
                    height = ch
                    codecName = name
                    inputMode = EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER
                    encoderStarted = true
                    zeroCopyTake = true
                    nv12Take = true
                    mc = direct
                    break
                }
                if (!loadGpuStages(false)) { tried += "$name: no 10-bit GPU stages"; continue }
                val configured = MediaCodec.createByCodecName(name)
                var surface: Surface? = null
                var pusher: EglPusher? = null
                try {
                    // RGB pictures: the encoder makes the YUV itself, and only video range is certain there.
                    EncodedVideoProbe.configureRecording(configured, colors.copy(colorRange = MediaFormat.COLOR_RANGE_LIMITED),
                        MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                    surface = configured.createInputSurface()
                    pusher = EglPusher(surface)
                    if (!pusher.makeCurrent()) error("egl makeCurrent failed")
                    sdrProgram = GlBlit.buildProgram()
                    sdrTexture = GlBlit.genTexture()
                    sdrQuad = GlBlit.encoderQuadBuffer()
                    pusher.unbind()
                    for (s in slots) {
                        s.rgb8 = HardwareBufferRef.createRgba8Any(cw, ch)
                    }
                    val rgb8spv = appContext.assets.open("shaders/vf/vf_p010torgb8.spv")
                        .use { it.readBytes() }
                    check(VfRgb8Convert.initRgb8Native(rgb8spv) == VfVulkan.OK) {
                        "rgb8 convert init failed"
                    }
                    sdrEgl = pusher
                    sdrSurface = surface
                } catch (e: Exception) {
                    tried += "$name@${cw}x$ch sdr: ${e.message}"
                    for (s in slots) {
                        try { s.rgb8?.close() } catch (_: Exception) {}
                        s.rgb8 = null
                    }
                    sdrProgram = 0; sdrTexture = 0; sdrQuad = null
                    runCatching { pusher?.release() }
                    runCatching { surface?.release() }
                    runCatching { configured.release() }
                    continue
                }
                if (cw != width || ch != height) {
                    Log.w(TAG, "encode fallback ${width}x$height -> ${cw}x$ch SDR (${tried.joinToString("; ")})")
                }
                width = cw
                height = ch
                codecName = name
                eightBitMode = true
                mc = configured
                break
            }
        }
        // Every way to hand 10-bit pictures over failed its test: later takes, and Settings, know it at once.
        if (mc != null && !want8 && (eightBitMode || nv12Take) && failed10.isNotEmpty()) {
            Log.w(TAG, "HEVC 10-bit does not work on this phone ($failed10); recording 8-bit")
            Hevc10Quirk.markHevc10Broken(appContext, failed10)
        }
        if (mc == null && want8 && sessionProfile !in listOf(EncodedVideoProfile.BT709, EncodedVideoProfile.ACES)) {
            error("8-bit ${if (avc) "H.264" else "HEVC"} records BT.709 only; " +
                "${sessionProfile.name} needs 10-bit HEVC or APV")
        }
        val encoder = mc ?: error(
            "no ${if (want8) (if (avc) "H.264" else "HEVC Main") else "HEVC Main10"} encoder for ${width}x${height}@${fps}fps " +
                "(tried ${tried.joinToString("; ")})" +
                if (!want8 && EncodedVideoProbe.supportsMain8At(width, height, fps))
                    "; 8-bit SDR encoder present but this take needs 10-bit (${sessionProfile.name})"
                else ""
        )
        writerMode = inputMode == EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER
        gpuWriterMode = zeroCopyTake
        Log.i(TAG, "Video GPU writer=$gpuWriterMode codec=$codecName " +
            "delivery=${if (gpuWriterMode) "gpu-storage" else if (eightBitMode) "egl" else "plane-copy"} " +
            "nativeLayoutAllowed=${EncodedVideoProbe.gpuWriterStorageLayoutSupported(codecName)}")
        codec = encoder
        activeCodecName = codecName
        fullRangeTake = encoding.fullRange && !eightBitMode && photoRcdRenderer == null && !validatePublicPhotoRcd
        VfVideoGrade.setFullRangeNative(fullRangeTake)
        if (encoding.fullRange && !fullRangeTake) Log.w(TAG, "full range is not possible on this path; recording video range")
        val target = outputProfile.targetColors()
            .copy(width = width, height = height, fps = fps, bitrate = bitrate,
                colorRange = if (fullRangeTake) MediaFormat.COLOR_RANGE_FULL else MediaFormat.COLOR_RANGE_LIMITED)
        val inputLabel = when {
            eightBitMode -> EncodedVideoProbe.EncoderInputMode.SDR_EGL
            else -> inputMode
        }
        Log.i(TAG, "output profile=${outputProfile.name} inputProfile=${sessionProfile.name} lutBaked=${sessionRecordLut != null} codec=$codecName input=$inputLabel " +
            "cs=${target.colorStandard} xfer=${target.colorTransfer} range=${target.colorRange} keyFrameS=${encoding.keyFrameS} realTiming=${encoding.realTiming} " +
            "direct=${encoding.direct}" + if (avc) " h264=${encoding.avcProfile}" else "")
        if (!encoderStarted) encoder.start()
        if (validatePublicPhotoRcd && validatePhotoRcdGpuWriter && writerMode &&
            EncodedVideoProbe.gpuWriterStorageLayoutSupported(codecName)) {
            gpuWriterMode = try {
                PhotoRcdWriterProbe.verify(appContext,checkNotNull(imageWriter),width,height)
            } catch (e: Exception) {
                Log.w(TAG,"Independent encoder layout/content probe rejected GPU delivery; retaining plane copy",e)
                false
            }
            Log.i(TAG,"Independent encoder content probe GPU writer=$gpuWriterMode ${width}x$height")
        }
        if (previewEnabled) {
            val dims = VfRecordPreview.previewDims(width, height)
            previewWidth = dims[0]
            previewHeight = dims[1]
            previewBox = VfRecordPreview.previewBox(width, height, previewWidth, previewHeight)
            Log.i(TAG, "preview ${width}x$height -> ${previewWidth}x$previewHeight box=$previewBox")
        }
        EncodedVideoBreadcrumb.mark(appContext, "codec-started")
        true10Bit = !eightBitMode && !nv12Take
    }

    /** One-time test of a way to hand 10-bit pictures over by copying them; see [EncoderTrial]. */
    private fun worksIn10Bit(name: String, colors: EncodedVideoProbe.Target, mode: EncodedVideoProbe.EncoderInputMode) =
        EncoderMemory.proven(appContext, "copy_${name}_${mode.name}") { EncoderTrial.copied10Bit(name, colors, mode) }

    /** debug.rawlens.rec_zerocopy: 1 = use it without the one-time test, 0 = always copy. */
    private fun zeroCopyAsked(): Boolean? =
        zeroCopyOverride ?: when (debugProp("debug.rawlens.rec_zerocopy")) { "1" -> true; "0" -> false; else -> null }

    private fun wantsZeroCopy(name: String, eightBit: Boolean = false): Boolean {
        if (validatePublicPhotoRcd || photoRcdRenderer != null || !EncodedVideoProbe.writerPathAvailable()) return false
        return EncodedVideoProbe.zeroCopyWanted(zeroCopyAsked(), encoding.direct, EncoderMemory.failed(appContext, ZeroCopyPlan.key(name, eightBit)))
    }

    /**
     * HEVC encoder whose own pictures the GPU writes, so no pixel is copied by the processor.
     * Started and checked with a test picture; null (logged, everything released) = use the copy.
     */
    private fun startZeroCopyEncoder(name: String, colors: EncodedVideoProbe.Target, eightBit: Boolean = false): MediaCodec? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return null
        val sizeKey = ZeroCopyPlan.key(name, eightBit) + "_${colors.width}x${colors.height}"
        // A stabilized 8-bit take develops in 10-bit. Once proven, it only looks the layout up
        // instead of loading the 8-bit shaders for one test picture.
        val drawTest = gpuOut8 == eightBit || zeroCopyAsked() != null || !EncoderMemory.worked(appContext, sizeKey)
        if (drawTest && !loadGpuStages(eightBit)) return null
        if (zeroCopyAsked() == null && !EncoderMemory.proven(appContext, sizeKey) {
                EncoderZeroCopyCheck.trial(name, colors, eightBit) }) return null
        var encoder: MediaCodec? = null
        var surface: Surface? = null
        var writer: ImageWriter? = null
        try {
            encoder = MediaCodec.createByCodecName(name)
            EncodedVideoProbe.configureRecording(encoder, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            surface = encoder.createInputSurface()
            writer = EncoderZeroCopyCheck.newWriter(surface, colors.width, colors.height, eightBit)
            encoder.start()
            check(zeroCopyFailAfter != 0) { "test" }
            encoderLayout = if (drawTest) EncoderZeroCopyCheck.verify(writer, colors.width, colors.height, eightBit)
                else EncoderZeroCopyCheck.layoutOf(writer, colors.width, colors.height, eightBit)
            imageWriter = writer
            writerSurface = surface
            return encoder
        } catch (e: Exception) {
            Log.w(TAG, "zero copy refused by $name at ${colors.width}x${colors.height}, copying instead: ${e.message}")
            runCatching { writer?.close() }
            runCatching { encoder?.release() }
            runCatching { surface?.release() }
            return null
        }
    }

    private fun fullRangeSpace(): Int? =
        if (fullRangeTake && Build.VERSION.SDK_INT >= 33) VideoEncodingOptions.fullRangeSpace(outputProfile) else null

    /** Next encoder picture for the GPU; null = this frame goes through the copy. Camera thread. */
    private fun nextEncoderTarget(): EncoderTarget? {
        if (!gpuWriterMode) return null
        return try {
            check(zeroCopyFailAfter < 0 || zeroCopyFrames.get() < zeroCopyFailAfter) { "test" }
            EncoderTarget.next(imageWriter ?: return null, fullRangeSpace())
        } catch (e: Exception) {
            stopZeroCopy("no encoder picture: ${e.message}")
            null
        }
    }

    /** Where a stabilized frame goes: the encoder's picture ([taken]), or our own buffer for the copy. */
    private fun warpTarget(s: Slot, taken: (EncoderTarget) -> Unit): Pair<android.hardware.HardwareBuffer, IntArray?> {
        val t = nextEncoderTarget() ?: return s.p010!!.buffer to
            if (nv12Take) EncoderLayout.ownNv12(width, height).strides(width, height) else null
        taken(t)
        return t.buffer to encoderLayout?.strides(width, height)
    }

    /** The rest of the take is copied into the same encoder by the workers. */
    private fun stopZeroCopy(why: String) {
        gpuWriterMode = false
        Log.w(TAG, "zero copy stopped after ${zeroCopyFrames.get()} frames, copying from here: $why")
    }

    /**
     * APV take on the platform encoder (Android 16+). Hardware first, as
     * rawr's 17U fork: c2.qti.apv.encoder (Snapdragon 8 Elite Gen 5), then any
     * other hardware APV encoder; never the software c2.android.apv.encoder. Bitrate follows
     * apvQuality.bpp (bits/pixel/frame, not the HEVC ladder: APV wants
     * ~1 Gb/s at 4K30); VBR, intra-only. Input: direct P010 plane copy, else
     * ImageWriter P010 over the codec Surface (Qualcomm encoders are often
     * Surface-only). Fails loudly, never switches to HEVC.
     */
    private fun startAndroidApvEncoder() {
        if (Build.VERSION.SDK_INT < 36) error("Android APV encoder needs Android 16")
        val mime = MediaFormat.MIMETYPE_VIDEO_APV
        val gate = cropRect ?: error("geometry not resolved")
        height = EncodedVideoLadder.encodedVideoHeight(width, recordingCrop, gate.width, gate.height)
        val p010 = MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010
        val surfaceFmt = MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
        val infos = ApvEncoderPool.encoders()
        if (infos.isEmpty()) error("no APV encoder on this device (Android 16+ platform encoder missing)")
        val wanted = apvQuality.platformBitrate(width, height, fps)
        val tried = ArrayList<String>()
        for (info in infos) {
            val hw = info.isHardwareAccelerated && !info.isSoftwareOnly
            val caps = info.getCapabilitiesForType(mime)
            if (caps.videoCapabilities?.areSizeAndRateSupported(width, height, fps.toDouble()) == false) {
                tried += "${info.name}: ${width}x$height@$fps unsupported"; continue
            }
            val br = caps.videoCapabilities?.bitrateRange?.clamp(wanted) ?: wanted
            val colors = outputProfile.targetColors().copy(
                mime = mime, width = width, height = height, fps = fps, bitrate = br,
                profile = MediaCodecInfo.CodecProfileLevel.APVProfile422_10,
                bitrateMode = MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR,
                iFrameIntervalS = 0f)
            var mc: MediaCodec? = null
            var mode = EncodedVideoProbe.EncoderInputMode.DIRECT_P010
            if (p010 in caps.colorFormats) {
                val c = ApvEncoderPool.take(info.name)
                try {
                    EncodedVideoProbe.configureRecording(c, colors, p010)
                    c.start()
                    mc = c
                } catch (e: Exception) {
                    tried += "${info.name} direct-P010: ${e.message}"
                    runCatching { c.release() }
                }
            } else tried += "${info.name}: no P010 buffer input"
            if (mc == null && EncodedVideoProbe.writerPathAvailable() && surfaceFmt in caps.colorFormats) {
                val c = MediaCodec.createByCodecName(info.name)
                var surface: Surface? = null
                try {
                    EncodedVideoProbe.configureRecording(c, colors, surfaceFmt)
                    surface = c.createInputSurface()
                    imageWriter = ImageWriter.Builder(surface)
                        .setImageFormat(ImageFormat.YCBCR_P010)
                        .setMaxImages(EncodedVideoProbe.WRITER_MAX_IMAGES)
                        .setUsage(EncodedVideoProbe.WRITER_P010_USAGE)
                        .build()
                    writerSurface = surface
                    c.start()
                    mc = c
                    mode = EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER
                } catch (e: Exception) {
                    tried += "${info.name} writer: ${e.message}"
                    runCatching { imageWriter?.close() }
                    imageWriter = null
                    runCatching { surface?.release() }
                    writerSurface = null
                    runCatching { c.release() }
                }
            }
            if (mc == null) continue
            writerMode = mode == EncodedVideoProbe.EncoderInputMode.IMAGE_WRITER
            gpuWriterMode = false
            eightBitMode = false
            codec = mc
            activeCodecName = info.name
            if (!hw) Log.w(TAG, "Android APV on SOFTWARE encoder ${info.name}: expect drops above 1080p " +
                "(no hardware APV encoder; tried ${tried.joinToString("; ")})")
            Log.i(TAG, "Android APV encoder ${info.name} hw=$hw input=$mode " +
                "${width}x$height@$fps ${br / 1_000_000} Mbps (${apvQuality.label} ${apvQuality.bpp} bpp)")
            if (previewEnabled) {
                val dims = VfRecordPreview.previewDims(width, height)
                previewWidth = dims[0]
                previewHeight = dims[1]
                previewBox = VfRecordPreview.previewBox(width, height, previewWidth, previewHeight)
            }
            EncodedVideoBreadcrumb.mark(appContext, "codec-started")
            true10Bit = true
            return
        }
        error("Android APV encoder unavailable for ${width}x$height@$fps (${tried.joinToString("; ")})")
    }

    /**
     * APV take: our Vulkan encoder at the requested size (no ladder: no
     * MediaCodec limits apply). Fails the take loudly if Vulkan compute or
     * the size is unsupported, never a silent switch to HEVC.
     */
    private fun startApvEncoder() {
        val gate = cropRect ?: error("geometry not resolved")
        height = EncodedVideoLadder.encodedVideoHeight(width, recordingCrop, gate.width, gate.height)
        val enc = try {
            ApvVideoEncoder.open(appContext, width, height, chroma422)
        } catch (e: Throwable) {
            throw IllegalStateException("APV encoder unavailable for ${width}x$height: ${e.message}", e)
        }
        apvEncoder = enc
        // two copy workers encode at once: each may take two frame intervals
        apvRate = ApvRateControl(apvQuality.qp, ApvRateControl.budget(apvQuality.bpp, width, height), frameMs = 2000f / fps)
        apvPool.clear(); apvSamples.clear()
        repeat(APV_POOL_BUFFERS) { apvPool.add(enc.newOutputBuffer()) }
        videoFormat = enc.mediaFormat(fps)
        eightBitMode = false
        writerMode = false
        gpuWriterMode = false
        Log.i(TAG, "APV encoder ${width}x$height ${if (chroma422) "4:2:2" else "4:2:0->4:2:2"} qp>=${apvQuality.qp} " +
            "cap ${apvRate?.budgetBytes?.div(1024)} KiB/frame (${apvQuality.label}) " +
            "output profile=${outputProfile.name} inputProfile=${sessionProfile.name}")
        if (previewEnabled) {
            val dims = VfRecordPreview.previewDims(width, height)
            previewWidth = dims[0]
            previewHeight = dims[1]
            previewBox = VfRecordPreview.previewBox(width, height, previewWidth, previewHeight)
        }
        EncodedVideoBreadcrumb.mark(appContext, "codec-started")
        true10Bit = true
    }

    /**
     * CineForm take: our Vulkan encoder at the requested size, height rounded
     * down to a multiple of 8 (CFHD's 3-level wavelet). Fails the take loudly
     * if Vulkan compute, the GPU self-test or the size is unsupported.
     */
    private fun startCfhdEncoder() {
        val gate = cropRect ?: error("geometry not resolved")
        height = EncodedVideoLadder.encodedVideoHeight(width, recordingCrop, gate.width, gate.height) / 8 * 8
        val enc = try {
            CfhdVideoEncoder.open(appContext, width, height, chroma422)
        } catch (e: Throwable) {
            throw IllegalStateException("CineForm encoder unavailable for ${width}x$height: ${e.message}", e)
        }
        cfhdEncoder = enc
        apvPool.clear(); apvSamples.clear()
        repeat(APV_POOL_BUFFERS) { apvPool.add(enc.newOutputBuffer()) }
        videoFormat = enc.mediaFormat(fps, outputProfile)
        eightBitMode = false
        writerMode = false
        gpuWriterMode = false
        Log.i(TAG, "CineForm encoder ${width}x$height ${if (chroma422) "4:2:2" else "4:2:0->4:2:2"} " +
            "${cfhdQuality.label} output profile=${outputProfile.name} inputProfile=${sessionProfile.name}")
        if (previewEnabled) {
            val dims = VfRecordPreview.previewDims(width, height)
            previewWidth = dims[0]
            previewHeight = dims[1]
            previewBox = VfRecordPreview.previewBox(width, height, previewWidth, previewHeight)
        }
        EncodedVideoBreadcrumb.mark(appContext, "codec-started")
        true10Bit = true
    }

    /** Stage 5: P010 staging, demosaic working and monitor buffers. */
    private fun allocateBuffers(export: EncodedVideoLadder.RawSize) {
        // App-owned P010 staging (GPU-written, CPU-readable): 3 ping-pong
        // byte buffers at encode res. The app defines tight plane offsets;
        // gralloc's native P010 images can have padded luma slice heights.
        for (s in slots) {
            // P210 (APV 4:2:2): the UV stride handed to the GPU is a ROW PAIR
            // (width*4 B), so every 4:2:0 reader (validator, monitor preview,
            // diagnostics) sees the even chroma rows as a normal P010 frame;
            // only the fused shader writes and the APV encoder reads the odd rows.
            val p010 = (if (chroma422) VfEglImport.createLinearP210(width, height)
                else VfEglImport.createLinearP010(width, height))
                ?: error("P010 staging allocate failed")
            val info = intArrayOf(width * 2, if (chroma422) width * 4 else width * 2)
            if (ourYStrideB == 0) {
                ourYStrideB = info[0]
                ourUvStrideB = info[1]
                Log.i(TAG, "ours P010 yStride=$ourYStrideB uvStride=$ourUvStrideB")
            } else {
                check(info[0] == ourYStrideB && info[1] == ourUvStrideB) {
                    "P010 staging stride drift"
                }
            }
            s.p010 = HardwareBufferRef(p010)
        }

        // Ping-pong demosaic working buffers. Fused needs none (CFA
        // straight to P010 staging); the superpixel fallback allocates
        // quarter-res quad exports here. Slots own their conversion buffers;
        // pair instead (allocated with its init above).
        val expW = export.width
        val expH = export.height
        if (!useFused) {
            for (s in slots) {
                s.export = HardwareBufferRef.create(expW, expH)
            }
        }

        // Monitor preview buffers (RGBA8, quarter res per axis). Best
        // effort: allocation failure only disables the monitor.
        if (previewEnabled) {
            try {
                var directStorage = true
                for (s in slots) {
                    s.preview = if (directStorage) {
                        try {
                            HardwareBufferRef.createRgba8(previewWidth, previewHeight)
                        } catch (_: IllegalArgumentException) {
                            directStorage = false
                            Log.i(TAG, "preview using GPU copy to display buffers")
                            HardwareBufferRef.createRgba8(previewWidth, previewHeight, directStorage = false)
                        }
                    } else {
                        HardwareBufferRef.createRgba8(previewWidth, previewHeight, directStorage = false)
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "preview buffers unavailable (${e.message}); monitor off")
                for (s in slots) {
                    try {
                        s.preview?.close()
                    } catch (_: Exception) {
                    }
                    s.preview = null
                }
                previewEnabled = false
            }
        }
    }

    /** Stage 6: muxer, drain thread, audio, then the camera session. */
    private fun startStreams(output: File?, c: CameraCharacteristics, size: Size) {
        muxer = if (cfhdEncoder != null) {
            // CineForm: QuickTime (MP4 muxers do not carry CFHD)
            directOutput?.let { MovTakeMuxer(it.fileDescriptor) } ?: MovTakeMuxer(requireNotNull(output).absolutePath)
        } else Media3TakeMuxer(
            directOutput?.let { MediaMuxerCompat(it.fileDescriptor, MediaMuxerCompat.OUTPUT_FORMAT_MP4) }
                ?: MediaMuxerCompat(requireNotNull(output).absolutePath, MediaMuxerCompat.OUTPUT_FORMAT_MP4))
        captureGps?.let { requireNotNull(muxer).setLocation(it.latitude.toFloat(), it.longitude.toFloat()) }
        joinAudioStart()
        audioStartFailure?.let { throw it }
        draining.set(true)
        drainThread = Thread(::drainLoop, "EncodedVideoDrain").apply { start() }

        val thread = HandlerThread("EncodedVideoCam", android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
        camThread = thread
        val handler = Handler(thread.looper)
        camHandler = handler
        // Above 30 fps the result lag spans more frames (measured ~115-130 ms at 60 on MT6878); four extra buffers
        // (~75 MB at 9.4 MP) let the measured hold grow without starving GPU work.
        // At 30 and below they cover short stalls (notification banner), when memory allows.
        // debug.rawlens.rec_pressure=0: fixed 8 buffers and an unthrottled monitor, for A/B takes.
        pressureEnabled = debugProp("debug.rawlens.rec_pressure") != "0"
        val wantedImages = if (!pressureEnabled && fps <= 30) RecordPressure.READER_BASE else RecordPressure.readerImages(fps, 2L * size.width * size.height, spareMemoryBytes(), isLowRam())
        readerImages = if (fps > 30) wantedImages else RecordPressure.READER_BASE
        pressure.reset()
        overlayTick = 0
        monitorEveryOther = fps > 30 && !monitorAllFramesProp()
        monitorTick = 0L
        monitorThrottled.set(0)
        if (monitorEveryOther) Log.i(TAG, "monitor every other frame at ${fps} fps")
        val live = liveSession?.takeIf { lapisLease == null && sensorMode == null && fps <= 30 && it.fits(videoRoute, size.width, size.height, readerImages) }
        if (live == null) liveSession?.close()
        liveSession = null
        usesLiveSession = live != null
        // A running session is never reopened just for depth: that would cost the fast start.
        readerImages = if (live != null) minOf(wantedImages, live.readerImages) else wantedImages
        Log.i(TAG, "reader images=$readerImages queue=${RecordPressure.queueDepth(readerImages)}")
        Log.i(TAG, if (live != null) "recording from the running viewfinder session" else "opening a recording session")
        if (live != null) { device = live.device; session = live.session }
        // Asked now: the recording GPU is known by here.
        val gpuCopy = RawGpuCopy.wanted(VfVulkan.gpuNameNative(), debugProp("debug.rawlens.rec_rawgpu"))
        rawGpuCopyOff = !gpuCopy; rawGpuCopyChecks = RawGpuCopy.CHECKS
        val r = live?.reader
            ?: RawReaderUsage.videoReader(appContext, cameraManager, videoRoute.openCameraId, size.width, size.height, readerImages, sensorMode?.direct == true,
                gpuData = gpuCopy)
        reader = r
        sensorRun = sensorMode?.let { SensorVideoRun(it, c, { refreshVideoRequest() }, ::failRecording) }
        sensorPreview = sensorRun?.companion ?: LapisVideoPreview.create(lapisLease?.spec,handler)
        accepting = true
        r.setOnImageAvailableListener({ rd -> onFrame(rd) }, handler)
        try {
            if (live == null) {
                device = openCamera(handler)
                session = createSession(handler)
            }
            tapFocus.reset()
            val startDevice = device!!
            fun recordRequest() = startDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                addTarget(sensorRun?.cameraSurface(r) ?: r.surface)
                sensorPreview?.surface?.let { addTarget(it) }
                // Sensor exposure/WB/focus tiles + lock-on-record switches;
                // shading map is applied inside the helper.
                applyVideoManualToRequest(this, c)
            }
            val req = recordRequest().build()
            EncodedVideoBreadcrumb.mark(appContext, "session-repeating")
            val afTrace = AfTrace(TAG, "Encoded Video")
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult,
                ) {
                    afTrace.onResult(result)
                    val frameResult = videoRoute.frameResult(result)
                    val ts = frameResult.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
                    LapisRootSession.realIso(chars, frameResult.get(CaptureResult.SENSOR_SENSITIVITY))?.let { liveIso = it }
                    frameResult.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { liveShutterNanos = it }
                    photoRcdTrace?.record(1, ts, result.frameNumber, result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0)
                    if (diagnoseFrameStages) {
                        val gap = ts - diagnosticCaptureTimestamp
                        if (diagnosticCaptureTimestamp != 0L && gap > 1_500_000_000L / fps)
                            Log.i(TAG, "Video capture gapUs=${gap / 1000} frame=${result.frameNumber} " +
                                "durationNs=${result.get(CaptureResult.SENSOR_FRAME_DURATION)} " +
                                "exposureNs=${result.get(CaptureResult.SENSOR_EXPOSURE_TIME)}")
                        diagnosticCaptureTimestamp = ts
                    }
                    if (stabTableArmed) recordStabFrameMeta(ts, frameResult)
                    resultLag.onResult(ts, SystemClock.elapsedRealtimeNanos())
                    captureResults.offer(ts, frameResult)
                    sensorRun?.onResult(frameResult)
                    drainPendingResults()
                }
            }
            repeatingCallback = callback
            session!!.setRepeatingRequest(req, callback, handler)
            sendTapTriggers(session!!, req, tapped = false, handler, ::recordRequest)
            sensorRun?.let { run -> handler.postDelayed({ run.checkAlive() }, SensorVideoRun.ALIVE_MS) }
        } catch (e: Exception) {
            teardown()
            throw e
        }
        // Take is rolling: arm the monitor (size first, then attach, so
        // no offer can present before the viewport math is valid).
        previewView?.let { view ->
            try {
                view.setPreviewSize(previewWidth, previewHeight)
                view.setPreviewAttached(true)
            } catch (e: Exception) {
                Log.w(TAG, "preview attach failed (${e.message}); monitor off")
            }
        }
    }

    /** Live feed for the video HUD + watchdog (mirrors RawVideoRecorder.VideoStats, lite). */
    data class VideoStats(
        val recording: Boolean,
        val elapsedMs: Long,
        val framesAcquired: Int,
        val framesGraded: Int,
        val framesDropped: Int,
        val fileBytes: Long,
        val waitFreeFrames: Int,
        val fallbackWaits: Int,
        val cpuChainMsAvg: Float,
        val previewFrames: Int,
        /** Output profile name for this take (BT709/SLOG3/HLG). */
        val profile: String,
        /** Session demosaic path label (MHC/SUPER). */
        val demosaic: String,
        /** Encoded output rate (trailing 3 s of muxed samples; 0 until 2+ in window). */
        val outputFps: Float,
        /** IO busy %: P010 copy + muxer write vs the frame budget. */
        val ioBusyPct: Int,
        /** Encoder busy %: queue-to-drain latency vs the frame budget. */
        val encBusyPct: Int,
        /** System RAM used % (whole device, not just the app). */
        val memPct: Int,
    )

    fun snapshot(): VideoStats {
        val elapsed = if (startRealtimeMs == 0L) 0L
        else SystemClock.elapsedRealtime() - startRealtimeMs
        val intervalMs = if (fps > 0) 1000f / fps else 0f
        fun busyPct(ms: Float): Int =
            if (intervalMs > 0f) (ms / intervalMs * 100f).toInt().coerceIn(0, 999) else 0
        val memPct = try {
            val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
            val info = android.app.ActivityManager.MemoryInfo()
            am.getMemoryInfo(info)
            if (info.totalMem > 0) ((info.totalMem - info.availMem) * 100 / info.totalMem).toInt() else 0
        } catch (_: Exception) {
            0
        }
        return VideoStats(
            recording = device != null,
            elapsedMs = elapsed,
            framesAcquired = acquired.get(),
            framesGraded = graded.get(),
            framesDropped = dropped.get(),
            fileBytes = try { recordingBytes() } catch (_: Exception) { 0L },
            waitFreeFrames = waitFree.get(),
            fallbackWaits = fallbackWaits.get(),
            cpuChainMsAvg = cpuChainMsAvg,
            previewFrames = previewCount.get(),
            profile = outputProfile.name,
            demosaic = when {
                photoRcdRenderer != null -> "PHOTO_RCD_VALIDATION"
                useFused -> if (fusedDualGreen) "DUALGREEN" else "MHC"
                else -> "SUPER"
            },
            outputFps = run {
                val times = muxTimesSnapshot()
                windowedMuxedFps(times, times.size, android.os.SystemClock.elapsedRealtimeNanos(), MUX_FPS_WINDOW_NS)
            },
            ioBusyPct = busyPct(copyMsAvg + muxWriteMsAvg),
            encBusyPct = busyPct(encLatencyMsAvg),
            memPct = memPct.coerceIn(0, 100),
        )
    }

    /** Latest mic peak 0..1 for HUD meters (0 when silent); safe any thread. */
    fun audioLevel(): Float = pcm?.lastPeak ?: 0f

    /** Latest stereo peaks [L, R] in dBFS, or null without audio. */
    fun audioLevelsDbfs(): FloatArray? = pcm?.let { floatArrayOf(it.lastPeakDbfsL, it.lastPeakDbfsR) }

    fun exposureCompensationStep(): Float? =
        (chars ?: videoRoute.characteristics)
            .get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat()

    /**
     * Photo-tile range for the live slider while rolling. Shutter caps at
     * the 1/[fps] frame budget (the stills controller is stopped).
     */
    fun videoControlRange(control: ManualControl): ManualControlRange? {
        val c = try {
            chars ?: videoRoute.characteristics
        } catch (_: Exception) {
            return null
        }
        val frameFps = fps.takeIf { it > 0 } ?: 30
        return VideoManualControls.controlRange(
            control, c, frameFps, videoManual, videoLocks,
            videoMeteredIso, videoMeteredShutterNanos, videoMeteredFocus,
        )
    }

    /** Live mid-take tweak from the photo-tile slider; rebuilds the request. */
    fun setVideoManualControl(control: ManualControl, value: Long?) {
        when (control) {
            ManualControl.ISO -> videoManual = videoManual.copy(iso = value?.toInt())
            ManualControl.SHUTTER -> videoManual = videoManual.copy(shutterNanos = value)
            ManualControl.WHITE_BALANCE -> videoManual = videoManual.copy(wbKelvin = value?.toInt(), wbPreset = 1)
            ManualControl.FOCUS_DISTANCE -> videoManual = videoManual.copy(
                focusDiopters = value?.let { it.toFloat() / 1_000f },
            )
            ManualControl.EXPOSURE_COMPENSATION -> videoManual = videoManual.copy(
                evIndex = value?.toInt(),
            )
        }
        refreshVideoRequest()
    }

    fun setVideoWhiteBalance(kelvin: Int?, preset: Int) {
        videoManual = videoManual.copy(wbKelvin = kelvin, wbPreset = preset)
        refreshVideoRequest()
    }

    /** Video light: rides the repeating request so it holds through the take. */
    fun setTorch(on: Boolean) {
        videoManual = videoManual.copy(torch = on)
        refreshVideoRequest()
    }

    private fun refreshVideoRequest(tapped: Boolean = false) {
        val handler = camHandler ?: return
        val dev = device ?: return
        val sess = session ?: return
        val surf = try {
            reader?.let { sensorRun?.cameraSurface(it) ?: it.surface }
        } catch (_: Exception) {
            null
        } ?: return
        val c = try {
            chars ?: videoRoute.characteristics
        } catch (_: Exception) {
            return
        }
        handler.post {
            try {
                fun recordRequest() = dev.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                    addTarget(surf)
                    sensorPreview?.surface?.let { addTarget(it) }
                    applyVideoManualToRequest(this, c)
                }
                val req = recordRequest().build()
                sess.setRepeatingRequest(req, repeatingCallback, handler)
                sendTapTriggers(sess, req, tapped, handler, ::recordRequest)
            } catch (e: Exception) {
                Log.w(TAG, "video manual refresh failed: ${e.message}")
            }
        }
    }

    internal fun applyVideoManualToRequest(
        builder: CaptureRequest.Builder,
        c: CameraCharacteristics,
    ) {
        applyStabMetadataToRequest(builder, c)
        val frameFps = fps.takeIf { it > 0 } ?: 30
        // Fail fast when the sensor offers no AE range covering the take
        // rate (fixed (fps,fps) is illegal there and breaks the session).
        val availableRanges =
            c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                ?.map { it.lower to it.upper } ?: emptyList()
        val picked = if(lapisLease?.spec?.video==true || sensorMode != null) frameFps to frameFps else EncodedVideoProbe.fixedFpsRange(frameFps, availableRanges)
            ?: error(
                "no AE fps range covers ${frameFps}fps " +
                    "(available ${availableRanges.joinToString { "${it.first}-${it.second}" }})"
            )
        // Exact (fps, fps) advertised: the frame duration is the requested
        // period. The static stream minimum is a worst-case guarantee across
        // modes (50 ms for full-res RAW on MT6878, which still advertises and
        // delivers [30,30]); honoring it would cap manual/locked takes at
        // 20 fps. Mirrors the RAW recorder.
        val exactAdvertised = availableRanges.any { it.first == frameFps && it.second == frameFps }
        VideoManualControls.applyToRequest(
            builder, c, frameFps, picked, videoManual, videoLocks,
            videoMeteredIso, videoMeteredShutterNanos, videoMeteredFocus,
            streamMinFrameDurationNanos = if(lapisLease?.spec?.video==true || exactAdvertised) 1_000_000_000L/frameFps else runCatching { c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputMinFrameDuration(android.graphics.ImageFormat.RAW_SENSOR, requireNotNull(rawSize)) }.getOrNull() ?: 0L,
        )
        // Lens-shading map (LOG needs it; mirrors the stills path).
        try {
            val shadingModes = c.get(
                CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES,
            ) ?: intArrayOf()
            if (shadingModes.contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON)) {
                builder.set(
                    CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                    CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON,
                )
            }
        } catch (_: IllegalArgumentException) {
            Log.w(TAG, "lens-shading map request rejected; take runs unshaded")
        }
        tapFocus.applyRegions(builder, videoRoute, openedCharacteristics)
        // Last: DCG14 owns AE/fps/HDR keys and overrides manual exposure.
        lapisLease?.spec?.applyRequest(builder,fps)
        sensorRun?.applyRequest(builder)
    }

    /** Tap-to-focus while rolling; see [VideoTapFocus]. */
    private val tapFocus = VideoTapFocus(TAG)

    /** The opened (logical on composite routes) device: region coordinates for the request. */
    private val openedCharacteristics: CameraCharacteristics? by lazy {
        runCatching { cameraManager.getCameraCharacteristics(videoRoute.openCameraId) }.getOrNull()
    }

    /**
     * Tap in the recording preview box (0..1 each axis): AF (and AE, unless exposure is locked
     * or manual) follow that point for the rest of the take. Camera thread work is posted.
     */
    fun focusAt(viewX: Float, viewY: Float) {
        val c = try { chars ?: videoRoute.characteristics } catch (_: Exception) { return }
        val raw = rawSize
        val gate = cropRect?.takeIf { raw != null && raw.width > 0 && raw.height > 0 }?.let {
            val top = it.top + (sensorMode?.sensorTop ?: 0)
            val left = it.left + (sensorMode?.sensorLeft ?: 0)
            val fullW = (sensorMode?.sensorWidth ?: raw!!.width).toFloat()
            val fullH = (sensorMode?.sensorHeight ?: raw!!.height).toFloat()
            floatArrayOf(left / fullW, top / fullH, (left + it.width) / fullW, (top + it.height) / fullH)
        }
        tapFocus.setTap(viewX, viewY, c, gate)
        refreshVideoRequest(tapped = true)
    }

    /** Back to full-frame AF/AE for the rest of the take. */
    fun clearFocusPoint() {
        if (tapFocus.point == null) return
        tapFocus.clear()
        refreshVideoRequest(tapped = true)
    }

    private fun sendTapTriggers(sess: CameraCaptureSession, req: CaptureRequest, tapped: Boolean,
                                handler: Handler, oneShot: () -> CaptureRequest.Builder) {
        val triggers = tapFocus.triggersFor(req.get(CaptureRequest.CONTROL_AF_MODE), tapped)
        try {
            tapFocus.send(sess, triggers, videoRoute, openedCharacteristics, repeatingCallback, handler, oneShot)
        } catch (e: Exception) {
            Log.w(TAG, "video AF trigger failed: ${e.message}")
        }
    }

    private fun startAudio() {
        audioRequired = false
        hasAudioStream = false
        if (!audioEnabled) return
        audioStartUs = Long.MIN_VALUE
        audioCapturedFrames = 0L
        if (uncompressedAudio) {
            val rate = AudioPcmRecorder.SAMPLE_RATE
            // Publish the format before capture can race the drain thread.
            audioFormat = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_RAW, rate, 2).apply {
                setInteger(MediaFormat.KEY_PCM_ENCODING, android.media.AudioFormat.ENCODING_PCM_16BIT)
            }
            aac = null
            audioRequired = true
            val rec = AudioPcmRecorder()
            if (!rec.start(::onPcmChunk)) { audioRequired = false; audioFormat = null; return }
            pcm = rec
            hasAudioStream = true
            Log.i(TAG, "audio uncompressed PCM16 ${rate}Hz 2ch")
            return
        }
        // AAC-LC in MP4 is what Instagram and other social uploaders accept.
        // Raw PCM in MP4 plays in some players but breaks their audio on upload.
        // No AAC encoder means a silent-but-valid take, never PCM.
        val rate = AudioPcmRecorder.SAMPLE_RATE
        val format = AacAudioEncoder.trackFormat(rate, 2)
        val encoder = AacAudioEncoder(rate, 2)
        if (format == null || !encoder.start({ }, ::onAacPacket)) {
            Log.w(TAG, "AAC audio unavailable; take records without audio")
            return
        }
        // Publish the track format and the encoder before capture can race the drain thread.
        audioFormat = format
        aac = encoder
        audioRequired = true
        val rec = AudioPcmRecorder()
        if (!rec.start(::onPcmChunk)) {
            audioRequired = false
            audioFormat = null
            aac = null
            encoder.stop()
            return
        }
        pcm = rec
        hasAudioStream = true
        Log.i(TAG, "audio AAC-LC ${rate}Hz 2ch from PCM16 capture")
    }

    /** AAC encoder thread -> drain queue. Codec config is already in the track format. */
    private fun onAacPacket(packet: AacAudioEncoder.Encoded) {
        if (packet.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) return
        aacBytesOut += packet.data.remaining()
        if (!muxAudioQueue.offer(AudioSample(packet.data, packet.ptsUs))) {
            audioDropped.incrementAndGet()
        }
    }

    private fun onPcmChunk(chunk: AudioPcmRecorder.Chunk) {
        // Recording-relative like video; pre-roll without video is dropped
        // so both timelines start together.
        val origin = timeOriginNs
        if (origin == Long.MIN_VALUE) {
            audioDropped.incrementAndGet()
            return
        }
        val relUs = (chunk.timestampNs - origin) / 1000L
        if (relUs < 0) {
            audioDropped.incrementAndGet()
            return
        }
        if (audioStartUs == Long.MIN_VALUE) audioStartUs = relUs
        val ptsUs = audioStartUs + audioCapturedFrames * 1_000_000L / AudioPcmRecorder.SAMPLE_RATE
        audioCapturedFrames += chunk.frames
        val encoder = aac
        val queued = if (uncompressedAudio) {
            // Interleaved little-endian PCM16, no codec headers: one sample per chunk.
            muxAudioQueue.offer(AudioSample(chunk.data, ptsUs))
        } else encoder != null && encoder.queue(AacAudioEncoder.Input(chunk.data, ptsUs))
        if (queued) {
            audioChunks.incrementAndGet()
            audioFrames.addAndGet(chunk.frames.toLong())
        } else {
            audioDropped.incrementAndGet()
        }
    }

    private var audioStarter: Thread? = null
    @Volatile private var audioStartFailure: Exception? = null

    private fun joinAudioStart() {
        try { audioStarter?.join() } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        audioStarter = null
    }

    private fun stopAudio() {
        joinAudioStart()
        try { pcm?.stop() } catch (_: Exception) {}
        pcm = null
        // Joins the AAC thread, which flushes its tail into muxAudioQueue, so the
        // last packets are queued before the video EOS is written.
        try { aac?.stop() } catch (_: Exception) {}
        aac = null
    }

    /**
     * Stab gyro capture start (fail-soft: any failure leaves motion off
     * and the take records a plain OG MP4). Stashes the sidecar
     * calibration alongside. Mirrors [RawVideoRecorder]'s motion setup.
     */
    private fun startStabMotion(c: CameraCharacteristics) {
        stabMotion = null
        stabTableArmed = false
        stabFrameTs.clear()
        synchronized(stabFrameMeta) {
            stabFrameMeta.clear()
            stabOis.clear()
        }
        stabGyroSamples = 0L
        stabLensIntrinsics = c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            ?.takeIf { it.size == 5 }?.copyOf()?.also { it[2] -= (sensorMode?.sensorLeft ?: 0).toFloat(); it[3] -= (sensorMode?.sensorTop ?: 0).toFloat() }
        stabLensDistortion = c.get(CameraCharacteristics.LENS_DISTORTION)?.takeIf { it.size == 5 }
        stabPreCorr = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        stabActive = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        stabOrientation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        stabFront =
            c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
        stabFocalMm =
            c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
        val physical = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        stabSensorWMm = physical?.width ?: 0f
        stabSensorHMm = physical?.height ?: 0f
        if (!stabEnabled) return
        val realtime = c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        try {
            val rec = MotionRecorder(appContext, realtime, stabOrientation, stabFront, mapGyroToCamera = true)
            if (rec.start()) {
                stabMotion = rec
                stabTableArmed = !stabLiveRequested // live takes write no sidecar
                Log.i(TAG, "stab gyro on (f=${stabFocalMm}mm sensor=${stabSensorWMm}x${stabSensorHMm}mm)")
            }
        } catch (e: Exception) {
            Log.w(TAG, "stab gyro failed (${e.message}); OG-only take")
            stabMotion = null
            stabTableArmed = false
        }
    }

    /**
     * Camera thread: stashes this frame's row timing / intrinsics / OIS
     * shifts for the v2 sidecar. Bounded: a take past ~4 h at 60 fps stops
     * adding (the planner treats missing rows as "unknown", fail-soft).
     */
    private fun recordStabFrameMeta(ts: Long, r: CaptureResult) {
        try {
            val exp = r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: -1L
            val skew = r.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: -1L
            val intr = r.get(CaptureResult.LENS_INTRINSIC_CALIBRATION)?.takeIf { it.size == 5 }?.copyOf()?.also { it[2] -= (sensorMode?.sensorLeft ?: 0).toFloat(); it[3] -= (sensorMode?.sensorTop ?: 0).toFloat() }
            synchronized(stabFrameMeta) {
                if (stabFrameMeta.isEmpty()) {
                    // Did the HAL honour the OIS request? (DCG14/root may not.)
                    Log.i(TAG, "stab first frame oisMode=${r.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE)} " +
                        "policy=$stabOisPolicy exposureNs=$exp skewNs=$skew")
                }
                if (stabFrameMeta.size < STAB_META_CAP) stabFrameMeta[ts] = StabFrameMeta(exp, skew, intr)
                if (android.os.Build.VERSION.SDK_INT >= 31 && stabOis.size < STAB_META_CAP * 8) {
                    r.get(CaptureResult.STATISTICS_OIS_SAMPLES)?.forEach {
                        stabOis.add(StabSidecar.OisSample(it.timestamp, it.xshift, it.yshift))
                    }
                }
            }
        } catch (_: Exception) {
        }
    }

    /**
     * Asks the HAL for OIS lens-shift samples when the take records stab
     * metadata and the camera advertises them (API 31+, fail-soft).
     */
    private fun applyStabMetadataToRequest(builder: CaptureRequest.Builder, c: CameraCharacteristics) {
        if (!stabEnabled) return
        try {
            // Live takes run OIS off even when it is reported: the plan has no OIS term.
            val dataModes = if (android.os.Build.VERSION.SDK_INT >= 31 && !stabLiveRequested)
                c.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_OIS_DATA_MODES) else null
            if (dataModes?.contains(CameraMetadata.STATISTICS_OIS_DATA_MODE_ON) == true) {
                // Measured lens shift: the planner can fold it in (S5).
                builder.set(CaptureRequest.STATISTICS_OIS_DATA_MODE, CameraMetadata.STATISTICS_OIS_DATA_MODE_ON)
                stabOisPolicy = "data"
                return
            }
            // Hidden OIS (moves the image, never reported) makes the gyro warp
            // over-correct: it re-adds the shake the lens already removed. With
            // no OIS data, a take that wants a stabilized copy runs OIS off so
            // the gyro explains all image motion (Gyroflow does the same).
            val ois = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
            if (ois?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF) == true &&
                ois.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON)
            ) {
                builder.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
                stabOisPolicy = "off"
            } else if (builder.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE) == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) {
                // Hidden OIS switched on by HiddenOisProbe (HAL lists only OFF): same reason, turn it off.
                builder.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
                stabOisPolicy = "off"
            } else {
                stabOisPolicy = "none"
            }
        } catch (_: Exception) {
        }
    }

    /** How this take handled OIS for stabilization: data | off | none (logged with the sidecar). */
    @Volatile private var stabOisPolicy = "?"

    /** Idempotent motion stop (stop path + teardown safety net). */
    private fun stopStabMotion() {
        try {
            stabMotion?.stop()
        } catch (_: Exception) {
        }
        stabMotion = null
        stabTableArmed = false
    }

    /**
     * Drains the take gyro + frame table into the warp sidecar next to
     * [output], returning the gyro sample count (0 when the take cannot
     * stabilize: motion off, no queued frames, thin gyro, write failure).
     * Runs on the stop path AFTER the copy workers joined, so [stabFrameTs]
     * is complete.
     */
    /**
     * Sidecar of the last take (null when none was written). Direct takes
     * have no staged file, so theirs lives in app cache (see [stabStagingFile]).
     */
    @Volatile var stabSidecarFile: File? = null
        private set

    /** Cache stand-in next to which a direct take's sidecar is written. */
    private fun stabStagingFile(name: String): File =
        File(File(appContext.cacheDir, "stab").apply { mkdirs() }, name)

    private fun writeStabSidecar(output: File): Long {
        stabSidecarFile = null
        val rec = stabMotion
        val frames = stabFrameTs.toLongArray()
        stopStabMotion()
        stabGyroSamples = 0L
        if (rec == null || frames.isEmpty()) return 0L
        val gyro = ArrayList<GyroSample>(4096)
        try {
            while (true) {
                val chunk = rec.drainGyro(2048) ?: break
                for (i in 0 until chunk.count) {
                    gyro.add(
                        GyroSample(
                            chunk.timestampsNs[i],
                            chunk.axes[i * 3], chunk.axes[i * 3 + 1], chunk.axes[i * 3 + 2]
                        )
                    )
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "stab gyro drain failed (${e.message})")
            return 0L
        }
        if (gyro.isEmpty()) {
            Log.w(TAG, "stab gyro empty; OG-only take")
            return 0L
        }
        val accel = ArrayList<GyroSample>(2048)
        try {
            while (true) {
                val chunk = rec.drainAccel(2048) ?: break
                for (i in 0 until chunk.count) {
                    accel.add(GyroSample(chunk.timestampsNs[i], chunk.axes[i * 3], chunk.axes[i * 3 + 1], chunk.axes[i * 3 + 2]))
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "stab accel drain failed (${e.message}); sidecar without accel")
            accel.clear()
        }
        val extras = buildStabExtras(frames, accel)
        val raw = rawSize
        val crop = cropRect
        if (raw == null || crop == null) return 0L
        val take = StabSidecar.Take(
            header = stabHeader(raw, crop),
            frameTimestampsNs = frames,
            gyro = gyro,
            extras = extras,
        )
        val sidecar = File(output.parent, output.nameWithoutExtension + StabSidecar.FILE_SUFFIX)
        val tmp = File(output.parent, sidecar.name + ".tmp")
        try {
            tmp.writeText(StabSidecar.render(take))
            if (!tmp.renameTo(sidecar)) {
                try { tmp.delete() } catch (_: Exception) {}
                Log.w(TAG, "stab sidecar rename failed")
                return 0L
            }
        } catch (e: Exception) {
            Log.w(TAG, "stab sidecar write failed (${e.message})")
            try { tmp.delete() } catch (_: Exception) {}
            return 0L
        }
        stabGyroSamples = gyro.size.toLong()
        stabSidecarFile = sidecar
        Log.i(TAG, "stab sidecar ${sidecar.name} frames=${frames.size} gyro=${gyro.size} " +
            "accel=${accel.size} ois=${extras.ois.size} oisPolicy=$stabOisPolicy lens=${extras.lensIntrinsics != null}/" +
            "${extras.lensDistortion != null} skew0=${extras.rollingShutterSkewNs.firstOrNull()}")
        return stabGyroSamples
    }

    /** Joins the callback-side per-frame metadata onto the queued-frame table. */
    private fun buildStabExtras(frames: LongArray, accel: List<GyroSample>): StabSidecar.Extras {
        val exp = LongArray(frames.size) { -1L }
        val skew = LongArray(frames.size) { -1L }
        val intr = FloatArray(frames.size * 5) { Float.NaN }
        var anyIntr = false
        val ois: List<StabSidecar.OisSample>
        synchronized(stabFrameMeta) {
            frames.forEachIndexed { i, ts ->
                val m = stabFrameMeta[ts] ?: return@forEachIndexed
                exp[i] = m.exposureNs
                skew[i] = m.skewNs
                m.intrinsics?.let { anyIntr = true; it.copyInto(intr, i * 5) }
            }
            ois = stabOis.sortedBy { it.timestampNs }.distinctBy { it.timestampNs }
            stabFrameMeta.clear()
            stabOis.clear()
        }
        val pre = stabPreCorr
        val act = stabActive
        return StabSidecar.Extras(
            lensIntrinsics = stabLensIntrinsics,
            lensDistortion = stabLensDistortion,
            preCorrLeft = pre?.left ?: 0, preCorrTop = pre?.top ?: 0,
            preCorrW = pre?.width() ?: 0, preCorrH = pre?.height() ?: 0,
            activeLeft = act?.left ?: 0, activeTop = act?.top ?: 0,
            activeW = act?.width() ?: 0, activeH = act?.height() ?: 0,
            exposureNs = exp,
            rollingShutterSkewNs = skew,
            frameIntrinsics = if (anyIntr) intr else FloatArray(0),
            ois = ois,
            accel = accel,
        )
    }

    fun stop(): Stats {
        val stopStartedMs = SystemClock.elapsedRealtime()
        Log.i(TAG, "result lag peak=${resultLag.lagNs / 1000}us samples=${resultLag.samples} " +
            "hold=${resultLag.holdFrames(readerImages - READER_GPU_RESERVE)} reader=$readerImages")
        EncodedVideoBreadcrumb.mark(appContext, "stopping")
        accepting = false
        // No abortCaptures: it blocks 75-240 ms on the HAL, and closing the device flushes anyway.
        try { session?.stopRepeating() } catch (_: Exception) {}
        // A frame already inside processFrame still enqueues its copy job.
        // Wait for the camera thread to pass it (accepting is false, so
        // nothing new starts) before the workers drain: a job enqueued after
        // they exit would leak its fence fd and RAW lease and lose the frame.
        quiesceCameraThread()
        // Audio flushes before the video EOS so its tail lands in the file.
        // AudioRecord.stop blocks ~80 ms: run it beside the frame drain.
        val audioStop = Thread(::stopAudio, "EncodedVideoAudioStop").apply { start() }
        tailFlush = true
        try { flushStabLive() } catch (e: Exception) { Log.w(TAG, "stabilized tail failed", e) }
        // Copy worker drains the tail (every graded frame already has a
        // job queued) before EOS. Its fds closed by value: mark the slot
        // fields so teardown below must not double-close them.
        stopCopyWorker()
        for (s in slots) s.fd = -1
        if (onCameraReleased != null && !stabTableArmed && !eightBitMode) {
            // Every frame is in the encoder: camera and GPU are done. Give both
            // back now so the viewfinder restarts while the file is finished.
            closeCamera()
            detachMonitor()
            releaseGpuBuffers()
            Log.i(TAG, "camera released at ${SystemClock.elapsedRealtime() - stopStartedMs}ms")
            try { onCameraReleased?.invoke() } catch (e: Exception) { Log.w(TAG, "camera release callback failed", e) }
        }
        try { audioStop.join() } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        if (apvMode) apvSamples.add(apvEos)
        val mcEOS = codec
        if (mcEOS != null) {
            try {
                if (writerMode || eightBitMode) {
                    // Surface input has no ByteBuffer pool: EOS is signaled.
                    mcEOS.signalEndOfInputStream()
                } else {
                    // The encoder can hold every input for a few frames at the
                    // end of a take. A single 5 ms attempt that missed left the
                    // stream without EOS. Retry within a bounded window.
                    val deadline = SystemClock.elapsedRealtime() + 3_000L
                    var eosIdx = -1
                    while (eosIdx < 0 && SystemClock.elapsedRealtime() < deadline) {
                        eosIdx = mcEOS.dequeueInputBuffer(50_000L)
                    }
                    if (eosIdx >= 0) {
                        // After the last frame on the grid, never before it.
                        mcEOS.queueInputBuffer(eosIdx, 0, 0,
                            if (lastQueuedPts == Long.MIN_VALUE) 0L else lastQueuedPts + 1,
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    } else {
                        Log.w(TAG, "no codec input for EOS")
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "cannot signal encoder EOS", e)
            }
        }
        drainDeadlineMs = SystemClock.elapsedRealtime() + 2_000L
        try { eosSeen.await(2_500L, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) {}
        draining.set(false)
        // The codec poll has a deadline. Let the worker finish any outstanding
        // storage write before the muxer and recording destination are closed.
        try { drainThread?.join() } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        if (outBufs.get() == 0 && writeFailure == null) {
            if (zeroCopyFrames.get() > 0) EncoderMemory.markFailed(appContext, ZeroCopyPlan.key(activeCodecName, nv12Take))
            writeFailure = java.io.IOException("Encoder produced no video samples")
        }
        val mux = muxer
        muxer = null
        try {
            if (muxerStarted) mux?.stop()
        } catch (e: Exception) { writeFailure = writeFailure ?: e }
        try { mux?.release() } catch (_: Exception) {}
        muxerStarted = false
        // Copy workers joined inside stopCopyWorker above: the stab frame
        // table is complete. Finalize the warp sidecar BEFORE teardown
        // (teardown nulls the motion recorder; 0 samples = OG-only take).
        val stabSamples = try {
            (outputFile ?: directOutput?.let { stabStagingFile(it.name) })?.let { writeStabSidecar(it) } ?: 0L
        } catch (e: Exception) {
            Log.w(TAG, "stab sidecar failed (${e.message})")
            0L
        }
        teardown()
        Log.i(TAG, "stop completed durationMs=${SystemClock.elapsedRealtime() - stopStartedMs} " +
            "zeroCopy=${zeroCopyFrames.get()} copyMs=${"%.1f".format(copyMsAvg)} fenceMs=${"%.1f".format(fenceWaitMsAvg)} " +
            "monitor shown=${previewCount.get()} skipped=${previewSkipped.get()} throttled=${monitorThrottled.get()} " +
            "pressure=${pressure.episodes} backlog=$maxBacklogDepth reader=$readerImages drop=${dropped.get()} resultMiss=${resultMiss.get()} " +
            "stale=${staleResults.get()} slotWaits=$slotWaits avg=${"%.0f".format(slotWaitMs / slotWaits.coerceAtLeast(1))} max=${"%.0f".format(slotWaitMsMax)}ms")
        EncodedVideoBreadcrumb.clear(appContext)
        writeFailure?.let { throw java.io.IOException("Recording destination failed", it) }
        // Async: the PSS sample takes ~200 ms and the viewfinder waits for this return.
        MemoryLeakDiagnostics.sampleAsync(
            "encoded_video-stop",
            extra = "acq=${acquired.get()} graded=${graded.get()} drop=${dropped.get()}"
        )
        return Stats(
            sensorSize = "${rawSize?.width}x${rawSize?.height}",
            cropRect = cropRect?.let { "${it.width}x${it.height}@(${it.left},${it.top})" } ?: "?",
            // The compute intermediate can differ from the negotiated encode.
            exportSize = "${width}x${height}",
            framesAcquired = acquired.get(),
            framesGraded = graded.get(),
            framesDropped = dropped.get(),
            resultMiss = resultMiss.get(),
            staleResults = staleResults.get(),
            waitFreeFrames = waitFree.get(),
            fallbackWaits = fallbackWaits.get(),
            fusedFrames = fusedCount.get(),
            rcdFrames = publicPhotoRcdFrames.get(), // New public-source route only; never the retired backend.
            shadedFrames = shadedCount.get(),
            cpuChainMsAvg = cpuChainMsAvg,
            cpuChainMsMax = cpuChainMsMax,
            overBudgetFrames = overBudget.get(),
            cycleMsMax = cycleMsMax,
            cycleOverBudget = cycleOverBudget.get(),
            headDroppedFrames = headDropped.get(),
            previewFrames = previewCount.get(),
            previewSkipped = previewSkipped.get(),
            maxBacklogDepth = maxBacklogDepth,
            true10Bit = true10Bit,
            inputStarved = inputStarved.get(),
            degradedFrames = degradedFrames.get(),
            frameErrors = frameErrors.get(),
            copyMsAvg = copyMsAvg,
            copyMsMax = copyMsMax,
            fenceWaitMsAvg = fenceWaitMsAvg,
            fenceWaitMsMax = fenceWaitMsMax,
            audioChunks = audioChunks.get(),
            audioFrames = audioFrames.get(),
            audioDropped = audioDropped.get(),
            hasAudio = hasAudioStream,
            aacBytes = aacBytesOut,
            audioOutBufs = audioOutBufs.get(),
            outputBuffers = outBufs.get(),
            outputBytes = outBytes.get(),
            fileBytes = recordingBytes(),
            thermalStatus = heatThermalStatus,
            heatDegraded = heatDegraded,
            profile = outputProfile.name,
            hasStabGyro = stabSamples > 0,
            stabGyroSamples = stabSamples,
        )
    }

    /** Blocks until the camera thread has finished whatever it was running (bounded). */
    private fun quiesceCameraThread() {
        val handler = camHandler ?: return
        if (camThread?.isAlive != true || Thread.currentThread() === camThread) return
        val passed = CountDownLatch(1)
        if (!handler.postAtFrontOfQueue { passed.countDown() }) return
        try {
            if (!passed.await(3, TimeUnit.SECONDS)) Log.w(TAG, "camera thread busy at stop; continuing")
        } catch (_: InterruptedException) {}
    }

    // ---- frame path (camera thread) ----

    // ADPF: camera-thread per-frame work (grade/LUT/stab submits + encoder
    // feed) against the take's frame period. Built lazily: fps is final by
    // the first frame.
    private val frameHint by lazy { AdpfFrameHint(appContext, AdpfHint.frameNs(fps)) }

    private fun onFrame(rd: ImageReader) = frameHint.measure { onFrameUnhinted(rd) }

    private fun onFrameUnhinted(rd: ImageReader) {
        if (!accepting) {
            // Drain without work so stop() isn't wedged behind stale frames.
            while (true) {
                val stale = try { rd.acquireNextImage() } catch (_: Exception) { break } ?: break
                try { stale.close() } catch (_: Exception) {}
            }
            return
        }
        // Bounded queue (NOT latest-only): the camera thread stalls
        // stochastically (RT preemption, copy spikes, GPU backlog —
        // measured 8-35ms with no heavy op in the path), and shedding
        // every backlog frame turns each stall into lost realtime (motion
        // jumps + A/V drift against the constant grid) = visible stutter.
        // Instead, collect what's waiting (up to the reader's size), shed
        // oldest-first only beyond the queue depth, and record the rest in
        // order — each frame takes the next constant-rate grid PTS, so the
        // file stays gapless while live latency breathes by <= depth frames.
        val first = try { rd.acquireNextImage() } catch (_: Exception) { null } ?: return
        val second = try { rd.acquireNextImage() } catch (_: Exception) { null }
        if (second == null) {
            if (pressureEnabled) pressure.onBacklog(1, SystemClock.elapsedRealtime())
            queueForResult(rd, first)
            return
        }
        val backlog = ArrayList<Image>(readerImages)
        backlog.add(first)
        backlog.add(second)
        while (backlog.size < readerImages) {
            backlog.add(try { rd.acquireNextImage() } catch (_: Exception) { null } ?: break)
        }
        if (backlog.size > maxBacklogDepth) maxBacklogDepth = backlog.size
        if (pressureEnabled) pressure.onBacklog(backlog.size, SystemClock.elapsedRealtime())
        val depth = RecordPressure.queueDepth(readerImages)
        var i = 0
        while (backlog.size - i > depth) {
            try { backlog[i].close() } catch (_: Exception) {}
            i++
            dropped.incrementAndGet()
        }
        while (i < backlog.size) {
            if (!accepting) {
                while (i < backlog.size) {
                    try { backlog[i].close() } catch (_: Exception) {}
                    i++
                }
                return
            }
            queueForResult(rd, backlog[i])
            i++
        }
    }

    /** Let result callbacks run before grading; never wait inside the camera callback. */
    private fun queueForResult(rd: ImageReader, image: Image) {
        val rootSpec = lapisLease?.spec
        if (rootSpec != null) {
            val verified = try { rootSpec.accepts(image) } catch (failure: Exception) {
                try { image.close() } catch (_: Exception) {}
                failRecording(failure)
                return
            }
            if (!verified) {
                try { image.close() } catch (_: Exception) {}
                return
            }
        }
        if (sensorRun?.accepts(image) == false) {
            try { image.close() } catch (_: Exception) {}
            return
        }
        resultLag.onImage(image.timestamp, SystemClock.elapsedRealtimeNanos())
        val hold = resultLag.holdFrames(readerImages - READER_GPU_RESERVE)
        while (pendingResultFrames.size >= hold) {
            val oldest = pendingResultFrames.removeFirst()
            processOne(oldest.reader, oldest.image)
        }
        val waitMs = (resultLag.waitNs() + 999_999L) / 1_000_000L
        pendingResultFrames.addLast(PendingResultFrame(rd, image, SystemClock.elapsedRealtime() + waitMs))
        drainPendingResults()
    }

    private fun drainPendingResults() {
        camHandler?.removeCallbacks(resultDrain)
        while (pendingResultFrames.isNotEmpty()) {
            val head = pendingResultFrames.first
            if (!accepting) {
                pendingResultFrames.removeFirst()
                try { head.image.close() } catch (_: Exception) {}
                continue
            }
            val remaining = head.deadlineMs - SystemClock.elapsedRealtime()
            if (!captureResults.hasExact(head.image.timestamp) && remaining > 0) {
                camHandler?.postDelayed(resultDrain, remaining)
                return
            }
            pendingResultFrames.removeFirst()
            processOne(head.reader, head.image)
        }
    }

    /** One recorded frame (camera thread): adopt, grade, submit. */
    private fun processOne(rd: ImageReader, image: Image) {
        // Full camera-thread occupancy: adopt + chain. This is the true
        // drop predictor (the split chain counter misses adopt/lease
        // overruns that silently drop the next camera image).
        val cycleStartNs = android.os.SystemClock.elapsedRealtimeNanos()
        acquired.incrementAndGet()
        val result = awaitResult(image.timestamp)
        if (result == null) {
            // No trustworthy calibration: drop instead of baking unrelated/static colour.
            if (graded.get() == 0) headDropped.incrementAndGet() else dropped.incrementAndGet()
            try { image.close() } catch (_: Exception) {}
            return
        }
        RawImageOwnership.adopt(image, rd)
        val overlays = !monitoringSuspended && overlayTick++ % pressure.level.showEvery == 0
        if (overlays) chars?.let { c -> recordingPeaking.offer(image, c,
            focusPeakingEnabled && videoManual.focusDiopters != null, onFocusPeaking,
            cropRect?.let { intArrayOf(it.left, it.top, it.width, it.height) }, result = result) }
        if (overlays) chars?.let { c -> recordingExposure.offer(image, c,
            monitorCrop = cropRect?.let { intArrayOf(it.left, it.top, it.width, it.height) }, result = result, cameraId = cameraId) }
        val hb = try {
            image.hardwareBuffer
        } catch (_: Exception) {
            null
        }
        if (hb == null) {
            RawImageOwnership.release(image)
            dropped.incrementAndGet()
            return
        }
        val lease = RawImageOwnership.borrow(image)
        if (lease == null) {
            try { hb.close() } catch (_: Exception) {}
            RawImageOwnership.release(image)
            dropped.incrementAndGet()
            return
        }
        // Camera ref released up front; native close waits out the GPU
        // lease, which processFrame transfers to the copy job on success
        // (GPU-completion-gated) or leaves here to close on drop paths.
        RawImageOwnership.release(image)
        var leaseTransferred = false
        try {
            leaseTransferred = processFrame(image, hb, lease, result)
        } catch (e: Exception) {
            Log.w(TAG, "frame failed", e)
            frameErrors.incrementAndGet()
            dropped.incrementAndGet()
        } finally {
            if (!leaseTransferred) {
                try { lease.close() } catch (_: Exception) {}
            }
            try { hb.close() } catch (_: Exception) {}
        }
        val cycleMs = (android.os.SystemClock.elapsedRealtimeNanos() - cycleStartNs) / 1e6f
        if (cycleMs > cycleMsMax) cycleMsMax = cycleMs
        if (cycleMs > 1000f / 30f) cycleOverBudget.incrementAndGet()
    }

    /**
     * Grade + submit one frame. Returns true when a [CopyJob] was queued
     * (the [lease] transfers to the job then: the worker closes it once
     * the submit fence proves the GPU finished reading the RAW import);
     * false on any drop path (the caller closes the lease).
     */
    private fun processFrame(
        image: Image,
        hb: android.hardware.HardwareBuffer,
        lease: AutoCloseable,
        result: CaptureResult,
    ): Boolean {
        val c = chars ?: return false
        val plane = image.planes[0]
        if (plane.pixelStride != 2) {
            dropped.incrementAndGet()
            return false
        }
        val ts = image.timestamp
        photoRcdTrace?.record(2, ts)
        if (diagnoseFrameStages) {
            val gap = ts - diagnosticImageTimestamp
            if (diagnosticImageTimestamp != 0L && gap > 1_500_000_000L / fps)
                Log.i(TAG, "Video image gapUs=${gap / 1000} acquired=${acquired.get()}")
            diagnosticImageTimestamp = ts
        }
        // Warm-up: the frame runs through everything but the file. The sound starts
        // with the first kept frame, so nothing moves apart.
        val warming = timeOriginNs == Long.MIN_VALUE && photoRcdRenderer == null &&
            warmStart.hold(ts, result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L)
        if (timeOriginNs == Long.MIN_VALUE && !warming) {
            timeOriginNs = ts
            Log.i(TAG, "file starts after ${warmStart.skipped} warm-up frames")
        }
        // Constant frame rate, unless the take asks for the real capture times: PTS comes from the submit-order frame index
        // on the ideal 1/fps grid, not from the sensor timestamp. Sensor
        // jitter and AE exposure wander would otherwise bake uneven PTS
        // into the file (variable frame rate); the grid keeps every sample
        // duration identical. Audio stays sensor-relative against the same
        // origin, so both timelines still start at 0 together.
        // RCD acceptance must retain real capture elapsed time. Missing frames
        // remain timestamp gaps, never compressed onto an ideal CFR timeline.
        // A dropped frame skips its grid slots, so the picture never runs ahead of the sound.
        val frameSlot = if (warming) 0L else nextGridIndex(gridIndex, ts - timeOriginNs, fps)
        val cfrUs = if (warming) 0L
            else VideoEncodingOptions.framePtsUs(validatePublicPhotoRcd || encoding.realTiming, ts - timeOriginNs, frameSlot, fps)
        val (levels, white) = blackWhite(c, result)
        // Same result feeds WB/CCM and shading, so the three never disagree.
        val (shadeD, shadeG) = snapshotShading(result)
        frameExposureEv = exposureEv + autoBrightnessEv(c, plane, result, ts, levels, white)
        val pitch = plane.rowStride / plane.pixelStride
        val exp = exportSize ?: return false
        val crop = cropRect ?: return false
        val expW = exp.width
        val expH = exp.height
        if (frameCounter == 0L && diagnosticRawFrames == 0) {
            Log.i(TAG, "RAW input app=${BuildConfig.VERSION_NAME} size=${image.width}x${image.height} " +
                "rowStride=${plane.rowStride} pixelStride=${plane.pixelStride} pitch=$pitch " +
                "ahb=${hb.width}x${hb.height} format=${hb.format} usage=${hb.usage} " +
                "crop=${crop.width}x${crop.height}@${crop.left},${crop.top} " +
                "delivery=${if (gpuWriterMode) "gpu-storage" else "plane-copy"}")
        }
        if (EncodedVideoDiagnostics.shouldSample(frameCounter) && diagnosticRawFrames < 2) {
            diagnosticRawFrames++
            runCatching {
                logDiagnosticBuffer("raw", frameCounter, hb)
                val samples = EncodedVideoDiagnostics.rawQuads(
                    EncodedVideoDiagnostics.Plane(plane.buffer, plane.rowStride, plane.pixelStride),
                    crop.left, crop.top, crop.width, crop.height)
                Log.i(TAG, "EVdiag seq=$frameCounter stage=raw timestamp=$ts grid=8x4 " +
                    "crop=${crop.left},${crop.top},${crop.width},${crop.height} " +
                    "quadOrder=TL,TR,BL,BR channels=${channels.joinToString(",")} " +
                    "black=${levels.joinToString(",")} white=$white codes=${samples.joinToString(",")}")
            }.onFailure { Log.w(TAG, "EVdiag seq=$frameCounter stage=raw unavailable: ${it.message}") }
        }
        // Slot rotation advances ONLY on submit-success (see bottom): a
        // failed frame must retry the SAME slot next frame, not desync
        // (advancing anyway queues f1,f2 before f0 — non-monotonic pts
        // that the MTK encoder silently discards, wedging the take).
        val slotIndex = (frameCounter % 3).toInt()
        val s = slots[slotIndex]
        val chainStartNs = android.os.SystemClock.elapsedRealtimeNanos()

        // 0. Join this slot's copy job: the worker owns the P010 until
        // its copy+queue lands (~19ms of ~100ms slot slack, so this
        // never waits in practice). A timeout means the worker is
        // wedged — drop loudly rather than corrupt the slot.
        val joinStartNs = SystemClock.elapsedRealtimeNanos()
        val joined = try {
            s.jobDone.await(2, TimeUnit.SECONDS)
        } catch (_: InterruptedException) {
            false
        }
        val joinMs = (SystemClock.elapsedRealtimeNanos() - joinStartNs) / 1e6f
        if (joinMs > 1f) { slotWaits++; slotWaitMs += joinMs; if (joinMs > slotWaitMsMax) slotWaitMsMax = joinMs }
        if (!joined) {
            Log.w(TAG, "slot $slotIndex copy stuck; dropping frame")
            frameErrors.incrementAndGet()
            dropped.incrementAndGet()
            return false
        }

        // 1. Wait-free submit(s) straight into OUR P010 staging. The
        // exported fd gates the copy ~2 frames later (see reclaim).
        // Fused (one dispatch: CFA -> demosaic -> grade -> P010) is the
        // record path; superpixel + grade-YUV (two dispatches, same-queue
        // ordered) is the session fallback.
        if (codec == null && !apvMode) return false
        val slotReadyNs = if (diagnoseFrameStages) SystemClock.elapsedRealtimeNanos() else 0L
        var writerReadyNs = slotReadyNs
        var writerFencedNs = slotReadyNs
        var writerImage: Image? = null
        var writerBuffer: android.hardware.HardwareBuffer? = null
        val strides: IntArray
        val p010Buf: android.hardware.HardwareBuffer
        val live = stabLive?.takeIf { !warming }
        // Stabilized frames are developed into the ring; their warp writes the encoder picture (below).
        var target = if (warming || live != null) null else nextEncoderTarget()
        if (diagnoseFrameStages) { writerReadyNs = SystemClock.elapsedRealtimeNanos(); writerFencedNs = writerReadyNs }
        if (target != null) {
            writerImage = target.image
            writerBuffer = target.buffer
            strides = checkNotNull(encoderLayout).strides(width, height)
            p010Buf = target.buffer
        } else {
            strides = ownStrides()
            p010Buf = live?.target() ?: s.p010!!.buffer
        }
        val f = FrameSubmit(
            hb, p010Buf, crop, pitch, levels, white, result, strides, slotIndex,
            shadeD, shadeG, s, expW, expH, image,
        )
        val fd: Int = try {
            when {
                photoRcdRenderer != null -> submitPhotoRcd(image, f)
                useFused -> submitFused(f)
                else -> submitSuperpixel(f)
            } ?: run {
                writerBuffer?.close(); writerImage?.close(); return false
            }
        } catch (e: Exception) {
            writerBuffer?.close(); writerImage?.close(); throw e
        }
        if (fd == -20 && target != null) {
            // Refused before any GPU work: only this frame is lost.
            target.close()
            stopZeroCopy("picture layout changed")
            dropped.incrementAndGet()
            return false
        }
        if (fd == -20) {
            error("P010 staging layout mismatch (see logcat); aborting take")
        }
        var gpuComplete = false
        val submittedNs = if (diagnoseFrameStages) SystemClock.elapsedRealtimeNanos() else 0L
        if (fd < 0 && !gpuComplete) {
            Log.w(TAG, "grade-yuv submit failed ($fd); dropping frame")
            writerBuffer?.close(); writerImage?.close()
            dropped.incrementAndGet()
            return false
        }
        s.fd = fd
        if (photoRcdRenderer != null) photoRcdTrace?.record(3, ts, result.frameNumber, cfrUs)
        s.ptsUs = cfrUs
        if (!warming) gridIndex = frameSlot
        frameCounter++
        if (!warming && graded.incrementAndGet() == 1) {
            EncodedVideoBreadcrumb.mark(appContext, "first-frame")
        }
        MemoryLeakDiagnostics.encodedVideoFrame()
        if (shadeD != null) shadedCount.incrementAndGet()
        // Monitor preview for this graded frame (best-effort; never
        // throws, never gates: any skip keeps an older monitor frame).
        var copyFd = fd
        // Live stabilization: the monitor shows the newest frame, the encoder gets
        // the one whose future is now known.
        live?.submitted(ts, result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L,
            result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L, cfrUs, fd)
        val previewFd = submitPreview(s, slotIndex, if (live != null) p010Buf else writerBuffer, strides)
        if (diagnoseFrameStages && frameCounter % 30L == 0L) {
            val now = SystemClock.elapsedRealtimeNanos()
            Log.i(TAG, "Video phases slotMs=${(slotReadyNs-chainStartNs)/1e6} " +
                "writerDequeueMs=${(writerReadyNs-slotReadyNs)/1e6} " +
                "writerFenceMs=${(writerFencedNs-writerReadyNs)/1e6} " +
                "submitMs=${(submittedNs-writerFencedNs)/1e6} previewMs=${(now-submittedNs)/1e6}")
        }
        if (previewFd >= 0) {
            if (fd >= 0) VfEglImport.closeSyncFd(fd)
            copyFd = previewFd
            gpuComplete = false
            s.fd = copyFd
        }
        var jobPts = cfrUs
        var jobTs = ts
        var warmup = warming
        if (live != null) {
            val due = live.warp({ warpTarget(s) { target = it } }, slotIndex)
            writerImage = target?.image
            writerBuffer = target?.buffer
            when {
                due == null -> warmup = true // look-ahead still filling: the job only returns the RAW
                due.fd < 0 -> {
                    warmup = true
                    dropped.incrementAndGet()
                    Log.w(TAG, "stabilization warp failed (${due.fd}); frame lost")
                    if (target != null) {
                        target?.close()
                        writerImage = null; writerBuffer = null
                        if (due.fd == -20) stopZeroCopy("picture layout changed")
                    }
                }
                else -> {
                    // Last submit on the queue: its fd also proves the develop of this frame done.
                    VfEglImport.closeSyncFd(copyFd)
                    copyFd = due.fd
                    s.fd = copyFd
                    s.ptsUs = due.ptsUs
                    jobPts = due.ptsUs
                    jobTs = due.sensorTsNs
                }
            }
        }
        // Hand the P010 to the copy worker (fd travels by value; the
        // worker closes it). The camera thread never touches pixels.
        // The RAW lease travels with it: the worker releases the camera
        // buffer once the submit fence proves the GPU is done reading
        // it (closing here would recycle a live RAW mid-dispatch).
        val latch = CountDownLatch(1)
        s.jobDone = latch
        // frameCounter already incremented above: jobs are 0-based contiguous.
        val seq = frameCounter - 1
        copyQueue.put(
            CopyJob(
                if (writerBuffer != null) HardwareBufferRef(writerBuffer) else s.p010!!,
                copyFd, jobPts, latch, seq, jobTs, lease,
                if (eightBitMode) s.rgb8 else null, slotIndex, gpuComplete, writerImage, noOutput = warmup
            )
        )
        // Delivery retains the RAW lease until the completion fence signals.
        waitFree.incrementAndGet()
        val chainMs = (android.os.SystemClock.elapsedRealtimeNanos() - chainStartNs) / 1e6f
        cpuChainMsAvg = if (cpuChainMsAvg == 0f) chainMs else cpuChainMsAvg * 0.9f + chainMs * 0.1f
        if (chainMs > cpuChainMsMax) cpuChainMsMax = chainMs
        if (chainMs > 1000f / 30f) overBudget.incrementAndGet()
        return true
    }

    /** Stop path, camera thread quiet: the frames still waiting for a future go out with the one they have. */
    private fun flushStabLive() {
        val live = stabLive ?: return
        while (true) {
            val slotIndex = (frameCounter % 3).toInt()
            val s = slots[slotIndex]
            if (!s.jobDone.await(2, TimeUnit.SECONDS)) { Log.w(TAG, "stabilized tail lost: slot $slotIndex stuck"); return }
            var target: EncoderTarget? = null
            val due = live.warp({ warpTarget(s) { target = it } }, slotIndex, flush = true) ?: return
            if (due.fd < 0) {
                target?.close()
                if (due.fd == -20 && target != null) stopZeroCopy("picture layout changed")
                dropped.incrementAndGet()
                Log.w(TAG, "stabilization warp failed (${due.fd}); tail frame lost")
                continue
            }
            s.fd = due.fd
            s.ptsUs = due.ptsUs
            val latch = CountDownLatch(1)
            s.jobDone = latch
            copyQueue.put(CopyJob(target?.let { HardwareBufferRef(it.buffer) } ?: s.p010!!, due.fd, due.ptsUs, latch,
                frameCounter++, due.sensorTsNs, AutoCloseable { },
                if (eightBitMode) s.rgb8 else null, slotIndex, writerImage = target?.image))
        }
    }

    /** Grid slot of the last submitted frame ([nextGridIndex]). Camera thread. */
    private var gridIndex = -1L

    /** Auto brightness for this frame in EV (0 when off); meters the recorded crop at [VideoAutoBrightness]'s cadence. */
    private fun autoBrightnessEv(
        c: CameraCharacteristics, plane: Image.Plane, result: CaptureResult, ts: Long, levels: FloatArray, white: Float,
    ): Float {
        val state = brightness ?: return 0f
        val base = autoBrightness ?: return 0f
        val workspace = brightnessWorkspace ?: return 0f
        val crop = cropRect ?: return 0f
        val manual = videoManual
        val active = manual.iso == null && manual.shutterNanos == null
        // A stale result describes another frame: keep its exposure out of the math.
        val exact = result.get(CaptureResult.SENSOR_TIMESTAMP) == ts
        val ev100 = if (!exact) null else CaptureExposure.of(LapisRootSession.realIso(c, result.get(CaptureResult.SENSOR_SENSITIVITY)),
            result.get(CaptureResult.SENSOR_EXPOSURE_TIME), result.get(CaptureResult.LENS_APERTURE))?.ev100
        // The meter undoes capture-side compensation, so the EV dial rides on top (as in photos).
        val step = c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toDouble() ?: 0.0
        val bias = (manual.evIndex ?: 0) * step
        var logReading = Double.NaN
        if (active && exact && state.meterDue(ts, videoLocks.lockExposure)) {
            val tuning = base.copy(biasEv = bias, maxLiftEv = minOf(base.maxLiftEv, VideoAutoBrightness.MAX_LIFT_EV))
            val reading = try {
                VfGpuImport.estimatePreviewCorrectionEv(plane.buffer, plane.rowStride, plane.pixelStride,
                    crop.left and 1.inv(), crop.top and 1.inv(), crop.width / 2, crop.height / 2, 2, levels, white,
                    workspace, lens = brightnessLens,
                    pattern = c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)?.let(BayerPattern::fromCamera2),
                    tuning = tuning, ev100 = ev100)
            } catch (e: RuntimeException) {
                Log.w(TAG, "auto brightness off for this take: ${e.message}")
                brightness = null
                return 0f
            }
            state.onReading(ts, reading, ev100)
            if (brightnessLogs++ % 20 == 0) logReading = reading
        }
        val lift = state.step(ts, ev100, active, SceneExposureModel.EV_MIN + bias, VideoAutoBrightness.MAX_LIFT_EV + bias)
        // Logged after step: "lift" is THIS frame's lift (the old "applied" printed the previous
        // frame's value, which read 0.00 EV on every take's first reading).
        if (!logReading.isNaN()) Log.i(TAG, "auto brightness reading=${"%.2f".format(logReading)}EV " +
            "iso=${result.get(CaptureResult.SENSOR_SENSITIVITY)} exposureNs=${result.get(CaptureResult.SENSOR_EXPOSURE_TIME)} " +
            "lift=${"%.2f".format(lift)}EV")
        return lift
    }

    /** Per-frame inputs [processFrame] hands to its demosaic branch. */
    private class FrameSubmit(
        val hb: android.hardware.HardwareBuffer,
        val p010Buf: android.hardware.HardwareBuffer,
        val crop: EncodedVideoLadder.Crop,
        val pitch: Int,
        val levels: FloatArray,
        val white: Float,
        val result: CaptureResult?,
        val strides: IntArray,
        val slotIndex: Int,
        val shadeD: IntArray?,
        val shadeG: ShortArray?,
        val s: Slot,
        val expW: Int,
        val expH: Int,
        val image: Image,
    )

    /** [ccmMatrix] unless the HAL's live transform already holds the WB gains ([EncodedVideoColor.liveCcmUsable]). */
    private fun takeCcm(result: CaptureResult?): FloatArray {
        val ccm = ccmMatrix(result, staticCcm)
        if (result?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM) == null) return ccm
        if (!liveCcmRejected) {
            val gains = wbGains(result)
            val neutral = result.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
                ?.let { n -> FloatArray(n.size) { n[it].toFloat() } }
            val usable = EncodedVideoColor.liveCcmUsable(ccm, gains, neutral)
            if (graded.get() == 0 || !usable) Log.i(TAG, "live colour usable=$usable gains=${gains.joinToString()} " +
                "neutral=${neutral?.joinToString()} ccm=${ccm.joinToString()}")
            if (usable) return ccm
            liveCcmRejected = true
            Log.w(TAG, "HAL colour transform tints white; using ${if (staticCcm != null) "calibrated" else "row-normalised"} matrix")
        }
        return staticCcm?.copyOf() ?: EncodedVideoColor.whitePreserving(ccm) ?: ccmFromTransform(null)
    }

    private fun submitPhotoRcd(image: Image, f: FrameSubmit): Int? {
        val renderer = checkNotNull(photoRcdRenderer)
        val renderStarted = SystemClock.elapsedRealtimeNanos()
        if (validatePhotoRcdFrameGlobal && validatePhotoRcdFusedGrade && sessionRecordLut == null)
            return submitPhotoRcdFused(renderer, image, f, renderStarted)
        val rgb = try {
            renderer.render(image, f.slotIndex, f.crop.left, f.crop.top, f.crop.width, f.crop.height,
                channels, f.levels, f.white, wbGains(f.result).copyOf(3), f.shadeD, f.shadeG)
        } catch (e: Exception) {
            if (e is PhotoRcdRenderer.IncompleteGrade) {
                // The older grade can still own this slot's P010 destination.
                // Neither fallback nor another submission may reuse it yet.
                failRecording(e)
                throw e
            }
            // Rendering failure occurs before any new grade submission. Fail
            // visibly to the retained MHC path; never count that frame as RCD.
            Log.w(TAG, "public photo RCD frame failed; MHC fallback", e)
            renderer.close(); photoRcdRenderer = null
            return submitFused(f)
        }
        val (dims, parameters) = VfVideoGrade.packGrade(intArrayOf(width, height),
            wbGains(f.result), takeCcm(f.result), frameExposureEv, false, saturation = saturation, profile = sessionProfile, vibrance = vibrance, brilliance = brilliance, tone = tone)
        photoRcdTrace?.record(6, image.timestamp, f.slotIndex.toLong(), SystemClock.elapsedRealtimeNanos() - renderStarted)
        if (photoRcdTrace != null) renderer.frameCosts().forEachIndexed { i, ms -> photoRcdTrace?.record(10+i,image.timestamp,value=(ms*1e6).toLong()) }
        val fd = VfVideoGrade.gradeYuvSubmitNative(rgb, f.p010Buf, dims,
            intArrayOf(rgb.width, rgb.height), parameters, f.strides, f.slotIndex, 1)
        if (fd < 0) {
            if (fd == -20) error("P010 staging layout mismatch; aborting take")
            Log.w(TAG, "public photo RCD grade failed ($fd)"); dropped.incrementAndGet(); return null
        }
        val deliveryFd = try {
            renderer.gradeSubmitted(f.slotIndex, fd)
        } catch (e: Exception) {
            // Grade is already queued. The renderer retains its original fd,
            // but no delivery job owns P010 yet. Stop rather than reuse this
            // destination on a subsequent frame (e.g. fd exhaustion at dup).
            failRecording(e)
            throw e
        }
        publicPhotoRcdFrames.incrementAndGet()
        return deliveryFd
    }

    /** Frame-global fused path: RCD + grade + P010 in one engine submit. Cube-LUT sessions never come here. */
    private fun submitPhotoRcdFused(renderer: PhotoRcdRenderer, image: Image, f: FrameSubmit, renderStarted: Long): Int? {
        val (_, parameters) = VfVideoGrade.packGrade(intArrayOf(width, height),
            wbGains(f.result), takeCcm(f.result), frameExposureEv, false, saturation = saturation, profile = sessionProfile, vibrance = vibrance, brilliance = brilliance, tone = tone)
        val fd = try {
            renderer.renderP010(image, f.crop.left, f.crop.top, f.crop.width, f.crop.height,
                channels, f.levels, f.white, wbGains(f.result).copyOf(3), f.shadeD, f.shadeG,
                f.p010Buf, parameters, f.strides)
        } catch (e: Exception) {
            // The engine's previous frame was checked before this submit; a
            // failure here leaves nothing queued against this P010 buffer.
            Log.w(TAG, "fused photo RCD frame failed; MHC fallback", e)
            renderer.close(); photoRcdRenderer = null
            return submitFused(f)
        }
        photoRcdTrace?.record(6, image.timestamp, f.slotIndex.toLong(), SystemClock.elapsedRealtimeNanos() - renderStarted)
        if (photoRcdTrace != null) renderer.frameCosts().forEachIndexed { i, ms -> photoRcdTrace?.record(10+i,image.timestamp,value=(ms*1e6).toLong()) }
        if (fd < 0) { Log.w(TAG, "fused photo RCD submit failed ($fd)"); dropped.incrementAndGet(); return null }
        publicPhotoRcdFrames.incrementAndGet()
        return fd
    }

    /** Retry only a failed RAW import, before any dispatch owns the slot.
     * jobDone was joined before entry, so its upload cannot still be read by GPU.
     * Keep the plane pitch and full sensor origin: MHC samples beyond the crop.
     */
    private fun submitRaw(f: FrameSubmit, importFailure: Int = -VfVulkan.INPUT_IMPORT_FAILED, submit: (android.hardware.HardwareBuffer) -> Int): Int =
        rawImportFallback.submit(importFailure, { submit(f.hb) }) {
            val plane = f.image.planes[0]
            val bytes = Math.multiplyExact(plane.rowStride, f.image.height)
            val src = plane.buffer.duplicate().apply { rewind() }.slice()
            val required = (f.image.height - 1L) * plane.rowStride + f.image.width * 2L
            check(src.isDirect && src.remaining() >= required) { "RAW plane too short for upload" }
            // Stage 3: copy only the rows the shaders can read. The crop origin/dims bound every
            // tap (mhcyuv mirrors within the crop, taps reach +-2px), so rows past the crop
            // bottom plus margin are never read — skip their memcpy. Staging keeps full geometry.
            val copyBytes = planeUploadCopyBytes(plane.rowStride, f.image.height, f.crop.top, f.crop.height)
            if (!rawGpuCopyOff) {
                val copy = copyRawOnGpu(f, src, copyBytes, bytes)
                if (copy != null) return@submit submit(copy)
            }
            if (!rawStageOff) {
                // Tier 1 tries the zero-copy import; it latches off natively after one refusal.
                val tier = VfVulkan.stageRawInputNative(f.hb, src, minOf(copyBytes, src.remaining()),
                    src.remaining(), f.slotIndex, allowHost = true)
                if (tier > 0) {
                    if (tier != rawStageTier) {
                        Log.w(TAG, "RAW GPU import unavailable; staging tier $tier (" +
                            (if (tier == 1) "zero-copy plane import" else "mapped parallel copy") +
                            ") slot=${f.slotIndex} copyBytes=$copyBytes of $bytes")
                        rawStageTier = tier
                    }
                    if (tier == 1) rawStageHost = true
                    return@submit submit(f.hb)
                }
                Log.w(TAG, "RAW staging failed ($tier); BLOB plane upload")
                rawStageOff = true
            }
            var staging = f.s.rawUpload
            if (staging == null) {
                Log.w(TAG, "RAW GPU import unavailable; using RAW plane upload slot=${f.slotIndex} " +
                    "copyBytes=$copyBytes of $bytes")
                staging = HardwareBufferRef(android.hardware.HardwareBuffer.create(
                    bytes, 1, android.hardware.HardwareBuffer.BLOB, 1,
                    android.hardware.HardwareBuffer.USAGE_CPU_WRITE_OFTEN or
                        android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER))
                f.s.rawUpload = staging
            }
            check(staging.buffer.width == bytes) { "RAW upload geometry changed during recording" }
            // Camera2 may omit padding after the final row. Shaders only read active pixels.
            check(VfEglImport.blitBytesToBlob(staging.buffer, src, minOf(copyBytes, src.remaining())) == 0) {
                "RAW plane upload failed"
            }
            submit(staging.buffer)
        }

    /** The camera rows in this slot's BLOB, copied by the GPU; null = not on this phone, the CPU copies from here on. */
    private fun copyRawOnGpu(f: FrameSubmit, src: java.nio.ByteBuffer, copyBytes: Int, bytes: Int): android.hardware.HardwareBuffer? {
        val why = try {
            val blob = (f.s.rawUpload ?: HardwareBufferRef(android.hardware.HardwareBuffer.create(
                bytes, 1, android.hardware.HardwareBuffer.BLOB, 1,
                android.hardware.HardwareBuffer.USAGE_CPU_READ_RARELY or
                    android.hardware.HardwareBuffer.USAGE_CPU_WRITE_OFTEN or
                    android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER)).also { f.s.rawUpload = it }).buffer
            val copied = minOf(copyBytes, src.remaining())
            val rc = VfEglImport.copyRawOnGpu(f.hb, blob, copied, bytes)
            if (rc != 0) "refused ($rc)"
            else if (rawGpuCopyChecks > 0 && !VfEglImport.blobEquals(blob, src, copied)) "differs from the CPU's reading"
            else {
                if (rawGpuCopyChecks > 0 && --rawGpuCopyChecks == 0) Log.i(TAG, "RAW copied by the GPU, verified: $copied bytes")
                return blob
            }
        } catch (e: Exception) { e.toString() }
        Log.w(TAG, "RAW copy on the GPU not possible here: $why")
        try { VfEglImport.closeRawCopier() } catch (_: Exception) {}
        rawGpuCopyOff = true
        return null
    }

    /** processFrame branch: fused MHC+grade, one dispatch (the record path). Returns the final sync fd, or null on a counted drop. */
    private fun submitFused(f: FrameSubmit): Int? {
        val hb = f.hb; val p010Buf = f.p010Buf; val crop = f.crop; val pitch = f.pitch
        val levels = f.levels; val white = f.white; val result = f.result; val strides = f.strides
        val slotIndex = f.slotIndex; val shadeD = f.shadeD; val shadeG = f.shadeG; val s = f.s
        val expW = f.expW; val expH = f.expH
        val (miparams, mfparams) = VfMhc.packMhc(
            crop.width, crop.height, crop.left, crop.top, channels, pitch, levels, white
        )
        val (gidims, gfparams) = VfVideoGrade.packGrade(
            intArrayOf(width, height), wbGains(result), takeCcm(result), frameExposureEv, false,
            saturation = saturation, profile = sessionProfile, vibrance = vibrance, brilliance = brilliance, tone = tone
        )
        val fd = submitRaw(f) { input ->
            VfVideoGrade.fusedYuvSubmitNative(
                input, p010Buf, miparams, mfparams, gidims, gfparams, strides, slotIndex,
                shadeD, shadeG
            )
        }
        if (fd < 0) {
            if (fd == -20) error("P010 staging layout mismatch (see logcat); aborting take")
            Log.w(TAG, "fused submit failed ($fd); dropping frame")
            dropped.incrementAndGet()
            return null
        }
        fusedCount.incrementAndGet()
        return fd
    }

    /** Returns a completion fd, or -1 for an already completed GPU batch. */
    /** processFrame branch: superpixel export + grade-YUV (session fallback). Returns the final sync fd, or null on a counted drop. */
    private fun submitSuperpixel(f: FrameSubmit): Int? {
        val hb = f.hb; val p010Buf = f.p010Buf; val crop = f.crop; val pitch = f.pitch
        val levels = f.levels; val white = f.white; val result = f.result; val strides = f.strides
        val slotIndex = f.slotIndex; val shadeD = f.shadeD; val shadeG = f.shadeG; val s = f.s
        val expW = f.expW; val expH = f.expH
        val expBuf = s.export?.buffer
        if (expBuf == null) {
            Log.w(TAG, "export slot missing; dropping frame")
            dropped.incrementAndGet()
            return null
        }
        val (iparams, fparams) = VfVulkan.packParams(
            channels, crop.left, crop.top, expW, expH, sessionStep, pitch, levels, white
        )
        val computeRc = submitRaw(f, VfVulkan.INPUT_IMPORT_FAILED) { input ->
            VfVulkan.computeSubmitNative(input, expBuf, iparams, fparams, slotIndex, shadeD, shadeG)
        }
        if (computeRc != VfVulkan.OK) {
            Log.w(TAG, "compute submit failed (rc=$computeRc); dropping frame")
            dropped.incrementAndGet()
            return null
        }
        val (gidims, gfparams) = VfVideoGrade.packGrade(
            intArrayOf(width, height), wbGains(result), takeCcm(result), frameExposureEv, false,
            saturation = saturation, profile = sessionProfile, vibrance = vibrance, brilliance = brilliance, tone = tone
        )
        val fd = VfVideoGrade.gradeYuvSubmitNative(
            expBuf, p010Buf, gidims, intArrayOf(expW, expH), gfparams, strides, slotIndex, 0
        )
        if (fd == -20) {
            error("P010 staging layout mismatch (see logcat); aborting take")
        }
        if (fd < 0) {
            Log.w(TAG, "grade-yuv submit failed ($fd); dropping frame")
            dropped.incrementAndGet()
            return null
        }
        return fd
    }

    private fun memoryInfo() = android.app.ActivityManager.MemoryInfo().also {
        appContext.getSystemService(android.app.ActivityManager::class.java)?.getMemoryInfo(it)
    }

    /** Memory above the system's own low-memory line (0 when unknown). */
    private fun spareMemoryBytes(): Long = try {
        memoryInfo().let { (it.availMem - it.threshold).coerceAtLeast(0L) }
    } catch (_: Exception) { 0L }

    private fun isLowRam(): Boolean = try {
        appContext.getSystemService(android.app.ActivityManager::class.java)?.isLowRamDevice ?: true
    } catch (_: Exception) { true }

    private fun debugProp(name: String): String? = try {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java).invoke(null, name) as? String
    } catch (_: Throwable) { null }

    private fun monitorAllFramesProp(): Boolean = debugProp("debug.rawlens.rec_monitor_all") == "1"

    /**
     * Monitor preview for one graded frame (camera thread): a tiny
     * P010->RGBA8 dispatch, same-queue ordered behind the encode
     * submit above (FIFO carries the P010 write->read dependency, no
     * extra sync), then hand the buffer + completion fd to the monitor
     * view. Best-effort on every axis: detached/busy worker, busy
     * slot, or submit failure only skips the monitor frame (counted),
     * the encode already queued is unaffected. Never throws.
     */
    private fun submitPreview(s: Slot, slotIndex: Int,
        source: android.hardware.HardwareBuffer? = null, sourceStrides: IntArray? = null): Int {
        if (!previewEnabled || monitoringSuspended) return -1
        // Camera thread only: no sync needed on the tick.
        val showEvery = (if (monitorEveryOther) 2 else 1) * pressure.level.showEvery
        if (showEvery > 1 && monitorTick++ % showEvery != 0L) {
            monitorThrottled.incrementAndGet()
            return -1
        }
        // This frame's latch once replaced (counted down here if the
        // offer never takes it; countDown is idempotent, so a racing
        // view release double-counts harmlessly).
        var mine: CountDownLatch? = null
        try {
            val view = previewView
            val previewBuf = s.preview?.buffer
            if (view == null || previewBuf == null) {
                previewSkipped.incrementAndGet()
                return -1
            }
            // Idle worker + released slot, else skip: the monitor is
            // latest-only, catching up is pointless.
            if (!view.isPreviewActive || !view.isIdleForOffer()) {
                previewSkipped.incrementAndGet()
                return -1
            }
            if (s.previewDone.count > 0L) {
                previewSkipped.incrementAndGet()
                return -1
            }
            val latch = CountDownLatch(1)
            s.previewDone = latch
            mine = latch
            val pfd = VfRecordPreview.previewSubmitNative(
                source ?: s.p010!!.buffer, previewBuf,
                intArrayOf(previewWidth, previewHeight),
                intArrayOf(width, height),
                sourceStrides ?: ownStrides(),
                previewBox, slotIndex
            )
            if (pfd < 0) {
                latch.countDown()
                previewSkipped.incrementAndGet()
                if (!previewErrorLogged) {
                    previewErrorLogged = true
                    Log.w(TAG, "preview submit failed ($pfd); monitor skipping (encode unaffected)")
                }
                return -1
            }
            // The encoder must not recycle a writer buffer until the preview
            // dispatch has finished reading it. The view owns the original fd.
            val encoderFd = if (source != null) android.os.ParcelFileDescriptor.fromFd(pfd).detachFd() else -1
            view.offerPreview(previewBuf, pfd, previewRotation, previewMirrored) {
                latch.countDown()
            }
            previewCount.incrementAndGet()
            return encoderFd
        } catch (e: Exception) {
            // Paranoia only (offerPreview is contractually non-throwing):
            // never break the encode for the monitor. No fd cleanup here
            // by design: a double-close could hit a recycled fd number,
            // while a leaked fd on an impossible path is harmless.
            try {
                mine?.countDown()
            } catch (_: Exception) {
            }
            Log.w(TAG, "preview failed (${e.message}); monitor skipping")
            previewSkipped.incrementAndGet()
        }
        return -1
    }

    /**
     * Codec input layout (plane metadata, CPU-visible) for the copy
     * destination size. Strides are session-stable; read once.
     */
    private fun discoverCodecStrides(image: Image) {
        val planes = image.planes
        require(planes.size >= 3) { "codec input is not P010" }
        val yStride = planes[0].rowStride
        require(yStride > 0 && planes[1].rowStride > 0 && planes[2].rowStride > 0) { "bad codec strides" }
        uvStrideB = planes[1].rowStride
        vStrideB = planes[2].rowStride
        yPxStrideB = planes[0].pixelStride
        uvPxStrideB = planes[1].pixelStride
        vPxStrideB = planes[2].pixelStride
        yStrideB = yStride // last: publishes the layout
        // Flexible-YUV U/V are comps of ONE interleaved plane (pxStride 4,
        // V base = U base + 2 — visible as remaining differing by 2), not
        // two planes: Y+U+V double-counts chroma. Queue size comes from
        // the input capacity (see processCopyJob), never from strides.
        val uRem = planes[1].buffer.remaining()
        val vRem = planes[2].buffer.remaining()
        Log.i(TAG, "codec P010 yStride=$yStrideB(${yPxStrideB}Bpx) " +
            "uStride=$uvStrideB(${uvPxStrideB}Bpx) vStride=$vStrideB(${vPxStrideB}Bpx) " +
            "nplanes=${planes.size} uRem=$uRem vRem=$vRem")
    }

    /**
     * Copy worker: fence-wait + P010 copy + codec queue on a dedicated
     * thread, ~100ms behind the camera thread (3 slots). The camera
     * thread only joins (normally instant: the worker finished ~80ms
     * ago) + submits (~5ms), so copy spikes (DRAM contention, measured
     * to 41ms) and fence waits absorb into slot slack instead of blowing
     * the 33ms frame. Jobs are FIFO: pts stay monotonic by construction.
     * Ownership: the fd travels BY VALUE in the job and closes exactly
     * once in the job finally; slot fields stay camera-owned. The RAW
     * camera lease travels the same way: the GPU reads the zero-copy
     * RAW import asynchronously, so the Image must stay open until the
     * submit fence signals — closing at submit time lets the HAL recycle
     * the buffer mid-dispatch (mid-frame tear under pool pressure).
     */
    private data class CopyJob(
        val p010: HardwareBufferRef,
        val fd: Int,
        val ptsUs: Long,
        val done: CountDownLatch,
        /** Submit order (0-based contiguous): the queue gate keys on this. */
        val seq: Long,
        /** Sensor timestamp (boot-time ns) for the stab frame table. */
        val sensorTsNs: Long,
        /** RAW Image lease: close on GPU completion (idempotent). */
        val rawLease: AutoCloseable,
        /** Convert target + twin slot for the 8-bit path (null otherwise). */
        val rgb8: HardwareBufferRef? = null,
        val slot: Int = 0,
        /** True only when GPU completion has already been established. */
        val gpuComplete: Boolean = false,
        val writerImage: Image? = null,
        var retainGpuResources: Boolean = false,
        /** Live stabilization, look-ahead filling: wait for the GPU, return the RAW, encode nothing. */
        val noOutput: Boolean = false,
    )

    /** A filled codec input awaiting its ordered turn at queueInputBuffer. */
    private class ReadyQueue(
        val inIdx: Int,
        val image: android.media.Image?,
        val size: Int,
        /** Set on the ImageWriter path (inIdx is -1 there). Ownership transfers on queue. */
        val writerImage: android.media.Image? = null,
        /** APV take: encoded sample in a pooled buffer ([size] bytes). */
        val apvData: java.nio.ByteBuffer? = null,
    )

    private val copyQueue = LinkedBlockingQueue<CopyJob>()
    @Volatile private var copyPoisoned = false
    private var copyThread: Thread? = null
    private var copyThread2: Thread? = null
    /** Worker-side: first input dequeued (codec pool primed). */
    @Volatile private var codecPrimed = false
    /**
     * The camera has stopped and only finished frames are left. Live
     * stabilization hands over up to a second of them at once, faster than an
     * encoder takes them; nothing arrives any more, so wait instead of dropping.
     */
    @Volatile private var tailFlush = false
    private val outputGraceMs get() = if (tailFlush) 1_000L else 50L
    /**
     * Ordered queue gate for the two copy workers: copies run in
     * parallel, but queueInputBuffer retires strictly in submit order
     * (C2 silently discards out-of-order works). Guarded by [queueGate].
     */
    // Java monitor methods are needed for ordered worker handoff.
    @Suppress("PLATFORM_CLASS_MAPPED_TO_KOTLIN")
    private val queueGate = java.lang.Object()
    private var nextQueueSeq = 0L
    /** Held while a copy worker waits for a codec input buffer. */
    private val inputDequeueLock = Any()

    private fun startCopyWorker() {
        if (copyThread?.isAlive == true) return
        copyQueue.clear()
        copyPoisoned = false
        codecPrimed = false
        tailFlush = false
        nextQueueSeq = frameCounter
        val handler = Thread.UncaughtExceptionHandler { _, e ->
            Log.w(TAG, "copy worker died: ${e.message}")
        }
        // Two workers: each copy is ~25ms of DRAM moves (dest-write
        // bound), so one worker barely covers the 33ms period; two share
        // the queue and retire in order through the gate below.
        copyThread = Thread({ copyLoop() }, "EncodedVideoCopyA").apply {
            uncaughtExceptionHandler = handler
            start()
        }
        copyThread2 = Thread({ copyLoop() }, "EncodedVideoCopyB").apply {
            uncaughtExceptionHandler = handler
            start()
        }
    }

    /**
     * Drain the tail (every graded frame already has a job queued) and
     * stop the worker. Must run before EOS: the muxer must not close
     * while jobs still queue.
     */
    private fun stopCopyWorker() {
        // Both workers drain the pending jobs, then see the flag on
        // their next idle poll and exit (queues are null-hostile: no
        // poison). The queue gate keeps the drain in submit order.
        copyPoisoned = true
        try {
            copyThread?.join(if(gpuWriterMode || zeroCopyTake) 120_000 else 10_000)
        } catch (_: InterruptedException) {}
        try {
            copyThread2?.join(if(gpuWriterMode || zeroCopyTake) 120_000 else 10_000)
        } catch (_: InterruptedException) {}
        val stuck = copyThread?.isAlive == true || copyThread2?.isAlive == true
        if (stuck) Log.w(TAG, "copy worker stuck; tail frames lost")
        copyThread = null
        copyThread2 = null
        // Jobs nobody will run (enqueued after the workers left): release what
        // they own. With a stuck worker the queue is still its to drain.
        if (!stuck) {
            while (true) {
                val orphan = copyQueue.poll() ?: break
                Log.w(TAG, "copy job seq=${orphan.seq} arrived after the workers stopped; frame lost")
                dropped.incrementAndGet()
                // The GPU may still be reading the RAW import: prove completion
                // before the lease returns the buffer to the camera.
                if (orphan.fd >= 0) {
                    try { VfEglImport.awaitSyncFd(orphan.fd, 1_000) } catch (_: Exception) {}
                    if (slots[orphan.slot].fd == orphan.fd) slots[orphan.slot].fd = -1
                    try { VfEglImport.closeSyncFd(orphan.fd) } catch (_: Exception) {}
                }
                try { orphan.rawLease.close() } catch (_: Exception) {}
                try { orphan.writerImage?.close() } catch (_: Exception) {}
                if (orphan.writerImage != null) orphan.p010.close()
                orphan.done.countDown()
            }
        }
    }

    private fun copyLoop() {
        // Sustained feed thread: the camera thread joins each slot's copy job
        // (~19 ms of ~100 ms slot slack when healthy), so a worker exiled to
        // little cores under GPU/camera load stalls acquisition itself.
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
        while (true) {
            val job = try {
                copyQueue.poll(15, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                continue
            }
            if (job == null) {
                if (copyPoisoned && copyQueue.isEmpty()) return
                continue
            }
            // Copy phase (parallel across workers) then the ordered queue
            // gate (every job passes exactly once, in submit order: C2
            // silently discards out-of-order works). The slot releases as
            // soon as its copy lands — the queue may lag behind without
            // pinning the slot (it only touches the codec buffer).
            // Exception: the 8-bit path presents the slot's RGBA8 on the
            // gate thread, so the slot stays alive until the gate retires
            // the job (a reused slot would corrupt the present).
            var ready: ReadyQueue? = null
            try {
                ready = processCopyJob(job)
            } catch (e: Exception) {
                Log.w(TAG, "copy job failed", e)
                frameErrors.incrementAndGet()
                ready = null
            } finally {
                if (job.fd >= 0 && !job.retainGpuResources) {
                    // Clear the slot before releasing its latch: teardown must
                    // never close a stale fd number later reused by the codec.
                    if (slots[job.slot].fd == job.fd) slots[job.slot].fd = -1
                    try { VfEglImport.closeSyncFd(job.fd) } catch (_: Exception) {}
                }
                // Backstop: normally already released right after the
                // fence wait in processCopyJob (idempotent).
                if (!job.retainGpuResources) try { job.rawLease.close() } catch (_: Exception) {}
                if (job.writerImage != null && ready == null && !job.retainGpuResources) {
                    try { job.writerImage.close() } catch (_: Exception) {}
                }
                if (!eightBitMode || ready == null) job.done.countDown()
            }
            synchronized(queueGate) {
                while (job.seq != nextQueueSeq) queueGate.wait()
                try {
                    if (ready != null) queueReady(job, ready)
                } finally {
                    if (job.writerImage != null && !job.retainGpuResources) job.p010.close()
                    nextQueueSeq++
                    queueGate.notifyAll()
                    if (eightBitMode && ready != null) job.done.countDown()
                }
            }
        }
    }

    /**
     * Copy phase of one job (parallel across workers): wait the submit
     * fence, copy P010 staging into a fresh codec input, hand back a
     * [ReadyQueue] for the ordered gate (null = nothing to queue; the
     * gate still advances). Stalls here cost slot slack, not frames.
     * Starved pool drops the JOB's frame (already graded — counted in
     * framesDropped like any other loss).
     */
    /**
     * GPU fence wait shared by both input modes. False = wedge (counted
     * by the caller like any other loss).
     */
    private fun awaitGpuFence(job: CopyJob): Boolean {
        if (job.gpuComplete) {
            releaseRawStageHost(job, proven = true)
            try { job.rawLease.close() } catch (_: Exception) {}
            return true
        }
        // Fence wait = GPU queue time still outstanding when the worker
        // arrives (submit-to-signal minus travel): sustained high here
        // means the GPU, not the CPU, is the bottleneck.
        val fenceStartNs = android.os.SystemClock.elapsedRealtimeNanos()
        // Fused photo RCD keeps two frames in flight: completion can trail
        // submission by two GPU frames (>100 ms at 1440p/4K).
        // A timeout releases this job's RAW buffer and P010 slot (job finally),
        // so it must mean a wedged GPU, not a busy one: 100 ms was shorter than
        // an ordinary backlog (three slots in flight, GPU sharing with the UI),
        // and giving up then recycled buffers the dispatch was still using.
        // Waiting costs only slot slack; the camera thread sheds beyond it.
        if (!VfEglImport.awaitSyncFd(job.fd, if (job.writerImage != null) 30_000 else GPU_FENCE_TIMEOUT_MS)) {
            if (job.writerImage != null) {
                job.retainGpuResources=true
                // Preserve this fd/RAW lease/image/AHB across teardown; a later
                // take collects only jobs whose original fence proves completion.
                synchronized(retainedWriterJobs) { retainedWriterJobs.add(job) }
                if(slots[job.slot].fd==job.fd) slots[job.slot].fd=-1
                failRecording(IllegalStateException("Encoder writer GPU completion unproved; resources retained"))
            }
            // Unproved: the import stays until the slot's next stage idles the queue.
            releaseRawStageHost(job, proven = false)
            Log.w(TAG, "copy job: GPU fence failed or timed out")
            return false
        }
        val fenceWaitMs = (android.os.SystemClock.elapsedRealtimeNanos() - fenceStartNs) / 1e6f
        fenceWaitMsAvg = if (fenceWaitMsAvg == 0f) fenceWaitMs else fenceWaitMsAvg * 0.9f + fenceWaitMs * 0.1f
        if (fenceWaitMs > fenceWaitMsMax) fenceWaitMsMax = fenceWaitMs
        // RAW input lifetime: the signaled fence proves the dispatch
        // finished READING the sensor buffer, so return it to the HAL
        // pool NOW — before the 50ms dequeue grace and the ~25ms copy
        // widen pool pressure. Idempotent with the job-finally backstop.
        // A zero-copy staged plane is dropped first: its import must not outlive the mapping.
        releaseRawStageHost(job, proven = true)
        try { job.rawLease.close() } catch (_: Exception) {}
        return true
    }

    private fun releaseRawStageHost(job: CopyJob, proven: Boolean) {
        if (!rawStageHost) return
        try { VfVulkan.releaseRawStageHostNative(job.slot, proven) } catch (e: Exception) {
            Log.w(TAG, "RAW stage release failed", e)
        }
    }

    private fun processCopyJob(job: CopyJob): ReadyQueue? {
        // APV: the encode is queued on the GPU behind the job's own fence before
        // this worker waits for it, so it starts without a trip through the CPU.
        val early = submitApvEarly(job)
        val fenced = try { awaitGpuFence(job) } catch (e: Throwable) {
            if (early != null) apvEncoder?.finish(early.slot, null)
            throw e
        }
        if (early != null && !fenced) apvEncoder?.finish(early.slot, null)
        if (!fenced) {
            frameErrors.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        if (job.noOutput) return null
        if (job.writerImage != null) {
            logDiagnosticImage("gpu-writer-output", job, job.writerImage)
            zeroCopyFrames.incrementAndGet()
            return ReadyQueue(-1, null, 0, job.writerImage)
        }
        if (apvMode) return processApvJob(job, early)
        val diagnosticSource = if (!eightBitMode && !nv12Take) sampleDiagnosticStaging(job) else null
        if (writerMode) return processWriterCopyJob(job, diagnosticSource)
        if (eightBitMode) return processSdrCopyJob(job)
        val mc = codec
        if (mc == null) {
            dropped.incrementAndGet()
            return null
        }
        // Cold-start priming: C2 answers TRY_AGAIN while its input pool
        // comes up (~ms at take start), so the first jobs may wait; once
        // primed, dequeue is instant again. A 50ms grace past priming
        // absorbs transient pool pressure: during backlog bursts both
        // workers hold an input each (copy ~25ms + ordered-gate wait) while
        // the codec holds several more, briefly exceeding MTK's small pool
        // (measured starves on cool takes with a healthy drain). The wait
        // sits on the worker, off the camera thread, inside slot slack
        // (~100ms). A dry pool past the grace still means a wedged drain:
        // starve loudly (with the seq for correlation), don't paper over it.
        val inIdx = try {
            // One worker at a time: MediaCodec refuses a second waiting dequeue
            // and fails the first with it, which lost 2 frames per stabilized stop.
            synchronized(inputDequeueLock) {
                mc.dequeueInputBuffer(if (codecPrimed || tailFlush) outputGraceMs * 1_000L else 5_000L)
            }
        } catch (_: Exception) {
            -1
        }
        if (inIdx >= 0) codecPrimed = true
        if (inIdx < 0) {
            Log.w(TAG, "codec input dry past grace (seq=${job.seq}); starving frame")
            inputStarved.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        // Both copy workers can reach their first input together: one
        // discovers the layout under the lock, the other waits for it.
        val discover = yStrideB == 0
        var cap = 0
        if (discover) {
            // Capacity from the raw buffer BEFORE wrapping an image:
            // getInputBuffer() after getInputImage() orphans the MediaImage
            // on C2 (the next planes access throws "already closed",
            // killing the discovery frame + leaking its index). Order is
            // load-bearing; the stride probe below then owns the image.
            cap = try { mc.getInputBuffer(inIdx)?.capacity() ?: 0 } catch (_: Exception) { 0 }
            if (cap <= 0) {
                degradedFrames.incrementAndGet()
                return ReadyQueue(inIdx, null, 0)
            }
        }
        val inImage = try {
            mc.getInputImage(inIdx)
        } catch (_: Exception) {
            null
        }
        if (inImage == null) {
            degradedFrames.incrementAndGet()
            return ReadyQueue(inIdx, null, 0)
        }
        if (discover) {
            try {
                synchronized(layoutLock) {
                    if (yStrideB == 0) {
                        p010Size = cap
                        discoverCodecStrides(inImage)
                        Log.i(TAG, "codec input queue size=$p010Size (capacity, not Y+U+V)")
                    }
                }
            } catch (e: Exception) {
                degradedFrames.incrementAndGet()
                return ReadyQueue(inIdx, inImage, 0)
            }
        }
        val t0 = android.os.SystemClock.elapsedRealtimeNanos()
        val yPlane = inImage.planes[0].buffer
        val uPlane = inImage.planes[1].buffer
        val vPlane = inImage.planes[2].buffer
        val rc = VfEglImport.copyP010ToCodec(
            job.p010.buffer,
            yPlane, yStrideB, uPlane, uvStrideB, uvPxStrideB, vPlane, vStrideB, vPxStrideB,
            width, height, ourYStrideB, ourUvStrideB
        )
        val copyMs = (android.os.SystemClock.elapsedRealtimeNanos() - t0) / 1e6f
        copyMsAvg = if (copyMsAvg == 0f) copyMs else copyMsAvg * 0.9f + copyMs * 0.1f
        if (copyMs > copyMsMax) copyMsMax = copyMs
        if (rc != 0) {
            Log.w(TAG, "P010 copy rc=$rc; recycling empty input")
            degradedFrames.incrementAndGet()
            return ReadyQueue(inIdx, inImage, 0)
        }
        logDiagnosticImage("codec-after-copy", job, inImage, diagnosticSource)
        return ReadyQueue(inIdx, inImage, p010Size)
    }

    /** An encode already submitted behind the job's GPU fence. */
    private class ApvInFlight(val slot: Int, val qp: Int)

    private fun submitApv(enc: ApvVideoEncoder, job: CopyJob, qp: Int, waitFd: Int): Int = try {
        enc.submit(job.p010.buffer, ourYStrideB, if (chroma422) width * 2 else ourUvStrideB, qp, waitFd)
    } catch (e: Exception) {
        Log.w(TAG, "APV submit threw: ${e.message}")
        -3
    }

    /** Null = not an APV frame, or one that has to wait for the fence on the CPU. */
    private fun submitApvEarly(job: CopyJob): ApvInFlight? {
        val enc = apvEncoder ?: return null
        if (!ApvVideoEncoder.gpuFenceWait || job.gpuComplete || job.fd < 0 || job.noOutput || job.writerImage != null) return null
        val qp = apvRate?.nextQp() ?: apvQuality.qp
        val slot = submitApv(enc, job, qp, job.fd)
        return if (slot >= 0) ApvInFlight(slot, qp) else null
    }

    /** APV take: encode the P010 staging into a pooled sample buffer; its GPU fence has signalled. */
    private fun processApvJob(job: CopyJob, early: ApvInFlight?): ReadyQueue? {
        cfhdEncoder?.let { return processCfhdJob(job, it) }
        val enc = apvEncoder ?: return null
        val buf = apvPool.poll(outputGraceMs, TimeUnit.MILLISECONDS)
        if (buf == null) {
            Log.w(TAG, "APV output pool dry (seq=${job.seq}); starving frame")
            if (early != null) enc.finish(early.slot, null)
            inputStarved.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        val t0 = android.os.SystemClock.elapsedRealtimeNanos()
        buf.clear()
        val rate = apvRate
        val qp = early?.qp ?: rate?.nextQp() ?: apvQuality.qp
        val slot = early?.slot ?: submitApv(enc, job, qp, -1)
        val n = if (slot >= 0) enc.finish(slot, buf) else slot
        if (n > 0) rate?.onFrame(qp, n)
        val ms = (android.os.SystemClock.elapsedRealtimeNanos() - t0) / 1e6f
        copyMsAvg = if (copyMsAvg == 0f) ms else copyMsAvg * 0.9f + ms * 0.1f
        if (ms > copyMsMax) copyMsMax = ms
        if (n > 0) rate?.onEncodeTime(ms, dropped.get())
        logApvPerf(enc)
        if (n <= 0) {
            Log.w(TAG, "APV encode rc=$n (seq=${job.seq}); dropping frame")
            apvPool.offer(buf)
            degradedFrames.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        return ReadyQueue(-1, null, n, apvData = buf)
    }

    /** CineForm take: encode the fenced P210/P010 staging into a pooled sample buffer. */
    private fun processCfhdJob(job: CopyJob, enc: CfhdVideoEncoder): ReadyQueue? {
        val buf = apvPool.poll(outputGraceMs, TimeUnit.MILLISECONDS)
        if (buf == null) {
            Log.w(TAG, "CineForm output pool dry (seq=${job.seq}); starving frame")
            inputStarved.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        val t0 = android.os.SystemClock.elapsedRealtimeNanos()
        buf.clear()
        val n = try {
            // The staging slot is released as soon as the GPU has read it (the
            // camera thread waits on job.done to reuse it), not after the whole
            // encode: 3 slots no longer cap the take at slots / encode latency.
            enc.encode(job.p010.buffer, ourYStrideB, if (chroma422) width * 2 else ourUvStrideB, cfhdQuality, buf,
                job.done)
        } catch (e: Exception) {
            Log.w(TAG, "CineForm encode threw: ${e.message}")
            -3
        }
        val ms = (android.os.SystemClock.elapsedRealtimeNanos() - t0) / 1e6f
        copyMsAvg = if (copyMsAvg == 0f) ms else copyMsAvg * 0.9f + ms * 0.1f
        if (ms > copyMsMax) copyMsMax = ms
        logCfhdPerf(enc)
        if (n <= 0) {
            Log.w(TAG, "CineForm encode rc=$n (seq=${job.seq}); dropping frame")
            apvPool.offer(buf)
            degradedFrames.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        return ReadyQueue(-1, null, n, apvData = buf)
    }

    private fun logDiagnosticBuffer(stage: String, sequence: Long, buffer: android.hardware.HardwareBuffer) {
        val desc = VfEglImport.describeBuffer(buffer)
        Log.i(TAG, "EVdiag seq=$sequence stage=$stage ahb[width,height,stride,format,layers,usage]=" +
            (desc?.joinToString(",") ?: "unavailable"))
    }

    /** Called only after the job's GPU fence and before slot/encoder ownership transfers. */
    private fun sampleDiagnosticStaging(job: CopyJob): IntArray? {
        if (!EncodedVideoDiagnostics.shouldSample(job.seq)) return null
        return runCatching {
            val started = SystemClock.elapsedRealtimeNanos()
            logDiagnosticBuffer("linear-p010", job.seq, job.p010.buffer)
            val samples = VfEglImport.sampleLinearP010Grid(job.p010.buffer, width, height,
                EncodedVideoDiagnostics.COLUMNS, EncodedVideoDiagnostics.ROWS)
            Log.i(TAG, "EVdiag seq=${job.seq} stage=linear-p010 timestamp=${job.sensorTsNs} " +
                "size=${width}x$height grid=8x4 order=Y,U,V " +
                (samples?.let { EncodedVideoDiagnostics.describeP010(it) } ?: "samples=unavailable") +
                " sampleMs=${(SystemClock.elapsedRealtimeNanos() - started) / 1e6}")
            samples
        }.onFailure { Log.w(TAG, "EVdiag seq=${job.seq} stage=linear-p010 unavailable: ${it.message}") }.getOrNull()
    }

    private fun logDiagnosticImage(stage: String, job: CopyJob, image: Image, expected: IntArray? = null) {
        if (nv12Take || !EncodedVideoDiagnostics.shouldSample(job.seq)) return
        runCatching {
            val started = SystemClock.elapsedRealtimeNanos()
            runCatching { image.hardwareBuffer?.use { logDiagnosticBuffer(stage, job.seq, it) } }
                .onFailure { Log.i(TAG, "EVdiag seq=${job.seq} stage=$stage ahb=unavailable: ${it.message}") }
            val planes = image.planes.map { EncodedVideoDiagnostics.Plane(it.buffer, it.rowStride, it.pixelStride) }
            Log.i(TAG, "EVdiag seq=${job.seq} stage=$stage image=${image.width}x${image.height} " +
                "format=${image.format} crop=${image.cropRect} planes=" +
                planes.mapIndexed { i, plane -> "$i[${plane.describe()}]" }.joinToString(" "))
            val samples = EncodedVideoDiagnostics.p010(planes, width, height)
            Log.i(TAG, "EVdiag seq=${job.seq} stage=$stage timestamp=${job.sensorTsNs} grid=8x4 order=Y,U,V " +
                EncodedVideoDiagnostics.describeP010(samples) + " " +
                (expected?.let { EncodedVideoDiagnostics.compare(it, samples) } ?: "comparison=not-available") +
                " sampleMs=${(SystemClock.elapsedRealtimeNanos() - started) / 1e6}")
        }.onFailure { Log.w(TAG, "EVdiag seq=${job.seq} stage=$stage unavailable: ${it.message}") }
    }

    /** Bounded kernel wait on a convert/export fd; caller retains ownership. */
    private fun waitSyncFd(fd: Int, timeoutMs: Long = 100L): Boolean {
        return VfEglImport.awaitSyncFd(fd, timeoutMs.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt())
    }

    /**
     * Copy phase for the 8-bit SDR path: convert P010 staging to the
     * slot's full-res RGBA8 (same-queue FIFO ordered behind the grade),
     * then wait the convert fence. The EGL present happens on the gate
     * thread, which holds the slot until it is done (see copyLoop).
     */
    private fun processSdrCopyJob(job: CopyJob): ReadyQueue? {
        val rgb8 = job.rgb8
        if (rgb8 == null) {
            dropped.incrementAndGet()
            return null
        }
        val cfd = VfRgb8Convert.rgb8SubmitNative(
            job.p010.buffer, rgb8.buffer,
            intArrayOf(width, height), intArrayOf(width, height),
            intArrayOf(ourYStrideB, ourUvStrideB, width, height),
            job.slot
        )
        if (cfd < 0) {
            if (!sdrConvertFailed) {
                sdrConvertFailed = true
                Log.w(TAG, "rgb8 convert failed ($cfd); degrading frames")
            }
            degradedFrames.incrementAndGet()
            return null
        }
        if (!waitSyncFd(cfd)) {
            Log.w(TAG, "rgb8 convert wedge (seq=${job.seq}); starving frame")
            try { VfEglImport.closeSyncFd(cfd) } catch (_: Exception) {}
            inputStarved.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        try { VfEglImport.closeSyncFd(cfd) } catch (_: Exception) {}
        return ReadyQueue(-1, null, 0)
    }

    /**
     * EGL present of one converted RGBA8 frame into the encoder Surface.
     * Gate thread only (the EGL context lives here after setup unbinds
     * it). False = degraded frame, take continues.
     */
    private fun presentSdrFrame(rgb8: HardwareBufferRef, ptsNs: Long): Boolean {
        val e = sdrEgl ?: return false
        return try {
            // The gate rides whichever copy worker holds the in-order
            // job, so the presenting thread changes frame to frame.
            // Android EGL has no implicit context migration: a context
            // still current on the previous worker fails the next
            // makeCurrent with EGL_BAD_ACCESS, so bind around every
            // present and release immediately after.
            if (!e.makeCurrent()) return false
            sdrEglCurrent = true
            try {
                val image = VfEglImport.createEGLImage(rgb8.buffer)
                if (image == 0L) return false
                try {
                    if (VfEglImport.bindEGLImageToTexture2D(image, sdrTexture) !=
                        android.opengl.GLES20.GL_NO_ERROR
                    ) {
                        return false
                    }
                    android.opengl.GLES20.glViewport(0, 0, width, height)
                    android.opengl.GLES20.glUseProgram(sdrProgram)
                    android.opengl.GLES20.glActiveTexture(android.opengl.GLES20.GL_TEXTURE0)
                    android.opengl.GLES20.glBindTexture(android.opengl.GLES20.GL_TEXTURE_2D, sdrTexture)
                    android.opengl.GLES20.glUniform1i(
                        android.opengl.GLES20.glGetUniformLocation(sdrProgram, "uTex"), 0
                    )
                    sdrQuad?.let { GlBlit.drawQuad(sdrProgram, it) }
                    android.opengl.GLES20.glFinish()
                } finally {
                    VfEglImport.destroyEGLImage(image)
                }
                e.setPresentationTime(ptsNs)
                e.swap()
                true
            } finally {
                // Release the context so the next gate holder (possibly
                // the other worker) can bind cleanly.
                try { e.unbind() } catch (_: Exception) {}
                sdrEglCurrent = false
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun discoverWriterStrides(image: Image) {
        val planes = image.planes
        require(planes.size >= 3) { "writer input is not P010" }
        val yStride = planes[0].rowStride
        require(yStride > 0 && planes[1].rowStride > 0 && planes[2].rowStride > 0) { "bad writer strides" }
        wuvStrideB = planes[1].rowStride
        wvStrideB = planes[2].rowStride
        wyPxStrideB = planes[0].pixelStride
        wuvPxStrideB = planes[1].pixelStride
        wvPxStrideB = planes[2].pixelStride
        wyStrideB = yStride // last: publishes the layout
        val uRem = planes[1].buffer.remaining()
        val vRem = planes[2].buffer.remaining()
        Log.i(TAG, "writer P010 yStride=$wyStrideB(${wyPxStrideB}Bpx) " +
            "uStride=$wuvStrideB(${wuvPxStrideB}Bpx) vStride=$wvStrideB(${wvPxStrideB}Bpx) " +
            "nplanes=${planes.size} uRem=$uRem vRem=$vRem")
    }

    /**
     * Copy phase for the ImageWriter path (Surface-only encoders): dequeue
     * a P010 writer image, copy P010 staging into its planes, hand it to
     * the ordered gate. A dry writer pool starves the frame exactly like a
     * dry codec pool on the direct path. Close (not queue) returns a
     * failed image to the pool.
     */
    private fun processWriterCopyJob(job: CopyJob, diagnosticSource: IntArray?): ReadyQueue? {
        val writer = imageWriter
        if (writer == null) {
            dropped.incrementAndGet()
            return null
        }
        val wImage = try {
            writer.dequeueInputImage().also { if (Build.VERSION.SDK_INT >= 33) EncoderTarget.tagged(it, fullRangeSpace()) }
        } catch (_: Exception) {
            Log.w(TAG, "writer pool dry (seq=${job.seq}); starving frame")
            inputStarved.incrementAndGet()
            dropped.incrementAndGet()
            return null
        }
        if (wyStrideB == 0) {
            try {
                synchronized(layoutLock) { if (wyStrideB == 0) discoverWriterStrides(wImage) }
            } catch (e: Exception) {
                degradedFrames.incrementAndGet()
                try { wImage.close() } catch (_: Exception) {}
                return null
            }
        }
        val t0 = android.os.SystemClock.elapsedRealtimeNanos()
        val rc = if (nv12Take) VfEglImport.copyNv12ToCodec(
            job.p010.buffer,
            wImage.planes[0].buffer, wyStrideB,
            wImage.planes[1].buffer, wuvStrideB, wuvPxStrideB,
            wImage.planes[2].buffer, wvStrideB, wvPxStrideB,
            width, height
        ) else VfEglImport.copyP010ToCodec(
            job.p010.buffer,
            wImage.planes[0].buffer, wyStrideB,
            wImage.planes[1].buffer, wuvStrideB, wuvPxStrideB,
            wImage.planes[2].buffer, wvStrideB, wvPxStrideB,
            width, height, ourYStrideB, ourUvStrideB
        )
        val copyMs = (android.os.SystemClock.elapsedRealtimeNanos() - t0) / 1e6f
        copyMsAvg = if (copyMsAvg == 0f) copyMs else copyMsAvg * 0.9f + copyMs * 0.1f
        if (copyMs > copyMsMax) copyMsMax = copyMs
        if (rc != 0) {
            Log.w(TAG, "writer P010 copy rc=$rc; recycling image")
            degradedFrames.incrementAndGet()
            try { wImage.close() } catch (_: Exception) {}
            return null
        }
        logDiagnosticImage("writer-after-copy", job, wImage, diagnosticSource)
        return ReadyQueue(-1, null, 0, wImage)
    }

    /**
     * Ordered retire of one filled input (inside the queue gate: strictly
     * in submit order). Owns the monotonic guard, the queue call and the
     * image close. Gate thread only (either worker, serialized).
     */
    private fun queueReady(job: CopyJob, ready: ReadyQueue) {
        // Monotonicity guard: C2 silently discards late works, so a
        // backward step here wedges the take — never let one pass quiet.
        if (job.ptsUs <= lastQueuedPts && queues > 0) {
            Log.w(TAG, "queued pts non-monotonic n=$queues pts=${job.ptsUs} last=$lastQueuedPts")
        }
        lastQueuedPts = job.ptsUs
        queues++
        // 8-bit SDR path: present the converted RGBA8 to the encoder
        // Surface (frames enter the encoder via swap, PTS via present
        // time). Gate thread only; the slot stays alive until here.
        if (eightBitMode) {
            var queuedOk = false
            try {
                val rgb8 = job.rgb8 ?: error("rgb8 gone")
                queuedOk = presentSdrFrame(rgb8, job.ptsUs * 1_000L)
                if (!queuedOk) {
                    Log.w(TAG, "sdr present failed (seq=${job.seq})")
                    degradedFrames.incrementAndGet()
                }
            } catch (e: Exception) {
                Log.w(TAG, "sdr present failed: ${e.message}")
                degradedFrames.incrementAndGet()
            }
            noteQueuedOk(job, queuedOk)
            return
        }
        // APV: the sample is already encoded; hand it to the drain in order.
        val apvData = ready.apvData
        if (apvData != null) {
            apvSamples.add(ApvSample(apvData, ready.size, job.ptsUs))
            noteQueuedOk(job, true)
            return
        }
        // ImageWriter path: timestamp + queue transfers ownership to the
        // writer (never close after a successful queue); close returns a
        // failed image to the pool.
        val wImage = ready.writerImage
        if (wImage != null) {
            var queuedOk = false
            try {
                wImage.timestamp = job.ptsUs * 1_000L
                (imageWriter ?: error("writer gone")).queueInputImage(wImage)
                queuedOk = true
            } catch (e: Exception) {
                Log.w(TAG, "writer queue failed: ${e.message}")
                try { wImage.close() } catch (_: Exception) {}
                degradedFrames.incrementAndGet()
            }
            noteQueuedOk(job, queuedOk)
            return
        }
        val mc = codec
        if (mc == null) {
            degradedFrames.incrementAndGet()
            try { ready.image?.close() } catch (_: Exception) {}
            return
        }
        // queuedOk = a frame the encoder will emit. An empty input (failed
        // copy, or the recycle below) only returns the buffer to the pool and
        // yields no sample: counting it put an extra row in the stab frame
        // table, shifting every later frame's gyro match by one.
        var queuedOk = false
        try {
            mc.queueInputBuffer(ready.inIdx, 0, ready.size, job.ptsUs, 0)
            queuedOk = ready.size > 0
        } catch (e: Exception) {
            Log.w(TAG, "input queue failed: ${e.message}")
            // A failed queue does NOT recycle the index: re-queue empty so
            // the buffer returns to the pool instead of dying here (a dry
            // pool wedges the whole take with inputStarved).
            try {
                mc.queueInputBuffer(ready.inIdx, 0, 0, job.ptsUs, 0)
            } catch (_: Exception) {}
            degradedFrames.incrementAndGet()
        } finally {
            try { ready.image?.close() } catch (_: Exception) {}
        }
        noteQueuedOk(job, queuedOk)
    }

    /**
     * Shared gate bookkeeping for every input mode: stab frame table
     * (exactly the queued frames, in mux order — the gate serializes
     * this, so the plain list append is race-free) and the
     * encode-latency arm (the drain matches outputs by PTS).
     */
    private fun noteQueuedOk(job: CopyJob, queuedOk: Boolean) {
        if (queuedOk) photoRcdTrace?.record(4, job.sensorTsNs, job.seq, job.ptsUs)
        if (queuedOk && stabTableArmed) stabFrameTs.add(job.sensorTsNs)
        if (queuedOk) {
            synchronized(queuedPtsLock) {
                queuedPtsNs[job.ptsUs] = android.os.SystemClock.elapsedRealtimeNanos()
                while (queuedPtsNs.size > 128) {
                    val eldest = queuedPtsNs.keys.iterator()
                    if (!eldest.hasNext()) break
                    eldest.next()
                    eldest.remove()
                }
            }
        }
    }

    /**
     * Per-frame lens-shading snapshot: the HAL gain map from this frame's
     * result (exact or stale — same object that feeds WB/CCM), validated
     * once and cached by content key (the map is session-static, so the
     * steady state is a pointer return). A missing/invalid map keeps the
     * previous take state (usually null = unshaded frame 1, then armed).
     * Camera thread only.
     */
    private fun snapshotShading(result: CaptureResult?): Pair<IntArray?, ShortArray?> {
        if (!correctShading) return null to null
        val c = chars ?: return shadeDims to shadeGains
        val map = try {
            result?.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
        } catch (_: Exception) {
            null
        } ?: return shadeDims to shadeGains
        val rows = map.rowCount
        val cols = map.columnCount
        if (rows <= 0 || cols <= 0) return shadeDims to shadeGains
        val gains = FloatArray(map.gainFactorCount)
        map.copyGainFactors(gains, 0)
                LensShadingStrength.apply(gains)
        val key = VfGpuImport.lensContentKey(cols, rows, gains)
        if (key == shadeKey && shadeDims != null && shadeGains != null) {
            return shadeDims to shadeGains
        }
        val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val size = rawSize
        // The map covers the full sensor area, the frame starts further down.
        val rowShift = sensorMode?.sensorTop ?: 0
        val colShift = sensorMode?.sensorLeft ?: 0
        val packed = packShading(
            rows, cols,
            (active?.left ?: 0) - colShift, (active?.top ?: 0) - rowShift,
            (active?.right ?: (size?.width ?: 0)) - colShift, (active?.bottom ?: (size?.height ?: 0)) - rowShift,
            gains
        )
        if (packed == null) {
            if (!shadeLogged) {
                shadeLogged = true
                Log.w(TAG, "lens-shading map ${cols}x$rows rejected (shape/content); take runs unshaded")
            }
            return shadeDims to shadeGains
        }
        brightnessLens = if (brightness == null) null else runCatching {
            LensShadingModel(rows, cols, gains, IntRectSnapshot(packed.first[2], packed.first[3], packed.first[4], packed.first[5]))
        }.getOrNull()
        shadeKey = key
        shadeDims = packed.first
        shadeGains = packed.second
        // The HAL may adapt the map per frame (re-pack is correct); log
        // the arm once per take, not per change.
        if (!shadeLogged) {
            shadeLogged = true
            Log.i(TAG, "lens-shading live ${cols}x$rows active=${packed.first[2]},${packed.first[3]}..${packed.first[4]},${packed.first[5]}")
        }
        return shadeDims to shadeGains
    }

    /** Exact result preferred; fallback is past-only and at most one frame / 50 ms old. */
    private fun awaitResult(ts: Long): CaptureResult? {
        val match = captureResults.match(ts, if (validatePublicPhotoRcd) 0L else VideoResultWindow.maxAgeNanos(fps))
        if (match == null) resultMiss.incrementAndGet()
        else if (!match.exact) {
            staleResults.incrementAndGet()
            degradedFrames.incrementAndGet()
        }
        return match?.value
    }

    // ---- drain thread -> muxer ----

    /** Android-encoder APV S-Log3 take: colour fields say unspecified primaries/transfer (rawr parity). */
    private val apvLogPatch get() =
        videoCodec == VideoCodec.APV_ANDROID && outputProfile == EncodedVideoProfile.SLOG3
    private var apvLogScratch = ByteArray(0)
    private var apvLogWarned = false

    /** Patches the apvC record (csd-0) and drops the BT.709 colr keys for an APV LOG take. */
    private fun patchApvLogFormat(vf: MediaFormat) {
        val csd = vf.getByteBuffer("csd-0") ?: return
        val bytes = ByteArray(csd.remaining()).also { csd.duplicate().get(it) }
        val n = ApvColourPatch.patchConfigRecord(bytes)
        if (n == 0) Log.w(TAG, "APV LOG: apvC config record not rewritten")
        vf.setByteBuffer("csd-0", java.nio.ByteBuffer.wrap(bytes))
        // No colr box claiming BT.709 primaries/transfer: the bitstream says unspecified.
        vf.removeKey(MediaFormat.KEY_COLOR_STANDARD)
        vf.removeKey(MediaFormat.KEY_COLOR_TRANSFER)
        Log.i(TAG, "APV LOG colour: config entries rewritten=$n (unspecified primaries/transfer, BT.709 matrix)")
    }

    /** Copies one APV access unit (encoder buffers may be read-only), patches it, muxes the copy. */
    private fun writeApvLogSample(src: java.nio.ByteBuffer, info: MediaCodec.BufferInfo) {
        if (apvLogScratch.size < info.size) apvLogScratch = ByteArray(info.size + (info.size shr 3))
        val view = src.duplicate()
        view.position(info.offset).limit(info.offset + info.size)
        view.get(apvLogScratch, 0, info.size)
        if (ApvColourPatch.patchAccessUnit(apvLogScratch, info.size) == 0 && !apvLogWarned) {
            apvLogWarned = true
            Log.w(TAG, "APV LOG colour not rewritten (no frame header found)")
        }
        val copy = MediaCodec.BufferInfo().apply { set(0, info.size, info.presentationTimeUs, info.flags) }
        muxer?.writeSampleData(videoTrack, java.nio.ByteBuffer.wrap(apvLogScratch, 0, info.size), copy)
    }

    /** Starts the muxer once every required track format is known. */
    private fun maybeStartMuxer() {
        if (muxerStarted) return
        val vf = videoFormat ?: return
        if (!videoFormatHasCsd) return
        if (audioRequired && audioFormat == null) return
        val mux = muxer ?: return
        try {
            if (orientationHintDegrees != 0) mux.setOrientationHint(orientationHintDegrees)
            if (apvLogPatch) patchApvLogFormat(vf)
            videoTrack = mux.addTrack(vf)
            if (audioRequired) {
                audioTrack = mux.addTrack(audioFormat!!)
            }
            mux.start()
            muxerStarted = true
            Log.i(TAG, "muxer started: ${vf.getString(MediaFormat.KEY_MIME)} " +
                "${vf.getInteger(MediaFormat.KEY_WIDTH)}x${vf.getInteger(MediaFormat.KEY_HEIGHT)}" +
                (if (audioRequired) " +${if (uncompressedAudio) "pcm16" else "aac"} fmt=${audioFormat}" else ""))
        } catch (e: Exception) {
            Log.w(TAG, "muxer start failed: ${e.message}")
            failRecording(e)
        }
    }

    private fun writeAudioQueue() {
        if (!muxerStarted || audioTrack < 0) return
        var chunk = muxAudioQueue.poll()
        while (chunk != null) {
            try {
                // AAC packets are raw frames (csd lives in the track format), one per sample.
                if (chunk.data.remaining() > 0) {
                    val info = MediaCodec.BufferInfo()
                    info.set(0, chunk.data.remaining(), chunk.ptsUs, 0)
                    muxer?.writeSampleData(audioTrack, chunk.data, info)
                    audioOutBufs.incrementAndGet()
                }
            } catch (e: Exception) {
                Log.w(TAG, "audio write failed: ${e.message}")
                failRecording(e)
                break
            }
            chunk = muxAudioQueue.poll()
        }
    }

    private fun drainLoop() {
        // Sustained feed thread (encoder drain + muxer writes + audio ride here):
        // at default priority a little-core exile backs up encoder output,
        // then input slots, then drops frames. Same protection as the camera
        // and copy threads.
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
        if (apvMode) { apvDrainLoop(); return }
        val mc = codec ?: return
        val info = MediaCodec.BufferInfo()
        var outputEos = false
        while (draining.get() && SystemClock.elapsedRealtime() < drainDeadlineMs) {
            val now = SystemClock.elapsedRealtime()
            if (directOutput != null && now - lastStorageCheckMs >= 500L) {
                lastStorageCheckMs = now
                try {
                    if (directOutput!!.freeBytes() < RawVideoRecorder.STORAGE_RESERVE_BYTES) {
                        failRecording(java.io.IOException("Recording destination is full"))
                    }
                } catch (e: Exception) { failRecording(e) }
            }
            val idx = try {
                // Returns as soon as output exists; the timeout only bounds the
                // idle wake-up (audio rides this loop: 10 ms is well inside its
                // 256-chunk queue). 2 ms was 500 wake-ups a second for nothing.
                mc.dequeueOutputBuffer(info, 10_000)
            } catch (e: Exception) {
                Log.w(TAG, "drain dequeue failed: ${e.message}")
                // 10-bit HEVC that dies before any output (ASUS AI2202
                // c2.qti.hevc: P010 refused at start, ImageWriter P010 crashes
                // on the first frame): remember it so later takes go 8-bit.
                // A take that ends before the first picture (the camera refused its session, say)
                // cancels this wait too. That says nothing about the encoder.
                if (!EncoderMemory.encoderAtFault(e, draining.get(), graded.get())) break
                if (zeroCopyTake && outBufs.get() == 0) {
                    EncoderMemory.markFailed(appContext, ZeroCopyPlan.key(activeCodecName, nv12Take))
                    failRecording(IllegalStateException("The video encoder stopped; the next take uses the safer way"))
                } else if (!eightBitMode && outBufs.get() == 0) {
                    Hevc10Quirk.markHevc10Broken(appContext, activeCodecName)
                    hevc10FellBack = true
                    failRecording(IllegalStateException(
                        "This phone's HEVC encoder failed on 10-bit; next take records 8-bit HEVC"))
                }
                break
            }
            when {
                idx == MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
                idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    try {
                        videoFormat = mc.outputFormat
                        maybeStartMuxer()
                    } catch (e: Exception) {
                        Log.w(TAG, "video format failed: ${e.message}")
                        break
                    }
                }
                idx >= 0 -> {
                    try {
                        val config = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                        if (config && info.size > 0 && !videoFormatHasCsd) {
                            val data = checkNotNull(mc.getOutputBuffer(idx)).duplicate()
                            data.position(info.offset).limit(info.offset + info.size)
                            val csd = java.nio.ByteBuffer.allocate(info.size)
                            csd.put(data).flip()
                            val format = videoFormat ?: mc.outputFormat.also { videoFormat = it }
                            format.setByteBuffer("csd-0", csd)
                            maybeStartMuxer()
                        }
                        if (info.size > 0 && !config && muxerStarted && videoTrack >= 0) {
                            val w0 = android.os.SystemClock.elapsedRealtimeNanos()
                            if (apvLogPatch) {
                                writeApvLogSample(mc.getOutputBuffer(idx)!!, info)
                            } else {
                                muxer?.writeSampleData(videoTrack, mc.getOutputBuffer(idx)!!, info)
                            }
                            val w1 = android.os.SystemClock.elapsedRealtimeNanos()
                            recordMuxedSample(w1)
                            val writeMs = (w1 - w0) / 1e6f
                            muxWriteMsAvg = if (muxWriteMsAvg == 0f) writeMs
                            else muxWriteMsAvg * 0.9f + writeMs * 0.1f
                            photoRcdTrace?.record(5, identity = info.presentationTimeUs, value = info.size.toLong())
                            outBytes.addAndGet(info.size.toLong())
                        }
                        // Encode latency: queue -> drained output by PTS.
                        val queuedAt = synchronized(queuedPtsLock) { queuedPtsNs.remove(info.presentationTimeUs) }
                        if (queuedAt != null) {
                            val latMs = (android.os.SystemClock.elapsedRealtimeNanos() - queuedAt) / 1e6f
                            encLatencyMsAvg = if (encLatencyMsAvg == 0f) latMs
                            else encLatencyMsAvg * 0.9f + latMs * 0.1f
                        }
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                            outputEos = true
                            mc.releaseOutputBuffer(idx, false)
                            break
                        }
                        mc.releaseOutputBuffer(idx, false)
                    } catch (e: Exception) {
                        Log.w(TAG, "drain failed: ${e.message}")
                        failRecording(e)
                        try { mc.releaseOutputBuffer(idx, false) } catch (_: Exception) {}
                    }
                }
            }
            writeAudioQueue()
        }
        if (!outputEos && drainDeadlineMs != Long.MAX_VALUE) {
            Log.w(TAG, "encoder stopped without output EOS; saved samples=${outBufs.get()}")
        }
        try {
            writeAudioQueue()
        } finally {
            eosSeen.countDown()
        }
    }

    /** APV drain: ordered encoded samples -> muxer (every sample a sync sample), plus audio. */
    private fun apvDrainLoop() {
        maybeStartMuxer()
        val info = MediaCodec.BufferInfo()
        var outputEos = false
        try {
            while (SystemClock.elapsedRealtime() < drainDeadlineMs) {
                val now = SystemClock.elapsedRealtime()
                if (directOutput != null && now - lastStorageCheckMs >= 500L) {
                    lastStorageCheckMs = now
                    try {
                        if (directOutput!!.freeBytes() < RawVideoRecorder.STORAGE_RESERVE_BYTES) {
                            failRecording(java.io.IOException("Recording destination is full"))
                        }
                    } catch (e: Exception) { failRecording(e) }
                }
                if (!muxerStarted) maybeStartMuxer()
                val sample = apvSamples.poll(10L, TimeUnit.MILLISECONDS)
                if (sample === apvEos) { outputEos = true; break }
                if (sample != null) {
                    val data = checkNotNull(sample.data)
                    try {
                        if (muxerStarted && videoTrack >= 0) {
                            info.set(0, sample.size, sample.ptsUs, MediaCodec.BUFFER_FLAG_KEY_FRAME)
                            val w0 = android.os.SystemClock.elapsedRealtimeNanos()
                            data.position(0); data.limit(sample.size)
                            muxer?.writeSampleData(videoTrack, data, info)
                            val w1 = android.os.SystemClock.elapsedRealtimeNanos()
                            recordMuxedSample(w1)
                            val writeMs = (w1 - w0) / 1e6f
                            muxWriteMsAvg = if (muxWriteMsAvg == 0f) writeMs else muxWriteMsAvg * 0.9f + writeMs * 0.1f
                            outBytes.addAndGet(sample.size.toLong())
                        } else {
                            Log.w(TAG, "APV sample before muxer start; dropped pts=${sample.ptsUs}")
                            dropped.incrementAndGet()
                        }
                        val queuedAt = synchronized(queuedPtsLock) { queuedPtsNs.remove(sample.ptsUs) }
                        if (queuedAt != null) {
                            val latMs = (android.os.SystemClock.elapsedRealtimeNanos() - queuedAt) / 1e6f
                            encLatencyMsAvg = if (encLatencyMsAvg == 0f) latMs else encLatencyMsAvg * 0.9f + latMs * 0.1f
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "APV mux failed: ${e.message}")
                        failRecording(e)
                    } finally {
                        apvPool.offer(data)
                    }
                } else if (!draining.get()) break
                writeAudioQueue()
            }
            if (!outputEos && drainDeadlineMs != Long.MAX_VALUE) {
                Log.w(TAG, "APV drain stopped without EOS; saved samples=${outBufs.get()}")
            }
            apvEncoder?.times()?.let { Log.i(TAG, "APV encoder gpu=%.2fms wall=%.2fms".format(it[0], it[1])) }
            cfhdEncoder?.times()?.let { Log.i(TAG, "CineForm encoder gpu=%.2fms wall=%.2fms".format(it[0], it[1])) }
            writeAudioQueue()
        } finally {
            eosSeen.countDown()
        }
    }

    // ---- camera plumbing (mirrors RawVideoRecorder session shape) ----

    private val videoRoute: VideoCameraRoute by lazy {
        requireNotNull(resolveVideoCameraRoute(cameraManager, cameraId)) {
            "Video camera route $cameraId is unavailable"
        }
    }

    private fun openCamera(handler: Handler): CameraDevice {
        val latch = CountDownLatch(1)
        var opened: CameraDevice? = null
        var error: String? = null
        PackageSpoof.cameraManager(appContext, cameraManager).openCamera(videoRoute.openCameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(d: CameraDevice) {
                opened = d
                latch.countDown()
            }

            override fun onDisconnected(d: CameraDevice) {
                error = "disconnected"
                latch.countDown()
            }

            override fun onError(d: CameraDevice, code: Int) {
                error = "error=$code"
                latch.countDown()
            }
        }, handler)
        check(latch.await(10, TimeUnit.SECONDS)) { "Camera open timed out" }
        if (opened == null) throw IllegalStateException("Camera open failed: $error")
        return opened
    }

    private fun createSession(handler: Handler): CameraCaptureSession {
        val latch = CountDownLatch(1)
        var configured: CameraCaptureSession? = null
        var error: String? = null
        val r = reader!!
        val config = if (Build.VERSION.SDK_INT >= 28) {
            SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                listOf(videoRoute.bind(OutputConfiguration(sensorRun?.cameraSurface(r) ?: r.surface))) + listOfNotNull(sensorPreview?.surface?.let { videoRoute.bind(OutputConfiguration(it)) }),
                java.util.concurrent.Executor { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        configured = s
                        latch.countDown()
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        error = "configureFailed"
                        latch.countDown()
                    }
                }
            )
        } else {
            @Suppress("DEPRECATION")
            device!!.createCaptureSession(
                listOf(r.surface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        configured = s
                        latch.countDown()
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        error = "configureFailed"
                        latch.countDown()
                    }
                },
                handler
            )
            null
        }
        if (config != null) {
            lapisLease?.let { lease -> config.setSessionParameters(device!!.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                lease.spec.applyRequest(this,fps)
            }.build()) }
            sensorRun?.let { run -> config.setSessionParameters(device!!.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                run.applyRequest(this)
            }.build()) }
            device!!.createCaptureSession(config)
        }
        check(latch.await(10, TimeUnit.SECONDS)) { "Session configure timed out" }
        if (configured == null) throw IllegalStateException("Session failed: $error")
        return configured
    }

    private fun teardown() {
        stopCameraAndAudio()
        detachMonitor()
        releaseGpuBuffers()
        releaseEncoder()
        releaseSdrEgl()
    }

    /** teardown step 1: Motion, audio, then the camera thread (joined so no onFrame races the GPU teardown). */
    private fun stopCameraAndAudio() {
        accepting = false
        // Motion listener off (start-failure path lands here with the
        // recorder mid-take; the stop path already stopped it — idempotent).
        stopStabMotion()
        stopAudio()
        closeCamera()
    }

    /** Session, device, reader and camera thread; safe to call twice. */
    private fun closeCamera() {
        accepting = false
        // Both read camera buffers: drained before the reader closes.
        recordingPeaking.close()
        recordingExposure.close()
        liveSession?.close()
        liveSession = null
        // Drain the camera thread first: quitSafely + join waits out any
        // in-flight onFrame so no GPU work races the teardown below.
        try { session?.close() } catch (_: Exception) {}
        session = null
        try { device?.close() } catch (_: Exception) {}
        device = null
        runCatching { sensorPreview?.close() };sensorPreview=null
        sensorRun?.close();sensorRun=null
        lapisLease?.close()
        try { reader?.close() } catch (_: Exception) {}
        reader = null
        try { camThread?.quitSafely() } catch (_: Exception) {}
        try { camThread?.join(5_000) } catch (_: InterruptedException) {}
        frameHint.close()
        while (pendingResultFrames.isNotEmpty()) {
            try { pendingResultFrames.removeFirst().image.close() } catch (_: Exception) {}
        }
        captureResults.clear()
        camThread = null
        camHandler = null
    }

    /** teardown step 2: Monitor off and in-flight presents joined before its buffers close. */
    private fun detachMonitor() {
        // Monitor off first: detaching flushes any queued preview (its
        // latch releases), then join in-flight presents (bounded) before
        // the preview buffers below are closed — the view samples them
        // until its glFinish, which precedes its latch countdown.
        try {
            previewView?.setPreviewAttached(false)
        } catch (_: Exception) {
        }
        previewView = null
        for (s in slots) {
            try {
                if (!s.previewDone.await(2, TimeUnit.SECONDS)) {
                    Log.w(TAG, "preview present stuck; closing anyway")
                }
            } catch (_: InterruptedException) {
            }
        }
    }

    /** teardown step 3: Held fences, slot buffers, then the shared Vulkan state. */
    private fun releaseGpuBuffers() {
        try { photoRcdRenderer?.close() } catch (e: Exception) { Log.w(TAG, "photo RCD shutdown", e) }
        photoRcdRenderer = null
        try { stabLive?.close() } catch (e: Exception) { Log.w(TAG, "live stabilization shutdown", e) }
        stabLive = null
        // Release any still-held fds (stop-flush failures).
        if (!rawGpuCopyOff) try { VfEglImport.closeRawCopier() } catch (_: Exception) {}
        for (s in slots) {
            if (s.fd != -1) {
                try { VfEglImport.closeSyncFd(s.fd) } catch (_: Exception) {}
                s.fd = -1
            }
            try { s.rawUpload?.close() } catch (_: Exception) {}
            s.rawUpload = null
            try { s.export?.close() } catch (_: Exception) {}
            s.export = null
            try { s.p010?.close() } catch (_: Exception) {}
            s.p010 = null
            try { s.rgb8?.close() } catch (_: Exception) {}
            s.rgb8 = null
            try { s.preview?.close() } catch (_: Exception) {}
            s.preview = null
        }
        // Frees the take's imports and hands the GPU back to the viewfinder. No
        // resetNative here: the viewfinder may already be drawing on its own device.
        if (gpuSessionPinned) {
            try { VfVulkan.setRecordSessionNative(false, bakeLut = false, forGpuEncoder = false) } catch (_: Exception) {}
            gpuSessionPinned = false
        }
    }

    /** teardown step 4: Codec, then the ImageWriter input path. */
    private fun releaseEncoder() {
        val apv = apvEncoder
        apvEncoder = null
        apvRate = null
        try { apv?.close() } catch (_: Exception) {}
        val cf = cfhdEncoder
        cfhdEncoder = null
        try { cf?.close() } catch (_: Exception) {}
        apvSamples.clear(); apvPool.clear()
        val mc = codec
        codec = null
        try { mc?.stop() } catch (_: Exception) {}
        try { mc?.release() } catch (_: Exception) {}
        writerMode = false
        try { imageWriter?.close() } catch (_: Exception) {}
        imageWriter = null
        try { writerSurface?.release() } catch (_: Exception) {}
        writerSurface = null
    }

    /** teardown step 5: 8-bit EGL present path (GL deletes need its context current). */
    private fun releaseSdrEgl() {
        // 8-bit EGL teardown: GL deletes need a current context, and no
        // worker holds it anymore (copy threads are joined before this).
        try {
            if (sdrEgl != null && sdrEglCurrent && sdrEgl?.makeCurrent() == true) {
                try {
                    if (sdrTexture != 0) android.opengl.GLES20.glDeleteTextures(
                        1, intArrayOf(sdrTexture), 0
                    )
                } catch (_: Exception) {}
                try {
                    if (sdrProgram != 0) android.opengl.GLES20.glDeleteProgram(sdrProgram)
                } catch (_: Exception) {}
            }
        } catch (_: Exception) {}
        eightBitMode = false
        sdrEglCurrent = false
        sdrProgram = 0; sdrTexture = 0; sdrQuad = null
        try { sdrEgl?.release() } catch (_: Exception) {}
        sdrEgl = null
        try { sdrSurface?.release() } catch (_: Exception) {}
        sdrSurface = null
    }

    companion object {
        private const val TAG = "EncodedVideo"
        /** Per-frame stab metadata rows kept per take (~4.6 h at 60 fps). */
        private const val STAB_META_CAP = 1_000_000
        private val retainedWriterJobs = mutableListOf<CopyJob>()

        /** Trailing mux timestamps kept for the HUD rate: >3 s at 60 fps, >6 s at 30 fps. */
        private const val MUX_TIMES_CAP = 192
        /** Trailing window (ns) behind the HUD output-fps estimate. */
        private const val MUX_FPS_WINDOW_NS = 3_000_000_000L
        /** APV sample buffers in flight: two copy workers + one at the muxer. */
        private const val APV_POOL_BUFFERS = 3
        /** Reader images never held for results: GPU copies in flight + backlog slack. */
        private const val READER_GPU_RESERVE = 4

        /** Copy-worker wait for a frame's GPU completion; beyond this the GPU is treated as wedged. */
        private const val GPU_FENCE_TIMEOUT_MS = 1_000

        /** Recording-relative presentation time in microseconds. */
        fun relativeUs(sensorTsNs: Long, originNs: Long): Long = (sensorTsNs - originNs) / 1000L

        /**
         * Muxed output rate in fps: [samples] video samples muxed between
         * [firstOutNs] and [nowNs] (both elapsedRealtimeNanos). Anchored at
         * the first muxed sample so camera/encoder bring-up (~1.5s of dead
         * time before the first output) never reads as a deficit; needs 2+
         * samples (a single sample spans no interval yet).
         */
        fun muxedFps(samples: Int, firstOutNs: Long, nowNs: Long): Float =
            if (samples > 1 && firstOutNs > 0L && nowNs > firstOutNs)
                samples * 1e9f / (nowNs - firstOutNs)
            else 0f

        /**
         * Trailing-window muxed rate in fps from chronological mux timestamps
         * [times] (first [count] entries): intervals between the samples inside
         * ([nowNs] - [windowNs], [nowNs]], measured to [nowNs] so a mux stall
         * decays the reading instead of freezing it. Needs 2+ samples in the
         * window (0f otherwise — none yet, or stalled beyond the window).
         */
        fun windowedMuxedFps(times: LongArray, count: Int, nowNs: Long, windowNs: Long): Float {
            if (count < 2 || windowNs <= 0L) return 0f
            val from = nowNs - windowNs
            var first = 0
            while (first < count && times[first] < from) first++
            val inWindow = count - first
            if (inWindow < 2) return 0f
            val spanNs = nowNs - times[first]
            return if (spanNs > 0L) (inWindow - 1) * 1e9f / spanNs else 0f
        }

        /**
         * Constant-frame-rate PTS in microseconds: frame [frameIndex]
         * (0-based submit order) on the ideal 1/[fps] grid. Multiply-first
         * keeps the grid drift-free (divide-first truncates ~10ns/s at 30fps);
         * consecutive gaps land on 33333/33334us at 30fps, 41666/41667us at 24fps.
         */
        fun constantPtsUs(frameIndex: Long, fps: Int): Long {
            require(fps > 0) { "fps must be positive" }
            require(frameIndex >= 0) { "frameIndex must be non-negative" }
            return frameIndex * 1_000_000L / fps
        }

        /**
         * Grid slot for a frame captured [elapsedNs] after the first one: the
         * next free slot, or the one its capture time rounds to when frames
         * were dropped in between. The grid stays exact and the picture keeps
         * pace with the sound (2026-12-10: 19 drops left a 29 s take 0.6 s short).
         */
        fun nextGridIndex(last: Long, elapsedNs: Long, fps: Int): Long {
            require(fps > 0) { "fps must be positive" }
            return maxOf(last + 1, (elapsedNs * fps + 500_000_000L) / 1_000_000_000L)
        }

        /**
         * Grade WB gains from the capture result (green channels averaged
         * for the demosaiced-by-average green). Falls back to the probe
         * gains when the result carries none.
         */
        fun wbGains(result: CaptureResult?): FloatArray {
            val g = result?.get(CaptureResult.COLOR_CORRECTION_GAINS)
            if (g == null) return VfVideoGrade.PROBE_GAINS.copyOf()
            return floatArrayOf(g.red, (g.greenEven + g.greenOdd) / 2f, g.blue, 1f)
        }

        /** Grade CCM row-major from the capture result, else identity. */
        /**
         * Per-frame CCM: the live framework transform when the result
         * carries one, else the calibrated static bake, else identity.
         * Android applies WB gains first and the transform second, so a
         * constant matrix stays consistent with the dynamic gains.
         */
        fun ccmMatrix(result: CaptureResult?, staticFallback: FloatArray?): FloatArray {
            val live = result?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
            if (live != null) return ccmFromTransform(live)
            return staticFallback?.copyOf() ?: ccmFromTransform(null)
        }

        /**
         * Row-major CCM from a [ColorSpaceTransform] (getElement takes
         * [column, row]!), else identity. Split for JVM tests: the row
         * index must be i/3 (i/2 reads out-of-bounds rows past element
         * 5).
         */
        fun ccmFromTransform(t: ColorSpaceTransform?): FloatArray {
            if (t == null) return VfVideoGrade.IDENTITY_CCM.copyOf()
            return FloatArray(9) { i ->
                t.getElement(i % 3, i / 3).toFloat()
            }
        }

        /**
         * Validate + pack a HAL lens-shading map for the native record
         * stages: dims [rows, cols, l, t, r, b] + the Camera2-order gains
         * as fp16 bits (the GPU samples a small RGBA16F texture with
         * hardware bilinear — 16 manual loads + weight ALU per texel cost
         * ~7ms on the fused kernel (measured), a texture fetch ~0.5ms).
         * Null when the map is unusable (the take continues unshaded).
         * Content rules (finite, >= 1) come from [LensShadingModel]; the
         * 64-cell cap mirrors the native image guard.
         */
        fun packShading(
            rows: Int, cols: Int,
            left: Int, top: Int, right: Int, bottom: Int,
            gains: FloatArray
        ): Pair<IntArray, ShortArray>? {
            if (rows <= 0 || cols <= 0 || rows > 64 || cols > 64) return null
            if (gains.size != rows * cols * 4) return null
            try {
                LensShadingModel(rows, cols, gains, IntRectSnapshot(left, top, right, bottom), false)
            } catch (_: Exception) {
                return null
            }
            return intArrayOf(rows, cols, left, top, right, bottom) to
                ShortArray(gains.size) { i -> floatToHalfBits(gains[i]) }
        }

        /**
         * IEEE-754 fp32 -> fp16 bits (round-to-nearest-even; overflow ->
         * infinity, NaN stays NaN). Pure Kotlin (no android.util.Half, so
         * JVM tests pin exact bits). Gains are finite and >= 1 by the
         * time they reach here; the edges exist for safety, not for HALs.
         */
        fun floatToHalfBits(f: Float): Short {
            val bits = f.toRawBits()
            val sign = (bits ushr 16) and 0x8000
            var exp = ((bits ushr 23) and 0xff) - 112
            var mant = bits and 0x7fffff
            if (exp <= 0) {
                // Subnormal-or-zero in fp16: gains never land here (>= 1),
                // but flush correctly anyway.
                if (exp < -10) return sign.toShort()
                mant = mant or 0x800000
                val shift = 14 - exp
                var half = mant shr shift
                // Round to nearest even on the shifted-out bits.
                val mask = (1 shl shift) - 1
                val rest = mant and mask
                val halfway = 1 shl (shift - 1)
                if (rest > halfway || (rest == halfway && (half and 1) != 0)) half++
                return (sign or half).toShort()
            }
            if (exp >= 31) {
                // Overflow -> Inf; NaN (mant != 0) stays quiet NaN.
                return (sign or 0x7c00 or (if (mant == 0) 0 else (mant shr 13) or 1)).toShort()
            }
            // Normalized: round mantissa 23 -> 10 bits, RNE.
            var half = mant shr 13
            val rest = mant and 0x1fff
            if (rest > 0x1000 || (rest == 0x1000 && (half and 1) != 0)) {
                half++
                if (half == 0x400) {
                    half = 0
                    exp++
                    if (exp >= 31) return (sign or 0x7c00).toShort()
                }
            }
            return (sign or (exp shl 10) or half).toShort()
        }

        /** Black levels (dynamic ?: static pattern) + white (dynamic ?: static). */
        fun blackWhite(c: CameraCharacteristics, result: CaptureResult?): Pair<FloatArray, Float> {
            // DCG14 stores RAW14 while the HAL still reports 10-bit levels.
            if (LapisRootSession.spec(c)?.dcg == true || SensorVideoMode.of(c) != null)
                return FloatArray(4) { LapisRootSession.storageBlack(c, it).toFloat() } to
                    LapisRootSession.storageWhite(c)!!.toFloat()
            val black = c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            val dynamicBlack = result?.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
            val white = (result?.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
                ?: c.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023).toFloat()
            val levels = FloatArray(4) { i ->
                dynamicBlack?.get(i) ?: black?.getOffsetForIndex(i % 2, i / 2)?.toFloat() ?: 0f
            }
            return levels to white
        }
    }
}

/** Small RAII holder so Slot fields stay null-safe across teardown. */
internal class HardwareBufferRef(val buffer: android.hardware.HardwareBuffer) {
    fun close() {
        try { buffer.close() } catch (_: Exception) {}
    }

    companion object {
        /** RGBA16F export: >8-bit precision end to end for the 10-bit encode. */
        fun create(w: Int, h: Int): HardwareBufferRef {
            // Half-float buffers need Android 13: fail here with a message
            // the callers' fallbacks (fused path, LOG FAILED status) report,
            // instead of a bare native allocation failure on Android 11/12.
            if (!VulkanSupport.isFp16BufferSupported()) {
                throw UnsupportedOperationException(
                    "RGBA16F record buffers need Android 13+ " +
                        "(API ${VulkanSupport.FP16_MIN_SDK}+)"
                )
            }
            return HardwareBufferRef(
                android.hardware.HardwareBuffer.create(
                    w, h, android.hardware.HardwareBuffer.RGBA_FP16, 1,
                    android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
                        android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER or
                        android.hardware.HardwareBuffer.USAGE_GPU_COLOR_OUTPUT
                )
            )
        }

        private val RGBA8_DISPLAY_USAGE =
            android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
                android.hardware.HardwareBuffer.USAGE_GPU_COLOR_OUTPUT

        /**
         * RGBA8 buffer, retrying without USAGE_GPU_DATA_BUFFER when gralloc
         * refuses it (pre-4.1 gralloc, ASUS AI2202: 8-bit HEVC never started).
         * The rgb8 convert imports it as a storage image, so plain display usage works.
         */
        fun createRgba8Any(w: Int, h: Int): HardwareBufferRef = try {
            createRgba8(w, h)
        } catch (e: IllegalArgumentException) {
            Log.i("EncodedVideo", "RGBA8 ${w}x$h without GPU_DATA_BUFFER (${e.message})")
            createRgba8(w, h, directStorage = false)
        }

        fun createRgba8(w: Int, h: Int, directStorage: Boolean = true): HardwareBufferRef {
            val usage = if (directStorage) {
                RGBA8_DISPLAY_USAGE or android.hardware.HardwareBuffer.USAGE_GPU_DATA_BUFFER
            } else {
                RGBA8_DISPLAY_USAGE
            }
            return HardwareBufferRef(
                android.hardware.HardwareBuffer.create(w, h, android.hardware.HardwareBuffer.RGBA_8888, 1, usage)
            )
        }
    }
}

/**
 * Bytes the plane-upload fallback must copy: full-pitch rows through the crop bottom plus a
 * margin for the shaders' edge taps (mhcyuv mirrors within the crop, taps reach -2..+2px;
 * the superpixel path steps quads over the crop). Rows past that are never read, so copying
 * them only burns memcpy bandwidth at 60 fps. Pure + unit-tested.
 */
internal fun planeUploadCopyBytes(rowStride: Int, height: Int, cropTop: Int, cropHeight: Int): Int {
    val rows = (cropTop + cropHeight + PLANE_UPLOAD_MARGIN_ROWS).coerceIn(1, height)
    return Math.multiplyExact(rowStride, rows)
}

private const val PLANE_UPLOAD_MARGIN_ROWS = 16

/** Import errors happen before dispatch; other failures must never retry GPU work. */
internal class EncodedRawImportFallback {
    private var upload = false

    fun submit(importFailure: Int, direct: () -> Int, uploaded: () -> Int): Int {
        if (!upload) {
            val rc = direct()
            if (rc != importFailure) return rc
            upload = true
        }
        return uploaded()
    }
}
