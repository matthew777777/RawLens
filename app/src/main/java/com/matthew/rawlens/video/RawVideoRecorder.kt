// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Range
import android.util.Size
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicLongArray

/**
 * RAW Video recorder: a standalone TEMPLATE_RECORD RAW-only session that
 * writes one `.craw` file (CRAW-Live or CRAW-Fast lossless frames, PCM16 audio, gyro/accel motion).
 *
 * Pipeline (60fps-ready by design, 30fps sustained on MT6878 Open Gate):
 * - Camera thread acquires, assigns sequence numbers, fans out to the live
 *   Vulkan VF, and queues bounded ([queueLimit], drop-oldest): cadence over latency.
 * - N encode workers ([encodeWorkers], default min(cores, 3); Dense on
 *   8+-core phones takes 4, see RawVideoPerformance) encode RAW16
 *   planes concurrently into pooled payload buffers ([PayloadPool], deep enough to
 *   hold about a second of frames while one worker or the storage stalls).
 * - One committer drains a sequence-numbered reorder buffer strictly in
 *   capture order (the container rejects timestamp regressions), plus audio
 *   and motion. A head that is still being encoded is waited for (a worker can lose
 *   its core for 200 ms and more); only a wedged one is skipped, after
 *   [SKIP_TIMEOUT_MS]. A dropped head is skipped immediately once no stage can
 *   deliver it. Footer == encoded - latePurged.
 * - HAL RAW16 plane -> encoder -> container, no per-frame files (this is
 *   the PhotonCamera gap: no thread-per-DNG, no MediaStore churn).
 * - [crop] switches Open Gate / 16:9 / 2.39:1 / 2.00:1 via the encoder's
 *   crop args with no session reconfiguration. Safe to change
 *   mid-recording (fps locks at record start).
 * - [binning] halves the resolution inside the encoder; [binningRgb]
 *   picks RGB (each 2x2 block demosaiced once to one RGB pixel, SPEC 3.8:
 *   readers never re-demosaic, no fringes) or the cheap half-res Bayer
 *   remosaiced from it. The viewfinder fan-out still sees full-res
 *   frames. Take-const
 *   (a mid-take resolution change would break players): read once at
 *   [start] into [binActive], which also gates the frame-JSON dimensions
 *   and the % 8 crop resolve.
 * - P4 streams: PCM16 stereo-first audio (float capture available, off) ([AudioPcmRecorder]) and continuous
 *   gyro/accel ([MotionRecorder]) share the video frame timeline. Capture
 *   runs on boot-time ns, but every on-disk timestamp is
 *   recording-relative (`ts - timeOriginNs`, the first queued frame's
 *   sensor ts): readers do 32-bit ms math that absolute timestamps
 *   overflow, breaking audio sync (PhotonCamera's fix). Audio/motion
 *   pre-roll without video is dropped so all timelines start together.
 *   All container writes happen on the committer — the native writer has
 *   no locking. Missing streams are legal: denial/missing hardware
 *   records silent/still video instead of failing.
 * - Live preview fan-out: frames are adopted into [RawImageOwnership] and
 *   offered to the RAW viewfinder ([attachViewfinder]) on the camera thread
 *   while workers encode the same frames. The Vulkan zero-copy GPU path
 *   samples the same gralloc buffer through a lease; the encoders read the
 *   same plane; neither copies, neither blocks the other.
 *
 * This class owns its camera session; it is independent of
 * [RawCameraController]'s stills/ZSL session. Only one may hold the camera.
 */
internal class RawVideoRecorder(
    private val cameraManager: CameraManager,
    private val cameraId: String,
    val frameSize: Size,
    private val appContext: Context? = null,
    private val lapisLease: LapisRecordingLease? = null,
) {
    data class Stats(
        val framesAcquired: Int,
        val framesEncoded: Int,
        val framesDropped: Int,
        /** Frames the camera itself left out (gaps between sensor timestamps), not in [framesDropped]. */
        val cameraGaps: Int,
        /** Capture gaps (dropped/wedged heads skipped over): committed in-order around them. */
        val commitSkipped: Int,
        /** Encoded but never committed (arrived after its skip): footer == encoded - latePurged. */
        val latePurged: Int,
        val audioChunks: Int,
        val audioFrames: Long,
        val audioDropped: Int,
        val gyroSamples: Long,
        val accelSamples: Long,
        val hasAudio: Boolean,
        val hasMotion: Boolean,
        val containerFrames: Long,
        val fileBytes: Long,
    )

    /** Live feed for the video debug overlay (cf. RawVfStats/snapshot). */
    data class VideoStats(
        val recording: Boolean,
        val elapsedMs: Long,
        val fps: Float,
        val frameIntervalMs: Float,
        val encodeMsAvg: Float,
        val encodeMsMax: Float,
        val resultWaitMsAvg: Float,
        val resultWaitMsMax: Float,
        val closeMsAvg: Float,
        val closeMsMax: Float,
        val writeMsAvg: Float,
        val writeMsMax: Float,
        val framesAcquired: Int,
        val framesEncoded: Int,
        val framesDropped: Int,
        val cameraGaps: Int,
        val commitSkipped: Int,
        val latePurged: Int,
        val queueDepth: Int,
        val reorderDepth: Int,
        val fileBytes: Long,
        val audioChunks: Int,
        val audioFrames: Long,
        val gyroSamples: Long,
        val accelSamples: Long,
        val cropLabel: String,
    )

    /** Requested capture rate, selected before recording starts. */
    var fps: Int = FPS

    /** Frame-level parallelism; three workers limit retained RAW/payload memory (Dense takes four, see RawVideoPerformance). */
    private var requestedWorkers: Int? = null
    var encodeWorkers: Int
        get() = requestedWorkers ?: RawVideoPerformance.workers(fps,Runtime.getRuntime().availableProcessors(),takeCodec)
        set(value) { requestedWorkers=value }
    private var lastPreviewOfferNs=Long.MIN_VALUE
    private var workerHealth=RawVideoWorkerHealth(MAX_WORKERS)

    /** Selected before start; [CrawWriter.CODEC_AUTO] picks one at the start of the take. */
    var compressionCodec: Int = CrawWriter.CODEC_LIVE
    private var takeCodec: Int = CrawWriter.CODEC_LIVE
    /** CRAW Auto only: single frames fall back to CRAW Live while the encode queue backs up. */
    private var autoGuard: CrawAuto.QueueGuard? = null
    private val autoLiveFrames = AtomicInteger(0)

    /** Switchable any time, including mid-recording; no session reconfig. */
    @Volatile var crop: VideoCrop = VideoCrop.OPEN_GATE

    /**
     * V4 (docs/refactor/video-study.md): free-space floor on the output
     * volume. Below it [start] refuses and a rolling take stops admitting
     * frames and calls [onStorageLow] once, so the caller stops the take
     * while the footer and index still fit (a full disk used to lose the
     * whole take). RawRec stops at the same 500 MB. Settable for tests.
     */
    @Volatile var storageReserveBytes: Long = STORAGE_RESERVE_BYTES

    /** Committer thread, at most once per take: free space fell below the reserve. */
    @Volatile var onStorageLow: (() -> Unit)? = null

    /** The take stopped admitting frames because storage ran low. */
    @Volatile var storageLow: Boolean = false
        private set
    private var lastSpaceCheckMs = 0L

    /** [start] refused: the output volume is already below [storageReserveBytes]. */
    class StorageFullException(val freeBytes: Long, reserveBytes: Long) : IllegalStateException(
        "storage full: ${freeBytes shr 20} MB free, ${reserveBytes shr 20} MB reserve"
    )

    /** 2x binning request, set before [start]. Take-const: see [binActive]. */
    var binning: Boolean = false

    /** GPU temporal 4x4 DCT denoise before encode ([RawDct]), set before [start]. Default off. */
    var dctDenoise: Boolean = false
    @Volatile private var dct: RawDct? = null
    private var dctLevels = FloatArray(4)
    private var dctWhite = 1023f
    private var dctGreenQuad = 1

    /** Binning output: true RGB (best), false half-res Bayer (cheap). Take-const. */
    var binningRgb: Boolean = true
    private var binRgbActive = true

    /**
     * Live binning state for this take ([binning] + Bayer CFA + width % 4),
     * resolved in [start]. False when the toggle is off or the geometry
     * cannot bin (logged); the HUD and frame metadata read this, never the
     * raw preference.
     */
    @Volatile var binActive = false
        private set
    private var binCfa = 0
    /** CRAW sample bit depth from SENSOR_INFO_WHITE_LEVEL; take-const like [binCfa]. */
    private var crawBitDepth = 16

    /**
     * Live preview fan-out: when attached, every acquired frame is offered to
     * the RAW viewfinder on the camera thread (its own contract) while the
     * encode thread encodes the same frame. Zero-copy is preserved — the GPU
     * path samples the same gralloc buffer through a registry lease, the
     * encoder reads the same plane, neither copies. The viewfinder already
     * sustains full-res 30 fps in stills mode, so recording adds only the
     * encoder thread, on separate cores.
     */
    @Volatile private var vfView: VfEngine? = null
    private var vfChars: CameraCharacteristics? = null
    private var vfLevels = DngMetadataOverrides()

    /** True from [startInternal] until [teardown]: the attached viewfinder's render threads run boosted. */
    @Volatile private var recordingActive = false

    fun attachViewfinder(view: VfEngine?) {
        vfView = view
        // A route change mid-take attaches a fresh engine: boost it like the one it replaces.
        view?.setRecordingPriorityBoost(recordingActive)
    }

    /** Set false before [start] to record silent video without asking for the mic. */
    var audioEnabled: Boolean = true

    /** Set false before [start] to skip motion logging. */
    var motionEnabled: Boolean = true

    /**
     * Photo-tile handoff: manual snapshot + metered preview fallback + locks.
     * Set before [start] via [configureVideoManual]; live tweaks go through
     * [setVideoManualControl] which rebuilds the repeating request.
     */
    /** Monitor offers, separate from frames committed to the take. */
    @Volatile internal var previewFramesOffered: Int = 0
        private set
    @Volatile var monitoringSuspended: Boolean = false
        set(value) { field = value; vfView?.setMonitoringSuspended(value) }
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

    /**
     * Preview HAL lens-shading grid to embed, set before [start] (never
     * mutated after). Each frame resamples it to its own encoded crop and
     * carries the per-frame `lensShadingMapWidth` / `lensShadingMapHeight` /
     * `lensShadingMap` triplet, so mid-take crop
     * switches stay correct. Null records without the map, as does a HAL
     * that already applied correction or geometry the map cannot cover.
     */
    var lensShading: LensShadingSnapshot? = null
    private var shadingCfa: Int? = null
    private var shadingActive: IntRectSnapshot? = null

    private var camThread: HandlerThread? = null
    private var camHandler: Handler? = null
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var sensorPreview: ImageReader? = null
    /** Sensor mode only this take uses; set before start. The camera's normal mode when null. */
    internal var sensorMode: SensorVideoMode? = null
    private var sensorRun: SensorVideoRun? = null
    /** Rows of a frame that hold a picture, from the top. */
    private val pictureRows: Int get() = sensorMode?.rows ?: frameSize.height
    private var encodeThreads: Array<Thread?> = emptyArray()
    private var commitThread: Thread? = null
    // Java monitors expose wait/notifyAll used by the recording workers.
    @Suppress("PLATFORM_CLASS_MAPPED_TO_KOTLIN")
    private val resultLock = java.lang.Object()
    private val captureResults = java.util.TreeMap<Long, CaptureResult>()
    private var audio: AudioPcmRecorder? = null
    private var motion: MotionRecorder? = null
    private var gcsv: GcsvLog? = null

    /**
     * Gyroflow `.gcsv` text for the last stopped take (null without gyro).
     * Valid after [stop] until the next [start]; the caller saves it next
     * to the `.craw`.
     */
    @Volatile var gcsvText: String? = null
        private set
    private var writerHandle: Long = 0L
    private var outputFile: File? = null
    private var directOutput: DirectRecordingOutput? = null
    @Volatile private var writeFailure: Exception? = null
    @Volatile var onRecordingError: ((String) -> Unit)? = null
    private val recordingErrorSent = java.util.concurrent.atomic.AtomicBoolean(false)

    private fun recordingBytes(): Long = runCatching {
        directOutput?.bytes() ?: outputFile?.length() ?: 0L
    }.getOrDefault(0L)

    private fun failRecording(error: Exception) {
        if (!recordingErrorSent.compareAndSet(false, true)) return
        writeFailure = error
        accepting = false
        try { onRecordingError?.invoke(error.message ?: "Recording destination failed") } catch (_: Exception) {}
    }
    private var startRealtimeMs: Long = 0L
    private val encodeFailureStreak = java.util.concurrent.atomic.AtomicInteger()

    /** RAW Lite takes only: the video chip replaces the CRAW encoder. */
    private var lite: RawLiteEncoder? = null
    private val liteQueueLock = Any()

    private data class EncodeTask(
        val seq: Long,
        val image: Image,
        val src: java.nio.ByteBuffer,
        val size: Int,
        val width: Int,
        val height: Int,
        val stride: Int,
        val cropTop: Int,
        val cropHeight: Int,
        val timestampNs: Long,
        val frameJson: String,
        val shading: CrawLensShading.Grid?,
        /** [RawDct] slot holding the denoised crop rows, or -1 (encode [src] as is). */
        val dctSlot: Int = -1,
    )

    private data class PendingFrame(
        val seq: Long,
        val payload: java.nio.ByteBuffer,
        val bytes: Int,
        val timestampNs: Long,
        val frameJson: String,
        val shading: CrawLensShading.Grid?,
        val preview: Array<ByteArray>? = null,
    )

    // Workers make a gallery preview until the first frame is committed with one.
    @Volatile private var previewStored = false

    /** CRAW Live VL only: this take's noise model, shared by the workers. */
    private var noiseTracker: CrawNoiseTracker? = null

    /** This take's calibrated [HotPixelMap] in buffer coordinates; null when none or binned. */
    private var hotPixelEntry: HotPixelMap.Entry? = null
    /** Last (cropTop shl 32 or cropHeight) to `hot_pixels` JSON; workers share it. */
    @Volatile private var hotPixelCache: Pair<Long, String?>? = null

    /** CRAW SPEC 2.2 frame `hot_pixels` for the stored rows [top] until [top] + [height]. */
    private fun hotPixelsJson(top: Int, height: Int): String? {
        val entry = hotPixelEntry ?: return null
        val key = (top.toLong() shl 32) or (height.toLong() and 0xffffffffL)
        hotPixelCache?.let { (k, json) -> if (k == key) return json }
        val json = CrawMetadata.hotPixels(entry.indices, entry.width, top, height)
        hotPixelCache = key to json
        return json
    }

    // Committer thread only: the LSHD chunk the next frames refer to.
    private var lastShading: CrawLensShading.Grid? = null
    private var lastShadingId = 0

    /**
     * Frame JSON with `lshd_ref` to the frame's lens-shading map. A new LSHD
     * chunk is written only when the map changes (AWB/zoom/crop), instead of
     * repeating thousands of gains in every frame's JSON.
     */
    private fun shadingRef(pend: PendingFrame, relTs: Long): String {
        val grid = pend.shading ?: return pend.frameJson
        if (!CrawLensShading.sameMap(grid, lastShading)) {
            try {
                CrawWriter.writeShading(writerHandle, relTs, lastShadingId + 1, grid)
                lastShadingId++
                lastShading = grid
            } catch (e: Exception) {
                Log.w(TAG, "lens shading write failed: ${e.message}")
                return pend.frameJson
            }
        }
        val json = pend.frameJson
        return json.substring(0, json.lastIndexOf('}')) + ",\"lshd_ref\":$lastShadingId}"
    }

    private val encodeQueue = ArrayBlockingQueue<Any>(QUEUE_CAP)
    /** Raw frames allowed to wait: [QUEUE_CAP], fewer when memory is short or four workers hold images. */
    @Volatile private var queueLimit = QUEUE_CAP_LOW
    private val audioQueue =
        ArrayBlockingQueue<AudioPcmRecorder.Chunk>(AUDIO_QUEUE_CAP)
    private lateinit var payloadPool: PayloadPool
    private var memoryThread: Thread? = null
    private var space: RecordingSpace? = null
    private var spaceFile: android.os.ParcelFileDescriptor? = null // own descriptor of a plain-file take
    private var freeDiskBytes = 0L // committer thread only
    private val reorder = java.util.TreeMap<Long, PendingFrame>()
    @Suppress("PLATFORM_CLASS_MAPPED_TO_KOTLIN")
    private val reorderLock = Object()
    private val workersAlive = AtomicInteger(0)
    private var workerCount = 2
    // In-flight sequence per worker (camera/worker threads write, committer
    // reads) so a timed-out head can be attributed to its slow worker.
    // -1 = idle (sequence numbers start at 0).
    private val inflightSeq = AtomicLongArray(MAX_WORKERS).apply {
        for (i in 0 until MAX_WORKERS) set(i, -1L)
    }
    private val workerParked = java.util.concurrent.atomic.AtomicIntegerArray(MAX_WORKERS)
    private var nextSeq = 0L // camera thread only
    @Volatile private var nextCommitSeq = 0L // written by the committer thread only
    /**
     * Container timestamp origin: the first queued frame's sensor ts.
     * Written once on the camera thread, read on workers (frame metadata)
     * and the committer (frame/audio/motion rebasing). Every on-disk
     * timestamp is recording-relative (`ts - origin`) because readers do
     * 32-bit ms math that absolute boot-time timestamps overflow, breaking
     * audio sync entirely (PhotonCamera's fix). In-memory tracking (reorder, fps) stays absolute.
     */
    @Volatile private var timeOriginNs = Long.MIN_VALUE
    private val acquired = AtomicInteger(0)
    private val encoded = AtomicInteger(0)
    private val dropped = AtomicInteger(0)
    private val cameraGaps = AtomicInteger(0)
    private var lastSensorTs = Long.MIN_VALUE // camera thread only
    @Volatile private var sensorFrameNs = 0L // SENSOR_FRAME_DURATION of the latest result
    private val commitSkipped = AtomicInteger(0)
    private val latePurged = AtomicInteger(0)
    private val audioChunks = AtomicInteger(0)
    private val audioFrames = AtomicLong(0)
    private val audioDropped = AtomicInteger(0)
    private val gyroSamples = AtomicLong(0)
    private val accelSamples = AtomicLong(0)
    @Volatile private var accepting = false
    @Volatile private var fpsEstimate = 0f
    @Volatile private var intervalMsEstimate = 0f
    @Volatile private var encodeMsAvg = 0f
    @Volatile private var encodeMsMax = 0f
    @Volatile private var resultWaitMsAvg = 0f
    @Volatile private var resultWaitMsMax = 0f
    @Volatile private var closeMsAvg = 0f
    @Volatile private var closeMsMax = 0f
    @Volatile private var writeMsAvg = 0f
    @Volatile private var writeMsMax = 0f
    @Volatile private var hasAudioStream = false
    @Volatile private var hasMotionStream = false
    // Trailing committed-timestamp ring for the HUD/health fps estimate
    // (committer thread only; readers see the volatile fpsEstimate floats).
    private val fpsWindow = LongArray(FPS_WINDOW_FRAMES)
    private val fpsIntervalScratch = LongArray(FPS_WINDOW_FRAMES - 1)
    private var fpsWindowHead = 0
    private var fpsWindowCount = 0
    private var lastStatsLogTs = 0L // committer thread only

    fun start(output: File, containerMetadataJson: String) {
        directOutput = null
        startInternal(output, containerMetadataJson)
    }

    fun start(output: DirectRecordingOutput, containerMetadataJson: String) {
        directOutput = output
        startInternal(null, containerMetadataJson)
    }

    private fun startInternal(output: File?, containerMetadataJson: String) {
        MemoryLeakDiagnostics.sampleAsync("rawvideo-start")
        check(device == null) { "Already started" }
        lapisLease?.spec?.let { fps=it.recordingFps(fps) }
        // 120 only on the Lapis root high-speed mode (video120); every other route stays <= 60.
        val allowed = if (lapisLease?.spec?.video == true) listOf(24,30,48,50,60,120) else listOf(24,30,48,50,60)
        require(fps in allowed) { "Unsupported recording frame rate: $fps" }
        require(CrawWriter.available) { "craw native library unavailable" }
        val reserve = storageReserveBytes
        val free = directOutput?.freeBytes() ?: freeBytes(requireNotNull(output))
        if (free < reserve) throw StorageFullException(free, reserve)
        storageLow = false
        writeFailure = null
        recordingErrorSent.set(false)
        lastSpaceCheckMs = 0L
        lastStatsLogTs = 0L
        // Resolve the take codec first: the worker count depends on it
        // (Dense gets a fourth worker on 8+-core phones, see RawVideoPerformance).
        if (compressionCodec == CrawWriter.CODEC_AUTO) {
            // Cropped sensor samples, not the binned ones: binning costs time too.
            val height = crop.resolve(frameSize.width, pictureRows, false).height
            takeCodec = CrawAuto.choose(frameSize.width, height, fps)
            Log.i(TAG, "CRAW Auto: ${CrawWriter.codecDisplayName(takeCodec)} for " +
                "${frameSize.width}x$height at $fps fps (${CrawAuto.describe() ?: "not measured yet"})")
        } else {
            takeCodec = compressionCodec
        }
        val workers = encodeWorkers.coerceIn(1, MAX_WORKERS)
        encodeWorkers = workers
        workerHealth=RawVideoWorkerHealth(MAX_WORKERS,SKIP_TIMEOUT_MS)
        queueLimit = if (workers > 3) QUEUE_CAP_LOW else QUEUE_CAP
        autoLiveFrames.set(0)
        autoGuard = if (compressionCodec == CrawWriter.CODEC_AUTO && takeCodec != CrawWriter.CODEC_LIVE)
            CrawAuto.QueueGuard(AUTO_FALLBACK_QUEUE, workers * 1000f / fps * AUTO_MAX_LOAD) else null
        outputFile = output
        acquired.set(0)
        previewFramesOffered = 0
        encoded.set(0)
        encodeFailureStreak.set(0)
        dropped.set(0)
        cameraGaps.set(0)
        lastSensorTs = Long.MIN_VALUE
        sensorFrameNs = 0L
        commitSkipped.set(0)
        latePurged.set(0)
        audioChunks.set(0)
        audioFrames.set(0)
        audioDropped.set(0)
        gyroSamples.set(0)
        accelSamples.set(0)
        fpsEstimate = 0f
        intervalMsEstimate = 0f
        fpsWindowHead = 0
        fpsWindowCount = 0
        lastPreviewOfferNs=Long.MIN_VALUE
        encodeMsAvg = 0f
        encodeMsMax = 0f
        resultWaitMsAvg = 0f
        resultWaitMsMax = 0f
        closeMsAvg = 0f
        closeMsMax = 0f
        writeMsAvg = 0f
        writeMsMax = 0f
        lastShading = null
        lastShadingId = 0
        previewStored = false
        hasAudioStream = false
        hasMotionStream = false
        gcsv = null
        gcsvText = null
        nextSeq = 0L
        nextCommitSeq = 0L
        timeOriginNs = Long.MIN_VALUE
        synchronized(reorderLock) { reorder.clear() }
        synchronized(resultLock) { captureResults.clear() }
        encodeQueue.clear()
        audioQueue.clear()
        workersAlive.set(workers)
        startRealtimeMs = SystemClock.elapsedRealtime()

        val chars = videoRoute.characteristics
        lapisLease?.let { LapisRootSession.bind(chars,it.spec) }
        sensorMode?.let { SensorVideoMode.bind(chars, it) }
        vfChars = chars
        // DCG14: frames are RAW14 but the HAL reports 10-bit static levels and
        // the VF gets no CaptureResult here, so it would clip everything white.
        vfLevels = if (LapisRootSession.spec(chars)?.dcg == true || sensorMode != null)
            EncodedVideoRecorder.blackWhite(chars, null).let { (lv, wh) ->
                DngMetadataOverrides(blackLevels = lv.map { it.toDouble() }, whiteLevel = wh.toDouble())
            } else DngMetadataOverrides()
        val sensorCfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        val rawLite = takeCodec == CrawWriter.CODEC_RAW_LITE
        binActive = !rawLite && binningActive(binning, sensorCfa, frameSize.width)
        binRgbActive = binningRgb
        binCfa = if (sensorCfa != null && sensorCfa in 0..3) sensorCfa else 0
        crawBitDepth = CrawWriter.bitDepthFor(LapisRootSession.storageWhite(chars))
        dct = null
        if (dctDenoise && appContext != null) {
            val dctCrop = crop.resolve(frameSize.width, pictureRows, binActive)
            val (lv, wh) = EncodedVideoRecorder.blackWhite(chars, null)
            dctLevels = lv
            dctWhite = wh
            // First green of the sensor CFA at absolute quad phase (RGGB/BGGR -> 1, GRBG/GBRG -> 0).
            dctGreenQuad = if (binCfa == 0 || binCfa == 3) 1 else 0
            dct = RawDct.create(appContext, frameSize.width, dctCrop.height,
                (workers + 2).coerceAtMost(5))
            Log.i(TAG, "dct denoise ${if (dct != null) "on" else "UNAVAILABLE"} " +
                "${frameSize.width}x${dctCrop.height}@${dctCrop.top}")
        }
        hotPixelCache = null
        // The map counts rows of the full sensor area.
        hotPixelEntry = if (binActive || sensorMode != null) null else listOfNotNull(
            HotPixelMap.key(videoRoute.openCameraId, videoRoute.physicalCameraId,
                android.graphics.ImageFormat.RAW_SENSOR, frameSize.width, frameSize.height),
            videoRoute.physicalCameraId?.let {
                HotPixelMap.key(it, null, android.graphics.ImageFormat.RAW_SENSOR, frameSize.width, frameSize.height)
            }
        ).firstNotNullOfOrNull { key ->
            HotPixelMap.lookup(key)?.takeIf { it.width == frameSize.width && it.height == frameSize.height }
        }
        noiseTracker = LapisRootSession.storageWhite(chars)?.takeIf { takeCodec == CrawWriter.CODEC_LIVE_VL || takeCodec == CrawWriter.CODEC_RAW_LITE }?.let {
            CrawNoiseTracker(
                (0 until 4).map { i -> LapisRootSession.storageBlack(chars, i) }.average(), it,
                binning = if (!binActive) CrawNoiseTracker.FULL
                    else if (binRgbActive) CrawNoiseTracker.BINNED_RGB else CrawNoiseTracker.BINNED_BAYER,
                denoised = dct != null)
        }
        if (binning && !binActive && !rawLite) {
            Log.w(
                TAG, "binning off for this take: cfa=$sensorCfa " +
                    "${frameSize.width}x${frameSize.height}"
            )
        }
        val realtime = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        val orientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val front = chars.get(CameraCharacteristics.LENS_FACING) ==
            CameraCharacteristics.LENS_FACING_FRONT

        // A returned map describes residual correction even if the sensor
        // already applied shading. Missing maps naturally produce no chunk.
        shadingCfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        shadingActive = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.let {
            IntRectSnapshot(it.left, it.top, it.right, it.bottom)
        }

        // P4 streams start before the container opens so their presence is
        // recorded in container metadata. Chunks queue behind the first
        // frame; index-based discovery doesn't care about file order.
        if (motionEnabled && appContext != null) {
            val rec = MotionRecorder(appContext, realtime, batchUs = MOTION_BATCH_US)
            if (rec.start()) {
                motion = rec
                hasMotionStream = true
                gcsv = GcsvLog()
            }
        } else if (motionEnabled) {
            Log.w(TAG, "motion skipped: no context")
        }
        var audioRate = 0
        var audioChannels = 0
        if (audioEnabled) {
            val rec = AudioPcmRecorder()
            // PCM16: the float path measured near-silent levels on the
            // MT6878 camcorder mic and float WAVs trip NLE audio sync.
            if (rec.start(preferFloat = PREFER_FLOAT_AUDIO) { chunk -> onAudioChunk(chunk) }) {
                audio = rec
                hasAudioStream = true
                audioRate = AudioPcmRecorder.SAMPLE_RATE
                audioChannels = rec.channels
            }
        }
        writerHandle = try {
            val stored = crop.resolve(frameSize.width, pictureRows, binActive)
            if (rawLite) {
                val chip = if (android.os.Build.VERSION.SDK_INT >= 33) RawLiteEncoder.hardware else null
                checkNotNull(chip) { "This phone cannot record RAW Lite" }
                if (android.os.Build.VERSION.SDK_INT >= 33) lite = RawLiteEncoder(chip.name,
                    RawLiteWindow.of(frameSize.width, stored.top, stored.height, chip.maxWidth, chip.maxHeight), fps,
                    (0 until 4).map { LapisRootSession.storageBlack(chars, it) }.average().toFloat(),
                    requireNotNull(LapisRootSession.storageWhite(chars)).toFloat(), crawBitDepth)
            }
            val window = lite?.window
            val meta = CrawMetadata.withMember(CrawMetadata.container(
                containerMetadataJson, chars, realtime, audioRate,
                audioChannels, hasMotionStream, orientation,
                audioFloat = audio?.isFloat == true,
                storedWidth = window?.width ?: if (binActive) frameSize.width / 2 else frameSize.width,
                storedHeight = window?.height ?: if (binActive) stored.height / 2 else stored.height,
                cameraId = videoRoute.physicalCameraId ?: videoRoute.openCameraId, fps = fps,
                colorTransform = CameraColorRepair.recentTransform(chars)
            ), "raw_lite", lite?.json())
            directOutput?.let { CrawWriter.openFd(it.descriptor.fd, meta) }
                ?: CrawWriter.open(requireNotNull(output).absolutePath, meta)
        } catch (e: Exception) {
            shutdownStreams()
            lite?.close()
            lite = null
            throw e
        }

        // Urgent-display like the encode workers: this thread services 30fps
        // acquisition, the VF fan-out and all result callbacks — preempting
        // it (default priority) drops frames the encoders could have kept.
        val thread = HandlerThread(
            "RawVideoCam", android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY
        ).apply { start() }
        camThread = thread
        val handler = Handler(thread.looper)
        camHandler = handler

        val r = RawReaderUsage.videoReader(
            appContext, cameraManager, videoRoute.openCameraId,
            frameSize.width, frameSize.height, READER_MAX_IMAGES, sensorMode?.direct == true
        )
        reader = r
        sensorRun = sensorMode?.let { SensorVideoRun(it, chars, { refreshVideoRequest() }, ::failRecording) }
        sensorPreview = sensorRun?.companion ?: LapisVideoPreview.create(lapisLease?.spec,handler)
        // Pooled payload buffers, sized for the worst case (near-incompressible
        // frame); overflow drops the frame instead of growing. Bayer-binned
        // takes size from the encoded (half-res) extent — the tallest binned
        // window is the % 8-trimmed full height; RGB-binned takes encode a
        // full-size cell frame (SPEC 3.8).
        val halfBound = binActive && !binRgbActive
        val boundW = if (halfBound) frameSize.width / 2 else frameSize.width
        val boundH =
            if (halfBound) frameSize.height / 8 * 8 / 2 else frameSize.height
        val ew = (boundW + 63) / 64 * 64
        val payloadBound =
            (ew.toLong() * boundH * 2 + ew * boundH / 4 + 65536)
                .coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        payloadPool = PayloadPool(
            floor = workers + 2,
            ceiling = PayloadPool.ceilingFor(workers, android.os.Process.is64Bit()),
            create = { CrawWriter.payloadMap(payloadBound)?.order(java.nio.ByteOrder.nativeOrder()) },
            destroy = CrawWriter::payloadUnmap,
        )
        workerCount = workers
        updateMemoryBudget()
        for (i in 0 until MAX_WORKERS) {
            inflightSeq.set(i, -1L)
            workerParked.set(i, 0)
        }
        recordingActive = true
        vfView?.setRecordingPriorityBoost(true)
        vfView?.expectFrameInterval(1_000_000_000L / fps)
        accepting = true
        r.setOnImageAvailableListener({ rd ->
            // One at a time: outstanding images stay <= queueLimit + workers in
            // hand, under READER_MAX_IMAGES with a margin, so backpressure (debug
            // builds, thermal throttle) causes drops — never a reader wedge.
            while (true) {
                val img = try {
                    rd.acquireNextImage()
                } catch (e: IllegalStateException) {
                    Log.w(TAG, "reader saturated under backpressure, pending dropped")
                    break
                } ?: break
                if (!accepting) {
                    RawImageOwnership.release(img)
                    continue
                }
                val rootSpec=lapisLease?.spec
                if(rootSpec!=null) {
                    val verified=try { rootSpec.accepts(img) } catch (failure:Exception) {
                        RawImageOwnership.release(img);failRecording(failure);break
                    }
                    if(!verified) { RawImageOwnership.release(img);continue }
                }
                if (sensorRun?.accepts(img) == false) { RawImageOwnership.release(img); continue }
                acquired.incrementAndGet()
                countCameraGap(img.timestamp)
                // Viewfinder fan-out (camera thread, the VF's own contract):
                // adopt into the shared lease registry, offer EVERY frame for
                // display (GPU path borrows zero-copy, CPU path samples
                // synchronously), then hand to the encode queue. Workers
                // release the camera ref after encoding; native close fires
                // when the GPU lease (if any) also returns. Never blocks,
                // never copies.
                // Recording first when the encode queue is saturated: the
                // viewfinder offer runs on this (camera) thread, and spending
                // its milliseconds sampling while frames are being dropped
                // delays the next acquisition. The preview is latest-only, so
                // it resumes at full rate as soon as the queue drains.
                vfView?.takeUnless { monitoringSuspended || encodeQueue.size >= queueLimit || !RawVideoPerformance.offerPreview(lastPreviewOfferNs,img.timestamp,fps) }?.let { view ->
                    lastPreviewOfferNs=img.timestamp
                    try {
                        RawImageOwnership.adopt(img, rd)
                        try {
                            // The standalone recorder opens its own sensor mode. Replace
                            // any calibration left on this view by the photo session.
                            view.setSensorLevels(vfLevels)
                            val result = synchronized(resultLock) { captureResults[img.timestamp] }
                            view.offer(img, chars, result)
                            previewFramesOffered++
                        } catch (e: Exception) {
                            Log.w(TAG, "vf offer failed: ${e.message}")
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "vf adopt failed: ${e.message}")
                    }
                }
                if (!monitoringSuspended && onFocusPeaking != null) {
                    RawImageOwnership.adopt(img, rd)
                    recordingPeaking.offer(img, chars,
                        focusPeakingEnabled && videoManual.focusDiopters != null, onFocusPeaking,
                        result = synchronized(resultLock) { captureResults[img.timestamp] })
                }
                if (!monitoringSuspended && rawExposureSettings.enabled) {
                    RawImageOwnership.adopt(img, rd)
                    val meteredCrop = crop.resolve(img.width, pictureRows, binActive)
                    recordingExposure.offer(img, chars, result = synchronized(resultLock) { captureResults[img.timestamp] },
                        meterCrop = intArrayOf(0, meteredCrop.top, img.width, meteredCrop.height), cameraId = cameraId)
                }
                val plane = img.planes[0]
                if (plane.pixelStride != 2) {
                    Log.w(TAG, "dropping packed plane pixelStride=${plane.pixelStride}")
                    RawImageOwnership.release(img)
                    dropped.incrementAndGet()
                    continue
                }
                val window = lite?.window
                val resolved = window?.let { VideoCrop.Resolved(it.top, it.height, it.width) }
                    ?: crop.resolve(frameSize.width, pictureRows, binActive)
                val ts = img.timestamp
                // Container timestamp origin: first queued frame (volatile
                // write; the queue hands happens-before to the workers).
                // A later-skipped head only shifts the first committed
                // frame to a small positive offset — still relative.
                if (timeOriginNs == Long.MIN_VALUE) timeOriginNs = ts
                // Per-frame lens-shading triplet over this frame's own crop
                // (a few thousand bilinear samples, far below the encode
                // cost). Any failure records this frame without the map.
                val shadingGrid = try {
                    val snap = lensShading
                    val cfa = shadingCfa
                    val active = shadingActive
                    if (snap != null && cfa != null && active != null) {
                        CrawLensShading.resample(
                            snap, cfa, active, sensorMode?.sensorWidth ?: frameSize.width, sensorMode?.sensorHeight ?: frameSize.height,
                            resolved.top + (sensorMode?.sensorTop ?: 0), resolved.height,
                            (sensorMode?.sensorLeft ?: 0) + (window?.left ?: 0), window?.width ?: frameSize.width
                        )
                    } else null
                } catch (_: Exception) {
                    null
                }
                // Frame JSON carries ENCODED dimensions: the binned
                // extent when binActive, so decoders size the payload
                // correctly (`originalWidth`/`rowStride` derive from these).
                val encW = window?.width ?: if (binActive) frameSize.width / 2 else frameSize.width
                val encH = if (binActive) resolved.height / 2 else resolved.height
                var dctSlot = -1
                dct?.let { d ->
                    if (resolved.height == d.height) {
                        val slot = d.acquire()
                        if (slot >= 0 && d.submit(slot, plane.buffer, plane.rowStride, resolved.top,
                                dctLevels, dctWhite, dctGreenQuad)) dctSlot = slot
                        else if (slot < 0) d.resetHistory()
                    }
                }
                val task = EncodeTask(
                    seq = nextSeq++,
                    image = img,
                    src = plane.buffer,
                    size = plane.buffer.remaining(),
                    width = frameSize.width,
                    height = frameSize.height,
                    stride = plane.rowStride,
                    cropTop = resolved.top,
                    cropHeight = resolved.height,
                    timestampNs = ts,
                    frameJson = "{\"width\":$encW," +
                        "\"height\":$encH," +
                        "\"timestamp\":$ts," +
                        "\"crop\":\"${crop.name}\"" +
                        "}",
                    shading = shadingGrid,
                    dctSlot = dctSlot,
                )
                if (encodeQueue.size >= queueLimit || !encodeQueue.offer(task)) {
                    // Latest-wins for video: drop the oldest queued frame.
                    // (Poison only enters after accepting=false, when nothing
                    // is offered anymore — but never drop it if seen.)
                    when (val old = encodeQueue.poll()) {
                        is EncodeTask -> { releaseDct(old); RawImageOwnership.release(old.image) }
                        null -> Unit
                        else -> encodeQueue.offer(old)
                    }
                    dropped.incrementAndGet()
                    if (!encodeQueue.offer(task)) {
                        releaseDct(task)
                        RawImageOwnership.release(img)
                        dropped.incrementAndGet()
                    }
                }
            }
        }, handler)

        try {
            device = openCamera(handler)
            session = createSession(handler)
            space = openSpace()
            commitThread = Thread(::commitLoop, "RawVideoCommit").apply { start() }
            memoryThread = Thread(::memoryLoop, "RawVideoMemory").apply { start() }
            encodeThreads = Array(workers) { index ->
                Thread({ workerLoop(index) }, "RawVideoEncode-$index").apply { start() }
            }
            val charsAtStart = chars
            tapFocus.reset()
            val startDevice = device!!
            fun recordRequest() = startDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                addTarget(sensorRun?.cameraSurface(r) ?: r.surface)
                sensorPreview?.surface?.let { addTarget(it) }
                applyVideoManualToRequest(this, charsAtStart)
            }
            val req = recordRequest().build()
            val afTrace = AfTrace(TAG, "RAW Video")
            val callback = object : CameraCaptureSession.CaptureCallback() {
                private val diagnostics = CameraResultDiagnostics(cameraId, "raw-video")
                override fun onCaptureCompleted(session: CameraCaptureSession,
                    request: CaptureRequest, result: TotalCaptureResult) {
                    diagnostics.result(request, result)
                    afTrace.onResult(result)
                    val frameResult = videoRoute.frameResult(result)
                    val ts = frameResult.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
                    LapisRootSession.realIso(videoRoute.characteristics, frameResult.get(CaptureResult.SENSOR_SENSITIVITY))?.let { liveIso = it }
                    frameResult.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { liveShutterNanos = it }
                    sensorFrameNs = frameResult.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L
                    sensorRun?.onResult(frameResult)
                    synchronized(resultLock) {
                        captureResults[ts] = frameResult
                        while (captureResults.size > 64) captureResults.pollFirstEntry()
                        resultLock.notifyAll()
                    }
                }
            }
            repeatingCallback = callback
            session!!.setRepeatingRequest(req, callback, handler)
            sendTapTriggers(session!!, req, tapped = false, handler, ::recordRequest)
            sensorRun?.let { run -> handler.postDelayed({ run.checkAlive() }, SensorVideoRun.ALIVE_MS) }
        } catch (e: Exception) {
            abortPipelineThreads()
            teardown()
            throw e
        }
    }

    /**
     * Start-failure path (V2, docs/refactor/video-study.md): the encode and
     * commit threads start before setRepeatingRequest, and [teardown] only
     * forgets them. Without this the workers block in take() forever and the
     * committer polls a writer that teardown closes underneath it. Both
     * loops exit on interrupt; queued frames go back to the reader.
     */
    private fun releaseDct(task: EncodeTask) {
        if (task.dctSlot >= 0) dct?.release(task.dctSlot)
    }

    /**
     * Counts frames the camera skipped: gaps of more than one and a half frame
     * periods. A longer exposure lowers the sensor's frame rate, so its own frame
     * duration is the measure when it is longer. Camera thread only.
     */
    private fun countCameraGap(ts: Long) {
        val previous = lastSensorTs
        lastSensorTs = ts
        if (previous == Long.MIN_VALUE) return
        val missing = RawVideoPerformance.missingFrames(ts - previous, fps, sensorFrameNs)
        if (missing > 0) {
            cameraGaps.addAndGet(missing)
            Log.w(TAG, "camera left out $missing frame(s) before ts=$ts")
        }
    }

    /**
     * Keeps the stall buffers within the phone's free memory and gives them back when
     * the take runs smoothly. Own low-priority thread: the system call and the
     * unmapping must never delay the camera, an encoder or the committer.
     */
    private fun memoryLoop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
        var rounds = 0
        while (accepting) {
            try { Thread.sleep(MEMORY_CHECK_MS) } catch (_: InterruptedException) { return }
            updateMemoryBudget()
            if (++rounds % TRIM_ROUNDS == 0) payloadPool.trim()
        }
    }

    private fun openSpace(): RecordingSpace? = try {
        freeDiskBytes = 0L
        val fd = directOutput?.descriptor ?: outputFile?.let {
            android.os.ParcelFileDescriptor.open(it, android.os.ParcelFileDescriptor.MODE_READ_WRITE)
        }.also { spaceFile = it }
        fd?.let { RecordingSpace(it.fd) }
    } catch (e: Exception) {
        Log.w(TAG, "no disk space reservation: ${e.message}")
        null
    }

    /** After the container is closed, so that the reserved rest behind the footer is freed. */
    private fun closeSpace() {
        try { space?.release() } catch (e: Exception) { Log.w(TAG, "reserved space not released: ${e.message}") }
        space = null
        try { spaceFile?.close() } catch (_: Exception) {}
        spaceFile = null
    }

    private fun updateMemoryBudget() {
        val manager = appContext?.getSystemService(android.app.ActivityManager::class.java)
        val budget = if (manager == null) 0L else {
            val info = android.app.ActivityManager.MemoryInfo().also(manager::getMemoryInfo)
            PayloadPool.budgetFor(info.availMem, info.threshold, info.lowMemory || manager.isLowRamDevice)
        }
        payloadPool.setBudget(budget)
        queueLimit = if (workerCount > 3 || budget < MIN_DEEP_BUDGET) QUEUE_CAP_LOW else QUEUE_CAP
    }

    private fun abortPipelineThreads() {
        accepting = false
        for (t in encodeThreads) t?.interrupt()
        for (t in encodeThreads) {
            try { t?.join(2_000) } catch (_: InterruptedException) {}
        }
        commitThread?.interrupt()
        try { commitThread?.join(2_000) } catch (_: InterruptedException) {}
        while (true) {
            val item = encodeQueue.poll() ?: break
            if (item is EncodeTask) { releaseDct(item); RawImageOwnership.release(item.image) }
        }
    }

    fun stop(): Stats {
        accepting = false
        try {
            session?.stopRepeating()
        } catch (_: Exception) {
        }
        // Flush: abort pending captures so the encode thread drains quickly.
        try {
            session?.abortCaptures()
        } catch (_: Exception) {
        }
        // Stop producers first so nothing new enters the queues: audio
        // chunks are all queued before the committer is asked to drain.
        val audioStats = try {
            audio?.stop()
        } catch (_: Exception) {
            null
        }
        audio = null
        val motionStats = try {
            // Sensors off; buffered samples stay queued for the final drain.
            motion?.stop()
        } catch (_: Exception) {
            null
        }
        // One poison per worker; blocking puts complete as workers take.
        try {
            repeat(encodeThreads.size) { encodeQueue.put(Poison) }
        } catch (_: InterruptedException) {
        }
        for (t in encodeThreads) {
            try {
                t?.join(15_000)
            } catch (_: InterruptedException) {
            }
        }
        // The committer exits on its own once workers are done and every
        // queue is drained; interrupt as a backstop so close() can't race it.
        try {
            commitThread?.join(5_000)
        } catch (_: InterruptedException) {
        }
        if (commitThread?.isAlive == true) {
            commitThread?.interrupt()
            try {
                commitThread?.join(5_000)
            } catch (_: InterruptedException) {
            }
        }
        val handle = writerHandle
        writerHandle = 0L
        try {
            if (handle != 0L) CrawWriter.close(handle)
            closeSpace()
        } finally {
            teardown()
        }
        writeFailure?.let { throw java.io.IOException("Recording write failed", it) }
        gcsvText = try {
            gcsv?.render(android.os.Build.MODEL, android.os.Build.MANUFACTURER)
        } catch (e: Exception) {
            Log.w(TAG, "gcsv render failed: ${e.message}"); null
        }
        gcsv = null
        // Propagate finalization failures so callers retain, rather than publish,
        // a potentially incomplete local recording.
        // containerFrames = committed in-order frames (footer == encoded - latePurged).
        val encodedCount = encoded.get()
        val lateCount = latePurged.get()
        // stop() runs on the VideoStop thread, so a synchronous PSS sample is safe here.
        MemoryLeakDiagnostics.sample(
            "rawvideo-stop",
            extra = "acq=${acquired.get()} enc=$encodedCount drop=${dropped.get()} camGap=${cameraGaps.get()} autoLive=$autoLiveFrames poolPeak=${payloadPool.peak}"
        )
        return Stats(
            framesAcquired = acquired.get(),
            framesEncoded = encodedCount,
            framesDropped = dropped.get(),
            cameraGaps = cameraGaps.get(),
            commitSkipped = commitSkipped.get(),
            latePurged = lateCount,
            audioChunks = audioChunks.get(),
            audioFrames = audioFrames.get(),
            audioDropped = audioDropped.get(),
            gyroSamples = gyroSamples.get(),
            accelSamples = accelSamples.get(),
            hasAudio = hasAudioStream,
            hasMotion = motionStats != null &&
                (motionStats.gyroSamples > 0 || motionStats.accelSamples > 0),
            containerFrames = (encodedCount - lateCount).toLong(),
            fileBytes = recordingBytes(),
        ).also {
            motion = null
            Log.i(
                TAG, "stop: audio chunks=${audioStats?.chunks} frames=${audioStats?.frames} " +
                    "motion gyro=${motionStats?.gyroSamples} accel=${motionStats?.accelSamples}"
            )
        }
    }

    /** Latest mic peak 0..1 for HUD meters (0 when silent); safe any thread. */
    fun audioLevel(): Float = audio?.lastPeak ?: 0f

    /** Latest stereo peaks [L, R] in dBFS (float input may exceed 0), or null without audio. */
    fun audioLevelsDbfs(): FloatArray? = audio?.let { floatArrayOf(it.lastPeakDbfsL, it.lastPeakDbfsR) }

    fun exposureCompensationStep(): Float? =
        (vfChars ?: videoRoute.characteristics)
            .get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat()

    /**
     * Photo-tile range for the live slider while rolling. Uses this take's
     * characteristics (the stills controller is stopped, so its ranges are
     * null). Shutter caps at the 1/[FPS] frame budget.
     */
    fun videoControlRange(control: ManualControl): ManualControlRange? {
        val chars = try {
            vfChars ?: videoRoute.characteristics
        } catch (_: Exception) {
            return null
        }
        return VideoManualControls.controlRange(
            control, chars, fps, videoManual, videoLocks,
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
        val chars = try {
            vfChars ?: videoRoute.characteristics
        } catch (_: Exception) {
            return
        }
        handler.post {
            try {
                fun recordRequest() = dev.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                    addTarget(surf)
                    sensorPreview?.surface?.let { addTarget(it) }
                    applyVideoManualToRequest(this, chars)
                }
                val req = recordRequest().build()
                sess.setRepeatingRequest(req, repeatingCallback, handler)
                sendTapTriggers(sess, req, tapped, handler, ::recordRequest)
            } catch (e: Exception) {
                Log.w(TAG, "video manual refresh failed: ${e.message}")
            }
        }
    }

    /** Reused by [refreshVideoRequest]; a null callback there silently ended result pairing. */
    private var repeatingCallback: CameraCaptureSession.CaptureCallback? = null

    internal fun applyVideoManualToRequest(
        builder: CaptureRequest.Builder,
        chars: CameraCharacteristics,
    ) {
        // V3 (docs/refactor/video-study.md): same pick as EncodedVideoRecorder.
        // Exact (FPS, FPS) whenever advertised, so every device that worked
        // before gets the identical request; otherwise the narrowest range
        // containing FPS instead of an unadvertised fixed range.
        val available = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.map { it.lower to it.upper } ?: emptyList()
        val picked = EncodedVideoProbe.fixedFpsRange(fps, available) ?: (fps to fps)
        // When the HAL advertises an exact fixed (fps, fps) range, the frame
        // duration is the requested period: the static stream minimum is a
        // worst-case guarantee across modes (50 ms for full-res RAW on
        // MT6878, which still advertises and delivers [30,30]), and honoring
        // it here would cap manual/locked takes at 20 fps.
        val exactAdvertised = available.any { it.first == fps && it.second == fps }
        VideoManualControls.applyToRequest(
            builder, chars, fps, picked, videoManual, videoLocks,
            videoMeteredIso, videoMeteredShutterNanos, videoMeteredFocus,
            streamMinFrameDurationNanos = if(lapisLease?.spec?.video==true || exactAdvertised) 1_000_000_000L/fps else runCatching { chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputMinFrameDuration(android.graphics.ImageFormat.RAW_SENSOR, frameSize) }.getOrNull() ?: 0L,
        )
        tapFocus.applyRegions(builder, videoRoute, openedCharacteristics)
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
     * or manual) follow that point for the rest of the take. The monitor shows the whole RAW
     * frame (crops are encoder-side), so no gate applies.
     */
    fun focusAt(viewX: Float, viewY: Float) {
        val c = try { vfChars ?: videoRoute.characteristics } catch (_: Exception) { return }
        // The preview shows the picture of the mode, the point counts over the full sensor area.
        val gate = sensorMode?.let { floatArrayOf(it.sensorLeft.toFloat() / it.sensorWidth, it.sensorTop.toFloat() / it.sensorHeight,
            (it.sensorLeft + it.width).toFloat() / it.sensorWidth, (it.sensorTop + it.rows).toFloat() / it.sensorHeight) }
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

    fun snapshot(): VideoStats = VideoStats(
        recording = device != null,
        elapsedMs = if (startRealtimeMs == 0L) 0L
        else SystemClock.elapsedRealtime() - startRealtimeMs,
        fps = fpsEstimate,
        frameIntervalMs = intervalMsEstimate,
        encodeMsAvg = encodeMsAvg,
        encodeMsMax = encodeMsMax,
        resultWaitMsAvg = resultWaitMsAvg,
        resultWaitMsMax = resultWaitMsMax,
        closeMsAvg = closeMsAvg,
        closeMsMax = closeMsMax,
        writeMsAvg = writeMsAvg,
        writeMsMax = writeMsMax,
        framesAcquired = acquired.get(),
        framesEncoded = encoded.get(),
        framesDropped = dropped.get(),
        cameraGaps = cameraGaps.get(),
        commitSkipped = commitSkipped.get(),
        latePurged = latePurged.get(),
        queueDepth = encodeQueue.size,
        reorderDepth = synchronized(reorderLock) { reorder.size },
        fileBytes = recordingBytes(),
        audioChunks = audioChunks.get(),
        audioFrames = audioFrames.get(),
        gyroSamples = gyroSamples.get(),
        accelSamples = accelSamples.get(),
        cropLabel = crop.label,
    )

    fun sensorOrientation(): Int = try {
        videoRoute.characteristics
            .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
    } catch (_: Exception) {
        0
    }

    private fun onAudioChunk(chunk: AudioPcmRecorder.Chunk) {
        // Frames outrank audio under pressure: a full queue drops the 43ms
        // audio chunk (audible gap counter), never a frame. The committer
        // drains this queue every pass, so 32 deep is plenty.
        if (!audioQueue.offer(chunk)) audioDropped.incrementAndGet()
    }

    /** The capture result of this exact exposure; images and results arrive in either order. */
    private fun awaitResult(timestampNs: Long): CaptureResult = synchronized(resultLock) {
        val deadline = SystemClock.elapsedRealtime() + RESULT_WAIT_MS
        while (!captureResults.containsKey(timestampNs)) {
            val remaining = deadline - SystemClock.elapsedRealtime()
            if (remaining <= 0) break
            resultLock.wait(remaining)
        }
        captureResults.remove(timestampNs)
    } ?: error("Missing capture result for $timestampNs")

    private fun workerLoop(index: Int) {
        // Urgent-display priority: sustained 30fps pipeline work must stay
        // on big/mid cores. Under thermal pressure the scheduler exiles
        // default-priority threads to little cores where the same encode
        // runs ~10x slower — one exiled worker then poisons every commit
        // head while the other starves on pool checkout.
        // Dense is the exception: the native encoder pins those workers to
        // the fast cluster, so exile cannot happen and priority only orders
        // big-core contention — keep them below the camera/committer threads
        // (URGENT_DISPLAY) so frame acquisition is never timesliced behind
        // saturated encoders. Unpinned codecs keep URGENT_DISPLAY.
        android.os.Process.setThreadPriority(
            if (takeCodec == CrawWriter.CODEC_DENSE) android.os.Process.THREAD_PRIORITY_DISPLAY
            else android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY
        )
        // ADPF at every fps (30 fps under heat is where workers get exiled).
        // Each worker owns every Nth frame, so its budget is N frame periods;
        // the measured span includes the GPU DCT wait for that frame.
        val cpuHint=AdpfHint.create(appContext,workerCount*AdpfHint.frameNs(fps))
        while (true) {
            if (workerParked.get(index) != 0) {
                Log.i(TAG, "encode worker $index parked, exitting")
                break
            }
            val lite = lite
            var ticket = -1L
            val item = try {
                // Video frames build on each other: the number is drawn together with the frame.
                if (lite == null) encodeQueue.take() else synchronized(liteQueueLock) {
                    encodeQueue.take().also { if (it !== Poison) ticket = lite.ticket() }
                }
            } catch (_: InterruptedException) {
                break
            }
            if (item === Poison) break
            val task = item as EncodeTask
            inflightSeq.set(index, task.seq)
            val taskStartedMs=SystemClock.elapsedRealtime()
            var buf: java.nio.ByteBuffer? = null
            var stage = "payload checkout"
            try {
                // Bounded wait: meanwhile the raw queue holds the newer frames. The
                // frame the committer waits for always gets a buffer, so frames
                // pinned behind it cannot block it. Dropping is the last resort.
                buf = try {
                    payloadPool.acquire(POOL_WAIT_MS) { task.seq == nextCommitSeq }
                } catch (_: InterruptedException) {
                    break
                }
                if (buf == null) {
                    if (dropped.incrementAndGet() % 30 == 1) {
                        Log.w(TAG, "payload pool exhausted, dropping frames")
                    }
                    continue
                }
                val t0 = SystemClock.elapsedRealtimeNanos()
                stage = "DCT denoise"
                // Denoised frames are compact: crop row 0 at buffer row 0, tight stride.
                val denoised = if (task.dctSlot >= 0) dct?.awaitOutput(task.dctSlot) else null
                if (task.dctSlot >= 0 && denoised == null) Log.w(TAG, "dct output missing seq=${task.seq}; encoding raw")
                val encSrc = denoised ?: task.src
                val encSize = denoised?.capacity() ?: task.size
                val encStride = if (denoised != null) task.width * 2 else task.stride
                val encTop = if (denoised != null) 0 else task.cropTop
                val encHeight = if (denoised != null) task.cropHeight else task.height
                // CRAW Live VL rounds by this frame's ISO, so it pairs before encoding.
                var early: CaptureResult? = null
                val noise = noiseTracker?.let { tracker ->
                    stage = "capture-result pairing"
                    val meta = awaitResult(task.timestampNs).also { early = it }
                    tracker.next(SystemClock.elapsedRealtimeNanos(), meta.get(CaptureResult.SENSOR_SENSITIVITY),
                        meta.get(CaptureResult.SENSOR_NOISE_PROFILE)
                            ?.flatMap { listOf(it.first, it.second) }?.toDoubleArray())
                }
                stage = "RAW encoding"
                val codec = autoGuard?.codec(takeCodec, CrawWriter.CODEC_LIVE, encodeQueue.size,
                    SystemClock.elapsedRealtime()) ?: takeCodec
                if (codec != takeCodec && autoLiveFrames.getAndIncrement() == 0) {
                    Log.w(TAG, "CRAW Auto: encoder behind, using CRAW Live until it has caught up")
                }
                val encodeStarted = SystemClock.elapsedRealtimeNanos()
                val litePacket = lite?.encode(ticket, encSrc, encStride, encTop, buf, noise)
                val bytes = litePacket?.bytes ?: CrawWriter.encodeFrame(
                    encSrc, encSize, task.width, encHeight, encStride,
                    encTop, task.cropHeight, buf, binActive, binCfa, crawBitDepth,
                    codec, binRgbActive, noise
                )
                autoGuard?.encoded(codec, takeCodec, (SystemClock.elapsedRealtimeNanos() - encodeStarted) / 1e6f)
                val elapsedNs=SystemClock.elapsedRealtimeNanos()-t0
                cpuHint.report(elapsedNs)
                payloadPool.wrote(buf, bytes)
                val ms = elapsedNs / 1e6f
                // Benign races on stats: worst case a slightly stale overlay.
                encodeMsAvg =
                    if (encodeMsAvg == 0f) ms else encodeMsAvg * 0.95f + ms * 0.05f
                encodeMsMax =
                    if (ms > encodeMsMax) ms else encodeMsMax * 0.999f + ms * 0.001f
                // Image and result callbacks can arrive in either order. Only write
                // calibration from this exact exposure, never a stale AWB result.
                val wait0 = SystemClock.elapsedRealtimeNanos()
                stage = "capture-result pairing"
                val result = early ?: awaitResult(task.timestampNs)
                val waitMs = (SystemClock.elapsedRealtimeNanos() - wait0) / 1e6f
                resultWaitMsAvg =
                    if (resultWaitMsAvg == 0f) waitMs else resultWaitMsAvg * 0.95f + waitMs * 0.05f
                resultWaitMsMax =
                    if (waitMs > resultWaitMsMax) waitMs else resultWaitMsMax * 0.999f + waitMs * 0.001f
                stage = "frame metadata"
                gcsv?.let { g ->
                    if (g.rollingShutterSkewNs == 0L) {
                        result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { g.rollingShutterSkewNs = it }
                    }
                }
                val baseFrameJson =
                    CrawMetadata.frame(CrawMetadata.withMember(task.frameJson, "codec",
                        "\"${CrawWriter.codecName(codec)}\""), result, timeOriginNs, videoRoute.characteristics) {
                        val chars = videoRoute.characteristics
                        val cfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
                        val black = chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
                        val white = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
                        if (cfa == null || black == null || white == null) null else
                            RawWhiteBalanceFallback.estimate(
                                encSrc.duplicate().order(java.nio.ByteOrder.nativeOrder()), encStride, 2,
                                task.width, encHeight, cfa,
                                FloatArray(4) { sensorMode?.black?.toFloat() ?: black.getOffsetForIndex(it % 2, it / 2).toFloat() },
                                (sensorMode?.white ?: white).toFloat(), RawWhiteBalanceFallback.locusFor(chars))
                    }
                // CRAW SPEC 2.1 / 2.2: the model behind a codec 6 step table, and the
                // calibrated hot pixels inside this frame's crop (full-resolution takes).
                val frameJson = CrawMetadata.withMember(
                    CrawMetadata.withMember(CrawMetadata.withMember(baseFrameJson, "raw_lite_top", litePacket?.top?.toString()),
                        "noise_model", noise?.modelJson()),
                    "hot_pixels", if (binActive || lite != null) null else hotPixelsJson(task.cropTop, task.cropHeight))
                val preview = if (previewStored) null else CrawWriter.previewPictures(
                    encSrc, encSize, task.width, encStride, encTop, task.cropHeight, binCfa,
                    videoRoute.characteristics, frameJson)
                buf.flip()
                synchronized(reorderLock) {
                    reorder[task.seq] =
                        PendingFrame(task.seq, buf, bytes, task.timestampNs, frameJson, task.shading, preview)
                    buf = null // ownership transferred to the committer
                    reorderLock.notifyAll()
                }
                encoded.incrementAndGet()
                encodeFailureStreak.set(0)
                MemoryLeakDiagnostics.rawVideoFrame()
            } catch (e: Exception) {
                val streak = encodeFailureStreak.incrementAndGet()
                dropped.incrementAndGet()
                // The Xiaomi report contained only an NPE message, hiding
                // whether native encoding or optional metadata failed. Keep
                // the first full stack and stage without flooding each frame.
                if (streak == 1 || streak % 30 == 0) {
                    Log.w(TAG, "frame failed at $stage seq=${task.seq} ts=${task.timestampNs}: ${e.message}", e)
                }
                buf?.let(payloadPool::release)
                if (streak >= 10) {
                    failRecording(java.io.IOException("RAW Video failed at $stage: ${e.message}", e))
                }
            } finally {
                lite?.finish(ticket)
                releaseDct(task)
                workerHealth.completed(index,SystemClock.elapsedRealtime()-taskStartedMs)
                inflightSeq.set(index, -1L)
                // Registry-aware: closes directly when never adopted for
                // the VF, waits out the GPU lease when borrowed.
                val close0 = SystemClock.elapsedRealtimeNanos()
                RawImageOwnership.release(task.image)
                val closeMs = (SystemClock.elapsedRealtimeNanos() - close0) / 1e6f
                closeMsAvg =
                    if (closeMsAvg == 0f) closeMs else closeMsAvg * 0.95f + closeMs * 0.05f
                closeMsMax =
                    if (closeMs > closeMsMax) closeMs else closeMsMax * 0.999f + closeMs * 0.001f
            }
        }
        cpuHint.close()
        if (workersAlive.decrementAndGet() == 0) {
            Log.i(TAG, "last encode worker exitting")
        }
        synchronized(reorderLock) { reorderLock.notifyAll() }
    }

    /**
     * Single committer: writes frames strictly in capture order (the native
     * writer rejects timestamp regressions), drains audio, drains motion.
     * A missing head with an arrived successor is skipped immediately when
     * no stage can still deliver it ([isHeadMissing]: dropped at the queue
     * or pool, or a failed encode), so one dropped frame costs a gap, never
     * a stall. A head still queued or in flight will arrive: the pool holds its
     * successors meanwhile, and [SKIP_TIMEOUT_MS] only ends a wedged encode.
     * Footer frame count == encoded - latePurged.
     */
    private fun commitLoop() {
        // Urgent-display like the encode workers: the single committer must
        // sustain the full frame rate (~30ms writes vs a 33ms budget), so it
        // cannot wait behind default-priority scheduling under full load.
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
        var headWaitStart = -1L
        while (true) {
            checkStorage()
            commitReadyHeads()
            drainAudioQueue()
            drainMotion()
            if (workersAlive.get() == 0 && encodeQueue.isEmpty() &&
                audioQueue.isEmpty() && synchronized(reorderLock) { reorder.isEmpty() }
            ) {
                break
            }
            val successor = synchronized(reorderLock) {
                reorder.keys.any { it > nextCommitSeq }
            }
            if (successor) {
                if (workersAlive.get() == 0) {
                    skipHead()
                    headWaitStart = -1L
                    continue
                }
                if (isHeadMissing(nextCommitSeq)) {
                    skipHead()
                    headWaitStart = -1L
                    continue
                }
                val now = SystemClock.elapsedRealtime()
                if (headWaitStart < 0) headWaitStart = now
                else if (now - headWaitStart > SKIP_TIMEOUT_MS) {
                    Log.w(TAG, "commit head stalled, skipping seq=$nextCommitSeq")
                    val culprit = findInflightWorker(nextCommitSeq)
                    skipHead()
                    if (culprit >= 0 && workerHealth.timedOut(culprit)) parkWorker(culprit)
                    headWaitStart = -1L
                    continue
                }
            } else {
                headWaitStart = -1L
            }
            var interrupted = false
            synchronized(reorderLock) {
                try {
                    reorderLock.wait(COMMIT_POLL_MS)
                } catch (_: InterruptedException) {
                    interrupted = true
                }
            }
            if (interrupted) break
        }
        // Final purge: late arrivals after skips are valid payloads with
        // nowhere to go — count them late-purged, return their buffers.
        synchronized(reorderLock) {
            for ((_, pend) in reorder) {
                payloadPool.release(pend.payload)
                latePurged.incrementAndGet()
            }
            reorder.clear()
        }
    }

    /**
     * Write every consecutive head from [nextCommitSeq]; purge late
     * arrivals. Committed frame timestamps are recording-relative
     * (`ts - timeOriginNs`); the reorder buffer and fps tracking stay
     * absolute. Rebasing preserves order, so the writer's strict
     * increase still holds exactly when the capture order did.
     */
    private fun commitReadyHeads() {
        while (true) {
            synchronized(reorderLock) {
                val it = reorder.entries.iterator()
                while (it.hasNext()) {
                    val e = it.next()
                    if (e.key < nextCommitSeq) {
                        payloadPool.release(e.value.payload)
                        it.remove()
                        latePurged.incrementAndGet()
                    }
                }
            }
            val pend = synchronized(reorderLock) { reorder[nextCommitSeq] } ?: break
            // Origin is always set here: a pending frame implies an
            // acquired frame, which set it. Relative ts is >= 0 by
            // capture order (a skipped head only shifts the start up).
            val relTs = pend.timestampNs - timeOriginNs
            try {
                val write0 = SystemClock.elapsedRealtimeNanos()
                space?.ensure(recordingBytes(), freeDiskBytes - storageReserveBytes)
                if (!previewStored) {
                    pend.preview?.let { CrawWriter.writeThumbnails(writerHandle, relTs, it) }
                    previewStored = true
                }
                CrawWriter.writeFrame(
                    writerHandle, pend.payload, pend.bytes, relTs, shadingRef(pend, relTs)
                )
                val writeMs = (SystemClock.elapsedRealtimeNanos() - write0) / 1e6f
                writeMsAvg =
                    if (writeMsAvg == 0f) writeMs else writeMsAvg * 0.95f + writeMs * 0.05f
                writeMsMax =
                    if (writeMs > writeMsMax) writeMs else writeMsMax * 0.999f + writeMs * 0.001f
                updateCommitFps(pend.timestampNs)
                // Catching up after a stall takes many frames; audio must not overflow.
                drainAudioQueue()
            } catch (e: Exception) {
                Log.w(TAG, "frame commit failed: ${e.message}")
                failRecording(e)
            } finally {
                payloadPool.release(pend.payload)
            }
            synchronized(reorderLock) { reorder.remove(nextCommitSeq) }
            nextCommitSeq++
        }
    }

    /**
     * Advance past a missing head; its buffer (if any) returns to the pool.
     * A head that arrived while skipping counts late-purged (it was
     * encoded); a genuinely absent head counts skipped (a capture gap).
     */
    private fun skipHead() {
        var late = false
        synchronized(reorderLock) {
            reorder.remove(nextCommitSeq)?.let {
                payloadPool.release(it.payload)
                late = true
            }
        }
        nextCommitSeq++
        if (late) latePurged.incrementAndGet()
        else commitSkipped.incrementAndGet()
    }

    /** Which worker (if any) is still grinding the given sequence. */
    private fun findInflightWorker(seq: Long): Int {
        for (i in 0 until workerCount) {
            if (inflightSeq.get(i) == seq) return i
        }
        return -1
    }

    /**
     * True when no pipeline stage can still deliver [seq]: no worker holds
     * it, it sits in neither the reorder buffer nor the encode queue. Only
     * call with an arrived successor: sequence numbers are assigned in
     * capture order and the queue is FIFO, so a successor in hand proves
     * [seq] left every transit window long ago — it was dropped (queue or
     * pool pressure) or its encode failed, never merely delayed.
     */
    private fun isHeadMissing(seq: Long): Boolean {
        if (findInflightWorker(seq) >= 0) return false
        synchronized(reorderLock) {
            if (reorder.containsKey(seq)) return false
        }
        // Weakly-consistent scan: a missed racing offer only delays the
        // skip to the timeout backstop, never corrupts order.
        for (item in encodeQueue) {
            if (item is EncodeTask && item.seq == seq) return false
        }
        return true
    }

    /**
     * Park a pathologically slow worker (thermal little-core exile): it
     * finishes its current frame, then exits. The survivor runs solo and
     * ordered — a brief gap, then full speed, instead of endless skips.
     * If every worker gets parked, the take ends early with a valid file.
     */
    private fun parkWorker(index: Int) {
        if (workerParked.compareAndSet(index, 0, 1)) {
            Log.w(TAG, "parking slow encode worker $index")
        }
    }

    private fun updateCommitFps(ts: Long) {
        // Median interval over the trailing window (see RawVideoPerformance.medianNs):
        // robust to the sensor's occasional single omitted frames, which made the
        // old EMA flicker to ~27-29 fps ("not locked") while nothing was dropped.
        // Cost per committed frame: one ring write plus sorting <=89 intervals
        // (~1-2 us) on this thread, whose frame budget is dominated by the write.
        fpsWindow[fpsWindowHead] = ts
        fpsWindowHead = (fpsWindowHead + 1) % FPS_WINDOW_FRAMES
        if (fpsWindowCount < FPS_WINDOW_FRAMES) fpsWindowCount++
        if (fpsWindowCount >= 3) {
            val oldest = (fpsWindowHead - fpsWindowCount + FPS_WINDOW_FRAMES) % FPS_WINDOW_FRAMES
            var prev = fpsWindow[oldest]
            var n = 0
            for (i in 1 until fpsWindowCount) {
                val cur = fpsWindow[(oldest + i) % FPS_WINDOW_FRAMES]
                fpsIntervalScratch[n++] = cur - prev
                prev = cur
            }
            val medianNs = RawVideoPerformance.medianNs(fpsIntervalScratch, n)
            if (medianNs > 0.0) {
                intervalMsEstimate = (medianNs / 1e6).toFloat()
                fpsEstimate = (1e9 / medianNs).toFloat()
            }
        }
        // Once per second of sensor time: where frames go (camera -> encode -> commit).
        if (ts - lastStatsLogTs >= 1_000_000_000L) {
            lastStatsLogTs = ts
            Log.i(TAG, String.format(java.util.Locale.US,
                "rec acq=%d enc=%d drop=%d camGap=%d skip=%d purged=%d q=%d reorder=%d pool=%d/%d/%dMB encMs=%.1f/%.1f " +
                    "writeMs=%.1f/%.1f waitMs=%.1f/%.1f fps=%.1f",
                acquired.get(), encoded.get(), dropped.get(), cameraGaps.get(), commitSkipped.get(), latePurged.get(),
                encodeQueue.size, synchronized(reorderLock) { reorder.size }, payloadPool.slots, payloadPool.peak,
                payloadPool.memoryBytes shr 20, encodeMsAvg, encodeMsMax,
                writeMsAvg, writeMsMax, resultWaitMsAvg, resultWaitMsMax, fpsEstimate))
        }
    }

    private fun drainAudioQueue() {
        if (writerHandle == 0L) return
        val origin = timeOriginNs
        var chunk = audioQueue.poll()
        while (chunk != null) {
            // Recording-relative like frames; pre-roll without video is
            // dropped so both timelines start together (PhotonCamera rule).
            val rel = if (origin == Long.MIN_VALUE) -1 else chunk.timestampNs - origin
            if (rel < 0) {
                audioDropped.incrementAndGet()
            } else try {
                CrawWriter.writeAudio(
                    writerHandle, chunk.data, chunk.frames, chunk.channels, rel,
                    float = chunk.float
                )
                audioChunks.incrementAndGet()
                audioFrames.addAndGet(chunk.frames.toLong())
            } catch (e: Exception) {
                Log.w(TAG, "audio write failed: ${e.message}")
            }
            chunk = audioQueue.poll()
        }
    }

    /** Called on the committer thread: chunk buffered motion into the container. */
    private fun drainMotion() {
        val rec = motion ?: return
        if (writerHandle == 0L) return
        val origin = timeOriginNs
        var chunk = rec.drainGyro()
        while (chunk != null) {
            try {
                rebaseMotion(chunk, origin)?.let {
                    CrawWriter.writeGyro(
                        writerHandle, it.timestampsNs, it.axes, it.count
                    )
                    gcsv?.addGyro(it.timestampsNs, it.axes, it.count)
                    gyroSamples.addAndGet(it.count.toLong())
                }
            } catch (e: Exception) {
                Log.w(TAG, "gyro write failed: ${e.message}")
                break
            }
            chunk = rec.drainGyro()
        }
        var accel = rec.drainAccel()
        while (accel != null) {
            try {
                rebaseMotion(accel, origin)?.let {
                    CrawWriter.writeAccel(
                        writerHandle, it.timestampsNs, it.axes, it.count
                    )
                    gcsv?.addAccel(it.timestampsNs, it.axes, it.count)
                    accelSamples.addAndGet(it.count.toLong())
                }
            } catch (e: Exception) {
                Log.w(TAG, "accel write failed: ${e.message}")
                break
            }
            accel = rec.drainAccel()
        }
    }

    /**
     * Recording-relative copy of a motion chunk, or null when the whole
     * chunk predates video. Samples are ascending and the origin is fixed,
     * so pre-roll is always a leading run — skip it, keep the rest.
     */
    private fun rebaseMotion(chunk: MotionRecorder.Chunk, origin: Long): MotionRecorder.Chunk? {
        if (origin == Long.MIN_VALUE) return null
        var start = 0
        while (start < chunk.count && chunk.timestampsNs[start] < origin) start++
        if (start >= chunk.count) return null
        val n = chunk.count - start
        val ts = LongArray(n) { i -> chunk.timestampsNs[start + i] - origin }
        val ax = chunk.axes.copyOfRange(start * 3, chunk.count * 3)
        return MotionRecorder.Chunk(ts, ax, n)
    }

    /** Committer thread: V4 free-space check, every [STORAGE_CHECK_MS]. */
    private fun checkStorage() {
        if (storageLow) return
        val now = SystemClock.elapsedRealtime()
        if (now - lastSpaceCheckMs < STORAGE_CHECK_MS) return
        lastSpaceCheckMs = now
        val file = outputFile
        val free = try { directOutput?.freeBytes() ?: file?.let(::freeBytes) ?: return }
        catch (e: Exception) { failRecording(e); return }
        freeDiskBytes = free
        // Direct recording needs only drain/footer headroom, never a second file.
        if (free >= storageReserveBytes) return
        storageLow = true
        // Stop admitting: queued and in-flight frames still commit, and
        // stop() writes the footer and index into the reserve.
        accepting = false
        Log.w(TAG, "storage low: ${free shr 20} MB free, stopping take")
        try {
            onStorageLow?.invoke()
        } catch (e: Exception) {
            Log.w(TAG, "storage-low callback failed: ${e.message}")
        }
    }

    private fun freeBytes(output: File): Long =
        output.absoluteFile.parentFile?.usableSpace ?: Long.MAX_VALUE

    private fun shutdownStreams() {
        try {
            audio?.stop()
        } catch (_: Exception) {
        }
        audio = null
        try {
            motion?.stop()
        } catch (_: Exception) {
        }
        motion = null
    }

    private val videoRoute: VideoCameraRoute by lazy {
        requireNotNull(resolveVideoCameraRoute(cameraManager, cameraId)) {
            "RAW Video route $cameraId is unavailable"
        }
    }

    private fun openCamera(handler: Handler): CameraDevice {
        val latch = CountDownLatch(1)
        var opened: CameraDevice? = null
        var error: String? = null
        (appContext?.let { PackageSpoof.cameraManager(it, cameraManager) } ?: cameraManager).openCamera(videoRoute.openCameraId, object : CameraDevice.StateCallback() {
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
        val config = if (Build.VERSION.SDK_INT >= 28) {
            SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                listOf(videoRoute.bind(OutputConfiguration(sensorRun?.cameraSurface(reader!!) ?: reader!!.surface))) + listOfNotNull(sensorPreview?.surface?.let { videoRoute.bind(OutputConfiguration(it)) }),
                // Use the camera handler executor for session callbacks.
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
                listOf(reader!!.surface),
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
        accepting = false
        recordingActive = false
        vfView?.setRecordingPriorityBoost(false)
        recordingPeaking.close()
        recordingExposure.close()
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
        try {
            device?.close()
        } catch (_: Exception) {
        }
        device = null
        runCatching { sensorPreview?.close() };sensorPreview=null
        sensorRun?.close();sensorRun=null
        lapisLease?.close()
        try {
            reader?.close()
        } catch (_: Exception) {
        }
        reader = null
        // Direct payload buffers otherwise remain strongly reachable until the
        // stopped recorder itself is collected. Clear only once all users exited;
        // a timed-out worker must retain its storage until it finishes (the pool
        // frees that slot when it comes back).
        memoryThread?.interrupt()
        memoryThread = null
        val idle = encodeThreads.none { it?.isAlive == true } && commitThread?.isAlive != true
        if (::payloadPool.isInitialized) payloadPool.close(abandon = idle)
        if (idle) {
            synchronized(reorderLock) { reorder.clear() }
            synchronized(resultLock) { captureResults.clear() }
            while (true) {
                val task = encodeQueue.poll() ?: break
                if (task is EncodeTask) { releaseDct(task); RawImageOwnership.release(task.image) }
            }
            audioQueue.clear()
            lastShading = null
            // Workers are gone: no slot can still be read.
            dct?.close()
            dct = null
            lite?.close()
            lite = null
        }
        encodeThreads = emptyArray()
        commitThread = null
        shutdownStreams()
        try {
            camThread?.quitSafely()
        } catch (_: Exception) {
        }
        camThread = null
        camHandler = null
        closeSpace()
        // If start failed before stop(), never leave a truncated file handle open.
        val handle = writerHandle
        writerHandle = 0L
        if (handle != 0L) {
            try {
                CrawWriter.close(handle)
            } catch (_: Exception) {
            }
        }
    }

    companion object {
        private const val TAG = "RawVideoRecorder"

        /**
         * Take-const binning decision shared by the recorder, the HUD, and
         * the container metadata: the settings [pref] plus a Bayer [cfa]
         * (Camera2 0..3, routes the binning taps) plus a binnable width.
         * Pure so the HUD can preview it before the take exists.
         */
        fun binningActive(pref: Boolean, cfa: Int?, sensorW: Int): Boolean =
            pref && cfa != null && cfa in 0..3 && VideoCrop.supportsBinning(sensorW)

        const val FPS = 30
        const val STORAGE_RESERVE_BYTES = 500L shl 20
        private const val STORAGE_CHECK_MS = 500L
        // Outstanding Images must stay <= queueLimit + workers in hand with
        // margin: the acquire loop drops (never wedges) when encode
        // backpressures. GPU-borrowed frames pin one extra buffer each.
        private const val READER_MAX_IMAGES = 15
        private const val QUEUE_CAP = 8
        private const val QUEUE_CAP_LOW = 6
        /** CRAW Auto falls back to CRAW Live while this many raw frames wait: half of the smaller queue. */
        private const val AUTO_FALLBACK_QUEUE = QUEUE_CAP_LOW / 2
        /** Encode workers busier than this take CPU time from the camera: an MT6878 lost no extra frames at 0.56, 6 % at 0.8. */
        private const val AUTO_MAX_LOAD = 0.7f
        /** Trailing committed frames behind the HUD fps estimate: ~3 s at 30 fps, ~1.5 s at 60 fps. */
        private const val FPS_WINDOW_FRAMES = 90
        private const val AUDIO_QUEUE_CAP = 32
        private const val MAX_WORKERS = 8
        private const val PREFER_FLOAT_AUDIO = false
        // Six full-frame workspaces competed with the camera/viewfinder.
        // Device profiling can override this before starting a take.
        private const val SKIP_TIMEOUT_MS = 2_000L
        private const val COMMIT_POLL_MS = 10L
        private const val RESULT_WAIT_MS = 500L
        private const val POOL_WAIT_MS = 2_000L
        private const val MOTION_BATCH_US = 100_000
        private const val MEMORY_CHECK_MS = 500L
        private const val TRIM_ROUNDS = 6 // idle buffers are freed after 3-6 s
        private const val MIN_DEEP_BUDGET = 128L shl 20

        /** Poison pill: ArrayBlockingQueue bans nulls, so a token object marks drain. */
        private object Poison
    }
}
