// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
import android.hardware.HardwareBuffer
import android.hardware.camera2.*
import android.hardware.camera2.params.StreamConfigurationMap
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.SessionConfiguration
import android.hardware.camera2.params.BlackLevelPattern
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.Face
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Build
import android.os.SystemClock
import android.util.Range
import android.util.Size
import android.view.Surface
import android.view.View
import java.nio.ByteOrder
import java.util.concurrent.SynchronousQueue
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.Executor
import kotlin.math.log2
import kotlin.math.pow
import kotlin.math.roundToInt

enum class ManualControl { ISO, SHUTTER, WHITE_BALANCE, FOCUS_DISTANCE, EXPOSURE_COMPENSATION }

/** DSLR-style capture intent exposed by the viewfinder mode switcher. */
internal const val DEFAULT_SHUTTER_PRIORITY_NANOS = 1_000_000L

enum class CaptureExposureMode(val dialMark: String) {
    AUTO("A"), PROGRAM("P"), ZSL("Z"), MANUAL("M"), SHUTTER_PRIORITY("S"),
    /**
     * Night (PHOTO / VIDEO / NIGHT switcher, not on the A/P/S/Z/M wheel): the
     * RAW Program AE engine meters the preview with a neutral profile of its
     * own, and stills re-split that exposure on the Night Sight schedule
     * ([NightExposure]). Appended last so saved ordinals stay valid.
     */
    NIGHT("N");

    /** The RAW Program AE loop drives the sensor. */
    internal val usesProgramAe: Boolean
        get() = this == PROGRAM || this == SHUTTER_PRIORITY || this == NIGHT

    /** The user's PROGRAM profile (locks, bias, metering, limits) applies. Night has its own. */
    internal val editsProgramProfile: Boolean
        get() = this == PROGRAM || this == SHUTTER_PRIORITY

    companion object {
        internal val dialOrder = listOf(AUTO, PROGRAM, SHUTTER_PRIORITY, ZSL, MANUAL)
    }
}

/**
 * Adaptive development-exposure strength shared by saves and the JPEG VF
 * preview, so the preview shows the exposure the capture will develop with.
 */
internal fun adaptivePreviewStrength(
    mode: CaptureExposureMode, settings: JpegOutputSettings,
    programStrength: Float = DeviceLensProfiles.programMeterStrength()
): Float =
    when (mode) {
        // Capture AE (HAL, PROGRAM loop, ETTR) only picks shutter/ISO for noise and
        // clipping; the scene meter sets brightness in full in every auto mode, and
        // the user's compensation rides on top ([developBiasEv]). MANUAL = as shot.
        // A phone profile may keep part of the capture exposure in P and S (Find X9 Ultra).
        CaptureExposureMode.AUTO, CaptureExposureMode.ZSL, CaptureExposureMode.NIGHT ->
            if (settings.adaptiveExposureAuto) 1f else 0f
        CaptureExposureMode.PROGRAM, CaptureExposureMode.SHUTTER_PRIORITY ->
            if (settings.adaptiveExposureAuto) programStrength else 0f
        CaptureExposureMode.MANUAL -> 0f
    }

/**
 * VF overlay effect bits. AGX+ shows only when the JPEG tonemap actually
 * renders the sliders — the RAW Reinhard path ignores them, so flagging AGX+
 * there would claim an effect the displayed frame does not have.
 */
internal fun vfOverlayEffectBits(
    jpegTonemap: Boolean,
    settings: JpegOutputSettings,
    denoise: Boolean = false
): List<String> = buildList {
    if (settings.ultraHdr) add("UHDR")
    if (denoise) add("DENOISE")
    if (jpegTonemap && settings.toneMapper == PhotoToneMapper.AGX && (settings.agxLook == AgxLook.PUNCHY || settings.agxContrast != 1f ||
        settings.agxSaturation != 1f ||
        settings.agxPurityBoost != 1f ||
        settings.highlightShoulder != 1f)
    ) add("AGX+")
}

enum class AeMeteringMode(val preferenceValue: Int, val label: String) {
    AUTO(-1, "AUTO"),
    CENTER_WEIGHTED(0, "CENTER"),
    FRAME_AVERAGE(1, "AVERAGE"),
    SPOT(2, "SPOT");

    companion object {
        fun fromPreference(value: Int): AeMeteringMode =
            entries.firstOrNull { it.preferenceValue == value } ?: AUTO
    }
}

data class ManualControlRange(
    val minimum: Long,
    val maximum: Long,
    val current: Long,
    val automatic: Boolean
)

data class LensOption(val cameraId: String, val label: String, val selected: Boolean,
                      val readout: String? = null, val description: String? = null,
                      /** Not proven on this phone yet, see [ExperimentalLenses]. */
                      val experimental: Boolean = false)

/**
 * Duplicate zoom pills (same optic reachable via several routes) keep their
 * short label when unique but gain an ID suffix when tied, so the viewfinder
 * switcher never shows two identical pills.
 */
fun disambiguatedLensLabels(options: List<LensOption>): List<LensOption> {
    val counts = options.groupingBy { it.label }.eachCount()
    return options.map { option ->
        if ((counts[option.label] ?: 0) > 1) {
            option.copy(label = "${option.label} · ${option.cameraId}")
        } else option
    }
}

enum class RawZslState { OFF, WARMING_UP, ACTIVE, FALLBACK }

data class RawZslStatus(val state: RawZslState, val detail: String,
                       val bufferedFrames: Int = 0,
                       val hdrPlusBusy: Boolean = false,
                       val mfsrBusy: Boolean = false,
                       /** Merge jobs queued or running; 0 = none, whatever status messages were lost. */
                       val mergesInFlight: Int = 0)

data class DynamicExposureSettings(
    val enabled: Boolean = false,
    val balance: Float = 1f,
    val isoLimit: Int = 0,
    val shutterLimitNanos: Long = 0L,
    val useAutoSafeShutter: Boolean = true
)

internal data class PendingZslResult(
    val result: TotalCaptureResult,
    val motionRadiansPerSecond: Float,
    val requestEpoch: Long
)

internal data class PendingHdrFrame(val image: Image, val result: TotalCaptureResult)

// Future SR hook: reintroduce RawSuperResolutionFrame/Capture (burst frame
// ownership + planner decision) here when SR returns.

/** Calibration frames per exposure ([HotPixelMap.Calibrator] votes need >= 75 % of them). */
private const val FRAMES_PER_PHASE = 8
/** Pause in shooting before the one-time demosaic check starts. */
private const val HGF_CHECK_PAUSE_MS = 5_000L
/** Median gyro rate above which a burst counts as handheld (tripod bursts stay near 0). */
private const val HANDHELD_RAD_PER_S = 0.003f

class RawCameraController(
    private val context: Context,
    private val viewfinder: AutoFitSurfaceView,
    private val onState: (String) -> Unit,
    private val onMetadata: (iso: Int, shutter: Long, wb: Int) -> Unit,
    private val onInfo: (dngInfo: String, sensorInfo: String) -> Unit,
    private val onCaptureEnabled: (Boolean) -> Unit,
    private val onControls: (iso: String, shutter: String, wb: String, focus: String, ev: String, lens: String, flash: String, flashEnabled: Boolean) -> Unit,
    private val enabledCameraIds: () -> Set<String>,
    private val preferredCameraId: () -> String?,
    initialOisMode: OisMode,
    initialRawZslEnabled: Boolean,
    initialRawZslFrameCount: Int,
    initialDynamicExposureSettings: DynamicExposureSettings,
    initialEttrSettings: EttrSettings,
    initialAeMeteringMode: AeMeteringMode,
    initialRawHistogramEnabled: Boolean,
    initialScopeAgxApplied: Boolean,
    initialProgramAeProfile: ProgramAeProfile = ProgramAeProfile(),
    private val dngWriterBackend: () -> DngWriterBackend,
    private val dngCompression: () -> DngCompression = { DngCompression.UNCOMPRESSED },
    private val dngMetadataOverridesByKey: (settingsKey: String?) -> DngMetadataOverrides,
    private val onRawZslStatus: (RawZslStatus) -> Unit,
    private val onDebugState: (String) -> Unit,
    private val onMeteringReleased: () -> Unit,
    private val onFocusLock: (locked: Boolean, indefinite: Boolean, deadlineMs: Long) -> Unit,
    private val onRawHistogram: (RgbHistogram) -> Unit,
    private val gpsLocation: () -> GpsLocation? = { null },
    private val onActiveCameraChanged: (cameraId: String?) -> Unit = { },
    private val rawViewfinder: RawViewfinder? = null,
    private val onRawVfDebug: (String) -> Unit = { },
    initialRawStreamCompatMode: Boolean = false,
    private val onRawStreamCompatMode: () -> Unit = { },
    initialHdrPlusSettings: HdrPlusSettings,
    initialMfsrSettings: MfsrSettings = MfsrSettings(),
    initialScopeMode: ScopeMode = ScopeMode.HISTOGRAM,
    private val onRawWaveform: (RgbWaveform) -> Unit = { },
    initialFocusPeakingEnabled: Boolean = true,
    private val onFocusPeakingActive: (Boolean) -> Unit = { },
    private val bguViewfinder: VfEngine? = null,
    private val onRawExposureAssist: (RawExposureAssistFrame?) -> Unit = {},
    initialFacePriorityEnabled: Boolean = false,
    initialContinuousAfPoint: Boolean = false,
    private val onFaces: (List<FaceOverlayBox>) -> Unit = { },
    private val vendorKeysByKey: (settingsKey: String?) -> VendorKeyProfile = { VendorKeyProfile() },
    private val onExposureHold: (requested: Boolean, confirmed: Boolean) -> Unit = { _, _ -> },
    private val onAeTargetCleared: () -> Unit = {}
) {
    private val virtualLensStore = VirtualLensStore(context)
    private val lensListStore = LensListStore(context)
    @Volatile internal var onPhotoCaptureAccepted: (() -> Unit)? = null
    private val experimentalLenses = ExperimentalLenses(context)
    /** Another camera app blocked this lens's full size; only a restart of the phone helps ([DeviceLensProfiles.blockedUntilRestart]). */
    @Volatile internal var onFullSizeBlocked: (() -> Unit)? = null
    /** Told the name of an experimental lens that failed; the normal one opens by itself. */
    @Volatile internal var onExperimentalLensFailed: ((name: String, normalCameraId: String) -> Unit)? = null
    /** Camera thread: the experimental lens waited for ([watchExperimentalLens]). */
    private var experimentWatched: String? = null

    /**
     * Key per-lens settings are stored under: the active virtual lens when it sits on
     * [cameraId], otherwise the camera ID itself.
     */
    fun settingsKey(cameraId: String?): String? =
        virtualLensStore.activeOn(cameraId)?.settingsKey ?: cameraId

    fun activeSettingsKey(): String? = settingsKey(selectedCameraId)

    /** Camera ids the lens switcher can show (virtual lenses need their base among these). */
    fun switcherCameraIds(): List<String> = rawCameraIds

    fun activeVirtualLens(): VirtualLens? = virtualLensStore.activeOn(selectedCameraId)

    /** Equivalent focal length of the open lens for crop mode; null = no crop mode here (front, in-sensor crops). */
    private fun cropNativeMm(): Float? {
        val id = selectedCameraId ?: return null
        // Every lens, in-sensor crops too: their native length is the camera's times the sensor crop,
        // so crop mode starts past the lens as the switcher shows it (e.g. 48 / 95 mm on the Redmi).
        val sensorZoom = when {
            DeviceLensProfiles.quadLens(id, activeSettingsKey()) != null -> 2f
            id == "0" && lapisRootSupported -> LapisRootProfile.mode(context).let { m ->
                when (m) {
                    LapisRootProfile.Mode.CROP_2X, LapisRootProfile.Mode.CROP_2X_DSG -> 2f
                    LapisRootProfile.Mode.CROP_4X, LapisRootProfile.Mode.CROP_4X_DSG -> 4f
                    else -> m.hexaZoom.toFloat()
                }
            }
            else -> 1f
        }
        return opticalMetric(id).takeIf(LensZoom::isKnown)?.times(36f * sensorZoom)
    }

    /** Equivalent focal length of the open lens, rounded to mm; null where crop mode is not offered. */
    fun outputCropNativeMm(): Int? = cropNativeMm()?.let { Math.round(it) }?.takeIf { outputCropChoices().isNotEmpty() }

    /** Crop-mode focal lengths for the open lens (empty = not offered here). */
    fun outputCropChoices(): List<Int> = cropNativeMm()?.let(OutputCrop::choices).orEmpty()

    /** Crop mode of the open lens in mm, 0 = off. */
    fun outputCropMm(): Int = OutputCrop.savedMm(context, activeSettingsKey()).takeIf { mm ->
        cropNativeMm()?.let { OutputCrop.valid(mm, it) } == true } ?: 0

    fun setOutputCropMm(mm: Int) {
        val key = activeSettingsKey() ?: return
        OutputCrop.save(context, key, mm)
        outputCropCache = null
    }

    /** Viewfinder and output crop factor of the open lens (1 = none); cached per lens settings key. */
    fun outputCropFactor(): Float {
        // Lapis root crop modes switch crop mode off on the main lens, so the mode is part of the key there.
        val key = activeSettingsKey() + if (lapisRootSupported) "|" + LapisRootProfile.mode(context).name else ""
        outputCropCache?.takeIf { it.first == key }?.let { return it.second }
        val factor = cropNativeMm()?.let { OutputCrop.factorFor(outputCropMm(), it) } ?: 1f
        outputCropCache = key to factor
        return factor
    }
    @Volatile private var outputCropCache: Pair<String?, Float>? = null

    /**
     * Viewfinder-only zoom: the 2x / 4x crops from 200 MP are cut out by the root worker at the shot, while the
     * preview streams the whole 12.5 MP field. The saved photo is already cropped, so this never crops it again.
     */
    fun previewOnlyZoom(): Float =
        if (lapisRootSupported && selectedCameraId == "0") LapisRootProfile.mode(context).hexaZoom.toFloat() else 1f
    private val lapisRootSupported = LapisRootProfile.supported()
    private var outputCropRecorded: Pair<String?, Float>? = null
    private var shadingLensRecorded: Pair<String?, String?>? = null
    private var shadingMapLogged: Pair<String?, Int?>? = null

    private fun vendorKeys(cameraId: String?): VendorKeyProfile = settingsKey(cameraId).let { key ->
        if (normalModeForVideo(cameraId, key)) VendorKeyProfile() else vendorKeysByKey(key) }

    private fun dngMetadataOverrides(cameraId: String?): DngMetadataOverrides = settingsKey(cameraId).let { key ->
        dngMetadataOverridesByKey(key).let { if (normalModeForVideo(cameraId, key)) it.copy(blackLevels = null, whiteLevel = null) else it } }

    /** Video runs this lens in the camera's normal mode ([DeviceLensProfiles.unlistedSize]). */
    private fun normalModeForVideo(cameraId: String?, key: String?): Boolean =
        photoControlsBeforeVideo != null && DeviceLensProfiles.unlistedSize(cameraId, key)

    /** Rows of this lens's photos that hold a picture ([DeviceLensProfiles.validRows]), 0 = all. Set with each session. */
    @Volatile private var photoRows = 0

    private val cameraManager = context.getSystemService(CameraManager::class.java)
    private val cameraExecutor = Executor { command ->
        if (!cameraHandler.post(command)) throw RejectedExecutionException("RawCamera handler is stopped")
    }
    private val cameraStateLock = Any()
    @Volatile private var running = false
    @Volatile private var destroyed = false
    @Volatile private var opening = false
    /** elapsedRealtime of the last device error/disconnect; 0 = none (HAL-restart grace). */
    @Volatile private var lastDeviceFaultMs = 0L
    @Volatile private var lifecycleGeneration = 0
    // Serial worker for JPEG development and HDR merges: one at a
    // time so full-resolution CPU/GPU allocation peaks never overlap. The physical
    // queue accepts a complete ZSL DNG selection; hasProcessingCapacity() applies
    // the smaller JPEG-development safety bound.
    private val writer = PhotoDevelopmentExecutor(MAX_QUEUED_SAVES)
    // Parallel worker for plain DNG-only saves (no JPEG develop, no AI inference:
    // each job owns an independent DngCreator + MediaStore entry), so a ZSL
    // burst's DNGs are written concurrently and the gap between back-to-back
    // bursts is the ring refill, not the whole queue. Kept at 2 threads:
    // 3 concurrent full-res native writes spiked CPU/binder load enough to stall
    // capture results on MediaTek HALs (overflow storm -> session fallback).
    // JPEG/HDR/AI work stays on the serial writer above and never contends with
    // these threads on the GPU.
    private val dngWriter = ThreadPoolExecutor(
        DNG_WRITER_THREADS, DNG_WRITER_THREADS,
        0L, TimeUnit.MILLISECONDS, ArrayBlockingQueue(DNG_WRITER_QUEUE_SLOTS)
    )
    /** CRAW only bursts, one at a time beside [writer]: they never wait for a merge. */
    private val crawWriter = java.util.concurrent.Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "RawLensBurstCrawQueue")
    }
    /** CRAW only bursts being written, exported or waiting. */
    private val pendingCrawCount = AtomicInteger(0)
    /** Camera thread: a CRAW only press waits for the ring until then; 0 = none waits. */
    private var crawRingWaitUntilMs = 0L
    // Includes queued merges and the running development/save. RAW inputs are
    // accounted separately and released immediately after the serial merge.
    private val pendingMergeCount = AtomicInteger(0)
    // Metering sampler worker: full-resolution Bayer sampling costs hundreds of ms on
    // some sensors and must never run on the camera handler (see dispatchMeteringSample).
    // Below-normal priority so it never contends with acquisition, pairing, or saves.
    private val meteringExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "RawLensMetering").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }
    private val meteringInFlight = AtomicBoolean(false)
    @Volatile private var rawDeveloper: RawDevelopmentCoordinator? = null
    private val highlightsPrewarmQueued = AtomicBoolean(false)
    // Future SR hook: SR-confined developer + merge processor + settings
    // (rawSuperResolutionSettings / activeRawSuperResolutionSettings /
    // rawSrCapability / rawSrProbeStarted) here.
    @Volatile private var hdrPlusSettings = initialHdrPlusSettings
    private var activeHdrPlusSettings = initialHdrPlusSettings
    @Volatile private var hdrPlusMerge: HdrPlusMerge? = null
    private val photoModeLock = Any()
    @Volatile private var mfsrSettings = initialMfsrSettings
    private var activeMfsrSettings = initialMfsrSettings
    /** RAW image ↔ capture result matching for forward captures and the ZSL ring. */
    private val pairing = FramePairing(cameraHandler, PairingHost())
    /**
     * R1: multi-frame forward captures go to the HAL as one captureBurst
     * ("captured in the minimum amount of time possible, and will not be
     * interleaved", AOSP CameraCaptureSession) like PhotonCamera,
     * instead of one still per completed pair. A pipelined burst that loses a
     * frame, aborts or times out falls back to the serialized chain on this
     * device and the verdict persists (see [refusePipelinedBursts]).
     */
    private var stillBurstPipelined = !pipelinedBurstsRefusedPersisted()
    /** The forward capture in flight was submitted as one captureBurst. */
    private var activeBurstPipelined = false
    /** HAL frame numbers of the current forward capture already counted as lost. */
    private val lostForwardFrames = HashSet<Long>()
    /** Frames whose RAW buffer was lost before their result arrived (C4). */
    private val lostRawBufferFrames = HashSet<Long>()
    private val captureInProgress = AtomicBoolean(false)
    /** The running LK-R merge waits for this capture ([LkrMerge.beginShot]); 0 = none. */
    private val mergePauseToken = java.util.concurrent.atomic.AtomicLong(0L)
    // True only while Camera2 is physically executing a still sequence. Unlike captureInProgress,
    // this becomes false before RAW/JPEG pairing/development completes and is the correct guard
    // for AF trigger safety.
    private var cameraCaptureSequenceActive = false
    /** The running forward merge burst that a second tap may end early, and its prebuilt requests. */
    private var burstWindow: BurstWindow? = null
    private var burstRequests: List<CaptureRequest> = emptyList()
    /** [captureSequence] of that burst while a second tap is still accepted, else -1. */
    @Volatile private var tapAgainShot = -1
    private class NextPress(val timeNanos: Long, val format: CaptureFormat, val orientation: Int,
        val generation: Int, val cameraId: String?, val mode: CaptureExposureMode)
    private var nextPress: NextPress? = null
    private val captureSequence = AtomicInteger(0)
    /** Night still of the current press: (capture id, base pair, night pair). */
    private var nightStillMemo: Triple<Int, SensorExposure, SensorExposure>? = null
    private var streamCapture: ForwardRawSelection? = null

    private val activeFramesRemaining = AtomicInteger(0)
    private var activeHdrBracket = false
    private var activeDualRaw = false
    private var activeDcgDualRaw = false
    private val pendingDualRawFrames = ArrayList<PendingHdrFrame>(2)
    private var activeHdrStops = 2
    /** Flat per-shutter EV offsets for the in-flight bracket (see [HdrBracketConfig]). */
    private var activeHdrFrameEvs: IntArray = intArrayOf(-2, 0, 2)
    /** Fractional EV per frame for the LK-R HDR debug bracket (null = use [activeHdrFrameEvs]). */
    private var activeHdrFrameEvF: FloatArray? = null
    private val pendingHdrFrames = ArrayList<PendingHdrFrame>(3)
    /** Fresh Photo bursts retain exact RAW/result pairs until one merge owns them. */
    private var activePhotoMerge = false
    private val pendingPhotoMergeFrames = ArrayList<BufferedRawFrame>()
    /** Non-ZSL "save bursts for later": forward burst goes to this .craw instead of a merge. */
    private var burstCrawTarget: java.io.File? = null
    private var burstCrawOrientation = 0
    /** Panorama in progress: later shots reuse the first dot's exposure and focus. */
    @Volatile private var panoramaSweep: PanoramaSweepLock? = null
    private var burstCrawDone: ((BurstCrawStore.BurstDumpStats?) -> Unit)? = null
    /** "Save burst as" (Settings → Burst): [BurstSaveMode.CRAW] also archives the merge inputs beside the photo. */
    @Volatile private var burstSaveMode: BurstSaveMode = BurstSaveMode.OFF
    /**
     * Hybrid top-up (ZSL frames before the press + forward frames after it, as
     * in https://research.google/blog/hdr-with-bracketing-on-pixel-phones/): ring frames held aside while fresh
     * forward stills complete the burst under one stem. Empty unless a top-up
     * capture is in flight; guarded by [topupActive]. Fresh arrivals accumulate
     * in [topupFrames] via onForwardPair until the remainder is filled.
     */
    private var topupActive = false
    /** LK-R HDR: the running top-up is the forward bracket tail (count of short / long frames requested). */
    private var hdrTailCount = 0
    private var topupHoldout: List<BufferedRawFrame> = emptyList()
    private val topupFrames = ArrayList<BufferedRawFrame>()
    /**
     * Last take size observed by selectAndSaveRawZsl (selected.size, or -1 when
     * blocked before touching the ring). Drives the wait-loop empty-ring
     * escalation counter; -1 pauses it so queue-full waits don't force bursts.
     */
    private var lastZslTakeSize: Int = -1
    /** Serialized still-burst chain (fallback for pipelined bursts). */
    private val stillChain = StillChain<CaptureRequest, CameraCaptureSession.CaptureCallback>()
    /**
     * Consecutive forward chains that paired zero frames before dying
     * (failed/aborted/timed-out/overflowed with nothing arrived). Any paired
     * frame proves the HAL is producing and resets this: only a HAL that
     * produces NOTHING twice in a row triggers a session rebuild, the sole
     * recovery proven (log: MediaTek P2 heap errors persisting across aborts).
     * [chainPairedAny] tracks the in-flight chain.
     */
    private var consecutiveDeadChains = 0
    private var chainPairedAny = false
    private val pendingSaveCount = AtomicInteger(0)
    // Acquired RAW inputs awaiting development; excludes sidecar-only jobs.
    private val pendingFrameSaveCount = AtomicInteger(0)
    private val pendingJpegCount = AtomicInteger(0)
    private val jpegServiceLock = Any()
    // Route resolution hits CameraManager (binder + OEM overhead) per call while open(),
    // the lens switcher, and zoom labels re-resolve the same IDs on the main thread.
    // Characteristics are immutable per boot, so memoize per controller lifetime.
    private val cameraRouteCache = CameraIdCache { id: String -> resolveCameraRoute(id) }
    private val switcherLabelCache = java.util.concurrent.ConcurrentHashMap<String, String>()
    @Volatile private var captureTimeout: Runnable? = null
    private var characteristics: CameraCharacteristics? = null
    private var camera: CameraDevice? = null
    private val closingDevices = mutableSetOf<CameraDevice>() // Guarded by cameraStateLock.
    private var pendingDeviceOpen: CameraDevice.StateCallback? = null // Camera thread only.
    private var deferredDeviceOpen: Int? = null // Camera thread only.
    private var session: CameraCaptureSession? = null
    private val deviceFaultRecovery = DeviceFaultRecovery()
    private val answerWatch = CameraAnswerWatch()
    private val answerLook = Runnable { lookForAnswer() }
    private var rawReader: ImageReader? = null
    private val retiredRawReaders = java.util.concurrent.ConcurrentLinkedQueue<ImageReader>()

    private fun closeRetiredRawReaders() {
        retiredRawReaders.toList().forEach { reader ->
            if (RawImageOwnership.count(reader) == 0 && retiredRawReaders.remove(reader)) reader.close()
        }
    }
    private var vendorModeRawArrived = false
    private var vendorModeStartupLogged = false
    private var rawReaderMaxImages = 0
    private var rawReaderHasZslBudget = true
    private var previewSurface: Surface? = null
    private var vfMergeQuiet = false
    // Optional ISP viewfinder (Settings -> General). Keep the system preview
    // stream visible instead of rendering the RAW viewfinder.
    @Volatile private var ispPreviewAlways = false
    @Volatile private var ispDisplayShown = false
    var onIspDisplayChanged: ((Boolean) -> Unit)? = null
    private fun ispPreviewWanted(): Boolean = ispPreviewAlways || lowPowerVf == LowPowerVf.DIRECT || rawStillOnlySession

    // Low-power viewfinder ([LowPowerVf]): the ISP makes the picture, RAW frames only steer it.
    private val ispVf = bguViewfinder as? IspVfHost
    @Volatile private var lowPowerVf = LowPowerVf.OFF
    @Volatile private var lowPowerRest = true
    /** This session's preview stream goes through [IspVfHost.beginIspLook]. */
    @Volatile private var ispLookSession = false
    /** This session's preview stream is on screen by itself, with a tone curve of ours. */
    private var ispDirectSession = false
    /** Lenses whose ISP picture could not take our look since the app started: RAW viewfinder. */
    private val ispLookRefused = HashSet<String>()
    private var ispDirectCurve: FloatArray? = null
    private var ispDirectSentMs = 0L
    private val rawDuty = RawDutyCycle()

    /** [rest]: RAW frames drop to a few a second while nothing happens. */
    fun setLowPowerViewfinder(mode: LowPowerVf, rest: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setLowPowerViewfinder(mode, rest) }
            return
        }
        lowPowerRest = rest
        val wanted = if (ispVf == null) LowPowerVf.OFF else mode
        if (wanted == lowPowerVf) return
        lowPowerVf = wanted
        ispLookRefused.clear()
        if (camera != null || opening) restartCameraForConfigurationChange()
    }

    /** Touch or key: full RAW rate from now on, so focus, meters and the ZSL ring are ready for the shutter. */
    fun onUserActivity() {
        cameraHandler.post { if (rawDuty.wake(SystemClock.elapsedRealtime())) applyRawDuty() }
    }

    /** The ISP makes the picture, so RAW can leave most requests; otherwise the whole camera slows down. */
    private val restsByInterleaving get() = ispLookSession || ispDirectSession
    /** The HAL's exposure changed while the camera ran slowly: not again in this session. */
    private var slowRestRefused = false

    private fun applyRawDuty() {
        // Slower or faster, the RAW frames stay whole: the ring and its epoch carry on.
        if (restsByInterleaving) updateRepeatingRequest()
        else updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
    }

    /** Lenses and modes whose frame rate is not ours to change. */
    private fun slowRestAllowed(): Boolean = !slowRestRefused && captureExposureMode != CaptureExposureMode.NIGHT &&
        !rawStreamCompatMode && !pinnedPhysicalRoute && !xiaomiRaw50Session && !rawStillOnlySession &&
        photoStream == null && !exposureHoldRequested && !touchFocus.aeLockIndefinite

    /** [builder] at [RawDutyCycle.SLOW_FPS], where that changes nothing but the pace. */
    private fun applySlowRest(builder: CaptureRequest.Builder) {
        val c = characteristics ?: return
        if (XiaomiUltraRaw50.is13Ultra() ||
            runCatching { vendorKeys(selectedCameraId).rawPreviewFps }.getOrDefault(0) != 0) return
        if (builder.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF) {
            val longest = c.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)?.takeIf { it > 0L } ?: return
            val exposure = builder.get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: return
            builder.set(CaptureRequest.SENSOR_FRAME_DURATION,
                maxOf(exposure, minOf(RawDutyCycle.SLOW_FRAME_NS, longest)))
            return
        }
        // A session key: changing it would rebuild the camera pipeline, with a visible gap.
        if (c.availableSessionKeys?.contains(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE) == true) return
        c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.firstOrNull { it.lower == RawDutyCycle.SLOW_FPS && it.upper == RawDutyCycle.SLOW_FPS }
            ?.let { builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
    }

    /** Camera thread, every result: may RAW rest, must it wake? */
    private fun tickRawDuty() {
        val interleaving = restsByInterleaving
        val hardwareAe = repeatingSensorExposure == null
        if (!interleaving && hardwareAe && rawDuty.resting && lastExposureNanos > RawDutyCycle.SLOW_AUTO_EXPOSURE_NS) {
            slowRestRefused = true
            Log.i(LOG_TAG, "RAW rate: exposure rose to ${formatExposure(lastExposureNanos)} at rest; full rate for this session")
        }
        val quiet = lowPowerRest && (interleaving || (slowRestAllowed() &&
            (!hardwareAe || lastExposureNanos <= RawDutyCycle.SLOW_AUTO_EXPOSURE_NS))) && !captureInProgress.get() && activeFramesRemaining.get() <= 0 && !photoBusy &&
            pendingSaveCount.get() == 0 && !touchFocus.active && !scopes.peakingActive() && !fpsProbeArmed &&
            !threeAProbeArmed && lapisSessionSpec == null && photoControlsBeforeVideo == null && flashPrecapture == null &&
            !shutterDispatchPending.get() && repeatingRequestNanos <= REST_MAX_EXPOSURE_NS &&
            lastExposureNanos <= REST_MAX_EXPOSURE_NS
        if (rawDuty.tick(SystemClock.elapsedRealtime(), quiet, motionTracker.currentMotion(),
                if (interleaving) RawDutyCycle.MOTION_RAD_S else RawDutyCycle.SLOW_MOTION_RAD_S)) {
            Log.i(LOG_TAG, "RAW rate: " + if (!rawDuty.resting) "full"
                else if (interleaving) "rest, 1 in ${rawDuty.period}" else "rest, ${RawDutyCycle.SLOW_FPS} fps")
            cameraHandler.post { applyRawDuty() }
        }
    }

    /** Preview target of the coming session; null: the ISP SurfaceView as always. */
    private fun beginLowPowerSession(c: CameraCharacteristics, raw: Size, preview: Size): Surface? {
        endLowPowerSession()
        val host = ispVf ?: return null
        when (lowPowerVf) {
            LowPowerVf.OFF -> return null
            LowPowerVf.DIRECT -> {
                if (rawStillOnlySession || photoControlsBeforeVideo != null) return null
                ispDirectSession = true
                host.beginIspDirect(toneCurvePoints(c)) { curve -> cameraHandler.post { onIspDirectCurve(curve) } }
                return null
            }
            LowPowerVf.FITTED -> {
                // Both pictures must show the same field of view, or the RAW samples teach the wrong colours.
                val aspect = raw.width.toFloat() * preview.height / (raw.height.toFloat() * preview.width)
                if (rawStillOnlySession || ispPreviewAlways || photoControlsBeforeVideo != null || lapisSessionSpec != null ||
                    selectedCameraId in ispLookRefused || kotlin.math.abs(aspect - 1f) > 0.02f) {
                    Log.i(LOG_TAG, "ISP look not used on camera $selectedCameraId (raw=$raw preview=$preview)")
                    return null
                }
                ispLookSession = true
                Log.i(LOG_TAG, "ISP look on camera $selectedCameraId: preview $preview, curve points ${toneCurvePoints(c)}")
                return host.beginIspLook(preview.width, preview.height, c).also { notifyVfRoute() }
            }
        }
    }

    private fun endLowPowerSession() {
        slowRestRefused = false
        rawDuty.wake(SystemClock.elapsedRealtime())
        ispDirectCurve = null
        if (!ispLookSession && !ispDirectSession) return
        ispLookSession = false
        ispDirectSession = false
        ispVf?.endIsp()
        notifyVfRoute()
    }

    /** 0: this ISP takes no curve from us. */
    private fun toneCurvePoints(c: CameraCharacteristics?): Int =
        if (c?.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES)
                ?.contains(CameraMetadata.TONEMAP_MODE_CONTRAST_CURVE) != true) 0
        else c.get(CameraCharacteristics.TONEMAP_MAX_CURVE_POINTS) ?: 0

    private fun onIspDirectCurve(curve: FloatArray) {
        if (!ispDirectSession) return
        val now = SystemClock.elapsedRealtime()
        val shown = ispDirectCurve
        // A request per visible change, at most a few a second.
        if (shown != null && shown.size == curve.size && (now - ispDirectSentMs < ISP_CURVE_INTERVAL_MS ||
                curve.indices.all { kotlin.math.abs(curve[it] - shown[it]) < ISP_CURVE_STEP })) return
        ispDirectCurve = curve
        ispDirectSentMs = now
        updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
    }

    /** Every request that reaches the preview stream carries the same ISP settings, or it would blink. */
    private fun applyLowPowerIsp(builder: CaptureRequest.Builder) {
        if (!ispLookSession && !ispDirectSession) return
        val c = characteristics
        val points = toneCurvePoints(c)
        val curve = if (points < 2) null else if (ispLookSession) IspCurve.points(points) else ispDirectCurve
        if (curve != null) {
            builder.set(CaptureRequest.TONEMAP_MODE, CameraMetadata.TONEMAP_MODE_CONTRAST_CURVE)
            builder.set(CaptureRequest.TONEMAP_CURVE, android.hardware.camera2.params.TonemapCurve(curve, curve, curve))
        }
        // The ISP's noise reduction is free here; its sharpening would add halos the photo does not have.
        if (c?.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)
                ?.contains(CameraMetadata.NOISE_REDUCTION_MODE_FAST) == true)
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_FAST)
        if (c?.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)?.contains(CameraMetadata.EDGE_MODE_OFF) == true)
            builder.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
    }

    /** Shows the ISP preview while it is wanted and the session carries a preview stream. */
    private fun refreshIspDisplay() {
        val mergeQuiet = MergeGpuQuiet.active
        val show = previewSurface != null && ispPreviewWanted()
        if (show != ispDisplayShown) {
            ispDisplayShown = show
            Log.i(LOG_TAG, "ISP preview display ${if (show) "ON" else "OFF"} (merge=$mergeQuiet)")
            activeVf()?.setMonitoringSuspended(show || mergeQuiet)
            onIspDisplayChanged?.invoke(show)
        }
    }

    fun setIspPreviewAlways(always: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setIspPreviewAlways(always) }
            return
        }
        val wasWanted = ispPreviewWanted()
        ispPreviewAlways = always
        refreshIspDisplay()
        // The preview stream and its NR/edge-off request are session-level: rebuild only
        // when the session's need for an ISP stream actually changed.
        if (wasWanted != ispPreviewWanted() && camera != null) restartCameraForConfigurationChange()
    }
    private val rawStreamPreferences = context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE)

    internal fun rawStreamMode(): RawStreamMode =
        RawStreamMode.fromPreference(rawStreamPreferences.getString(RawStreamMode.KEY, null))

    /**
     * Xiaomi 14T Pro (rothko, MT6989): outputs bound to a physical member of
     * logical camera 0 plus a preview stream crash the kernel 0.6 s into the
     * session (field kmsg 2026-12-06: Oops in __vmap_pages_range_noflush on
     * the camera HAL's thread while both sensors stream; whole phone freezes).
     * RAW-only physical sessions and logical sessions are not implicated.
     */
    private fun physicalPreviewOopses(): Boolean =
        activePhysicalCameraId != null && Build.DEVICE.equals("rothko", ignoreCase = true)

    /**
     * rothko: a RAW-only session parks the lens (PASSIVE_UNFOCUSED, never moves),
     * so an AF lens needs the preview stream from the first session. Routes that
     * [physicalPreviewOopses] cannot have one and stay RAW-only.
     */
    private fun rothkoAfNeedsPreview(): Boolean =
        Build.DEVICE.equals("rothko", ignoreCase = true) && !physicalPreviewOopses() &&
            (characteristics?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) > 0f

    internal fun physicalCameraCompatibilityEnabled(): Boolean =
        rawStreamPreferences.getBoolean(
            PHYSICAL_CAMERA_COMPATIBILITY_KEY, Build.DEVICE.equals("ishtar", ignoreCase = true)
        )

    internal fun setPhysicalCameraCompatibilityEnabled(enabled: Boolean) {
        if (enabled == physicalCameraCompatibilityEnabled()) return
        rawStreamPreferences.edit().putBoolean(PHYSICAL_CAMERA_COMPATIBILITY_KEY, enabled).apply()
        cameraHandler.post {
            cameraRouteCache.clear()
            ladder.clearDenylist()
            ladder.reset()
            deviceFaultRecovery.reset()
            rawOnlyStillTemplate = false
            restartCameraForConfigurationChange()
        }
    }

    /**
     * The camera ID the photo session really opened for [cameraId] when the
     * logical route was refused and the ladder fell back to the direct
     * physical sensor (Poco F7 3/0: logical 3 fails endConfigure -38, 0 works).
     * Video routes reuse it instead of retrying the refused logical open.
     */
    internal fun directPhysicalOpenIdFor(cameraId: String): String? =
        if (ladder.altRouteActive && selectedCameraId == cameraId) sessionAltRoute?.openCameraId else null

    private var sessionStreamMode = rawStreamMode()

    internal fun setRawStreamMode(mode: RawStreamMode) {
        rawStreamPreferences.edit().putString(RawStreamMode.KEY, mode.name).apply()
        cameraHandler.post {
            val selected = rawStreamMode()
            if (selected != sessionStreamMode) {
                sessionStreamMode = selected
                ladder.reset()
                restartCameraForConfigurationChange()
            }
        }
    }

    private var previewSize: Size? = null
    private var selectedCameraId: String? = null
    private var rawCameraIds: List<String> = emptyList()
    private var activePhysicalCameraId: String? = null
    private var pinnedPhysicalRoute = false
    private var physical3aRequestKeys = emptySet<CaptureRequest.Key<*>>()
    /**
     * Bound physical lens (Moto 2x via logical 0) whose logical camera accepts OIS as a physical
     * request key: OIS on the logical request drives the logical's active lens, not the bound one,
     * so it is also set per physical id. Only OIS: 3A stays logical (unchanged AE/AF behaviour).
     */
    private var physicalOisRoute = false
    private var selectedIso: Int? = null
        set(value) { field = value; DigitalGain.requestedIso = value }
    private var selectedExposureNanos: Long? = null
    private var selectedWbKelvin: Int? = null
    /** Green/magenta trim for the manual white balance (-1..1), applied to the app pipeline. */
    @Volatile private var manualWbTint = 0f
    /** White the app pipeline must develop with while the manual WB is engaged; null = HAL's. */
    @Volatile private var wbNeutralOverride: DoubleArray? = null
    @Volatile private var wbGainsOverride: FloatArray? = null
    @Volatile private var selectedWbPreset: Int = CaptureRequest.CONTROL_AWB_MODE_AUTO
    @Volatile var wbPresetsEnabled: Boolean = false
        private set

    /** 2x photo binning ([PhotoBinning]) on every still path; read per shutter press. */
    @Volatile var photoBinning: Boolean = PhotoBinning.DEFAULT

    /** One-step HGF-U for this single photo: its developed picture comes from the network's own RGB. */
    private fun wantsNetworkRgb(): Boolean = activeCaptureFormat.includesJpeg && activeJpegOutputSettings.quadDirect &&
        !activeJpegOutputSettings.mono.enabled && !activeDenoiseSettings.rawDenoise.active

    /**
     * Binning function for this press, or null when off / not Bayer. CFA and
     * white level are frozen now; vendor 4x4 sums carry their level scale.
     */
    private fun photoBinner(keepOriginal: Boolean = false, singlePhoto: Boolean = false): ((RawImageView) -> RawImageView?)? {
        // Quad crop lens add-on: photos and merges get a remosaiced copy instead (binning would
        // lose the crop's detail). Off for every other lens.
        QuadCrop.activeOrder.takeIf { it >= 0 }?.let { order ->
            // Merges need Bayer frames: only a single photo keeps Quad for the Quad Bayer DNG.
            val keepQuad = singlePhoto && QuadCrop.saveQuad
            val wantRgb = singlePhoto && wantsNetworkRgb()
            return { view -> QuadCrop.remosaic(view, order, keepOriginal, keepQuad, wantRgb = wantRgb,
                noiseScale = if (singlePhoto) HgfNoise.level.scale else 1f) }
        }
        val rows = photoRows
        if (!photoBinning) return if (rows == 0) null else { view -> FullSizeRaw.withoutEmptyRows(view, rows) }
        val c = characteristics ?: return null
        val cfa = photoStream?.colourOrder ?: c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        if (cfa == null || cfa !in 0..3) return null
        val scale = photoStream?.levelScale ?: 1.0
        val white = photoStream?.levels?.second ?: ((dngMetadataOverrides(selectedCameraId).whiteLevel
            ?: c.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toDouble() ?: 1023.0) * scale).toInt()
        return { view -> PhotoBinning.bin(if (rows in 1 until view.height) view.copy(height = rows) else view, cfa, white) }
    }
    private var selectedFocusDistanceDiopters: Float? = null
    private var exposureCompensation = 0
    @Volatile private var dynamicExposureSettings = initialDynamicExposureSettings
    @Volatile private var programAeProfile = initialProgramAeProfile.validated()
    /** PROGRAM custom-AE live state (see ProgramAeLoop). */
    private val program = ProgramAeLoop()
    /** AE_OFF pair the live repeating request actually carries (null = HAL AE). The PROGRAM
     * pair can be seeded or settle without a rebuild; the ramp pushes whenever they differ. */
    private var repeatingSensorExposure: SensorExposure? = null
    /** Frame rate range of the viewfinder's own request; null before the first one of a lens. */
    private var repeatingFpsRange: Range<Int>? = null
    /** Shutter the live repeating request really carries (0 = hardware AE) and the longest still in flight. */
    private var repeatingRequestNanos = 0L
    private var pendingPreviewNanos = 0L
    private var programStreaming = false
    private var programRampCallback: Runnable? = null
    /** RAW-based ETTR single-exposure state (see EttrLoop). */
    private val ettr = EttrLoop(initialEttrSettings)
    /** Wall time of the last metering sample; slow samplers back off (see dispatch). */
    @Volatile private var lastMeteringSampleMs = 0L
    private var ettrStreaming = false
    /** Continuous torch: preview-assist light only, never a still flash. */
    private var torchEnabled = false
    /** Still-capture flash: fires on shutter (SINGLE or AE-driven), never TORCH. */
    enum class FlashStillMode { OFF, ON, AUTO }
    private var flashStillMode = FlashStillMode.OFF
    /** Flash AE mode pushed to the repeating request while a precapture converges. */
    private var flashRepeatingAeModeOverride: Int? = null
    /** Running flash precapture wait (Open Camera two-phase), null when idle. */
    private var flashPrecapture: FlashPrecapture? = null
    private var flashPrecaptureTick: Runnable? = null
    /** Latest repeating AE state; the flash precapture waiter polls this. */
    @Volatile private var lastAeState: Int? = null
    @Volatile private var oisMode = initialOisMode
    /** True once a preview result actually reported OIS ON (template-active on hidden lenses). */
    @Volatile private var oisActiveInResults = false
    private val hiddenOis = HiddenOisProbe(context)
    @Volatile private var aeMeteringMode = initialAeMeteringMode
    @Volatile private var rawZslRequested = initialRawZslEnabled
    @Volatile private var rawZslFrameCount = initialRawZslFrameCount.coerceIn(1, MAX_ZSL_FRAMES)
    private var rawZslDisabledForSession = false
    private var rawZslFallbackDetail: String? = null
    /** Watchdog/cooldown/burst-mode policy for the repeating RAW stream. */
    private val zslHealth = ZslStreamHealth()
    /** Hybrid top-up (ZSL + post-press frames, see [topupHoldout]): complete a thin ring with fresh forward
     * captures under one stem instead of refusing the shutter. User-toggled. */
    @Volatile private var zslHybridTopupEnabled = true
    /** Reaction latency compensation: ZSL picks frames this long before the press. */
    @Volatile private var zslReactionLatencyMs = 0
    @Volatile private var vfPreviewMode: VfPreviewMode = VfPreviewMode.FOLLOW
    @Volatile private var vfTargetLongEdge: Int = VfResolution.MAX
    private var rawViewfinderStreaming = false
    private var rawZslStreaming = false
    private var rawZslRequestEpoch = 0L
    // Grace-paired RAW images need a timestamp boundary because they lack a request epoch.
    private var zslMeteringTimestampFloor = Long.MIN_VALUE
    private var rawZslCapacity = 0
    private var rawZslTargetFpsRange: Range<Int>? = null
    private var rawZslRealtimeTimestamps = false
    private var rawZslBuffer: RawZslBuffer? = null
    private var rawZslWatchdog: Runnable? = null
    /** Repeating preview exposure capped while a long manual burst runs. */
    private var shortPreviewDuringStill = false
    private var rawZslReportedSize = 0
    private var lastRawZslStatus: RawZslStatus? = null
    private val samplerGuard = SamplerGuard()
    /** Live scope + focus peaking (switches, throttles, LUT, saved-frame scopes). */
    private val scopes = LiveScopes(
        LiveScopesHost(), samplerGuard, initialRawHistogramEnabled, initialScopeAgxApplied,
        initialScopeMode, initialFocusPeakingEnabled
    )
    /** Live RAW scope-only repeating stream outside ZSL (AUTO/PROGRAM/MANUAL). Frames are
     * sampled for the histogram/waveform and closed; nothing is buffered and ZSL status
     * is unaffected. */
    private val rawExposureAssist = RawExposureAssist(context, onRawExposureAssist)
    private var rawHistogramStreaming = false
    private var rawHistogramDisabledForSession = false
    @Volatile private var lastPreviewSensorTimestamp = Long.MIN_VALUE
    private var latestPreviewResult: TotalCaptureResult? = null

    private fun <T> latestSensorValue(key: CaptureResult.Key<T>): T? =
        latestPreviewResult?.let { pinnedSensorResult(it)?.get(key) ?: it.get(key) }
    @Volatile private var lapisLeaseKey: String? = null
    @Volatile private var lapisPreparedMode: LapisRootProfile.Mode? = null
    @Volatile private var lapisSessionSpec: LapisRootSession.Spec? = null
    private val motionTracker = CameraMotionTracker(context)
    /** Gyro + accelerometer for CRAW bursts; runs only while [burstSaveMode] keeps one. */
    private val burstMotion = BurstMotionLog(context)
    private var lastIso = 100
    private var exposureHoldRequested = false
    private var exposureHoldConfirmed = false
    private val exposureHoldTimeout = Runnable {
        if (exposureHoldRequested && !exposureHoldConfirmed) {
            clearExposureHold()
            updateRepeatingRequest(preserveRawZslBuffer = true)
            refreshCaptureAvailability()
            onState("EXPOSURE COULD NOT LOCK")
        }
    }
    private var heldProgramExposure: SensorExposure? = null
    private var heldProgramGain = 1f
    private val needsFreshStillForHold get() = exposureHoldRequested || touchFocus.holdingIndefinitely
    private var lastExposureNanos = 10_000_000L
    /** Stable-settled AF distance for still freezes (see SettledFocusTracker). */
    private val settledFocus = SettledFocusTracker()
    private var lastLoggedOisResultMode: Int? = null
    private var lastWbKelvin: Int? = null
    private var metadataFrameCount = 0
    /** Published DNG bit depth + sensor label, so per-frame dynamic white can move the chip when it disagrees with the static key. */
    private var lastWhiteLevelBits = 10
    private var lastSensorInfo = ""
    private var hasPreviewMetadata = false
    private var lastPreviewMetadataPublishMs = 0L
    private var afRegion: MeteringRectangle? = null
    private var aeRegion: MeteringRectangle? = null
    /**
     * Tap-to-meter point in VIEW-normalized coordinates (null = frame
     * center). Mirrors [aeRegion]: set wherever a tap installs AE metering,
     * cleared wherever metering returns to full-frame. Saves and the VF
     * meter map it into their own sampled region (full frame and preview
     * are view-proportional). Camera thread writes; volatile for saver reads.
     */
    @Volatile private var developFocusView: Pair<Float, Float>? = null
    // Face-priority AF/AE (HAL STATISTICS_FACES); see FaceTracking.
    private val faces = FaceTracking(FaceTrackingHost(), initialFacePriorityEnabled)

    // Camera2 photo continuous AF, tap scan and press-and-hold lock.
    private val touchFocus = PhotoAutoFocus(PhotoAutoFocusHost()).apply { continuousPoint = initialContinuousAfPoint }
    /** Last idle continuous-AF state/mode logged (transition-only trace). */
    /**
     * Idle continuous-AF trace (transitions only), fed every repeating
     * result: without it a "blurry VF" report with no taps is undecidable,
     * and a throttled sample misses short PASSIVE_SCAN bursts.
     */
    private val idleAfTrace = AfTrace(LOG_TAG, "Idle")
    /** Last logged AF request shape; requests rebuild often, so log changes only. */
    private var lastLoggedAfRequest: String? = null

    private var lastDebugUpdateMs = 0L
    private var lastRawVfDebugMs = 0L
    @Volatile private var deviceOrientationDegrees = 0
    @Volatile private var captureFormat = CaptureFormat.DNG_ONLY
    private var activeCaptureFormat = CaptureFormat.DNG_ONLY
    private var activeOutputOrientation = 1
    @Volatile private var captureExposureMode = CaptureExposureMode.AUTO
    @Volatile private var shutterPriorityNanos = DEFAULT_SHUTTER_PRIORITY_NANOS
    private var activeCaptureExposureMode = CaptureExposureMode.AUTO
    private var activeAdaptiveExposure = SharedAdaptiveExposure()
    @Volatile private var jpegOutputSettings = JpegOutputSettings()
    private var activeJpegOutputSettings = JpegOutputSettings()
    @Volatile private var jxlOutputSettings = JxlOutputSettings()
    private var activeJxlOutputSettings = JxlOutputSettings()
    @Volatile private var developedFormat = DevelopedFormat.JPEG
    private var activeDevelopedFormat = DevelopedFormat.JPEG
    @Volatile private var denoiseSettings = DenoiseSettings()

    private var activeDenoiseSettings = DenoiseSettings()

    // Session ladder, stream health and ISP probe state (camera thread).
    private var rawPreviewRetryUntilMs = 0L
    private var rawPreviewFailures = 0
    /** RAW images since the last recovery attempt, and session rebuilds spent on a stalled stream. */
    private var rawImagesSinceRecovery = 0
    private var stalledSessionRebuilds = 0
    /** Lens whose RAW-only stream stopped at once and now runs with a preview target; persisted once stable. */
    private var stalledRawPreviewTrial: String? = null
    /** Lenses that had their [stalledRawPreviewTrial] in this run. */
    private val stalledRawPreviewTried = HashSet<String>()
    private var rawOnlyStillTemplate = false
    @Volatile private var rawPreviewUnavailable = false
    /**
     * Stillborn-stream detection: repeating-RAW health for the current session.
     * [rawStreamImages] counts repeating-path buffers only — an in-flight
     * forward capture proves nothing about the repeating stream the VF needs.
     * All three reset in [createSession]; all are camera-thread only.
     */
    private var lastRawImageReceivedMs = 0L
    private var rawStreamImages = 0
    private var rawStreamResults = 0
    /** Every capture result of the current session (full-size still-only sessions stream no RAW to count). */
    private var sessionResults = 0
    private var rawStreamFailures = 0
    private var lastSessionPlanLabel = "?"
    /**
     * ISP frame-rate probe: armed while a raw-only default session streams
     * with no persisted verdict for this camera. Measures the sensor-
     * timestamp rate over [ISP_PROBE_FRAMES] frames; a ~20 fps stall
     * rebuilds with a normal preview target and persists the verdict.
     * Camera-thread only; disarmed by any session rebuild.
     */
    private var fpsProbeArmed = false
    private var fpsProbeCameraId: String? = null
    private var fpsProbeFirstNs = 0L
    /** Longest frame duration or exposure any result reported since the probe was armed. */
    private var fpsProbeSlowestNs = 0L
    /** Still-capture sequence at probe arm: any capture inside the window aborts it. */
    private var fpsProbeShot = 0
    /** Whether the current ladder offers any preview step to jump to. */
    private var sessionOffersPreview = false
    /**
     * HAL 3A probe: armed on the raw-only default step while this camera has
     * no 3A verdict. Qualcomm/Xiaomi HALs build a RAW-only session without
     * the stats/3A nodes: continuous AF never leaves INACTIVE, AWB reports
     * unity gains and AE never meters (field logs 2026-11-12, ishtar). A
     * session whose 3A stayed dead for the whole settle window rebuilds with
     * a normal preview target. Camera-thread only; reset by any rebuild.
     */
    private var threeAProbeArmed = false
    private var threeAProbeFirstMs = 0L
    private var threeAProbeAfFrames = 0
    private var threeAProbeFocus: Float? = null
    /** Camera whose preview trial is running, and how often its session was planned since. */
    private var threeATrialCameraId: String? = null
    private var threeATrialPlans = 0
    /**
     * Session-level compat: DEFAULT plan without stream-use-case hints and a
     * HAL-default frame rate (no forced 30 fps). Engaged once a repeating RAW
     * stream proves stillborn; sticky afterwards and persisted by the host so
     * the next cold start skips the stillborn attempt entirely.
     */
    private var rawStreamCompatMode = initialRawStreamCompatMode
    /**
     * GPU-sampled reader trial: armed unless a persisted verdict convicted
     * GPU usage on this device. The trial reader allocates CPU_READ plus
     * GPU_SAMPLED_IMAGE, so gralloc hands the sampled-image tier a
     * GPU-shareable allocation (drivers that need one reject CPU-only
     * buffers); every plane consumer (ZSL, histogram, peaking, NEON,
     * upload tiers) keeps working through CPU_READ. A stillborn trial
     * disarms via [recoverRawPreview] and rebuilds with the default
     * CPU-only reader. Camera-thread only.
     */
    private var vfGpuReaderTrialArmed = !vfGpuReaderStarvedPersisted()
    /**
     * First choice before that trial, RAW16 and packed RAW10 alike: [SessionRecoveryPolicy.DATA_READER_USAGE].
     * Asks the allocator per format and size; a session that then delivers nothing disarms it, and the
     * verdict persists once a reader without it delivers. Camera-thread only.
     */
    private var dataReaderArmed = !dataReaderStarvedPersisted()
    private var dataReaderConvicted = false
    /** The session's RAW reader carries GPU_DATA_BUFFER usage. */
    private var sessionDataReader = false
    /** A disarmed trial awaits its control verdict (first delivered image persists it). */
    private var vfGpuTrialConvicted = false
    /**
     * Session preview exists only because "Always ISP viewfinder" asked for it
     * (no other plan reason). A stillborn session of this kind is resolved per
     * lens by [recoverForcedIspPreview] instead of the global GPU-reader verdict.
     */
    private var ispForcedPreviewSession = false
    /** The session's RAW reader carries GPU_SAMPLED_IMAGE usage. */
    private var sessionGpuReader = false
    /** Lens being retried with a CPU-only reader under forced ISP preview. */
    private var ispForcedCpuTrialCameraId: String? = null
    /** Combo/route fallback ladder, failed-open denylist and reopen budgets. */
    private val ladder = SessionLadder()
    /** Passive stream-probe record: real open outcomes, surfaced by lens discovery. */
    private val lensVerdicts = LensVerdictStore(context)
    /** Per-lens RAW size preference, honored first in the combo ladder. */
    private val rawSizePreferenceStore = RawSizePreferenceStore(context)
    private var xiaomiRaw50Session = false
    /** Full-size RAW that only single stills may request (Xiaomi 50 MP, vivo gate). */
    private var rawStillOnlySession = false
    private val vivoGate = VivoCameraGate.create(context)
    private var vivoGateHeld = false

    /** rawr's full-size photo stream of the open session (DeviceLensProfiles.Photo). */
    private var photoStream: DeviceLensProfiles.Photo? = null
    /** Profile-load probe still in flight (photo whose delivered buffer [NativeQuadProbe] judges). */
    private var nativeQuadProbePhoto: DeviceLensProfiles.Photo? = null
    private var nativeQuadProbeCallback: ((Boolean?) -> Unit)? = null
    private var nativeQuadProbeAttempts = 0
    private var photoReader: ImageReader? = null
    /** Small YUV output vivo's HAL wants in the session; nothing reads its frames. */
    private var companionReader: ImageReader? = null
    private var companionTargeted = false
    /** Stream use case and physical binding of a profile's PRIVATE companion (S26 Ultra); null = vivo's YUV one. */
    private var companionSpec: DeviceLensProfiles.PrivateStream? = null
    /** Repeats beside the photo output in the photo session (DeviceLensProfiles.Photo.preview). */
    private var photoPreviewReader: ImageReader? = null
    /** Outputs around the RAW of a [SamsungShot]. */
    private var samsungStreams: SamsungShot.Streams? = null
    private var jpegBeside: JpegBeside? = null
    /** A full-size still owns the session: no repeating request until it ends. */
    private var photoBusy = false
    /** A [DeviceLensProfiles.Photo.live] still delivered its image. */
    private var livePhotoImage = false
    /** The live session's still came back binned: the separate photo session takes over once the capture ends. */
    private var livePhotoBinned = false
    /** [DeviceLensProfiles.Photo.dropFrames] on their way: their images are dropped. */
    private var photoLeadPending = 0
    /** Open lens whose crop pixels are still unknown ([DeviceLensProfiles.Lens.quadCheck]). */
    private var quadCheck: QuadCrop.Check? = null
    /** Lenses (settings keys) whose live photo session or still failed: separate session for this process. */
    private val livePhotoRefused = mutableSetOf<String>()
    /** The separate photo session replaced the viewfinder's. */
    private var photoSessionOpen = false
    /** Converged focus distance reported inside the current photo session (separate-still AF). */
    private var photoSessionFocusDistance: Float? = null
    /** X300 Ultra: dropping the tap region or an AF cancel after a tap crashes the provider. */
    private var holdTapFocus = false
    private var heldAfRegion: MeteringRectangle? = null
    /** The live full-size still runs after [lockFocusThen] locked AF: hold it (AUTO + IDLE), no cancel. */
    private var liveStillFocusLocked = false
    /**
     * After a live full-size still the sensor mode switches back and the HAL re-homes the lens; continuous AF
     * then hunts from infinity. The viewfinder holds the locked distance for [POST_STILL_HOLD_FRAMES] frames
     * first (rawr #141), then continuous AF takes over again.
     */
    private var postStillFocusHold: Float? = null
    private var postStillHoldFrames = 0
    /** The full-size reader uses Camera2's own maximum-resolution mode. */
    private var maxResolutionPixelMode = false
    /** Per lens: full-size stills that killed the HAL; each retry sends a leaner request. */
    private val fullSizeStillCrashes = HashMap<String, Int>()
    private val fullSizeStills: Boolean get() = rawStillOnlySession || photoStream != null
    private var vendorRawReaderActive = false
    private val xiaomiFullResRawActive: Boolean
        get() = photoStream != null ||
            (vendorRawReaderActive && (rawStillOnlySession || XiaomiRawRequestKeys.supported()))
    /** Per-lens packed format preference; auto (`RAW_SENSOR`) unless opted in. */
    private val rawFormatPreferenceStore = RawFormatPreferenceStore(context)
    /** Stream format of the session being built; drives the packed fallback. */
    private var lastSessionRawFormat: Int = android.graphics.ImageFormat.RAW_SENSOR
    /**
     * Route identity captured at session-configure time (camera thread) and
     * consumed when its first RAW frame arrives (image thread): a session
     * that configures yet delivers zero buffers must never count as
     * verified. Volatile because the two sites run on different threads.
     */
    @Volatile private var pendingVerifiedIdentity: String? = null
    /** Route whose HAL-AWB health this session is judging; null once judged. Camera thread. */
    private var awbVerdictIdentity: String? = null
    private var awbVerdictFirstMs = 0L
    private var awbVerdictSawWorking = false
    /** Per-session AE verdict ([noteHalAeVerdict]); true = HAL runs no AE here. */
    private var halAeMissing = false
    private val stuckExposure = StuckExposure()
    private var aeVerdictPending = false
    private var aeVerdictFirstMs = 0L
    private var aeVerdictSawWorking = false
    private var aeVerdictFirstPair: SensorExposure? = null
    private var aeVerdictFrames = 0
    /** Persisted key of this session's AE verdict: route + stream shape + firmware. */
    private var aeVerdictKey: String? = null
    /** Stream shape of the last configured RAW session attempt ([logRawStreamCombo]). */
    private var sessionStreamShape: String? = null
    private var sessionPrimaryRoute: CameraRoute? = null
    private var sessionAltRoute: CameraRoute? = null

    // Viewfinder engine routing (see the routing section below).
    private var vfGlobalMode: VfEngineMode = VfEngineMode.AUTO
    private var legacyDead = false
    private var bguDead = false
    private var lastVfRouteIsBgu = false

    /** Fired on the camera thread when the active engine flips (true = BGU). */
    var onVfRouteChanged: ((Boolean) -> Unit)? = null

    private val shutterDispatchPending = AtomicBoolean(false)

    // Vendor key apply reports for the per-lens editor.
    @Volatile private var lastVendorSessionReport: VendorKeyApplyReport? = null
    @Volatile private var lastVendorRequestReport: VendorKeyApplyReport? = null
    @Volatile private var vendorSessionFingerprint: String? = null
    @Volatile private var vendorSessionOpmode: Int? = null
    @Volatile private var vendorSessionRawFps: Int = 0
    @Volatile private var vendorSessionRoute: String? = null
    @Volatile private var vendorKeyCharacteristics: CameraCharacteristics? = null
    private val previewLayoutListener = View.OnLayoutChangeListener { _, left, top, right, bottom,
                                                                       oldLeft, oldTop, oldRight, oldBottom ->
        if (right - left != oldRight - oldLeft || bottom - top != oldBottom - oldTop) {
            configurePreviewTransform(right - left, bottom - top)
        }
    }

    fun start() {
        if (destroyed || running) return
        running = true
        prewarmHighlightsIfNeeded()
        lifecycleGeneration++
        val generation = lifecycleGeneration
        cameraHandler.post {
            if (!isCurrent(generation)) return@post
            experimentWatched = null
            ladder.resetOpenRetries()
            deviceFaultRecovery.reset()
            answerWatch.reset()
            if (rawPreviewUnavailable) {
                ladder.reset()
                rawOnlyStillTemplate = false
            }
        }
        viewfinder.removeOnLayoutChangeListener(previewLayoutListener)
        viewfinder.addOnLayoutChangeListener(previewLayoutListener)
        viewfinder.listener = object : AutoFitSurfaceView.Listener {
            override fun onSurfaceAvailable() {
                val openedCamera = camera
                if (openedCamera != null && session == null) {
                    createSession(openedCamera, lifecycleGeneration)
                } else {
                    open()
                }
            }
            override fun onSurfaceSizeChanged(width: Int, height: Int) {
                // A session waiting for the pinned preview buffer size resumes here.
                val openedCamera = camera
                if (openedCamera != null && session == null && running) createSession(openedCamera, lifecycleGeneration)
            }
            override fun onSurfaceDestroyed() {
                val generation = lifecycleGeneration
                cameraHandler.post {
                    if (isCurrent(generation)) {
                        if (viewfinder.isAvailable) restartCameraForConfigurationChange()
                        else releaseUntilSurfaceReturns()
                    }
                }
            }
        }
        if (viewfinder.isAvailable) {
            Log.i(LOG_TAG, "Viewfinder surface ready at start; opening camera")
            open()
        } else {
            Log.i(LOG_TAG, "Viewfinder surface not yet available; waiting for surface callback")
            onState("WAITING FOR VIEWFINDER")
        }
    }

    /**
     * The preview surface went away while the app is still in front: free the camera, but stay "running",
     * so that [AutoFitSurfaceView.Listener.onSurfaceAvailable] can open it again. When the app is left,
     * its own [stop] ends this as usual. After RawLUX R2.0. Camera thread only.
     */
    private fun releaseUntilSurfaceReturns() {
        stop()
        if (destroyed) return
        running = true
        lifecycleGeneration++
        if (viewfinder.isAvailable) open() // it came back while the camera was closing
    }

    @SuppressLint("MissingPermission")
    private fun open() {
        if (!isOnCameraThread()) {
            val generation = lifecycleGeneration
            cameraHandler.post { if (isCurrent(generation)) open() }
            return
        }
        if (!running || destroyed || opening || camera != null) return
        // Rapid lens changes can invalidate an open before onOpened arrives.
        // Wait for that device and any previously active lens to finish closing.
        if (pendingDeviceOpen != null || synchronized(cameraStateLock) { closingDevices.isNotEmpty() }) {
            deferredDeviceOpen = lifecycleGeneration
            watchForAnswer()
            return
        }
        deferredDeviceOpen = null
        // The root worker owns camera 0 during a 200→50 MP shot; its completion restarts us.
        if (hexadecaBusy.get() && !cameraReleasedForHexadeca) { running = false; return }
        if (LapisRootProfile.supported()) {
            val intended = selectedCameraId ?: preferredCameraId() ?: "0"
            val requested = LapisRootProfile.mode(context)
            // 200→50 MP is captured one-shot by the root worker; the preview uses the stock mode.
            val desired = if (intended == "0" && !requested.isHexa &&
                (photoControlsBeforeVideo == null || requested==LapisRootProfile.Mode.DCG14 || requested==LapisRootProfile.Mode.CROP_2X_DSG || requested==LapisRootProfile.Mode.VIDEO60 ||
                    requested==LapisRootProfile.Mode.VIDEO120 || requested==LapisRootProfile.Mode.CROP_4X_DSG || requested==LapisRootProfile.Mode.DCG169))
                requested else LapisRootProfile.Mode.NORMAL
            if (lapisPreparedMode != desired) {
                opening = true
                val generation = lifecycleGeneration
                val key = java.util.UUID.randomUUID().toString()
                lapisLeaseKey = key
                onState(if (desired == LapisRootProfile.Mode.NORMAL) "RESTORING CAMERA" else "SELECTING ${desired.label.uppercase()}")
                LapisRootSessionControl.prepare(context, key, desired) { result -> cameraHandler.post {
                    if (!isCurrent(generation) || lapisLeaseKey != key) {
                        LapisRootSessionControl.release(key)
                        return@post
                    }
                    opening = false
                    result.fold(onSuccess = { spec ->
                        lapisPreparedMode = desired; lapisSessionSpec = spec
                        if(spec?.video==true) { flashStillMode=FlashStillMode.OFF;torchEnabled=false }
                        cameraRouteCache.clear()
                        open()
                    }, onFailure = { failure ->
                        Log.e(LOG_TAG,"Redmi sensor-session setup failed",failure)
                        onState("REDMI SENSOR ROOT UNAVAILABLE • ${failure.message}")
                    })
                } }
                return
            }
        }
        opening = true
        val generation = lifecycleGeneration
        try {
            // Before any cameraIdList read: OPPO/OnePlus list spoof-unlocked lenses only after this.
            PackageSpoof.primeForDiscovery(context)
            // Enabled lenses that all refused to open (OnePlus 6 lists aux ID 2 but
            // denies it) must not wedge the app: fall back to every lens.
            val configuredIds = enabledCameraIds()
                .takeUnless { ids -> ids.isNotEmpty() && ids.all { it in ladder.unopenableOpenIds } }
                .orEmpty()
            val candidates = if (configuredIds.isEmpty()) cameraManager.cameraIdList.toList() else configuredIds.toList()
            val refusedRaw = lensVerdicts.refusedRawIds()
            // The user's own choice may hold copies on purpose.
            val copies = if (configuredIds.isEmpty()) LensZoom.copies(candidates.map(::listedCamera)) else emptySet()
            if (copies.isNotEmpty()) Log.i(LOG_TAG, "Same sensor listed twice, left out: $copies")
            rawCameraIds = candidates.filter { id ->
                id !in refusedRaw && id !in copies && LapisRootProfile.keepSwitcherLens(LapisRootProfile.enabled(context), id in configuredIds,
                    resolveAvailableOpenCameraId(id) != null)
            }
                .sortedWith(compareBy<String> { isFrontCamera(it) }.thenBy { opticalMetric(it) })
                // Settings → Lenses order wins; lenses it doesn't know keep widest-first.
                .let { LensListStore.applyOrder(it, lensListStore.order()) }
            val id = selectedCameraId?.takeIf(rawCameraIds::contains)
                ?: preferredCameraId()?.takeIf(rawCameraIds::contains)
                // The list starts with the ultra-wide: open on the main camera, unless the user ordered it.
                ?: (if (lensListStore.order().isEmpty()) LensZoom.mainLens(
                    rawCameraIds.filter { !isFrontCamera(it) }.map { it to opticalMetric(it) }) else null)
                ?: rawCameraIds.firstOrNull()
            if (id == null) {
                opening = false
                if (candidates.any { it in refusedRaw }) {
                    if (rawRefusals.isEmpty()) {   // from an earlier run: one new try per app start
                        lensVerdicts.clearRawRefusals()
                        open()
                        return
                    }
                    Log.w(LOG_TAG, "Every lens refused RAW ($refusedRaw)")
                    onState("THIS PHONE GIVES APPS NO RAW")
                    return
                }
                if (waitForCameraService()) return
                if (candidates.isNotEmpty() &&
                    retryOpenForTransientRoute("No RAW camera route (candidates=$candidates)")
                ) return
                Log.w(LOG_TAG, "No RAW camera route (candidates=$candidates)")
                onState("NO RAW CAMERA")
                return
            }
            selectedCameraId = id
            ladder.selectLens(id)
            val route = cachedCameraRoute(id)?.let(::sensorModeRoute)
            if (route == null) {
                opening = false
                if (waitForCameraService()) return
                if (retryOpenForTransientRoute("RAW camera $id route unavailable")) return
                Log.w(LOG_TAG, "RAW camera $id route unavailable")
                onState("RAW CAMERA $id UNAVAILABLE")
                return
            }
            sessionPrimaryRoute = route
            sessionAltRoute = resolveDirectPhysicalFallback(route)
            if (route.openCameraId in ladder.unopenableOpenIds &&
                ladder.altRouteAvailable(sessionAltRoute?.openCameraId)
            ) {
                ladder.switchToAltRoute()
            }
            val effectiveRoute = if (ladder.altRouteActive) sessionAltRoute ?: route else route
            val openCameraId = effectiveRoute.openCameraId
            activePhysicalCameraId = effectiveRoute.physicalCameraId
            characteristics = effectiveRoute.characteristics
            // X9U follows rawr (OIS key OFF): no hidden-OIS trial, and an old "works" verdict must not count as OIS on.
            hiddenOis.bind(id, if (profilePreviewIntent || profileTemplateOis) null else characteristics)
            settledFocus.reset()
            lastLoggedOisResultMode = null
            oisActiveInResults = false
            supportsDualRaw() // refresh the cached answers for Settings
            hasManualSensorControl()
            if (id == "0") lapisSessionSpec?.let { LapisRootSession.bind(effectiveRoute.characteristics,it) }
            LapisRootSession.limitIso(effectiveRoute.characteristics, DeviceLensProfiles.isoMax(id, activeSettingsKey())
                .takeIf { photoControlsBeforeVideo == null })
            vendorKeyCharacteristics = if (effectiveRoute.physicalCameraId == null) effectiveRoute.characteristics
                else runCatching { cameraManager.getCameraCharacteristics(openCameraId) }
                    .getOrDefault(effectiveRoute.characteristics)
            pinnedPhysicalRoute = physicalCameraCompatibilityEnabled() && effectiveRoute.physicalCameraId != null &&
                vendorKeyCharacteristics?.physicalCameraIds?.contains(effectiveRoute.physicalCameraId) == true
            physical3aRequestKeys = if (pinnedPhysicalRoute) {
                runCatching { vendorKeyCharacteristics?.availablePhysicalCameraRequestKeys.orEmpty().toSet() }
                    .getOrDefault(emptySet())
            } else emptySet()
            physicalOisRoute = !pinnedPhysicalRoute && effectiveRoute.physicalCameraId != null &&
                effectiveRoute.physicalCameraId != openCameraId &&
                runCatching { vendorKeyCharacteristics?.availablePhysicalCameraRequestKeys
                    ?.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE) == true }.getOrDefault(false)
            if (pinnedPhysicalRoute) {
                Log.i(LOG_TAG, "Pinned physical route: lens=$id open=$openCameraId sensor=$activePhysicalCameraId " +
                    "physicalRequestKeys=${physical3aRequestKeys.size}")
            }
            lastVendorSessionReport = null
            lastVendorRequestReport = null
            vendorSessionFingerprint = null
            vendorSessionOpmode = null
            vendorSessionRoute = null
            hasPreviewMetadata = false
            lastPreviewMetadataPublishMs = 0L
            lastWbKelvin = null
            lastPreviewSensorTimestamp = Long.MIN_VALUE
            latestPreviewResult = null
            postStillFocusHold = null
            StillAwbRepair.clear()
            resetHalAeVerdict(null)
            clearPendingMetering()
            meteringResults.clear()
            startedExposures.clear()
            rawZslDisabledForSession = false
            rawZslFallbackDetail = null
            rawPreviewRetryUntilMs = 0L
            rawPreviewFailures = 0
            rawPreviewUnavailable = false
            rawViewfinder?.invalidateSession()
            bguViewfinder?.invalidateSession()
            // A fresh session retries the full ladder from legacy (engines may
            // have failed only transiently).
            legacyDead = false
            bguDead = false
            notifyVfRoute()
            // A fresh session deserves a fresh verdict on the repeating stream.
            zslHealth.resetForSession()
            consecutiveDeadChains = 0
            chainPairedAny = false
            rawHistogramDisabledForSession = false
            rawHistogramStreaming = false
            faces.resetForSession(characteristics?.get(CameraCharacteristics.STATISTICS_INFO_MAX_FACE_COUNT) ?: 0)
            clampControlsToCamera()

            val pixelArraySize = characteristics?.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
            val sensorInfo = String.format(java.util.Locale.US, "RAW\n%s",
                if (pixelArraySize != null) "${pixelArraySize.width}x${pixelArraySize.height}" else "SENSOR")

            val maxDepth = characteristics?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
            lastWhiteLevelBits = whiteLevelBitDepth(dngMetadataOverrides(selectedCameraId).whiteLevel?.toInt() ?: maxDepth)
            lastSensorInfo = sensorInfo
            val dngInfo = String.format(java.util.Locale.US, "DNG\n%d-bit RAW", lastWhiteLevelBits)

            onInfo(dngInfo, sensorInfo)
            publishControls()
            onActiveCameraChanged(id)
            watchExperimentalLens()

            onState("OPENING RAW")
            val ladderRoute = if (ladder.altRouteActive) "direct-physical" else "primary"
            Log.i(LOG_TAG, "Opening camera $openCameraId (selected $id) [$ladderRoute combo ${ladder.comboIndex}]")
            vivoGate?.let { gate ->
                val mode = VivoCameraGate.mode(context)
                // Off also gives back values a killed process left set.
                // The values are system-wide: hold them only for a full-size reader.
                val needed = mode != VivoCameraGate.Mode.OFF &&
                    (photoLens() != null || VivoCameraGate.stillOnly(context, customRawReaderSize()))
                if (!needed) gate.release()
                else vivoGateHeld = gate.acquire(
                    // PhotonVidCam always sets the VCF value too.
                    vcf = mode == VivoCameraGate.Mode.ON_VCF || photoLens()?.photo?.live == true)
            }
            try {
                val callback = deviceCallback(generation)
                val shadingLens = settingsKey(id) ?: id
                LensShadingAuto.currentLens = shadingLens
                LensShadingStrength.loadFor(context, shadingLens)
                Log.i(LOG_TAG, "Lens shading $shadingLens: ${LensShadingAuto.describe(shadingLens)}")
                PackageSpoof.cameraManager(context, cameraManager,
                    LensRecipe.stored[shadingLens]?.callerPackage ?: PackageSpoof.packageName(context)).openCamera(openCameraId, callback, cameraHandler)
                pendingDeviceOpen = callback
                watchForAnswer()
            } catch (failure: IllegalArgumentException) {
                // Queryable but not openable: hidden/vendor IDs answer
                // getCameraCharacteristics yet the service reports them as unknown
                // devices on open (vivo V2562). Must not escape: this runs on the
                // camera thread, where it kills the process. The rejection is
                // deterministic per open ID, so ladder to the direct-physical
                // route first, then exclude the failed IDs and fall through to
                // the next lens instead of wedging on a black viewfinder.
                opening = false
                Log.w(LOG_TAG, "openCamera rejected $openCameraId (selected $id)", failure)
                if (!isCurrent(generation)) return
                // An ID that opened before reporting unknown-device is a camera
                // service hiccup, not a bad lens: never denylist it, and stop the
                // cascade (the next lens would fail the same way). Retry instead.
                val msSinceFault = lastDeviceFaultMs.takeIf { it > 0L }
                    ?.let { SystemClock.elapsedRealtime() - it }
                if (!SessionRecoveryPolicy.shouldDenylistOnOpenRejected(
                        openCameraId, ladder.openedOnceOpenIds, msSinceFault)
                ) {
                    Log.w(LOG_TAG, "Lens $id rejected after opening before or ${msSinceFault ?: "-"}ms " +
                        "after a device fault; treating as transient")
                    if (!scheduleOpenRejectionRetry()) onState("CAMERA UNAVAILABLE")
                    return
                }
                if (advancePastFailedOpen(openCameraId)) return
                ladder.denylist(openCameraId)
                try {
                    // Record both keys: the open ID that refused and the route
                    // identity that failed, so discovery matches exact identities
                    // instead of inferring from prefixes.
                    lensVerdicts.markDead(openCameraId)
                    if (id != openCameraId) lensVerdicts.markDead(id)
                } catch (_: Exception) {
                    // Best effort: a verdict write must never break the fallback path.
                }
                val fallback = SessionRecoveryPolicy.nextLensAfterOpenRejected(
                    candidates, ladder.unopenableOpenIds, ::resolveAvailableOpenCameraId
                )
                if (fallback == null) {
                    Log.w(LOG_TAG, "No openable RAW lens remains (candidates=$candidates rejected=${ladder.unopenableOpenIds})")
                    if (!scheduleOpenRejectionRetry()) onState("CAMERA UNAVAILABLE")
                    return
                }
                Log.w(LOG_TAG, "Lens $id unopenable via $openCameraId; falling back to $fallback")
                selectedCameraId = null
                open()
                return
            }
        } catch (failure: CameraAccessException) {
            opening = false
            Log.w(LOG_TAG, "openCamera failed: ${cameraAccessReason(failure)}")
            if (failure.reason == CameraAccessException.CAMERA_DISCONNECTED ||
                failure.reason == CameraAccessException.CAMERA_ERROR) {
                recoverDeviceFault(generation, "openCamera: ${cameraAccessReason(failure)}")
            } else if (running) onState("CAMERA UNAVAILABLE")
        } catch (failure: SecurityException) {
            opening = false
            Log.w(LOG_TAG, "openCamera denied", failure)
            if (running) onState("CAMERA PERMISSION NEEDED")
        }
    }

    /** Looks once a second, only while the camera owes an answer. */
    private fun watchForAnswer() {
        cameraHandler.removeCallbacks(answerLook)
        cameraHandler.postDelayed(answerLook, CameraAnswerWatch.LOOK_MS)
    }

    /** What the camera has not answered yet, for this start only. */
    private fun awaitedAnswer(): String? = when {
        !running || destroyed -> null
        deferredDeviceOpen == lifecycleGeneration -> "close or open of the lens before, start $lifecycleGeneration"
        pendingDeviceOpen != null -> "open, start $lifecycleGeneration"
        session == null && camera != null && configuringSessionGeneration == lifecycleGeneration &&
            sessionRefusedGeneration != lifecycleGeneration ->
            "session, start $lifecycleGeneration"
        else -> null
    }

    private fun lookForAnswer() {
        val owed = awaitedAnswer()
        // A shot or a merge may slow the phone down: wait for it to end.
        val busy = captureInProgress.get() || cameraCaptureSequenceActive || photoBusy || hexadecaBusy.get() ||
            MergeGpuQuiet.active || MergeGpuQuiet.light || !viewfinder.isAvailable
        when (answerWatch.poll(SystemClock.elapsedRealtime(), owed.takeUnless { busy })) {
            CameraAnswerWatch.Action.WAIT -> Unit
            CameraAnswerWatch.Action.REOPEN -> {
                Log.w(LOG_TAG, "No answer from the camera ($owed); opening it again")
                // Only the notes about the old open and close: a late onOpened closes its device by its old start number.
                pendingDeviceOpen = null
                deferredDeviceOpen = null
                synchronized(cameraStateLock) { closingDevices.clear() }
                onState("RECOVERING PREVIEW")
                restartCameraForConfigurationChange()
                return // the new open watches again
            }
            CameraAnswerWatch.Action.GIVE_UP -> {
                Log.w(LOG_TAG, "Still no answer from the camera ($owed)")
                onState("CAMERA UNAVAILABLE")
                return
            }
        }
        if (owed != null) watchForAnswer()
    }

    private fun deviceCallback(generation: Int) = object : CameraDevice.StateCallback() {
        override fun onOpened(device: CameraDevice) {
            if (pendingDeviceOpen === this) pendingDeviceOpen = null
            synchronized(cameraStateLock) {
                if (!isCurrent(generation)) {
                    closeCameraDevice(device)
                    return
                }
                opening = false
                camera = device
                ladder.onOpened(device.id)
                try {
                    lensVerdicts.markOpenable(device.id)
                    // Same exact-identity recording: under this generation
                    // guard selectedCameraId is the route being opened, so
                    // composites match exactly at discovery time.
                    val identity = selectedCameraId
                    if (identity != null && identity != device.id) {
                        lensVerdicts.markOpenable(identity)
                    }
                } catch (_: Exception) {
                    // Best effort: a verdict write must never break the open path.
                }
            }
            Log.i(LOG_TAG, "Camera device opened: ${device.id}")
            createSession(device, generation)
        }
        override fun onDisconnected(device: CameraDevice) {
            if (pendingDeviceOpen === this) pendingDeviceOpen = null
            synchronized(cameraStateLock) {
                closeCameraDevice(device)
                if (camera === device) camera = null
            }
            if (!isCurrent(generation)) return
            lastDeviceFaultMs = SystemClock.elapsedRealtime()
            opening = false
            Log.w(LOG_TAG, "Camera device disconnected: ${device.id}")
            recoverDeviceFault(generation, "Camera ${device.id} disconnected")
        }
        override fun onError(device: CameraDevice, error: Int) {
            if (pendingDeviceOpen === this) pendingDeviceOpen = null
            synchronized(cameraStateLock) {
                closeCameraDevice(device)
                if (camera === device) camera = null
            }
            if (!isCurrent(generation)) return
            lastDeviceFaultMs = SystemClock.elapsedRealtime()
            opening = false
            // A device that fails before any session exists cannot be fixed by
            // degrading combos, but a vendor composite may still open through
            // its direct-physical route. Contention and policy errors are
            // terminal: retrying those would only spin.
            // With a RAW reader the open itself worked; [recoverDeviceFault] looks at the reader first.
            if (session == null && !(rawReader != null && sessionDataReader && dataReaderArmed) &&
                error != CameraDevice.StateCallback.ERROR_CAMERA_IN_USE &&
                error != CameraDevice.StateCallback.ERROR_MAX_CAMERAS_IN_USE &&
                error != CameraDevice.StateCallback.ERROR_CAMERA_DISABLED &&
                advancePastFailedOpen(device.id)
            ) return
            if (isCurrent(generation) && rawStillOnlySession && cameraCaptureSequenceActive) selectedCameraId?.let {
                fullSizeStillCrashes[it] = ((fullSizeStillCrashes[it] ?: 0) + 1) % 3
            }
            Log.w(LOG_TAG, "Camera device error on ${device.id}: $error")
            // The reopen below then runs the separate photo session.
            if (photoBusy && !livePhotoImage && !refuseLivePhoto("device error $error during the still"))
                leaveExperimentalLens("device error $error during the still")
            if (error == CameraDevice.StateCallback.ERROR_CAMERA_DEVICE ||
                error == CameraDevice.StateCallback.ERROR_CAMERA_SERVICE) {
                recoverDeviceFault(
                    generation, "Camera ${device.id} error $error",
                    retryUnpackedOnStarvation = error == CameraDevice.StateCallback.ERROR_CAMERA_DEVICE
                )
            } else onState(if (error == CameraDevice.StateCallback.ERROR_CAMERA_IN_USE) "CAMERA IN USE" else "CAMERA ERROR")
        }
        // P4: track clean teardown so a stale device reference can never feed
        // a later session or precapture waiter.
        override fun onClosed(device: CameraDevice) {
            synchronized(cameraStateLock) {
                closingDevices.remove(device)
                if (camera === device) camera = null
            }
            if (deferredDeviceOpen?.let(::isCurrent) == true) open()
            if (!isCurrent(generation)) return
            Log.i(LOG_TAG, "Camera device closed: ${device.id}")
        }
    }

    /** Called with cameraStateLock held. */
    /**
     * close() on a session whose camera was taken away (app backgrounded, camera disabled: error 6, root
     * worker HAL restart) throws SecurityException "different process than original client"; uncaught on
     * the camera thread that killed the app and any merge still running (Redmi 200 MP log 2026-12-08).
     */
    /** [DeviceLensProfiles.Profile.previewIntent]: fixed per model. */
    private val profilePreviewIntent by lazy { DeviceLensProfiles.previewIntent() }
    private val profileTemplateOis by lazy { DeviceLensProfiles.templateOis() }

    /** [flush]: also throws away frames that wait inside the camera, see [LensPhoto.plainPreview]. */
    private fun closeSessionQuietly(target: CameraCaptureSession, flush: Boolean = false) {
        watchedClose {
            try { if (flush) target.abortCaptures() else target.stopRepeating() }
            catch (failure: Exception) { Log.w(LOG_TAG, "session ${if (flush) "abortCaptures" else "stopRepeating"} on close: $failure") }
            try { target.close() } catch (failure: Exception) { Log.w(LOG_TAG, "session close: $failure") }
        }
    }

    private fun closeCameraDevice(device: CameraDevice) {
        if (closingDevices.add(device)) watchedClose { device.close() }
    }

    /** The session being closed had RAW and no preview stream. */
    @Volatile private var rawAloneSession = false

    /**
     * Some camera drivers never finish closing a session with RAW alone, and then no lens opens until the phone
     * restarts. The camera thread is stuck inside [close] at that moment, so another thread notices and remembers:
     * from the next session on this phone gets a preview stream beside RAW.
     */
    private fun watchedClose(close: () -> Unit) {
        if (!rawAloneSession || rawAloneHangs()) { close(); return }
        val done = java.util.concurrent.atomic.AtomicBoolean()
        val main = Handler(Looper.getMainLooper())
        // Counted in steps: an app frozen in the background does not count as a hang.
        fun look(left: Int) {
            main.postDelayed({
                if (done.get()) return@postDelayed
                if (left > 0) return@postDelayed look(left - 1)
                Log.w(LOG_TAG, "Closing RAW alone hangs the camera; from now on with a preview stream")
                // Not apply(): the user may have to restart the phone now.
                rawStreamVerdicts().edit().putBoolean(RAW_ALONE_HANGS_KEY, true).commit()
            }, SessionRecoveryPolicy.CLOSE_LOOK_MS)
        }
        look(SessionRecoveryPolicy.CLOSE_LOOKS)
        try { close() } finally { done.set(true) }
    }

    private fun rawStreamVerdicts() = context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)

    /** Learned by [watchedClose], or known before from a test. */
    private fun rawAloneHangs(): Boolean = SessionRecoveryPolicy.rawAloneHangsOnClose(Build.MODEL) ||
        runCatching { rawStreamVerdicts().getBoolean(RAW_ALONE_HANGS_KEY, false) }.getOrDefault(false)

    /** Both synchronous open failure and onDisconnected can report the same fault. */
    private fun recoverDeviceFault(generation: Int, reason: String, retryUnpackedOnStarvation: Boolean = false) {
        cameraHandler.post {
            if (!isCurrent(generation)) return@post
            lastDeviceFaultMs = SystemClock.elapsedRealtime()
            val failed = selectedCameraId ?: return@post
            // The crash shows on the lens opened after it: error 4 on the Note20 Ultra 5 s later, cameras still listed.
            if (failed != rawCrashSuspect && lastDeviceFaultMs - rawCrashSuspectMs < 15_000L) dropCrashingLens()
            val failedOpenId = if (ladder.altRouteActive) sessionAltRoute?.openCameraId
                else sessionPrimaryRoute?.openCameraId
            val retryReader = rawReader != null && rawStreamImages == 0 && dropGpuReaderUsage(reason)
            if (!retryReader && session == null && failedOpenId != null && advancePastFailedOpen(failedOpenId)) return@post
            val verified = runCatching { lensVerdicts.verifiedIds() }.getOrDefault(emptySet())
            val retryFewer = !retryReader && retryUnpackedOnStarvation && tryFewerBuffers(reason)
            val retryUnpacked = !retryReader && !retryFewer && retryUnpackedOnStarvation && session != null && rawStreamImages == 0 &&
                clearPackedFormatPreference(reason)
            // A session that streamed no RAW only because of a saved "needs preview" verdict: the
            // preview combo is what fails here (Moto front: no frames, then error 4 every time), so
            // drop the verdict and retry the same lens raw-only.
            val retryRawOnly = !retryReader && !retryFewer && !retryUnpacked && session != null && rawStreamImages == 0 &&
                ispPreviewRequestNeeded(failed)
            if (retryRawOnly) {
                Log.w(LOG_TAG, "$reason; preview combo streamed no RAW, clearing ISP preview verdict for $failed")
                persistIspPreviewVerdict(failed, false)
            }
            // A hinted session that streamed and then killed the HAL (OnePlus 13
            // CPH2653 cams 3/4 on a fresh install: error 4 a few seconds after
            // start or after a still; the persisted compat flag made them work).
            // Escalate to the compat session (no use-case hints, no fixed AE range).
            val retryCompat = !retryReader && !retryFewer && !retryUnpacked && !retryRawOnly && retryUnpackedOnStarvation &&
                session != null && rawStreamImages > 0 && !rawStreamCompatMode && !pinnedPhysicalRoute
            if (retryCompat) {
                Log.w(LOG_TAG, "$reason; hinted session faulted after streaming, rebuilding compat session")
                rawStreamCompatMode = true
                ladder.comboIndex = 0
                onRawStreamCompatMode()
            }
            // Asked for RAW alone, the driver sent no frame and then gave up the whole camera (Pixel 5, Android 11): once more with a
            // preview stream beside RAW. Its first frame saves the lens's verdict.
            val retryWithPreview = !retryReader && !retryFewer && !retryUnpacked && !retryRawOnly && !retryCompat && session != null &&
                rawAloneSession && rawStreamImages == 0 && sessionStreamMode == RawStreamMode.AUTO && sessionOffersPreview &&
                stalledRawPreviewTried.add(failed)
            if (retryWithPreview) {
                Log.w(LOG_TAG, "$reason; RAW alone gave no frame on $failed, trying it with a preview stream")
                stalledRawPreviewTrial = failed
                ladder.comboIndex = 0
            }
            val next = if (retryReader || retryFewer || retryUnpacked || retryRawOnly || retryCompat || retryWithPreview) failed else deviceFaultRecovery.next(failed, rawCameraIds.filter { id ->
                id in verified && resolveAvailableOpenCameraId(id) != null
            })
            // Invalidate callbacks and release the dead session before waiting for the HAL.
            stop()
            // Keep the foreground controller selectable even after the automatic budget ends.
            running = true
            if (next == null) {
                Log.w(LOG_TAG, "$reason; device recovery exhausted")
                onState("CAMERA UNAVAILABLE")
                return@post
            }
            selectedCameraId = next
            val retryGeneration = lifecycleGeneration
            Log.w(LOG_TAG, "$reason; reopening $next after HAL cooldown")
            onState("RECOVERING CAMERA")
            cameraHandler.postDelayed({
                if (isCurrent(retryGeneration) && camera == null && !opening) open()
            }, 2000L)
        }
    }

    private var lastSessionWaitStatusMs = 0L
    // Guard the asynchronous gap before onConfigured publishes session.
    private var configuringSessionGeneration: Int? = null
    /** The start whose session the camera refused: an answer too, so [awaitedAnswer] owes nothing. */
    private var sessionRefusedGeneration: Int? = null

    private fun createSession(device: CameraDevice, generation: Int) {
        // Surface callbacks arrive on main; device/session callbacks arrive on RawCamera.
        // Serialize both before inspecting or allocating any session outputs.
        if (!isOnCameraThread()) {
            cameraHandler.post { createSession(device, generation) }
            return
        }
        if (!isCurrent(generation) || camera !== device || session != null ||
            configuringSessionGeneration == generation) return
        // Camera open and SurfaceView availability are independent asynchronous events. On a
        // cold launch the device can open first; wait for the surface and let its listener call
        // us again instead of leaving an open camera with no session until the next Activity.
        if (!viewfinder.isAvailable) {
            Log.i(LOG_TAG, "Session deferred: viewfinder surface not available " +
                "(available=${viewfinder.isAvailable} visibility=${viewfinder.visibility})")
            onState("WAITING FOR VIEWFINDER")
            return
        }
        if (!viewfinder.isLaidOut || viewfinder.width <= 0 || viewfinder.height <= 0) {
            // Reposts every frame while unlaid-out: throttle the user-visible status.
            val now = SystemClock.elapsedRealtime()
            if (now - lastSessionWaitStatusMs > 500L) {
                lastSessionWaitStatusMs = now
                Log.i(LOG_TAG, "Session deferred: viewfinder not laid out " +
                    "(laidOut=${viewfinder.isLaidOut} ${viewfinder.width}x${viewfinder.height})")
                onState("WAITING FOR LAYOUT")
            }
            viewfinder.post { createSession(device, generation) }
            return
        }
        val c = characteristics ?: run {
            Log.e(LOG_TAG, "Session aborted: no camera characteristics")
            onState("NO SENSOR DATA")
            return
        }
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: run {
            Log.e(LOG_TAG, "Session aborted: no stream configuration map")
            onState("NO SENSOR DATA")
            return
        }
        // Stream format: auto resolves to RAW_SENSOR; an opted-in packed
        // format wins only when the map actually lists it, otherwise the
        // choice degrades to today's behavior with a log line.
        val xiaomiRaw50Size = xiaomiRaw50Size(c, map)
        val livePhoto = livePhoto()
        val vendorReaderSize = xiaomiRaw50Size ?: livePhoto?.let { Size(it.width, it.height) } ?: customRawReaderSize()
        xiaomiRaw50Session = xiaomiRaw50Size != null || XiaomiUltraRaw50.stillOnly(vendorReaderSize)
        val photoLens = photoLens()
        photoStream = photoLens?.photo
        photoRows = if (photoControlsBeforeVideo == null) DeviceLensProfiles.validRows(selectedCameraId, activeSettingsKey()) else 0
        QuadCrop.activeOrder = if (photoControlsBeforeVideo == null &&
            DeviceLensProfiles.quadLens(selectedCameraId, activeSettingsKey()) != null
        ) c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)?.takeIf { it in 0..3 } ?: 0 else -1
        quadCheck = if (QuadCrop.activeOrder >= 0 &&
            DeviceLensProfiles.quadLens(selectedCameraId, activeSettingsKey())?.quadCheck == true) QuadCrop.Check() else null
        // Only for the Quad crop lens itself: other QuadCrop.remosaic callers (Lapis 50 MP sums) have other levels.
        QuadCrop.black = if (QuadCrop.activeOrder >= 0) staticBlackLevel(c) else -1f
        QuadCrop.white = c.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toFloat() ?: 1023f
        vendorRawReaderActive = vendorReaderSize != null
        rawStillOnlySession = livePhoto != null || rawStillOnly(vendorReaderSize)
        maxResolutionPixelMode = rawStillOnlySession && livePhoto == null && maxResolutionListed(c, vendorReaderSize)
        val vivoStream = vivoUltraStream()
        holdTapFocus = vivoStream != null || photoStream?.separateSession == false
        heldAfRegion = null
        val sessionRawFormat = if (vendorRawReaderActive) android.graphics.ImageFormat.RAW_SENSOR
            else if (vivoStream?.rawFormat == "RAW10") android.graphics.ImageFormat.RAW10
            else if (vivoStream != null) android.graphics.ImageFormat.RAW_SENSOR
            else effectiveRawFormat(selectedCameraId, map)
        lastSessionRawFormat = sessionRawFormat
        val rawSizes = if (vendorReaderSize != null) listOf(vendorReaderSize)
        else if (lapisSessionSpec != null && selectedCameraId == "0")
            listOf(Size(lapisSessionSpec!!.width,lapisSessionSpec!!.height))
        else if (vivoStream != null) listOf(vivoUltraSize(vivoStream))
        else rawOutputSizes(c, map, sessionRawFormat)
        if (rawSizes.isEmpty()) {
            Log.e(LOG_TAG, "Session aborted: no RAW size for format $sessionRawFormat")
            onState("RAW UNAVAILABLE")
            return
        }
        // Packed-RAW probe (field diagnostics): how many packed sizes the
        // map lists, whether or not this session uses them.
        val packedRawSizes =
            (map.getOutputSizes(android.graphics.ImageFormat.RAW10)?.size ?: 0) +
                (map.getOutputSizes(android.graphics.ImageFormat.RAW12)?.size ?: 0) +
                (map.getOutputSizes(IMAGE_FORMAT_RAW14)?.size ?: 0)
        if (packedRawSizes > 0) {
            Log.i(LOG_TAG, "Packed RAW available ($packedRawSizes sizes); session format follows the per-lens preference")
        }
        // The activity is deliberately portrait-locked. Match Photon's preview geometry: camera
        // stream sizes stay in their native landscape order while the view uses the swapped
        // dimensions (3:4 for a 4:3 stream), irrespective of the phone's physical orientation.
        // Empty preview sizes are not terminal: the ladder's RAW-only tail
        // covers HALs that expose no preview stream at all.
        val previewChoices = map.getOutputSizes(android.view.SurfaceHolder::class.java)?.toList().orEmpty()
        val mode = sessionStreamMode
        val combos = sessionStreamCombos(rawSizes, previewChoices, rawStillOnlySession).let { all ->
            if (!physicalPreviewOopses()) all
            else all.filter { it.preview == null }.ifEmpty { all }.also {
                if (it.size != all.size) Log.w(LOG_TAG, "Physical route $activePhysicalCameraId: RAW + preview " +
                    "oopses the MT6989 camsys kernel; RAW-only (use the logical lens for AF)")
            }
        }
        if (combos.isEmpty()) {
            val reason = "No advertised stream combination for ${mode.label}"
            if (advanceSessionLadder(reason)) return
            Log.e(LOG_TAG, reason)
            onState("PREVIEW + RAW UNAVAILABLE")
            return
        }
        ladder.comboIndex = ladder.comboIndex.coerceIn(0, combos.lastIndex)
        // ISP preview-request verdict: cameras proven to stall at ~20 fps
        // raw-only jump straight to the first preview combo; everyone else
        // starts raw-only (the probe below renders the verdict once).
        if (ispForcedCpuTrialCameraId != selectedCameraId) ispForcedCpuTrialCameraId = null
        val ispForcedState = ispForcedPreviewState(selectedCameraId)
        val previewNeededByPlan = (pinnedPhysicalRoute && !physicalPreviewOopses()) || ispPreviewRequestNeeded(selectedCameraId) ||
            (stalledRawPreviewTrial != null && stalledRawPreviewTrial == selectedCameraId) ||
            threeAPreviewWanted(selectedCameraId) || rawStillOnlySession ||
            // 13 Ultra: RAW-only sessions run without HAL 3A (2026-11-12). Directly opened lenses lost this
            // stream when the 3A probe was turned off; pinned ones always have it.
            XiaomiUltraRaw50.is13Ultra() || rothkoAfNeedsPreview() ||
            rawAloneHangs()
        // "Always ISP viewfinder" skips lenses whose HAL starves RAW + preview
        // (realme RMX5011 camera 4: RAW16 + 1440x1080 never delivers a frame).
        val ispForcedWanted = ispForcedState != ISP_FORCED_STILLBORN && (ispPreviewAlways || lowPowerVf == LowPowerVf.DIRECT ||
            (lowPowerVf == LowPowerVf.FITTED && selectedCameraId !in ispLookRefused && photoControlsBeforeVideo == null))
        ispForcedPreviewSession = false
        if (mode == RawStreamMode.AUTO && ladder.comboIndex == 0 && photoStream == null &&
            (previewNeededByPlan || ispForcedWanted)
        ) {
            SessionStreamSelection.firstPreviewComboIndex(combos).takeIf { it > 0 }?.let {
                ladder.comboIndex = it
                ispForcedPreviewSession = !previewNeededByPlan
            }
        }
        if (ispPreviewAlways && ispForcedState == ISP_FORCED_STILLBORN && ladder.comboIndex == 0) {
            Log.i(LOG_TAG, "ISP viewfinder skipped on camera $selectedCameraId: RAW + preview stillborn here; RAW viewfinder")
        }
        sessionOffersPreview = combos.any { it.preview != null }
        val combo = combos[ladder.comboIndex]
        rawAloneSession = combo.preview == null && photoStream == null
        if (mode == RawStreamMode.AUTO && ladder.comboIndex > 0 && combo.preview == null &&
            (threeAPreviewState(selectedCameraId) in 1..THREE_A_CONFIRMED ||
                (threeAPreviewState(selectedCameraId) == 0 && frontAfNeedsPreview(selectedCameraId)))
        ) {
            // Same terminal state for the 3A remedy: every preview step was
            // refused, so this camera stays raw-only with RawLens' own
            // colour/exposure estimates and is never trialled again.
            persistThreeAPreviewState(selectedCameraId, THREE_A_REFUSED)
            Log.w(LOG_TAG, "3A preview remedy refused by HAL; raw-only verdict persisted")
        }
        if (mode == RawStreamMode.AUTO && ladder.comboIndex > 0 && combo.preview == null && ispPreviewRequestNeeded(selectedCameraId)) {
            // The preview remedy failed on this camera: the stillborn ladder
            // fell through every preview step (some HALs crash with any
            // preview+RAW session), landing raw-only. Raw-only is the
            // terminal state even at reduced rate — flip the verdict so cold
            // starts stop retrying a preview session this HAL cannot run.
            persistIspPreviewVerdict(selectedCameraId, false)
            Log.w(LOG_TAG, "Preview remedy refused by HAL; raw-only verdict persisted")
        }
        val rawSize = Size(combo.raw.width, combo.raw.height)
        viewfinder.post {
            onCaptureSurfaceSize?.invoke(rawSize.width, rawSize.height)
        }
        rawZslCapacity = if (xiaomiFullResRawActive) 0 else
            SessionStreamSelection.clampZslCapacityForReader(calculateRawZslCapacity(rawSize), combo.readerMaxImages)
        if (!xiaomiFullResRawActive && rawZslRequested && rawZslCapacity == 0 && calculateRawZslCapacity(rawSize) > 0) {
            // Degraded combo: the reduced reader cannot host a ZSL ring, so this
            // session is viewfinder plus forward capture. Latched like any
            // rejected stream combination; a lens change resets the ladder.
            Log.w(LOG_TAG, "ZSL fallback: REDUCED BUFFERS")
            rawZslDisabledForSession = true
            rawZslFallbackDetail = "REDUCED BUFFERS"
        }
        rawZslRealtimeTimestamps = c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        rawZslBuffer?.clear()
        rawZslBuffer = rawZslCapacity.takeIf { it > 0 }?.let(::RawZslBuffer)?.also { ring ->
            // Focal length in sensor pixels: f(mm) * pixelArrayWidth / physicalWidth(mm).
            val focalMm = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val physical = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
            val focalPx = if (focalMm != null && physical != null && pixels != null && physical.width > 0f)
                focalMm.toDouble() * pixels.width / physical.width else Double.NaN
            ring.blurLimitRadians = RawZslBuffer.blurLimitRadians(focalPx)
            Log.i(LOG_TAG, "ZSL blur limit ${RawZslBuffer.BLUR_LIMIT_PX}px focal=${"%.0f".format(focalPx)}px " +
                "-> ${"%.2e".format(ring.blurLimitRadians)} rad")
        }
        publishRawZslStatus()

        val previewSize = combo.preview?.let { Size(it.width, it.height) }
        this.previewSize = previewSize
        vendorModeRawArrived = false
        vendorModeStartupLogged = false
        rawZslTargetFpsRange = chooseRawZslFpsRange(c, rawSize)
        // RAW-only sessions leave the ISP SurfaceView alone.
        previewSize?.let { ps ->
            viewfinder.post { viewfinder.setAspectRatio(ps.height, ps.width) }
        }

        // RAW-only combos skip the preview surface entirely: the session runs
        // a single RAW stream and the RAW viewfinder is the only display.
        val surface: Surface? = combo.preview?.let { pv ->
            val size = Size(pv.width, pv.height)
            beginLowPowerSession(c, rawSize, size)?.let { return@let it }
            val live = viewfinder.surface
            if (live == null || !viewfinder.hasBufferSize(size)) {
                // Camera outputs must be a supported size: pin the SurfaceView buffer
                // and resume from its surfaceChanged callback (PhotonCamera's order).
                // Checked before the RAW reader exists: a cold start always lands here once.
                rawReaderMaxImages = 0
                Log.i(LOG_TAG, "Session deferred: ISP SurfaceView buffer -> ${pv.width}x${pv.height}")
                viewfinder.post { viewfinder.requestBufferSize(size) }
                return
            }
            live
        }

        // maxImages must fit the whole ring plus frames still waiting for their
        // capture result (~5 at 30 fps with ZSL_PAIR_TIMEOUT_MS) plus transition
        // slack, plus a small rearm overlap so the ring refills during the drain
        // tail of a burst (see resumeRawZslIfIdle). Without the pairing headroom
        // a full ring (up to MAX_ZSL_FRAMES) plus normal result lag exceeds maxImages and wedges
        // the gralloc queue into overflow + Mali unlock errors. Degraded combos
        // carry a burst-minimum reader instead and run without a ZSL ring.
        val readerMaxImages = livePhoto?.buffers ?: combo.readerMaxImages
        // GPU-sampled reader trial: CPU_READ keeps every plane consumer
        // (ZSL, histogram, peaking, NEON, upload tiers) working while
        // GPU_SAMPLED_IMAGE lets gralloc hand the sampled-image tier a
        // GPU-shareable allocation (drivers that need one reject CPU-only
        // buffers). Known-starving HALs (Xiaomi 25080RABDG / MT6878:
        // session configures, zero images arrive) disarm via the stillborn
        // ladder and persist the verdict; EGL import of CPU-only buffers
        // stays fenced behind runtime probing. See VfGpuImport.
        if (!vendorRawReaderActive && vivoStream == null &&
            vfGpuReaderTrialArmed && !vfGpuReaderPreflightOk(rawSize.width, rawSize.height)
        ) {
            // Allocator refuses the trial usage up front (MT6878-class
            // grallocs): skip the stillborn session entirely and go
            // straight CPU-only. Not persisted: the probe is free and
            // size-adaptive, unlike an observed starvation verdict.
            Log.w(LOG_TAG, "GPU-reader pre-flight refused ${rawSize.width}x${rawSize.height}; CPU-only reader")
            vfGpuReaderTrialArmed = false
        }
        // Packed buffers cannot import as RAW16: CPU-only reader while
        // packed is active, without touching the trial flag (it never
        // re-arms in-session, so disarming here would leak into later
        // RAW_SENSOR sessions).
        val packedSession = sessionRawFormat != android.graphics.ImageFormat.RAW_SENSOR
        if (packedSession) {
            Log.i(LOG_TAG, "Packed RAW session; no sampled-image reader")
        }
        val reader = if (vendorRawReaderActive || vivoStream != null) {
            try {
                // vivo's full-size modes configure only with no usage or GPU_DATA_BUFFER (rawr).
                val usage = if (livePhoto != null || (vivoGateHeld && rawStillOnlySession)) HardwareBuffer.USAGE_GPU_DATA_BUFFER
                    else if (vendorRawReaderActive) RawSizePreferenceStore.VENDOR_READER_USAGE
                    else HardwareBuffer.USAGE_CPU_READ_OFTEN
                ImageReader.newInstance(rawSize.width, rawSize.height, sessionRawFormat,
                    readerMaxImages, usage)
            } catch (failure: RuntimeException) {
                handleSessionSetupFailed(generation, "RAW reader ${rawSize.width}x${rawSize.height} rejected: ${failure.message}")
                return
            }
        } else {
            // Settings > Photo > RAW ImageReader usage. Auto adds PhotonCamera's
            // 0x100000 only when the map hides RAW_SENSOR (Samsung M35 trial size).
            val ispCpuReader = ispForcedPreviewSession &&
                (ispForcedPreviewState(selectedCameraId) == ISP_FORCED_CPU_READER ||
                    ispForcedCpuTrialCameraId == selectedCameraId)
            val usageMode = RawReaderUsage.mode(context)
            val rawAdvertised = runCatching { map.getOutputSizes(sessionRawFormat)?.isNotEmpty() == true }.getOrDefault(false)
            val dataReader = dataReaderArmed && !ispCpuReader && rawAdvertised && usageMode == RawReaderUsage.Mode.AUTO &&
                dataReaderPreflightOk(rawSize.width, rawSize.height, sessionRawFormat)
            sessionDataReader = dataReader
            val gpuReader = dataReader || (vfGpuReaderTrialArmed && !packedSession && !ispCpuReader)
            if (ispCpuReader && vfGpuReaderTrialArmed && !packedSession) {
                Log.i(LOG_TAG, "Forced ISP preview on camera $selectedCameraId; CPU-only reader")
            }
            sessionGpuReader = gpuReader
            val baseUsage = if (dataReader) SessionRecoveryPolicy.DATA_READER_USAGE
            else if (gpuReader)
                HardwareBuffer.USAGE_CPU_READ_OFTEN or HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE
            else HardwareBuffer.USAGE_CPU_READ_OFTEN
            Log.i(LOG_TAG, "RAW memory label: ${if (dataReader) "GPU data buffer" else if (gpuReader) "GPU sampled image" else "CPU"} " +
                "(not the viewfinder route; that is 'VF GPU active')")
            val usage = RawReaderUsage.override(usageMode, rawAdvertised, baseUsage)
                ?: baseUsage.takeIf { gpuReader }
            if (usage != null && usage != baseUsage) {
                Log.i(LOG_TAG, "RAW reader usage ${usageMode.name} 0x${usage.toString(16)} (advertised=$rawAdvertised)")
            }
            try {
                if (usage != null) ImageReader.newInstance(rawSize.width, rawSize.height, sessionRawFormat, readerMaxImages, usage)
                else ImageReader.newInstance(rawSize.width, rawSize.height, sessionRawFormat, readerMaxImages)
            } catch (failure: RuntimeException) {
                handleSessionSetupFailed(generation, "RAW reader ${rawSize.width}x${rawSize.height} rejected: ${failure.message}")
                return
            }
        }
        // Not a trailing `.also`: after an else-if chain that binds to the inner
        // `if` only, leaving the first branch's reader without a listener.
        rawReaderMaxImages = readerMaxImages
        rawReaderHasZslBudget = needsBurstReaderBudget()
        // A live photo reader only ever gets stills, and its planes have no CPU access.
        reader.setOnImageAvailableListener({ source ->
            if (livePhoto != null) onPhotoImage(source, generation) else onRawImageAvailable(source, generation)
        }, cameraHandler)
        rawStreamImages = 0
        lastRawImageReceivedMs = 0L
        pendingPreviewNanos = 0L
        rawImagesSinceRecovery = 0
        rawStreamResults = 0
        rawStreamFailures = 0
        // Arm the ISP frame-rate probe on the raw-only default step while
        // this camera has no persisted verdict. Any rebuild disarms via this
        // reset; degraded raw-only tail steps never arm (their preview steps
        // were already rejected — jumping back would loop the ladder).
        fpsProbeArmed = mode == RawStreamMode.AUTO && photoStream == null && !pinnedPhysicalRoute &&
            combo.label == SessionStreamSelection.RAW_ONLY_FULL_LABEL &&
            selectedCameraId != null && !ispPreviewVerdictKnown(selectedCameraId)
        fpsProbeCameraId = selectedCameraId
        fpsProbeFirstNs = 0L
        fpsProbeSlowestNs = 0L
        fpsProbeShot = captureSequence.get()
        // Arm the 3A probe on the first raw-only step only: a degraded
        // raw-only tail means the preview steps were already refused.
        threeAProbeArmed = mode == RawStreamMode.AUTO && photoStream == null && !pinnedPhysicalRoute &&
            combo.preview == null && ladder.comboIndex == 0 && sessionOffersPreview &&
            lapisSessionSpec == null && selectedCameraId != null &&
            threeAPreviewState(selectedCameraId) < THREE_A_MAX_TRIALS
        threeAProbeFirstMs = 0L
        threeAProbeAfFrames = 0
        logRawStreamCombo(map, rawSize, previewSize, combo.label, ladder.comboIndex, combos.size)
        synchronized(cameraStateLock) {
            if (!isCurrent(generation) || camera !== device) {
                reader.setOnImageAvailableListener(null, null)
                reader.close()
                rawReaderMaxImages = 0
                return
            }
            rawReader = reader
            previewSurface = surface
            try {
                openPhotoOutputs(c, rawSize, generation)
                if (surface == null) openCompanionStream()
            } catch (failure: RuntimeException) {
                Log.w(LOG_TAG, "Full-size photo output rejected", failure)
                discardSessionOutputs(reader, surface)
                handleSessionSetupFailed(generation, "full-size photo output rejected: ${failure.message}")
                return
            }
            configuringSessionGeneration = generation
            watchForAnswer()
            try {
                createPerformanceSession(device, surface, reader.surface, generation)
            } catch (failure: CameraAccessException) {
                discardSessionOutputs(reader, surface)
                handleSessionSetupFailed(generation, "session creation failed: ${cameraAccessReason(failure)}")
            } catch (failure: IllegalArgumentException) {
                Log.w(LOG_TAG, "Session surfaces rejected by HAL", failure)
                discardSessionOutputs(reader, surface)
                handleSessionSetupFailed(generation, "session surfaces rejected by HAL")
            } catch (failure: UnsupportedOperationException) {
                Log.w(LOG_TAG, "Session creation unsupported by HAL", failure)
                discardSessionOutputs(reader, surface)
                handleSessionSetupFailed(generation, "session creation unsupported by HAL")
            } catch (_: IllegalStateException) {
                discardSessionOutputs(reader, surface)
                if (camera === device) camera = null
                if (isCurrent(generation)) onState("CAMERA CLOSED")
            }
        }
    }

    /**
     * One-line stream inventory per session: the sizes, queue depth and HAL
     * timing the RAW repeating stream runs under. This is the field evidence
     * that separates a stillborn stream (unsatisfiable combo) from a dead
     * viewfinder (delivery works, rendering fails).
     */
    private fun logRawStreamCombo(
        map: StreamConfigurationMap,
        rawSize: Size,
        previewSize: Size?,
        comboLabel: String,
        comboIndex: Int,
        comboCount: Int
    ) {
        val minFrameNs = runCatching {
            map.getOutputMinFrameDuration(android.graphics.ImageFormat.RAW_SENSOR, rawSize)
        }.getOrNull()
        val stallNs = runCatching {
            map.getOutputStallDuration(android.graphics.ImageFormat.RAW_SENSOR, rawSize)
        }.getOrNull()
        val previewLabel = previewSize?.let { "${it.width}x${it.height}" } ?: "none"
        sessionStreamShape = "raw=${rawSize.width}x${rawSize.height},preview=$previewLabel"
        Log.i(
            LOG_TAG,
            "RAW stream combo raw=${rawSize.width}x${rawSize.height} preview=$previewLabel " +
                "maxImages=$rawReaderMaxImages minFrameNs=${minFrameNs ?: "?"} stallNs=${stallNs ?: "?"} " +
                "compat=$rawStreamCompatMode gpuTrial=$vfGpuReaderTrialArmed combo=$comboLabel attempt=${comboIndex + 1}/$comboCount"
        )
    }

    @Suppress("DEPRECATION")
    /**
     * RAW ImageReader listener body (camera handler). Routes each acquired
     * image to the viewfinder, scopes, ZSL ring pairing, metering, or a
     * forward capture; recovers from maxImages overflow. [generation] is the
     * session that created [reader]; stale callbacks return immediately.
     */
    private fun onRawImageAvailable(reader: ImageReader, generation: Int) {
        if (!isCurrent(generation)) return
        try {
            // Consume every queued RAW in timestamp order while ZSL is running.
            // acquireLatestImage() implicitly discards intermediate RAW buffers. At a
            // 30 fps repeating stream that can also discard the exact image whose
            // TotalCaptureResult is waiting in [pairing], delaying both ring
            // fill and the first RAW histogram until a later capture. Keeping the loop
            // on this camera Handler drains the ImageReader quickly; RawZslBuffer owns
            // only the configured ring and closes its oldest frame on every overflow.
            // A continuously replenished reader must yield to result, shutter and
            // timeout messages. Sampling makes an unbounded drain loop self-starve.
            var drained = 0
            do {
                drained++
                val image = reader.acquireNextImage() ?: break
                val rootSpec = lapisSessionSpec
                if (rootSpec != null) {
                    val accepted = try { rootSpec.accepts(image) } catch (failure: Exception) {
                        image.close()
                        Log.e(LOG_TAG, "Redmi sensor verification failed", failure)
                        onState("REDMI SENSOR VERIFICATION FAILED")
                        stop()
                        return
                    }
                    if (!accepted) { image.close(); continue }
                }
                lastRawImageReceivedMs = SystemClock.elapsedRealtime()
                if (!vendorModeRawArrived) {
                    vendorModeRawArrived = true
                    val staged = runCatching { VendorSensorModePolicy.staged(vendorKeys(selectedCameraId)) }.getOrDefault(false)
                    if (staged) cameraHandler.post {
                        if (isCurrent(generation) && rawReader === reader) {
                            Log.i(LOG_TAG, "VENDOR_MODE_BOOTSTRAP route=$selectedCameraId first RAW received; applying mode on live requests")
                            updateRepeatingRequest(preserveRawZslBuffer = false)
                        }
                    }
                }
                if (activeFramesRemaining.get() <= 0 && rawPreviewFailures > 0 && !rawPreviewUnavailable &&
                    ++rawImagesSinceRecovery >= SessionRecoveryPolicy.RECOVERED_IMAGES) {
                    rawPreviewFailures = 0
                }
                if (rawStreamImages >= SessionRecoveryPolicy.STABLE_STREAM_IMAGES) {
                    stalledSessionRebuilds = 0
                    if (readerCapTrial && needsBurstReaderBudget()) {
                        readerCapTrial = false
                        context.getSharedPreferences(VF_GPU_READER_PREFS, Context.MODE_PRIVATE).edit().putInt(READER_CAP_KEY, readerCap).apply()
                        Log.i(LOG_TAG, "RAW streams with $rawReaderMaxImages buffers; kept as this phone's limit")
                    }
                    stalledRawPreviewTrial?.takeIf { it == selectedCameraId && previewSize != null }?.let {
                        stalledRawPreviewTrial = null
                        persistIspPreviewVerdict(it, true)
                        Log.i(LOG_TAG, "RAW streams with a preview target on camera $it; persisted")
                    }
                }
                if (activeFramesRemaining.get() <= 0 && rawStreamImages++ == 0) {
                    selectedCameraId?.let(deviceFaultRecovery::onFrames)
                    cameraHandler.post { answerWatch.reset() }
                    if (companionTargeted && companionSpec?.running != true) {
                        // Needed on every start request, then it only holds results back (rawr).
                        companionTargeted = false
                        cameraHandler.post {
                            if (isCurrent(generation) && rawReader === reader) updateRepeatingRequest(preserveRawZslBuffer = true)
                        }
                    }
                    Log.i(LOG_TAG, "First RAW stream image ${image.width}x${image.height} ts=${image.timestamp}")
                    // Frames flowing (not merely a configured session)
                    // is the verification event. Idempotent, so a
                    // stale frame attributing to the same identity is
                    // harmless; generation-gated above.
                    if (sessionStreamMode == RawStreamMode.AUTO && previewSize != null &&
                        threeAPreviewState(selectedCameraId) in 1..THREE_A_MAX_TRIALS
                    ) {
                        // The RAW+preview trial streams: keep it across cold starts.
                        persistThreeAPreviewState(selectedCameraId, THREE_A_CONFIRMED)
                        Log.i(LOG_TAG, "3A preview remedy streaming; RAW+preview persisted for $selectedCameraId")
                    }
                    val verifiedIdentity = pendingVerifiedIdentity
                    pendingVerifiedIdentity = null
                    if (verifiedIdentity != null) {
                        try {
                            lensVerdicts.markVerified(verifiedIdentity)
                        } catch (_: Exception) {
                            // Best effort: verdicts never break streaming.
                        }
                    }
                }
                if (rawStreamImages == ExperimentalLenses.PROOF_FRAMES) experimentalViewfinderRuns()
                quadCheck?.takeIf { activeFramesRemaining.get() <= 0 && it.due(rawStreamImages) }?.let { check ->
                    val block = runCatching { SensorModeProbe.blockIn(image) }.getOrDefault(0)
                    val quad = check.add(block)
                    Log.i(LOG_TAG, "Crop lens $selectedCameraId pixels: block=$block frame=$rawStreamImages quad=$quad")
                    if (quad != null) quadCheck = null
                    if (quad == false) QuadCrop.activeOrder = -1
                }
                if (fpsProbeArmed) {
                    if (rawStreamImages == 1) {
                        fpsProbeFirstNs = image.timestamp
                    } else if (rawStreamImages == ISP_PROBE_FRAMES) {
                        fpsProbeArmed = false
                        evaluateIspFpsProbe(image.timestamp)
                    }
                }
                if (ispForcedCpuTrialCameraId != null && ispForcedCpuTrialCameraId == selectedCameraId) {
                    // The CPU-only retry streams where the GPU-usage reader starved:
                    // remember it for this lens only (other lenses keep the GPU reader).
                    persistIspForcedPreviewState(ispForcedCpuTrialCameraId, ISP_FORCED_CPU_READER)
                    Log.w(LOG_TAG, "Forced ISP preview streams with CPU-only reader on camera $ispForcedCpuTrialCameraId; persisted")
                    ispForcedCpuTrialCameraId = null
                }
                if (dataReaderConvicted) {
                    dataReaderConvicted = false
                    runCatching {
                        context.getSharedPreferences(VF_GPU_READER_PREFS, Context.MODE_PRIVATE)
                            .edit().putBoolean(DATA_READER_STARVED_KEY, true).apply()
                    }
                    Log.w(LOG_TAG, "Data-buffer reader convicted; not asked for again on this device")
                }
                if (vfGpuTrialConvicted) {
                    // Control verdict: the trial delivered zero, the
                    // disarmed session delivers — GPU usage starves
                    // this HAL. Persist so cold starts skip the trial.
                    vfGpuTrialConvicted = false
                    persistVfGpuReaderVerdict()
                    Log.w(LOG_TAG, "GPU-reader trial convicted; CPU-only reader persisted")
                }
                RawImageOwnership.adopt(image, reader) {
                    cameraHandler.post { closeRetiredRawReaders() }
                }
                patchHotPixelsOnArrival(image)
                scoreTapFocus(image)
                // Histogram delivery follows RAW arrival, independent of ZSL pairing
                // and capture/save state. VF-only repeating frames are useful too.
                val mergeQuiet = MergeGpuQuiet.active
                if (mergeQuiet != vfMergeQuiet) {
                    vfMergeQuiet = mergeQuiet
                    activeVf()?.setMonitoringSuspended(mergeQuiet || ispDisplayShown)
                }
                val mergeLight = MergeGpuQuiet.light
                MergeGpuQuiet.saveJobRunning = pendingMergeCount.get() > 0 || pendingFrameSaveCount.get() > 0
                refreshIspDisplay()
                if (!mergeQuiet) {
                val ownResult = meteringResults[image.timestamp]
                val sensorResult = (ownResult ?: latestPreviewResult)?.let { pinnedSensorResult(it) ?: it }
                rawViewfinder?.frameExposure =
                    if (ownResult == null && startedExposuresTrue) startedExposures[image.timestamp] else null
                if (!mergeLight) {   // scopes + exposure assist pause while a merge owns the GPU (VF itself keeps running)
                characteristics?.let { publishRawScopeIfDue(image, it) }
                characteristics?.let { rawExposureAssist.offer(image, it, developFocusView,
                    result = meteringResults[image.timestamp] ?: latestPreviewResult, cameraId = selectedCameraId ?: "0") }
                }
                // The dual-RAW worker owns these allocations through Vulkan completion;
                // don't concurrently hand the same AHB to the viewfinder GPU context.
                VfLensWarp.current = if (activeVf() != null && !ispDisplayShown) vfLensDistortion() else null
                if (!activeDualRaw && (!ispDisplayShown || ispDirectSession)) characteristics?.let {
                    (if (ispDirectSession) bguViewfinder else activeVf())?.apply {
                        setSensorLevels(dngMetadataOverrides(selectedCameraId))
                        setLensDistortion(vfLensDistortion())
                        offer(image, it, sensorResult)
                    }
                }
                }
                if (activeFramesRemaining.get() > 0 && photoStream == null && pairing.stillOvertakenBy(image.timestamp)) {
                    val shot = captureSequence.get()
                    cameraHandler.post { if (isCurrent(generation) && shot == captureSequence.get()) retakeLostStill("newer images arrived") }
                }
                if (pairing.consumePreviewRaw(image.timestamp)) {
                    RawImageOwnership.release(image)
                    continue
                }
                if (rawZslStreaming && activeFramesRemaining.get() <= 0) {
                    // Bound outstanding gralloc buffers before they hit maxImages:
                    // each unmatched image waits up to ZSL_PAIR_TIMEOUT_MS for its
                    // result, so a lagging HAL can otherwise hold a full timeout
                    // window on top of the ring and wedge Mali/Adreno
                    // BufferQueues into unlock errors.
                    relieveZslReaderPressureIfNeeded()
                    val timestamp = image.timestamp
                    pairing.putImage(timestamp, image)
                    if (pairing.hasZslResult(timestamp)) {
                        pairAvailableFrame(timestamp)
                    } else {
                        schedulePairTimeout(timestamp, reportCaptureFailure = false)
                    }
                    continue
                }
                if ((rawHistogramStreaming || ettrStreaming || programStreaming || stuckExposure.due(SystemClock.elapsedRealtime())) && activeFramesRemaining.get() <= 0) {
                    val cameraCharacteristics = characteristics
                    if (cameraCharacteristics == null) {
                        RawImageOwnership.release(image)
                        continue
                    }
                    // Histogram sampling is small (~8k blocks) and stays inline.
                    // AE metering (~32k blocks, hundreds of ms on some sensors)
                    // runs on the metering executor: blocking the camera handler
                    // here stalls RAW acquisition and the HAL backpressures the
                    // whole preview pipeline down to ~1 fps.
                    if (rawHistogramStreaming) publishRawScopeIfDue(image, cameraCharacteristics)
                    dispatchMeteringSample(image, cameraCharacteristics)
                    continue
                }
                if (activeFramesRemaining.get() <= 0) {
                    RawImageOwnership.release(image)
                    continue
                }
                if (photoStream != null) {
                    // The still comes from the photo reader; this is the viewfinder's copy of it.
                    RawImageOwnership.release(image)
                    continue
                }
                val timestamp = image.timestamp
                if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
                    Log.d(
                        LOG_TAG,
                        "RAW image timestamp=$timestamp remaining=${activeFramesRemaining.get()} " +
                            "zsl=$rawZslStreaming pending=${pairing.pendingImageCount}"
                    )
                }
                pairing.putImage(timestamp, image)
                schedulePairTimeout(timestamp, reportCaptureFailure = false)
                pairAvailableFrame(timestamp)
            } while (drained < 2 && (rawViewfinderStreaming || rawZslStreaming || rawHistogramStreaming || ettrStreaming || programStreaming) && activeFramesRemaining.get() <= 0)
        } catch (_: IllegalStateException) {
            if (rawZslStreaming) {
                // At 30 fps a brief handler stall (or lagging capture results) can
                // fill the small ImageReader queue once. maxImages are already
                // outstanding at this point, so acquiring-and-closing queued
                // images alone frees nothing: drop one held slot first (oldest
                // unmatched, else oldest ring frame) and then drain. Only a
                // persistently sick stream falls back.
                when (zslHealth.onReaderOverflow()) {
                    ZslStreamHealth.OverflowAction.DRAIN -> {
                        Log.w(LOG_TAG, "RAW ImageReader overflowed during ZSL stream; draining")
                        relieveZslReaderPressure()
                        drainQueuedRawImages(rawReader)
                    }
                    ZslStreamHealth.OverflowAction.LATCH_AND_COOLDOWN -> {
                        Log.w(LOG_TAG, "ZSL repeating stream never productive; burst-mode on")
                        cooldownRawZslForRetry("RAW buffer limit reached")
                    }
                    ZslStreamHealth.OverflowAction.COOLDOWN ->
                        cooldownRawZslForRetry("RAW buffer limit reached")
                }
            }
            else if (rawHistogramStreaming || ettrStreaming || programStreaming) {
                Log.w(LOG_TAG, "RAW ImageReader overflowed during metering stream; draining")
                drainQueuedRawImages(rawReader)
            } else {
                Log.e(LOG_TAG, "RAW ImageReader reached maxImages during forward capture")
                activeFramesRemaining.set(0)
                cameraCaptureSequenceActive = false
                captureSequence.incrementAndGet()
                try {
                    session?.abortCaptures()
                } catch (_: Exception) {   // also SecurityException once the camera was taken away
                    // The normal capture error path below restores preview/ZSL if possible.
                }
                // Release HAL-queued frames too, so the next press does
                // not inherit a full reader from this aborted burst.
                drainQueuedRawImages(rawReader)
                closeAllPendingPairs()
                // Wedge recovery: free ring slots too (closeAllPendingPairs
                // preserves them; holdout transfers are unaffected).
                clearRawZslBuffer()
                // A top-up chain keeps its holdout plus arrivals as a
                // partial burst; anything else was already closed above.
                if (topupActive) finishTopupBurst()
                else {
                    finishCapture("CAPTURE ERROR: RAW buffer limit reached")
                    resumeRawZslIfIdle()
                }
                noteChainDeadAndMaybeRecover()
            }
        }
    }

    /** Releases the RAW reader and preview surface of a session that failed to configure. */
    private fun discardSessionOutputs(reader: ImageReader, surface: Surface?) {
        configuringSessionGeneration = null
        rawReader = null
        rawReaderMaxImages = 0
        previewSurface = null
        endLowPowerSession()
        reader.setOnImageAvailableListener(null, null)
        reader.close()
        closePhotoOutputs()
        // [surface] is the SurfaceView holder's: never released here.
    }

    /**
     * Camera2's modern session API lets the HAL see the intended stream roles before it allocates
     * buffers. We only attach stream-use-case hints when the exact configuration is reported as
     * supported; otherwise the same modern session is submitted without hints.
     */
    private fun createPerformanceSession(
        device: CameraDevice,
        preview: Surface?,
        raw: Surface,
        generation: Int
    ) {
        val callback = sessionCallback(device, generation)
        val plan = chooseSessionPerformancePlan(device, preview, raw, callback)
        lastSessionPlanLabel = plan.label
        val lensMode = runCatching { vendorKeys(selectedCameraId).operatingMode }.getOrDefault(0)
        val opmode = fullSizeSessionMode(lensMode)
        val builtReport = lastVendorSessionReport ?: VendorKeyApplyReport(emptyList(), emptyList())
        val vivoStream = vivoUltraStream()
        if (vivoStream != null && (plan.configuration.sessionParameters == null ||
                DeviceLensProfiles.FORCE_MODE !in builtReport.applied)) {
            rawReader?.let { discardSessionOutputs(it, previewSurface) }
            handleSessionSetupFailed(generation, "${vivoStream.name}: vivo sensor-mode key rejected")
            return
        }
        val photo = photoStream
        val photoKeys = photo?.sessionKeyNames.orEmpty()
        if (photoKeys.isNotEmpty() && (plan.configuration.sessionParameters == null ||
                photoKeys.any { it !in builtReport.applied })) {
            rawReader?.let { discardSessionOutputs(it, previewSurface) }
            handleSessionSetupFailed(generation, "full-size session keys rejected")
            return
        }
        VendorSessionOpener(
            device, plan.configuration, opmode, listOfNotNull(preview, raw), cameraHandler,
            isCurrent = { isCurrent(generation) && camera === device },
            configured = { attempt, legacy, configured ->
                vendorSessionOpmode = attempt.operatingMode
                if (!attempt.parameters) {
                    if (vendorSessionRawFps != 0) rawFpsDiagnostic += "; session FPS parameters NOT APPLIED (fallback)"
                    vendorSessionFingerprint = VendorKeyApply.fingerprint(emptyList())
                    vendorSessionRawFps = 0
                }
                val detail = "Configured mode ${attempt.operatingMode}" +
                    if (attempt.operatingMode != opmode) " (requested $opmode; fallback)" else ""
                lastVendorSessionReport = if (attempt.parameters) builtReport.copy(detail = detail)
                    else builtReport.rejected(detail + if (legacy) "; legacy outputs, no session keys" else "; no session keys")
                lastSessionPlanLabel = "${plan.label} mode=${attempt.operatingMode}" + if (legacy) " LEGACY" else ""
                callback.onConfigured(configured)
            },
            failed = { reason ->
                lastVendorSessionReport = builtReport.rejected("Session failed: $reason")
                rawReader?.let { discardSessionOutputs(it, previewSurface) }
                handleSessionSetupFailed(generation, reason)
            },
            log = { Log.i(LOG_TAG, it) },
            // Only the 14 Ultra refuses other modes; the F7's 36890 attempt falls back to mode 0.
            requireOperatingMode = xiaomiRaw50Session && XiaomiUltraRaw50.requiresSessionMode(),
            requireSessionParameters = vivoStream != null || photoKeys.isNotEmpty(),
            // Legacy surface lists discard the physical camera binding.
            allowLegacyOutputs = activePhysicalCameraId == null && photo == null && !maxResolutionPixelMode
        ).open()
    }

    private data class SessionPerformancePlan(
        val configuration: SessionConfiguration,
        val label: String
    )

    private fun chooseSessionPerformancePlan(
        device: CameraDevice,
        preview: Surface?,
        raw: Surface,
        callback: CameraCaptureSession.StateCallback
    ): SessionPerformancePlan {
        val availableUseCases = if (
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            supportsCapability(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_STREAM_USE_CASE)
        ) {
            characteristics?.get(CameraCharacteristics.SCALER_AVAILABLE_STREAM_USE_CASES)?.toSet()
                ?: emptySet()
        } else {
            emptySet()
        }

        fun configuration(previewUseCase: Long?, rawUseCase: Long?): SessionConfiguration {
            val outputs = mutableListOf<OutputConfiguration>()
            preview?.let {
                val previewOutput = OutputConfiguration(it)
                // Standard Camera2 logical -> physical routing: keep the logical CameraDevice open,
                // but bind both streams to the selected physical member. Standalone/vendor-direct
                // routes leave this null and behave exactly as before.
                activePhysicalCameraId?.let(previewOutput::setPhysicalCameraId)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    previewUseCase?.let(previewOutput::setStreamUseCase)
                }
                outputs += previewOutput
            }
            val rawOutput = OutputConfiguration(raw)
            activePhysicalCameraId?.let(rawOutput::setPhysicalCameraId)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                rawUseCase?.let(rawOutput::setStreamUseCase)
            }
            if (maxResolutionPixelMode && Build.VERSION.SDK_INT >= 31) {
                rawOutput.addSensorPixelModeUsed(CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
            }
            outputs += rawOutput
            companionReader?.let { reader ->
                outputs += companionSpec?.let { boundOutput(reader.surface, it.useCase) } ?: OutputConfiguration(reader.surface)
            }
            photoReader?.takeIf { photoStream?.separateSession == false }?.let {
                val useCase = photoStream?.useCase ?: 0L
                outputs += if (useCase != 0L) boundOutput(it.surface, useCase) else OutputConfiguration(it.surface)
            }
            val sessionConfig = SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                outputs,
                cameraExecutor,
                callback
            )
            // Session-init entries must be attached before session creation.
            attachVendorSessionParams(device, sessionConfig)
            if (preview == null && sessionConfig.sessionParameters == null) attachPreviewFps(device, sessionConfig)
            return sessionConfig
        }

        if (preview == null) {
            // RAW-only last resort: a single stream with no use-case hints at
            // all. Per spec DEFAULT on a RAW output behaves like STILL_CAPTURE
            // ("same behavior as the default JPEG and RAW related formats",
            // metadata_definitions.xml); leaving the hint unset avoids the
            // stall observed on Samsung HALs with an explicit tag.
            return SessionPerformancePlan(configuration(null, null), "RAW ONLY")
        }

        livePhoto()?.takeIf { it.useCase != 0L && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU }?.let {
            return SessionPerformancePlan(configuration(it.preview?.useCase, it.useCase), "LIVE FULL-SIZE (vendor use cases)")
        }

        if (pinnedPhysicalRoute) return SessionPerformancePlan(configuration(null, null), "DEFAULT (pinned physical)")

        if (xiaomiRaw50Session || rawStillOnlySession) {
            // Full-size vendor sessions (Qualcomm Quad Res 32777, OPPO full-res, Xiaomi 50 MP): no use-case
            // hints, like PhotonCamera. OnePlus 13 2026-12-09: with PREVIEW + STILL_CAPTURE hints every 50 MP
            // still failed at once (reason 0) on cams 0/3/4; the same session untagged (compat) captured fine.
            return SessionPerformancePlan(configuration(null, null), "DEFAULT (full-size vendor)")
        }

        // Directly opened lenses run like the pinned ones, which work on this phone.
        if (XiaomiUltraRaw50.is13Ultra()) return SessionPerformancePlan(configuration(null, null), "DEFAULT (13 Ultra)")

        if (rawStreamCompatMode) {
            // Stillborn-stream fallback (Samsung): no stream-use-case hints at
            // all. Per spec an untagged RAW output already behaves like
            // STILL_CAPTURE; the difference is field-observed (an explicit
            // tag stalled repeating delivery on Samsung), not documented.
            return SessionPerformancePlan(configuration(null, null), "DEFAULT (compat)")
        }

        val candidates = buildList<Triple<Long?, Long?, String>> {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val previewUseCase = CameraMetadata.SCALER_AVAILABLE_STREAM_USE_CASES_PREVIEW.toLong()
                val stillUseCase = CameraMetadata.SCALER_AVAILABLE_STREAM_USE_CASES_STILL_CAPTURE.toLong()
                if (previewUseCase in availableUseCases && stillUseCase in availableUseCases) {
                    add(Triple(previewUseCase, stillUseCase, "PREVIEW + STILL_CAPTURE"))
                }
                if (previewUseCase in availableUseCases) {
                    add(Triple(previewUseCase, null, "PREVIEW"))
                }
            }
            add(Triple(null, null, "DEFAULT"))
        }
        for ((previewUseCase, rawUseCase, label) in candidates) {
            val candidate = configuration(previewUseCase, rawUseCase)
            try {
                if (device.isSessionConfigurationSupported(candidate)) {
                    return SessionPerformancePlan(candidate, label)
                }
            } catch (failure: CameraAccessException) {
                Log.w(LOG_TAG, "Could not probe session plan $label", failure)
            } catch (failure: UnsupportedOperationException) {
                // Vendor HALs without session-query support (e.g. Redmi Note 13 4G /
                // Snapdragon 685 throws "Session configuration query not supported").
                // Probing can never succeed here: stop and use DEFAULT unverified.
                Log.w(LOG_TAG, "Session query unsupported; using DEFAULT without hints", failure)
                break
            } catch (failure: IllegalArgumentException) {
                Log.w(LOG_TAG, "Session plan $label rejected during probe", failure)
            }
        }
        // DEFAULT is required to be our compatibility baseline. Avoid a deprecated session API
        // fallback even when a vendor declines capability probing.
        return SessionPerformancePlan(configuration(null, null), "DEFAULT (unverified)")
    }

    private fun fpsIsSessionKey() =
        characteristics?.availableSessionKeys?.contains(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE) == true

    /** The range that lets the camera's own auto exposure slow the viewfinder down for a longer exposure. */
    private fun flexibleAeRange(): Range<Int>? =
        characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.firstOrNull { it.lower == 15 && it.upper == RAW_ZSL_TARGET_FPS }

    /**
     * Tells a RAW-only session the frame rate its first request will ask for. Where that is a session key, Android
     * otherwise configures the whole camera again at that request; the OnePlus 10T's camera hung after such
     * reconfigurations (2026-12-24). A wrong guess costs only that; [VendorSessionOpener] retries without on refusal.
     */
    private fun attachPreviewFps(device: CameraDevice, config: SessionConfiguration) {
        if (rawStreamCompatMode || pinnedPhysicalRoute || xiaomiRaw50Session || rawStillOnlySession || photoStream != null ||
            maxResolutionPixelMode || lapisSessionSpec != null || XiaomiUltraRaw50.is13Ultra() ||
            !fpsIsSessionKey()) return
        repeatingFpsRange = null
        val cameraAe = !halAeMissing && photoControlsBeforeVideo == null &&
            (captureExposureMode == CaptureExposureMode.AUTO || captureExposureMode == CaptureExposureMode.ZSL)
        val range = (if (cameraAe) flexibleAeRange() else null) ?: rawZslTargetFpsRange ?: return
        try {
            config.setSessionParameters(device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                .apply { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, range) }.build())
            Log.i(LOG_TAG, "Session starts at $range")
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "Session frame rate not attached", failure)
        }
    }

    /**
     * Step 2 vendor SESSION keys, attached before createCaptureSession.
     * No-ops when this lens enables no session keys. Attachment errors are
     * caught here; asynchronous session-configuration failures use normal recovery.
     */
    private fun attachVendorSessionParams(device: CameraDevice, config: SessionConfiguration) {
        lapisSessionSpec?.takeIf { (it.video || it.mode==LapisRootProfile.Mode.CROP_4X) && selectedCameraId=="0" }?.let { spec ->
            val parameters=device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            spec.applyRequest(parameters)
            config.setSessionParameters(parameters.build())
            return
        }
        val routeId = selectedCameraId ?: return
        val profile = try {
            vendorKeys(routeId)
        } catch (_: Exception) {
            return
        }
        vendorSessionRawFps = profile.rawPreviewFps
        val sessionProfile = fullSizeVendorKeys(profile)
        if (sessionProfile.sessionEntries().isEmpty() && profile.rawPreviewFps == 0) {
            lastVendorSessionReport = VendorKeyApplyReport(emptyList(), emptyList())
            vendorSessionFingerprint = VendorKeyApply.fingerprint(emptyList())
            vendorSessionOpmode = profile.operatingMode
            vendorSessionRoute = routeId
            return
        }
        val chars = vendorKeyCharacteristics ?: return
        val (params, report) = VendorKeyApply.buildSessionParameters(device, sessionProfile, chars,
            log = { message -> Log.i(LOG_TAG, message) },
            template = if (vivoGateHeld && rawStillOnlySession) CameraDevice.TEMPLATE_STILL_CAPTURE
                else CameraDevice.TEMPLATE_PREVIEW)
        lastVendorSessionReport = report.copy(detail = "Pending session configuration")
        vendorSessionFingerprint = VendorKeyApply.fingerprint(profile.sessionEntries())
        vendorSessionOpmode = profile.operatingMode
        vendorSessionRoute = routeId
        if (params == null) return
        try {
            config.setSessionParameters(params)
            Log.i(LOG_TAG, "Vendor session parameters attached for $routeId entries=${profile.sessionEntries().joinToString { it.summary() }}")
        } catch (failure: IllegalArgumentException) {
            lastVendorSessionReport = report.rejected("Session parameter attachment rejected")
            Log.w(LOG_TAG, "Vendor session parameters rejected for $routeId", failure)
        }
    }

    private fun sessionCallback(device: CameraDevice, generation: Int) = object : CameraCaptureSession.StateCallback() {
        override fun onConfigured(configured: CameraCaptureSession) {
            synchronized(cameraStateLock) {
                if (!isCurrent(generation) || camera !== device) {
                    configured.close()
                    return
                }
                try {
                    configuringSessionGeneration = null
                    session = configured
                    // Candidate for stream verification: confirmed only when
                    // this session's first RAW frame actually arrives below.
                    pendingVerifiedIdentity = sessionPrimaryRoute?.identity
                    awbVerdictIdentity = sessionPrimaryRoute?.identity
                    awbVerdictFirstMs = 0L
                    awbVerdictSawWorking = false
                    resetHalAeVerdict(sessionPrimaryRoute?.identity?.let { identity ->
                        "$identity|${sessionStreamShape.orEmpty()}|${Build.ID}"
                    })
                    // A fresh session gets fresh RAW-preview retries: starvation
                    // callbacks during the open gap must not consume them.
                    rawPreviewFailures = 0
                    rawPreviewRetryUntilMs = 0L
                    touchFocus.resetForSession()
                    updateRepeatingRequest()
                    // stop() disables the shutter while the Activity is backgrounded. A new
                    // camera session must explicitly restore it when the Activity resumes.
                    refreshCaptureAvailability()
                    scheduleRawPreviewHealthCheck(generation, configured)
                } catch (failure: CameraAccessException) {
                    configured.close()
                    if (session === configured) session = null
                    Log.w(LOG_TAG, "Repeating request failed after configure: ${cameraAccessReason(failure)}")
                    if (isCurrent(generation)) onState("SESSION ERROR")
                    return
                } catch (failure: IllegalStateException) {
                    configured.close()
                    if (session === configured) session = null
                    Log.w(LOG_TAG, "Session raced a closed camera", failure)
                    if (isCurrent(generation)) onState("CAMERA CLOSED")
                    return
                }
            }
            // No RAW frame will arrive to trigger this in a still-only RAW session.
            if (rawStillOnlySession) refreshIspDisplay()
            republishInfo()
            photoStream?.let { Log.i(LOG_TAG, "Full-size photo route ${it.width}x${it.height} separate=${it.separateSession} gate=$vivoGateHeld") }
            Log.i(LOG_TAG, "Session ready (zsl=$rawZslStreaming vf=$rawViewfinderStreaming) plan=$lastSessionPlanLabel camera=$selectedCameraId " +
                "oisModes=${characteristics?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.contentToString()} oisMode=${oisMode.label} " +
                "physical=$activePhysicalCameraId logicalOisModes=${vendorKeyCharacteristics?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.contentToString()} " +
                "physicalOisRoute=$physicalOisRoute oisPhysicalKey=${runCatching { vendorKeyCharacteristics?.availablePhysicalCameraRequestKeys?.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE) }.getOrNull()} " +
                "oisHidden=${hiddenOis.verdict} oisSent=${oisMode.sendMode(nightTripodDetected())} oisResultsActive=$oisActiveInResults oisTrusted=${isOisEnabled()} " +
                "vendorOisKeys=${vendorOisRequestKeyNames(vendorKeyCharacteristics ?: characteristics)}")
            logAfCapabilities()
            sessionResults = 0
            if (rawStillOnlySession && OppoNativeFullRes.enabled(context)) {
                // OPPO engineer-mode full-size session that never streams: the HAL dies ~9 s later and takes the
                // camera service with it. Leave first, remember the mode, reopen this lens normally.
                val lensId = selectedCameraId
                val mode = OppoNativeFullRes.mode(lensId, characteristics)
                cameraHandler.postDelayed({
                    if (isCurrent(generation) && sessionResults == 0 && selectedCameraId == lensId) {
                        Log.w(LOG_TAG, "Full-res session on $lensId (mode $mode) delivered no result in 3 s; " +
                            "marking the mode hung and reopening normally")
                        OppoNativeFullRes.markHung(context, lensId, mode)
                        onState("50 MP RAW UNAVAILABLE ON THIS LENS")
                        restartCameraForConfigurationChange()
                    }
                }, 3000)
            }
            onState(when {
                xiaomiRaw50Session -> "READY • 50 MP RAW"
                photoStream != null -> "READY • ${photoStream?.megapixels} MP RAW"
                vendorRawReaderActive -> "READY • CUSTOM RAW"
                rawZslStreaming -> "READY • ZSL WARMING"
                else -> "READY"
            })
        }
        override fun onConfigureFailed(session: CameraCaptureSession) {
            if (!isCurrent(generation)) return
            handleSessionSetupFailed(generation, "Camera session configuration rejected by HAL")
        }
    }

    /**
     * Session setup recovery: a HAL that rejects the session (sync exception
     * or async onConfigureFailed) advances the fallback ladder and rebuilds
     * using the selected sensor directly when possible, then smaller stream
     * combinations on the original route.
     */
    private fun handleSessionSetupFailed(generation: Int, reason: String) {
        // Sync rejections can surface on the SurfaceTexture (main) thread when
        // createSession runs from the surface callback; the restart below is
        // camera-thread confined.
        if (!isOnCameraThread()) {
            cameraHandler.post { handleSessionSetupFailed(generation, reason) }
            return
        }
        if (!isCurrent(generation)) return
        sessionRefusedGeneration = generation
        // Before any stream is made smaller: the reader's extra usage may be all the HAL refuses.
        if (dropGpuReaderUsage(reason)) {
            restartCameraForConfigurationChange()
            return
        }
        if (advanceSessionLadder("Session setup failed ($reason)")) return
        if (refuseLivePhoto("session: $reason")) {
            ladder.reset()
            restartCameraForConfigurationChange()
            return
        }
        photoStream?.let {
            Log.e(LOG_TAG, "Full-size photo session unavailable: $reason")
            onState("${it.megapixels} MP RAW UNAVAILABLE")
            leaveExperimentalLens(reason)
            return
        }
        vivoUltraStream()?.let {
            Log.e(LOG_TAG, "${it.name} unavailable: $reason")
            onState("${it.name} SENSOR MODE UNAVAILABLE")
            leaveExperimentalLens(reason)
            return
        }
        if (vendorRawReaderActive) {
            Log.e(LOG_TAG, "Vendor RAW reader unavailable: $reason")
            onState(if (xiaomiRaw50Session) "50 MP RAW UNAVAILABLE" else "CUSTOM RAW UNAVAILABLE")
            leaveExperimentalLens(reason)
            return
        }
        if (downgradePackedFormatToAuto("Session setup failed ($reason)")) return
        Log.e(LOG_TAG, reason)
        if (leaveLensWithoutRaw()) return
        onState("SESSION ERROR")
        leaveExperimentalLens(reason)
    }

    /** An experimental lens that shows nothing at all after [ExperimentalLenses.NO_PICTURE_MS], whatever was tried meanwhile, has failed. */
    private fun watchExperimentalLens() {
        val key = activeSettingsKey()
        if (photoControlsBeforeVideo != null || !experimentalLenses.isOpen(selectedCameraId, key)) { experimentWatched = null; return }
        if (experimentWatched == key) return
        experimentWatched = key
        cameraHandler.postDelayed({
            if (experimentWatched != key) return@postDelayed
            experimentWatched = null
            if (running && !destroyed && activeSettingsKey() == key && rawStreamImages == 0 &&
                (latestPreviewResult == null || rawPreviewUnavailable)) leaveExperimentalLens("no picture")
        }, ExperimentalLenses.NO_PICTURE_MS)
    }

    /** A lens with its own photo way is proven by a photo only. */
    private fun experimentalViewfinderRuns() {
        if (photoStream == null && photoControlsBeforeVideo == null) experimentalLensWorks()
    }

    private fun experimentalLensWorks() {
        if (!experimentalLenses.works(selectedCameraId, activeSettingsKey())) return
        Log.i(LOG_TAG, "Experimental lens ${activeSettingsKey()} works on this phone")
        publishControls()
    }

    /** Back from an experimental lens that failed to a normal one, once the capture in flight is over. Camera thread. */
    private fun leaveExperimentalLens(why: String, waited: Int = 0) {
        val id = selectedCameraId ?: return
        val key = activeSettingsKey() ?: return
        if (!experimentalLenses.isOpen(id, key)) return
        cameraHandler.postDelayed({
            if (destroyed || !running || selectedCameraId != id || activeSettingsKey() != key) return@postDelayed
            if (captureInProgress.get()) {
                if (waited < 30) leaveExperimentalLens(why, waited + 1)
                return@postDelayed
            }
            val others = rawCameraIds.filter { it != id }
            val main = LensZoom.mainLens(others.filter { !isFrontCamera(it) }.map { it to opticalMetric(it) })
            val next = ExperimentalLenses.normal(key, (listOf(id) + listOfNotNull(main) + others).filter { it in rawCameraIds }
                .distinct().map { it to experimentalLenses.isOpen(it, it) }) ?: return@postDelayed
            val name = DeviceLensProfiles.ownLens(id, key)?.name ?: key
            Log.w(LOG_TAG, "Experimental lens $name ($key) failed: $why; back to camera $next")
            onExperimentalLensFailed?.invoke(name, next)
            selectLens(next)
        }, 300L)
    }

    /** Lens without listed RAW whose guessed stream may have crashed the camera service; [waitForCameraService] or a fault on the next lens confirms. */
    private var rawCrashSuspect: String? = null
    private var rawCrashSuspectMs = 0L

    /**
     * Asked for the RAW it does not list, the lens answered with a failure and nothing else. The Exynos Note20 Ultra's
     * second front lens kills the camera service that way, again at every retry (2026-12-25): back to a lens that works.
     */
    private fun leaveLensThatCrashes(): Boolean {
        val id = selectedCameraId ?: return false
        val c = sessionPrimaryRoute?.characteristics ?: return false
        if (!SessionRecoveryPolicy.guessedRawFailed(listsRawSize(c), rawStreamImages, rawStreamResults, rawStreamFailures)) return false
        val others = rawCameraIds.filter { it != id }
        val next = LensZoom.mainLens(others.filter { !isFrontCamera(it) }.map { it to opticalMetric(it) })
            ?: others.firstOrNull() ?: return false
        if (rawCrashSuspect == id) dropCrashingLens() else {
            rawCrashSuspect = id
            rawCrashSuspectMs = SystemClock.elapsedRealtime()
        }
        Log.w(LOG_TAG, "Lens $id lists no RAW and failed with it (failures=$rawStreamFailures); back to $next")
        onState("THIS LENS GIVES NO RAW")
        selectedCameraId = next
        ladder.reset()
        restartCameraForConfigurationChange()
        return true
    }

    private fun dropCrashingLens() {
        val id = rawCrashSuspect ?: return
        rawCrashSuspect = null
        if (lensVerdicts.markRawRefused(id)) Log.w(LOG_TAG, "Lens $id crashes the camera when asked for RAW; taken off the lens row")
    }

    /** Refusals per lens since the app started. Camera thread only. */
    private val rawRefusals = mutableMapOf<String, Int>()

    /** A lens that lists no RAW refused the guessed size in every combination: take it off the row and open another. */
    private fun leaveLensWithoutRaw(): Boolean {
        val id = selectedCameraId ?: return false
        val c = sessionPrimaryRoute?.characteristics ?: return false
        if (listsRawSize(c)) return false
        // Right after a camera fault a refusal says nothing about the lens.
        if (lastDeviceFaultMs > 0L && SystemClock.elapsedRealtime() - lastDeviceFaultMs < 15_000L) return false
        val refusals = (rawRefusals[id] ?: 0) + 1
        rawRefusals[id] = refusals
        if (refusals < 2) {   // Once can be a passing fault (Galaxy M35: guessed RAW works).
            ladder.reset()
            val generation = lifecycleGeneration
            Log.w(LOG_TAG, "Lens $id lists no RAW and refused it; one more try")
            onState("RECOVERING PREVIEW")
            cameraHandler.postDelayed({ if (isCurrent(generation) && session == null) restartCameraForConfigurationChange() }, 1_000L)
            return true
        }
        if (!lensVerdicts.markRawRefused(id)) return false
        Log.w(LOG_TAG, "Lens $id lists no RAW and refused it; taken off the lens row")
        onState("THIS LENS GIVES NO RAW")
        selectedCameraId = null
        ladder.reset()
        restartCameraForConfigurationChange()
        return true
    }

    /** Every capture fails with this session's GPU usage: the next smaller usage now, not after the health check. */
    private fun rejectFailingGpuReader() {
        val reason = "RAW captures fail before the first image (failures=$rawStreamFailures)"
        if (!dropGpuReaderUsage(reason)) {
            if (vendorRawReaderActive || vivoUltraStream() != null || !vfGpuReaderTrialArmed) return
            vfGpuReaderTrialArmed = false
            vfGpuTrialConvicted = true
            ladder.comboIndex = 0
            Log.w(LOG_TAG, "$reason; retrying without GPU usage")
            onState("RECOVERING PREVIEW")
        }
        restartCameraForConfigurationChange()
    }

    /**
     * The session's RAW reader asked for more than older versions did, and the HAL refused it or died before
     * the first image: drop that usage. False when there is none to drop. The verdict persists
     * once a reader without it delivers. Camera-thread only.
     */
    private fun dropGpuReaderUsage(reason: String): Boolean {
        if (vendorRawReaderActive || vivoUltraStream() != null) return false
        if (!sessionDataReader || !dataReaderArmed) return false
        dataReaderArmed = false
        dataReaderConvicted = true
        ladder.comboIndex = 0
        Log.w(LOG_TAG, "$reason; retrying without the data-buffer reader")
        onState("RECOVERING PREVIEW")
        return true
    }

    /**
     * Packed-format fallback rung below the combo ladder: when every packed
     * combo is exhausted, clear the opt-in back to auto and rebuild once as
     * `RAW_SENSOR`. Cannot loop: the rebuild runs unpacked, which never
     * re-enters this rung. Camera-thread only.
     */
    /** Lens ids switched by [autoPackedForBlackMismatch] this process: one try each,
     * so a packed refusal (which clears back to auto) cannot ping-pong. */
    private val blackMismatchSwitched = mutableSetOf<String>()
    /** Lenses whose Auto-RAW10 default (OPPO family) was refused: RAW_SENSOR this process. */
    private val oplusPackedRefused = mutableSetOf<String>()

    /**
     * RAW_SENSOR dark floors came back impossible (R/B below black, G above:
     * OnePlus/OPPO tele green cast). The same sensor's packed RAW10 stream is
     * clean on these HALs, so store RAW10 for this lens (only while it is on
     * auto) and rebuild once. Camera-thread only.
     */
    private fun autoPackedForBlackMismatch() {
        check(isOnCameraThread())
        val id = selectedCameraId ?: return
        val key = settingsKey(id) ?: id
        if (!running || camera == null || vendorRawReaderActive || vivoUltraStream() != null) return
        if (lastSessionRawFormat != android.graphics.ImageFormat.RAW_SENSOR) return
        if (rawFormatPreferenceStore.get(key) != null || !blackMismatchSwitched.add(key)) return
        val map = runCatching {
            cameraManager.getCameraCharacteristics(id)
                .get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        }.getOrNull() ?: return
        val packed = listOf(PackedRawFormat.RAW10, PackedRawFormat.RAW12, PackedRawFormat.RAW14).firstOrNull {
            runCatching { map.getOutputSizes(it.toImageFormat())?.isNotEmpty() == true }.getOrDefault(false)
        } ?: return
        rawFormatPreferenceStore.set(key, packed.name)
        ladder.comboIndex = 0
        Log.w(LOG_TAG, "RAW_SENSOR black mismatch on $id; switching lens to ${packed.name}")
        onState("RAW FORMAT ${packed.name}")
        restartCameraForConfigurationChange()
    }

    private fun downgradePackedFormatToAuto(reason: String): Boolean {
        check(isOnCameraThread())
        if (vivoUltraStream() != null) return false
        if (!clearPackedFormatPreference(reason)) return false
        onState("RECOVERING PREVIEW")
        restartCameraForConfigurationChange()
        return true
    }

    private fun clearPackedFormatPreference(reason: String): Boolean {
        val id = selectedCameraId ?: return false
        if (lastSessionRawFormat == android.graphics.ImageFormat.RAW_SENSOR) return false
        rawFormatPreferenceStore.set(settingsKey(id) ?: id, null)
        oplusPackedRefused.add(settingsKey(id) ?: id)
        lastSessionRawFormat = android.graphics.ImageFormat.RAW_SENSOR
        ladder.comboIndex = 0
        Log.w(LOG_TAG, "$reason; packed format refused, retrying $id as RAW_SENSOR")
        return true
    }

    /**
     * Session fallback ladder: first the direct route to the selected sensor,
     * then smaller stream combinations on the primary route. Shared by
     * explicit HAL rejections ([handleSessionSetupFailed]) and silent ones:
     * a compat session that configures fine but delivers zero RAW buffers
     * (vivo X300 Ultra) is the same unsatisfiable combo without the error
     * callback. Returns true when a restart was issued. Camera-thread only.
     */
    private fun advanceSessionLadder(reason: String): Boolean {
        check(isOnCameraThread())
        val id = selectedCameraId
        if (switchToAltRoute { alt -> "$reason; retrying $id via direct physical ${alt.openCameraId}" }) {
            return true
        }
        val primary = sessionPrimaryRoute
        val comboCount = primary?.let { sessionComboCount(it.characteristics) } ?: 0
        if (ladder.canDegrade(primary?.openCameraId, comboCount)) {
            val next = ladder.degrade()
            Log.w(LOG_TAG, "$reason; retrying $id with combo $next/${comboCount - 1}")
            onState("RECOVERING PREVIEW")
            restartCameraForConfigurationChange()
            return true
        }
        return false
    }

    /**
     * Open-failure recovery: degrading combos cannot fix a device that fails
     * to open, but the selected physical sensor may still open directly.
     * Returns true when a restart was issued. Runs on
     * the camera handler (the openCamera callback thread).
     */
    private fun advancePastFailedOpen(failedOpenId: String): Boolean {
        ladder.recordFailedOpen(failedOpenId)
        return switchToAltRoute { alt ->
            "Camera open failed on $failedOpenId; retrying via direct physical ${alt.openCameraId}"
        }
    }

    /**
     * First ladder rung for pinned sensors: restart once on the
     * direct-physical route unless it is already active or has failed.
     * Returns true when a restart was issued.
     */
    private fun switchToAltRoute(logMessage: (CameraRoute) -> String): Boolean {
        val alt = sessionAltRoute
        if (alt == null || !ladder.altRouteAvailable(alt.openCameraId)) return false
        ladder.switchToAltRoute()
        Log.w(LOG_TAG, logMessage(alt))
        onState("RECOVERING PREVIEW")
        restartCameraForConfigurationChange()
        return true
    }

    /** Combo count for the given route, rebuilt cheaply to bound the ladder. */
    private fun sessionComboCount(characteristics: CameraCharacteristics): Int {
        val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: return 1
        val xiaomiRaw50Size = xiaomiRaw50Size(characteristics, map)
        val livePhoto = livePhoto()
        val vendorReaderSize = xiaomiRaw50Size ?: livePhoto?.let { Size(it.width, it.height) } ?: customRawReaderSize()
        val rawSizes = vendorReaderSize?.let(::listOf)
            ?: lapisSessionSpec?.takeIf { selectedCameraId=="0" }?.let { listOf(Size(it.width,it.height)) }
            ?: vivoUltraStream()?.let { listOf(vivoUltraSize(it)) }
            ?: rawOutputSizes(characteristics, map, effectiveRawFormat(selectedCameraId, map))
        val previewSizes = map.getOutputSizes(android.view.SurfaceHolder::class.java)?.toList().orEmpty()
        return sessionStreamCombos(rawSizes, previewSizes, livePhoto != null || rawStillOnly(vendorReaderSize)).size.coerceAtLeast(1)
    }

    private fun sessionStreamCombos(
        rawSizes: List<Size>,
        previewSizes: List<Size>,
        rawStillOnly: Boolean
    ): List<SessionStreamCombo> {
        val mapRawSizes = rawSizes.map { SessionStreamSize(it.width, it.height) }
        val combos = SessionStreamSelection.orderCombosForPreferredSize(
            SessionStreamSelection.selectSessionStreamCombos(
                mapRawSizes,
                previewSizes.map { SessionStreamSize(it.width, it.height) },
                if (rawStillOnly) SessionStreamSelection.MIN_ACQUIRED_RAW_IMAGES else fullReaderMaxImages(),
                SessionStreamSelection.MIN_ACQUIRED_RAW_IMAGES
            ),
            preferredRawSize(selectedCameraId, mapRawSizes)
        )
        // Still-only RAW needs the ISP preview as its repeating target.
        if (rawStillOnly) return combos.filter { it.preview != null }
        // rawr's photo routes run the binned RAW viewfinder, without an ISP preview stream.
        if (photoLens() != null) return combos.filter { it.preview == null }
        return sessionStreamMode.selectCombos(combos)
    }

    /**
     * Full-combo reader depth: the whole ZSL ring plus pairing headroom,
     * transition slack, and rearm overlap (see createSession), clamped to
     * the HAL queue hard cap so deep rings degrade to a smaller effective
     * ring instead of a rejected session or a dead process.
     */
    private fun fullReaderMaxImages(): Int = minOf(readerCap, SessionStreamSelection.readerMaxImagesFor(
        zslRingFrames(), needsBurstReaderBudget()))

    /** Most RAW buffers this phone's camera survives ([SessionRecoveryPolicy.smallerReader]); saved once it streams. */
    private var readerCap = context.getSharedPreferences(VF_GPU_READER_PREFS, Context.MODE_PRIVATE)
        .getInt(READER_CAP_KEY, Int.MAX_VALUE)
    private var readerCapTrial = false

    private fun tryFewerBuffers(reason: String): Boolean {
        if (session == null || vendorRawReaderActive || vivoUltraStream() != null || photoStream != null) return false
        // A lens with settings of its own may fail because of them; the limit would count for every lens.
        if (vendorKeys(selectedCameraId).entries.isNotEmpty()) return false
        val fewer = SessionRecoveryPolicy.smallerReader(rawReaderMaxImages, rawStreamImages) ?: return false
        Log.w(LOG_TAG, "$reason after $rawStreamImages images with $rawReaderMaxImages RAW buffers; trying $fewer")
        readerCap = fewer
        readerCapTrial = true
        ladder.comboIndex = 0
        return true
    }

    private fun needsBurstReaderBudget(): Boolean = rawZslRequested ||
        (photoControlsBeforeVideo == null && (hdrPlusSettings.enabled || mfsrSettings.enabled))

    /**
     * Bounded reopen after an open rejection that smells transient: an ID
     * that opened moments ago reporting unknown-device means the camera
     * service hiccuped (in the field log every lens failed within 2 ms),
     * not that each lens went bad. Mirrors [retryOpenForTransientRoute]'s
     * generation guard with a longer budget (~30 s) so a briefly wedged
     * service recovers without user intervention.
     */
    /**
     * Judges once per session whether the HAL runs AWB on this route: after
     * [AWB_VERDICT_SETTLE_MS] of AUTO-AWB results, a route that never once
     * reported a usable neutral or non-unity gains for the selected sensor is
     * persisted as no-HAL-AWB, so the lens picker recommends a sibling route
     * with real camera colour (direct-opened Xiaomi aux lenses, 2026-10-29).
     */
    /**
     * Starts this session's AE verdict. A route+shape already proven to have no HAL AE
     * hands exposure to the RAW loop from the first frame instead of re-learning it.
     */
    private fun resetHalAeVerdict(sessionKey: String?) {
        // DCG/DSG keep AE ON under RawLens' own fixed pair: a constant exposure is no proof of a dead HAL AE.
        val key = sessionKey?.takeUnless { lapisSessionSpec?.dcg == true }
        val wasMissing = halAeMissing
        aeVerdictKey = key
        aeVerdictFirstMs = 0L
        aeVerdictFrames = 0
        aeVerdictSawWorking = false
        aeVerdictFirstPair = null
        val known = key != null && key in lensVerdicts.noHalAeKeys()
        halAeMissing = known
        aeVerdictPending = key != null && !known
        stuckExposure.start(aeVerdictPending && photoControlsBeforeVideo == null)
        if (known) Log.i(LOG_TAG, "Route $selectedCameraId: known no-HAL-AE ($key); RAW-metered AE from the first frame")
        if (wasMissing && !known) program.resetLoop()
    }

    /**
     * Judges once per route+shape whether the HAL runs AE: a working HAL AE moves
     * ISO/shutter or reports CONVERGED within a few frames, so [AE_VERDICT_FRAMES]
     * AE-ON results (and at least [AE_VERDICT_MIN_MS]) with neither mean no HAL AE.
     * Then the RAW-metered PROGRAM loop drives the sensor ([autoRawAeActive]) and the
     * verdict is persisted. Field log 2026-11-26 (Xiaomi 24030PN60G, 5x camera 5
     * RAW-only session): 10 ms / ISO 95 forever, AE SEARCHING, 62 % of green clipped
     * on snow while EV compensation did nothing.
     */
    private fun noteHalAeVerdict(result: TotalCaptureResult) {
        if (!aeVerdictPending) return
        val physical = pinnedSensorResult(result)
        fun <T> sensor(key: CaptureResult.Key<T>): T? = physical?.get(key) ?: result.get(key)
        val aeMode = sensor(CaptureResult.CONTROL_AE_MODE) ?: return
        if (aeMode == CaptureResult.CONTROL_AE_MODE_OFF) return
        val iso = sensor(CaptureResult.SENSOR_SENSITIVITY) ?: return
        val time = sensor(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return
        val now = SystemClock.elapsedRealtime()
        val first = aeVerdictFirstPair
        if (first == null) {
            aeVerdictFirstPair = SensorExposure(iso, time)
            aeVerdictFirstMs = now
            return
        }
        aeVerdictFrames++
        val state = sensor(CaptureResult.CONTROL_AE_STATE)
        if (state == CaptureResult.CONTROL_AE_STATE_CONVERGED || state == CaptureResult.CONTROL_AE_STATE_LOCKED ||
            state == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED || state == CaptureResult.CONTROL_AE_STATE_PRECAPTURE ||
            iso != first.iso || time != first.exposureNanos
        ) aeVerdictSawWorking = true
        if (aeVerdictSawWorking) {
            aeVerdictPending = false
            aeVerdictKey?.let { lensVerdicts.markHalAe(it, working = true) }
            return
        }
        if (aeVerdictFrames < AE_VERDICT_FRAMES || now - aeVerdictFirstMs < AE_VERDICT_MIN_MS) return
        aeVerdictPending = false
        rawAeTakesOver(iso, time, "HAL ran no AE for $aeVerdictFrames frames/${now - aeVerdictFirstMs}ms, aeState=$state")
    }

    private fun rawAeTakesOver(iso: Int, time: Long, why: String) {
        if (!manualSensorUsable()) return
        halAeMissing = true
        stuckExposure.start(false)
        aeVerdictKey?.let { lensVerdicts.markHalAe(it, working = false) }
        Log.w(LOG_TAG, "Route $selectedCameraId: $why (ISO $iso EXP ${formatExposure(time)} fixed); RAW-metered AE takes over")
        if (autoRawAeActive()) {
            updateDynamicExposureFromMetering(iso, time)
            updateRepeatingRequest(preserveRawZslBuffer = true)
        }
    }

    /** A HAL that calls its exposure ready passes [noteHalAeVerdict]; [StuckExposure] goes on watching it. */
    private fun noteStuckExposure(request: CaptureRequest, result: TotalCaptureResult) {
        if (halAeMissing) return
        val physical = pinnedSensorResult(result)
        fun <T> sensor(key: CaptureResult.Key<T>): T? = physical?.get(key) ?: result.get(key)
        // A hold, a dialled-in correction, a flash or a photo keeps or bends the exposure on purpose.
        if (request.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF || request.get(CaptureRequest.CONTROL_AE_LOCK) == true ||
            exposureHoldRequested || exposureCompensation != 0 || flashPrecapture != null || captureInProgress.get()) return stuckExposure.again()
        stuckExposure.onResult(sensor(CaptureResult.SENSOR_SENSITIVITY) ?: return, sensor(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return,
            SystemClock.elapsedRealtime(), searching = sensor(CaptureResult.CONTROL_AE_STATE) == CaptureResult.CONTROL_AE_STATE_SEARCHING)
    }

    private fun onStuckExposureLook(sample: EttrRawSample, result: CaptureResult) {
        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return
        val time = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return
        val clipped = sample.frameBins?.let(HighlightFrames::clipped) ?: HighlightFrames.clipped(sample.saturated, sample.totals)
        val lowest = LapisRootSession.isoRange(characteristics)?.lower ?: return
        if (stuckExposure.onLook(clipped, RawProgramMeter.meanBrightness(sample), iso, time, lowest))
            rawAeTakesOver(iso, time, "HAL AE stands still on a wrong exposure, %.0f %% of the picture is white".format(clipped * 100))
    }

    /** AUTO/PROGRAM on a route with no HAL AE: the RAW PROGRAM loop owns exposure. */
    private fun autoRawAeActive(): Boolean = halAeMissing &&
        (captureExposureMode == CaptureExposureMode.AUTO || captureExposureMode == CaptureExposureMode.PROGRAM ||
            captureExposureMode == CaptureExposureMode.NIGHT)

    /** PROGRAM custom by user choice, or forced by [autoRawAeActive]. */
    private fun programAeEngaged(): Boolean =
        when (captureExposureMode) {
            CaptureExposureMode.SHUTTER_PRIORITY -> shutterPriorityRange() != null
            CaptureExposureMode.PROGRAM, CaptureExposureMode.NIGHT -> dynamicExposureSettings.enabled || autoRawAeActive()
            else -> autoRawAeActive()
        }

    private fun noteHalAwbVerdict(result: TotalCaptureResult) {
        val identity = awbVerdictIdentity ?: return
        val physical = physicalCaptureResult(result, activePhysicalCameraId)
        val awbMode = physical?.get(CaptureResult.CONTROL_AWB_MODE) ?: result.get(CaptureResult.CONTROL_AWB_MODE)
        if (awbMode != CaptureResult.CONTROL_AWB_MODE_AUTO) return
        val now = SystemClock.elapsedRealtime()
        if (awbVerdictFirstMs == 0L) awbVerdictFirstMs = now
        if (!awbVerdictSawWorking) {
            val neutral = (physical?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
                ?: result.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT))
                ?.let { values -> DoubleArray(values.size) { values[it].toDouble() } }
            val gains = (physical?.get(CaptureResult.COLOR_CORRECTION_GAINS)
                ?: result.get(CaptureResult.COLOR_CORRECTION_GAINS))
                ?.let { floatArrayOf(it.red, it.greenEven, it.greenOdd, it.blue) }
            awbVerdictSawWorking = !RawWhiteBalanceFallback.halAwbMissing(neutral, gains)
        }
        if (now - awbVerdictFirstMs < AWB_VERDICT_SETTLE_MS) return
        awbVerdictIdentity = null
        if (!awbVerdictSawWorking) {
            Log.w(LOG_TAG, "Route $identity: HAL ran no AWB for ${now - awbVerdictFirstMs}ms; " +
                "colour estimated from RAW, picker will prefer another route to this lens")
        }
        try {
            lensVerdicts.markHalAwb(identity, awbVerdictSawWorking)
        } catch (_: Exception) {
            // Best effort: verdicts never break streaming.
        }
    }

    private fun scheduleOpenRejectionRetry(): Boolean {
        val attempt = ladder.takeRejectionRetry(OPEN_REJECTION_RETRY_MAX) ?: return false
        Log.w(LOG_TAG, "Open rejected; retry $attempt/$OPEN_REJECTION_RETRY_MAX")
        onState("OPENING RAW")
        val retryGeneration = lifecycleGeneration
        cameraHandler.postDelayed({
            if (isCurrent(retryGeneration) && camera == null && !opening) open()
        }, OPEN_REJECTION_RETRY_DELAY_MS)
        return true
    }

    /**
     * The phone's camera service crashed: the camera list is empty until it is back, some 3 s later (Xiaomi 14,
     * OnePlus 10T, 2026-12-24). Opens again once the list is there and has stopped growing. False: cameras are listed.
     */
    private fun waitForCameraService(): Boolean {
        fun listed() = runCatching { cameraManager.cameraIdList.size }.getOrDefault(0)
        if (listed() > 0) return false
        Log.w(LOG_TAG, "The phone lists no camera at all; waiting for its camera service")
        dropCrashingLens()
        onState("WAITING FOR THE CAMERA SERVICE")
        val waitGeneration = lifecycleGeneration
        fun look(before: Int, left: Int) {
            cameraHandler.postDelayed({
                if (!isCurrent(waitGeneration) || camera != null || opening) return@postDelayed
                val now = listed()
                if (now > 0 && now == before) {
                    Log.i(LOG_TAG, "Camera service is back with $now cameras; opening")
                    cameraRouteCache.clear()
                    open()
                } else if (left > 0) look(now, left - 1)
                else onState("NO RAW CAMERA")
            }, CAMERA_SERVICE_LOOK_MS)
        }
        look(0, CAMERA_SERVICE_LOOKS)
        return true
    }

    /**
     * Bounded reopen for transient route resolution: Xiaomi answers early
     * characteristics queries with bogus values (rear lenses reporting as
     * front), so an unresolvable route right after launch is retried a few
     * times instead of wedging on a black screen until the user taps a lens.
     * Returns true when a retry was scheduled. Generation-guarded, so stop()
     * or a lens change cancels the pending attempt.
     */
    private fun retryOpenForTransientRoute(reason: String): Boolean {
        val attempt = ladder.takeRouteRetry(OPEN_RETRY_MAX) ?: return false
        Log.w(LOG_TAG, "$reason; retry $attempt/$OPEN_RETRY_MAX")
        onState("OPENING RAW")
        val retryGeneration = lifecycleGeneration
        cameraHandler.postDelayed({
            if (isCurrent(retryGeneration) && camera == null && !opening) open()
        }, OPEN_RETRY_DELAY_MS)
        return true
    }

    /** Persisted GPU-usage verdict (false until a trial starves this device). */
    private fun vfGpuReaderStarvedPersisted(): Boolean = try {
        context.getSharedPreferences(VF_GPU_READER_PREFS, Context.MODE_PRIVATE)
            .getBoolean(VF_GPU_READER_STARVED_KEY, false)
    } catch (_: Exception) {
        false
    }

    /** Whether the ISP probe already rendered a verdict for this camera. */
    private fun ispPreviewVerdictKnown(cameraId: String?): Boolean = try {
        cameraId != null && context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
            .contains(ISP_PREVIEW_REQUEST_KEY_PREFIX + cameraId)
    } catch (_: Exception) {
        // Best effort: without storage every cold start simply re-probes.
        true
    }

    /** Persisted ISP verdict for this camera (false = raw-only sustains rate, or no verdict yet). */
    private fun ispPreviewRequestNeeded(cameraId: String?): Boolean = try {
        cameraId != null && context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
            .getBoolean(ISP_PREVIEW_REQUEST_KEY_PREFIX + cameraId, false)
    } catch (_: Exception) {
        false
    }

    /** Persist the ISP frame-rate probe verdict (per camera, never backed up). */
    private fun persistIspPreviewVerdict(cameraId: String?, needed: Boolean) {
        if (cameraId == null) return
        try {
            context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
                .edit().putBoolean(ISP_PREVIEW_REQUEST_KEY_PREFIX + cameraId, needed).apply()
        } catch (_: Exception) {
            // Best effort: without persistence the probe simply re-arms next launch.
        }
    }

    /** Persisted 3A remedy state: 0 unknown, 1..[THREE_A_MAX_TRIALS] trial pending, confirmed, refused. */
    private fun threeAPreviewState(cameraId: String?): Int = try {
        if (cameraId == null) THREE_A_REFUSED
        else context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
            .getInt(THREE_A_PREVIEW_KEY_PREFIX + cameraId, 0)
    } catch (_: Exception) {
        // Best effort: without storage the probe never arms.
        THREE_A_REFUSED
    }

    private fun persistThreeAPreviewState(cameraId: String?, state: Int) {
        if (cameraId == null) return
        try {
            context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
                .edit().putInt(THREE_A_PREVIEW_KEY_PREFIX + cameraId, state).apply()
        } catch (_: Exception) {
            // Best effort: the probe simply re-runs next launch.
        }
    }

    /**
     * Plan-time 3A verdict: true jumps to the first preview combo. A pending
     * trial counts only for the rebuild that requested it; a pending mark
     * left by an earlier process means that trial never streamed (HAL or
     * process died inside it), so it is re-probed once and then refused for
     * good rather than crash-looping a HAL that cannot run RAW+preview.
     */
    private fun threeAPreviewWanted(cameraId: String?): Boolean {
        val state = threeAPreviewState(cameraId)
        if (state == THREE_A_CONFIRMED) return true
        if (state != THREE_A_REFUSED && frontAfNeedsPreview(cameraId)) return true
        if (state > THREE_A_NOTED) {
            // On disk as a running trial first: should it take the app down, the next start stays raw-only.
            persistThreeAPreviewState(cameraId, state - THREE_A_NOTED)
            threeATrialCameraId = cameraId
            threeATrialPlans = 0
            Log.i(LOG_TAG, "Route $cameraId: focus was dead raw-only last time; trying a preview stream")
            return true
        }
        if (state !in 1..THREE_A_MAX_TRIALS) return false
        // One start may plan its session more than once, for example to wait for the preview surface.
        if (threeATrialCameraId == cameraId && ++threeATrialPlans <= 3) return true
        threeATrialCameraId = null
        if (state >= THREE_A_MAX_TRIALS) {
            persistThreeAPreviewState(cameraId, THREE_A_REFUSED)
            Log.w(LOG_TAG, "3A preview remedy never streamed on $cameraId; raw-only verdict persisted")
        }
        return false
    }

    /**
     * Front lens with real AF whose raw-only shape is already a known no-HAL-AE
     * route: the HAL 3A has no statistics without a processed stream, so AF
     * reports states but never moves the lens (ASUS AI2202 camera 1, focus
     * pinned at 0.43 D, 2026-12-06). Open it with the preview stream from the
     * first session (no restart). Refusal persists THREE_A_REFUSED as usual.
     */
    private fun frontAfNeedsPreview(cameraId: String?): Boolean {
        if (cameraId == null) return false
        val c = runCatching { cameraManager.getCameraCharacteristics(cameraId) }.getOrNull() ?: return false
        if (c.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_FRONT) return false
        if ((c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) <= 0f) return false
        val rawOnlyNoAe = lensVerdicts.noHalAeKeys().any { it.startsWith("$cameraId|") && "preview=none" in it }
        if (rawOnlyNoAe) Log.i(LOG_TAG, "Route $cameraId: front AF needs HAL 3A stats; opening with preview stream")
        return rawOnlyNoAe
    }

    /** Probe AF independently: working AE/AWB does not prove the lens is focusing. */
    private fun noteThreeAProbe(request: CaptureRequest, result: TotalCaptureResult) {
        if (!threeAProbeArmed || selectedFocusDistanceDiopters != null || touchFocus.active) return
        // A silent HAL can omit both AF mode and state while the request still asks for AF-C.
        if (!PhotoAutoFocus.isContinuousProbeFrame(
                request.get(CaptureRequest.CONTROL_AF_MODE),
                result.get(CaptureResult.CONTROL_AF_MODE)
            )) return
        val now = SystemClock.elapsedRealtime()
        if (threeAProbeFirstMs == 0L) threeAProbeFirstMs = now
        threeAProbeAfFrames++
        // PASSIVE_UNFOCUSED alone is not life: MT6989 rothko raw-only reports it
        // from frame 0 with the lens parked (LENS_STATE stationary, distance fixed).
        val afState = result.get(CaptureResult.CONTROL_AF_STATE) ?: CaptureResult.CONTROL_AF_STATE_INACTIVE
        val focus = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
        if (threeAProbeAfFrames == 1) threeAProbeFocus = focus
        val lensMoved = result.get(CaptureResult.LENS_STATE) == CaptureResult.LENS_STATE_MOVING ||
            (focus != null && threeAProbeFocus != null && kotlin.math.abs(focus - threeAProbeFocus!!) > 0.02f)
        val afAlive = lensMoved || (afState != CaptureResult.CONTROL_AF_STATE_INACTIVE &&
            afState != CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED)
        if (afAlive) {
            threeAProbeArmed = false
            return
        }
        if (now - threeAProbeFirstMs < THREE_A_PROBE_SETTLE_MS || captureInProgress.get()) return
        // Slow RAW streams need more than the settling window to collect enough evidence.
        if (!SessionStreamSelection.previewRequestNeededFor3a(threeAProbeAfFrames, afAlive = false)) return
        threeAProbeArmed = false
        val cameraId = selectedCameraId ?: return
        // The route is not at fault: do not let the AWB verdict demote it.
        awbVerdictIdentity = null
        // Only noted: a restart now would interrupt the user on the first switch to every lens.
        persistThreeAPreviewState(cameraId, THREE_A_NOTED + threeAPreviewState(cameraId) + 1)
        Log.w(LOG_TAG, "Route $cameraId: HAL reported no continuous AF activity for ${now - threeAProbeFirstMs}ms raw-only " +
            "(afFrames=$threeAProbeAfFrames); preview stream from its next start")
    }

    /**
     * ISP frame-rate probe verdict, evaluated on the camera thread from
     * sensor timestamps over the probe window. A mid-window still capture
     * would depress the rate transiently, so it aborts the probe instead
     * of rendering a verdict (re-arms next session — the verdict stays
     * unknown). A stall persists the verdict and — when the ladder offers
     * any preview step — rebuilds: the plan-time check above reads the
     * just-persisted verdict and jumps to the first preview combo, so this
     * is always ladder progress, never a loop.
     */
    private fun evaluateIspFpsProbe(endNs: Long) {
        val cameraId = fpsProbeCameraId
        if (cameraId == null || cameraId != selectedCameraId) return
        if (captureInProgress.get() || captureSequence.get() != fpsProbeShot) {
            Log.i(LOG_TAG, "ISP probe aborted (capture inside window); re-arms next session")
            return
        }
        val fps = SessionStreamSelection.rawFpsForProbeWindow(ISP_PROBE_FRAMES - 1, endNs - fpsProbeFirstNs)
        // Low light: AE stretches exposure inside the fps range (Moto front, 60 ms -> 16.6 fps), which
        // is not an ISP stall. Rebuilding with a preview target then left the front camera without RAW
        // frames (stuck VF). When the rate matches what exposure / frame duration allow, give no verdict.
        val limitNs = fpsProbeSlowestNs
        if (SessionStreamSelection.exposureLimitedFps(fps, limitNs) &&
            SessionStreamSelection.previewRequestNeededForFps(fps)) {
            Log.i(LOG_TAG, "ISP frame-rate probe: %.1f fps is exposure-limited (frame %.1f ms); no verdict"
                .format(fps, limitNs / 1e6))
            return
        }
        val needed = SessionStreamSelection.previewRequestNeededForFps(fps)
        persistIspPreviewVerdict(cameraId, needed)
        Log.i(
            LOG_TAG,
            "ISP frame-rate probe: %.1f fps raw-only (%s)".format(
                fps,
                if (needed) "stalled, adding preview target" else "full rate, staying raw-only"
            )
        )
        if (!needed || !sessionOffersPreview) return
        // Called inside onRawImageAvailable before the current Image is
        // adopted/consumed. Closing its reader here invalidates that image
        // mid-callback (field log: "Image is already closed", then a false
        // maxImages/forward-capture error). Rebuild after the drain returns.
        val generation = lifecycleGeneration
        val shot = captureSequence.get()
        cameraHandler.post {
            if (isCurrent(generation) && selectedCameraId == cameraId &&
                captureSequence.get() == shot && !captureInProgress.get()
            ) {
                if (touchFocus.active) {   // The verdict is saved: the next session has the preview. Keep the user's focus.
                    Log.i(LOG_TAG, "ISP frame-rate probe: focus is held, no restart")
                    return@post
                }
                onState("RECOVERING PREVIEW")
                restartCameraForConfigurationChange()
            }
        }
    }

    /**
     * Allocator pre-flight for the GPU-reader trial: asks gralloc whether
     * the trial usage can back this RAW size at all. False goes straight
     * CPU-only without spending a stillborn session + rebuild to learn it.
     * Any framework failure refuses (safe direction: CPU-only reader).
     */
    private fun vfGpuReaderPreflightOk(width: Int, height: Int): Boolean = try {
        HardwareBuffer.isSupported(width, height, HAL_PIXEL_FORMAT_RAW16, 1, SessionRecoveryPolicy.gpuReaderProbeUsage())
    } catch (_: Exception) {
        false
    }

    /** As above for [SessionRecoveryPolicy.DATA_READER_USAGE], in the session's own RAW format. */
    private fun dataReaderPreflightOk(width: Int, height: Int, format: Int): Boolean {
        val usage = SessionRecoveryPolicy.dataReaderProbeUsage()
        return try {
            HardwareBuffer.isSupported(width, height, format, 1, usage)
        } catch (_: Exception) {
            // Some releases take no packed RAW format here: RAW16 answers for the usage.
            runCatching { HardwareBuffer.isSupported(width, height, HAL_PIXEL_FORMAT_RAW16, 1, usage) }.getOrDefault(false)
        }
    }

    private fun dataReaderStarvedPersisted(): Boolean = readerVerdict(DATA_READER_STARVED_KEY)

    private fun readerVerdict(key: String): Boolean = runCatching {
        context.getSharedPreferences(VF_GPU_READER_PREFS, Context.MODE_PRIVATE).getBoolean(key, false)
    }.getOrDefault(false)

    /** Persisted R1 verdict: true once a pipelined burst failed on this device. */
    private fun pipelinedBurstsRefusedPersisted(): Boolean = try {
        context.getSharedPreferences(STILL_BURST_PREFS, Context.MODE_PRIVATE)
            .getBoolean(STILL_BURST_PIPELINED_REFUSED_KEY, false)
    } catch (_: Exception) {
        false
    }

    /** A pipelined burst failed here: serialized chain from now on, persisted. */
    private fun refusePipelinedBursts(reason: String) {
        if (!stillBurstPipelined) return
        stillBurstPipelined = false
        Log.w(LOG_TAG, "Pipelined still burst failed ($reason); serialized chain persisted for this device")
        try {
            context.getSharedPreferences(STILL_BURST_PREFS, Context.MODE_PRIVATE)
                .edit().putBoolean(STILL_BURST_PIPELINED_REFUSED_KEY, true).apply()
        } catch (_: Exception) {
            // Best effort: without persistence the next launch tries pipelining again.
        }
    }

    /** Persist the GPU-usage starvation verdict (device-local, never backed up). */
    private fun persistVfGpuReaderVerdict() {
        try {
            context.getSharedPreferences(VF_GPU_READER_PREFS, Context.MODE_PRIVATE)
                .edit().putBoolean(VF_GPU_READER_STARVED_KEY, true).apply()
        } catch (_: Exception) {
            // Best effort: without persistence the trial simply re-arms next launch.
        }
    }

    /**
     * Stillborn session whose preview exists only for "Always ISP viewfinder":
     * retry this lens with a CPU-only reader, then drop the forced preview for
     * this lens (RAW viewfinder). Both outcomes persist per lens, so the next
     * lens switch opens straight into a streaming session. Runs before the
     * global GPU-reader / compat / ladder escalation, which would otherwise
     * convict the GPU reader on every lens for one lens' combo refusal.
     */
    private fun recoverForcedIspPreview(): Boolean {
        if (!ispForcedPreviewSession || rawStreamImages != 0 || vendorRawReaderActive || vivoUltraStream() != null) return false
        val id = selectedCameraId ?: return false
        // The plan re-derives the forced preview combo (and this flag) from index 0.
        ladder.comboIndex = 0
        if (sessionGpuReader && ispForcedCpuTrialCameraId != id) {
            ispForcedCpuTrialCameraId = id
            Log.w(LOG_TAG, "Forced ISP preview stillborn on camera $id (results=$rawStreamResults failures=$rawStreamFailures " +
                "plan=$lastSessionPlanLabel); retrying with CPU-only reader")
        } else {
            ispForcedCpuTrialCameraId = null
            persistIspForcedPreviewState(id, ISP_FORCED_STILLBORN)
            Log.w(LOG_TAG, "Forced ISP preview stillborn on camera $id (results=$rawStreamResults failures=$rawStreamFailures " +
                "plan=$lastSessionPlanLabel); RAW viewfinder on this lens, persisted")
        }
        onState("RECOVERING PREVIEW")
        restartCameraForConfigurationChange()
        return true
    }

    /** Persisted forced-ISP-preview verdict for this lens: 0 unknown/OK, CPU reader, or stillborn. */
    private fun ispForcedPreviewState(cameraId: String?): Int = try {
        if (cameraId == null) 0
        else context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
            .getInt(ISP_FORCED_PREVIEW_KEY_PREFIX + cameraId, 0)
    } catch (_: Exception) {
        0
    }

    private fun persistIspForcedPreviewState(cameraId: String?, state: Int) {
        if (cameraId == null) return
        try {
            context.getSharedPreferences(ISP_PREVIEW_REQUEST_PREFS, Context.MODE_PRIVATE)
                .edit().putInt(ISP_FORCED_PREVIEW_KEY_PREFIX + cameraId, state).apply()
        } catch (_: Exception) {
            // Best effort: the recovery simply re-runs next launch.
        }
    }

    private fun rawPreviewStaleAfterMs(): Long =
        LongPreviewExposure.staleAfterMs(selectedExposureNanos ?: lastExposureNanos, pendingPreviewNanos)

    private fun hasRecentRawPreviewImage(): Boolean =
        lastRawImageReceivedMs > 0L &&
            SystemClock.elapsedRealtime() - lastRawImageReceivedMs < rawPreviewStaleAfterMs()

    private fun scheduleRawPreviewHealthCheck(
        generation: Int,
        configured: CameraCaptureSession,
        startedAt: Long = SystemClock.elapsedRealtime()
    ) {
        cameraHandler.postDelayed({
            if (!isCurrent(generation) || session !== configured || rawPreviewUnavailable) return@postDelayed
            val now = SystemClock.elapsedRealtime()
            if (rawViewfinderStreaming &&
                now - maxOf(lastRawImageReceivedMs, startedAt) >= rawPreviewStaleAfterMs()) {
                recoverRawPreview("No fresh RAW camera image")
            }
            if (isCurrent(generation) && session === configured && !rawPreviewUnavailable) {
                scheduleRawPreviewHealthCheck(generation, configured, startedAt)
            }
        }, 3000L)
    }

    private fun recoverRawPreview(reason: String) {
        if (!running || camera == null || session == null || captureInProgress.get() ||
            rawPreviewUnavailable || SystemClock.elapsedRealtime() < rawPreviewRetryUntilMs) return
        if (leaveLensThatCrashes()) return
        if (recoverForcedIspPreview()) return
        if (stalledRawPreviewTrial != null && stalledRawPreviewTrial == selectedCameraId && rawPreviewFailures >= 1) {
            // The preview did not help either: back to the usual RAW-only recovery, before the reader or the combo gets the blame.
            Log.w(LOG_TAG, "RAW + preview did not stream either (images=$rawStreamImages); RAW-only again")
            stalledRawPreviewTrial = null
            ladder.comboIndex = 0
            restartCameraForConfigurationChange()
            return
        }
        // The newest usage bits are the first suspects of a session without images.
        if (!vendorRawReaderActive && vivoUltraStream() == null && sessionDataReader &&
            SessionRecoveryPolicy.shouldDisarmVfGpuReaderTrial(rawPreviewFailures, rawStreamImages, dataReaderArmed)
        ) {
            dataReaderArmed = false
            dataReaderConvicted = true
            ladder.comboIndex = 0
            Log.w(LOG_TAG, "RAW preview stillborn with a data-buffer reader (results=$rawStreamResults failures=$rawStreamFailures); retrying without")
            onState("RECOVERING PREVIEW")
            restartCameraForConfigurationChange()
            return
        }
        // A stillborn GPU-usage trial resolves first: the usage axis, not
        // the plan axis, starved this session. Disarm and rebuild with the
        // default reader; the first delivered image persists the verdict.
        if (!vendorRawReaderActive && vivoUltraStream() == null &&
            SessionRecoveryPolicy.shouldDisarmVfGpuReaderTrial(rawPreviewFailures, rawStreamImages, vfGpuReaderTrialArmed)
        ) {
            vfGpuReaderTrialArmed = false
            vfGpuTrialConvicted = true
            // The usage axis changed: retry the full combo under it before
            // degrading sizes again (same as the compat escalation below).
            ladder.comboIndex = 0
            Log.w(
                LOG_TAG,
                "RAW preview stillborn under GPU-reader trial (images=0 results=$rawStreamResults failures=$rawStreamFailures " +
                    "plan=$lastSessionPlanLabel); rebuilding without GPU usage"
            )
            onState("RECOVERING PREVIEW")
            restartCameraForConfigurationChange()
            return
        }
        if (rawStreamImages == 0 && retryPhysicalRouteWithLogicalRequestKeys()) return
        // A repeating RAW stream that delivered zero buffers cannot recover at
        // the request level: the stall is the session/stream configuration
        // itself (Samsung: request retries 1..4 change nothing while zero RAW
        // buffers arrive). Escalate once to a compat session, then let
        // request-level recovery run its course there.
        if (SessionRecoveryPolicy.shouldEscalateRawPreviewToCompatSession(rawPreviewFailures, rawStreamImages, rawStreamCompatMode)) {
            rawStreamCompatMode = true
            // The plan axis changed (hinted -> DEFAULT): retry the full combo
            // under it before degrading sizes again. Runs on the camera thread
            // (all recoverRawPreview callers are camera-confined).
            ladder.comboIndex = 0
            Log.w(
                LOG_TAG,
                "RAW preview stillborn (images=0 results=$rawStreamResults failures=$rawStreamFailures " +
                    "plan=$lastSessionPlanLabel); rebuilding compat session"
            )
            onState("RECOVERING PREVIEW")
            onRawStreamCompatMode()
            restartCameraForConfigurationChange()
            return
        }
        // Preview-remedy refusal (after GPU-disarm and compat rebuilds had their
        // chance): the ISP verdict's preview combo still delivered zero RAW
        // buffers — drop the verdict and retry raw-only instead of looping the
        // same FULL session. The device-fault path already does this; the
        // health-check path did not (Motorola Signature cam 2 stuck warming).
        if (SessionRecoveryPolicy.shouldRefusePreviewRemedy(
                rawPreviewFailures, rawStreamImages, ispPreviewRequestNeeded(selectedCameraId)
            )
        ) {
            val refusedId = selectedCameraId
            persistIspPreviewVerdict(refusedId, false)
            ladder.comboIndex = 0
            Log.w(LOG_TAG, "Preview remedy refused on camera $refusedId (images=0 results=$rawStreamResults " +
                "failures=$rawStreamFailures plan=$lastSessionPlanLabel); raw-only verdict persisted")
            onState("RECOVERING PREVIEW")
            restartCameraForConfigurationChange()
            return
        }
        // A compat session that still delivers zero RAW buffers is a silent
        // combo rejection: the HAL configured the session fine, then starved
        // it (vivo X300 Ultra accepts FULL but never produces a buffer).
        // Request toggles cannot fix the session itself, so advance the
        // combo ladder instead of wedging on a black viewfinder. Flowing
        // buffers stay on request-level recovery: that is a viewfinder or
        // rendering problem, not a session problem.
        val altAvailable = ladder.altRouteAvailable(sessionAltRoute?.openCameraId)
        val comboCount = sessionPrimaryRoute
            ?.let { sessionComboCount(it.characteristics) } ?: 0
        if (session != null && SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
                rawPreviewFailures, rawStreamImages, rawStreamCompatMode,
                altAvailable, ladder.comboIndex, comboCount
            ) && advanceSessionLadder(
                "RAW stream stillborn (images=0 results=$rawStreamResults " +
                    "failures=$rawStreamFailures plan=$lastSessionPlanLabel)"
            )
        ) return
        if (rawStreamImages == 0 && rawPreviewFailures >= 1) {
            if (downgradePackedFormatToAuto(reason)) return
            if (previewSurface == null && !rawOnlyStillTemplate) {
                // Try the HAL's still template on its standalone RAW stream.
                rawOnlyStillTemplate = true
                Log.w(LOG_TAG, "$reason; retrying RAW-only with the still template")
                restartCameraForConfigurationChange()
                return
            }
        }
        val stalledId = selectedCameraId
        if (stalledId != null && sessionStreamMode == RawStreamMode.AUTO && photoStream == null && !vendorRawReaderActive &&
            vivoUltraStream() == null && SessionRecoveryPolicy.shouldTryPreviewForStalledRaw(rawPreviewFailures, rawStreamImages,
                previewSize != null, sessionOffersPreview, stalledId in stalledRawPreviewTried)
        ) {
            stalledRawPreviewTried += stalledId
            stalledRawPreviewTrial = stalledId
            ladder.comboIndex = 0
            Log.w(LOG_TAG, "RAW-only stream stopped after $rawStreamImages images on camera $stalledId; trying RAW + preview")
            onState("RECOVERING PREVIEW")
            restartCameraForConfigurationChange()
            return
        }
        if (SessionRecoveryPolicy.shouldRebuildStalledSession(rawPreviewFailures, rawStreamImages, stalledSessionRebuilds)) {
            stalledSessionRebuilds++
            Log.w(LOG_TAG, "RAW stream stalled after $rawStreamImages images (results=$rawStreamResults " +
                "failures=$rawStreamFailures); rebuilding the session, attempt $stalledSessionRebuilds")
            onState("RECOVERING PREVIEW")
            restartCameraForConfigurationChange()
            return
        }
        val generation = lifecycleGeneration
        rawImagesSinceRecovery = 0
        rawPreviewFailures++
        val delayMs = 1000L * rawPreviewFailures
        rawPreviewRetryUntilMs = if (rawPreviewFailures <= 3) SystemClock.elapsedRealtime() + delayMs else Long.MAX_VALUE
        Log.w(
            LOG_TAG,
            "RAW preview recovery $rawPreviewFailures: $reason " +
                "(images=$rawStreamImages results=$rawStreamResults failures=$rawStreamFailures plan=$lastSessionPlanLabel)"
        )
        rawPreviewUnavailable = rawPreviewFailures > 3
        updateRepeatingRequest(allowRawZsl = false)
        if (!rawPreviewUnavailable) {
            cameraHandler.postDelayed({
                if (isCurrent(generation) && !captureInProgress.get()) updateRepeatingRequest()
            }, delayMs)
        } else {
            refreshCaptureAvailability()
            onState("RAW VF UNAVAILABLE")
        }
    }

    init {
        HotPixelMap.init(context)
        // LK-R selected from a previous session: build its pipelines now, not on the first shutter.
        if (initialMfsrSettings.enabled && initialMfsrSettings.engine == MfsrEngine.LKR) LkrMerge.prewarm(context)
        Mfsrv2Merge.prewarm(context, initialMfsrSettings)
        rawViewfinder?.onBlackMismatch = { cameraHandler.post { autoPackedForBlackMismatch() } }
        rawViewfinder?.onStarvation = {
            cameraHandler.post {
                // While stopped (a video take owns the camera) both
                // viewfinders idle by design: no route flip, no camera
                // recovery. Flipping here hides the legacy Surface, whose
                // teardown (resetNative -> destroyGrade) kills the shared
                // record pipelines mid-take and freezes the recording.
                if (!running || camera == null || session == null ||
                    activeVf() !== rawViewfinder || !hasRecentRawPreviewImage()) return@post
                // The RAW watchdog handles camera stalls. Change renderers only
                // when the camera is delivering buffers to the active engine.
                if (vfGlobalMode == VfEngineMode.AUTO && !legacyDead) {
                    legacyDead = true
                    Log.w(LOG_TAG, "Legacy viewfinder failed; falling back to BGU")
                    notifyVfRoute()
                    publishRawVfDebug(force = true)
                }
            }
        }
        bguViewfinder?.onStarvation = {
            cameraHandler.post {
                // Same stopped-camera rule as legacy above: never reroute
                // while a take owns the camera.
                if (!running || camera == null || session == null ||
                    activeVf() !== bguViewfinder || !hasRecentRawPreviewImage()) return@post
                if (ispLookSession) {
                    selectedCameraId?.let(ispLookRefused::add)
                    Log.w(LOG_TAG, "ISP look failed on camera $selectedCameraId; RAW viewfinder on this lens")
                    restartCameraForConfigurationChange()
                    return@post
                }
                // BGU is the last AUTO rung: any persistent failure marks
                // it dead and routing returns to legacy (last resort).
                if (!bguDead) {
                    bguDead = true
                    Log.w(LOG_TAG, "BGU viewfinder failed; falling back to legacy")
                    notifyVfRoute()
                    publishRawVfDebug(force = true)
                }
            }
        }
    }

    // ------------------------------------------------------- VF engine route
    //
    // The controller owns the global engine mode and routes every viewfinder
    // call to the active engine. AUTO walks the ladder legacy GPU, legacy
    // CPU (NEON), BGU GPU, BGU CPU; the overlay tap cycles AUTO -> GPU ->
    // CPU -> BGU -> BGU_CPU for manual override.


    private fun activeVf(): VfEngine? =
        if (ispLookSession || resolveVfRoute(
                vfGlobalMode, legacyDead, bguDead,
                bguViewfinder != null, rawViewfinder != null
            )
        ) {
            bguViewfinder
        } else {
            rawViewfinder
        }

    private fun notifyVfRoute() {
        val isBgu = ispLookSession || resolveVfRoute(
            vfGlobalMode, legacyDead, bguDead,
            bguViewfinder != null, rawViewfinder != null
        )
        // The legacy engine keeps its internal tier override; map the global
        // mode onto it (BGU/AUTO both mean "legacy automatic").
        rawViewfinder?.setEngineMode(
            when (vfGlobalMode) {
                VfEngineMode.GPU -> VfEngineMode.GPU
                VfEngineMode.CPU -> VfEngineMode.CPU
                else -> VfEngineMode.AUTO
            }
        )
        // The BGU engine takes the global mode verbatim: BGU_CPU pins its
        // NEON guide path, every other mode releases the pin. Re-asserted on
        // every route change so taps flip mid-stream without a rebuild.
        bguViewfinder?.setEngineMode(vfGlobalMode)
        if (isBgu != lastVfRouteIsBgu) {
            lastVfRouteIsBgu = isBgu
            onVfRouteChanged?.invoke(isBgu)
        }
    }

    /** Latest stats from the active engine for the debug overlay. */
    fun vfSnapshot(): RawVfStats? = activeVf()?.snapshot()

    /** True when offers currently route to the BGU engine. */
    fun isBguActive(): Boolean {
        val active = activeVf()
        return active != null && active === bguViewfinder
    }


    private fun postShutter(action: () -> Unit) {
        onUserActivity()
        if (!running || captureInProgress.get() ||
            !shutterDispatchPending.compareAndSet(false, true)) return
        val generation = lifecycleGeneration
        if (!cameraHandler.post {
            try {
                if (isCurrent(generation) && !captureInProgress.get()) action()
            } finally { shutterDispatchPending.set(false) }
        }) shutterDispatchPending.set(false)
    }

    fun capture() {
        val pressElapsedNanos = SystemClock.elapsedRealtimeNanos()
        val sensorCutoffSnapshot = lastPreviewSensorTimestamp
        val outputFormat = captureFormat
        // Freeze physical orientation with the shutter press. ZSL selection and asynchronous RAW
        // saving may run later; they must never observe a newer handset orientation.
        val orientationSnapshot = deviceOrientationDegrees
        if (LapisRootProfile.mode(context).isHexa &&
            selectedCameraId == "0" && photoControlsBeforeVideo == null) {
            postShutter { captureHexadeca200(orientationSnapshot) }
            return
        }
        if (tapAgain(pressElapsedNanos, outputFormat, orientationSnapshot)) return
        postShutter {
            beginSingleCapture(pressElapsedNanos, sensorCutoffSnapshot, outputFormat, orientationSnapshot)
        }
    }

    /** True while a tap ends the running burst and takes the next photo (any thread). */
    internal fun canTapAgain(): Boolean = running && !destroyed && tapAgainShot >= 0

    /** A tap during a forward merge burst: the burst ends with the frames already sent, then the next photo starts. */
    private fun tapAgain(pressNanos: Long, format: CaptureFormat, orientation: Int): Boolean {
        val shot = tapAgainShot
        if (!running || shot < 0) return false
        val press = NextPress(pressNanos, format, orientation, lifecycleGeneration, selectedCameraId, captureExposureMode)
        return cameraHandler.post {
            if (!isCurrent(press.generation)) return@post
            val window = burstWindow
            if (window == null || shot != captureSequence.get()) {
                // The burst ended while the tap was on its way.
                if (!captureInProgress.get()) startNextPress(press)
                return@post
            }
            tapAgainShot = -1
            nextPress = press
            window.interrupt()
            onState("NEXT SHOT QUEUED")
            refreshCaptureAvailability()
            if (window.canFinish) endShortenedBurst() else feedBurst()
        }
    }

    private fun startNextPress(press: NextPress) {
        if (!isCurrent(press.generation) || press.cameraId != selectedCameraId || press.mode != captureExposureMode ||
            captureInProgress.get() || session == null) return
        val roomy = hasProcessingCapacity(1, press.format) && hasMergeCapacity(press.format) &&
            photoMergeFitsReader(zslSelectedFrameCount(press.format))
        if (roomy) {
            beginSingleCapture(press.timeNanos, lastPreviewSensorTimestamp, press.format, press.orientation)
        } else if (SystemClock.elapsedRealtimeNanos() - press.timeNanos < NEXT_PRESS_WAIT_NANOS) {
            // The last burst's camera buffers are still being copied.
            cameraHandler.postDelayed({ startNextPress(press) }, 35L)
        } else {
            onState("QUEUE FULL")
        }
    }

    /** Sends the next frames of [burstWindow], if any are due. */
    private fun feedBurst() {
        val window = burstWindow ?: return
        val span = window.next()
        if (span.isEmpty()) return
        val requests = burstRequests.subList(span.first, span.last + 1)
        if (!activeBurstPipelined) {
            stillChain.enqueue(requests)
            submitNextStill()
            return
        }
        try {
            val currentSession = checkNotNull(session)
            val callback = checkNotNull(stillChain.callback)
            cameraCaptureSequenceActive = true
            if (requests.size == 1) currentSession.capture(requests[0], callback, cameraHandler)
            else currentSession.captureBurst(requests, callback, cameraHandler)
        } catch (failure: Exception) {
            if (failure !is CameraAccessException && failure !is IllegalArgumentException &&
                failure !is IllegalStateException) throw failure
            Log.w(LOG_TAG, "Merge burst stopped sending", failure)
            endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = failure !is IllegalStateException, saveTopupPartial = false)
        }
    }

    private fun endShortenedBurst() {
        Log.i(LOG_TAG, "Merge burst ended by the next tap, frames=${pendingPhotoMergeFrames.size}/$activeStillFrames")
        activeFramesRemaining.set(0)
        cancelCaptureTimeout()
        completeForwardCapture()
    }

    /** One frame of the burst is paired or lost: finish early, send more, or fall back to the serialized chain. */
    private fun afterForwardFrame(arrived: Boolean) {
        val window = burstWindow
        if (window == null) {
            if (!activeDualRaw && streamCapture == null) submitNextStill()
            return
        }
        window.onResolved(arrived)
        if (window.canFinish) endShortenedBurst() else feedBurst()
    }

    private val hexadecaBusy = AtomicBoolean(false)
    /** Set once the worker restored the sensor; the preview may run while the 200 MP frame converts. */
    @Volatile private var cameraReleasedForHexadeca = false

    /**
     * 200→50 MP one-shot (camera thread): freeze the live 12.5 MP exposure, white balance
     * and focus, close the app camera, let the root worker capture the 200 MP readout and
     * produce 50 MP linear RGB, then save the selected JPEG/DNG outputs. The
     * normal preview reopens as soon as the worker restores the sensor.
     */
    private fun captureHexadeca200(orientationDegrees: Int) {
        if (!hexadecaBusy.compareAndSet(false, true)) return
        val hexaMode = LapisRootProfile.mode(context).takeIf { it.isHexa } ?: LapisRootProfile.Mode.HEXADECA_200
        onPhotoCaptureAccepted?.invoke()
        val result = latestPreviewResult
        val gains = result?.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val settings = LapisRootCapture.Settings(
            iso = ((if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY) program.iso else null)
                ?: result?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 400).coerceIn(50, 6400),
            exposureNanos = ((if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY) shutterPriorityRange()?.current else null)
                ?: result?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 20_000_000L).coerceIn(100_000L, 1_000_000_000L),
            orientation = dngOrientation(characteristics, orientationDegrees).coerceIn(1, 8),
            gains = gains?.let { listOf(it.red, it.greenEven, it.greenOdd, it.blue) }
                ?.takeIf { g -> g.all { it.isFinite() && it > 0f } } ?: listOf(2f, 1f, 1f, 1.5f),
            focusDiopters = (result?.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: 0f).takeIf { it.isFinite() }?.coerceIn(0f, 20f) ?: 0f)
        val outputSnapshot = captureFormat
        val jpegSnapshot = jpegOutputSettings
        val denoiseSnapshot = denoiseSettings
        val mergeDevelopment = mergedRgbDevelopment(captureExposureMode, jpegSnapshot, denoiseSnapshot)
        val cropSnapshot = outputCropFactor()
        onCaptureEnabled(false)
        onState("200 MP CAPTURE • HOLD STILL")
        stop()
        Thread({
            val outcome = runCatching {
                LapisRootCapture.capture(context, hexaMode, settings,
                    outputFormat = outputSnapshot, jpegSettings = jpegSnapshot, denoise = denoiseSnapshot,
                    mergeDevelopment = mergeDevelopment, cropFactor = cropSnapshot) {
                    // Sensor restored: preview comes back while the GPU converts the 200 MP frame.
                    cameraHandler.post {
                        cameraReleasedForHexadeca = true
                        if (!destroyed) start()
                        onState("PROCESSING 200 MP • PREVIEW READY")
                    }
                }
            }
            outcome.exceptionOrNull()?.let { Log.e(LOG_TAG, "200→50 MP root capture failed", it) }
            cameraHandler.post {
                hexadecaBusy.set(false)
                if (!cameraReleasedForHexadeca && !destroyed) start()
                cameraReleasedForHexadeca = false
                onCaptureEnabled(true)
                onState(outcome.fold({ "SAVED $it" }, { "200 MP CAPTURE FAILED • ${it.message}" }))
            }
        }, "lapis-200mp-capture").start()
    }

    fun captureBurst() {
        val outputFormat = captureFormat
        val orientationSnapshot = deviceOrientationDegrees
        Log.i(LOG_TAG, "Burst requested frames=$BURST_FRAME_COUNT")
        postShutter {
            captureFrames(
                BURST_FRAME_COUNT,
                outputFormat = outputFormat,
                orientationSnapshot = orientationSnapshot
            )
        }
    }

    /**
     * CRAW only in ZSL: takes the whole ring for [output] and queues it, so the shutter opens again as soon
     * as the frames are copied. A press while the ring still refills waits for it. [done] runs on the CRAW
     * queue's thread, only for a burst that was queued; a refused press reports its reason as a status.
     */
    internal fun queueZslRingToBurstCraw(output: java.io.File, done: (BurstCrawStore.BurstDumpStats?) -> Unit) {
        val orientation = deviceOrientationDegrees
        postShutter {
            val now = SystemClock.elapsedRealtime()
            if (now < crawRingWaitUntilMs) { onState("BURST • WAITING FOR FRAMES"); return@postShutter }
            if (!crawQueueHasRoom(rawZslCapacity)) { onState("QUEUE FULL"); return@postShutter }
            crawRingWaitUntilMs = now + ZSL_RECOVERY_WAIT_MS
            takeRingForCraw(output, orientation, lifecycleGeneration, done)
        }
    }

    private fun takeRingForCraw(
        output: java.io.File, orientation: Int, generation: Int, done: (BurstCrawStore.BurstDumpStats?) -> Unit
    ) {
        if (!isCurrent(generation)) { crawRingWaitUntilMs = 0L; return }
        val ring = rawZslBuffer
        val wanted = minOf(zslSelectedFrameCount(captureFormat), rawZslCapacity)
        if ((ring?.size ?: 0) < wanted && SystemClock.elapsedRealtime() < crawRingWaitUntilMs) {
            if (!rawZslStreaming) resumeRawZslIfIdle()
            cameraHandler.postDelayed({ takeRingForCraw(output, orientation, generation, done) }, 20L)
            return
        }
        crawRingWaitUntilMs = 0L
        val frames = ring?.takeAll().orEmpty()
        lastZslTakeSize = frames.size
        val c = characteristics
        if (frames.isEmpty() || c == null) {
            frames.forEach { RawImageOwnership.release(it.image) }
            onState(if (c == null) "BURST ERROR" else "BURST EMPTY")
            return
        }
        onPhotoCaptureAccepted?.invoke()
        // The same rule as a merge take: pause the ring when these frames plus a refill do not fit the reader.
        if (!CaptureQueueCapacity.ringFits(pendingFrameSaveCount.get() + frames.size,
                rawZslCapacity, rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS)) {
            updateRepeatingRequest(allowRawZsl = false)
        }
        enqueueBurstCraw(frames, c, output, orientation, done)
        refreshCaptureAvailability()
        publishRawZslStatus()
    }

    /** Copies [frames] out of the camera buffers and writes them to [output] behind the CRAW bursts already waiting. */
    private fun enqueueBurstCraw(
        frames: List<BufferedRawFrame>, c: CameraCharacteristics, output: java.io.File, orientation: Int,
        done: (BurstCrawStore.BurstDumpStats?) -> Unit
    ) {
        // A ring dump never froze an active mode: the dial is the press.
        val extras = burstExtras(frames, captureExposureMode)
        val realtime = rawZslRealtimeTimestamps
        val physicalId = activePhysicalCameraId
        val first = frames.first().image
        val workingSet = crawReserveBytes(first.width.toLong() * first.height, frames.size)
        val ahead = pendingCrawCount.getAndIncrement()
        pendingFrameSaveCount.addAndGet(frames.size)
        beginPendingSave()
        // The archive keeps the sensor's own samples: no binning, no hot-pixel patch (the map goes into the metadata).
        val inputs = MergeInputs(context, frames, mergeInputStager,
            projectedHeadroomBytes = { projectedHeadroomBytes(workingSet) }, workingSetBytes = workingSet,
            allowPacked = true, allowSpool = ahead > 0) { onCameraBuffersReturned(frames.size) }
        onState("BURST ×${frames.size} • " + if (ahead > 0) "QUEUED" else "SAVING")
        val job = OwnedCaptureJob(AutoCloseable {
            inputs.release()
            endPendingSave()
            pendingCrawCount.decrementAndGet()
            cameraHandler.post {
                closeRetiredRawReaders()
                if (running && !destroyed) {
                    refreshCaptureAvailability()
                    resumeRawZslIfIdle()
                    publishRawZslStatus()
                }
            }
        }) {
            val stats = try {
                BurstCrawStore.writeZslRingToCraw(inputs.frames(), c, realtime, output, orientation, physicalId,
                    releaseImages = false, motion = extras.motion, hotPixels = extras.hotPixelKey?.let(HotPixelMap::lookup),
                    press = extras.press)
            } catch (failure: Exception) {
                Log.w(LOG_TAG, "BURST craw failed", failure)
                null
            } catch (oom: OutOfMemoryError) {
                Log.e(LOG_TAG, "BURST craw out of memory", oom)
                null
            }
            inputs.release()   // before the export, which only needs the file
            done(stats)
        }
        try { crawWriter.execute(job) } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun()
            onState("QUEUE FULL")
            done(null)
        }
    }

    /** Memory the waiting CRAW copies must leave free: the encoder's own, or a pending merge's when that is more. */
    private fun crawReserveBytes(px: Long, frames: Int): Long = maxOf(MergeMemoryBudget.crawWorkingSetBytes(px),
        if (pendingMergeCount.get() > 0) MergeMemoryBudget.mergeWorkingSetBytes(px, frames, lkrOutputScale(mfsrSettings)) else 0L)

    private fun crawQueueHasRoom(frames: Int): Boolean {
        val pending = pendingCrawCount.get()
        if (pending == 0) return true
        val reader = rawReader ?: return pending < MergeMemoryBudget.FALLBACK_MERGE_QUEUE
        return pending < burstQueueLimit(reader, pending, frames,
            crawReserveBytes(reader.width.toLong() * reader.height, frames), maySpool = true)
    }

    /**
     * Offline-merge BURST from any non-ZSL mode: captures a fresh forward
     * burst (selected frame count, frozen exposure like HDR+/MFSR) and writes
     * it to [output]. Blocks the caller (never the camera thread) until done.
     */
    internal fun captureForwardBurstCraw(
        output: java.io.File
    ): BurstCrawStore.BurstDumpStats? {
        val latch = java.util.concurrent.CountDownLatch(1)
        var stats: BurstCrawStore.BurstDumpStats? = null
        val started = AtomicBoolean(false)
        queueForwardBurstCraw(output, onStarted = { started.set(true) }) { stats = it; latch.countDown() }
        // postShutter may drop the request (busy); give it a moment to start.
        val deadline = SystemClock.elapsedRealtime() + 2_000L
        while (!started.get() && SystemClock.elapsedRealtime() < deadline && latch.count > 0) {
            if (latch.await(50, java.util.concurrent.TimeUnit.MILLISECONDS)) break
        }
        if (!started.get()) return null
        latch.await(120, java.util.concurrent.TimeUnit.SECONDS)
        return stats
    }

    /**
     * The same burst without waiting: the shutter opens again once the frames are copied. [done] runs after
     * the write (null = failed), only when the capture started ([onStarted]).
     */
    internal fun queueForwardBurstCraw(
        output: java.io.File, onStarted: () -> Unit = {}, done: (BurstCrawStore.BurstDumpStats?) -> Unit
    ) {
        val outputFormat = captureFormat
        val orientationSnapshot = deviceOrientationDegrees
        postShutter {
            if (fullSizeStills || photoStream != null) {
                onState("BURST: FULL-SIZE RAW USES SINGLE CAPTURE"); return@postShutter
            }
            val sweep = panoramaSweep
            if (sweep != null && sweep.cameraId != selectedCameraId) {
                onState("PANORAMA: LENS CHANGED, FINISH FIRST"); return@postShutter
            }
            var count = zslSelectedFrameCount(outputFormat).coerceAtLeast(2)
            if (sweep != null) {
                count = sweep.frames
                while (count > 2 && !photoMergeFitsReader(count)) count--
            }
            if (!crawQueueHasRoom(count)) { onState("QUEUE FULL"); return@postShutter }
            if (!beginCapture(outputFormat, requiredSaveSlots = 1, orientationSnapshot = orientationSnapshot)) return@postShutter
            if (!photoMergeFitsReader(count)) {
                finishCapture("BURST UNAVAILABLE: RAW buffer capacity"); return@postShutter
            }
            onStarted()
            burstCrawTarget = output
            burstCrawOrientation = orientationSnapshot
            burstCrawDone = done
            activePhotoMerge = true
            onPhotoCaptureAccepted?.invoke()
            captureFrames(count, captureAlreadyStarted = true)
        }
    }

    /** Later [captureForwardBurstCraw] calls repeat the first one's exposure and focus until [endPanoramaSweep]. */
    internal fun beginPanoramaSweep(frames: Int) {
        panoramaSweep = PanoramaSweepLock(frames, selectedCameraId)
    }

    /** Releases the sweep lock (AF returns if the sweep took it) and reports what was locked. */
    internal fun endPanoramaSweep(): org.json.JSONObject {
        val lock = panoramaSweep
        panoramaSweep = null
        if (lock?.restoreAf == true) setManualControl(ManualControl.FOCUS_DISTANCE, null)
        val c = characteristics
        return org.json.JSONObject()
            .put("cameraId", lock?.cameraId ?: org.json.JSONObject.NULL)
            .put("physicalCameraId", activePhysicalCameraId ?: org.json.JSONObject.NULL)
            .put("sensorOrientation", c?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: org.json.JSONObject.NULL)
            .put("lensFacing", c?.get(CameraCharacteristics.LENS_FACING) ?: org.json.JSONObject.NULL)
            .put("focalPerSensorWidth", focalPerSensorWidth().toDouble())
            .put("lockedIso", lock?.exposure?.iso ?: org.json.JSONObject.NULL)
            .put("lockedExposureNanos", lock?.exposure?.exposureNanos ?: org.json.JSONObject.NULL)
            .put("lockedFocusDiopters", lock?.focusDiopters?.toDouble() ?: org.json.JSONObject.NULL)
            // The CRAW shading maps carry the user's vignetting strength; the stitcher needs to know it.
            .put("lensShadingStrength", LensShadingStrength.strength.toDouble())
            .put("manualSensor", manualSensorUsable())
    }

    /** Camera thread: every frame of a panorama shot is in, the phone may move. */
    @Volatile internal var onPanoramaExposed: (() -> Unit)? = null

    internal fun backCameraActive(): Boolean =
        characteristics?.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK

    internal fun panoramaSweepOrientation(): Int = burstCrawOrientation

    internal fun realtimeSensorTimestamps(): Boolean = rawZslRealtimeTimestamps

    /** First dot of a sweep (camera thread): keep the exposure and focus it was really taken with. */
    private fun lockPanoramaSweep(first: List<BufferedRawFrame>) {
        val lock = panoramaSweep ?: return
        onPanoramaExposed?.invoke()
        if (lock.exposure != null) return
        val total = first.lastOrNull()?.result ?: return
        val result = pinnedSensorResult(total) ?: total
        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY)
        val exposure = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        if (iso != null && exposure != null && iso > 0 && exposure > 0L && manualSensorUsable()) {
            lock.exposure = SensorExposure(iso, exposure)
        }
        val focus = result.get(CaptureResult.LENS_FOCUS_DISTANCE)?.takeIf { it.isFinite() && it >= 0f }
        lock.focusDiopters = focus
        val movable = (characteristics?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) > 0f
        // Re-centring hidden-OIS lenses move their OIS when AF is switched off (OisIntentPolicy): leave them on AF.
        if (focus != null && movable && selectedFocusDistanceDiopters == null && !hiddenOisRecentres()) {
            lock.restoreAf = true
            setManualControl(ManualControl.FOCUS_DISTANCE, (focus * FOCUS_DISTANCE_SCALE).toLong())
        }
        Log.i(LOG_TAG, "PANORAMA_SWEEP lock iso=${lock.exposure?.iso} exposureNs=${lock.exposure?.exposureNanos} " +
            "focusD=$focus afOff=${lock.restoreAf}")
    }

    private fun takeBurstCrawDone(): ((BurstCrawStore.BurstDumpStats?) -> Unit)? {
        val done = burstCrawDone
        burstCrawDone = null
        burstCrawTarget = null
        return done
    }

    /** Uses the current lens and RAW session, including physical-camera outputs. */
    /**
     * Settings pauses the camera by default (characteristics cleared), so the
     * answer from the last open camera is kept; otherwise the Dual-RAW switch
     * is always greyed out inside Settings.
     */
    @Volatile private var lastDualRawSupport = false

    fun supportsDualRaw(): Boolean {
        if (characteristics == null && lapisSessionSpec == null) return lastDualRawSupport
        return (lapisSessionSpec?.dcg == true ||
            manualSensorUsable())
            .also { lastDualRawSupport = it }
    }

    fun captureDualRaw() {
        if (lapisSessionSpec?.dcg == true) {
            captureDcgDualRaw()
            return
        }
        val orientation = deviceOrientationDegrees
        postShutter {
            val c = characteristics
            val preview = latestPreviewResult
            val device = camera
            val currentSession = session
            val reader = rawReader
            if (!supportsDualRaw() || c == null || device == null || currentSession == null || reader == null) {
                onState("RAW HDR TEST NEEDS MANUAL RAW CAPTURE"); return@postShutter
            }
            if (!hasPreviewMetadata || preview == null) { onState("RAW HDR TEST WAIT"); return@postShutter }
            val isoRange = c[CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE]!!
            val timeRange = c[CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE]!!
            val analogMax = (c[CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY] ?: isoRange.upper)
                .coerceIn(isoRange.lower,isoRange.upper)
            val programActive = programAeEngaged()
            val meterIso = selectedIso ?: (if (ettrCaptureActive()) ettr.iso else null)
                ?: (if (programActive) program.iso else null) ?: lastIso
            val meterTime = selectedExposureNanos ?: (if (ettrCaptureActive()) ettr.shutterNanos else null)
                ?: (if (programActive) program.shutterNanos else null) ?: lastExposureNanos
            val plan = try { DualRawExposure.plan(meterIso,meterTime,isoRange.lower,analogMax,timeRange.lower,timeRange.upper) }
            catch (_: IllegalArgumentException) { onState("RAW HDR TEST EXPOSURE LIMIT"); return@postShutter }
            val focus = selectedFocusDistanceDiopters ?: preview[CaptureResult.LENS_FOCUS_DISTANCE]
                ?: if ((c[CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE] ?: 0f) == 0f) 0f else null
            if (focus == null || !focus.isFinite()) { onState("RAW HDR TEST FOCUS WAIT"); return@postShutter }
            val gains = preview[CaptureResult.COLOR_CORRECTION_GAINS]
            val transform = preview[CaptureResult.COLOR_CORRECTION_TRANSFORM]
            val manualWb = gains != null && transform != null &&
                supportsCapability(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING)
            val awbLock = c[CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE] == true
            if (selectedWbKelvin == null && !manualWb && !awbLock) {
                onState("RAW HDR TEST NEEDS WB LOCK"); return@postShutter
            }
            if (!beginCapture(CaptureFormat.DNG_ONLY,requiredSaveSlots=2,orientationSnapshot=orientation)) return@postShutter
            activeDualRaw = true
            closeAllPendingPairs()
            stopRepeatingRawBeforeForwardCapture(currentSession,reader)
            activeFramesRemaining.set(2)
            val generation = lifecycleGeneration
            val id = captureSequence.incrementAndGet()
            try {
                val minFrame = c[CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP]
                    ?.getOutputMinFrameDuration(android.graphics.ImageFormat.RAW_SENSOR,Size(reader.width,reader.height)) ?: 0L
                val requests = listOf(plan.high,plan.low).mapIndexed { index, exposure ->
                    createSensorRequest(device, CameraDevice.TEMPLATE_MANUAL).apply {
                        addTarget(reader.surface)
                        setTag(CaptureTag(id,index+1,2))
                        applyCameraControls(this,applyDynamicCurve=false)
                        set(CaptureRequest.CONTROL_AE_MODE,CaptureRequest.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_SENSITIVITY,exposure.iso)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME,exposure.nanos)
                        set(CaptureRequest.SENSOR_FRAME_DURATION,maxOf(minFrame,plan.low.nanos,plan.high.nanos))
                        set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_OFF)
                        set(CaptureRequest.CONTROL_AF_TRIGGER,CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
                        set(CaptureRequest.LENS_FOCUS_DISTANCE,focus)
                        if (selectedWbKelvin == null) {
                            if (manualWb) {
                                set(CaptureRequest.CONTROL_AWB_MODE,CaptureRequest.CONTROL_AWB_MODE_OFF)
                                set(CaptureRequest.COLOR_CORRECTION_MODE,CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                                set(CaptureRequest.COLOR_CORRECTION_GAINS,gains)
                                set(CaptureRequest.COLOR_CORRECTION_TRANSFORM,transform)
                            } else set(CaptureRequest.CONTROL_AWB_LOCK,true)
                        }
                        set(CaptureRequest.FLASH_MODE,CaptureRequest.FLASH_MODE_OFF)
                        set(CaptureRequest.CONTROL_CAPTURE_INTENT,CaptureRequest.CONTROL_CAPTURE_INTENT_PREVIEW)
                        set(CaptureRequest.NOISE_REDUCTION_MODE,CaptureRequest.NOISE_REDUCTION_MODE_OFF)
                        set(CaptureRequest.EDGE_MODE,CaptureRequest.EDGE_MODE_OFF)
                        requestLensShadingMap(this)
                        applyPhysical3a(this)
                    }.build()
                }
                cameraCaptureSequenceActive = true
                scheduleCaptureTimeout(id)
                onState("RAW HDR TEST ×2")
                Log.i("RawLensDualRaw","Burst id=$id high=${plan.high} low=${plan.low} focus=$focus wbFrozen=true")
                currentSession.captureBurst(requests,captureCallback(generation,id),cameraHandler)
            } catch (failure: Exception) {
                Log.e("RawLensDualRaw","Could not submit pair",failure)
                finishCapture("RAW HDR TEST CAPTURE ERROR")
            }
        }
    }

    /** Captures the ±[bracketStops] EV bracket; every frame is saved as its own DNG. */
    fun captureHdrBracket(bracketStops: Int = 2) {
        captureBracket(HdrBracketConfig.classic(bracketStops))
    }

    /**
     * Debug capture for LK-R HDR (Lecouat et al. 2022, HDR+SR from raw bursts): up to 8 frames,
     * 5 x 0 EV, 2 x -2 EV, 1 x +1.5 EV, shutter only (ISO, focus, AWB frozen), each saved as
     * its own DNG (F00..F07). F00 is a 0 EV frame (the merge reference); the long frame is
     * last and capped at [LKR_HDR_LONG_CAP_NS] so a handheld night frame does not blur.
     */
    fun captureLkrHdrBracket() {
        // DNG-only regardless of the user's format: JPEG formats cap in-flight saves at
        // MAX_IN_FLIGHT_JPEG_SAVES. The RAW reader also keeps RAW_PREVIEW_RESERVED_SLOTS (10) of its
        // maxImages for the viewfinder stream, so a 16-image reader admits 6 frames: the bracket shrinks
        // to what fits (fewer 0 EV frames, the -2 / -2 / +1.5 tail is kept).
        val outputFormat = CaptureFormat.DNG_ONLY
        val orientationSnapshot = deviceOrientationDegrees
        postShutter {
            if (captureInProgress.get() || !hasPreviewMetadata) {
                onState("BRACKETS WAIT")
                return@postShutter
            }
            if (!manualSensorUsable()) {
                onState("BRACKETS NEED MANUAL")
                return@postShutter
            }
            val count = (LKR_HDR_DEBUG_EVS.size downTo LKR_HDR_DEBUG_MIN_FRAMES)
                .firstOrNull { hasProcessingCapacity(it, outputFormat) }
            if (count == null) {
                onState("QUEUE FULL")
                return@postShutter
            }
            val evs = lkrHdrDebugEvs(count)
            activeHdrBracket = true
            activeHdrStops = 2
            activeHdrFrameEvs = IntArray(evs.size) { kotlin.math.round(evs[it]).toInt() }
            activeHdrFrameEvF = evs.copyOf()
            pendingHdrFrames.ensureCapacity(evs.size)
            Log.i(LOG_TAG, "LK-R HDR debug bracket evs=${evs.joinToString()}")
            captureFrames(evs.size, outputFormat = outputFormat,
                orientationSnapshot = orientationSnapshot)
        }
    }

    private fun captureBracket(plan: HdrBracketConfig.Plan) {
        val outputFormat = captureFormat
        val orientationSnapshot = deviceOrientationDegrees
        postShutter {
            if (captureInProgress.get() || !hasPreviewMetadata) {
                onState("BRACKETS WAIT")
                return@postShutter
            }
            if (!manualSensorUsable()) {
                onState("BRACKETS NEED MANUAL")
                return@postShutter
            }
            activeHdrBracket = true
            activeHdrStops = plan.stops.maxOrNull()?.let { kotlin.math.max(it, -plan.stops.minOrNull()!!) } ?: 2
            activeHdrFrameEvs = IntArray(plan.totalFrames) { plan.frames[it].evStops }
            activeHdrFrameEvF = null
            pendingHdrFrames.ensureCapacity(plan.totalFrames)
            captureFrames(plan.totalFrames, outputFormat = outputFormat,
                orientationSnapshot = orientationSnapshot)
        }
    }

    /** Format changes apply only between captures so every frame has one output contract. */
    fun setCaptureFormat(format: CaptureFormat): Boolean {
        if (captureInProgress.get() || pendingSaveCount.get() > 0) return false
        if (!isOnCameraThread()) {
            cameraHandler.post { setCaptureFormat(format) }
            return true
        }
        captureFormat = format
        prewarmHighlightsIfNeeded()
        // FOLLOW may flip the tonemap (DNG_ONLY <-> JPEG): push so the next sampled
        // frame renders the contract being saved.
        pushVfRenderState()
        return true
    }

    /** JPEG output choices are frozen with the shutter press, just like capture format. */
    fun setJpegOutputSettings(settings: JpegOutputSettings): Boolean {
        val resolved = settings.resolvedForPlatform()
        val previous: JpegOutputSettings
        val disabledMerge: MfsrSettings?
        synchronized(photoModeLock) {
            if (captureInProgress.get() || pendingSaveCount.get() > 0) return false
            previous = jpegOutputSettings
            disabledMerge = if (resolved.mono.enabled && mfsrSettings.enabled) {
                mfsrSettings.copy(enabled = false).also { mfsrSettings = it }
            } else null
            jpegOutputSettings = resolved
        }
        if (isOnCameraThread()) {
            applyJpegOutputCameraState(previous, resolved, disabledMerge)
        } else {
            cameraHandler.post { applyJpegOutputCameraState(previous, resolved, disabledMerge) }
        }
        return true
    }

    private fun applyJpegOutputCameraState(
        previous: JpegOutputSettings,
        settings: JpegOutputSettings,
        disabledMerge: MfsrSettings?,
    ) {
        if (settings.activeDLighting != previous.activeDLighting) {
            // A changed capture target must not reuse a converged pair from the old level.
            ettr.clearLive()
            program.resetLoop()
        }
        disabledMerge?.let(::applyMfsrCameraState)
        prewarmHighlightsIfNeeded()
        // Live-link AgX sliders + adaptive strength to the JPEG preview: the next
        // sampled frame carries them.
        pushVfRenderState()
    }

    /**
     * JPEG XL output choices are frozen with the shutter press, just like the
     * JPEG ones. No viewfinder push: the VF previews the JPEG look contract,
     * never the JXL container options.
     */
    fun setJxlOutputSettings(settings: JxlOutputSettings): Boolean {
        if (captureInProgress.get() || pendingSaveCount.get() > 0) return false
        // Publish before returning so a shutter event can freeze the accepted transfer.
        jxlOutputSettings = settings.resolved()
        if (isOnCameraThread()) {
            if (jpegOutputSettings.photoLut != null) pushVfRenderState()
        } else {
            cameraHandler.post {
                if (jpegOutputSettings.photoLut != null) pushVfRenderState()
            }
        }
        return true
    }

    /**
     * Developed-still container (JPEG vs JXL) frozen with the shutter press,
     * exactly like capture format. Selects the encoder at every developed
     * save site; the AgX look stays shared.
     */
    fun setDevelopedFormat(format: DevelopedFormat): Boolean {
        if (captureInProgress.get() || pendingSaveCount.get() > 0) return false
        if (!isOnCameraThread()) {
            cameraHandler.post { setDevelopedFormat(format) }
            return true
        }
        developedFormat = format
        if (jpegOutputSettings.photoLut != null) pushVfRenderState()
        return true
    }

    /** Look in the viewfinder, ahead of the stored one while a slider moves; the scopes follow it. Camera thread. */
    private var shownLook: JpegOutputSettings? = null

    /**
     * Preview-only AgX live update while a settings slider drags: pushes the
     * candidate look to the VF without touching the saved output contract (which
     * still commits on release via [setJpegOutputSettings]). Deliberately NOT
     * gated on capture/save activity: VF volatiles never affect an in-flight
     * save, and the release path re-pushes the committed look when the commit
     * itself is refused — so the VF can never strand on an uncommitted look.
     */
    fun previewAgxLive(settings: JpegOutputSettings) {
        if (!isOnCameraThread()) {
            cameraHandler.post { previewAgxLive(settings) }
            return
        }
        val resolved = settings.resolvedForPlatform()
        shownLook = resolved
        val strength = adaptivePreviewStrength(captureExposureMode, resolved)
        val bias = developBiasEv(captureExposureMode)
        val preview = photoPreviewOutput(resolved)
        rawViewfinder?.setAgx(preview)
        rawViewfinder?.setPreviewExposureStrength(strength, bias, developMaxLiftEv(captureExposureMode))
        bguViewfinder?.setAgx(preview)
        bguViewfinder?.setPreviewExposureStrength(strength, bias, developMaxLiftEv(captureExposureMode))
    }

    /** Denoise controls are frozen at shutter press and cannot change during queued saves. */
    fun setDenoiseSettings(settings: DenoiseSettings): Boolean {
        if (captureInProgress.get() || pendingSaveCount.get() > 0) return false
        if (!isOnCameraThread()) {
            cameraHandler.post { setDenoiseSettings(settings) }
            return true
        }
        denoiseSettings = settings
        return true
    }

    // Future SR hook: rawSuperResolutionSettings() / setRawSuperResolutionSettings()
    // / applyRawSuperResolutionCameraState() here (SR-gated ZSL enable + status).

    fun hdrPlusSettings(): HdrPlusSettings = hdrPlusSettings

    fun setHdrPlusSettings(settings: HdrPlusSettings): Boolean {
        if (captureInProgress.get() || pendingSaveCount.get() > 0) {
            onState("HDR+ LOCKED • SAVING")
            return false
        }
        hdrPlusSettings = settings
        if (settings.enabled) hdrPlusProcessor().prewarm()
        if (!isOnCameraThread()) {
            cameraHandler.post { applyHdrPlusCameraState(settings) }
            return true
        }
        applyHdrPlusCameraState(settings)
        return true
    }

    private fun applyHdrPlusCameraState(settings: HdrPlusSettings) {
        if (hdrPlusSettings != settings) return
        // Merge acquisition follows the selected exposure mode. Only the reader
        // budget is shared with ZSL; enabling a merger never enables the ring.
        if (rawZslRequested && rawZslCapacity < zslSelectedFrameCount(captureFormat) &&
            rawReaderMaxImages >= fullReaderMaxImages()) {
            restartCameraForConfigurationChange()
        } else updateRepeatingRequest()
        publishRawZslStatus()
    }

    private fun hdrPlusProcessor(): HdrPlusMerge =
        hdrPlusMerge ?: HdrPlusMerge(context).also { hdrPlusMerge = it }

    fun mfsrSettings(): MfsrSettings = mfsrSettings

    fun setMfsrSettings(settings: MfsrSettings): Boolean {
        synchronized(photoModeLock) {
            if (captureInProgress.get() || pendingSaveCount.get() > 0) {
                onState("${activeMfsrSettings.label} LOCKED • SAVING")
                return false
            }
            if (settings.enabled && jpegOutputSettings.mono.enabled) {
                jpegOutputSettings = jpegOutputSettings.copy(
                    mono = jpegOutputSettings.mono.copy(mode = MonoMode.OFF)
                )
            }
            mfsrSettings = settings
        }
        if (settings.enabled && settings.engine == MfsrEngine.LKR) LkrMerge.prewarm(context)
        Mfsrv2Merge.prewarm(context, settings)
        if (!isOnCameraThread()) {
            cameraHandler.post { applyMfsrCameraState(settings) }
            return true
        }
        applyMfsrCameraState(settings)
        return true
    }

    private fun applyMfsrCameraState(settings: MfsrSettings) {
        if (mfsrSettings != settings) return
        republishInfo()
        // Merge acquisition follows the selected exposure mode. Only the reader
        // budget is shared with ZSL; enabling a merger never enables the ring.
        if (rawZslRequested && rawZslCapacity < zslSelectedFrameCount(captureFormat) &&
            rawReaderMaxImages >= fullReaderMaxImages()) {
            restartCameraForConfigurationChange()
        } else updateRepeatingRequest()
        publishRawZslStatus()
    }

    private fun beginSingleCapture(
        pressElapsedNanos: Long,
        sensorCutoffSnapshot: Long,
        outputFormat: CaptureFormat,
        orientationSnapshot: Int
    ) {
        enforceAutoFlashAvailability()
        // P0 flash: ring frames predate the flash, and merge queues would mix
        // flashed and unflashed frames, so a flash press always fires one
        // forward still (metered first under hardware AE) instead of ZSL.
        if (flashStillMode != FlashStillMode.OFF && isFlashAvailable()) {
            captureSingleWithFlash(outputFormat, orientationSnapshot)
            return
        }
        // Full-size lens + LK-R merge: N stills one after another, then one merge (FullSizeBurst). No ZSL ring here.
        // A burst whose first still never came (capture error / timeout) is dropped; one in progress
        // holds captureInProgress, so a press cannot get here.
        fullSizeBurst?.let { burst ->
            if (burst.views.isNotEmpty() && SystemClock.elapsedRealtime() - burst.lastProgressMs < FULL_SIZE_BURST_STALL_MS) {
                onState("FULL-SIZE BURST ${burst.views.size}/${burst.target}")
                return
            }
            abortFullSizeBurst(burst, null)
        }
        val photo = photoStream
        val merging = fullSizeMerges.get()
        val queued = if (photo != null && merging > 0) {
            fullSizeQueuePlan(photo, outputFormat, merging) ?: run {
                onState("QUEUE FULL • $merging MERGING")
                return
            }
        } else null
        val fullSizeFrames = queued?.frames ?: fullSizeBurstFrames(outputFormat)
        if (photo != null && fullSizeFrames >= 2) {
            if (!beginCapture(outputFormat, requiredSaveSlots = 1, orientationSnapshot = orientationSnapshot)) return
            if (merging == 0) fullSizeIdleBytes = FullSizeBurstQueue.residentBytes()
            fullSizeBurst = FullSizeBurst(photo, fullSizeFrames, outputFormat, orientationSnapshot,
                activeOutputOrientation,
                mfsrSettings, activeJpegOutputSettings,
                mergedRgbDevelopment(activeCaptureExposureMode, activeJpegOutputSettings, activeDenoiseSettings),
                lifecycleGeneration,
                residentFrames = queued?.residentFrames ?: 0)
            Log.i(LOG_TAG, "Full-size ${mfsrSettings.label} burst: $fullSizeFrames stills" +
                (queued?.let { " (queued behind $merging, ${it.residentFrames} in memory)" } ?: ""))
            captureFrames(1, captureAlreadyStarted = true)
            return
        }
        // ZSL purity: when ZSL is requested and usable, reserve the full burst
        // up front. A 30-frame burst needs 30 slots; checking only 1 would lock
        // the shutter, spin the 3s recovery wait with no capacity, then degrade
        // to a single that further delays the rearm. With the full reservation,
        // a busy queue fails fast with QUEUE FULL and the shutter stays free.
        if (zslUsable() && !xiaomiFullResRawActive && !needsFreshStillForHold) {
            val need = zslSelectedFrameCount(outputFormat)
            // HDR+ merges to one artifact: reserve one slot, not the burst.
            // Future SR hook: include SR in the merge-to-one slot accounting.
            val needSlots = ZslPolicy.availabilitySlotCountFor(
                hdrPlusSettings,
                fittingFrameCount(), outputFormat, mfsrSettings
            )
            if (!beginCapture(outputFormat, requiredSaveSlots = needSlots, orientationSnapshot = orientationSnapshot)) return
            // Future SR hook: SR branch here (full consistent ring, no top-up
            // mixing; "SELECTING RAW SR" / "SR QUEUED" + SR BUSY gate above).
            if (hdrPlusSettings.enabled || mfsrSettings.enabled) {
                // Both mergers need a consistent ring; no per-frame top-up saving.
                if (rawZslStreaming) {
                    onState("SELECTING ${if (mfsrSettings.enabled) mfsrSettings.label else "HDR+"}")
                    // LK-R middle reference: select half a burst after the press, so the
                    // burst straddles it and the reference is the pressed moment.
                    val fullCentreDelayMs = if (activeMfsrSettings.enabled &&
                        activeMfsrSettings.engine == MfsrEngine.LKR && activeMfsrSettings.lkrMiddleReference) {
                        val result = latestPreviewResult
                        val frameNs = maxOf(
                            result?.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L,
                            result?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                        ).takeIf { it > 0L } ?: 33_333_333L
                        ZslPolicy.centredTakeDelayMs(need, frameNs, ZSL_CENTRED_TAKE_MAX_DELAY_MS)
                    } else 0L
                    // Reaction latency moves the wanted reference back: wait that much
                    // less, and only the part the wait cannot absorb shifts the take.
                    val latencyMs = zslReactionLatencyMs.toLong()
                    val centreDelayMs = (fullCentreDelayMs - latencyMs).coerceAtLeast(0L)
                    val takeLatencyMs = (latencyMs - fullCentreDelayMs).coerceAtLeast(0L)
                    if (centreDelayMs > 0L) {
                        val shot = captureSequence.get()
                        val generation = lifecycleGeneration
                        Log.i(LOG_TAG, "ZSL centred take: selecting $need frames ${centreDelayMs}ms after the press")
                        cameraHandler.postDelayed({
                            if (!isCurrent(generation) || shot != captureSequence.get() || !captureInProgress.get()) {
                                return@postDelayed
                            }
                            if (selectAndSaveRawZsl(SystemClock.elapsedRealtimeNanos(), lastPreviewSensorTimestamp,
                                    latencyMs = takeLatencyMs)) {
                                return@postDelayed
                            }
                            retryZslSelectionUntil(SystemClock.elapsedRealtime() + ZSL_RECOVERY_WAIT_MS)
                        }, centreDelayMs)
                        return
                    }
                    if (selectAndSaveRawZsl(pressElapsedNanos, sensorCutoffSnapshot, latencyMs = takeLatencyMs)) return
                    val deadlineMs = SystemClock.elapsedRealtime() + ZSL_RECOVERY_WAIT_MS
                    retryZslSelectionUntil(deadlineMs)
                } else {
                    onState("${if (mfsrSettings.enabled) mfsrSettings.label else "HDR+"} QUEUED")
                    val deadlineMs = SystemClock.elapsedRealtime() + ZSL_RECOVERY_WAIT_MS
                    retryZslSelectionUntil(deadlineMs)
                }
                return
            }
            if (zslHybridTopupEnabled) {
                if (!selectAndSaveRawZsl(pressElapsedNanos, sensorCutoffSnapshot, forceTopup = true)) {
                    startTopupBurst(emptyList(), need)
                }
                return
            }
            if (rawZslStreaming) {
                onState("SELECTING RAW ZSL")
                if (selectAndSaveRawZsl(pressElapsedNanos, sensorCutoffSnapshot)) return
                val deadlineMs = SystemClock.elapsedRealtime() + ZSL_RECOVERY_WAIT_MS
                retryZslSelectionUntil(deadlineMs)
            } else {
                // ZSL wanted but the ring is warming or re-arming after saves:
                // wait for recovery instead of degrading to a forward single.
                // Never falls back to single; releases with NOT READY on timeout.
                onState("ZSL QUEUED")
                Log.i(
                    LOG_TAG,
                    "ZSL not streaming at shutter (saves=${pendingSaveCount.get()} " +
                        "buffered=${rawZslBuffer?.size ?: 0}/$rawZslCapacity need=$need); waiting for ring"
                )
                val deadlineMs = SystemClock.elapsedRealtime() + ZSL_RECOVERY_WAIT_MS
                retryZslSelectionUntil(deadlineMs)
            }
        } else {
            if (!beginCapture(outputFormat, requiredSaveSlots = 1, orientationSnapshot = orientationSnapshot)) return
            if (!fullSizeStills && (activeHdrPlusSettings.enabled || activeMfsrSettings.enabled)) {
                val count = nightBurstFrames(zslSelectedFrameCount(outputFormat))
                if (!photoMergeFitsReader(count)) {
                    finishCapture("MERGE UNAVAILABLE: RAW buffer capacity")
                    return
                }
                activePhotoMerge = true
                captureFrames(count, captureAlreadyStarted = true)
            } else {
                captureFrames(1, captureAlreadyStarted = true)
            }
        }
    }

    /**
     * Full-size lenses (vivo X200 / X300 Ultra, OPPO X9 Ultra H lenses, POCO F7 H1x) give one still per request. With a
     * merge engine on, the shutter takes N of them one after another and merges them (LK-R on any block, Quad stills
     * on their own samples; classic MFSR on Bayer frames): [FullSizeBurst]. Off (no full-size lens, merge off, HDR+)
     * = the single still as before.
     */
    private class FullSizeBurst(
        val photo: DeviceLensProfiles.Photo, val target: Int, val outputFormat: CaptureFormat,
        /** Device degrees at the press (for the next still's request) and the EXIF code the DNG / JPEG need. */
        val orientation: Int, val exifOrientation: Int,
        val mfsr: MfsrSettings, val jpeg: JpegOutputSettings, val development: RawDevelopmentSettings, val generation: Int,
        /** > 0: taken while earlier bursts merge; stills go to storage, at most this many copies in memory. */
        val residentFrames: Int,
    ) {
        val views = ArrayList<FullSizeFrame>()
        val metadata = ArrayList<RawFrameMetadata>()
        val captureTime = System.currentTimeMillis()
        var lastProgressMs = SystemClock.elapsedRealtime()
        /** All frames in one photo session; not while stills must wait for storage. */
        val inSession: Boolean get() = photo.burstInSession && residentFrames == 0
    }
    private var fullSizeBurst: FullSizeBurst? = null
    /** Full-size stills are copied one by one, so the viewfinder's buffer limit does not count here. */
    private fun fullSizeFrameChoice(outputFormat: CaptureFormat): Int = ZslPolicy.zslSelectedFrameCountFor(
        hdrPlusSettings, rawZslFrameCount, outputFormat, mfsrSettings).coerceIn(2, FULL_SIZE_BURST_MAX)
    /** Full-size bursts merging or waiting for it; they hold no camera buffers. */
    private val fullSizeMerges = AtomicInteger(0)
    /** Camera thread: process memory before the first of the running bursts, and the largest merge among them. */
    private var fullSizeIdleBytes = 0L
    private var fullSizeMergeBytes = 0L

    private fun fullSizeMergeWanted(): Boolean = mfsrSettings.enabled && mfsrSettings.engine == MfsrEngine.LKR &&
        !hdrPlusSettings.enabled

    private fun fullSizePixels(photo: DeviceLensProfiles.Photo): Long =
        photo.width.toLong() * photo.height / (if (photo.block == 4 || photo.packedHalf || photo.cornerHalf) 4 else 1)

    /** A press while [merging] bursts merge: frames 0 = single still, null = not enough memory or storage now. */
    private fun fullSizeQueuePlan(
        photo: DeviceLensProfiles.Photo, outputFormat: CaptureFormat, merging: Int
    ): FullSizeBurstQueue.Plan? {
        val headroom = MergeMemoryBudget.systemHeadroomBytes(context) ?: return null
        val runHeadroom = MergeMemoryBudget.mergeRunHeadroomBytes(context) ?: return null
        val px = fullSizePixels(photo)
        val resident = FullSizeBurstQueue.residentBytes()
        val footprint = if (resident > 0 && fullSizeIdleBytes > 0) (resident - fullSizeIdleBytes).coerceAtLeast(0) else 0L
        val plan = if (!fullSizeMergeWanted() || photo.samsungShot) {
            val free = FullSizeBurstQueue.freeBeside(runHeadroom, fullSizeMergeBytes, footprint)
            FullSizeBurstQueue.Plan(0, 0).takeIf { free >= FullSizeBurstQueue.copyBytes(px) }
        } else FullSizeBurstQueue.plan(merging, headroom, runHeadroom, fullSizeMergeBytes, footprint, px,
            photo.block == 2, fullSizeFrameChoice(outputFormat))
            ?.takeIf { context.cacheDir.usableSpace >=
                FullSizeBurstQueue.copyBytes(px) * it.frames + FullSizeBurstQueue.MIN_FREE_STORAGE }
        Log.i(LOG_TAG, "Full-size queue: merging=$merging headroom=${headroom shr 20}MB run=${runHeadroom shr 20}MB " +
            "merge=${fullSizeMergeBytes shr 20}MB allocated=${footprint shr 20}MB " +
            "storage=${context.cacheDir.usableSpace shr 20}MB -> ${plan ?: "full"}")
        return plan
    }

    /**
     * Stills for a full-size merge burst at this press, 0 = single still. Bounded by free memory.
     * LK-R merges at full size on any block (its own samples on Quad); classic MFSR joins it on
     * already-Bayer full-size frames (POCO F7 H1x) through the decoded-merge engine. HDR+ keeps
     * single stills on full-size lenses: its live tail needs Camera2 Images, and full-size stills
     * arrive as app-owned copies with no Image left.
     */
    private fun fullSizeBurstFrames(outputFormat: CaptureFormat): Int {
        val photo = photoStream ?: return 0
        // Each photo is a session of its own of about 2 s, and only single ones are proven.
        if (photo.samsungShot) return 0
        val classicMfsr = !fullSizeMergeWanted() && mfsrSettings.enabled &&
            mfsrSettings.engine != MfsrEngine.LKR &&
            !hdrPlusSettings.enabled && photo.block == 1
        if (!fullSizeMergeWanted() && !classicMfsr) {
            Log.i(LOG_TAG, "Full-size merge burst off: merge=${mfsrSettings.enabled} engine=${mfsrSettings.engine} " +
                "hdrPlus=${hdrPlusSettings.enabled} block=${photo.block} -> single still")
            return 0
        }
        val wanted = fullSizeFrameChoice(outputFormat)
        val headroom = MergeMemoryBudget.systemHeadroomBytes(context) ?: return wanted
        val fits = FullSizeBurstQueue.frames(headroom, fullSizePixels(photo), photo.block == 2)
        if (fits < 2) Log.w(LOG_TAG, "Full-size LK-R burst: memory for $fits frames; single still")
        return if (fits < 2) 0 else minOf(wanted, fits)
    }

    /** One still of [burst] is in (camera thread): keep it, then take the next or merge. */
    private fun collectFullSizeBurstFrame(burst: FullSizeBurst, view: RawImageView, result: TotalCaptureResult) {
        val c = characteristics
        val meta = try {
            RawFrameMetadataFactory.capture(selectedCameraId ?: "unknown", view, requireNotNull(c), result, burst.exifOrientation,
                levelOverrides = burst.photo.levelsOf(dngMetadataOverrides(selectedCameraId)),
                vendorFullResolution = true, boundPhysicalId = activePhysicalCameraId,
                cfaOverride = burst.photo.colourOrder, wbNeutralOverride = wbNeutralOverride, wbGainsOverride = wbGainsOverride,
                ownSession = burst.photo.separateSession)
        } catch (failure: Exception) {
            Log.e(LOG_TAG, "Full-size burst metadata failed", failure)
            FullSizeRaw.free(view)
            abortFullSizeBurst(burst, "FULL-SIZE BURST ERROR")
            return
        }
        burst.views += FullSizeFrame(view).also { if (burst.residentFrames > 0) it.spill(context.cacheDir) }
        burst.metadata += meta
        burst.lastProgressMs = SystemClock.elapsedRealtime()
        val n = burst.views.size
        Log.i(LOG_TAG, "Full-size ${burst.mfsr.label} burst: still $n/${burst.target} ${view.width}x${view.height} quad=${view.quadBayer}")
        onState("FULL-SIZE BURST $n/${burst.target}")
        if (n >= burst.target) {
            fullSizeBurst = null
            mergeFullSizeBurst(burst)
            return
        }
        // [captureFullSizePhoto] chained the rest of the burst in this session; [endFullSizePhoto] ends a broken one.
        if (burst.inSession) return
        // The still's own capture finishes first (photo session restored); then the next one.
        fun next() {
            if (fullSizeBurst !== burst) return
            if (!isCurrent(burst.generation) || !running || destroyed) { abortFullSizeBurst(burst, null); return }
            if (SystemClock.elapsedRealtime() - burst.lastProgressMs > FULL_SIZE_BURST_STALL_MS) {
                abortFullSizeBurst(burst, "FULL-SIZE BURST STALLED"); return
            }
            if (captureInProgress.get() || photoBusy) { cameraHandler.postDelayed(::next, 30); return }
            if (burst.residentFrames > 0 && burst.views.count { it.spilling } >= burst.residentFrames) {
                cameraHandler.postDelayed(::next, 10); return
            }
            captureFullSizePhoto(burst.photo, false, burst.outputFormat, burst.orientation)
            if (!captureInProgress.get()) cameraHandler.postDelayed(::next, 200)   // not admitted yet: retry
        }
        cameraHandler.post(::next)
    }

    /** Ends [burst] early: 2+ stills still merge, fewer are dropped. */
    private fun abortFullSizeBurst(burst: FullSizeBurst, message: String?) {
        if (fullSizeBurst === burst) fullSizeBurst = null
        if (burst.inSession && photoBusy) {
            // Its other frames would be saved as single photos.
            stillChain.clear()
            val shot = captureSequence.get()
            cameraHandler.post { if (photoBusy && shot == captureSequence.get()) finishCapture() }
        }
        if (burst.views.size >= 2 && isCurrent(burst.generation)) {
            Log.w(LOG_TAG, "Full-size LK-R burst ended at ${burst.views.size}/${burst.target}: ${message ?: "closed"}; merging those")
            mergeFullSizeBurst(burst)
            return
        }
        burst.views.forEach(FullSizeFrame::free)
        burst.views.clear()
        if (message != null) onState(message)
    }

    /** LK-R over the collected stills (Quad: the sensor's own samples + a Quad remosaic as view), then DNG / JPEG. */
    private fun mergeFullSizeBurst(burst: FullSizeBurst) {
        beginPendingSave()
        // The stills are app-owned copies: no reader slot, so the shutter opens again while this waits and merges.
        pendingMergeCount.incrementAndGet()
        val waiting = fullSizeMerges.getAndIncrement()
        fullSizeMergeBytes = maxOf(if (waiting > 0) fullSizeMergeBytes else 0L, FullSizeBurstQueue.mergeBytes(
            fullSizePixels(burst.photo), burst.photo.block == 2, burst.views.size))
        if (burst.outputFormat.includesJpeg) beginJpegProcessing()
        val saveGeneration = lifecycleGeneration
        fun report(message: String) = cameraHandler.post { if (isCurrent(saveGeneration)) onState(message) }
        val views = ArrayList<RawImageView>()
        // Runs once after the merge, or when the queue refuses it.
        val owner = AutoCloseable {
            views.forEach(PhotoBinning::free)
            burst.views.forEach(FullSizeFrame::free)
            if (burst.outputFormat.includesJpeg) endJpegProcessing()
            endPendingSave()
            fullSizeMerges.decrementAndGet()
            cameraHandler.post {
                pendingMergeCount.decrementAndGet()
                closeRetiredRawReaders()
                if (running && !destroyed) {
                    refreshCaptureAvailability()
                    resumeRawZslIfIdle()
                    publishRawZslStatus()
                }
            }
        }
        val engineLabel = burst.mfsr.label
        if (waiting > 0) report("$engineLabel QUEUED • $waiting AHEAD")
        // The serial writer, as ring merges: LK-R keeps its settings in native globals, so merges must not overlap.
        val job = mergeJob(owner) {
            try {
                MergeCancel.check()
                report("$engineLabel MERGING ${burst.views.size} FULL-SIZE")
                val stills = burst.views.map { it.load() }
                val first = stills[0]
                val m = burst.mfsr
                val merged = if (m.engine == MfsrEngine.LKR) {
                    val quad = first.quadBayer
                    val order = burst.photo.colourOrder ?: burst.metadata[0].cfaPattern?.ordinal ?: 0
                    val levels = burst.metadata[0].normalizationOrNull()
                    if (quad) for (v in stills) views += QuadCrop.remosaic(v, order,
                        levelBlack = levels?.blackLevels?.average()?.toFloat() ?: -1f,
                        levelWhite = levels?.whiteLevel?.toFloat() ?: 0f) ?: error("Quad remosaic failed")
                    // The merge is linear RGB: no Quad mosaic left for the develop / DNG tail.
                    val meta = burst.metadata[0].withoutQuadMosaic()
                    val norm = OfflineBurstMetadata.normalizationFor(meta)
                    val settings = LkrMerge.Settings(npuDenoise = m.lkrNpuDenoise, noPrior = m.lkrNoPrior,
                        highlightRecovery = m.lkrHighlightRecovery, denoiseStrength = m.lkrDenoiseStrength,
                        dctPrior = m.lkrDctPrior, tuning = LkrTuning.overrides(context), blockCfa = m.lkrBlockCfa)
                    AdpfHint.boosted(context) {
                        if (quad) LkrMerge.mergeBlockFrames(context, views.map { it.buffer!! }, stills.map { it.buffer!! },
                            2, first.width, first.height, norm, meta, settings)
                        else LkrMerge.mergeBayerFrames(context, stills.map { it.buffer!! }, first.width, first.height,
                            first.rowStride, norm, meta, settings)
                    } ?: error("LK-R merge failed")
                } else {
                    // MFSR v2 over the collected Bayer copies (POCO F7 H1x), as the offline-take path does. The burst
                    // gate only admits block-1 lenses here, so no Quad remosaic belongs on this path.
                    require(!first.quadBayer) { "MFSR v2 full-size burst is for Bayer frames only" }
                    val offline = stills.mapIndexed { index, view ->
                        val meta = burst.metadata[index]
                        OfflineBurstFrame(
                            pixels = view.buffer!!.duplicate(),
                            width = view.width, height = view.height, rowStride = view.rowStride,
                            timestampNanos = meta.timestampNanos,
                            exposureNanos = meta.exposureTimeNanos ?: 0L,
                            sensitivityIso = meta.sensitivityIso ?: 0,
                            metadata = meta.withoutQuadMosaic(),
                            normalization = OfflineBurstMetadata.normalizationFor(meta)
                        )
                    }
                    val prepared = MfsrMerge.prepareDecoded(offline) ?: error("MFSR v2 prepare failed")
                    AdpfHint.boosted(context) { MfsrMerge.mergeDecoded(context, prepared, m) }
                        ?: error("MFSR v2 merge failed")
                }
                views.forEach(PhotoBinning::free); views.clear()
                burst.views.forEach(FullSizeFrame::free)
                try {
                    val out = LkrMergeOutput.save(context, merged, m, burst.metadata,
                        if (m.engine == MfsrEngine.LKR) "first full-size still" else "sharpest full-size still",
                        burst.outputFormat, burst.jpeg, burst.development, burst.captureTime,
                        m.usedFor(merged).mergeFileSuffix(),
                        provenanceEngine = m.engine)
                    Log.i(LOG_TAG, "Full-size $engineLabel burst saved: ${out.joinToString()} (${merged.width}x${merged.height}, merge ${merged.mergeMs} ms)")
                    val wanted = (if (burst.outputFormat.includesDng) 1 else 0) + (if (burst.outputFormat.includesJpeg) 1 else 0)
                    report(if (out.size < wanted) "$engineLabel DNG SAVED, JPEG FAILED"
                        else "$engineLabel MERGED • ${merged.width * merged.height / 1_000_000} MP")
                } finally { merged.release() }
            } catch (_: MergeCancel.Cancelled) {
                report("$engineLabel CANCELLED")
            } catch (failure: Throwable) {
                Log.e(LOG_TAG, "Full-size $engineLabel burst merge failed", failure)
                report("$engineLabel ERROR • FULL-SIZE MERGE")
            }
        }
        try { writer.execute(job) } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun()
            report("QUEUE FULL")
        }
    }

    private fun hasMergeCapacity(outputFormat: CaptureFormat): Boolean =
        CaptureQueueCapacity.acceptsMerge(pendingMergeCount.get(), pendingFrameSaveCount.get(),
            zslSelectedFrameCount(outputFormat), rawReaderMaxImages,
            SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS,
            maxJobs = mergeQueueLimit(zslSelectedFrameCount(outputFormat)))

    /** RAM-derived merge queue depth ([MergeMemoryBudget.mergeQueueLimit]). */
    private fun mergeQueueLimit(frames: Int): Int {
        val pending = pendingMergeCount.get()
        if (pending == 0) return 1 // idle: always admit; skip the memory query
        val reader = rawReader ?: return MergeMemoryBudget.FALLBACK_MERGE_QUEUE
        val px = reader.width.toLong() * reader.height
        // LK-R Full 2x outputs 4x the pixels (LkrMerge: FULL_2X, or full-res at 1x zoom).
        val outputScale = lkrOutputScale(mfsrSettings)
        // keepSourceBurst saves from the camera buffers, so those bursts cannot wait on disk.
        return burstQueueLimit(reader, pending, frames, MergeMemoryBudget.mergeWorkingSetBytes(px, frames, outputScale),
            maySpool = !(if (mfsrSettings.enabled) mfsrSettings.keepSourceBurst else hdrPlusSettings.keepSourceBurst))
    }

    /** Bursts of [frames] that may be in flight with [workingSet] bytes kept free: in RAM, then on disk ([MergeSpool]). */
    private fun burstQueueLimit(reader: ImageReader, pending: Int, frames: Int, workingSet: Long, maySpool: Boolean): Int {
        val px = reader.width.toLong() * reader.height
        val packed = PackedRawFormat.ofInt(reader.imageFormat)
        val bits = packed?.bitsPerPixel ?: 16
        val headroom = MergeMemoryBudget.systemHeadroomBytes(context)
        val inUse = headroom?.let { MergeMemoryInUse.bytes(it, workingSet) } ?: 0L
        val ramLimit = MergeMemoryBudget.mergeQueueLimit(headroom, pending, px, frames, inUse, workingSet, bits)
        val limit = MergeSpool.queueLimit(ramLimit, pending) {
            maySpool && VfCpuNeon.available &&
                (packed != null || reader.imageFormat == android.graphics.ImageFormat.RAW_SENSOR) &&
                MergeSpool.fits(context, MergeMemoryBudget.stagedBurstBytes(px, frames, bits))
        }
        if (limit != lastMergeQueueLimit) {
            lastMergeQueueLimit = limit
            Log.i(LOG_TAG, "burst queue limit $limit (in flight $pending, ${frames}x${px / 1_000_000}MP $bits bit, " +
                "running job holds ${MergeMemoryBudget.mb(inUse.toDouble())}MB, ${MergeMemoryBudget.describeSystem(context)})")
        }
        return limit
    }

    /** Free memory once the running merge has ended (it holds [workingSet] at most); null = unknown. */
    private fun projectedHeadroomBytes(workingSet: Long): Long? = MergeMemoryBudget.systemHeadroomBytes(context)
        ?.let { it + MergeMemoryInUse.bytes(it, workingSet) }

    /** A merge job whose memory use is measured ([MergeMemoryInUse]) while it runs. */
    private fun mergeJob(owner: AutoCloseable, work: () -> Unit) =
        MergeCancel.job(owner, { MergeMemoryInUse.during(context, work) }) { held, run -> OwnedCaptureJob(held, run) }

    /** A burst's camera buffers are free again (any thread): reopen the shutter and refill the ring. */
    private fun onCameraBuffersReturned(frames: Int) {
        cameraHandler.post {
            pendingFrameSaveCount.addAndGet(-frames)
            closeRetiredRawReaders()
            refreshCaptureAvailability()
            resumeRawZslIfIdle()
        }
    }
    @Volatile private var lastMergeQueueLimit = -1

    private fun lkrOutputScale(settings: MfsrSettings): Int =
        if (settings.enabled && settings.engine == MfsrEngine.LKR &&
            (settings.lkrZoom == LkrZoom.FULL_2X || (settings.lkrFullRes && settings.lkrZoom == LkrZoom.X1))) 2 else 1

    private fun photoMergeFitsReader(count: Int): Boolean = CaptureQueueCapacity.accepts(
        pendingFrameSaveCount.get(), count, MAX_ZSL_FRAMES,
        rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS)

    /**
     * Retries a ZSL selection until [deadlineMs]. Every tick uses a fresh cutoff
     * (now), because this loop exists to cover ring refill happening after the
     * press: post-press frames would carry negative ages against a press-time
     * cutoff and be rejected forever. The initial attempt with the true
     * press-time cutoff happens in beginSingleCapture before this loop starts.
     *
     * With hybrid top-up ON the loop always ends in a capture: ~1s of
     * consecutive empty takes escalates to a pure forward burst (empty
     * holdout). NOT READY only survives with the toggle
     * OFF. [emptyStreak] counts those consecutive empties.
     */
    private fun retryZslSelectionUntil(
        deadlineMs: Long,
        restartAttempted: Boolean = false,
        emptyStreak: Int = 0,
        lastRingSize: Int = -1,
        ringStallTicks: Int = 0
    ) {
        // A merge must never fall through to saving an unmerged top-up burst.
        val allowTopup = zslHybridTopupEnabled &&
            !activeHdrPlusSettings.enabled && !activeMfsrSettings.enabled
        val shot = captureSequence.get()
        val generation = lifecycleGeneration
        cameraHandler.postDelayed({
            if (!isCurrent(generation) || shot != captureSequence.get() || !captureInProgress.get()) return@postDelayed
            if (rawZslDisabledForSession && allowTopup) {
                Log.w(
                    LOG_TAG,
                    "ZSL disabled for session (${rawZslFallbackDetail ?: "unknown"}); " +
                        "falling back to single capture"
                )
                startTopupBurst(emptyList(), zslSelectedFrameCount(activeCaptureFormat))
                return@postDelayed
            }
            // Per-shot recovery: the stream may be down
            // from a transient outage whose cooldown has expired. Every press
            // re-attempts the ZSL stream once instead of wedging until reopen.
            // Restarting alongside save-held Images would re-wedge the gralloc
            // queue, so the restart is allowed only when a full ring plus the
            // remaining saves provably fit maxImages (same headroom rule as the
            // reader sizing); otherwise the wait rides out the drain and the
            // save completions rearm via resumeRawZslIfIdle.
            var restartDone = restartAttempted
            if (!rawZslStreaming && !restartAttempted && !isRawZslBlocked() &&
                zslRestartFitsReader()
            ) {
                Log.i(LOG_TAG, "ZSL stream down at shutter; attempting per-shot restart")
                updateRepeatingRequest(allowRawZsl = true)
                restartDone = true
            }
            // Refresh the cutoff every tick: the retry exists to cover ring
            // refill AFTER the press (restart, rearm), and frames completing
            // after a stale press-time cutoff carry negative ages that the
            // eligibility filter would reject forever — observed as an
            // eternal empty selection on a filling ring (buffered 3/8, never
            // eligible) ending in ZSL NOT READY.
            val tickElapsedNanos = SystemClock.elapsedRealtimeNanos()
            val tickSensorCutoff = lastPreviewSensorTimestamp
            if (selectAndSaveRawZsl(tickElapsedNanos, tickSensorCutoff)) return@postDelayed
            // Merge liveness: a merge needs the full ring and never tops up, so a
            // ring that stops growing (stream delivering nothing, or frames held
            // but never eligible) would end in ZSL NOT READY. Seen on a Moto
            // main lens in low light (16 fps): every press NOT READY. ~1s with
            // no ring growth -> a forward merge burst, like the non-ZSL path.
            val ringSize = rawZslBuffer?.size ?: 0
            val nextStallTicks = if (ringSize > lastRingSize) 0 else ringStallTicks + 1
            val merging = activeHdrPlusSettings.enabled || activeMfsrSettings.enabled
            if (merging && (nextStallTicks >= EMPTY_TOPUP_ESCALATION_TICKS ||
                    SystemClock.elapsedRealtime() >= deadlineMs)) {
                if (startForwardMergeFallback(
                        "ring stalled buffered=$ringSize/$rawZslCapacity streaming=$rawZslStreaming " +
                            "realtime=$rawZslRealtimeTimestamps")) return@postDelayed
            }
            // Empty-ring escalation (P0 liveness): a ring that yields nothing
            // for ~1s is not going to refill (wedged HAL, dead stream), so fire
            // the full burst forward instead of riding out the whole deadline
            // into NOT READY. Capacity was reserved up front, so slots exist.
            val nextEmptyStreak = if (lastZslTakeSize == 0) emptyStreak + 1 else 0
            if (nextEmptyStreak >= EMPTY_TOPUP_ESCALATION_TICKS && allowTopup) {
                Log.i(LOG_TAG, "ZSL ring empty for ~1s; escalating to forward burst")
                if (selectAndSaveRawZsl(tickElapsedNanos, tickSensorCutoff, forceTopup = true)) {
                    return@postDelayed
                }
            }
            if (SystemClock.elapsedRealtime() >= deadlineMs) {
                // ZSL purity: never degrade to a forward single on timeout.
                // A timeout single would add queue pressure, flush/abort the
                // session (Xiaomi code-3 errors) and push the rearm even later.
                // With top-up ON this line is nearly unreachable (empty-ring
                // escalation fires first); reaching it means the session is
                // sick, so count it toward rebuild like any dead chain.
                Log.w(LOG_TAG, "ZSL ring did not recover in time; releasing (no single fallback)")
                if (allowTopup) {
                    startTopupBurst(emptyList(), zslSelectedFrameCount(activeCaptureFormat))
                    return@postDelayed
                }
                finishCapture("ZSL NOT READY")
                noteChainDeadAndMaybeRecover()
                return@postDelayed
            }
            retryZslSelectionUntil(deadlineMs, restartDone, nextEmptyStreak, ringSize, nextStallTicks)
        }, ZSL_SELECTION_WAIT_MS)
    }

    /**
     * HDR+/MFSR shot whose ZSL ring cannot deliver: drop the stalled ring and
     * capture the merge burst forward (same path as a session without ZSL).
     * False when the reader cannot host the burst; the caller keeps waiting.
     */
    private fun startForwardMergeFallback(reason: String): Boolean {
        val count = zslSelectedFrameCount(activeCaptureFormat)
        clearRawZslBuffer()
        if (!photoMergeFitsReader(count)) return false
        Log.w(LOG_TAG, "ZSL merge take impossible ($reason); forward merge burst of $count")
        activePhotoMerge = true
        captureFrames(count, captureAlreadyStarted = true)
        return true
    }

    /**
     * True when restarting the ZSL stream right now provably fits the reader:
     * held saves + a full ring + pairing window + transition slack stay within
     * maxImages. Guards the per-shot restart against re-creating the overflow
     * storms that the cooldown just parked.
     */
    private fun zslRestartFitsReader(): Boolean = CaptureQueueCapacity.ringFits(
        pendingFrameSaveCount.get(), rawZslCapacity, rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS
    )

    private fun zslSelectedFrameCount(outputFormat: CaptureFormat): Int =
        ZslPolicy.zslSelectedFrameCountFor(
            hdrPlusSettings,
            fittingFrameCount(), outputFormat, mfsrSettings
        )

    /** The chosen number of frames, or what a phone with a buffer limit ([readerCap]) can hold: more would keep the shutter off for good. */
    private fun fittingFrameCount(): Int =
        minOf(rawZslFrameCount, SessionStreamSelection.frameLimit(readerCap, zslUsable()))

    /** ZSL is chosen and the phone's buffer limit leaves room for its ring; without one the frames are taken after the press. */
    private fun zslUsable(): Boolean = rawZslRequested && SessionStreamSelection.ringPossible(readerCap)

    private fun beginCapture(
        outputFormat: CaptureFormat,
        requiredSaveSlots: Int,
        orientationSnapshot: Int = deviceOrientationDegrees
    ): Boolean {
        if (captureInProgress.get() || rawPreviewUnavailable) return false
        if (exposureHoldRequested && !exposureHoldConfirmed) {
            onState("WAITING FOR AE LOCK")
            return false
        }
        if (!hasProcessingCapacity(requiredSaveSlots, outputFormat) ||
            (!fullSizeStills && (hdrPlusSettings.enabled || mfsrSettings.enabled) && !hasMergeCapacity(outputFormat))) {
            onState("QUEUE FULL")
            refreshCaptureAvailability()
            return false
        }
        if (!running || !captureInProgress.compareAndSet(false, true)) {
            if (captureInProgress.get()) onState("CAPTURE IN PROGRESS")
            return false
        }
        // Every capture starts unproven: dead-chain accounting (session rebuild
        // after consecutive zero-pair captures) keys off pairs produced by THIS
        // press, never a previous one.
        captureSequence.incrementAndGet()
        stillRetakes = 0
        mergePauseToken.set(LkrMerge.beginShot())
        onPhotoCaptureAccepted?.invoke()
        chainPairedAny = false
        onCaptureEnabled(false)
        activeCaptureFormat = outputFormat
        activeOutputOrientation = dngOrientation(characteristics, orientationSnapshot)
        Log.i(
            LOG_TAG,
            "Capture orientation frozen device=$orientationSnapshot exif=$activeOutputOrientation"
        )
        activeCaptureExposureMode = captureExposureMode
        activeAdaptiveExposure = SharedAdaptiveExposure()
        synchronized(photoModeLock) {
            activeJpegOutputSettings = modeOutputSettings(jpegOutputSettings)
            activeMfsrSettings = rawReader?.let { reader ->
                MfsrSettings.clampSuperResolutionForRaw(mfsrSettings, reader.width.toLong() * reader.height)
            } ?: mfsrSettings
        }
        activeJxlOutputSettings = jxlOutputSettings
        activeDevelopedFormat = developedFormat
        activeDenoiseSettings = denoiseSettings
        activeHdrPlusSettings = hdrPlusSettings
        return true
    }

    private fun selectAndSaveRawZsl(
        pressElapsedNanos: Long,
        sensorCutoffSnapshot: Long,
        forceTopup: Boolean = false,
        latencyMs: Long = zslReactionLatencyMs.toLong()
    ): Boolean {
        val latencyNanos = latencyMs * 1_000_000L
        val cutoff = if (rawZslRealtimeTimestamps) pressElapsedNanos else sensorCutoffSnapshot
        if (cutoff == Long.MIN_VALUE) {
            lastZslTakeSize = -1
            return false
        }
        val selectedFrameCount = zslSelectedFrameCount(activeCaptureFormat)
        // ZSL sharp merge to one artifact: same full-ring discipline as
        // HDR+ below (sharpest-first native-resolve SR merge, linear DNG
        // + JPEG out). Mutual exclusivity with HDR+ is enforced at the
        // settings layer; this branch wins when both somehow engage.
        if (activeMfsrSettings.enabled) {
            return takeFullRingForMerge(cutoff, selectedFrameCount, activeMfsrSettings.label, ::saveMfsrMerge, latencyNanos,
                lkrHdr = activeMfsrSettings.engine == MfsrEngine.LKR)
        }
        // HDR+ merges to one artifact: same full-ring discipline as SR.
        if (activeHdrPlusSettings.enabled) {
            return takeFullRingForMerge(cutoff, selectedFrameCount, "HDR+", ::saveHdrPlusMerge, latencyNanos)
        }
        // A ZSL request saves the configured selection as one logical capture. Do not remove
        // frames from the ring unless all of them fit in the bounded development queue.
        val requiredSaveSlots = selectedFrameCount
        if (!hasProcessingCapacity(requiredSaveSlots, activeCaptureFormat)) {
            onState("ZSL QUEUED")
            lastZslTakeSize = -1
            return false
        }
        // PhotonCamera partial take: use whatever the ring holds instead of
        // all-or-nothing. A full ring saves immediately; a thin ring either tops
        // up with fresh captures (hybrid, below) or keeps waiting for refill.
        // An empty ring with forceTopup fires a pure forward burst: the wait loop escalates here after ~1s of empties so every
        // press ends in DNGs, never NOT READY, while the toggle is ON.
        val selected = rawZslBuffer?.takeForCapture(cutoff, rawZslRealtimeTimestamps,
            selectedFrameCount, zslHybridTopupEnabled, latencyNanos).orEmpty()
        lastZslTakeSize = selected.size
        if (selected.isEmpty()) {
            if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
                Log.d(
                    LOG_TAG,
                    "ZSL selection empty buffered=${rawZslBuffer?.size ?: 0}/$rawZslCapacity " +
                        "need=$selectedFrameCount streaming=$rawZslStreaming " +
                        "saves=${pendingSaveCount.get()}"
                )
            }
            if (forceTopup && zslHybridTopupEnabled) {
                return startTopupBurst(emptyList(), selectedFrameCount)
            }
            return false
        }
        if (selected.size < selectedFrameCount && zslHybridTopupEnabled) {
            return startTopupBurst(selected, selectedFrameCount)
        }
        if (selected.size < selectedFrameCount) return false
        // Taking ownership from the ring does not change the sensor request.
        // Keep the stream and its epoch intact when refill and saves fit together.
        if (!CaptureQueueCapacity.ringFits(pendingFrameSaveCount.get() + selected.size,
                rawZslCapacity, rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS)) {
            updateRepeatingRequest(allowRawZsl = false)
        }
        activeFramesRemaining.set(0)

        saveSelectedZslBurst(selected)
        finishCapture()
        publishRawZslStatus()
        return true
    }

    /**
     * Multi-frame merge take (HDR+, MFSR): one output artifact, so one save
     * slot; the ring must hold the full [count] eligible frames (no partial
     * take, no top-up). Pauses the ring stream when the held frames plus a
     * refill would not fit the reader.
     */
    private fun takeFullRingForMerge(
        cutoff: Long,
        count: Int,
        label: String,
        save: (List<BufferedRawFrame>) -> Unit,
        latencyNanos: Long,
        lkrHdr: Boolean = false
    ): Boolean {
        if (!hasProcessingCapacity(1, activeCaptureFormat)) {
            onState("ZSL QUEUED")
            lastZslTakeSize = -1
            return false
        }
        val selected = rawZslBuffer?.takeBest(cutoff, rawZslRealtimeTimestamps, count, latencyNanos).orEmpty()
        lastZslTakeSize = selected.size
        rawZslBuffer?.lastTakeReport?.let { report ->
            Log.i(LOG_TAG, "$label ZSL take ${selected.size}/$count (newest first): " + report.joinToString(" | "))
        }
        if (selected.isEmpty()) return false
        if (selected.size < count) return false
        if (!CaptureQueueCapacity.ringFits(pendingFrameSaveCount.get() + selected.size,
                rawZslCapacity, rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS)) {
            updateRepeatingRequest(allowRawZsl = false)
        }
        if (lkrHdr && startLkrHdrIfWanted(selected)) return true
        activeFramesRemaining.set(0)
        onState("$label ×${selected.size} • PREPARING")
        save(selected)
        finishCapture()
        publishRawZslStatus()
        return true
    }

    /**
     * Saves one ZSL burst (ring frames, top-up mix, or full ring alike) under a
     * single stem: DNGs/JPEGs plus best-effort gyro sidecars sort together.
     * Every frame is handed to the bounded writer with its own ownership; the
     * caller must already hold any queue capacity the burst needs.
     */
    private fun saveSelectedZslBurst(selected: List<BufferedRawFrame>) {
        if (selected.isEmpty()) return
        onState("SAVING ZSL ×${selected.size}")
        val approximateCount = selected.count { it.metadataApproximate }
        if (approximateCount > 0) {
            Log.w(
                LOG_TAG,
                "ZSL burst holds $approximateCount/${selected.size} frames with approximate " +
                    "metadata (capture-result stall admitted on grace); pixels are exact, " +
                    "AE-dependent tags come from the latest preview result"
            )
        }
        // One shared stem so the burst's DNGs/JPEGs (DCIM/RawLens/<stem>)
        // and gyro CSVs/burst.json sort together. With a granted photo-folder
        // Uri (Settings → General → sidecars) the sidecars land next to the
        // DNGs via SAF; otherwise scoped storage forces the Downloads split
        // (Download/RawLens/<stem>, copied next to the DNGs for import).
        // Gyro windows are snapshotted synchronously here (the motion ring
        // holds ~3s; writer jobs run later), while file names stay
        // deterministic so the sidecar matches whatever actually finishes.
        val stemMillis = System.currentTimeMillis()
        val stem = CaptureFileNames.stem(stemMillis)
        val sidecar = runCatching { snapshotBurstSidecar(selected, stemMillis, stem) }
            .onFailure { Log.w(LOG_TAG, "Could not snapshot burst sidecar", it) }.getOrNull()
        selected.forEachIndexed { index, frame ->
            val suffix = "F%02d".format(index)
            saveRawFrame(frame.image, frame.result, "ZSL ${index + 1}/${selected.size}",
                captureTimeMillis = stemMillis, fileNameSuffix = suffix, subfolder = stem)
        }
        // Snapshot above is camera-thread work; SAF/file I/O must not block RAW delivery.
        if (sidecar != null) {
            beginPendingSave()
            try {
                writer.execute {
                    try { writeZslSidecar(stem, sidecar) } finally { postSaveCompletion() }
                }
            } catch (failure: RejectedExecutionException) {
                Log.w(LOG_TAG, "Sidecar queue rejected; RAW artifacts remain saved", failure)
                postSaveCompletion()
            }
        }
    }

    // Future SR hook: full saveRawSuperResolutionMerge() here (planner
    // admission, GPU Bayer-direct linear merge + merged JPEG, CPU streaming
    // mosaic DNG, reference fallback). Callers: selectAndSaveRawZsl SR branch.
    private fun saveRawSuperResolutionMerge(selected: List<BufferedRawFrame>) {
        selected.forEach { RawImageOwnership.release(it.image) }
    }

    /**
     * [BurstSaveMode.CRAW]: archive the exact merge inputs as
     * `IMG_<ts>_BURST.craw` before the merge consumes them (PhotonCamera's
     * dev `HdrxProcessor` exports its burst archive from the merge frames
     * the same way), then publish via [BurstCrawStore.publishAnywhere].
     * Best-effort beside the photo: a failed encode deletes its footerless
     * partial and a failed publish retains the staged take for the Merges
     * screen; the photo saves either way. Frames are only read here — the
     * calling merge job owns and releases them.
     */
    private fun exportBurstArchiveAlongside(
        frames: List<BufferedRawFrame>,
        characteristics: CameraCharacteristics,
        captureTimeMillis: Long,
        deviceOrientationDegrees: Int,
        boundPhysicalId: String?,
        mergeOrder: List<BufferedRawFrame>,
        extras: BurstExtras
    ) {
        if (frames.size < 2) return
        // Bayer inputs archive as the merge reads them: RAW16, packed (unpacked again, same samples) or
        // binned. A remosaiced Quad copy is not what the sensor saw, so it is skipped.
        if (frames.any { frame ->
            val view = frame.view()
            view.quadBayer || view.cfaBlock != 1 || view.buffer == null ||
                (view.pixelStride != 2 && PackedRawFormat.ofInt(view.format) == null)
        }) {
            Log.i(LOG_TAG, "burst archive skipped: merge inputs are not plain Bayer")
            onState("BURST CRAW NOT SAVED")
            return
        }
        val dir = context.getExternalFilesDir(BurstCrawStore.STAGE_SUBDIR)
            ?: java.io.File(context.filesDir, BurstCrawStore.STAGE_SUBDIR)
        if (!dir.exists() && !dir.mkdirs()) {
            Log.w(LOG_TAG, "burst archive skipped: could not create stage dir")
            onState("BURST CRAW NOT SAVED")
            return
        }
        val file = java.io.File(dir, BurstCrawStore.burstFileName(captureTimeMillis))
        try {
            val stats = BurstCrawStore.writeZslRingToCraw(
                frames, characteristics, rawZslRealtimeTimestamps, file,
                deviceOrientationDegrees, boundPhysicalId, releaseImages = false,
                mergeOrder = mergeOrder, captureTimeMillis = captureTimeMillis,
                motion = extras.motion, hotPixels = extras.hotPixelKey?.let(HotPixelMap::lookup), press = extras.press
            )
            Log.i(
                LOG_TAG,
                "burst archive written ${file.name} frames=${stats.framesWritten} " +
                    "bytes=${stats.fileBytes} in ${stats.durationMs}ms"
            )
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "burst archive encode failed; photo unaffected", failure)
            onState("BURST CRAW NOT SAVED")
            try { if (file.isFile) file.delete() } catch (_: Exception) { }
            return
        }
        try {
            BurstCrawStore.publishAnywhere(context, file)
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "burst archive publish failed; staged take retained at ${file.absolutePath}", failure)
        }
    }

    /**
     * HDR+ ZSL burst save: queues the Vulkan merge ([runHdrPlusJob]) on the
     * serial writer. Mirrors the HDR save tail.
     */
    private fun saveHdrPlusMerge(selected: List<BufferedRawFrame>) {
        val c = characteristics ?: run {
            selected.forEach { RawImageOwnership.release(it.image) }
            onState("HDR+ ERROR")
            return
        }
        val orientation = activeOutputOrientation
        val cameraId = selectedCameraId ?: "unknown"
        val settings = activeHdrPlusSettings
        val outputFormat = activeCaptureFormat
        val outputSettings = activeJpegOutputSettings
        val captureDenoiseSettings = activeDenoiseSettings
        val captureTimeMillis = System.currentTimeMillis()
        val captureGps = gpsLocation()
        val saveSettings = zslMergeSaveSettings(cameraId)
        val saveGeneration = lifecycleGeneration
        val archiveBurst = burstSaveMode == BurstSaveMode.CRAW
        val burstOrientation = deviceOrientationDegrees
        val burstPhysicalId = activePhysicalCameraId
        val burstExtras = if (archiveBurst) burstExtras(selected) else BurstExtras(null, null)
        pendingMergeCount.incrementAndGet()
        pendingFrameSaveCount.addAndGet(selected.size)
        // Packed staging (low memory only): HDR+ and the CRAW archive unpack per frame.
        val inputs = mergeInputs(selected, keepSourceBurst = settings.keepSourceBurst, allowPacked = true)
        fun releaseInputs() = inputs.release()
        beginPendingSave()
        if (outputFormat.includesJpeg) beginJpegProcessing()
        val releasedOwnership = AutoCloseable {
            releaseInputs()
        }
        val job = mergeJob(releasedOwnership) {
            try {
                MergeCancel.check()
                val mergeFrames = inputs.frames()
                if (archiveBurst) {
                    // HDR+ merges every frame with the middle one as reference.
                    val ref = mergeFrames.getOrNull(mergeFrames.size / 2)
                    exportBurstArchiveAlongside(
                        mergeFrames, c, captureTimeMillis, burstOrientation, burstPhysicalId,
                        listOfNotNull(ref) + mergeFrames.filter { it !== ref }, burstExtras
                    )
                }
                HdrPlusZslSaveJob(context, zslMergeJobHost(saveGeneration, ::releaseInputs)).run(
                    mergeFrames, settings, c, orientation, cameraId,
                    outputFormat, outputSettings, captureDenoiseSettings,
                    captureTimeMillis, captureGps = captureGps, saveSettings = saveSettings
                )
            } catch (_: MergeCancel.Cancelled) {
                onState("HDR+ CANCELLED")
            } catch (failure: Exception) {
                Log.e(LOG_TAG, "HDR+ save failed", failure)
                onState("HDR+ ERROR")
            } catch (oom: OutOfMemoryError) {
                Log.e(LOG_TAG, "HDR+ save out of memory", oom)
                onState("HDR+ ERROR")
            } finally {
                if (outputFormat.includesJpeg) endJpegProcessing()
                endPendingSave()
                cameraHandler.post {
                    pendingMergeCount.decrementAndGet()
                    refreshCaptureAvailability()
                    resumeRawZslIfIdle()
                    publishRawZslStatus()
                }
            }
        }
        try {
            writer.execute(job)
        } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun()
            if (outputFormat.includesJpeg) endJpegProcessing()
            endPendingSave()
            pendingMergeCount.decrementAndGet()
            onState("QUEUE FULL")
            finishCapture()
            resumeRawZslIfIdle()
        }
    }

    /**
     * Host for the ZSL merge jobs: status lines are tied to the lifecycle
     * generation frozen when the capture was queued.
     */
    private fun zslMergeJobHost(saveGeneration: Int, releaseInputs: () -> Unit): HdrPlusZslSaveJob.Host {
        val base = saveJobHost { message ->
            cameraHandler.post { if (isCurrent(saveGeneration)) onState(message) }
        }
        return object : HdrPlusZslSaveJob.Host, RawFrameSaveJob.Host by base {
            override fun hdrPlusProcessor(): HdrPlusMerge = this@RawCameraController.hdrPlusProcessor()
            override fun gyroRunning(): Boolean = motionTracker.isRunning()
            override fun releaseInputs() = releaseInputs.invoke()
            // The retained AMaZE session holds its EGL context, programs and
            // ~220 MB of scratch textures between saves; on Adreno the context
            // also pins ~300 MB of driver pool. Merges are gated on measured
            // headroom, so free it first (logcat 2026-11-19, Redmi K30 Pro:
            // idle gfx 33 -> 372 -> 658 MB, HDR+/MFSR refused for headroom).
            override fun releaseDevelopCaches() {
                val developer = rawDeveloper ?: return
                rawDeveloper = null
                try {
                    developer.close()
                } catch (failure: RuntimeException) {
                    Log.w(LOG_TAG, "Could not release develop caches before merge", failure)
                }
                Runtime.getRuntime().gc()
                Log.i(LOG_TAG, "Released develop caches before merge")
                releaseIdleCameraBuffersIfShort()
            }
        }
    }

    /**
     * Single background thread that copies each merge burst out of the RAW
     * reader right after the shutter, so the ZSL ring refills and the next
     * photo can be taken while earlier merges are still queued or running.
     */
    private val mergeInputStager: java.util.concurrent.ExecutorService by lazy {
        java.util.concurrent.Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "RawLensMergeStage").apply { isDaemon = true }
        }
    }

    /**
     * Inputs of one queued merge. Camera buffers come back (and the shutter
     * re-arms) as soon as staging copies them, or when the merge releases
     * them if they could not be staged. keepSourceBurst saves the source
     * DNGs from the live Images, so those bursts are not staged.
     */
    private fun mergeInputs(selected: List<BufferedRawFrame>, keepSourceBurst: Boolean, outputScale: Int = 1,
                            keepOriginal: Boolean = false, allowPacked: Boolean = false): MergeInputs {
        val stager = mergeInputStager.takeUnless { keepSourceBurst }
        val workingSet = selected.firstOrNull()?.image?.let {
            MergeMemoryBudget.mergeWorkingSetBytes(it.width.toLong() * it.height, selected.size, outputScale)
        } ?: 0L
        return MergeInputs(context, selected, stager, outputScale, photoBinner(keepOriginal),
            HotPixelBurst(
                key = { v -> hotPixelKey(v.format, v.width, v.height) },
                period = { v -> hotPixelPeriod(v.width, v.height) },
                // Hand shake moves the scene against the sensor; a tripod burst cannot tell a tiny light from a defect.
                handheld = selected.map { it.motionRadiansPerSecond }.sorted()[selected.size / 2] > HANDHELD_RAD_PER_S,
            ),
            // Counts what the running merge will free: today's headroom is lowest exactly while one runs, and
            // without this queued bursts stayed in the camera buffers instead of being copied.
            projectedHeadroomBytes = { projectedHeadroomBytes(workingSet) }, allowPacked = allowPacked,
            allowSpool = pendingMergeCount.get() > 1) { onCameraBuffersReturned(selected.size) }
    }

    /**
     * Brightness offset the develop adds on top of the scene meter: the EV dial in
     * every auto mode, plus the PROGRAM profile's bias in PROGRAM / shutter priority.
     * Capture-side compensation alone would be undone by the meter. A phone whose
     * profile applies only part of the meter keeps the profile's bias at capture:
     * adding it here again would count it twice.
     */
    private fun developBiasEv(mode: CaptureExposureMode): Double {
        if (mode == CaptureExposureMode.MANUAL) return 0.0
        val step = characteristics?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toDouble() ?: 0.0
        val dial = exposureCompensation * step
        val profile = if ((mode == CaptureExposureMode.PROGRAM || mode == CaptureExposureMode.SHUTTER_PRIORITY) &&
            DeviceLensProfiles.programMeterStrength() == 1f) effectiveProgramProfile().evBias.toDouble() else 0.0
        return (dial + profile).takeIf { it.isFinite() } ?: 0.0
    }

    /**
     * Shutter priority's own rule: the user's shutter wins, so an underexposed
     * frame (ISO at its top) is lifted in develop no further than PROGRAM's
     * digital gain past max ISO would have ([DigitalGain.MAX_FACTOR]).
     * Every other mode leaves the meter unlimited.
     */
    private fun developMaxLiftEv(mode: CaptureExposureMode): Double =
        if (mode == CaptureExposureMode.SHUTTER_PRIORITY) log2(DigitalGain.MAX_FACTOR.toDouble())
        else SceneExposureModel.EV_MAX

    /** Scene meter, compensation and focus point of the press, for merges that develop outside [ZslMergeSaveSettings]. */
    private fun mergedRgbDevelopment(mode: CaptureExposureMode, jpeg: JpegOutputSettings, denoise: DenoiseSettings) =
        RawDevelopmentSettings(
            denoise = denoise,
            adaptiveExposureStrength = adaptivePreviewStrength(mode, jpeg),
            adaptiveExposureTuning = AdaptiveExposureTuning.fromOutputSettings(
                jpeg, developFocusView, developBiasEv(mode), developMaxLiftEv(mode))
        )

    private fun zslMergeSaveSettings(cameraId: String) = ZslMergeSaveSettings(
        dngBackend = dngWriterBackend(),
        dngOverrides = dngMetadataOverrides(cameraId),
        dngCompression = dngCompression(),
        developedFormat = activeDevelopedFormat,
        jxl = activeJxlOutputSettings,
        exposureMode = activeCaptureExposureMode,
        exposureBiasEv = developBiasEv(activeCaptureExposureMode),
        exposureMaxLiftEv = developMaxLiftEv(activeCaptureExposureMode),
        focusView = developFocusView,
        boundPhysicalId = activePhysicalCameraId.takeIf { pinnedPhysicalRoute },
    )

    private fun saveMfsrMerge(selected: List<BufferedRawFrame>, hdrTail: Int = 0) {
        val settings = activeMfsrSettings
        val c = characteristics ?: run {
            selected.forEach { RawImageOwnership.release(it.image) }
            onState("${settings.label} ERROR")
            return
        }
        val orientation = activeOutputOrientation
        val cameraId = selectedCameraId ?: "unknown"
        val outputFormat = activeCaptureFormat
        val outputSettings = activeJpegOutputSettings
        val captureDenoiseSettings = activeDenoiseSettings
        val captureTimeMillis = System.currentTimeMillis()
        val captureGps = gpsLocation()
        val saveSettings = zslMergeSaveSettings(cameraId)
        val saveGeneration = lifecycleGeneration
        val archiveBurst = burstSaveMode == BurstSaveMode.CRAW
        val burstOrientation = deviceOrientationDegrees
        val burstPhysicalId = activePhysicalCameraId
        val burstExtras = if (archiveBurst) burstExtras(selected) else BurstExtras(null, null)
        pendingMergeCount.incrementAndGet()
        pendingFrameSaveCount.addAndGet(selected.size)
        val inputs = mergeInputs(selected, keepSourceBurst = settings.keepSourceBurst,
            outputScale = lkrOutputScale(settings),
            // LK-R block-CFA merge (Quad crop lenses): the staged frames also keep the sensor's own samples.
            keepOriginal = settings.engine == MfsrEngine.LKR && settings.lkrBlockCfa,
            // LK-R unpacks a packed burst all at once (outside its working set).
            allowPacked = settings.engine != MfsrEngine.LKR)
        fun releaseInputs() = inputs.release()
        beginPendingSave()
        if (outputFormat.includesJpeg) beginJpegProcessing()
        val releasedOwnership = AutoCloseable {
            releaseInputs()
        }
        val job = mergeJob(releasedOwnership) {
            try {
                MergeCancel.check()
                val mergeFrames = inputs.frames()
                MfsrZslSaveJob(context, zslMergeJobHost(saveGeneration, ::releaseInputs)).run(
                    mergeFrames, settings, c, orientation, cameraId,
                    outputFormat, outputSettings, captureDenoiseSettings,
                    captureTimeMillis, captureGps = captureGps, saveSettings = saveSettings, hdrTail = hdrTail,
                    onMergeOrder = if (!archiveBurst) null else { order ->
                        exportBurstArchiveAlongside(
                            mergeFrames, c, captureTimeMillis, burstOrientation, burstPhysicalId, order, burstExtras
                        )
                    }
                )
            } catch (_: MergeCancel.Cancelled) {
                onState("${settings.label} CANCELLED")
            } catch (failure: Exception) {
                Log.e(LOG_TAG, "${settings.label} save failed", failure)
                onState("${settings.label} ERROR")
            } catch (oom: OutOfMemoryError) {
                Log.e(LOG_TAG, "${settings.label} save out of memory", oom)
                onState("${settings.label} ERROR")
            } finally {
                if (outputFormat.includesJpeg) endJpegProcessing()
                endPendingSave()
                cameraHandler.post {
                    pendingMergeCount.decrementAndGet()
                    refreshCaptureAvailability()
                    resumeRawZslIfIdle()
                    publishRawZslStatus()
                }
            }
        }
        try {
            writer.execute(job)
        } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun()
            if (outputFormat.includesJpeg) endJpegProcessing()
            endPendingSave()
            pendingMergeCount.decrementAndGet()
            onState("QUEUE FULL")
            finishCapture()
            resumeRawZslIfIdle()
        }
    }

    private fun writeZslSidecar(stem: String, sidecar: BurstSidecarPayload) {
            try {
                val tree = SidecarTreeAccess.savedTreeUri(context)
                if (tree != null && SidecarTreeAccess.hasWriteAccess(context, tree)) {
                    try {
                        SidecarTreeAccess.writeViaTree(
                            context, tree, stem, sidecar.metaJson, sidecar.gyroCsvByName)
                        Log.i(LOG_TAG, "Burst sidecar written same-folder " +
                            "DCIM/RawLens/$stem frames=${sidecar.frameCount}")
                    } catch (treeFailure: Exception) {
                        Log.w(LOG_TAG, "Same-folder sidecar failed; falling back to Downloads", treeFailure)
                        BurstSidecar.writeFiles(context, stem, sidecar.metaJson, sidecar.gyroCsvByName)
                        Log.i(LOG_TAG, "Burst sidecar written dir=${BurstSidecar.sidecarDir(stem)} " +
                            "dngs=DCIM/RawLens/$stem frames=${sidecar.frameCount}")
                    }
                } else {
                    BurstSidecar.writeFiles(context, stem, sidecar.metaJson, sidecar.gyroCsvByName)
                    Log.i(LOG_TAG, "Burst sidecar written dir=${BurstSidecar.sidecarDir(stem)} " +
                        "dngs=DCIM/RawLens/$stem frames=${sidecar.frameCount}")
                }
            } catch (failure: Exception) {
                Log.e(LOG_TAG, "Burst sidecar write failed (DNGs unaffected)", failure)
            }
    }

    /** Returns one frame slot early (RAW consumed, encode still running) and reopens the shutter. */
    private fun releaseFrameSlot() {
        cameraHandler.post {
            pendingFrameSaveCount.addAndGet(-1)
            closeRetiredRawReaders()
            if (running && !destroyed) {
                refreshCaptureAvailability()
                resumeRawZslIfIdle()
                publishRawZslStatus()
            }
        }
    }

    /** Runs only after an accepted save/sidecar has released everything it owns. */
    private fun postSaveCompletion(frameSlots: Int = 0) {
        endPendingSave()
        cameraHandler.post {
            if (frameSlots > 0) pendingFrameSaveCount.addAndGet(-frameSlots)
            closeRetiredRawReaders()
            if (running && !destroyed) {
                refreshCaptureAvailability()
                resumeRawZslIfIdle()
                publishRawZslStatus()
            }
        }
    }

    /**
     * Hybrid top-up (ZSL + post-press frames, https://research.google/blog/hdr-with-bracketing-on-pixel-phones/): the ring held [holdout] of [need]
     * frames, so capture the remainder as fresh forward stills and save the
     * mix under one stem. The holdout is already removed from the ring and is
     * owned here until the combined save (or an abort) releases it.
     */
    /**
     * LK-R HDR ([LkrHdrDecision]): decides on the press-moment (newest) ring frame. When short / long
     * frames are wanted, the newest ring frames are kept, as many of the oldest released as the bracket
     * adds (same total, same merge time), and the bracket is captured forward through the top-up path;
     * [finishTopupBurst] hands the set to the LK-R merge. False = normal merge of [selected].
     */
    private fun startLkrHdrIfWanted(selected: List<BufferedRawFrame>): Boolean {
        val mode = activeMfsrSettings.lkrHdr
        if (mode == LkrHdrMode.OFF || selected.size < 3) return false
        if (!manualSensorUsable()) return false
        val c = characteristics ?: return false
        val byTime = selected.sortedByDescending { it.timestampNanos }
        val press = byTime.first()
        val view = press.view()
        val stats = if (mode == LkrHdrMode.AUTO) runCatching {
            val black = press.result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
                ?: c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p ->
                    IntArray(4).also { p.copyTo(it, 0) }.map(Int::toFloat).toFloatArray() }
            val white = (press.result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
                ?: c.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL))?.toFloat()
            if (black == null || white == null) null else LkrHdrDecision.measure(view, black, white)
        }.getOrNull() else null
        val tile = runCatching { LkrBridge.nativeAutoTileSize(view.width, view.height, 1) }.getOrDefault(0)
        val tileFraction = if (tile > 0) tile.toDouble() * tile / (view.width.toDouble() * view.height) else 1.0
        val base = press.result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: lastExposureNanos
        val longFits = base > 0 && base * Math.pow(2.0, LkrHdrDecision.LONG_EV.toDouble()) <= LKR_HDR_LONG_CAP_NS
        val plan = LkrHdrDecision.decide(mode, stats, tileFraction, longFits, selected.size)
        Log.i(LOG_TAG, "LK-R HDR $mode: clipped=${stats?.clippedFraction?.let { "%.4f".format(it) }} " +
            "tile=${"%.4f".format(tileFraction)} median=${stats?.median?.let { "%.3f".format(it) }} " +
            "p10=${stats?.p10?.let { "%.4f".format(it) }} noise=${stats?.noise?.let { "a=%.3g b=%.3g".format(it.a, it.b) }} " +
            "longFits=$longFits -> ${plan.evs.joinToString()}")
        if (!plan.any) return false
        val keep = selected.size - plan.evs.size
        byTime.drop(keep).forEach { RawImageOwnership.release(it.image) }
        val kept = byTime.take(keep).sortedBy { it.timestampNanos }
        topupActive = true
        topupHoldout = kept
        topupFrames.clear()
        hdrTailCount = plan.evs.size
        activeHdrBracket = true
        activeHdrStops = 2
        activeHdrFrameEvs = IntArray(plan.evs.size) { kotlin.math.round(plan.evs[it]).toInt() }
        activeHdrFrameEvF = plan.evs.copyOf()
        onState("LK-R v2 HDR ×${selected.size}")
        captureFrames(plan.evs.size, captureAlreadyStarted = true)
        return true
    }

    private fun startTopupBurst(holdout: List<BufferedRawFrame>, need: Int): Boolean {
        val remainder = need - holdout.size
        if (remainder <= 0) return false
        topupActive = true
        topupHoldout = holdout
        topupFrames.clear()
        Log.i(
            LOG_TAG,
            "ZSL hybrid top-up: ring held ${holdout.size}/$need, capturing $remainder fresh frames"
        )
        onState("ZSL TOP-UP ×$need")
        // The capture timeout already scales with chain length inside
        // captureFrames, so slow shutters degrade to a partial save instead of
        // a false timeout here.
        if (rawViewfinderStreaming && session != null && lastPreviewSensorTimestamp != Long.MIN_VALUE &&
            SystemClock.elapsedRealtime() >= rawPreviewRetryUntilMs) {
            // These are genuinely forward frames, but the sensor already delivers them.
            // Do not flush a healthy 30 Hz stream just to submit identical RAW stills.
            val captureId = captureSequence.incrementAndGet()
            streamCapture = ForwardRawSelection(captureId, lastPreviewSensorTimestamp, remainder)
            activeFramesRemaining.set(remainder)
            // Callback routing already diverts forward frames from the ring. Replacing
            // the identical repeating request drains preview and discards its metadata.
            if (!CaptureQueueCapacity.ringFits(pendingFrameSaveCount.get() + need,
                    rawZslCapacity, rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS)) {
                updateRepeatingRequest(allowRawZsl = false)
            }
            scheduleCaptureTimeout(captureId, remainder * maxOf(lastExposureNanos / 1_000_000L, 100L))
            Log.i(LOG_TAG, "Continuous RAW top-up id=$captureId frames=$remainder")
        } else {
            captureFrames(remainder, captureAlreadyStarted = true)
        }
        return true
    }

    /** Takes ownership of one freshly captured top-up frame (Image + result). */
    private fun accumulateTopupFrame(image: Image, result: TotalCaptureResult) {
        val timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: image.timestamp
        // The motion tracker is stopped across forward captures, so per-frame
        // gyro integration is unavailable here; scoring already happened at
        // selection time and sidecars key off timestamps, making 0 safe.
        topupFrames += BufferedRawFrame(
            image,
            result,
            timestamp,
            result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L,
            result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L,
            0f
        )
    }

    /**
     * Completes a hybrid top-up: ring holdout + arrived fresh frames, timestamp
     * ordered, saved under one stem. Partial on timeout/failure (a press always
     * ends in a picture, never a wedge); empty only when nothing arrived, which
     * releases the shutter with an error instead of hanging it.
     */
    private fun finishTopupBurst() {
        val holdout = topupHoldout
        val fresh = topupFrames.toList()
        topupActive = false
        topupHoldout = emptyList()
        topupFrames.clear()
        val hdrTail = hdrTailCount
        if (hdrTail > 0) {
            // LK-R HDR: 0 EV ring frames first, then the bracket frames that arrived (exposures are read
            // from their own results, so a partial tail still merges correctly).
            hdrTailCount = 0
            resetHdrBracketState()
            Log.i(LOG_TAG, "LK-R HDR tail complete ring=${holdout.size} bracket=${fresh.size}/$hdrTail")
            val set = holdout + fresh
            if (set.size < MfsrSettings.MIN_MERGE_FRAMES) {
                set.forEach { RawImageOwnership.release(it.image) }
                finishCapture("CAPTURE ERROR")
                resumeRawZslIfIdle()
                return
            }
            activeFramesRemaining.set(0)
            onState("LK-R v2 HDR ×${set.size} • PREPARING")
            saveMfsrMerge(set, hdrTail = fresh.size)
            finishCapture()
            publishRawZslStatus()
            return
        }
        val combined = (holdout + fresh).sortedBy { it.timestampNanos }
        if (combined.isEmpty()) {
            finishCapture("CAPTURE ERROR")
            resumeRawZslIfIdle()
            return
        }
        Log.i(
            LOG_TAG,
            "ZSL hybrid top-up complete ring=${holdout.size} fresh=${fresh.size} " +
                "total=${combined.size}"
        )
        saveSelectedZslBurst(combined)
        finishCapture()
        publishRawZslStatus()
    }

    /** Releases a top-up in flight without saving (session teardown paths). */
    private fun abortTopupFrames() {
        topupActive = false
        hdrTailCount = 0
        (topupHoldout + topupFrames).forEach { runCatching { RawImageOwnership.release(it.image) } }
        topupHoldout = emptyList()
        topupFrames.clear()
    }

    /** Preassembled sidecar payload: meta JSON plus CSV text by file name. */
    private data class BurstSidecarPayload(
        val metaJson: String,
        val gyroCsvByName: Map<String, String>,
        val frameCount: Int
    )

    /**
     * Snapshots gyro windows + per-frame timing/ISO and renders burst.json.
     * Returns null (caller skips sidecars, DNGs save exactly as legacy)
     * when the burst cannot be described coherently: missing characteristics
     * (no axis mapping or intrinsics), missing ISO/exposure on any frame,
     * or no usable gyro on every frame (a burst with zero gyro windows
     * carries no sync value; desktop treats missing files as no-gyro).
     */
    private fun snapshotBurstSidecar(
        selected: List<BufferedRawFrame>,
        stemMillis: Long,
        stem: String
    ): BurstSidecarPayload? {
        if (selected.size < 2) {
            Log.w(LOG_TAG, "Burst sidecar skipped: ${selected.size} frame(s), need 2+")
            return null
        }
        val c = characteristics
        if (c == null) {
            Log.w(LOG_TAG, "Burst sidecar skipped: no camera characteristics")
            return null
        }
        val sensorDeg = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val front = c.get(CameraCharacteristics.LENS_FACING) ==
            CameraCharacteristics.LENS_FACING_FRONT
        data class Row(val file: String, val ts: Long, val exp: Long, val skew: Long, val iso: Int, val csv: String?)
        val rows = ArrayList<Row>(selected.size)
        selected.forEachIndexed { index, frame ->
            val iso = frame.result.get(CaptureResult.SENSOR_SENSITIVITY)?.takeIf { it > 0 }
            if (iso == null) {
                Log.w(LOG_TAG, "Burst sidecar skipped: frame $index missing ISO")
                return null
            }
            if (frame.exposureNanos <= 0L || frame.rollingShutterSkewNanos < 0L) {
                Log.w(LOG_TAG, "Burst sidecar skipped: frame $index bad timing " +
                    "exp=${frame.exposureNanos} skew=${frame.rollingShutterSkewNanos}")
                return null
            }
            val file = CaptureFileNames.fileName(stemMillis, "F%02d".format(index), "dng")
            val csv = try {
                motionTracker.gyroCsvForFrame(
                    frame.timestampNanos, frame.exposureNanos,
                    frame.rollingShutterSkewNanos, rawZslRealtimeTimestamps,
                    sensorDeg, front)
            } catch (_: IllegalArgumentException) {
                null
            }
            rows.add(Row(file, frame.timestampNanos, frame.exposureNanos,
                frame.rollingShutterSkewNanos, iso, csv))
        }
        if (rows.none { it.csv != null }) {
            Log.w(LOG_TAG, "Burst sidecar skipped: no gyro windows " +
                "(trackerRunning=${motionTracker.isRunning()} " +
                "buffered=${motionTracker.bufferedSampleCount()} " +
                "realtimeTs=$rawZslRealtimeTimestamps)")
            return null
        }
        val first = selected.first()
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        val phys = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val intrinsics = BurstSidecar.intrinsicsOrNull(
            focal, phys?.width, phys?.height,
            first.image.width, first.image.height, activeOutputOrientation)
        val gyroByName = LinkedHashMap<String, String>()
        val metas = rows.map { r ->
            val gyroFile = r.csv?.let {
                val name = BurstSidecar.gyroFileName(r.file)
                gyroByName[name] = it
                name
            }
            BurstSidecar.FrameMeta(r.file, r.ts, r.exp, r.skew, r.iso, gyroFile)
        }
        val json = BurstSidecar.buildMetaJson(
            burstName = stem, sensorOrientationDeg = sensorDeg, frontFacing = front,
            deviceOrientationDeg = deviceOrientationDegrees,
            exifOrientation = activeOutputOrientation,
            intrinsics = intrinsics, frames = metas)
        val gyroFrames = gyroByName.size
        Log.i(LOG_TAG, "Burst sidecar ready stem=$stem frames=${metas.size} " +
            "gyro=$gyroFrames/${metas.size} intrinsics=${intrinsics != null}")
        return BurstSidecarPayload(json, gyroByName, metas.size)
    }

    private fun captureFrames(
        frameCount: Int,
        captureAlreadyStarted: Boolean = false,
        outputFormat: CaptureFormat = activeCaptureFormat,
        orientationSnapshot: Int = deviceOrientationDegrees
    ) {
        if (!captureAlreadyStarted && captureInProgress.get()) return
        if (fullSizeStills && frameCount > 1) {
            activeHdrBracket = false
            if (captureAlreadyStarted) finishCapture("FULL-SIZE RAW USES SINGLE CAPTURE")
            else onState("FULL-SIZE RAW USES SINGLE CAPTURE")
            return
        }
        photoStream?.let {
            captureFullSizePhoto(it, captureAlreadyStarted, outputFormat, orientationSnapshot)
            return
        }
        if (!captureAlreadyStarted &&
            !beginCapture(outputFormat, requiredSaveSlots = frameCount, orientationSnapshot = orientationSnapshot)
        ) {
            activeHdrBracket = false
            return
        }
        val currentSession = session
        val device = camera
        val reader = rawReader
        if (currentSession == null || device == null || reader == null) {
            finishCapture("CAPTURE ERROR: camera not ready")
            return
        }
        // Repeating RAW stays attached. Preview-result timestamps are discarded
        // independently from exact still-result pairing below.
        closeAllPendingPairs()
        lostForwardFrames.clear()
        lostRawBufferFrames.clear()
        activeFramesRemaining.set(frameCount)
        activeStillFrames = frameCount
        val extendedStill = extendedStillExposure()
        // Serialized stills queue behind in-flight repeating frames; at a long
        // manual shutter each of those costs a full exposure (measured 5x per
        // still at 1.6 s). Shorten the preview for the duration of the burst.
        shortPreviewDuringStill = !extendedStill && frameCount > 1 &&
            (selectedExposureNanos ?: 0L) >= LONG_STILL_PREVIEW_CAP_NS * 2
        if (extendedStill) stopRepeatingRawBeforeForwardCapture(currentSession, reader)
        else updateRepeatingRequest(allowRawZsl = false)
        val generation = lifecycleGeneration
        val captureId = captureSequence.incrementAndGet()
        chainPairedAny = false
        val pipelined = stillBurstPipelined && frameCount > 1 && !activeDualRaw &&
            !(activeHdrBracket && lapisOwnExposure()) // the DCG pair is global: brackets go one by one
        Log.i(LOG_TAG, "Submitting RAW capture id=$captureId frames=$frameCount " +
            if (pipelined) "(pipelined)" else "(serialized)")
        try {
            val sweepExposure = if (burstCrawTarget != null) panoramaSweep?.exposure else null
            val mergeExposure = sweepExposure ?: if (activePhotoMerge) {
                val seed = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                applyCameraControls(seed, applyDynamicCurve = true)
                val manualSeed = seed.sensorPair() != null
                // AE-on templates can contain ignored sensor defaults. Auto must
                // freeze the metered result rather than those template values.
                RequestExposure.forPhotoMerge(
                    if (manualSeed) seed.get(CaptureRequest.SENSOR_SENSITIVITY) else null,
                    if (manualSeed) seed.get(CaptureRequest.SENSOR_EXPOSURE_TIME) else null,
                    lastIso, lastExposureNanos,
                    manualSensorUsable())
                    ?.let { metered -> if (manualSeed) metered else hiddenOisHandheldCap(metered) }
                    ?: run {
                        // Hidden-RAW devices (Samsung M35) omit MANUAL_SENSOR
                        // from capabilities. Merge still works with frames
                        // frozen by AE lock instead of an explicit pair.
                        Log.w(LOG_TAG, "Merge: no manual sensor control (iso=$lastIso " +
                            "exp=$lastExposureNanos); using AE lock")
                        null
                    }
            } else null
            val mergeAeLock = activePhotoMerge && mergeExposure == null
            val shortEvs = mergeExposure?.let { forwardShortEvs(frameCount, it, extendedStill) } ?: FloatArray(0)
            forwardShortFrames = shortEvs.size
            // Re-centring hidden-OIS lenses keep the preview pipeline for stills (OisIntentPolicy).
            val likeView = photoStream == null && photoControlsBeforeVideo == null &&
                DeviceLensProfiles.photoLikeView(selectedCameraId, activeSettingsKey())
            val stillTemplate = if (likeView) CameraDevice.TEMPLATE_PREVIEW else OisIntentPolicy.stillTemplate(hiddenOisRecentres())
            val requests = List(frameCount) { frameIndex ->
                createSensorRequest(device, stillTemplate).apply {
                    addTarget(reader.surface)
                    val leaner = if (rawStillOnlySession) fullSizeStillCrashes[selectedCameraId] ?: 0 else 0
                    if (leaner > 0) Log.w(LOG_TAG, "Full-size still retry level $leaner: RAW only" +
                        if (leaner > 1) ", no remosaic key" else "")
                    if (!extendedStill && !maxResolutionPixelMode && leaner == 0) previewSurface?.let { addTarget(it) }
                    setTag(CaptureTag(captureId, frameIndex + 1, frameCount))
                    // Same split as PhotonCamera Photo mode: preview meters under hardware AE;
                    // the shutter-first pair is applied only to the submitted still request.
                    applyCameraControls(this, applyDynamicCurve = true)
                    // A held one-shot tap lock leaves the HAL in FOCUSED_LOCKED under
                    // AF_MODE_AUTO while every builder carries AF_TRIGGER_IDLE. A
                    // still-capture-intent frame submitted in that state stalled in
                    // the Samsung HAL precapture queue (field log 2026-12-13, SM-M356B:
                    // no result or image for 8 s until the watchdog). Pin the locked
                    // distance, as the DCG still does, so no AF state machine gates
                    // the still. A manual-focus hold already carries its distance.
                    val freezeFocus = OisIntentPolicy.freezeStillFocus(hiddenOisRecentres())
                    if (freezeFocus && touchFocus.active && selectedFocusDistanceDiopters == null) {
                        val locked = latestPreviewResult?.get(
                            CaptureResult.LENS_FOCUS_DISTANCE)
                        if (locked != null && locked.isFinite() && locked >= 0f) {
                            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                            set(CaptureRequest.LENS_FOCUS_DISTANCE, locked)
                            set(CaptureRequest.CONTROL_AF_REGIONS, null)
                        }
                    }
                    // Freeze a recently settled idle distance on re-centring lenses and in
                    // bursts: CONTINUOUS_PICTURE hunts through the exposure on low-contrast
                    // scenes (focus travel = lateral jump + blur; merge frames must not
                    // refocus between frames either). HDR brackets freeze again below.
                    // Re-centring hidden-OIS lenses are exempt: the AF-OFF switch itself
                    // moved the OIS (OisIntentPolicy.freezeStillFocus).
                    if (freezeFocus && selectedFocusDistanceDiopters == null && !touchFocus.active &&
                        frameCount > 1
                    ) {
                        settledFocusDistance(SystemClock.elapsedRealtime())?.let { dist ->
                            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                            set(CaptureRequest.LENS_FOCUS_DISTANCE, dist)
                            set(CaptureRequest.CONTROL_AF_REGIONS, null)
                        }
                    }
                    if (extendedStill) {
                        characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                            ?.filter { it.lower == it.upper }?.minByOrNull { it.upper }?.let {
                                set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
                            }
                        val exposure = get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: 0L
                        set(CaptureRequest.SENSOR_FRAME_DURATION, exposure)
                        rawViewfinder?.expectFrameInterval(exposure + 3_000_000_000L)
                        bguViewfinder?.expectFrameInterval(exposure + 3_000_000_000L)
                    }
                    if (mergeAeLock) set(CaptureRequest.CONTROL_AE_LOCK, true)
                    mergeExposure?.let { exposure ->
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_SENSITIVITY, exposure.iso)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure.exposureNanos)
                        set(CaptureRequest.SENSOR_FRAME_DURATION, exposure.exposureNanos)
                        // Third and fourth frame: a burst ended early has two normal frames first.
                        shortEvs.getOrNull(frameIndex - BurstWindow.MIN_FRAMES)?.let { ev ->
                            val short = HighlightFrames.shorten(exposure, ev, sensorExposureTimes(),
                                LapisRootSession.isoRange(characteristics)?.lower)
                            set(CaptureRequest.SENSOR_SENSITIVITY, short.iso)
                            set(CaptureRequest.SENSOR_EXPOSURE_TIME, short.exposureNanos)
                        }
                    }
                    if (activeHdrBracket) applyHdrExposure(this, frameIndex)
                    // Frame duration must cover the exposure or the HAL clamps long
                    // stills (preview-template fps ranges can sit below a 60-85 ms pair).
                    if (get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF) {
                        val exposure = get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: 0L
                        val frameDuration = get(CaptureRequest.SENSOR_FRAME_DURATION) ?: 0L
                        if (exposure > frameDuration) set(CaptureRequest.SENSOR_FRAME_DURATION, exposure)
                    }
                    (repeatingFpsRange ?: rawZslTargetFpsRange)?.let { preview ->
                        val auto = get(CaptureRequest.CONTROL_AE_MODE) != CaptureRequest.CONTROL_AE_MODE_OFF
                        val exposure = if (auto) lastExposureNanos else get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: 0L
                        if (!extendedStill && flashStillMode == FlashStillMode.OFF && SessionRecoveryPolicy.stillKeepsPreviewFps(
                                likeView || fpsIsSessionKey(), auto, exposure, preview.lower, halAeMissing, preview.lower < preview.upper)) set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, preview)
                    }
                    // P0: resolve still flash after HDR (brackets force manual
                    // exposure) so the builder AE state is final. Never TORCH.
                    applyStillFlash(this)
                    if (leaner < 2) applyXiaomiRawReaderKeys(this, still = true)
                    if (maxResolutionPixelMode && Build.VERSION.SDK_INT >= 31) {
                        set(CaptureRequest.SENSOR_PIXEL_MODE, CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
                        set(CaptureRequest.CONTROL_AF_REGIONS, null)
                        set(CaptureRequest.CONTROL_AE_REGIONS, null)
                        set(CaptureRequest.SCALER_CROP_REGION, null)
                    }
                    if (vivoGateHeld && rawStillOnlySession) vendorKeyCharacteristics?.let { chars ->
                        val report = VendorKeyApply.applyRequestKeys(this,
                            VivoCameraGate.stillKeys(System.currentTimeMillis() + frameIndex), chars, activePhysicalCameraId
                        ) { Log.i(LOG_TAG, it) }
                        Log.i(LOG_TAG, "vivo still ids applied=${report.applied} skipped=${report.skipped}")
                    }
                    requestLensShadingMap(this)
                    applyPhysical3a(this)
                }.build()
            }
            requests.firstOrNull()?.let { request ->
                Log.i(LOG_TAG, "STILL_REQUEST route=$selectedCameraId device=${device.id} phys=$activePhysicalCameraId fps=${request.get(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE)} " +
                    "template=$stillTemplate intent=${request.get(CaptureRequest.CONTROL_CAPTURE_INTENT)} " +
                    "ois=${Camera2Names.oisModeName(request.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE))} " +
                    "exposureNs=${request.get(CaptureRequest.SENSOR_EXPOSURE_TIME)} " +
                    "ae=${request.get(CaptureRequest.CONTROL_AE_MODE)} af=${request.get(CaptureRequest.CONTROL_AF_MODE)}/${request.get(CaptureRequest.CONTROL_AF_TRIGGER)} " +
                    "focusD=${request.get(CaptureRequest.LENS_FOCUS_DISTANCE)}")
            }
            onState(if (frameCount == 1) "CAPTURING" else "BURST ×$frameCount")
            // Budget the initial/burst deadline for the requested exposures.
            // Serialized chains replace it with a per-frame watchdog when
            // submitting each request, accounting for HAL scheduling delays.
            val bracketDurationMs = if (activeHdrBracket) requests.sumOf {
                (it.get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: 0L) / 1_000_000L
            } else 0L
            val longestExposureMs = requests.maxOfOrNull {
                (it.get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: lastExposureNanos) / 1_000_000L
            } ?: 0L
            val chainMs = frameCount * maxOf(longestExposureMs, 100L) + 2_000L
            scheduleCaptureTimeout(
                captureId, maxOf(bracketDurationMs, chainMs - CAPTURE_TIMEOUT_MS).coerceAtLeast(0L))
            val callback = captureCallback(generation, captureId)
            stillChain.begin(callback)
            activeBurstPipelined = pipelined
            if (canEndEarly(frameCount, mergeExposure?.exposureNanos ?: lastExposureNanos, extendedStill)) {
                val window = BurstWindow(frameCount, pipelined)
                burstWindow = window
                burstRequests = requests
                tapAgainShot = captureId
                if (pipelined) withLapisExposure(requests.first(), captureId) { feedBurst() } else feedBurst()
                refreshCaptureAvailability()
            } else if (pipelined) {
                cameraCaptureSequenceActive = true
                withLapisExposure(requests.first(), captureId) {
                    currentSession.captureBurst(requests, callback, cameraHandler)
                }
            } else {
                stillChain.enqueue(requests)
                submitNextStill()
            }
            Log.i(LOG_TAG, "RAW capture submitted id=$captureId frames=$frameCount")

        } catch (_: CameraAccessException) {
            endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = true, saveTopupPartial = false)
        } catch (_: IllegalArgumentException) {
            endForwardCaptureOnError("NOT SUPPORTED", resumeZsl = true, saveTopupPartial = false)
        } catch (_: IllegalStateException) {
            // Session closed underneath: no ZSL resume on a dead session.
            endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = false, saveTopupPartial = false)
        }
    }

    /** Light meter's last look at clipping, for [forwardShortEvs]. Camera thread only. */
    private var highlightMeter: HighlightFrames.Meter? = null
    /** Short frames asked for in the running forward merge burst. */
    private var forwardShortFrames = 0

    private fun sensorExposureTimes() =
        characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.lower

    /**
     * LK-R exposure bracketing for a burst taken after the press; [startLkrHdrIfWanted] does it for ZSL. Auto
     * needs a fresh reading of the light meter (P mode and ETTR have one) that saw clipped highlights.
     */
    private fun forwardShortEvs(frames: Int, exposure: SensorExposure, extendedStill: Boolean): FloatArray {
        val mode = activeMfsrSettings.lkrHdr
        if (!activePhotoMerge || !activeMfsrSettings.enabled || activeMfsrSettings.engine != MfsrEngine.LKR ||
            mode == LkrHdrMode.OFF || activeHdrBracket || topupActive || burstCrawTarget != null || extendedStill ||
            nightModeActive() || flashStillMode != FlashStillMode.OFF || lapisOwnExposure() || !manualSensorUsable()
        ) return FloatArray(0)
        val meter = highlightMeter?.takeIf {
            it.fits(lifecycleGeneration, selectedCameraId, SystemClock.elapsedRealtime(), exposure) }
        val stats = meter?.let { LkrHdrDecision.Stats(it.clipped.toDouble(), 0.0, 0.0, null) }
        val plan = LkrHdrDecision.decide(mode, stats, 1.0, longFits = false, totalFrames = frames)
        Log.i(LOG_TAG, "LK-R HDR $mode after the press: clipped=${meter?.clipped} -> ${plan.evs.joinToString()}")
        return plan.evs
    }

    /**
     * A second tap may end this merge burst. Not when the frames themselves are kept ("Save burst as",
     * keep source burst), not for ZSL, Night, HDR, flash or long exposures.
     */
    private fun canEndEarly(frames: Int, exposureNanos: Long, extendedStill: Boolean): Boolean =
        activePhotoMerge && frames > BurstWindow.MIN_FRAMES && !activeHdrBracket && !topupActive && !activeDualRaw &&
            !extendedStill && burstCrawTarget == null && burstSaveMode == BurstSaveMode.OFF && !rawZslRequested &&
            !(if (activeMfsrSettings.enabled) activeMfsrSettings.keepSourceBurst else activeHdrPlusSettings.keepSourceBurst) &&
            !nightModeActive() && flashStillMode == FlashStillMode.OFF && exposureNanos <= BurstWindow.MAX_EXPOSURE_NANOS

    /**
     * A forward capture or still chain cannot continue (submit failed or the
     * session is gone). With [saveTopupPartial] a running top-up saves what
     * it has instead of failing; otherwise the capture ends with [message].
     * Counts toward dead-chain recovery either way.
     */
    private fun endForwardCaptureOnError(message: String, resumeZsl: Boolean, saveTopupPartial: Boolean) {
        if (activeBurstPipelined) refusePipelinedBursts("submit failed ($message)")
        cameraCaptureSequenceActive = false
        if (saveTopupPartial && topupActive) {
            finishTopupBurst()
        } else {
            finishCapture(message)
            if (resumeZsl) resumeRawZslIfIdle()
        }
        noteChainDeadAndMaybeRecover()
    }

    /**
     * Records a dead chain end (zero paired frames): after two in a row the
     * HAL is wedged past what aborts can clear, so rebuild the whole camera
     * session instead of failing red forever. No-op when the chain paired
     * anything or another capture is already running.
     */
    private fun noteChainDeadAndMaybeRecover() {
        if (chainPairedAny) return
        consecutiveDeadChains++
        Log.w(LOG_TAG, "Forward chain produced zero frames " +
            "($consecutiveDeadChains consecutive)")
        if (consecutiveDeadChains >= 2 && !captureInProgress.get()) {
            Log.w(LOG_TAG, "Recovering camera session after consecutive dead chains")
            onState("RECOVERING CAMERA")
            consecutiveDeadChains = 0
            chainPairedAny = false
            restartCameraForConfigurationChange()
        }
    }

    /** Submits the next prebuilt still of the serialized chain, if any remain. */
    private fun submitNextStill() {
        if (!running) return
        val next = stillChain.takeNext() ?: return
        val currentSession = session
        val callback = stillChain.callback
        if (currentSession == null || callback == null) {
            if (topupActive) Log.w(LOG_TAG, "Still chain lost its session; saving partial burst")
            endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = true, saveTopupPartial = true)
            return
        }
        cameraCaptureSequenceActive = true
        try {
            // A serialized request can wait behind several repeating preview
            // frames (Vivo: ~1s per still at a 201ms exposure). A deadline for
            // the entire burst based on exposure alone expires while pairs are
            // still arriving. Watch each submitted frame instead; only an
            // exact forward pair advances this chain and renews the watchdog.
            val tag = next.tag as? CaptureTag
            if (tag != null) {
                cancelCaptureTimeout()
                // The still queues behind the in-flight repeating frames, which
                // in manual mode run at the same long exposure: measured 5x the
                // exposure per still (1.6 s -> 8.04 s). Budget the queue depth.
                val stillExposureMs = (next.get(CaptureRequest.SENSOR_EXPOSURE_TIME)
                    ?: lastExposureNanos).coerceAtLeast(0L) / 1_000_000L
                scheduleCaptureTimeout(
                    tag.captureId,
                    maxOf(stillExposureMs, lastExposureNanos.coerceAtLeast(0L) / 1_000_000L) *
                        CHAINED_STILL_QUEUE_EXPOSURES
                )
            }
            withLapisExposure(next, captureSequence.get()) { currentSession.capture(next, callback, cameraHandler) }
            if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
                val tag = next.tag as? CaptureTag
                Log.d(LOG_TAG, "Chained still submitted frame=${tag?.frameNumber}/${tag?.frameCount}")
            }
        } catch (_: CameraAccessException) {
            endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = true, saveTopupPartial = true)
        } catch (_: IllegalArgumentException) {
            endForwardCaptureOnError("NOT SUPPORTED", resumeZsl = true, saveTopupPartial = true)
        } catch (_: IllegalStateException) {
            endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = false, saveTopupPartial = true)
        }
    }

    /** Photo in a DCG/DSG readout: M, S, P, Night and holds drive the sensor through [LapisRootSession.Spec.requestExposure]. */
    private fun lapisOwnExposure(): Boolean = lapisSessionSpec?.dcg == true && selectedCameraId == "0" &&
        photoControlsBeforeVideo == null

    /** Video in a DCG/DSG readout still runs on camera AE. */
    private fun lapisCameraAeOnly(): Boolean = lapisSessionSpec?.dcg == true && photoControlsBeforeVideo != null

    private val lapisExposureGate = LapisExposureGate()

    /**
     * The DCG exposure is global and reaches the sensor a few frames late: submit only once preview
     * results show it. Every other lens submits at once.
     */
    private fun withLapisExposure(request: CaptureRequest, captureId: Int, submit: () -> Unit) {
        val spec = lapisSessionSpec
        val iso = request.get(CaptureRequest.SENSOR_SENSITIVITY)
            ?.let { v -> LapisRootSession.isoRange(characteristics)?.clamp(v) ?: v }
        val ns = request.get(CaptureRequest.SENSOR_EXPOSURE_TIME)
        if (spec == null || !lapisOwnExposure() || iso == null || ns == null) { submit(); return }
        spec.requestExposure(iso, ns)
        val generation = lifecycleGeneration
        val started = SystemClock.elapsedRealtime()
        val ticket = lapisExposureGate.arm(iso, ns) { reached ->
            if (!isCurrent(generation) || captureId != captureSequence.get() || !captureInProgress.get()) return@arm
            Log.i(LOG_TAG, "DCG still exposure ISO $iso ${formatExposure(ns)} " +
                "${if (reached) "reached" else "NOT REACHED"} after ${SystemClock.elapsedRealtime() - started} ms")
            try { submit() } catch (failure: Exception) {
                Log.e(LOG_TAG, "DCG still submit failed", failure)
                endForwardCaptureOnError("CAPTURE ERROR", resumeZsl = true, saveTopupPartial = false)
            }
        }
        cameraHandler.postDelayed({ lapisExposureGate.expire(ticket) }, 1_200L + 4 * ns / 1_000_000L)
    }

    private fun applyHdrExposure(builder: CaptureRequest.Builder, frameIndex: Int) {
        val stops = activeHdrFrameEvs.getOrElse(frameIndex) {
            intArrayOf(-activeHdrStops, 0, activeHdrStops).getOrElse(frameIndex) { 0 }
        }
        val isoRange = LapisRootSession.isoRange(characteristics)
        val timeRange = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val useProgram = programAeEngaged()
        val useEttr = ettrCaptureActive()
        val iso = (selectedIso ?: (if (useEttr) ettr.iso else null)
            ?: (if (useProgram) program.iso else null) ?: lastIso).let { value ->
            value.coerceIn(isoRange?.lower ?: value, isoRange?.upper ?: value)
        }
        val base = selectedExposureNanos ?: (if (useEttr) ettr.shutterNanos else null)
            ?: (if (useProgram) program.shutterNanos else null) ?: lastExposureNanos
        val evF = activeHdrFrameEvF?.getOrNull(frameIndex)
        val wanted = if (evF == null) HdrBracketConfig.shutterNanos(base, stops) else {
            // LK-R HDR debug bracket: fractional stops; a long frame never exceeds the cap (or the base,
            // if the base is already longer). The DNG records the real ExposureTime for the merge.
            val t = (base * Math.pow(2.0, evF.toDouble())).toLong().coerceAtLeast(1L)
            if (evF > 0f) minOf(t, maxOf(base, LKR_HDR_LONG_CAP_NS)) else t
        }
        val time = wanted.coerceIn(timeRange?.lower ?: wanted, timeRange?.upper?.let(::manualShutterMaximum) ?: wanted)
        // LK-R HDR short frame below the sensor's fastest shutter (bright day, -6 EV): take the rest of
        // the depth from ISO. The merge reads ExposureTime x ISO from each frame's own result.
        val frameIso = if (evF != null && evF < 0f && time > wanted) {
            (iso.toDouble() * wanted / time).toInt().coerceIn(isoRange?.lower ?: 1, iso)
        } else iso
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
        builder.set(CaptureRequest.SENSOR_SENSITIVITY, frameIso)
        builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, time)

        if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY) {
            builder.set(CaptureRequest.SENSOR_FRAME_DURATION, time)
        }

        // DSLR-style exposure bracketing changes shutter only. Freeze the last settled focus
        // position and AWB state so focus breathing or per-frame colour adaptation cannot become
        // false motion/chroma between bracket frames.
        // Re-centring hidden-OIS lenses keep the preview AF mode (OisIntentPolicy.freezeStillFocus).
        val focus = selectedFocusDistanceDiopters
            ?: latestSensorValue(CaptureResult.LENS_FOCUS_DISTANCE)
                ?.takeIf { OisIntentPolicy.freezeStillFocus(hiddenOisRecentres()) }
        if (focus != null && focus.isFinite()) {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, focus)
        }
        if (selectedWbKelvin == null &&
            characteristics?.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true
        ) {
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, true)
        }
        Log.i(LOG_TAG, "HDR bracket frame=${frameIndex + 1}/${activeHdrFrameEvs.size} ev=${evF ?: stops} iso=$iso shutterNs=$time")
    }

    /**
     * AF-only drag: moves the AF square, keeps the AE square where it was,
     * and restarts the AF scan. A single tap elsewhere while locked routes
     * through [setFocusAndMeteringPoint] instead and moves both together.
     */
    fun setAfPoint(viewX: Float, viewY: Float) {
        touchFocus.start(viewX, viewY, indefinite = false, updateAe = false)
    }

    /** Tap selects AUTO with AF/AE regions and one CANCEL/START sequence.
     * A successful lock returns to continuous-picture after [PhotoAutoFocus.LOCK_HOLD_MS]. */
    fun setFocusAndMeteringPoint(viewX: Float, viewY: Float) {
        touchFocus.start(viewX, viewY, indefinite = false, updateAe = true)
    }

    /**
     * Press-and-hold variant: focuses at the point like a tap but the sharp
     * AF lock ignores the auto-release timer and holds until double-tap reset,
     * reset button, retap, manual focus, lens switch, or stop. Hardware AE
     * (CONTROL_AE_LOCK) freezes with it, so exposure holds too.
     */
    fun setFocusAndMeteringHold(viewX: Float, viewY: Float) {
        touchFocus.start(viewX, viewY, indefinite = true, updateAe = true)
    }

    fun focusOnSelectedPoint() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::focusOnSelectedPoint)
            return
        }
        if (photoControlsBeforeVideo != null || captureInProgress.get() || cameraCaptureSequenceActive) return
        if (touchFocus.holdingIndefinitely) touchFocus.releaseToContinuous()
        else touchFocus.focusSelectedPoint(viewfinder.width / 2f, viewfinder.height / 2f)
        refreshCaptureAvailability()
    }

    fun toggleExposureHold() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::toggleExposureHold)
            return
        }
        if (photoControlsBeforeVideo != null || captureInProgress.get() || cameraCaptureSequenceActive) return
        if (exposureHoldRequested) {
            clearExposureHold()
            program.resetLoop()
            onState("EXPOSURE RELEASED")
        } else {
            if (latestPreviewResult == null) { onState("WAITING FOR METERING"); return }
            if (flashStillMode != FlashStillMode.OFF || captureExposureMode == CaptureExposureMode.MANUAL ||
                selectedIso != null || selectedExposureNanos != null
            ) {
                onState("AE-L REQUIRES AUTO EXPOSURE AND FLASH OFF")
                return
            }
            if (programCustomActive() && (lapisOwnExposure() ||
                    latestSensorValue(CaptureResult.CONTROL_AE_MODE) == CaptureResult.CONTROL_AE_MODE_OFF)) {
                val iso = LapisRootSession.realIso(characteristics, latestSensorValue(CaptureResult.SENSOR_SENSITIVITY)) ?: 0
                val time = latestSensorValue(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                if (iso <= 0 || time <= 0L) { onState("WAITING FOR METERING"); return }
                heldProgramExposure = SensorExposure(iso, time)
                heldProgramGain = program.digitalGain
                cancelProgramRampTick()
            } else if (characteristics?.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) != true) {
                onState("AE LOCK NOT SUPPORTED")
                return
            }
            exposureHoldRequested = true
            onExposureHold(true, false)
            cameraHandler.postDelayed(exposureHoldTimeout, 2_000L)
        }
        updateRepeatingRequest(preserveRawZslBuffer = true)
        refreshCaptureAvailability()
    }

    private fun clearExposureHold() {
        if (!exposureHoldRequested) return
        cameraHandler.removeCallbacks(exposureHoldTimeout)
        exposureHoldRequested = false
        exposureHoldConfirmed = false
        heldProgramExposure = null
        heldProgramGain = 1f
        onExposureHold(false, false)
    }

    private fun confirmExposureHold(request: CaptureRequest, result: CaptureResult) {
        if (!exposureHoldRequested || exposureHoldConfirmed) return
        val held = heldProgramExposure
        val confirmed = if (held != null) {
            if (lapisOwnExposure()) LapisRootSession.matches(held.iso, held.exposureNanos,
                result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0, result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L)
            else request.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF &&
                result.get(CaptureResult.SENSOR_SENSITIVITY) == held.iso &&
                result.get(CaptureResult.SENSOR_EXPOSURE_TIME) == held.exposureNanos
        } else {
            val aeState = result.get(CaptureResult.CONTROL_AE_STATE)
            request.get(CaptureRequest.CONTROL_AE_LOCK) == true &&
                (aeState == CaptureResult.CONTROL_AE_STATE_LOCKED ||
                    (aeState == null && result.get(CaptureResult.CONTROL_AE_LOCK) == true))
        }
        if (confirmed) {
            exposureHoldConfirmed = true
            cameraHandler.removeCallbacks(exposureHoldTimeout)
            onExposureHold(true, true)
            onState("EXPOSURE LOCKED")
        }
    }

    /** Camera-side half of [PhotoAutoFocus]; every call runs on the camera thread. */
    private inner class PhotoAutoFocusHost : PhotoAutoFocus.Host {
        override val handler: Handler get() = cameraHandler
        override fun isOnCameraThread() = this@RawCameraController.isOnCameraThread()
        override fun canSendOneShot() =
            running && !rawPreviewUnavailable && camera != null && session != null &&
                latestPreviewResult != null && singleShotTarget() != null
        override fun captureBusy() = captureInProgress.get() || cameraCaptureSequenceActive
        override fun maxAfRegions() =
            characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        override fun afAvailableModes() =
            characteristics?.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
        override fun isAeLockSupported() =
            characteristics?.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true
        override fun isAeMeteringSupported() = this@RawCameraController.isAeMeteringSupported()
        override fun meteringRegion(viewX: Float, viewY: Float) =
            this@RawCameraController.meteringRegion(viewX, viewY)
        override fun syncDevelopFocus(viewX: Float, viewY: Float) =
            this@RawCameraController.syncDevelopFocus(viewX, viewY)
        override var afRegion: MeteringRectangle?
            get() = this@RawCameraController.afRegion
            set(value) { this@RawCameraController.afRegion = value }
        override var aeRegion: MeteringRectangle?
            get() = this@RawCameraController.aeRegion
            set(value) { this@RawCameraController.aeRegion = value }
        override var selectedFocusDistanceDiopters: Float?
            get() = this@RawCameraController.selectedFocusDistanceDiopters
            set(value) { this@RawCameraController.selectedFocusDistanceDiopters = value }
        // Light push: tap regions/mode only — no epoch bump or buffer drain per tap.
        override fun updateRepeatingRequest() =
            this@RawCameraController.updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
        override fun sendAfTrigger(trigger: Int, runId: Long) {
            if (photoBusy || (holdTapFocus && trigger == CameraMetadata.CONTROL_AF_TRIGGER_CANCEL)) return
            val device = camera ?: return
            val currentSession = session ?: return
            val surface = singleShotTarget() ?: return
            val request = createSensorRequest(device, CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(surface)
                applyCameraControls(this)
                // Another range than the viewfinder's would configure the whole camera again at every focus run.
                if (fpsIsSessionKey()) repeatingFpsRange?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                setTag(PhotoAutoFocus.Command(runId, trigger))
                set(CaptureRequest.CONTROL_AF_TRIGGER, trigger)
                applyPhysical3a(this)
            }
            val built = request.build()
            Log.i(LOG_TAG, "AF_TRIGGER route=$selectedCameraId run=$runId trigger=$trigger " +
                "intent=${built.get(CaptureRequest.CONTROL_CAPTURE_INTENT)} " +
                "ois=${Camera2Names.oisModeName(built.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE))} " +
                "mode=${built.get(CaptureRequest.CONTROL_AF_MODE)} focusD=${built.get(CaptureRequest.LENS_FOCUS_DISTANCE)} " +
                "regions=${built.get(CaptureRequest.CONTROL_AF_REGIONS)?.contentToString()}")
            currentSession.capture(built, debugCaptureCallback, cameraHandler)
        }
        override fun cameraAccessReason(failure: CameraAccessException) =
            this@RawCameraController.cameraAccessReason(failure)
        override fun publishControls() = this@RawCameraController.publishControls()
        override fun publishPeakingActiveIfChanged() = scopes.refreshPeaking()
        override fun onState(state: String) = this@RawCameraController.onState(state)
        override fun onFocusLock(locked: Boolean, indefinite: Boolean, deadlineMs: Long) =
            this@RawCameraController.onFocusLock(locked, indefinite, deadlineMs)
        override fun onMeteringReleased() = this@RawCameraController.onMeteringReleased()
        private fun tapCount() = runCatching { rawStreamVerdicts().getInt(TAP_AF_KEY_PREFIX + selectedCameraId, 0) }.getOrDefault(0)
        override fun tapWay() = TapAfMode.way(tapCount())
        override fun onTapLearned(before: Float?, continuous: Float?, auto: Float?) {
            val count = TapAfMode.learn(tapCount(), before, continuous, auto)
            Log.i(LOG_TAG, "Tap focus on $selectedCameraId: before=${before}D continuous=${continuous}D AUTO=${auto}D; ${TapAfMode.way(count)} from now on")
            runCatching { rawStreamVerdicts().edit().putInt(TAP_AF_KEY_PREFIX + selectedCameraId, count).apply() }
        }
        /**
         * Samsung tele lenses bound to a logical camera ignore CONTROL_AF_REGIONS: with no AF keys of their
         * own, every tap locks on the same subject (S26 Ultra 0/6 and 7, tester log 2026-12-17).
         */
        override fun tapSweepMaxDiopters(): Float? = characteristics
            ?.takeIf {
                Build.MANUFACTURER.equals("samsung", ignoreCase = true) && activePhysicalCameraId != null &&
                    vendorKeyCharacteristics !== it && CaptureRequest.CONTROL_AF_REGIONS !in physical3aRequestKeys
            }?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)?.takeIf { it > 0f }
    }

    /**
     * One-shot capture target (AF triggers, metering probes): the invisible
     * preview surface normally, the RAW reader in RAW-only sessions. A stray
     * RAW frame from these triggers flows through normal handling (a bonus
     * viewfinder frame, then release or pair-timeout), so reusing the reader
     * is harmless.
     */
    private fun singleShotTarget(): Surface? = previewSurface ?: rawReader?.surface

    fun setAePoint(viewX: Float, viewY: Float) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setAePoint(viewX, viewY) }
            return
        }
        if ((characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0) == 0) {
            onState("AE AREA NOT SUPPORTED")
            return
        }
        aeRegion = meteringRegion(viewX, viewY) ?: return
        syncDevelopFocus(viewX, viewY)
        updateRepeatingRequest(preserveRawZslBuffer = true)
        onState("METERING EXPOSURE")
    }

    fun isAeMeteringSupported(): Boolean =
        (characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0) > 0

    private fun continuousPictureAfMode(): Int =
        PhotoAutoFocus.idleMode(
            characteristics?.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
        )

    fun getAeMeteringMode(): AeMeteringMode = aeMeteringMode

    fun setAeMeteringMode(mode: AeMeteringMode): Boolean {
        if (!isOnCameraThread()) {
            if (mode != AeMeteringMode.AUTO && !isAeMeteringSupported()) {
                onState("AE NOT SUPPORTED")
                return false
            }
            cameraHandler.post { setAeMeteringMode(mode) }
            return true
        }
        if (mode != AeMeteringMode.AUTO && !isAeMeteringSupported()) {
            onState("AE NOT SUPPORTED")
            return false
        }
        aeMeteringMode = mode
        aeRegion = null
        updateDevelopFocus(null)
        touchFocus.clearAeLock()
        clearExposureHold()
        onAeTargetCleared()
        zslMeteringTimestampFloor = Long.MAX_VALUE
        updateRepeatingRequest()
        onState("AE METERING • ${mode.label}")
        return true
    }

    fun resetMeteringTargets() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::resetMeteringTargets)
            return
        }
        val hadExposureHold = exposureHoldRequested
        clearExposureHold()
        if (touchFocus.active) {
            aeRegion = null
            updateDevelopFocus(null)
            touchFocus.releaseToContinuous()
            return
        }
        val hadTargets = hadExposureHold || afRegion != null || aeRegion != null || touchFocus.aeLockIndefinite
        afRegion = null
        aeRegion = null
        updateDevelopFocus(null)
        touchFocus.clearAeLock()
        touchFocus.clearContinuousPoint()
        if (hadTargets) updateRepeatingRequest(preserveRawZslBuffer = true)
        onMeteringReleased()
        onState("AE/AF RESET")
    }

    private fun Rect.sensorBounds() = SensorActiveArray(left, top, right, bottom)
    private fun SensorActiveArray.rect() = Rect(left, top, right, bottom)

    /**
     * Characteristics of the device actually opened. Metering rectangles and
     * the result crop live in that device's coordinates (logical on composite
     * routes whose [characteristics] are the bound physical sensor's), so the
     * active array must come from here too — the two spaces disagree on e.g.
     * the Galaxy S26 Ultra 2.9x route (opened 0, bound sensor 6), where
     * intersecting them collapsed every tap region to a 1x1 box at the origin.
     */
    private fun meteringCharacteristics(): CameraCharacteristics? =
        vendorKeyCharacteristics ?: characteristics

    /** RAW is uncorrected: keep HAL regions/faces in the matching sensor space. */
    private fun rawMeteringDistortionMode(): Int? = CameraMetadata.DISTORTION_CORRECTION_MODE_OFF.takeIf {
        activeVf() != null && meteringCharacteristics()?.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)
            ?.contains(it) == true
    }

    private fun meteringActiveArray(result: CaptureResult? = latestPreviewResult): SensorActiveArray? {
        val c = meteringCharacteristics() ?: return null
        val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.sensorBounds() ?: return null
        return MeteringGeometry.activeArray(active,
            c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)?.sensorBounds(),
            c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)?.isNotEmpty() == true,
            (result?.get(CaptureResult.DISTORTION_CORRECTION_MODE) ?: rawMeteringDistortionMode()) ==
                CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
    }

    /** Last mismatched-crop fallback logged, so a repeating stream logs it once per shape. */
    private var meteringCropFallbackLoggedFor: String? = null

    /** UI already removes aspect-fill overflow; only the stream's sensor crop belongs here. */
    private fun meteringCrop(result: CaptureResult? = latestPreviewResult): SensorActiveArray? {
        val active = meteringActiveArray(result) ?: return null
        val reported = result?.get(CaptureResult.SCALER_CROP_REGION)?.sensorBounds()
        val crop = MeteringGeometry.crop(active, reported)
        if (reported != null && crop == reported) {
            val interW = minOf(active.right, reported.right) - maxOf(active.left, reported.left)
            val interH = minOf(active.bottom, reported.bottom) - maxOf(active.top, reported.top)
            if (interW < 2 || interH < 2) {
                val shape = "active=$active reported=$reported -> crop=$crop route=$selectedCameraId"
                if (meteringCropFallbackLoggedFor != shape) {
                    meteringCropFallbackLoggedFor = shape
                    Log.w(LOG_TAG, "Metering crop fallback (active/reporting spaces disagree): $shape")
                }
            }
        }
        // RAW engines explicitly render the result crop. ISP outputs apply an additional
        // centered aspect crop in the HAL before the buffer reaches the ISP SurfaceView.
        val size = previewSize
        return if (activeVf() == null && size != null)
            MeteringGeometry.streamCrop(crop, size.width, size.height) else crop
    }

    /** Detail at the tap while [PhotoAutoFocus] checks the HAL's focus; free when no sweep runs. */
    private fun scoreTapFocus(image: Image) {
        val (x, y) = touchFocus.sweepPoint ?: return
        val c = characteristics ?: return
        if (viewfinder.width <= 0 || viewfinder.height <= 0) return
        val (u, v) = RawPreviewGeometry.sensorPoint((x / viewfinder.width).coerceIn(0f, 1f),
            (y / viewfinder.height).coerceIn(0f, 1f), c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0,
            c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT)
            .let { (su, sv) -> VfLensWarp.toSource(su, sv) }
        val timestamp = image.timestamp
        val score = sampleSafely("tap focus") { TapFocusSweep.score(image, c, u, v) } ?: return
        // Posted: the next step rebuilds the repeating request, never inside the RAW reader's loop.
        cameraHandler.post { touchFocus.onSweepImage(timestamp, score) }
    }

    private fun meteringRegion(viewX: Float, viewY: Float): MeteringRectangle? {
        val crop = meteringCrop() ?: return null
        if (viewfinder.width <= 0 || viewfinder.height <= 0) return null
        val opened = meteringCharacteristics()
        val region = MeteringGeometry.tap(viewX / viewfinder.width, viewY / viewfinder.height, crop,
            opened?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0,
            opened?.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT)
        if (region.right - region.left < 2 || region.bottom - region.top < 2) {
            // A 1x1 metering box is ignored by the HAL (it locks in place and
            // reports FOCUSED_LOCKED at the current distance), so refuse it
            // rather than fake a successful tap.
            Log.w(LOG_TAG, "Tap metering region degenerate: crop=$crop region=$region " +
                "route=$selectedCameraId view=${viewfinder.width}x${viewfinder.height}")
            return null
        }
        return MeteringRectangle(Rect(region.left, region.top, region.right, region.bottom),
            MeteringRectangle.METERING_WEIGHT_MAX)
    }

    /**
     * Mirrors an [aeRegion] write into the develop meter's tap-follow focus.
     * View-normalized like [meteringRegion]'s own first step (rotation and
     * mirroring only affect the sensor mapping, never view space). A null
     * [aeRegion] — metering back to full-frame — clears the focus so the
     * vote returns to the region center. Pushes to both VF engines; saves
     * read [developFocusView] when building their tuning.
     */
    private fun syncDevelopFocus(viewX: Float, viewY: Float) {
        val focus = if (aeRegion != null && viewfinder.width > 0 && viewfinder.height > 0) {
            (viewX / viewfinder.width).coerceIn(0f, 1f) to
                (viewY / viewfinder.height).coerceIn(0f, 1f)
        } else null
        updateDevelopFocus(focus)
    }

    private fun updateDevelopFocus(focus: Pair<Float, Float>?) {
        developFocusView = focus
        rawViewfinder?.setMeteringFocus(focus?.first, focus?.second)
        bguViewfinder?.setMeteringFocus(focus?.first, focus?.second)
    }

    /** Settings toggle for face-priority AF/AE. Drops the tracked face either way. */
    fun setFacePriorityEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setFacePriorityEnabled(enabled) }
            return
        }
        if (!faces.setEnabled(enabled)) return
        updateRepeatingRequest(preserveRawZslBuffer = true)
    }

    /** Settings toggle: taps steer continuous AF (AF-C point) instead of a one-shot AF-S lock. */
    fun setContinuousAfPointEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setContinuousAfPointEnabled(enabled) }
            return
        }
        if (touchFocus.continuousPoint == enabled) return
        touchFocus.continuousPoint = enabled
        if (touchFocus.continuousPointActive || touchFocus.active) resetMeteringTargets()
    }

    /** False before the first open, on lenses without face stats, or after a HAL rejection. */
    fun isFaceDetectSupported(): Boolean = faces.isSupported()

    private fun clearFaceState() = faces.clear()

    private inner class FaceTrackingHost : FaceTracking.Host {
        override fun nowMs(): Long = SystemClock.elapsedRealtime()
        override fun pushRegions() = updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
        override fun viewSize(): Pair<Int, Int> = viewfinder.width to viewfinder.height
        override fun sensorOrientation(): Int =
            characteristics?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        override fun frontFacing(): Boolean = characteristics?.get(CameraCharacteristics.LENS_FACING) ==
            CameraCharacteristics.LENS_FACING_FRONT
        override fun publish(boxes: List<FaceOverlayBox>) = onFaces(boxes)
    }

    /** FULL scores every face for the tracker; OFF is set explicitly so a toggle-off sticks. */
    private fun applyFaceDetectMode(builder: CaptureRequest.Builder) {
        val full = faces.requestedDetectFull() ?: return
        val mode = if (full)
            CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL
        else CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
        try {
            builder.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, mode)
        } catch (failure: IllegalArgumentException) {
            // A HAL that advertises faces but rejects the key must not break the
            // repeating stream: latch off for this session and run faceless.
            faces.markRejected()
            Log.w(LOG_TAG, "Face-detect mode rejected; running without faces", failure)
        }
    }

    /**
     * Tracks one HAL face across preview results and steers the AF/AE regions
     * at it. Camera thread; throttles both the repeating pushes (jittery boxes
     * must not rebuild the stream every frame) and the overlay publication.
     */
    private fun handlePreviewFaces(result: TotalCaptureResult) {
        if (!faces.enabled || faces.maxFaceCount <= 0 || faces.rejected) return
        val active = meteringActiveArray(result)?.rect() ?: return
        val crop = meteringCrop(result) ?: return
        val halFaces = result.get(CaptureResult.STATISTICS_FACES)
            ?.mapNotNull { halFaceIn(it, active) } ?: emptyList()
        faces.onPreviewFaces(
            halFaces,
            SensorActiveArray(active.left, active.top, active.right, active.bottom),
            crop
        )
    }

    private fun halFaceIn(face: Face, active: Rect): HalFace? {
        val bounds = face.bounds ?: return null
        val left = bounds.left.coerceIn(active.left, active.right)
        val top = bounds.top.coerceIn(active.top, active.bottom)
        val right = bounds.right.coerceIn(active.left, active.right)
        val bottom = bounds.bottom.coerceIn(active.top, active.bottom)
        if (right <= left || bottom <= top) return null
        return HalFace(left, top, right, bottom, face.score)
    }

    fun cycleIso() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::cycleIso)
            return
        }
        if (!manualSensorUsable()) {
            onState("ISO N/A")
            return
        }
        val range = LapisRootSession.isoRange(characteristics) ?: return
        val values = ISO_STEPS.filter { it >= range.lower && it <= range.upper * DigitalGain.MAX_FACTOR }
        selectedIso = nextValue(selectedIso, values)
        controlsChanged()
    }

    fun cycleShutter() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::cycleShutter)
            return
        }
        if (!manualSensorUsable()) {
            onState("SHUTTER N/A")
            return
        }
        val range = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return
        val values = SHUTTER_STEPS.filter(range::contains)
        selectedExposureNanos = nextValue(selectedExposureNanos, values)
        controlsChanged()
    }

    fun cycleWhiteBalance() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::cycleWhiteBalance)
            return
        }
        if (!supportsCapability(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING)) {
            onState("WB N/A")
            return
        }
        wbPresetsEnabled = false
        selectedWbKelvin = nextValue(selectedWbKelvin, WB_STEPS)
        controlsChanged()
    }

    fun cycleExposureCompensation() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::cycleExposureCompensation)
            return
        }
        if (selectedIso != null || selectedExposureNanos != null) {
            onState("EV NEEDS AUTO")
            return
        }
        val range = characteristics?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: return
        val values = exposureCompensationSteps(range.lower, range.upper)
        clearExposureHold()
        exposureCompensation = nextValue(exposureCompensation, values, includeAuto = false) ?: 0
        program.onUserChange()
        controlsChanged()
    }

    /**
     * Top-bar flash button: cycles still-capture flash OFF → ON → AUTO.
     * True flash fires on shutter (SINGLE under manual exposure, AE-driven
     * with precapture under hardware AE) — never continuous TORCH.
     */
    fun toggleTorch() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::toggleTorch)
            return
        }
        cycleFlashStill()
    }

    fun cycleFlashStill() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::cycleFlashStill)
            return
        }
        if (!isFlashAvailable()) {
            onState("FLASH N/A")
            return
        }
        flashStillMode = FlashStillPolicy.nextMode(flashStillMode, isAutoFlashAvailable())
        if (exposureHoldRequested && flashStillMode != FlashStillMode.OFF) {
            clearExposureHold()
            updateRepeatingRequest(preserveRawZslBuffer = true)
        }
        publishControls()
        onState(if (flashStillMode == FlashStillMode.OFF && !isAutoFlashAvailable())
            "FLASH OFF • AUTO NEEDS RAWLENS METERING" else "FLASH ${flashStillMode.name}")
    }

    fun flashStillMode(): FlashStillMode = flashStillMode

    private fun rawLensAutoExposureOwnsCapture(): Boolean = !isAutoFlashAvailable()

    // A no-HAL-AE route (X200U 35 mm, 2026-12-15) has no AE to run a flash
    // precapture: it timed out after 2 s every press. The RAW loop owns it.
    fun isAutoFlashAvailable(): Boolean = FlashStillPolicy.allowsAutoFlash(
        captureExposureMode.usesProgramAe || dynamicExposureSettings.enabled || autoRawAeActive(),
        ettr.settings.enabled && ettrModeAvailable()
    )

    private fun enforceAutoFlashAvailability() {
        val permitted = FlashStillPolicy.permittedMode(flashStillMode, isAutoFlashAvailable())
        if (permitted != flashStillMode) {
            flashStillMode = permitted
            publishControls()
            onState(FlashStillPolicy.AUTO_UNAVAILABLE_NOTE)
        }
    }

    /** Preview-assist torch only; still captures always resolve flash separately. */
    fun setTorchEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setTorchEnabled(enabled) }
            return
        }
        if (enabled && !isFlashAvailable()) {
            onState("FLASH N/A")
            return
        }
        torchEnabled = enabled
        controlsChanged()
    }

    fun isTorchEnabled(): Boolean = torchEnabled

    fun isFlashAvailable(): Boolean = lapisSessionSpec?.dcg!=true &&
        characteristics?.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true

    private fun oisAdvertised(): Boolean = characteristics
        ?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
        ?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) == true

    /** OIS ON may be requested: advertised by the HAL, or hidden and on trial / confirmed ([HiddenOisProbe]). */
    fun isOisSupported(): Boolean = oisAdvertised() || (hiddenOis.requestable && !profilePreviewIntent)

    /** Vendor request keys that look OIS-related, for logs (finds the vendor switch if the standard key is ignored). */
    private fun vendorOisRequestKeyNames(chars: CameraCharacteristics?): List<String> =
        runCatching {
            chars?.availableCaptureRequestKeys.orEmpty().map { it.name }
                .filter { it.contains('.') && !it.startsWith("android.") && it.contains("ois", ignoreCase = true) }
        }.getOrDefault(emptyList())

    /**
     * Hidden-OIS lenses re-centre the OIS on intent switches (see
     * [OisIntentPolicy]): stills keep the PREVIEW intent, and the repeating
     * request uses it too, so tap-focus triggers and the capture rebuild
     * never switch intent around an exposure.
     */
    private fun hiddenOisRecentres(): Boolean =
        OisIntentPolicy.recentres(oisMode, oisAdvertised(), hiddenOis.confirmed)

    private fun stillCaptureIntent(): Int =
        OisIntentPolicy.stillIntent(oisMode, oisAdvertised(), hiddenOis.confirmed)

    /** Stable settled AF distance while fresh; null when AF never settled stably. */
    private fun settledFocusDistance(nowMs: Long): Float? = settledFocus.settled(nowMs)

    fun oisMode(): OisMode = oisMode

    /**
     * Trusted-active for blur limits: the mode does not force OFF, and OIS is
     * advertised, probe-confirmed, or actually seen ON in preview results
     * (PhotonCamera Auto leaves the decision to the HAL; results are the proof).
     */
    fun isOisEnabled(): Boolean =
        oisMode.sendMode(nightTripodDetected()) != CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF &&
            oisAdvertised()

    /**
     * Probe-found OIS (not advertised) is still sent, but an echoed ON in the
     * results does not prove the lens holds through a still: moto tele id 5
     * HAL AE froze 50-60 ms and stills blurred only with OIS on. Cap the
     * frozen Auto merge pair at the no-OIS handheld limit.
     */
    private fun hiddenOisHandheldCap(metered: SensorExposure): SensorExposure {
        if (oisAdvertised() || !hiddenOis.confirmed) return metered
        if (oisMode.sendMode(nightTripodDetected()) == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF) return metered
        val sensorMax = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.upper
            ?: return metered
        val cap = resolveDynamicShutterLimit(DynamicExposureSettings(enabled = true), sensorMax)
        val isoMax = LapisRootSession.isoRange(characteristics)?.upper
        val capped = RequestExposure.capHandheld(metered, cap, isoMax)
        if (capped != metered) Log.i(LOG_TAG, "Hidden-OIS handheld cap: ${metered.iso}/${metered.exposureNanos}ns -> " +
            "${capped.iso}/${capped.exposureNanos}ns (cap ${cap}ns, isoMax $isoMax)")
        return capped
    }

    fun toggleOis() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::toggleOis)
            return
        }
        if (!isOisSupported()) {
            onState("OIS N/A")
            return
        }
        setOisMode(when (oisMode) {
            OisMode.AUTO -> OisMode.ON
            OisMode.ON -> OisMode.AUTO_TRIPOD
            OisMode.AUTO_TRIPOD -> OisMode.OFF
            OisMode.OFF -> OisMode.AUTO
        })
    }

    /**
     * Sets the PhotonCamera-style OIS Mode and rebuilds the repeating request
     * so the HAL applies it to the live preview now, not only at the next
     * camera open. Stored even when the current lens has no OIS (or the camera
     * is closed) and takes effect on the next OIS lens. Persistence is the
     * caller's job (Settings writes KEY_OIS_MODE).
     */
    fun setOisMode(mode: OisMode) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setOisMode(mode) }
            return
        }
        if (oisMode == mode) return
        oisMode = mode
        controlsChanged()
        onState("OIS ${mode.label.uppercase()}")
    }

    /** Avoid full-resolution RAW histogram work while the histogram UI is hidden. */
    fun setRawHistogramEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setRawHistogramEnabled(enabled) }
            return
        }
        scopes.setHistogramEnabled(enabled)
        updateRepeatingRequest(preserveRawZslBuffer = true)
    }

    /** AgX-curved (true, JPEG preview) vs linear-RAW (false, DNG) scope data. Follows the
     * capture format; both variants sample the same RAW stream, so no session rebuild. */
    fun setScopeAgxApplied(applied: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setScopeAgxApplied(applied) }
            return
        }
        scopes.setAgxApplied(applied)
    }

    /** The part of the picture the scopes measure: what a video take keeps, or null for all of it. */
    fun setScopeFrame(frame: RecordedFrame?) = scopes.setFrame(frame)

    /** Histogram vs waveform parade. Both sample the same RAW stream; no session rebuild. */
    fun setScopeMode(mode: ScopeMode) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setScopeMode(mode) }
            return
        }
        scopes.setMode(mode)
    }

    /** Focus-peaking master switch. Peaking samples the running RAW VF stream, so no session rebuild. */
    fun setFocusPeakingEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setFocusPeakingEnabled(enabled) }
            return
        }
        val wasActive = scopes.peakingActive()
        scopes.setPeakingEnabled(enabled)
        if (wasActive != scopes.peakingActive()) {
            updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
        }
    }

    /**
     * Edge-triggered peaking overlay visibility; call on the camera thread after
     * any change to manual focus or touch-focus state (see LiveScopes).
     */
    private fun publishPeakingActiveIfChanged() = scopes.publishPeakingActiveIfChanged()

    /** See [SamplerGuard]: one bad frame must never take down the session. */
    private inline fun <T> sampleSafely(tag: String, block: () -> T?): T? = samplerGuard.run(tag, block)

    private inner class LiveScopesHost : LiveScopes.Host {
        override fun jpegOutputSettings(): JpegOutputSettings = shownLook ?: this@RawCameraController.jpegOutputSettings
        override fun vfStats(): RawVfStats? = activeVf()?.snapshot()
        override fun ltmLive(): LtmLive? = activeVf()?.ltmLive()
        override fun manualFocusSet(): Boolean =
            running && selectedFocusDistanceDiopters != null && !touchFocus.usesManualFocusFallback
        override fun touchFocusActive(): Boolean = running && touchFocus.showsFocusAssistance
        override fun onRawHistogram(histogram: RgbHistogram) = this@RawCameraController.onRawHistogram(histogram)
        override fun onRawWaveform(waveform: RgbWaveform) = this@RawCameraController.onRawWaveform(waveform)
        override fun onFocusPeakingActive(active: Boolean) = this@RawCameraController.onFocusPeakingActive(active)
    }

    internal fun setRawExposureAssist(settings: RawExposureAssistSettings) {
        if (!isOnCameraThread()) { cameraHandler.post { setRawExposureAssist(settings) }; return }
        rawExposureAssist.configure(settings)
        updateRepeatingRequest(preserveRawZslBuffer = true)
    }

    fun setDynamicExposureSettings(settings: DynamicExposureSettings) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setDynamicExposureSettings(settings) }
            return
        }
        dynamicExposureSettings = settings.copy(
            enabled = settings.enabled || captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY,
            balance = settings.balance.coerceIn(0.25f, 4f)
        )
        enforceAutoFlashAvailability()
        publishControls()
        program.clearLivePair()
        updateRepeatingRequest()
    }

    fun getProgramAeProfile(): ProgramAeProfile = programAeProfile

    /**
     * False on cameras without manual sensor control: PROGRAM falls back to Android AE.
     * Settings closes the camera, so with none open this is the last camera's answer.
     */
    fun hasManualSensorControl(): Boolean =
        if (characteristics == null) lastManualSensorSupport
        else manualSensorUsable().also { lastManualSensorSupport = it }

    /** Newest ISO and shutter time the sensor reported; kept while the camera is closed. */
    fun lastMeteredExposure(): Pair<Int, Long> = lastIso to lastExposureNanos

    /** True until a camera says otherwise: never grey out settings for a camera not seen yet. */
    @Volatile private var lastManualSensorSupport = true

    fun setProgramAeProfile(profile: ProgramAeProfile) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setProgramAeProfile(profile) }
            return
        }
        programAeProfile = profile.validated()
        resetProgramExposure()
        refreshVfExposureBias()
        updateRepeatingRequest()
    }

    /** EV dial / PROGRAM bias moved: the VF meter adds the same offset as the save. */
    private fun refreshVfExposureBias() {
        val strength = adaptivePreviewStrength(captureExposureMode, jpegOutputSettings)
        val bias = developBiasEv(captureExposureMode)
        rawViewfinder?.setPreviewExposureStrength(strength, bias, developMaxLiftEv(captureExposureMode))
        bguViewfinder?.setPreviewExposureStrength(strength, bias, developMaxLiftEv(captureExposureMode))
    }

    private fun resetProgramExposure() {
        // A running loop keeps its brightness and only splits it anew: dropping the pair
        // hands the sensor back to HAL AE and loses the digital gain for a few frames.
        if (programLoopGeneration == lifecycleGeneration && programCustomActive() && !exposureHoldRequested &&
            repeatingSensorExposure != null
        ) {
            val setup = programSetup()
            if (setup != null && program.retune(setup.first, setup.second,
                    LapisRootSession.analogIsoMax(characteristics) ?: 0)) return
        }
        // Re-seed the live pair so a new balance/limits/lock takes effect immediately;
        // the next sampled RAW frame reconverges from the current sensor exposure.
        program.iso = null
        program.shutterNanos = null
        cancelProgramRampTick()
        program.resetLoop()
    }

    /** [lifecycleGeneration] of the last sample the PROGRAM loop took; another lens or session starts afresh. */
    private var programLoopGeneration = lifecycleGeneration - 1

    /** Live PROGRAM / shutter-priority / night profile with the EV dial, and its limits on this sensor. */
    private fun programSetup(): Pair<ProgramAeProfile, ExposureBalanceLimits>? {
        val c = characteristics ?: return null
        val isoRange = LapisRootSession.isoRange(c) ?: return null
        val shutterRange = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return null
        // AE runs OFF here, so the HAL never sees CONTROL_AE_EXPOSURE_COMPENSATION: the
        // user's EV trims this loop's target on top of the profile's own bias.
        val evStep = c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0f
        val activeProfile = effectiveProgramProfile()
        val profile = if (exposureCompensation != 0 && evStep > 0f)
            activeProfile.copy(evBias = activeProfile.evBias + exposureCompensation * evStep)
        else activeProfile
        val limits = ProgramAeSolver.resolveLimits(
            profile, isoRange.lower, isoRange.upper, shutterRange.lower, shutterRange.upper,
            autoSafeShutterNanos = { resolveDynamicShutterLimit(DynamicExposureSettings(enabled = true), shutterRange.upper) },
            autoSafeStartNanos = { photonCapStartNanos(shutterRange.upper) },
            autoSafeDarkNanos = { PhotonExposureRules.photoCaps(photonLensFactor(null)).second }
        ) ?: return null
        return profile to limits
    }

    private fun programCustomActive(): Boolean =
        programAeEngaged() &&
            !rawZslRequested && selectedIso == null && selectedExposureNanos == null &&
            captureExposureMode != CaptureExposureMode.MANUAL

    fun getEttrSettings(): EttrSettings = ettr.settings

    fun setEttrSettings(settings: EttrSettings) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setEttrSettings(settings) }
            return
        }
        ettr.settings = settings.copy(
            headroomEv = settings.headroomEv.coerceIn(EttrSettings.MIN_HEADROOM_EV, EttrSettings.MAX_HEADROOM_EV)
        )
        enforceAutoFlashAvailability()
        publishControls()
        if (!ettr.settings.enabled) clearEttrLiveState()
        ettr.lastUpdateMs = Long.MIN_VALUE
        updateRepeatingRequest()
    }

    /** Drops the converged ETTR pair; the enabled preference is preserved. */
    private fun clearEttrLiveState() = ettr.clearLive()

    /**
     * True when a RAW-measured ETTR pair is ready for the next forward capture.
     * ETTR is an AUTO-mode feature only: PROGRAM owns exposure through its own
     * RAW loop, MANUAL freezes the metered pair, and ZSL saves buffered frames
     * as metered.
     */
    private fun ettrModeAvailable(): Boolean =
        photoControlsBeforeVideo == null && captureExposureMode == CaptureExposureMode.AUTO

    private fun ettrCaptureActive(): Boolean =
        !exposureHoldRequested && ettr.settings.enabled && ettrModeAvailable() && !rawZslRequested &&
            selectedIso == null && selectedExposureNanos == null &&
            ettr.iso != null && ettr.shutterNanos != null

    /**
     * Dispatches one shared metering sample for the custom-AE loops. The caller is the
     * camera-thread ImageReader drain: it only decides *whether* a sample is due and
     * hands the frame over. Heavy Bayer sampling runs on [meteringExecutor] and the
     * resulting pair is applied back on the camera thread, so metering can never
     * stall RAW acquisition (a ~300 ms sample at 2 Hz used to occupy most of the
     * camera handler and backpressure the HAL into ~1 fps preview).
     *
     * At most one sample is ever in flight: while the executor is busy, frames are
     * closed immediately instead of queueing, bounding held gralloc buffers to one.
     * Stale results (lens switch, mode change, stop) are dropped by generation.
     */
    // Camera-thread only. One waiting image bounds gralloc ownership if results lag.
    private val meteringResults = MeteringResultWindow<TotalCaptureResult>()
    /**
     * ISO and shutter each frame was started with. An image usually arrives before its result; showing it
     * with the previous frame's result gave a flash on every exposure change. Used only while the camera
     * reports the exposures it was asked for ([startedExposuresTrue]).
     */
    private val startedExposures = MeteringResultWindow<Pair<Int, Long>>()
    private var startedExposuresTrue = false

    private fun askedExposure(request: CaptureRequest): Pair<Int, Long>? {
        if (lapisOwnExposure() ||
            request.get(CaptureRequest.CONTROL_AE_MODE) != CaptureRequest.CONTROL_AE_MODE_OFF) return null
        val iso = request.get(CaptureRequest.SENSOR_SENSITIVITY) ?: return null
        val nanos = request.get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: return null
        return if (iso > 0 && nanos > 0L) iso to nanos else null
    }

    private var meteringPending: Image? = null
    private var meteringPendingCharacteristics: CameraCharacteristics? = null
    private val meteringPairTimeout = Runnable { clearPendingMetering() }

    private fun clearPendingMetering() {
        cameraHandler.removeCallbacks(meteringPairTimeout)
        meteringPending?.let(RawImageOwnership::release)
        meteringPending = null
        meteringPendingCharacteristics = null
    }

    private fun noteMeteringResult(result: TotalCaptureResult) {
        val timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
        meteringResults.put(timestamp, result)
        val image = meteringPending ?: return
        if (image.timestamp != timestamp) return
        val c = meteringPendingCharacteristics ?: return
        meteringPending = null
        meteringPendingCharacteristics = null
        cameraHandler.removeCallbacks(meteringPairTimeout)
        dispatchMatchedMeteringSample(image, c, result)
    }

    private fun dispatchMeteringSample(image: Image, cameraCharacteristics: CameraCharacteristics) {
        val result = meteringResults[image.timestamp]
        if (result != null) {
            dispatchMatchedMeteringSample(image, cameraCharacteristics, result)
        } else if (meteringPending == null && !meteringInFlight.get()) {
            meteringPending = image
            meteringPendingCharacteristics = cameraCharacteristics
            cameraHandler.postDelayed(meteringPairTimeout, 250L)
        } else RawImageOwnership.release(image)
    }

    private fun dispatchMatchedMeteringSample(
        image: Image, cameraCharacteristics: CameraCharacteristics, result: TotalCaptureResult
    ) {
        // Physical metadata belongs to the RAW route when available.
        val frameResult = physicalCaptureResult(result, activePhysicalCameraId) ?: result
        val baselineIso = LapisRootSession.realIso(cameraCharacteristics, frameResult.get(CaptureResult.SENSOR_SENSITIVITY)) ?: 0
        val baselineShutter = frameResult.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
        if (baselineIso <= 0 || baselineShutter <= 0L) {
            RawImageOwnership.release(image)
            return
        }

        if (captureInProgress.get()) {
            RawImageOwnership.release(image)
            return
        }
        val now = SystemClock.elapsedRealtime()
        val wantProgram = programCustomActive() && !ettrCaptureActive()
        val wantEttr = ettr.settings.enabled && ettrModeAvailable() &&
            selectedIso == null && selectedExposureNanos == null
        val stuckDue = stuckExposure.due(now)
        if (!wantProgram && !wantEttr && !stuckDue) {
            RawImageOwnership.release(image)
            return
        }
        val programDue = wantProgram &&
            RawHistogramThrottle.shouldSample(
                now, program.lastUpdateMs,
                programMeteringInterval()
            )
        val ettrDue = wantEttr &&
            RawHistogramThrottle.shouldSample(
                now, ettr.lastUpdateMs,
                meteringInterval(if (ettr.converged) ETTR_CONVERGED_INTERVAL_MS else ETTR_UPDATE_INTERVAL_MS)
            )
        // Night Sight flow runs on viewfinder frames (~15 Hz), not at the meter's rate.
        // PROGRAM measures pairs of such frames with a pause between them, to save power.
        val programMotion = captureExposureMode == CaptureExposureMode.PROGRAM && smartExposureActive() &&
            programAeProfile.lockMode == ProgramLockMode.NONE
        val opensPair = programMotion && !motionPairOpen
        val nightMotionDue = wantProgram && (captureExposureMode == CaptureExposureMode.NIGHT || programMotion) &&
            SystemClock.elapsedRealtimeNanos() - nightMotionSampledNanos >=
            (if (opensPair) NightMotionMeter.PROGRAM_PAUSE_NANOS else NightMotionMeter.INTERVAL_NANOS)
        if ((!programDue && !ettrDue && !nightMotionDue && !stuckDue) || !meteringInFlight.compareAndSet(false, true)) {
            RawImageOwnership.release(image)
            return
        }
        if (programDue) program.lastUpdateMs = now
        if (ettrDue) ettr.lastUpdateMs = now
        if (stuckDue) stuckExposure.looking(now)
        if (nightMotionDue) {
            nightMotionSampledNanos = SystemClock.elapsedRealtimeNanos()
            motionPairOpen = opensPair
        }
        val noiseDue = programDue && smartExposureActive() && now - programNoiseMs >= PROGRAM_NOISE_INTERVAL_MS
        if (noiseDue) programNoiseMs = now
        val subject = if (programDue) programSubject(frameResult, image.width, image.height) else null
        val nightFaces = if (nightMotionDue) nightMotionFaces(frameResult) else emptyList()
        val generation = lifecycleGeneration
        val sampleShot = captureSequence.get()
        val sampleTimestamp = image.timestamp
        // Read now: the image is released when the sample ends, before the posted update runs.
        val imageWidth = image.width
        val imageHeight = image.height
        val meteringMode = effectiveProgramProfile().metering
        val meteringLevels = dngMetadataOverrides(selectedCameraId)
        try {
        meteringExecutor.execute {
            try {
                // Night motion metering: a green grid for preview flow (NightMotionMeter).
                // The flow itself runs here too, never on the camera thread (it would delay exposure pushes).
                val motionFlow = if (!nightMotionDue) Double.NaN else sampleSafely("night motion") {
                    val grid = nightMotionGrid(image)
                    if (opensPair) { nightMotion.open(grid); Double.NaN }
                    else nightMotion.measure(grid, nightFocalPx(imageWidth), nightFaces)
                } ?: Double.NaN
                // Timed from here: the cadence doubling below reacts to the exposure sample only,
                // so the night flow never slows the exposure loop.
                val sampleStartMs = SystemClock.elapsedRealtime()
                // ETTR needs full-density tails; PROGRAM alone is served by the
                // sparse region-cropped path, which shares one sample when both
                // loops are due.
                val sample = if (!programDue && !ettrDue && !stuckDue) null else sampleSafely("metering") {
                    if (ettrDue) RawEttrSampler.sample(image, cameraCharacteristics, frameResult, meteringLevels)
                    else RawEttrSampler.sampleProgram(
                        image, cameraCharacteristics, meteringMode, frameResult, meteringLevels, subject
                    )
                }
                    val sampleMs = SystemClock.elapsedRealtime() - sampleStartMs
                    if (sample != null) lastMeteringSampleMs = sampleMs
                    if (sampleMs > SICK_SAMPLE_LOG_MS) {
                        Log.w(LOG_TAG, "Slow RAW metering sample: ${sampleMs}ms (image ${imageWidth}x${imageHeight})")
                    } else if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
                        Log.d(LOG_TAG, "Metering sample ${sampleMs}ms ${imageWidth}x${imageHeight} " +
                            (if (ettrDue) "full" else "sparse"))
                    }
                    val noise = if (!noiseDue) null else sampleSafely("noise") {
                        RawEttrSampler.noise(image, cameraCharacteristics, frameResult, meteringLevels)
                    }
                    if (noise != null) cameraHandler.post {
                        if (generation == lifecycleGeneration) {
                            programNoise = ExposureQuality.Noise(noise.a, noise.b, baselineIso)
                            programNoiseGeneration = generation
                        }
                    }
                    if (nightMotionDue && !opensPair) cameraHandler.post {
                        if (generation == lifecycleGeneration && running && !destroyed) {
                            onNightMotionFrame(motionFlow)
                        }
                    }
                    if (sample != null) {
                        cameraHandler.post {
                            // A sample from before a shot must not move the exposure during or after it.
                            if (generation == lifecycleGeneration && running && !destroyed &&
                                !captureInProgress.get() && sampleShot == captureSequence.get()) {
                                if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
                                    Log.d(LOG_TAG, "Metering timestamp=$sampleTimestamp resultFrame=${result.frameNumber} " +
                                        "ISO=$baselineIso exposureNs=$baselineShutter latestISO=$lastIso latestExposureNs=$lastExposureNanos")
                                }
                                highlightMeter = HighlightFrames.Meter(generation, selectedCameraId,
                                    SystemClock.elapsedRealtime(), baselineIso, baselineShutter,
                                    sample.frameBins?.let(HighlightFrames::clipped)
                                        ?: HighlightFrames.clipped(sample.saturated, sample.totals))
                                if (programDue) updateProgramFromSample(sample, baselineIso, baselineShutter, frameResult)
                                if (ettrDue) updateEttrFromSample(sample, baselineIso, baselineShutter, frameResult)
                                if (stuckDue) onStuckExposureLook(sample, frameResult)
                            }
                        }
                    }
                } finally {
                    runCatching { RawImageOwnership.release(image) }
                    meteringInFlight.set(false)
                    cameraHandler.post { closeRetiredRawReaders() }
                }
            }
        } catch (_: RejectedExecutionException) {
            meteringInFlight.set(false)
            runCatching { RawImageOwnership.release(image) }
        }
    }

    /** PROGRAM reads often while the light changes, at the old pace at rest; a costly sample keeps a 1:4 duty. */
    private fun programMeteringInterval(): Long =
        (if (program.settled) PROGRAM_UPDATE_INTERVAL_MS else PROGRAM_MOVING_INTERVAL_MS)
            .coerceAtLeast(lastMeteringSampleMs * 4)

    // Smart exposure ([ExposureQuality]). Camera thread only.
    private var motionPairOpen = false
    private var programNoiseMs = 0L
    private var programNoise: ExposureQuality.Noise? = null
    private var programNoiseGeneration = -1

    private fun smartExposureActive(): Boolean = programAeProfile.smartExposure &&
        (captureExposureMode == CaptureExposureMode.PROGRAM || captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY)

    /** What [ExposureQuality] needs for the next press; null in NIGHT (its own schedule), when off or before a noise fit. */
    private fun exposureConditions(profile: ProgramAeProfile, flickerPeriodNanos: Long): ExposureQuality.Conditions? {
        if (!smartExposureActive()) return null
        val noise = programNoise?.takeIf { programNoiseGeneration == lifecycleGeneration } ?: return null
        val merge = !fullSizeStills && (hdrPlusSettings.enabled || mfsrSettings.enabled)
        // Only while the develop meter sets the photo's brightness in full; a RAW-only
        // or "as shot" picture would simply come out darker.
        val protect = captureFormat.includesJpeg &&
            adaptivePreviewStrength(captureExposureMode, jpegOutputSettings) == 1f &&
            profile.metering != ProgramMetering.HIGHLIGHT_WEIGHTED &&
            profile.brightnessTuning != ProgramBrightnessTuning.HIGHLIGHTS &&
            jpegOutputSettings.activeDLighting == ActiveDLighting.OFF
        return ExposureQuality.Conditions(
            noise = noise,
            radPerSec = if (captureExposureMode == CaptureExposureMode.PROGRAM)
                nightMotion.predictedRadPerSec(SystemClock.elapsedRealtimeNanos()) else null,
            blurBudget = RawEttrMeter.BASE_BLUR_ALLOWANCE_RADIANS * nightMotionFocalScale().coerceIn(0.25, 2.0),
            frames = if (merge) zslSelectedFrameCount(captureFormat).coerceAtLeast(1) else 1,
            mayProtect = protect,
            flickerPeriodNanos = flickerPeriodNanos,
        )
    }

    /** Tapped point, else the tracked face, in pixels of a RAW image [width] x [height]. */
    private fun programSubject(result: CaptureResult, width: Int, height: Int): IntArray? {
        val active = meteringActiveArray(result) ?: return null
        val rect = aeRegion?.rect ?: faces.region?.let { Rect(it.left, it.top, it.right, it.bottom) } ?: return null
        val spanX = (active.right - active.left).toDouble()
        val spanY = (active.bottom - active.top).toDouble()
        if (spanX <= 0.0 || spanY <= 0.0) return null
        val left = ((rect.left - active.left) / spanX * width).toInt().coerceIn(0, width)
        val top = ((rect.top - active.top) / spanY * height).toInt().coerceIn(0, height)
        val right = ((rect.right - active.left) / spanX * width).toInt().coerceIn(0, width)
        val bottom = ((rect.bottom - active.top) / spanY * height).toInt().coerceIn(0, height)
        return if (right - left >= 16 && bottom - top >= 16) intArrayOf(left, top, right, bottom) else null
    }

    /**
     * Effective metering cadence. Self-tuning: a slow sensor naturally serializes
     * through the single in-flight slot, so the base rate only doubles when one
     * sample costs more than the base interval itself. Fast devices are unaffected.
     */
    private fun meteringInterval(baseMs: Long): Long =
        if (lastMeteringSampleMs > baseMs) baseMs * 2 else baseMs

    /**
     * One PROGRAM custom-AE iteration: RAW brightness (center/average/spot per
     * profile) vs biased mid-gray target gives an EV shift; the closed-loop energy
     * is redistributed by balance/limits/locks directly into sensor ISO + shutter.
     * The repeating preview runs AE_OFF with this pair (see applyCameraControls),
     * so the next sample closes the loop.
     *
     * Runs on the camera thread; callers must sample off-thread (see
     * [dispatchMeteringSample]) and post the result here.
     */
    private fun updateProgramFromSample(sample: EttrRawSample, baselineIso: Int, baselineShutter: Long, frameResult: CaptureResult) {
        if (exposureHoldRequested || !programCustomActive() || ettrCaptureActive()) return
        val c = characteristics ?: return
        val (profile, limits) = programSetup() ?: return
        programLoopGeneration = lifecycleGeneration
        // The sampled frame's timestamp-matched exposure, as libcamera's
        // AGC measures against the device status of the frame it meters.
        val flicker = sceneFlickerPeriodNanos(frameResult)
        val step = program.onSample(
            sample, profile, limits, baselineIso, baselineShutter, flicker,
            lighting = jpegOutputSettings.activeDLighting,
            // Requests stop at the analog max in every mode (PhotonCamera snaps
            // shutter-limited ISO down to clean analog gain); the rest is float digital gain.
            analogIsoMax = LapisRootSession.analogIsoMax(c) ?: 0,
            quality = exposureConditions(profile, flicker)
        ) ?: return
        logProgramSplit(limits, flicker)
        if (step == ProgramAeLoop.Step.START) {
            programRampTick()
            Log.i(LOG_TAG, "PROGRAM start ISO ${program.iso} EXP ${program.shutterNanos?.let(::formatExposure)}")
        } else if (programRampCallback == null) {
            scheduleProgramRampTick()
        }
    }

    private var programSplitLogMs = 0L

    /** Why the shutter is what it is, every 2 s: for "ISO too high" / "blurred" reports. */
    private fun logProgramSplit(limits: ExposureBalanceLimits, flickerPeriodNanos: Long) {
        val now = SystemClock.elapsedRealtime()
        if (now - programSplitLogMs < PROGRAM_SPLIT_LOG_MS) return
        programSplitLogMs = now
        val motion = nightMotion.predictedRadPerSec(SystemClock.elapsedRealtimeNanos())
        Log.i(LOG_TAG, String.format(java.util.Locale.US,
            "PROGRAM split target ISO %d %.1fms cap=%s motion=%s (flow %.3f gyro %.3f rad/s) " +
                "shakeLimit=%.1fms lensLimit=%.1fms lamp=%.1fms ois=%b smart=%b",
            program.targetIso ?: 0, (program.targetShutterNanos ?: 0L) / 1e6,
            program.shutterCapNanos?.let { "%.1fms".format(java.util.Locale.US, it / 1e6) } ?: "none",
            motion?.let { "%.3f".format(java.util.Locale.US, it) } ?: "none",
            nightMotion.lastFlowRad, nightMotion.lastGyroRad,
            limits.shutterMaxNanos / 1e6, limits.darkShutterNanos / 1e6, flickerPeriodNanos / 1e6,
            stabiliserRuns(), smartExposureActive()))
    }

    /** Camera2 scene flicker (50/60 Hz) period for the AGC, 0 when none or unknown. */
    private fun sceneFlickerPeriodNanos(result: CaptureResult? = latestPreviewResult): Long =
        when (result?.get(CaptureResult.STATISTICS_SCENE_FLICKER)) {
            CaptureResult.STATISTICS_SCENE_FLICKER_50HZ -> 10_000_000L
            CaptureResult.STATISTICS_SCENE_FLICKER_60HZ -> 8_333_333L
            else -> 0L
        }

    /**
     * One AGC step per preview-frame interval: filter, split, push the live request.
     * Never batch missed steps: their intermediate exposures would not reach the sensor.
     * Reschedules itself until the filtered exposure settles in the stable
     * region; the next metering sample restarts it.
     */
    private fun programRampTick() {
        programRampCallback = null
        if (!programCustomActive() || ettrCaptureActive() || captureInProgress.get() ||
            !running || destroyed
        ) return
        if (touchFocus.scanning) {
            // A repeating rebuild mid-scan restarts the HAL AF sweep.
            // Defer the exposure glide until the touch lock settles or times out.
            scheduleProgramRampTick()
            return
        }
        val (changed, settled) = program.tick(1, previewFrameNanos() / 1e9) ?: return
        // A seeded or deadbanded pair reports "unchanged" although the repeating
        // request may still run HAL AE or an older pair: push until it carries it.
        val liveIso = program.iso
        val liveShutter = program.shutterNanos
        val stale = liveIso != null && liveShutter != null &&
            repeatingSensorExposure != SensorExposure(liveIso, liveShutter)
        if (changed || stale) pushProgramPairLive()
        if (!settled) scheduleProgramRampTick()
    }

    private fun previewFrameNanos(): Long =
        (latestPreviewResult?.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L).takeIf { it > 0L } ?: 33_333_333L

    private fun scheduleProgramRampTick() {
        cancelProgramRampTick()
        val generation = lifecycleGeneration
        programRampCallback = Runnable {
            programRampCallback = null
            if (generation == lifecycleGeneration) programRampTick()
        }.also {
            val frameNs = previewFrameNanos()
            // Round up so there is at most one new request per preview-frame interval.
            cameraHandler.postDelayed(it, (frameNs / 1_000_000L +
                if (frameNs % 1_000_000L != 0L) 1L else 0L).coerceAtLeast(1L))
        }
    }

    private fun cancelProgramRampTick() {
        programRampCallback?.let(cameraHandler::removeCallbacks)
        programRampCallback = null
    }

    /** Lightweight live push: rebuild only the repeating request with the gliding
     * pair. Unlike a full [updateRepeatingRequest], it never drains RAW buffers,
     * so per-frame exposure updates do not restart the RAW stream. */
    private fun pushProgramPairLive() {
        try {
            updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
        } catch (_: Exception) {
            cancelProgramRampTick()
            program.targetIso?.let { program.iso = it }
            program.targetShutterNanos?.let { program.shutterNanos = it }
        }
    }

    /**
     * One ETTR iteration from a shared RAW sample. The baseline is always the actual
     * sensor exposure from its matching capture result: when ETTR is active the
     * repeating preview already runs its pair, and PROGRAM is frozen, so the live
     * PROGRAM pair would be a stale value that was never applied.
     *
     * Runs on the camera thread; callers must sample off-thread (see
     * [dispatchMeteringSample]) and post the result here.
     */
    private fun updateEttrFromSample(sample: EttrRawSample, baselineIso: Int, baselineShutter: Long, frameResult: CaptureResult) {
        if (!ettr.settings.enabled || !ettrModeAvailable()) return
        if (captureInProgress.get()) return
        val levels = sample.levels
        if (baselineIso <= 0 || baselineShutter <= 0L || captureInProgress.get()) return
        val c = characteristics ?: return
        val isoRange = LapisRootSession.isoRange(c) ?: return
        val shutterRange = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return
        ettr.update(
            sample, baselineIso, baselineShutter,
            isoRange.lower, isoRange.upper, shutterRange.lower, shutterRange.upper,
            ettrSafeShutterCeiling(shutterRange.upper),
            sensorDynamicRangeEv(frameResult), lighting = jpegOutputSettings.activeDLighting
        )
    }

    /**
     * Engineering dynamic range at the current gain for Magic Lantern's SNR
     * limits: white over the read-noise floor sqrt(O), O averaged over the
     * Camera2 noise profile's channels (normalized units). NaN without one.
     */
    private fun sensorDynamicRangeEv(result: CaptureResult? = latestPreviewResult): Double {
        val profile = result?.get(CaptureResult.SENSOR_NOISE_PROFILE) ?: return Double.NaN
        val offset = profile.map { it.second }.filter { it > 0.0 }.average()
        return MagicLanternEttr.dynamicRangeEv(offset)
    }

    /** Auto handheld ceiling for ETTR, further clamped by live gyro motion. */
    private fun ettrSafeShutterCeiling(sensorMax: Long): Long {
        val c = characteristics ?: return sensorMax
        val shutterRange = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            ?: return sensorMax
        // Same focal-scaled 1/15 s auto policy as the Program curve; ETTR exposes
        // no separate ceiling control.
        val ceiling = resolveDynamicShutterLimit(
            DynamicExposureSettings(enabled = true), sensorMax
        )
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            ?.firstOrNull() ?: 4.75f
        val sensorWidth = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 7.1f
        val equiv = (36f / sensorWidth.coerceAtLeast(0.1f)) * focal
        return RawEttrMeter.safeShutterNanos(
            motionTracker.currentMotion(), equiv, isOisEnabled(),
            ceiling, shutterRange.lower, sensorMax
        )
    }

    fun setRawZslFrameCount(frameCount: Int) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setRawZslFrameCount(frameCount) }
            return
        }
        val selected = frameCount.coerceIn(1, MAX_ZSL_FRAMES)
        if (selected == rawZslFrameCount) return
        rawZslFrameCount = selected
        restartCameraForConfigurationChange()
    }

    fun setRawZslEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setRawZslEnabled(enabled) }
            return
        }
        if (photoControlsBeforeVideo != null && enabled) return
        val wasRawZslRequested = rawZslRequested
        rawZslRequested = enabled
        if (enabled && !wasRawZslRequested) {
            scopes.requestImmediateSample()
        }
        if (!enabled) {
            rawZslStreaming = false
            clearRawZslBuffer()
            updateRepeatingRequest(allowRawZsl = false)
            onState("RAW ZSL OFF")
        } else {
            rawZslDisabledForSession = false
            rawZslFallbackDetail = null
            zslHealth.clearLatches()
            if (rawZslCapacity == 0 && rawReaderHasZslBudget) {
                publishRawZslStatus(
                    RawZslState.FALLBACK,
                    ControllerDebugText.ZSL_NO_CAPACITY_DETAIL
                )
                onState("ZSL N/A • RAW")
            } else {
                updateRepeatingRequest()
                onState(if (rawZslStreaming) "ZSL WARMING" else "ZSL WAITING")
            }
        }
        publishRawZslStatus()
    }

    private data class PhotoControlsBeforeVideo(
        val mode: CaptureExposureMode,
        val manual: VideoManualSnapshot,
        val wbPresets: Boolean,
    )
    private var photoControlsBeforeVideo: PhotoControlsBeforeVideo? = null

    /** Temporary session state only: never rewrites photo preferences or merge settings. */
    fun beginVideoPreview() {
        if (!isOnCameraThread()) { cameraHandler.post(::beginVideoPreview); return }
        if (photoControlsBeforeVideo != null) return
        photoControlsBeforeVideo = PhotoControlsBeforeVideo(
            captureExposureMode, snapshotVideoManual(), wbPresetsEnabled)
        clearEttrLiveState()
        touchFocus.dropForManualFocus()
        applyCaptureExposureMode(CaptureExposureMode.AUTO)
        refreshCaptureExposureMode(restartCamera = vendorRawReaderActive)
    }

    fun endVideoPreview() {
        if (!isOnCameraThread()) { cameraHandler.post(::endVideoPreview); return }
        val saved = photoControlsBeforeVideo ?: return
        photoControlsBeforeVideo = null
        torchEnabled = false
        applyCaptureExposureMode(saved.mode)
        // Restore focus and exposure before submitting a request to the HAL.
        selectedIso = saved.manual.iso
        selectedExposureNanos = saved.manual.shutterNanos
        selectedWbKelvin = saved.manual.wbKelvin
        selectedWbPreset = saved.manual.wbPreset
        // Legacy HAL preset mode (no Kelvin / tint ruler) is retired: presets are now
        // Kelvin shortcuts in the WB panel, so a saved presets state starts on Kelvin.
        wbPresetsEnabled = false
        selectedFocusDistanceDiopters = saved.manual.focusDiopters
        exposureCompensation = saved.manual.evIndex ?: 0
        clampControlsToCamera()
        refreshCaptureExposureMode(
            restartCamera = XiaomiUltraRaw50.enabled(context) || OppoNativeFullRes.enabled(context) ||
                QualcommQuadRes.enabled(context) ||
                customRawReaderSize() != null || photoLens() != null
        )
    }

    fun setCaptureExposureMode(mode: CaptureExposureMode, shutterNanos: Long? = null) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setCaptureExposureMode(mode, shutterNanos) }
            return
        }
        if (shutterNanos != null) shutterPriorityNanos = shutterNanos
        applyCaptureExposureMode(mode)
        refreshCaptureExposureMode()
        // Night carries its own night-look depth into the VF meter.
        previewAgxLive(jpegOutputSettings)
    }

    private fun applyCaptureExposureMode(mode: CaptureExposureMode) {
        clearExposureHold()
        if (captureExposureMode != mode) {
            nightTripod.reset()
            nightMotion.reset()
            nightMotionLastNanos = 0L
        }
        captureExposureMode = mode
        enforceAutoFlashAvailability()
        val wasRawZslRequested = rawZslRequested
        rawZslRequested = mode == CaptureExposureMode.ZSL
        if (rawZslRequested && !wasRawZslRequested) {
            // The first paired RAW frame should immediately replace the processed-preview
            // histogram when entering ZSL, rather than waiting for the periodic throttle.
            scopes.requestImmediateSample()
        }
        dynamicExposureSettings = dynamicExposureSettings.copy(enabled = mode.usesProgramAe)
        program.clearLivePair()
        cancelProgramRampTick()
        program.resetLoop()
        ettr.lastUpdateMs = Long.MIN_VALUE
        if (mode != CaptureExposureMode.AUTO) {
            // ETTR is AUTO-only: drop any settled pair so returning to AUTO
            // reconverges from live metering instead of a stale exposure.
            // The enabled preference is kept and resumes automatically.
            clearEttrLiveState()
        }
        when (mode) {
            CaptureExposureMode.MANUAL -> {
                // Entering M freezes the currently metered pair, like a DSLR's manual mode.
                // A settled ETTR pair seeds it so manual starts from the optimal exposure.
                selectedIso = selectedIso ?: (if (ettrCaptureActive()) ettr.iso else null) ?: lastIso
                selectedExposureNanos = selectedExposureNanos
                    ?: (if (ettrCaptureActive()) ettr.shutterNanos else null) ?: lastExposureNanos
            }
            else -> {
                selectedIso = null
                selectedExposureNanos = null
            }
        }
        if (!rawZslRequested) {
            rawZslStreaming = false
            clearRawZslBuffer()
        } else {
            rawZslDisabledForSession = false
            rawZslFallbackDetail = null
            zslHealth.clearLatches()
        }
    }

    private fun refreshCaptureExposureMode(restartCamera: Boolean = false) {
        if (restartCamera) {
            ladder.reset()
            restartCameraForConfigurationChange()
        } else {
            updateRepeatingRequest(allowRawZsl = rawZslRequested)
        }
        publishControls()
        publishRawZslStatus()
        // The exposure mode feeds the VF adaptive-strength rule: re-push so the
        // JPEG preview tracks the development exposure of the new mode.
        pushVfRenderState()
    }

    fun cycleLens() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::cycleLens)
            return
        }
        if (rawCameraIds.size < 2 || captureInProgress.get()) {
            if (rawCameraIds.size < 2) onState("NO OTHER RAW LENS")
            return
        }
        val current = rawCameraIds.indexOf(selectedCameraId).coerceAtLeast(0)
        selectedCameraId = rawCameraIds[(current + 1) % rawCameraIds.size]
        afRegion = null; aeRegion = null
        updateDevelopFocus(null)
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    fun lensOptions(includeHidden: Boolean = false): List<LensOption> {
        val extended = LapisRootProfile.enabled(context) && "0" in rawCameraIds
        val mode = LapisRootProfile.mode(context)
        val options=rawCameraIds.map { id ->
            if(extended && id=="0") LensOption(id,"${mainLabel()} · 12.5 MP",id==selectedCameraId && mode==LapisRootProfile.Mode.NORMAL,
                "normal","Main camera, 12.5 megapixel RAW")
            else {
                val label = lensListStore.name(id) ?: if (cachedCameraRoute(id) != null) {
                    zoomLabel(id).also { switcherLabelCache[id] = it }
                } else switcherLabelCache[id] ?: "Camera $id"
                LensOption(id,label,id==selectedCameraId,experimental=experimentalLenses.isOpen(id,id))
            }
        }.toMutableList()
        if(extended) {
            val at=options.indexOfFirst { it.cameraId=="0" }+1
            options.add(at,LensOption("0","${mainLabel()} · 50 MP",selectedCameraId=="0" && mode==LapisRootProfile.Mode.FULL,
                "50mp","Main camera, 50 megapixel RAW"))
            options.add(at+1,LensOption("0","${mainLabel()} · 200→50 MP",selectedCameraId=="0" && mode==LapisRootProfile.Mode.HEXADECA_200,
                "200mp","Main camera, 200 megapixel grouped RAW, same-colour sums and rawr Quad Detail remosaic to 50 megapixel Bayer CFA, one shot"))
            options.add(at+2,LensOption("0","${mainLabel(2f)} · 200 MP",selectedCameraId=="0" && mode==LapisRootProfile.Mode.HEXA_2X,
                "200mp2x","Main camera, 2× from the 200 megapixel readout: centre crop, same-colour sums and Quad Detail remosaic to 12.5 MP Bayer, one shot"))
            options.add(at+3,LensOption("0","${mainLabel(4f)} · 200 MP",selectedCameraId=="0" && mode==LapisRootProfile.Mode.HEXA_4X,
                "200mp4x","Main camera, 4× from the 200 megapixel readout: centre crop, full-resolution 4×4 remosaic to 12.5 MP Bayer, one shot"))
            options.add(at+4,LensOption("0","${mainLabel(2f)} · SENSOR",selectedCameraId=="0" && mode==LapisRootProfile.Mode.CROP_2X,
                "2x","Main camera, 2× in-sensor crop RAW"))
            options.add(at+5,LensOption("0","${mainLabel(4f)} · SENSOR",selectedCameraId=="0" && mode==LapisRootProfile.Mode.CROP_4X,
                "4x","Main camera, 4× in-sensor crop RAW"))
        }
        if(extended) options.add(LensOption("0","${mainLabel()} · 60 FPS",selectedCameraId=="0" && mode==LapisRootProfile.Mode.VIDEO60,
            "video60","4080 × 2304 RAW10, up to 60 fps; occasional frame drops measured. Select recording frame rate separately."))
        if(extended) options.add(LensOption("0","${mainLabel()} · 120 FPS",selectedCameraId=="0" && mode==LapisRootProfile.Mode.VIDEO120,
            "video120","1920 × 1080 RAW10 at 120 fps (sensor mode 14, 8× binned). Slow motion."))
        if(extended) options.add(LensOption("0","${mainLabel(4f)} · DSG",selectedCameraId=="0" && mode==LapisRootProfile.Mode.CROP_4X_DSG,
            "4xdsg14","4× sensor crop, DCG RAW14, 4080 × 2304, ISO 50–200, 30 fps"))
        if(extended) options.add(LensOption("0","${mainLabel()} · DCG 16:9",selectedCameraId=="0" && mode==LapisRootProfile.Mode.DCG169,
            "dcg169","Full-field DCG RAW14, 4080 × 2304, shorter readout (less rolling shutter), ISO 50–800, 30 fps"))
        if(extended) options.add(LensOption("0","${mainLabel(2f)} · DSG",selectedCameraId=="0" && mode==LapisRootProfile.Mode.CROP_2X_DSG,
            "2xdsg14","2× sensor crop, DSG RAW14, 4080 × 2304, ISO 50–800, 30 fps"))
        if(extended) options.add(LensOption("0","${mainLabel()} · DCG14",selectedCameraId=="0" && mode==LapisRootProfile.Mode.DCG14,
            "dcg14","DCG/DSG 14-bit RAW, ISO 50–400, 30 fps sensor mode"))
        if(photoControlsBeforeVideo!=null) options.removeAll { it.readout=="50mp" || it.readout.orEmpty().startsWith("200mp") || it.readout=="2x" || it.readout=="4x" }
        // User-made virtual lenses sit right after their base route; the base itself
        // only reads as selected while no virtual lens on it is active.
        val active = virtualLensStore.activeOn(selectedCameraId)
        if (active != null) {
            options.replaceAll { option ->
                if (option.cameraId == active.baseCameraId && option.selected) option.copy(selected = false) else option
            }
        }
        virtualLensStore.all().filter { it.baseCameraId in rawCameraIds }.forEach { virtual ->
            val at = options.indexOfLast { it.cameraId == virtual.baseCameraId } + 1
            // Blank or automatic big text ("4×" / "96mm" of the base lens) follows the
            // zoom-or-focal switch; only text the user typed differently stays fixed.
            val rear = rawCameraIds.filter { !isFrontCamera(it) }.map(::opticalMetric)
            val metric = opticalMetric(virtual.baseCameraId)
            val auto = virtual.zoom.isBlank() || virtual.zoom == LensZoom.label(metric, rear) ||
                virtual.zoom == LensZoom.focalLabel(metric)
            val shown = if (auto) virtual.copy(zoom = zoomLabel(virtual.baseCameraId)) else virtual
            options.add(at, LensOption(virtual.baseCameraId, shown.switcherLabel,
                virtual.id == active?.id, virtual.settingsKey,
                virtual.description.ifBlank { "Custom lens on camera ${virtual.baseCameraId}" },
                experimentalLenses.isOpen(virtual.baseCameraId, virtual.settingsKey)))
        }
        val visible = if (extended && !includeHidden)
            options.filter { LapisRootProfile.showSwitcherLens(it, LapisRootProfile.lensVisible(context, it)) } else options
        // Always retain a way to select a camera if saved visibility is stale.
        return disambiguatedLensLabels(visible.ifEmpty { options.take(1) })
    }

    fun activeCameraId(): String? = selectedCameraId

    private var vfDistortionKey: String? = null
    private var vfDistortion: ProfileLensDistortion.Rational? = null
    /** Shown lens's profile calibration, looked up once per lens (camera thread). */
    private fun vfLensDistortion(): ProfileLensDistortion.Rational? {
        val key = selectedCameraId
        if (key != vfDistortionKey) {
            vfDistortionKey = key
            vfDistortion = ProfileLensDistortion.forCamera(key)
        }
        return vfDistortion
    }

    /** Advertised vendor keys for the open lens, backing the per-lens key editor. */
    fun vendorKeyType(name: String): VendorKeyType? =
        settingsVendorCharacteristics()?.let { VendorKeyAndroid.typeOf(it, name) }

    fun vendorKeyDiscovery(): List<DiscoveredVendorKey> {
        val chars = settingsVendorCharacteristics() ?: return emptyList()
        return VendorKeyAndroid.discover(chars)
    }


    /** Last session/request apply outcome for the editor readout. */
    fun vendorLastApply(): Pair<VendorKeyApplyReport?, VendorKeyApplyReport?> =
        lastVendorSessionReport to lastVendorRequestReport

    @Volatile private var rawFpsDiagnostic = "RAW preview FPS: waiting for camera"
    @Volatile private var measuredRawFpsDiagnostic = ""
    fun vendorRawFpsDiagnostic(): String = rawFpsDiagnostic + measuredRawFpsDiagnostic

    /**
     * Statics for Settings editors. Settings pauses the camera by default, which
     * nulls the live fields; resolve the selected route from CameraManager then so
     * editors don't read "not declared" (greyed DNG levels, FPS list without 60).
     */
    private fun settingsRoute(): CameraRoute? =
        selectedCameraId?.let { id -> runCatching { resolveCameraRoute(id) }.getOrNull() }

    private fun settingsCharacteristics(): CameraCharacteristics? =
        characteristics ?: settingsRoute()?.characteristics

    private fun settingsVendorCharacteristics(): CameraCharacteristics? =
        vendorKeyCharacteristics ?: settingsRoute()?.let { route ->
            if (route.physicalCameraId == null) route.characteristics
            else runCatching { cameraManager.getCameraCharacteristics(route.openCameraId) }
                .getOrDefault(route.characteristics)
        }

    fun vendorRawPreviewFpsRanges(): List<IntRange> =
        settingsVendorCharacteristics()?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            .orEmpty().map { it.lower..it.upper }

    fun vendorRawPreviewFpsOptions(): List<Int> {
        val ranges = settingsVendorCharacteristics()?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
        return listOf(24, 30, 48, 50, 60).filter { fps -> ranges.any { it.lower <= fps && it.upper == fps } }
    }

    /** True when saved session keys or opmode differ from what the open session loaded. */
    fun vendorSessionNeedsReopen(): Boolean {
        val route = selectedCameraId ?: return false
        if (route != vendorSessionRoute) return false
        val profile = try {
            vendorKeys(route)
        } catch (_: Exception) {
            return false
        }
        if (VendorKeyApply.fingerprint(profile.sessionEntries()) != (vendorSessionFingerprint ?: "")) return true
        val requestedMode = fullSizeSessionMode(profile.operatingMode)
        return requestedMode != (vendorSessionOpmode ?: 0) || profile.rawPreviewFps != vendorSessionRawFps
    }

    /** Throwaway-builder probe of one key against the live HAL. Result posts back on the camera thread. */
    fun probeVendorKey(entry: VendorKeyEntry, onResult: (VendorKeyProbeResult) -> Unit) {
        if (!isOnCameraThread()) {
            cameraHandler.post { probeVendorKey(entry, onResult) }
            return
        }
        val device = camera
        val chars = vendorKeyCharacteristics
        if (device == null || chars == null) {
            onResult(VendorKeyProbeResult(false, "Camera not open"))
            return
        }
        val builder = try {
            device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        } catch (failure: Exception) {
            onResult(VendorKeyProbeResult(false, "No builder ($failure)"))
            return
        }
        onResult(VendorKeyApply.probe(builder, chars, entry, activePhysicalCameraId))
    }

    /**
     * Rebuild the repeating request so edited REQUEST keys take effect
     * without reopening the camera. SESSION keys still need [reopenCamera].
     */
    fun refreshVendorKeys() {
        if (!isOnCameraThread()) {
            cameraHandler.post { refreshVendorKeys() }
            return
        }
        vendorKeyCharacteristics?.let { chars ->
            rawReader?.let { rawZslTargetFpsRange = chooseRawZslFpsRange(chars, Size(it.width, it.height)) }
        }
        updateRepeatingRequest()
    }

    /** Full stop/open cycle so edited SESSION keys load before session creation. */
    fun reopenCamera() {
        if (!isOnCameraThread()) {
            cameraHandler.post { reopenCamera() }
            return
        }
        restartCameraForConfigurationChange()
    }

    internal fun setXiaomiRaw50Enabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setXiaomiRaw50Enabled(enabled) }
            return
        }
        XiaomiUltraRaw50.setEnabled(context, enabled)
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    internal fun setOppoFullResEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setOppoFullResEnabled(enabled) }
            return
        }
        OppoNativeFullRes.setEnabled(context, enabled)
        if (enabled) QualcommQuadRes.setEnabled(context, false)
        // The hidden telephotos are listed only to the whitelisted package; drive the spoof with it.
        PackageSpoof.setPackageName(context, if (enabled) OppoNativeFullRes.TELE_PACKAGE else "")
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    /** PhotonCamera-style Quad Res; exclusive with the engineer-mode route (different HAL modes). */
    internal fun setQualcommQuadResEnabled(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setQualcommQuadResEnabled(enabled) }
            return
        }
        QualcommQuadRes.setEnabled(context, enabled)
        if (enabled) {
            OppoNativeFullRes.setEnabled(context, false)
            // Drop the spoof the engineer-mode route set; a user's own package stays.
            if (PackageSpoof.packageName(context) == OppoNativeFullRes.TELE_PACKAGE) PackageSpoof.setPackageName(context, "")
        }
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    /** Session mode of a full-size RAW session: Quad Res's 32777, the 14 Ultra's 36890, else the lens's. */
    private fun fullSizeSessionMode(lensMode: Int): Int = when {
        // Non-toggle sessions keep the lens's mode, except a stale 36890 a 13 Ultra / POCO F7
        // profile may carry: those phones select the full-res mode per still, not by session mode.
        !xiaomiRaw50Session -> XiaomiUltraRaw50.withoutUltraMode(lensMode)
        QualcommQuadRes.enabled(context) -> QualcommQuadRes.sessionMode(lensMode)
        OppoNativeFullRes.enabled(context) && rawStillOnlySession -> OppoNativeFullRes.sessionMode(lensMode)
        else -> XiaomiUltraRaw50.sessionMode(lensMode)
    }

    internal fun customRawReaderSizeSetting(): String? =
        rawSizePreferenceStore.customReaderSize(activeSettingsKey())

    internal fun setCustomRawReaderSize(cameraKey: String, size: String?) {
        rawSizePreferenceStore.setCustomReaderSize(cameraKey, size)
        cameraHandler.post {
            if (activeSettingsKey() == cameraKey && photoControlsBeforeVideo == null) {
                ladder.reset()
                restartCameraForConfigurationChange()
            }
        }
    }

    /** The demosaic check waits until no photo needs the save worker. */
    private fun runDueHgfCheck() {
        cameraHandler.removeCallbacks(hgfCheckStart)
        cameraHandler.postDelayed(hgfCheckStart, HGF_CHECK_PAUSE_MS)
    }

    /** A new photo waits for the whole check: it starts only after a pause in shooting. */
    private val hgfCheckStart = Runnable {
        try {
            if (!destroyed && pendingSaveCount.get() == 0)
                writer.execute { if (!destroyed && pendingSaveCount.get() == 0) rawDeveloper?.runDueHgfCheck() }
        } catch (_: RejectedExecutionException) { }
    }

    private fun prewarmHighlightsIfNeeded() {
        if (destroyed || pendingSaveCount.get() > 0 || !writer.queue.isEmpty() ||
            !captureFormat.includesJpeg || !jpegOutputSettings.hlReconstruction ||
            !highlightsPrewarmQueued.compareAndSet(false, true)) return
        try {
            writer.execute {
                try {
                    if (!destroyed && captureFormat.includesJpeg && jpegOutputSettings.hlReconstruction) {
                        val developer = rawDeveloper ?: RawDevelopmentCoordinator(context).also { rawDeveloper = it }
                        developer.prewarmHighlights()
                    }
                } finally { highlightsPrewarmQueued.set(false) }
            }
        } catch (_: RejectedExecutionException) { highlightsPrewarmQueued.set(false) }
    }

    fun prewarmRawDenoise() {
        val developer = rawDeveloper ?: RawDevelopmentCoordinator(context).also { rawDeveloper = it }
        developer.prewarmRawDenoise()
    }

    /** Camera-provided values shown in the guided DNG override editor. */
    fun dngMetadataDefaults(settingsKey: String? = null): DngMetadataDefaults {
        val active = settingsKey == null || settingsKey == activeSettingsKey()
        val baseId = settingsKey?.let { key ->
            VirtualLens.idFromReadout(key)?.let { virtualLensStore.get(it)?.baseCameraId } ?: key
        }
        val camera = if (active) settingsCharacteristics()
            else runCatching { cameraManager.getCameraCharacteristics(baseId!!) }.getOrNull()
        fun transform(key: CameraCharacteristics.Key<ColorSpaceTransform>): List<Double>? =
            camera?.get(key).toImmutableDoubles()?.toRowMajorList()
        val black = camera?.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { pattern ->
            IntArray(4).also { pattern.copyTo(it, 0) }.map(Int::toDouble)
        }
        val noise = latestPreviewResult?.takeIf { active }?.get(CaptureResult.SENSOR_NOISE_PROFILE)?.flatMap {
            listOf(it.first, it.second)
        }
        return DngMetadataDefaults(
            blackLevels = black,
            whiteLevel = camera?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toDouble(),
            colorMatrix1 = transform(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1),
            colorMatrix2 = transform(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2),
            cameraCalibration1 = transform(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1),
            cameraCalibration2 = transform(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2),
            forwardMatrix1 = transform(CameraCharacteristics.SENSOR_FORWARD_MATRIX1),
            forwardMatrix2 = transform(CameraCharacteristics.SENSOR_FORWARD_MATRIX2),
            noiseProfile = noise
        )
    }

    /**
     * Latest preview lens-shading grid for [cameraId], or null when the
     * preview runs on another camera or carries no usable map. RAW video
     * calls this on the UI thread before taking over the camera: the HAL map
     * is session-static, so any recent preview result will do, and each
     * recorded frame resamples it to its own crop as the per-frame
     * `lensShadingMap` triplet (see [CrawLensShading]). A null return
     * records without the map.
     */
    fun snapshotPreviewLensShading(cameraId: String): LensShadingSnapshot? {
        if (selectedCameraId != cameraId) return null
        val map = try {
            latestPreviewResult?.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
        } catch (_: Exception) {
            null
        } ?: return null
        val rows = map.rowCount
        val cols = map.columnCount
        if (rows <= 0 || cols <= 0) return null
        return try {
            val gains = FloatArray(map.gainFactorCount)
            map.copyGainFactors(gains, 0)
                LensShadingStrength.apply(gains)
            if (gains.size != rows * cols * 4 ||
                gains.any { !it.isFinite() || it < 1f }
            ) {
                return null
            }
            LensShadingSnapshot(rows, cols, ImmutableFloatValues(gains))
        } catch (_: Exception) {
            null
        }
    }

    fun selectLens(cameraId: String, readout: String? = null) {
        if (!isOnCameraThread()) {
            cameraHandler.post { selectLens(cameraId,readout) }
            return
        }
        if(cameraId !in rawCameraIds || captureInProgress.get()) return
        val previous=LapisRootProfile.mode(context)
        val previousVirtual=virtualLensStore.activeId()
        val virtualId=VirtualLens.idFromReadout(readout)?.takeIf { virtualLensStore.get(it)?.baseCameraId==cameraId }
        virtualLensStore.setActive(virtualId)
        if(cameraId=="0" && virtualId!=null && LapisRootProfile.enabled(context) &&
            previous!=LapisRootProfile.Mode.NORMAL) {
            // A virtual lens is a plain Camera2 route: drop any root readout mode.
            LapisRootProfile.select(context,LapisRootProfile.Mode.NORMAL)
            rawSizePreferenceStore.set("0","4080x3060")
        }
        if(cameraId=="0" && readout!=null && virtualId==null && LapisRootProfile.enabled(context)) {
            val picked=LapisRootProfile.fromArgument(readout)?:return
            LapisRootProfile.select(context,picked)
            rawSizePreferenceStore.set("0",if(picked==LapisRootProfile.Mode.FULL) "8160x6120" else "4080x3060")
        }
        val changedReadout=previous!=LapisRootProfile.mode(context) || previousVirtual!=virtualId
        if(cameraId==selectedCameraId && (camera!=null||opening) && !changedReadout)return
        deviceFaultRecovery.reset()
        cameraHandler.post { answerWatch.reset() }
        selectedCameraId = cameraId
        afRegion = null; aeRegion = null
        updateDevelopFocus(null)
        ladder.reset()
        rawOnlyStillTemplate = false
        publishControls()
        restartCameraForConfigurationChange()
    }

    /** Camera-thread restart used by lens and RAW stream configuration changes. */
    private fun restartCameraForConfigurationChange() {
        check(isOnCameraThread())
        val shouldRestart = running || opening || camera != null
        if (!shouldRestart) return
        stop()
        running = true
        lifecycleGeneration++
        open()
    }

    private val extendedShutterPreferences = context.getSharedPreferences("rawlens_extended_shutter", Context.MODE_PRIVATE)

    fun extendedManualShutterEnabled(): Boolean = extendedShutterPreferences.getBoolean(selectedCameraId, false)

    fun extendedManualShutterEnabled(cameraId: String): Boolean = extendedShutterPreferences.getBoolean(cameraId, false)

    fun setExtendedManualShutter(cameraId: String, enabled: Boolean) {
        if (cameraId == selectedCameraId) { setExtendedManualShutter(enabled); return }
        extendedShutterPreferences.edit().putBoolean(cameraId, enabled).apply()
    }

    fun setExtendedManualShutter(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setExtendedManualShutter(enabled) }
            return
        }
        extendedShutterPreferences.edit().putBoolean(selectedCameraId, enabled).apply()
        clampControlsToCamera()
        updateRepeatingRequest()
        publishControls()
    }

    private fun extendedStillExposure(): Boolean = extendedManualShutterEnabled() &&
        photoControlsBeforeVideo == null && lapisSessionSpec == null &&
        (selectedExposureNanos ?: 0L) >
            (characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.upper ?: Long.MAX_VALUE)

    private fun manualShutterMaximum(advertised: Long): Long =
        if (extendedManualShutterEnabled() && photoControlsBeforeVideo == null && lapisSessionSpec == null)
            maxOf(advertised, 30_000_000_000L) else advertised

    internal fun shutterPriorityRange(): ManualControlRange? {
        if (!hasManualSensorControl() || lapisCameraAeOnly()) return null
        val c = characteristics ?: return null
        if (c[CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE] == null) return null
        val range = c[CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE] ?: return null
        val frameMax = c[CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION]?.takeIf { it > 0L } ?: range.upper
        val hexadeca = selectedCameraId == "0" && LapisRootProfile.mode(context).isHexa
        val minimum = if (hexadeca) maxOf(range.lower, 100_000L) else range.lower
        val maximum = if (hexadeca) minOf(range.upper, frameMax, 1_000_000_000L) else minOf(range.upper, frameMax)
        if (maximum < minimum) return null
        return ManualControlRange(minimum, maximum, shutterPriorityNanos.coerceIn(minimum, maximum), false)
    }

    /** Shutter priority dialled longer than a live preview can run at. */
    private fun longShutterPriority(): Boolean = captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY &&
        (shutterPriorityRange()?.current ?: 0L) > LONG_STILL_PREVIEW_CAP_NS

    internal fun setShutterPrioritySpeed(nanos: Long) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setShutterPrioritySpeed(nanos) }
            return
        }
        if (captureExposureMode != CaptureExposureMode.SHUTTER_PRIORITY || shutterPriorityRange() == null) return
        if (shutterPriorityNanos == nanos) return
        clearExposureHold()
        shutterPriorityNanos = nanos
        resetProgramExposure()
        updateRepeatingRequest()
    }

    // ---- Night mode ([CaptureExposureMode.NIGHT]): preview runs the Program AE loop on a
    // neutral profile; stills (single and merge burst) re-split the same energy (NightExposure).
    private val nightTripod = NightExposure.TripodDetector()
    private val nightMotion = NightMotionMeter()
    private var nightMotionLastNanos = 0L
    @Volatile private var nightMotionSampledNanos = 0L

    /** HAL faces of [result] as frame fractions, for the night flow weighting (paper: faces weigh more). */
    private fun nightMotionFaces(result: CaptureResult): List<NightMotionMeter.Face> {
        val active = meteringActiveArray(result)?.rect() ?: return emptyList()
        if (active.width() <= 0 || active.height() <= 0) return emptyList()
        return result.get(CaptureResult.STATISTICS_FACES)?.mapNotNull { f ->
            val b = f.bounds ?: return@mapNotNull null
            NightMotionMeter.Face(
                ((b.left - active.left).toDouble() / active.width()).coerceIn(0.0, 1.0),
                ((b.top - active.top).toDouble() / active.height()).coerceIn(0.0, 1.0),
                ((b.right - active.left).toDouble() / active.width()).coerceIn(0.0, 1.0),
                ((b.bottom - active.top).toDouble() / active.height()).coerceIn(0.0, 1.0))
        }?.filter { it.right > it.left && it.bottom > it.top } ?: emptyList()
    }

    /** Green grid of a metered RAW16 frame for night flow; null on packed RAW (gyro only). */
    private fun nightMotionGrid(image: Image): NightMotionMeter.Grid? {
        val plane = image.planes.singleOrNull() ?: return null
        val c = characteristics ?: return null
        val cfa = c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: return null
        val black = c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p ->
            (0..3).sumOf { p.getOffsetForIndex(it and 1, it shr 1) } / 4f
        } ?: 0f
        return NightMotionMeter.grid(plane.buffer.duplicate().order(java.nio.ByteOrder.nativeOrder()),
            plane.rowStride, plane.pixelStride, image.width, image.height, cfa, black, image.timestamp)
    }

    /** Camera thread: one night motion measurement (gyro since the last one + the flow measured off-thread). */
    private fun onNightMotionFrame(flowRad: Double) {
        val now = SystemClock.elapsedRealtimeNanos()
        val from = if (nightMotionLastNanos > 0L && now - nightMotionLastNanos < NightMotionMeter.MAX_PAIR_NANOS)
            nightMotionLastNanos else now - NightMotionMeter.INTERVAL_NANOS
        nightMotionLastNanos = now
        val gyro = motionTracker.meanMotion(from, now) ?: motionTracker.currentMotion()
        // Only a stabiliser that runs takes shake away; a lens that merely has one does not.
        nightMotion.record(now, flowRad, gyro, stabiliserRuns())
    }

    /** "Auto" sends nothing and some phones then leave OIS off (Redmi log 2026-12-25): believe the results there. */
    private fun stabiliserRuns(): Boolean = isOisEnabled() && (oisActiveInResults ||
        oisMode.sendMode(nightTripodDetected()) == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON)

    /** Focal length in pixels of a frame [imageWidth] wide (sensor active width). */
    private fun nightFocalPx(imageWidth: Int): Double {
        val c = characteristics ?: return 0.0
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return 0.0
        val width = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: return 0.0
        return if (width > 0f) focal / width.toDouble() * imageWidth else 0.0
    }

    /** Lens blur scale for the motion budget (24 mm basis, as RawEttrMeter.safeShutterNanos). */
    private fun nightMotionFocalScale(): Double {
        val c = characteristics ?: return 1.0
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.75f
        val width = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 7.1f
        return 24.0 / ((36f / width.coerceAtLeast(0.1f)) * focal).coerceIn(10f, 200f)
    }

    /** Night Sight t = B / v from the motion history before the press, or null. */
    private fun nightMotionCapNanos(): Long? =
        nightMotion.capNanos(SystemClock.elapsedRealtimeNanos(), nightMotionFocalScale())

    /** Night re-split is live: the Program AE loop drives the sensor. */
    internal fun nightModeActive(): Boolean =
        captureExposureMode == CaptureExposureMode.NIGHT && programAeEngaged() &&
            selectedIso == null && selectedExposureNanos == null

    /**
     * The pair a night still gets right now (PROGRAM digital gain folded into
     * the split, as at the shutter), for the readout and the countdown.
     */
    private fun nightStillPair(): SensorExposure? {
        if (!nightModeActive()) return null
        val iso = program.iso ?: return null
        val shutter = program.shutterNanos ?: return null
        val total = iso.toDouble() * shutter * program.digitalGain.coerceAtLeast(1f)
        return nightStillExposure(SensorExposure(Math.ceil(total / shutter).toInt(), shutter))
    }

    fun nightTripodDetected(): Boolean = nightTripod.isTripod(SystemClock.elapsedRealtimeNanos())

    /** Gyro rate for the night "hold still" level indicator (rad/s). */
    fun currentShakeRadPerSec(): Float = motionTracker.currentMotion()

    /**
     * Mean gyro rate (rad/s) over [fromNanos, toNanos] in the elapsedRealtime
     * domain; the smoothed live rate when the window is shorter than the
     * sensor period; null when the tracker is stopped (no gyroscope).
     * The display focus-peaking overlay uses it to age its masks.
     */
    fun meanShakeRadPerSec(fromNanos: Long, toNanos: Long): Float? =
        if (motionTracker.isRunning())
            motionTracker.meanMotion(fromNanos, toNanos) ?: motionTracker.currentMotion()
        else null

    /**
     * Active lens focal length over the sensor's physical width (unitless):
     * times a full-frame width in pixels gives the focal length in those
     * pixels. 0 when unknown.
     */
    fun focalPerSensorWidth(): Float {
        val c = characteristics ?: return 0f
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return 0f
        val width = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: return 0f
        return if (width > 0f) focal / width else 0f
    }

    /** rawr: an OIS lens holds 1/15 s (and night 1/3 s) handheld at any focal length. */
    /** "Hold steady" on long lenses; set by the activity, as is the digital zoom of the viewfinder. */
    @Volatile var shakeHintEnabled = true
    @Volatile var digitalZoom = 1f
    private val shakeHint = ShakeHint()

    /** Camera thread, with every preview frame. [exposureNanos] is the shutter time on screen. */
    private fun tickShakeHint(exposureNanos: Long) {
        val now = SystemClock.elapsedRealtime()
        if (!shakeHint.due(now)) return
        // Night mode has its own hold-still countdown; a running photo needs no new message.
        if (!shakeHintEnabled || photoControlsBeforeVideo != null || captureInProgress.get() ||
            captureExposureMode == CaptureExposureMode.NIGHT || !motionTracker.isRunning()) return shakeHint.reset()
        val focal = characteristics?.let { VfLensFocal.of(it) } ?: return
        val risk = ShakeHint.risk(focal * digitalZoom, exposureNanos,
            motionTracker.jitter(SystemClock.elapsedRealtimeNanos()), isOisEnabled())
        if (shakeHint.show(now, risk)) onState("HOLD STEADY")
    }

    private fun lensHasOis(): Boolean =
        characteristics?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
            ?.any { it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON } == true

    /**
     * PhotonCamera getDynamicScalingFactor for a night still: focal (24 mm /
     * EFL — OIS does not exempt night caps in PhotonCamera) x stability
     * (100 / max(shakiness, 25) mrad/s, skipped on a tripod), quarter-stop
     * quantized by [PhotonExposureRules.dynamicFactor]. PhotonCamera clamps
     * handheld night to at most 1.0 inside the split.
     */
    private fun nightDynamicFactor(tripod: Boolean): Double {
        val c = characteristics ?: return 1.0
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.75f
        val width = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 7.1f
        val efl = (36f / width.coerceAtLeast(0.1f)) * focal
        val shakiness = if (tripod) null else motionTracker.filteredShakiness()
            .takeIf { it >= 0f && motionTracker.isRunning() }?.toDouble()
        return PhotonExposureRules.dynamicFactor(efl.toDouble(), 1.0, false, shakiness)
    }

    private fun nightStillExposure(base: SensorExposure): SensorExposure {
        val c = characteristics ?: return base
        val isoRange = LapisRootSession.isoRange(c) ?: return base
        val timeRange = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return base
        val frameMax = c.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)?.takeIf { it > 0L } ?: timeRange.upper
        // Night requests stop at the analog max too; DigitalGain carries the rest.
        val analogMax = LapisRootSession.analogIsoMax(c)
            ?.takeIf { it > 0 }?.coerceIn(isoRange.lower, isoRange.upper) ?: isoRange.upper
        val tripod = nightTripodDetected()
        val pair = NightExposure.split(
            base.iso, base.exposureNanos, isoRange.lower, analogMax,
            timeRange.lower, minOf(timeRange.upper, frameMax),
            tripod = tripod, dynamicFactor = nightDynamicFactor(tripod),
            motionCapNanos = nightMotionCapNanos()
        )
        return SensorExposure(pair.iso, pair.exposureNanos).also {
            it.programDriven = base.programDriven
            it.ettrDriven = base.ettrDriven
        }
    }

    /**
     * Night countdown estimate for the shutter UI: frames the next press takes
     * (merge burst count or 1) and the night shutter each one gets.
     */
    fun nightCapturePlan(): kotlin.Pair<Int, Long>? {
        val merge = !fullSizeStills && (hdrPlusSettings.enabled || mfsrSettings.enabled)
        val nightShutter = nightStillPair()?.exposureNanos ?: return null
        val frames = if (merge) NightExposure.burstFrames(nightMemoryFrames(zslSelectedFrameCount(captureFormat)), nightShutter) else 1
        return frames to nightShutter
    }

    /**
     * Night Sight frame budget: "6 seconds divided by the exposure time, limited to a
     * maximum number of frames set by the device's memory constraints" (Liba Sec. 2).
     * Memory here = what the RAW reader can hold for a merge right now; never below
     * the user's own count.
     */
    private fun nightMemoryFrames(userCount: Int): Int {
        var n = userCount
        while (n < MAX_ZSL_FRAMES && photoMergeFitsReader(n + 1)) n++
        return n
    }

    /** Night Sight: 6 s / exposure frames, up to the memory limit ([nightMemoryFrames]). */
    private fun nightBurstFrames(count: Int): Int {
        if (!nightModeActive()) return count
        return nightCapturePlan()?.let { (frames, shutter) ->
            frames.also {
                if (it != count) Log.i(LOG_TAG, "NIGHT burst $count->$it frames at ${formatExposure(shutter)} (6 s / exposure, memory cap)")
            }
        } ?: count
    }

    private fun effectiveProgramProfile(): ProgramAeProfile {
        // Night has its own neutral profile: no P locks, bias, limits or metering choice.
        if (captureExposureMode == CaptureExposureMode.NIGHT) return NIGHT_PROFILE
        val profile = programAeProfile
        val shutter = if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY)
            shutterPriorityRange()?.current else null
        return if (shutter == null) profile else profile.forShutterPriority(shutter)
    }

    fun manualControlRange(control: ManualControl): ManualControlRange? {
        if(lapisCameraAeOnly() && (control==ManualControl.ISO || control==ManualControl.SHUTTER))return null
        if (control == ManualControl.SHUTTER && captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY)
            return shutterPriorityRange()
        return when (control) {
        ManualControl.ISO -> {
            if (!manualSensorUsable()) return null
            val range = LapisRootSession.isoRange(characteristics)
                ?: return null
            val maxIso = range.upper * DigitalGain.MAX_FACTOR
            ManualControlRange(
                range.lower.toLong(), maxIso.toLong(),
                (selectedIso ?: lastIso).coerceIn(range.lower, maxIso).toLong(),
                selectedIso == null
            )
        }
        ManualControl.SHUTTER -> {
            if (!manualSensorUsable()) return null
            val range = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
                ?: return null
            ManualControlRange(
                range.lower, manualShutterMaximum(range.upper),
                (selectedExposureNanos ?: lastExposureNanos).coerceIn(range.lower, manualShutterMaximum(range.upper)),
                selectedExposureNanos == null
            )
        }
        ManualControl.WHITE_BALANCE -> {
            if (wbPresetsEnabled) return ManualControlRange(0, 0, 0, selectedWbPreset == CaptureRequest.CONTROL_AWB_MODE_AUTO)
            if (characteristics?.let { CameraWhiteBalance.pipelineSetting(it, 5500) } == null) return null
            ManualControlRange(
                MIN_WB_KELVIN.toLong(), MAX_WB_KELVIN.toLong(),
                (selectedWbKelvin ?: 5500).toLong(), selectedWbKelvin == null
            )
        }
        ManualControl.FOCUS_DISTANCE -> {
            val minimumDistance = characteristics?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)
                ?.takeIf { it > 0f } ?: return null
            ManualControlRange(
                0L, (minimumDistance * FOCUS_DISTANCE_SCALE).toLong(),
                ((snapshotVideoMeteredFocus() ?: 0f).coerceIn(0f, minimumDistance) *
                    FOCUS_DISTANCE_SCALE).toLong(),
                selectedFocusDistanceDiopters == null
            )
        }
        ManualControl.EXPOSURE_COMPENSATION -> {
            val range = characteristics?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
                ?: return null
            ManualControlRange(
                range.lower.toLong(), range.upper.toLong(), exposureCompensation.toLong(),
                exposureCompensation == 0
            )
        }
        }
    }

    fun setManualControl(control: ManualControl, value: Long?) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setManualControl(control, value) }
            return
        }
        if(lapisCameraAeOnly() && (control==ManualControl.ISO || control==ManualControl.SHUTTER)) {
            onState("DCG14 VIDEO USES AUTO EXPOSURE")
            return
        }
        var focusModeChanged = false
        when (control) {
            ManualControl.ISO -> {
                clearExposureHold()
                selectedIso = value?.toInt()
            }
            ManualControl.SHUTTER -> {
                clearExposureHold()
                selectedExposureNanos = value
            }
            ManualControl.WHITE_BALANCE -> {
                wbPresetsEnabled = false
                selectedWbKelvin = value?.toInt()?.let { ManualWhiteBalance.quantise(it) }
                    ?.coerceIn(MIN_WB_KELVIN, MAX_WB_KELVIN)
                refreshWbOverride()
            }
            ManualControl.FOCUS_DISTANCE -> {
                val minimumDistance = characteristics?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
                val previous = selectedFocusDistanceDiopters
                val next = value?.let { raw ->
                    (raw.toFloat() / FOCUS_DISTANCE_SCALE).coerceIn(0f, minimumDistance)
                }
                val takingOverAf = next != null && (previous == null || touchFocus.active || touchFocus.usesManualFocusFallback)
                if (previous == next && !takingOverAf) return
                selectedFocusDistanceDiopters = next
                focusModeChanged = takingOverAf || next == null
                if (takingOverAf) touchFocus.dropForManualFocus()
                if (focusModeChanged) {
                    Log.i(LOG_TAG, if (next == null) "Manual focus cleared (AF back to auto)"
                        else "Manual focus engaged (AF off)")
                }
            }
            ManualControl.EXPOSURE_COMPENSATION -> {
                clearExposureHold()
                exposureCompensation = value?.toInt() ?: 0
                program.onUserChange()
            }
        }
        if (focusModeChanged) scopes.refreshPeaking()
        clampControlsToCamera()
        // A position change within MF only needs a new repeating request. Keep
        // queued RAW preview frames flowing while the lens moves.
        controlsChanged(light = control == ManualControl.FOCUS_DISTANCE && !focusModeChanged)
    }

    fun exposureCompensationStops(index: Long): Float {
        val step = characteristics?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)
            ?: return 0f
        return index * step.toFloat()
    }

    /**
     * Video handoff: manual photo selections shared with RAW/Encoded Video takes.
     * Called on the UI thread before [stop] takes the camera; reads mirror
     * [manualControlRange] (stale by one frame at worst, same as the chips).
     */
    fun snapshotVideoManual(): VideoManualSnapshot = VideoManualSnapshot(
        iso = selectedIso,
        shutterNanos = selectedExposureNanos,
        wbKelvin = selectedWbKelvin.takeUnless { wbPresetsEnabled },
        wbPreset = if (wbPresetsEnabled) selectedWbPreset else CaptureRequest.CONTROL_AWB_MODE_AUTO,
        focusDiopters = selectedFocusDistanceDiopters,
        evIndex = exposureCompensation.takeIf { it != 0 },
        torch = torchEnabled,
    )

    /** Metered preview fallback frozen when a lock-on-record switch is on. */
    fun snapshotVideoMeteredIso(): Int = selectedIso ?: lastIso

    fun snapshotVideoMeteredShutter(): Long = selectedExposureNanos ?: lastExposureNanos

    fun snapshotVideoMeteredFocus(): Float? =
        selectedFocusDistanceDiopters
            ?: runCatching { latestSensorValue(CaptureResult.LENS_FOCUS_DISTANCE) }.getOrNull()

    /** The open lens has no focus motor; null while no lens is open. */
    fun isFixedFocus(): Boolean? = characteristics?.let {
        (it.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) <= 0f
    }

    fun reloadLenses() {
        if (!isOnCameraThread()) {
            cameraHandler.post(::reloadLenses)
            return
        }
        selectedCameraId = null
        ladder.reset()
        // Explicit re-discovery re-probes every saved lens, so a rejection
        // recorded earlier (possibly against a half-initialized camera
        // service) must not pin any lens out.
        ladder.clearDenylist()
        lensVerdicts.clearRawRefusals()
        rawRefusals.clear()
        rawCrashSuspect = null
        restartCameraForConfigurationChange()
    }

    private fun controlsChanged(light: Boolean = false) {
        refreshVfExposureBias()
        publishControls()
        updateRepeatingRequest(preserveRawZslBuffer = true, light = light)
    }

    /** Which RAW consumers should run now. Camera thread only. */
    private fun rawStreamPlan(allowRawZsl: Boolean): RawStreamPlan {
        // Queued DNG/JPEG saves must not stop the live RAW streams: their buffers
        // are pre-allocated and bounded, and a 6-frame JPEG burst would otherwise
        // leave the viewfinder without RAW (stale scope graph) for the
        // whole development queue. Only an active forward capture stops them.
        // A transient ZSL cooldown parks the ring exactly like the latched
        // fallback while it runs (see [RawStreamPlan] for each stream's rule).
        return RawStreamPlan.plan(
            RawStreamPlan.Inputs(
                allowRawZsl = allowRawZsl,
                zslRestartFitsReader = zslRestartFitsReader(),
                // At rest the few RAW frames are seconds apart: useless for a burst. The ring refills on wake.
                zslRequested = rawZslRequested && !(rawDuty.resting && restsByInterleaving) && !xiaomiFullResRawActive && !extendedStillExposure() && !longShutterPriority(),
                zslBlocked = isRawZslBlocked(),
                zslCapacity = rawZslCapacity,
                readerPresent = rawReader != null,
                rawRetryReady = SystemClock.elapsedRealtime() >= rawPreviewRetryUntilMs,
                captureInProgress = captureInProgress.get(),
                stillExecuting = cameraCaptureSequenceActive || activeFramesRemaining.get() > 0,
                histogramEnabled = scopes.histogramEnabled || rawExposureAssist.settings.enabled || scopes.peakingActive(),
                histogramDisabledForSession = rawHistogramDisabledForSession,
                ettrEnabled = ettr.settings.enabled,
                ettrModeAvailable = ettrModeAvailable(),
                manualIsoOrShutter = selectedIso != null || selectedExposureNanos != null,
                exposureModeManual = captureExposureMode == CaptureExposureMode.MANUAL,
                programCustomActive = programCustomActive(),
                hasRawViewfinder = rawViewfinder != null || bguViewfinder != null,
                rawStillOnly = rawStillOnlySession,
            )
        )
    }

    private fun updateRepeatingRequest(
        allowRawZsl: Boolean = true,
        preserveRawZslBuffer: Boolean = false,
        light: Boolean = false
    ) {
        if (!isOnCameraThread()) {
            cameraHandler.post { updateRepeatingRequest(allowRawZsl, preserveRawZslBuffer, light) }
            return
        }
        if (photoBusy) return // ends with a fresh repeating request
        val device = camera ?: return
        val currentSession = session ?: return
        if (SessionStreamSelection.needsZslReaderUpgrade(needsBurstReaderBudget(), rawReaderHasZslBudget,
                captureInProgress.get(), pendingSaveCount.get())) {
            Log.i(LOG_TAG, "Expanding RAW reader for requested burst / merge")
            restartCameraForConfigurationChange()
            return
        }
        // Null in RAW-only sessions: the repeating request then carries the
        // RAW target alone and the RAW viewfinder is the only display.
        val surface = previewSurface
        val reader = rawReader
        val generation = lifecycleGeneration
        val plan = rawStreamPlan(allowRawZsl)
        val useRawZsl = plan.zsl
        val useRawHistogram = plan.histogram
        val useRawEttr = plan.ettr
        val useRawProgram = plan.program
        val useRawViewfinder = plan.viewfinder
        val useRawStream = plan.anyRaw
        try {
            val preserveBuffer = preserveRawZslBuffer && rawZslStreaming && useRawZsl
            // Keep existing paired candidates through benign control changes (tap focus and
            // dynamic AE). Only transition frames are discarded; the ring stays ready.
            rawZslStreaming = false
            rawHistogramStreaming = false
            ettrStreaming = false
            programStreaming = false
            val requestEpoch = if (light) rawZslRequestEpoch else ++rawZslRequestEpoch
            // Light pushes only swap the live pair: never disturb buffered/draining RAW.
            if (!light && !preserveBuffer) {
                clearRawZslBuffer()
                if (activeFramesRemaining.get() <= 0) closeUnmatchedRawImages()
                drainQueuedRawImages(reader)
            }
            // Keep the ISP preview on a real PREVIEW request even while RAW ZSL is active.
            // Several Camera2 HALs treat TEMPLATE_ZERO_SHUTTER_LAG as a reprocessing/still path
            // and stop advancing the preview target once a full-resolution RAW target is added.
            // RAW ZSL here is app-operated (our ImageReader + ring buffer), so PREVIEW is the
            // correct repeating template and both targets continue to receive every frame.
            // P1 RAW-only scope (intentional): TEMPLATE_ZERO_SHUTTER_LAG,
            // high-speed/offline/extension/concurrent/injection sessions and
            // InputConfiguration reprocessing stay unsupported — this app runs
            // one SESSION_REGULAR RAW+preview session per lens, no YUV/ISP
            // pipelines. The ZSL *intent* below only tells 3A scheduling that
            // these PREVIEW-template frames back a zero-shutter-lag pipeline.
            val template = if (surface == null && rawOnlyStillTemplate) CameraDevice.TEMPLATE_STILL_CAPTURE
                else CameraDevice.TEMPLATE_PREVIEW
            val rawPeriod = if (surface == null || !restsByInterleaving) RAW_ZSL_REQUEST_PERIOD else rawDuty.period
            // Same intent and frame rate at rest: a switch would make some HALs stumble.
            val zslIntent = useRawZsl || (rawDuty.resting && restsByInterleaving && rawZslRequested)
            val explicitFps = runCatching { vendorKeys(selectedCameraId).rawPreviewFps }.getOrDefault(0)
            // 13 Ultra: the HAL's own frame rate on every lens, as on its pinned route.
            val ultra13Photo = photoControlsBeforeVideo == null && XiaomiUltraRaw50.is13Ultra()
            // Rawr Device AE lets the HAL trade preview cadence for exposure time.
            val photoDeviceAe = photoControlsBeforeVideo == null &&
                (captureExposureMode == CaptureExposureMode.AUTO || captureExposureMode == CaptureExposureMode.ZSL)
            val deviceAeRange = if (photoDeviceAe && !rawStreamCompatMode && !pinnedPhysicalRoute && !ultra13Photo && !xiaomiRaw50Session && explicitFps == 0 &&
                lapisSessionSpec == null && flashRepeatingAeModeOverride == null
            ) flexibleAeRange() else null
            fun previewRequest(includeRaw: Boolean): CaptureRequest =
                createSensorRequest(device, template).apply {
                surface?.let { addTarget(it) }
                if (includeRaw) addTarget(reader!!.surface)
                if (companionTargeted) companionReader?.let { addTarget(it.surface) }
                setTag(includeRaw)
                applyCameraControls(this, deviceAeFpsRange = deviceAeRange)
                // Shutter priority: AE keeps tracking the full pair, only the preview request is shortened.
                val longPriorityPair = if (longShutterPriority()) sensorPair() else null
                if (shortPreviewDuringStill || longPriorityPair != null) {
                    // Brightness kept by trading exposure for gain (capped at
                    // the sensor maximum): during a long burst, and for a long shutter-priority dial.
                    val ns = get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: 0L
                    val iso = get(CaptureRequest.SENSOR_SENSITIVITY)
                    if (ns > LONG_STILL_PREVIEW_CAP_NS) {
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, LONG_STILL_PREVIEW_CAP_NS)
                        set(CaptureRequest.SENSOR_FRAME_DURATION, LONG_STILL_PREVIEW_CAP_NS)
                        if (iso != null) {
                            val maxIso = LapisRootSession.isoRange(characteristics)?.upper ?: iso
                            set(CaptureRequest.SENSOR_SENSITIVITY,
                                (iso.toLong() * ns / LONG_STILL_PREVIEW_CAP_NS).coerceAtMost(maxIso.toLong()).toInt())
                        }
                        rawViewfinder?.expectFrameInterval(LONG_STILL_PREVIEW_CAP_NS)
                        bguViewfinder?.expectFrameInterval(LONG_STILL_PREVIEW_CAP_NS)
                    }
                }
                if (extendedStillExposure()) {
                    // Long integration belongs to the forward still. Keep repeating
                    // preview short so queued frames cannot delay it by many exposures.
                    val previewNs = minOf(get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: 100_000_000L, 100_000_000L)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, previewNs)
                    set(CaptureRequest.SENSOR_FRAME_DURATION, previewNs)
                    rawViewfinder?.expectFrameInterval(previewNs)
                    bguViewfinder?.expectFrameInterval(previewNs)
                }
                val useDeviceAeRange = deviceAeRange != null &&
                    get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_ON
                // Retain the existing RAW cadence when flexible device AE is unavailable.
                if (!useDeviceAeRange && !xiaomiRaw50Session && (includeRaw || zslIntent || rawPeriod > 1) &&
                    ((!rawStreamCompatMode && !pinnedPhysicalRoute && !ultra13Photo) || explicitFps != 0)
                ) {
                    rawZslTargetFpsRange?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                }
                // App-operated RAW ZSL still uses TEMPLATE_PREVIEW so the ISP preview never
                // freezes, but tell 3A/HAL scheduling that this repeating request is serving
                // a zero-shutter-lag capture pipeline. Hidden-OIS lenses that re-centre on
                // intent switches stay on PREVIEW (OisIntentPolicy) so the AF trigger and
                // the capture rebuild cannot switch intent around an exposure; the
                // rawOnlyStillTemplate rung sets it explicitly too (its template is STILL_CAPTURE).
                val recentres = hiddenOisRecentres()
                if (zslIntent || recentres) {
                    set(
                        CaptureRequest.CONTROL_CAPTURE_INTENT,
                        OisIntentPolicy.repeatingIntent(zslIntent, includeRaw || rawPeriod > 1, profilePreviewIntent, recentres)
                    )
                }
                // VF preview applies the same lens-shading correction as saves (zero-copy
                // RGBA16F sidecar), so every repeating RAW request carries the map —
                // not only the ZSL path.
                if (includeRaw) requestLensShadingMap(this)
                // ISP preview shown to the user: no ISP noise reduction / sharpening, so it
                // stays close to what the RAW pipeline will produce. RAW targets are unaffected.
                if (surface != null && ispPreviewWanted()) {
                    set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF)
                    set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
                }
                applyLowPowerIsp(this)
                if (rawDuty.resting && !restsByInterleaving) applySlowRest(this)
                applyPhysical3a(this)
                val requestPair = sensorPair()
                repeatingSensorExposure = longPriorityPair ?: requestPair
                repeatingRequestNanos = requestPair?.exposureNanos ?: 0L
                repeatingFpsRange = get(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE)
                // A still in progress owns the sensor; the next repeating request after it takes over again.
                if (lapisOwnExposure() && !captureInProgress.get())
                    lapisSessionSpec?.requestExposure(requestPair?.iso, requestPair?.exposureNanos)
            }.build()
            // Keep motion telemetry available throughout preview for burst metadata.
            motionTracker.start(cameraHandler)
            if (burstSaveMode.archives) burstMotion.start()
            val rawSurface = reader?.surface?.takeIf { useRawStream }
            val callback = previewCaptureCallback(generation, rawSurface, requestEpoch)
            if (useRawStream) {
                // RAW viewfinder: every repeating request carries the RAW
                // target alongside preview, so the ZSL ring (or live histogram/ETTR sample)
                // refreshes at the full requested rate (30 fps) instead of one RAW frame
                // per interleave cycle. Histogram sampling itself is throttled to a few
                // updates per second downstream.
                // At rest (low-power viewfinder) only one request in [RawDutyCycle.REST_PERIOD] does.
                val requests = ArrayList<CaptureRequest>(rawPeriod).apply {
                    add(previewRequest(includeRaw = true))
                    if (rawPeriod > 1) {
                        // RAW-only sessions have no preview target to interleave
                        // with: every request carries RAW (a targetless request
                        // is illegal).
                        val between = previewRequest(includeRaw = surface == null)
                        repeat(rawPeriod - 1) { add(between) }
                    }
                }
                flushLongPreviewFrames(currentSession, light)
                if (requests.size == 1) {
                    currentSession.setRepeatingRequest(requests.single(), callback, cameraHandler)
                } else {
                    currentSession.setRepeatingBurst(requests, callback, cameraHandler)
                }
            } else {
                // A targetless request is illegal, so a RAW-only session with
                // no RAW consumer (transient backoff) leaves the existing
                // repeating untouched instead of stopping the stream the
                // backoff will resume.
                if (surface != null) {
                    val request = previewRequest(includeRaw = false)
                    flushLongPreviewFrames(currentSession, light)
                    currentSession.setRepeatingRequest(request, callback, cameraHandler)
                } else if (rawPreviewUnavailable) {
                    currentSession.stopRepeating()
                }
            }
            val wasZslStreaming = rawZslStreaming
            rawViewfinderStreaming = useRawViewfinder
            rawZslStreaming = useRawZsl
            rawHistogramStreaming = useRawHistogram
            ettrStreaming = useRawEttr
            programStreaming = useRawProgram
            if (useRawZsl != wasZslStreaming) {
                Log.i(
                    LOG_TAG,
                    "ZSL stream ${if (useRawZsl) "STARTED" else "STOPPED"} " +
                        "(allow=$allowRawZsl epoch=$requestEpoch saves=${pendingSaveCount.get()} " +
                        "buffered=${rawZslBuffer?.size ?: 0}/$rawZslCapacity maxImages=$rawReaderMaxImages)"
                )
            }
            if (useRawZsl) {
                if (!preserveBuffer) zslHealth.filled = false
                if (!preserveBuffer) {
                    zslHealth.startStream()
                    scheduleRawZslWatchdog(generation, requestEpoch)
                    publishRawZslStatus(RawZslState.WARMING_UP, "Buffering full-resolution RAW frames")
                } else {
                    // Kept ring, new epoch: the stale watchdog can never fire
                    // (epoch guard), so re-arm for the resumed stream unless
                    // this is a light control push on the live stream (there
                    // the original watchdog is still ticking). Fresh window,
                    // fresh counters; self-guards on zslHealth.filled, so a
                    // preserved full ring needs no window.
                    if (!light) {
                        zslHealth.rearmWindow()
                        scheduleRawZslWatchdog(generation, requestEpoch)
                    }
                    publishRawZslStatus()
                }
            } else {
                cancelRawZslWatchdog()
                // Keep motion telemetry running between RAW ZSL requests.
                publishRawZslStatus()
            }
        } catch (failure: CameraAccessException) {
            Log.w(LOG_TAG, "Repeating request failed: ${cameraAccessReason(failure)}")
            onRepeatingRequestFailed(useRawStream, useRawZsl, useRawHistogram,
                cameraAccessReason(failure), if (running) "CONTROL ERROR" else null)
        } catch (failure: IllegalArgumentException) {
            Log.w(LOG_TAG, "Repeating request rejected: ${failure.message}", failure)
            if (hiddenOis.onRequestRejected(failure.message)) {
                cameraHandler.post { if (isCurrent(generation)) controlsChanged() }
                return
            }
            if (retryPhysicalRouteWithLogicalRequestKeys()) return
            onRepeatingRequestFailed(useRawStream, useRawZsl, useRawHistogram,
                failure.message ?: "stream combination rejected", "NOT SUPPORTED")
        } catch (failure: IllegalStateException) {
            // stop()/lens replacement can close the device after our initial snapshot.
            if (isCurrent(generation)) {
                Log.w(LOG_TAG, "Preview request raced a closed camera", failure)
                onState("CAMERA CLOSED")
            }
        }
    }

    /** ISO + shutter the request drives itself; null under hardware AE. */
    private fun CaptureRequest.Builder.sensorPair(): SensorExposure? {
        // DCG requests keep AE ON; only an app pair is left readable there (LapisRootSession.applyRequest).
        if (get(CaptureRequest.CONTROL_AE_MODE) != CaptureRequest.CONTROL_AE_MODE_OFF && !lapisOwnExposure()) return null
        val iso = get(CaptureRequest.SENSOR_SENSITIVITY) ?: return null
        val ns = get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: return null
        return SensorExposure(iso, ns)
    }

    /**
     * Multi-second preview frames already queued in the HAL play out one by one before a new, shorter
     * request shows: drop them. Never with a still in flight (the abort would take it too).
     */
    private fun flushLongPreviewFrames(currentSession: CameraCaptureSession, light: Boolean) {
        val next = repeatingRequestNanos
        if (!light && !captureInProgress.get() && LongPreviewExposure.mustFlush(pendingPreviewNanos, next)) {
            Log.i(LOG_TAG, "Discarding queued ${formatExposure(pendingPreviewNanos)} preview frames")
            currentSession.abortCaptures()
            pendingPreviewNanos = next
        } else {
            pendingPreviewNanos = maxOf(pendingPreviewNanos, next)
        }
    }

    /**
     * A rejected repeating request degrades the most specific RAW consumer:
     * recover the RAW preview when idle, else drop ZSL, else the histogram
     * stream, else just report [status] (null: say nothing).
     */
    private fun onRepeatingRequestFailed(
        useRawStream: Boolean,
        useRawZsl: Boolean,
        useRawHistogram: Boolean,
        reason: String,
        status: String?
    ) {
        if (useRawStream && !captureInProgress.get()) recoverRawPreview(reason)
        else if (useRawZsl) disableRawZslForSession(reason)
        else if (useRawHistogram) disableRawHistogramForSession(reason)
        else if (status != null) onState(status)
    }

    /**
     * Result trace of one camera session. Not per request: AE and AF rebuild the repeating request many
     * times a second, which reset the trace each time (1000+ duplicate log lines in 5 minutes, and the 2 s
     * frame-rate measurement never finished while the exposure moved).
     */
    private class PreviewTrace(val generation: Int, route: String) {
        val diagnostics = CameraResultDiagnostics(route, "photo-preview")
        val cadence = SensorCadence()
    }
    private var previewTrace: PreviewTrace? = null
    private fun previewTrace(generation: Int): PreviewTrace =
        previewTrace?.takeIf { it.generation == generation }
            ?: PreviewTrace(generation, selectedCameraId.orEmpty()).also { previewTrace = it }

    private fun previewCaptureCallback(generation: Int, rawSurface: Surface?, requestEpoch: Long) =
        object : CameraCaptureSession.CaptureCallback() {
            private val diagnostics = previewTrace(generation).diagnostics
            private val displayCadence = previewTrace(generation).cadence
            private var resultFpsWarned = false
            override fun onCaptureStarted(
                session: CameraCaptureSession, request: CaptureRequest, timestamp: Long, frameNumber: Long
            ) {
                if (!isCurrent(generation) || requestEpoch != rawZslRequestEpoch) return
                askedExposure(request)?.let { startedExposures.put(timestamp, it) }
            }
            override fun onCaptureCompleted(
                session: CameraCaptureSession,
                request: CaptureRequest,
                result: TotalCaptureResult
            ) {
                if (!isCurrent(generation) || requestEpoch != rawZslRequestEpoch) return
                // The new request's own frames arrive: nothing longer is queued behind them.
                // (Light pushes share the epoch, so the live request may already be a longer one.)
                pendingPreviewNanos = maxOf(repeatingRequestNanos, request.get(CaptureRequest.SENSOR_EXPOSURE_TIME)
                    ?.takeIf { lapisOwnExposure() ||
                        request.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF } ?: 0L)
                diagnostics.result(request, result)
                if (hiddenOis.onResult(
                        request.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE) == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON,
                        (pinnedSensorResult(result) ?: result).get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE))) {
                    cameraHandler.post { if (isCurrent(generation)) controlsChanged() }
                }
                val physical = pinnedSensorResult(result)
                fun <T> sensor(key: CaptureResult.Key<T>): T? = physical?.get(key) ?: result.get(key)
                if (pinnedPhysicalRoute && latestPreviewResult == null) {
                    Log.i(LOG_TAG, "Pinned physical 3A: sensor=$activePhysicalCameraId " +
                        "logicalActive=${result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)} " +
                        "physicalResult=${physical != null} " +
                        "af=${sensor(CaptureResult.CONTROL_AF_STATE)} ae=${sensor(CaptureResult.CONTROL_AE_STATE)} " +
                        "awb=${sensor(CaptureResult.CONTROL_AWB_STATE)}")
                }
                displayCadence.add(result.get(CaptureResult.SENSOR_TIMESTAMP))?.let { fps ->
                    measuredRawFpsDiagnostic = "\nMeasured sensor: %.2f FPS".format(java.util.Locale.US, fps)
                }
                val askedRange = request.get(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE)
                // Android throws an Error when the phone reports lower > upper (vivo X200 Ultra, 120 fps mode).
                val reportedRange = runCatching { result.get(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE) }.getOrNull()
                if (!resultFpsWarned && askedRange != null && reportedRange != null && askedRange != reportedRange) {
                    resultFpsWarned = true
                    rawFpsDiagnostic = "Requested FPS range $askedRange NOT APPLIED AS REQUESTED — HAL reports $reportedRange"
                    Log.w(LOG_TAG, "RAW_FPS_MISMATCH route=$selectedCameraId requested=$askedRange returned=$reportedRange")
                }
                val iso = LapisRootSession.realIso(characteristics, sensor(CaptureResult.SENSOR_SENSITIVITY)) ?: 0
                val shutter = sensor(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                startedExposuresTrue = askedExposure(request)?.let { (askedIso, askedNanos) ->
                    iso > 0 && shutter > 0L &&
                        kotlin.math.abs(kotlin.math.log2(iso.toDouble() * shutter / (askedIso.toDouble() * askedNanos))) < 0.05
                } ?: false
                rawViewfinder?.expectFrameInterval(maxOf(shutter, sensor(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L))
                bguViewfinder?.expectFrameInterval(maxOf(shutter, sensor(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L))
                result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { ts ->
                    lastPreviewSensorTimestamp = ts
                    if (ispLookSession) ispVf?.ispExposure(ts, shutter, iso,
                        sensor(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST) ?: 100)
                    val shadingLens = selectedCameraId to activeSettingsKey()
                    if (shadingLens != shadingLensRecorded) {
                        shadingLensRecorded = shadingLens
                        shadingLens.first?.let { LensShadingAuto.record(it, ts, shadingLens.second ?: it) }
                    }
                    // Once per lens and AE mode: which vignetting map this camera really returns.
                    val mapState = shadingLens.second to sensor(CaptureResult.CONTROL_AE_MODE)
                    if (mapState != shadingMapLogged) sensor(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)?.let { map ->
                        shadingMapLogged = mapState
                        LensShadingAuto.logMap("preview", shadingLens.second ?: "?", map, "mode=$captureExposureMode " +
                            "ae=${mapState.second} shading=${sensor(CaptureResult.SHADING_MODE)} iso=$iso ns=$shutter " +
                            "dynamicBlack=${sensor(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.joinToString()}")
                    }
                    // Crop mode: frames from here on are saved as framed now.
                    val crop = selectedCameraId to (if (photoControlsBeforeVideo == null) outputCropFactor() else 1f)
                    if (crop != outputCropRecorded) {
                        outputCropRecorded = crop
                        crop.first?.let { OutputCrop.record(it, ts, crop.second) }
                    }
                }
                if (iso > 0) lastIso = iso
                if (shutter > 0) lastExposureNanos = shutter
                lapisExposureGate.onResult(iso, shutter)
                // Explicit calibration wins over mode-mismatched HAL metadata, like the VF/DNG.
                val effectiveWhite = dngMetadataOverrides(selectedCameraId).whiteLevel?.toInt()
                    ?: sensor(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
                    ?: characteristics?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
                val bits = whiteLevelBitDepth(effectiveWhite)
                if (bits != lastWhiteLevelBits) {
                    lastWhiteLevelBits = bits
                    republishInfo()
                }
                val firstPreviewResult = latestPreviewResult == null
                latestPreviewResult = result
                if (fpsProbeArmed) fpsProbeSlowestNs = maxOf(fpsProbeSlowestNs,
                    result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L, result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L)
                tickRawDuty()
                tickShakeHint(shutter)
                if (postStillFocusHold != null && !photoBusy && --postStillHoldFrames <= 0) {
                    postStillFocusHold = null
                    Log.i(LOG_TAG, "Post-still focus hold released")
                    updateRepeatingRequest(preserveRawZslBuffer = true, light = true)
                }
                selectedCameraId?.let { id ->
                    StillAwbRepair.notePreview(id,
                        RawFrameMetadataFactory.previewPhysicalId(result, activePhysicalCameraId),
                        physical ?: result)
                }
                confirmExposureHold(request, physical ?: result)
                if (firstPreviewResult && !captureInProgress.get()) {
                    try {
                        touchFocus.onSessionReady()
                    } catch (failure: CameraAccessException) {
                        Log.w(LOG_TAG, "Initial AF trigger rejected: ${cameraAccessReason(failure)}")
                    } catch (failure: IllegalStateException) {
                        Log.w(LOG_TAG, "Initial AF trigger raced camera close")
                    } catch (failure: IllegalArgumentException) {
                        Log.w(LOG_TAG, "Initial AF request rejected", failure)
                    }
                }
                sessionResults++
                noteMeteringResult(result)
                noteThreeAProbe(request, result)
                noteHalAwbVerdict(result)
                noteHalAeVerdict(result)
                noteStuckExposure(request, result)
                noteHiddenManualProbe(request, result)
                noteIgnoredManualExposure(request, result)
                // P0: feed the flash precapture wait with every result's AE state.
                val aeState = sensor(CaptureResult.CONTROL_AE_STATE)
                aeState?.let { lastAeState = it }
                flashPrecapture?.let { wait ->
                    if (wait.onAeState(aeState, SystemClock.elapsedRealtime())) finishFlashPrecapture()
                }
                handlePreviewFaces(result)
                val includesRaw = rawSurface != null && request.tag == true
                if (includesRaw) rawStreamResults++
                // CameraService stamps output buffers with the logical request's shutter
                // timestamp. The bound sensor result supplies 3A and calibration only.
                val rawTimestamp = result.get(CaptureResult.SENSOR_TIMESTAMP)
                if (includesRaw && rawTimestamp != null && activeFramesRemaining.get() > 0) {
                    val collecting = streamCapture
                    if (collecting != null && collecting.captureId == captureSequence.get() &&
                        collecting.accept(rawTimestamp)) {
                        pairing.putForwardResult(rawTimestamp, result)
                        schedulePairTimeout(rawTimestamp, reportCaptureFailure = true)
                        pairAvailableFrame(rawTimestamp)
                    } else {
                        // A repeating result can never consume a still capture's slot.
                        pairing.dropPreviewRaw(rawTimestamp)
                    }
                } else if (includesRaw && rawZslStreaming && requestEpoch == rawZslRequestEpoch) {
                    rawTimestamp?.let { timestamp ->
                        if (zslMeteringTimestampFloor == Long.MAX_VALUE) zslMeteringTimestampFloor = timestamp
                        val motion = motionTracker.motionForFrame(
                            timestamp,
                            shutter,
                            sensor(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L,
                            rawZslRealtimeTimestamps
                        )
                        pairing.putZslResult(timestamp, PendingZslResult(result, motion, requestEpoch))
                        // Most HALs deliver image/result very close together. Pair immediately
                        // when the image is already present instead of posting then cancelling a
                        // timeout Runnable on every 30 fps ZSL frame.
                        if (pairing.hasImage(timestamp)) {
                            pairAvailableFrame(timestamp)
                        } else {
                            schedulePairTimeout(timestamp, reportCaptureFailure = false)
                        }
                    }
                }
                val wb = if (wbPresetsEnabled) 0 else selectedWbKelvin ?:
                    (if (metadataFrameCount++ % 30 == 0) sensor(CaptureResult.COLOR_CORRECTION_GAINS)?.let(::estimateKelvin) else lastWbKelvin) ?: 0
                hasPreviewMetadata = hasPreviewMetadata || (iso > 0 && shutter > 0L)
                if (wb > 0) lastWbKelvin = wb
                if (request.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_ON) {
                    updateDynamicExposureFromMetering(iso, shutter)
                }
                // In Program mode the saved RAW uses the calculated pair, not these hardware-AE
                // preview values. Show that pair on the ISO/shutter controls so the main UI does
                // not contradict the capture result. ZSL intentionally keeps showing live AE.
                // In AUTO mode a settled ETTR pair replaces the display (and the capture).
                val showEttr = ettrCaptureActive()
                val showDynamic = !showEttr && dynamicExposureDisplayActive()
                val displayIso = when {
                    showEttr -> ettr.iso ?: iso
                    showDynamic -> program.iso ?: iso
                    else -> iso
                }
                val displayShutter = when {
                    showEttr -> ettr.shutterNanos ?: shutter
                    showDynamic -> if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY)
                        shutterPriorityRange()?.current ?: shutter else program.shutterNanos ?: shutter
                    else -> shutter
                }
                val night = if (captureExposureMode == CaptureExposureMode.NIGHT) {
                    nightTripod.onMotion(SystemClock.elapsedRealtimeNanos(), motionTracker.currentMotion())
                    if (showDynamic) nightStillPair() else null
                } else null
                // Night shows what the still gets (long shutter, low ISO), not the preview pair.
                publishPreviewMetadata(night?.iso ?: displayIso, night?.exposureNanos ?: displayShutter, wb)
                if (touchFocus.active) idleAfTrace.reset() else idleAfTrace.onResult(physical ?: result)
                publishDebugState(request, physical ?: result)
                touchFocus.onResult(result.frameNumber, sensor(CaptureResult.CONTROL_AF_MODE),
                    sensor(CaptureResult.CONTROL_AF_STATE), sensor(CaptureResult.LENS_FOCUS_DISTANCE))
                result.get(CaptureResult.SENSOR_TIMESTAMP)?.let {
                    touchFocus.onSweepDistance(it, sensor(CaptureResult.LENS_FOCUS_DISTANCE))
                }
                val afState = sensor(CaptureResult.CONTROL_AF_STATE)
                settledFocus.onResult(afState, sensor(CaptureResult.LENS_FOCUS_DISTANCE),
                    SystemClock.elapsedRealtime())
                // OIS mode transitions cost servo re-init + centre shift (AOSP); log them
                // so field logs can prove the effective mode stayed put across taps/captures.
                val oisResultMode = sensor(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE)
                oisActiveInResults = oisResultMode == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
                if (oisResultMode != lastLoggedOisResultMode) {
                    Log.i(LOG_TAG, "OIS_RESULT route=$selectedCameraId frame=${result.frameNumber} " +
                        "mode=${Camera2Names.oisModeName(oisResultMode)} af=${Camera2Names.afStateName(afState)}")
                    lastLoggedOisResultMode = oisResultMode
                }
            }

            override fun onCaptureFailed(
                session: CameraCaptureSession,
                request: CaptureRequest,
                failure: CaptureFailure
            ) {
                if (isCurrent(generation) && requestEpoch == rawZslRequestEpoch && hiddenOis.onFailure(
                        request.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE) == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON,
                        failure.reason)) {
                    if (rawStreamImages == 0) {
                        // Trial failed before any frame: the HAL pipeline may be
                        // stalled (Redmi 15 5G: frame 0 error, then nothing), so a
                        // new request cannot help. Reopen with the same combo and
                        // OIS off, before the stillborn recovery blames the GPU
                        // reader / compat plan / combo ladder for the OIS fault.
                        Log.w(LOG_TAG, "OIS_PROBE trial failed before the first frame; reopening camera with OIS off")
                        cameraHandler.post {
                            if (isCurrent(generation)) {
                                onState("RECOVERING PREVIEW")
                                restartCameraForConfigurationChange()
                            }
                        }
                    } else {
                        cameraHandler.post { if (isCurrent(generation)) controlsChanged() }
                    }
                }
                val includesRaw = rawSurface != null && request.tag == true
                if (isCurrent(generation) && includesRaw &&
                    requestEpoch == rawZslRequestEpoch
                ) {
                    rawStreamFailures++
                    if (rawStreamFailures <= 3) {
                        Log.w(LOG_TAG, "Repeating RAW capture failed (${failure.reason}) #$rawStreamFailures")
                    }
                    if (SessionRecoveryPolicy.shouldRejectFailingGpuReader(rawStreamFailures, rawStreamImages, rawStreamResults, sessionGpuReader)) {
                        cameraHandler.post { if (isCurrent(generation) && rawStreamImages == 0) rejectFailingGpuReader() }
                    }
                    if (rawZslStreaming) {
                        cooldownRawZslForRetry("repeating RAW capture failed (${failure.reason})")
                    }
                }
            }
        }

    /**
     * PROGRAM custom AE drives the sensor directly from RAW brightness (AE_OFF live).
     * Preview and still share the same live pair.
     * Legacy hardware-AE rebalance is retained only as a seed before the first RAW
     * sample arrives.
     */
    private fun retryPhysicalRouteWithLogicalRequestKeys(): Boolean {
        if (physical3aRequestKeys.isEmpty()) return false
        physical3aRequestKeys = emptySet()
        val generation = lifecycleGeneration
        Log.w(LOG_TAG, "Retrying pinned sensor $activePhysicalCameraId with logical request keys")
        cameraHandler.post { if (isCurrent(generation)) updateRepeatingRequest() }
        return true
    }

    private fun createSensorRequest(device: CameraDevice, template: Int): CaptureRequest.Builder {
        val id = activePhysicalCameraId
        if (physicalOisRoute && id != null) {
            return try {
                device.createCaptureRequest(template, setOf(id))
            } catch (failure: IllegalArgumentException) {
                Log.w(LOG_TAG, "HAL refused a physical request template for OIS on $id", failure)
                physicalOisRoute = false
                device.createCaptureRequest(template)
            }
        }
        if (!pinnedPhysicalRoute || id == null || physical3aRequestKeys.isEmpty()) {
            return device.createCaptureRequest(template)
        }
        return try {
            device.createCaptureRequest(template, setOf(id))
        } catch (failure: IllegalArgumentException) {
            Log.w(LOG_TAG, "HAL refused a physical request template for sensor $id", failure)
            physical3aRequestKeys = emptySet()
            device.createCaptureRequest(template)
        }
    }

    private fun applyPhysical3a(builder: CaptureRequest.Builder) {
        val id = activePhysicalCameraId ?: return
        if (physical3aRequestKeys.isEmpty()) return
        fun <T> copy(key: CaptureRequest.Key<T>) {
            if (key in physical3aRequestKeys) {
                builder.get(key)?.let { builder.setPhysicalCameraKey(key, it, id) }
            }
        }
        copy(CaptureRequest.CONTROL_MODE)
        copy(CaptureRequest.CONTROL_AF_MODE)
        copy(CaptureRequest.CONTROL_AF_TRIGGER)
        copy(CaptureRequest.CONTROL_AF_REGIONS)
        copy(CaptureRequest.LENS_FOCUS_DISTANCE)
        copy(CaptureRequest.CONTROL_AE_MODE)
        copy(CaptureRequest.CONTROL_AE_LOCK)
        copy(CaptureRequest.CONTROL_AE_REGIONS)
        copy(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER)
        copy(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION)
        copy(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE)
        copy(CaptureRequest.SENSOR_EXPOSURE_TIME)
        copy(CaptureRequest.SENSOR_SENSITIVITY)
        copy(CaptureRequest.SENSOR_FRAME_DURATION)
        copy(CaptureRequest.CONTROL_AWB_MODE)
        copy(CaptureRequest.CONTROL_AWB_LOCK)
        copy(CaptureRequest.COLOR_CORRECTION_MODE)
        copy(CaptureRequest.COLOR_CORRECTION_GAINS)
        copy(CaptureRequest.COLOR_CORRECTION_TRANSFORM)
    }

    private fun pinnedSensorResult(result: TotalCaptureResult): CaptureResult? =
        if (pinnedPhysicalRoute) physicalCaptureResult(result, activePhysicalCameraId) else null

    private fun applyCameraControls(
        builder: CaptureRequest.Builder,
        applyDynamicCurve: Boolean = false,
        deviceAeFpsRange: Range<Int>? = null
    ) {
        builder.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        applyLowPowerIsp(builder)
        rawMeteringDistortionMode()?.let { builder.set(CaptureRequest.DISTORTION_CORRECTION_MODE, it) }
        // Our viewfinders own rotation; framework auto-rotation must not remap regions/faces.
        if (Build.VERSION.SDK_INT >= 31 && characteristics
                ?.get(CameraCharacteristics.SCALER_AVAILABLE_ROTATE_AND_CROP_MODES)
                ?.contains(CameraMetadata.SCALER_ROTATE_AND_CROP_NONE) == true) {
            builder.set(CaptureRequest.SCALER_ROTATE_AND_CROP, CameraMetadata.SCALER_ROTATE_AND_CROP_NONE)
        }
        val manualFocus = selectedFocusDistanceDiopters
        val wantedAfMode = when {
            manualFocus != null -> CaptureRequest.CONTROL_AF_MODE_OFF
            touchFocus.active -> touchFocus.requestedMode
            else -> continuousPictureAfMode()
        }
        // P2/P3: never request an AF mode the HAL did not advertise.
        val afMode = coerceAfMode(wantedAfMode)
        builder.set(CaptureRequest.CONTROL_AF_MODE, afMode)
        manualFocus?.let { builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, it) }
        postStillFocusHold?.takeIf { manualFocus == null && !touchFocus.active }?.let {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, it)
        }
        builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
        builder.set(
            CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER,
            CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_IDLE
        )
        // Face-priority regions lose to tap targets: an explicit tap always wins,
        // and clearing the tap hands control back to the tracked face. Regions
        // are harmless where AF/AE run open-loop (manual/PROGRAM sensor drive):
        // the HAL ignores them, so no mode gating is needed here.
        if (holdTapFocus) afRegion?.let { heldAfRegion = it }
        val faceRegion = faces.region?.takeUnless { holdTapFocus }?.let {
            MeteringRectangle(Rect(it.left, it.top, it.right, it.bottom), MeteringRectangle.METERING_WEIGHT_MAX)
        }
        val afRegionsSupported = (characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0) > 0
        (afRegion ?: heldAfRegion ?: faceRegion)?.takeIf { afRegionsSupported }
            ?.let { builder.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
        logAfRequest(wantedAfMode, afMode, manualFocus, when {
            !afRegionsSupported -> "unsupported"
            afRegion != null && touchFocus.continuousPointActive -> "tap-afc"
            afRegion != null -> "tap"
            faceRegion != null -> "face"
            else -> "full-frame"
        })
        val aeRegions = aeRegion?.let { arrayOf(it) }
            ?: faceRegion?.let { arrayOf(it) }
            ?: standardAeMeteringRegions()
        if (aeRegions != null && isAeMeteringSupported()) {
            builder.set(CaptureRequest.CONTROL_AE_REGIONS, aeRegions)
        }
        applyFaceDetectMode(builder)
        val isoRange = LapisRootSession.isoRange(characteristics)
        val exposureRange = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val shutterPriority = if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY)
            shutterPriorityRange() else null
        if (shutterPriority != null && program.shutterNanos != shutterPriority.current) {
            updateDynamicExposureFromMetering(lastIso, lastExposureNanos)
        }
        // Still-only RAW routes have no RAW preview meter. Keep HAL AE running in
        // preview there and transfer its metered exposure to the fixed-shutter still.
        val useLiveProgram = programCustomActive() && !(shutterPriority != null && rawStillOnlySession)
        val sensorExposure = heldProgramExposure ?: RequestExposure.resolve(RequestExposure.Inputs(
            selectedIso = selectedIso,
            selectedExposureNanos = selectedExposureNanos,
            applyDynamicCurve = applyDynamicCurve,
            programCustomActive = useLiveProgram,
            dynamicExposureEnabled = (dynamicExposureSettings.enabled || autoRawAeActive()) && !exposureHoldRequested,
            rawZslRequested = rawZslRequested,
            programIso = program.iso ?: shutterPriority?.let { lastIso },
            programShutterNanos = shutterPriority?.current ?: program.shutterNanos,
            programTargetIso = program.targetIso,
            programTargetShutterNanos = program.targetShutterNanos,
            ettrCaptureActive = ettrCaptureActive(),
            ettrIso = ettr.iso,
            ettrShutterNanos = ettr.shutterNanos,
            lastIso = lastIso,
            lastExposureNanos = lastExposureNanos,
            isoRange = isoRange?.let { it.lower..it.upper },
            exposureRange = exposureRange?.let { it.lower..manualShutterMaximum(it.upper) },
            manualSensorSupported =
                manualSensorUsable(),
        ))
        DigitalGain.autoGain = when {
            heldProgramExposure != null -> heldProgramGain
            sensorExposure?.programDriven == true -> program.digitalGain
            else -> 1f
        }
        // Viewfinder residual target (rawr): the exposure a still taken now gets.
        DigitalGain.programStillTotal = when {
            heldProgramExposure != null -> heldProgramExposure!!.let {
                it.iso.toDouble() * it.exposureNanos * heldProgramGain
            }
            sensorExposure?.programDriven == true ->
                sensorExposure.iso.toDouble() * sensorExposure.exposureNanos * program.digitalGain
            else -> 0.0
        }
        DigitalGain.programSensorTotal = if (DigitalGain.programStillTotal > 0.0 && sensorExposure != null)
            sensorExposure.iso.toDouble() * sensorExposure.exposureNanos else 0.0
        val nightStill = applyDynamicCurve && sensorExposure?.programDriven == true &&
            heldProgramExposure == null && nightModeActive()
        // Night: PROGRAM's digital gain is light the longer night shutter can
        // collect instead; split the full total, keep only the leftover as gain.
        val nightBase = if (nightStill && sensorExposure != null && program.digitalGain > 1f) {
            val total = sensorExposure.iso.toDouble() * sensorExposure.exposureNanos * program.digitalGain
            SensorExposure(Math.ceil(total / sensorExposure.exposureNanos).toInt(), sensorExposure.exposureNanos).also {
                it.programDriven = sensorExposure.programDriven
                it.ettrDriven = sensorExposure.ettrDriven
            }
        } else sensorExposure
        // PhotonCamera ReduceIso for a PROGRAM still at the end of the curve: past
        // 12700/3000 x the analog max, double the shutter and halve the gain.
        val photonStill = applyDynamicCurve && !nightStill && heldProgramExposure == null &&
            sensorExposure?.programDriven == true && captureExposureMode == CaptureExposureMode.PROGRAM &&
            programAeProfile.lockMode == ProgramLockMode.NONE && program.shutterLimited && !program.shutterShortened
        val photonReduced = if (photonStill && sensorExposure != null) {
            val c = characteristics
            val frameMax = c?.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)?.takeIf { it > 0L } ?: Long.MAX_VALUE
            val shutterMax = minOf(exposureRange?.upper ?: 0L, frameMax)
            val analog = LapisRootSession.analogIsoMax(c) ?: 0
            PhotonExposureRules.reduceIso(sensorExposure.iso, sensorExposure.exposureNanos, program.digitalGain,
                analog, isoRange?.lower ?: 1, shutterMax, PhotonExposureRules.PHOTO_REDUCE_ISO_RATIO)
                .takeIf { it.exposureNanos != sensorExposure.exposureNanos }
        } else null
        val stillExposure = if (photonReduced != null && sensorExposure != null) {
            DigitalGain.autoGain = photonReduced.digitalGain
            Log.i(LOG_TAG, "PROGRAM still ReduceIso ISO ${sensorExposure.iso} x${program.digitalGain} " +
                "${formatExposure(sensorExposure.exposureNanos)} -> ISO ${photonReduced.iso} x${photonReduced.digitalGain} " +
                formatExposure(photonReduced.exposureNanos))
            SensorExposure(photonReduced.iso, photonReduced.exposureNanos).also {
                it.programDriven = sensorExposure.programDriven
                it.ettrDriven = sensorExposure.ettrDriven
            }
        } else if (nightStill && nightBase != null) {
            // Once per press: every request of the burst (and the merge seed) reuses it,
            // so all frames share one exposure and the motion model is fitted once.
            val seq = captureSequence.get()
            val memo = nightStillMemo?.takeIf { it.first == seq && it.second == nightBase }?.third
            (memo ?: nightStillExposure(nightBase)).also {
                val total = nightBase.iso.toDouble() * nightBase.exposureNanos
                DigitalGain.autoGain = (total / (it.iso.toDouble() * it.exposureNanos)).toFloat().coerceAtLeast(1f)
                if (memo == null) {
                    nightStillMemo = Triple(seq, nightBase, it)
                    Log.i(LOG_TAG, "NIGHT still ISO ${nightBase.iso}->${it.iso} gain ${DigitalGain.autoGain} EXP " +
                        "${formatExposure(nightBase.exposureNanos)}->${formatExposure(it.exposureNanos)} tripod=${nightTripodDetected()} " +
                        "motion flow=%.3f gyro=%.3f rad/s cap=%s factor=%.2f".format(nightMotion.lastFlowRad, nightMotion.lastGyroRad, nightMotionCapNanos()?.let { c -> if (c == Long.MAX_VALUE) "none" else formatExposure(c) }, nightDynamicFactor(nightTripodDetected())) +
                        if (lapisSessionSpec?.dcg == true) " (DCG: through the exposure override)" else "")
                }
            }
        } else sensorExposure
        if (stillExposure != null) {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            builder.set(CaptureRequest.SENSOR_SENSITIVITY, stillExposure.iso)
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, stillExposure.exposureNanos)
            if (nightStill || photonReduced != null) builder.set(CaptureRequest.SENSOR_FRAME_DURATION, stillExposure.exposureNanos)
            if (shutterPriority != null || (selectedExposureNanos != null && extendedManualShutterEnabled() &&
                    photoControlsBeforeVideo == null && lapisSessionSpec == null)) {
                builder.set(CaptureRequest.SENSOR_FRAME_DURATION, stillExposure.exposureNanos)
            }
        } else {
            // P0: while a flash precapture converges the repeating request
            // meters under the flash AE mode; otherwise plain AE ON.
            builder.set(
                CaptureRequest.CONTROL_AE_MODE,
                coerceAeMode(flashRepeatingAeModeOverride ?: CaptureRequest.CONTROL_AE_MODE_ON)
            )
            builder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, exposureCompensation)
            deviceAeFpsRange?.let {
                builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
            }
            // Touch-hold AE lock: freeze hardware AE at the held metering point until
            // double-tap / reset-button / retap / manual / lens-switch / stop.
            // CONTROL_AE_LOCK is only meaningful with AE ON; manual/PROGRAM exposure
            // already drives the sensor directly so the lock stays off there.
            builder.set(CaptureRequest.CONTROL_AE_LOCK,
                flashRepeatingAeModeOverride == null && (exposureHoldRequested || touchFocus.aeLockIndefinite) &&
                    characteristics?.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true)
        }
        val wbSetting = selectedWbKelvin?.let { k -> characteristics?.let { CameraWhiteBalance.setting(it, k) } }
        if (!wbPresetsEnabled && wbSetting != null) {
            CameraWhiteBalance.apply(builder, wbSetting)
        } else {
            // ETTR stills expose up to ~2 EV over the metered preview with AE off. Left free,
            // the HAL re-runs AWB on that frame, where clipped neutrals (sky, walls) drop out of
            // its statistics and it drifts warm: the photo came out much warmer than the Kelvin
            // shown live. Lock to the converged preview AWB, as the bracket frames do.
            val lockEttrAwb = applyDynamicCurve && sensorExposure?.ettrDriven == true &&
                characteristics?.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, lockEttrAwb)
            builder.set(CaptureRequest.CONTROL_AWB_MODE, coerceAwbMode(if (wbPresetsEnabled) selectedWbPreset else CaptureRequest.CONTROL_AWB_MODE_AUTO))
            builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_FAST)
            // Never clear the template's COLOR_CORRECTION_GAINS / _TRANSFORM: without them the Pixel 5 (Android 11) and
            // the X200 Ultra lose the whole camera on the first frame. With AWB on the camera ignores their values.
        }
        // Repeating preview carries continuous torch assist only. Still
        // requests override this below in applyStillFlash (SINGLE or
        // AE-driven); TORCH never leaks into a still exposure.
        builder.set(
            CaptureRequest.FLASH_MODE,
            if (torchEnabled) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF
        )
        // PhotonCamera applyOisMode, the single authority for every builder: Auto
        // sends no key (HAL template decides), On/Off send explicitly regardless of
        // advertisement, Auto-tripod sends OFF on a tripod else ON. The two RawLens
        // device-profile branches keep their field-proven behavior ahead of it.
        val oisModeToSend: Int? = when {
            profileTemplateOis && !oisAdvertised() -> null
            profilePreviewIntent && !oisAdvertised() -> CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF
            else -> oisMode.sendMode(nightTripodDetected())
        }
        if (oisModeToSend != null) {
            builder.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, oisModeToSend)
            val physicalId = activePhysicalCameraId
            if (physicalOisRoute && physicalId != null) {
                // Throws on builders made without the physical id (vendor still paths): those keep logical OIS.
                runCatching {
                    builder.setPhysicalCameraKey(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                        oisModeToSend, physicalId)
                }
            }
        }
        applyOppoShadingMode(builder)
        // An explicit sensor-mode FPS is part of the mode, not just preview pacing.
        // Keep it on still/AF/precapture builders too; template defaults may select
        // another readout and fail the mode-8 capture. Do not override shutter or
        // frame-duration controls, including intentional long/manual exposures.
        val explicitFps = runCatching { vendorKeys(selectedCameraId).rawPreviewFps }.getOrDefault(0)
        if (explicitFps != 0) rawZslTargetFpsRange?.let {
            builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
        }
        // Step 2 vendor REQUEST keys ride every builder (preview, still, HDR,
        // flash, AF) after the standard controls. Individually guarded: a bad
        // key skips itself and never fails capture.
        applyVendorRequestKeys(builder)
        if (!applyDynamicCurve) applyXiaomiRawReaderKeys(builder, still = false)
        if (selectedCameraId == "0") lapisSessionSpec?.applyRequest(builder, ownPair = photoControlsBeforeVideo == null)
    }

    private fun applyXiaomiRawReaderKeys(builder: CaptureRequest.Builder, still: Boolean) {
        if (!xiaomiFullResRawActive || photoStream != null || photoControlsBeforeVideo != null) return
        if (!XiaomiUltraRaw50.cameraAppKeysAllowed(rawStillOnlySession)) return
        val chars = vendorKeyCharacteristics ?: return
        val profile = when {
            VivoCameraGate.supported() -> if (still) VivoCameraGate.uiModule else return
            !XiaomiRawRequestKeys.supported() -> if (still) XiaomiRawRequestKeys.genericStillKeys() else return
            still -> XiaomiRawRequestKeys.stillKeys(xiaomiRaw50Session)
            else -> XiaomiRawRequestKeys.previewKeys(xiaomiRaw50Session)
        }
        val report = VendorKeyApply.applyRequestKeys(builder, profile, chars, activePhysicalCameraId) { Log.i(LOG_TAG, it) }
        if (still) Log.i(LOG_TAG, "Full-size RAW still keys applied=${report.applied} skipped=${report.skipped}")
    }

    private fun applyVendorRequestKeys(builder: CaptureRequest.Builder) {
        val routeId = selectedCameraId ?: return
        val profile = try {
            vendorKeys(routeId)
        } catch (_: Exception) {
            return
        }
        val chars = vendorKeyCharacteristics ?: return
        if (!vendorModeRawArrived && !vendorModeStartupLogged && VendorSensorModePolicy.staged(profile)) {
            vendorModeStartupLogged = true
            Log.i(LOG_TAG, "VENDOR_MODE_BOOTSTRAP route=$routeId deferring mode or zoom until first RAW; FPS=${profile.rawPreviewFps}")
        }
        try {
            val report = VendorKeyApply.applyRequestKeys(
                builder, VendorSensorModePolicy.startupProfile(fullSizeVendorKeys(profile), vendorModeRawArrived), chars,
                activePhysicalCameraId.takeIf { photoStream?.logicalKeys != true }
            ) { message ->
                Log.i(LOG_TAG, message)
            }
            lastVendorRequestReport = report
            if (report.applied.isNotEmpty()) {
                Log.i(LOG_TAG, "Vendor request keys applied for $routeId: ${report.applied} sensorModes=" +
                    profile.requestEntries().filter { it.name.endsWith(".current_mode") || it.name.endsWith(".forceSensorMode") }.joinToString { it.summary() })
            }
        } catch (failure: Exception) {
            lastVendorRequestReport = VendorKeyApplyReport(emptyList(), profile.requestEntries().map { it.name }, failure.toString())
        }
    }

    /**
     * Logs the AF request shape on change: the mode actually sent (and the
     * wanted one when the HAL forced a substitute), why, and what drives
     * the region. Pairs with the Idle/Touch AF result traces.
     */
    private fun logAfRequest(wanted: Int, sent: Int, manualFocus: Float?, region: String) {
        val why = when {
            manualFocus != null -> "manual"
            touchFocus.active -> "touch"
            else -> "idle"
        }
        val coerced = if (wanted != sent) " (wanted ${Camera2Names.afModeName(wanted)}, not advertised)" else ""
        val line = "AF request ${Camera2Names.afModeName(sent)}$coerced reason=$why region=$region"
        if (line == lastLoggedAfRequest) return
        lastLoggedAfRequest = line
        Log.i(LOG_TAG, line)
    }

    /** P2/P3: clamp a requested AF mode to what the HAL advertised. */
    private fun coerceAfMode(mode: Int): Int {
        val modes = characteristics?.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: return mode
        if (modes.contains(mode)) return mode
        if (modes.contains(CaptureRequest.CONTROL_AF_MODE_OFF)) return CaptureRequest.CONTROL_AF_MODE_OFF
        return modes.firstOrNull() ?: mode
    }

    /** P3: clamp a requested AE mode to what the HAL advertised, else [fallback]. */
    private fun coerceAeMode(mode: Int, fallback: Int = CaptureRequest.CONTROL_AE_MODE_ON): Int {
        val modes = characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: return mode
        return if (modes.contains(mode)) mode else fallback
    }

    /** P2/P3: clamp a requested AWB mode to what the HAL advertised. */
    private fun coerceAwbMode(mode: Int): Int {
        val modes = characteristics?.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES) ?: return mode
        if (modes.contains(mode)) return mode
        if (modes.contains(CaptureRequest.CONTROL_AWB_MODE_AUTO)) return CaptureRequest.CONTROL_AWB_MODE_AUTO
        return modes.firstOrNull() ?: mode
    }

    private fun isHardwareLevelLegacy(): Boolean =
        characteristics?.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL) ==
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY

    /**
     * Still-capture flash resolution (P0/P3). Called after [applyCameraControls]
     * (and after [applyHdrExposure], which forces manual exposure for brackets)
     * so the builder's AE state is final. Manual exposure fires an unmetered
     * SINGLE; hardware AE uses an advertised flash AE mode with FLASH OFF (the
     * AE unit drives the flash). TORCH is never set here. Also pins the still
     * intent explicitly.
     */
    private fun applyStillFlash(builder: CaptureRequest.Builder) {
        lapisSessionSpec?.takeIf { it.dcg }?.let { it.applyRequest(builder, ownPair = photoControlsBeforeVideo == null);return }
        builder.set(CaptureRequest.CONTROL_CAPTURE_INTENT, stillCaptureIntent())
        if (!isFlashAvailable() || flashStillMode == FlashStillMode.OFF) {
            builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
            return
        }
        val manualExposure = builder.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF
        val aeModes = characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: IntArray(0)
        builder.set(
            CaptureRequest.CONTROL_AE_MODE,
            coerceAeMode(resolveStillAeMode(manualExposure, aeModes))
        )
        builder.set(
            CaptureRequest.FLASH_MODE,
            resolveStillFlashModeForRequest(manualExposure)
        )
        applyFillFlashExposure(builder, manualExposure)
    }

    /** RawLens-metered flash still (not user-manual ISO/shutter): [FlashStillPolicy.fillFlashExposure]. */
    private fun applyFillFlashExposure(builder: CaptureRequest.Builder, manualExposure: Boolean) {
        if (!manualExposure || selectedIso != null || selectedExposureNanos != null) return
        val iso = builder.get(CaptureRequest.SENSOR_SENSITIVITY) ?: return
        val time = builder.get(CaptureRequest.SENSOR_EXPOSURE_TIME) ?: return
        val range = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val focal = characteristics?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.75f
        val width = characteristics?.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 7.1f
        val efl = (36f / width.coerceAtLeast(0.1f)) * focal
        val cap = PhotonExposureRules.photoCaps(PhotonExposureRules.dynamicFactor(efl.toDouble(), 1.0, false, null)).first
        val flash = FlashStillPolicy.fillFlashExposure(SensorExposure(iso, time), cap, range?.lower ?: 1L)
        builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, flash.exposureNanos)
        val gain = DigitalGain.autoGain
        // Develop gain would brighten the unmetered flash light too.
        DigitalGain.autoGain = 1f
        Log.i(LOG_TAG, "Fill flash ISO $iso ${formatExposure(time)} -> ${formatExposure(flash.exposureNanos)} " +
            "(no-OIS cap ${formatExposure(cap)}, gain $gain -> 1)")
    }

    private fun resolveStillAeMode(manualExposure: Boolean, aeModes: IntArray): Int {
        if (manualExposure) return CaptureRequest.CONTROL_AE_MODE_OFF
        return FlashStillPolicy.resolveStillFlashAeMode(
            flashStillMode.ordinal,
            aeModes,
            isFlashAvailable()
        )
    }

    private fun resolveStillFlashModeForRequest(manualExposure: Boolean): Int =
        FlashStillPolicy.resolveStillFlashMode(flashStillMode.ordinal, manualExposure, isFlashAvailable())

    /**
     * Flash still entry (P0). Flash bypasses the ZSL ring and merge queues:
     * ring frames predate the flash, so a flash press always fires one forward
     * still (metered first under hardware AE, unmetered SINGLE under manual
     * exposure).
     */
    private fun captureSingleWithFlash(
        outputFormat: CaptureFormat,
        orientationSnapshot: Int
    ) {
        if (!beginCapture(outputFormat, requiredSaveSlots = 1, orientationSnapshot = orientationSnapshot)) return
        // PROGRAM/ETTR retain their AE_OFF sensor pair. Forced ON uses
        // FLASH_SINGLE; AUTO is disabled until RawLens can meter flash itself.
        val manualExposure = selectedIso != null || selectedExposureNanos != null || rawLensAutoExposureOwnsCapture()
        val aeModes = characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: IntArray(0)
        if (FlashStillPolicy.needsFlashPrecapture(
                manualExposure,
                flashStillMode.ordinal,
                aeModes,
                isFlashAvailable(),
                isHardwareLevelLegacy()
            )
        ) {
            runFlashPrecaptureThenCapture()
        } else {
            captureFrames(1, captureAlreadyStarted = true)
        }
    }

    /**
     * Precapture flow for AE-driven flash (Open Camera CameraController2):
     * push the flash AE mode to the repeating request, send an IDLE then a
     * START precapture trigger, wait for AE to enter and leave PRECAPTURE
     * ([FlashPrecapture], 2 s / 3 s), then fire the forward still.
     * Best-effort: any failure degrades to an immediate still.
     */
    private fun runFlashPrecaptureThenCapture() {
        val device = camera
        val currentSession = session
        // RAW-only sessions still have a valid 3A target. Requiring an ISP
        // preview surface silently skipped precapture on those sessions.
        val surface = singleShotTarget()
        if (device == null || currentSession == null || surface == null) {
            captureFrames(1, captureAlreadyStarted = true)
            return
        }
        val aeModes = characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: IntArray(0)
        val wantAe = if (flashStillMode == FlashStillMode.ON)
            CaptureRequest.CONTROL_AE_MODE_ON_ALWAYS_FLASH
        else CaptureRequest.CONTROL_AE_MODE_ON_AUTO_FLASH
        if (!aeModes.contains(wantAe)) {
            captureFrames(1, captureAlreadyStarted = true)
            return
        }
        val shot = captureSequence.get()
        val generation = lifecycleGeneration
        flashRepeatingAeModeOverride = wantAe
        updateRepeatingRequest(allowRawZsl = false)
        try {
            fun precaptureRequest(trigger: Int) = createSensorRequest(device, CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(surface)
                applyCameraControls(this)
                set(CaptureRequest.CONTROL_AE_MODE, coerceAeMode(wantAe))
                set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, trigger)
                applyPhysical3a(this)
            }.build()
            // Open Camera: an IDLE trigger first, else a precapture that already
            // ran (e.g. during AF) is not run again and the wait never starts.
            currentSession.capture(precaptureRequest(CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_IDLE),
                debugCaptureCallback, cameraHandler)
            currentSession.capture(precaptureRequest(CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_START),
                debugCaptureCallback, cameraHandler)
        } catch (e: Exception) {
            Log.w(LOG_TAG, "Flash precapture submission failed", e)
            flashRepeatingAeModeOverride = null
            captureFrames(1, captureAlreadyStarted = true)
            return
        }
        onState("FLASH METERING")
        flashPrecapture = FlashPrecapture(SystemClock.elapsedRealtime())
        val tick = object : Runnable {
            override fun run() {
                if (flashPrecapture == null) return
                if (!isCurrent(generation) || shot != captureSequence.get() || !captureInProgress.get()) {
                    flashRepeatingAeModeOverride = null
                    flashPrecapture = null
                    flashPrecaptureTick = null
                    return
                }
                if (flashPrecapture?.onTick(SystemClock.elapsedRealtime()) == true) finishFlashPrecapture()
                else cameraHandler.postDelayed(this, FLASH_PRECAPTURE_POLL_MS)
            }
        }
        flashPrecaptureTick = tick
        cameraHandler.postDelayed(tick, FLASH_PRECAPTURE_POLL_MS)
    }

    /** Precapture finished (sequence done or timed out): fire the forward still once. */
    private fun finishFlashPrecapture() {
        val wait = flashPrecapture ?: return
        flashPrecapture = null
        flashPrecaptureTick?.let(cameraHandler::removeCallbacks)
        flashPrecaptureTick = null
        // Keep the metered AE flash mode on repeating and still requests.
        // Resetting it here restarts AE before the subsequent STILL_CAPTURE.
        // finishCapture clears it on success, error, timeout and stop.
        if (wait.timedOut) Log.w(LOG_TAG, "Flash precapture timed out; firing best-effort still")
        captureFrames(1, captureAlreadyStarted = true)
    }

    /**
     * Capture metadata still arrives for every sensor frame; pushing TextView updates at that
     * rate competes with preview composition on the UI thread. Eight updates per second keeps
     * the exposure readout responsive while leaving headroom for the viewfinder.
     */
    private fun publishPreviewMetadata(iso: Int, shutter: Long, wb: Int) {
        val now = SystemClock.elapsedRealtime()
        if (lastPreviewMetadataPublishMs != 0L &&
            now - lastPreviewMetadataPublishMs < PREVIEW_METADATA_INTERVAL_MS
        ) return
        lastPreviewMetadataPublishMs = now
        onMetadata(iso, shutter, wb)
    }

    /** Request the exact per-frame gain map for both forward RAW and repeating RAW ZSL. */
    /**
     * OPPO photos: state SHADING_MODE FAST on every request instead of relying on the template. With the mode
     * off the HAL may return a flat map, which leaves the corners dark (Find X9 Ultra camera 2 looked too bright
     * in the centre, tester 2026-12-16). Sent before the lens's own vendor keys, so those still win. In-sensor
     * crops keep the HAL's choice: a full-sensor map does not fit them.
     */
    private fun applyOppoShadingMode(builder: CaptureRequest.Builder) {
        if (!android.os.Build.MANUFACTURER.equals("OPPO", ignoreCase = true) || QuadCrop.activeOrder >= 0) return
        val modes = characteristics?.get(CameraCharacteristics.SHADING_AVAILABLE_MODES) ?: return
        if (CameraMetadata.SHADING_MODE_FAST !in modes) return
        runCatching { builder.set(CaptureRequest.SHADING_MODE, CameraMetadata.SHADING_MODE_FAST) }
            .onFailure { Log.w(LOG_TAG, "SHADING_MODE FAST rejected", it) }
    }

    private fun requestLensShadingMap(builder: CaptureRequest.Builder) {
        val shadingModes = characteristics?.get(
            CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES
        ) ?: intArrayOf()
        requestHotPixelMap(builder)
        if (!shadingModes.contains(CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON)) return
        try {
            builder.set(
                CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                CameraMetadata.STATISTICS_LENS_SHADING_MAP_MODE_ON
            )
        } catch (failure: IllegalArgumentException) {
            // Some HALs advertise the key but reject it for one request template. Preserve
            // capture and report the missing correction metadata at the save boundary.
            Log.w(LOG_TAG, "Lens-shading map request rejected", failure)
        }
    }

    /** Layer 1 of [HotPixelMap]: the HAL's own defect list (free; empty on many phones). */
    private fun requestHotPixelMap(builder: CaptureRequest.Builder) {
        val modes = characteristics?.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_HOT_PIXEL_MAP_MODES)
            ?: booleanArrayOf()
        if (!modes.contains(true)) return
        try {
            builder.set(CaptureRequest.STATISTICS_HOT_PIXEL_MAP_MODE, true)
        } catch (failure: IllegalArgumentException) {
            Log.w(LOG_TAG, "Hot-pixel map request rejected", failure)
        }
    }

    /** [HotPixelMap] key of this route for one RAW frame shape. */
    private fun hotPixelKey(format: Int, width: Int, height: Int): String =
        HotPixelMap.key(selectedCameraId ?: "0", activePhysicalCameraId.takeIf { pinnedPhysicalRoute }, format, width, height)

    /** Same-colour step: 4 on a full-resolution Quad-Bayer plane, else 2. */
    private fun hotPixelPeriod(width: Int, height: Int): Int {
        val c = characteristics ?: return 2
        if (Build.VERSION.SDK_INT < 31) return 2
        val factor = c.get(CameraCharacteristics.SENSOR_INFO_BINNING_FACTOR) ?: return 2
        val max = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE_MAXIMUM_RESOLUTION) ?: return 2
        val grouped = factor.width == 2 && factor.height == 2 && width * 4 / 3 > max.width * 3 / 4 &&
            height * 4 / 3 > max.height * 3 / 4
        return if (grouped) 4 else 2
    }

    private fun patchHotPixelsOnArrival(image: Image) {
        hotPixelCalibration?.let { if (it.offer(image)) return }
        // Route only: camera memory is never written (single develop patches its own copy).
        HotPixelMap.register(image.timestamp, hotPixelKey(image.format, image.width, image.height))
    }

    // --- Layer 3: Calibrate hot pixels (Settings) ---
    private inner class HotPixelCalibration(val onDone: (String) -> Unit) {
        private val phases = ArrayList<Pair<Int, Long>>()
        private var phase = 0
        private var armedAtNs = 0L
        private var calibrator: HotPixelMap.Calibrator? = null
        private val found = java.util.TreeSet<Int>()
        private var key: String? = null
        private var width = 0
        private var height = 0
        private var period = 2
        private var rejected = 0
        private val savedIso = selectedIso
        private val savedShutter = selectedExposureNanos
        private val worker = java.util.concurrent.Executors.newSingleThreadExecutor()
        private var busy = false

        fun start(): Boolean {
            val c = characteristics ?: return false
            val isoRange = LapisRootSession.isoRange(c) ?: return false
            val expRange = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return false
            val iso = (LapisRootSession.analogIsoMax(c) ?: isoRange.upper)
                .coerceIn(isoRange.lower, isoRange.upper)
            // Night handheld exposure, then the longest the stream allows (up to 1 s): warm pixels grow with time.
            phases += iso to (100_000_000L).coerceIn(expRange.lower, expRange.upper)
            phases += iso to (1_000_000_000L).coerceIn(expRange.lower, expRange.upper)
            arm()
            return true
        }

        private fun arm() {
            val (iso, shutter) = phases[phase]
            selectedIso = iso
            selectedExposureNanos = shutter
            updateRepeatingRequest(preserveRawZslBuffer = false)
            armedAtNs = SystemClock.elapsedRealtimeNanos() + 3 * shutter + 600_000_000L
            calibrator = null
            onState("HOT PIXELS: KEEP LENS COVERED ${phase + 1}/${phases.size}")
        }

        /** True when the frame was used for calibration. */
        fun offer(image: Image): Boolean {
            if (SystemClock.elapsedRealtimeNanos() < armedAtNs || busy) return false
            val c = characteristics ?: return false
            if (key == null) {
                key = hotPixelKey(image.format, image.width, image.height)
                width = image.width; height = image.height
                period = hotPixelPeriod(width, height)
            }
            if (image.width != width || image.height != height) return false
            val codes = HotPixelMap.unpack(RawImageView.of(image)) ?: return false
            val black = c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
                ?.let { p -> (0 until 4).map { p.getOffsetForIndex(it % 2, it / 2) }.average().toFloat() } ?: 0f
            val white = (c.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023).toFloat()
            // RAW10/12 streams can report a 16-bit-scaled level: scale it to the plane's bits.
            val bits = PackedRawFormat.ofInt(image.format)?.bitsPerPixel
            val (b, w) = if (bits != null && white > (1 shl bits)) {
                val scale = ((1 shl bits) - 1) / white
                black * scale to ((1 shl bits) - 1).toFloat()
            } else black to white
            val cal = calibrator ?: HotPixelMap.Calibrator(width, height, period, b, w).also { calibrator = it }
            busy = true
            worker.execute {
                val reason = cal.add(codes, dark = true)
                cameraHandler.post { onAnalyzed(cal, reason) }
            }
            return true
        }

        private fun onAnalyzed(cal: HotPixelMap.Calibrator, reason: String?) {
            busy = false
            if (hotPixelCalibration !== this) return
            if (reason != null) {
                if (++rejected >= 3) return finish("HOT PIXELS: ${reason.uppercase()} — COVER THE LENS AND RETRY", save = false)
                return
            }
            if (cal.frames < FRAMES_PER_PHASE) return
            found += cal.result().asIterable()
            if (++phase < phases.size) arm() else finish("", save = true)
        }

        fun finish(message: String, save: Boolean) {
            hotPixelCalibration = null
            worker.shutdown()
            selectedIso = savedIso
            selectedExposureNanos = savedShutter
            updateRepeatingRequest(preserveRawZslBuffer = false)
            val k = key
            val text = if (save && k != null) {
                // Redo replaces the map (burst-learned points come back on their own).
                HotPixelMap.merge(k, width, height, period, found.toIntArray(), replace = true)
                "HOT PIXELS: ${found.size} SAVED FOR THIS LENS"
            } else message.ifEmpty { "HOT PIXELS: CANCELLED" }
            onState(text)
            onDone(text)
        }
    }

    @Volatile private var hotPixelCalibration: HotPixelCalibration? = null

    /** Settings > Calibrate hot pixels: dark bursts at two exposures for the current lens and RAW mode. */
    fun calibrateHotPixels(onDone: (String) -> Unit) {
        if (!isOnCameraThread()) { cameraHandler.post { calibrateHotPixels(onDone) }; return }
        if (hotPixelCalibration != null) return
        val run = HotPixelCalibration(onDone)
        hotPixelCalibration = run
        if (!run.start()) { hotPixelCalibration = null; onDone("HOT PIXELS: CAMERA NOT READY") }
    }

    private fun updateDynamicExposureFromMetering(meteredIso: Int, meteredShutter: Long) {
        val settings = dynamicExposureSettings
        if (!(settings.enabled || autoRawAeActive()) || selectedIso != null || selectedExposureNanos != null ||
            meteredIso <= 0 || meteredShutter <= 0L || captureInProgress.get()
        ) return
        // Seed only: once the RAW custom loop publishes a live pair it owns the exposure
        // and hardware-AE seeding stops mattering. Respect per-lens profile bounds here too.
        if (program.iso != null && programStreaming) return
        val isoRange = LapisRootSession.isoRange(characteristics) ?: return
        val shutterRange = characteristics?.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return
        val profile = effectiveProgramProfile()
        val limits = ProgramAeSolver.resolveLimits(
            profile, isoRange.lower, isoRange.upper, shutterRange.lower, shutterRange.upper,
            autoSafeShutterNanos = { resolveDynamicShutterLimit(DynamicExposureSettings(enabled = true), shutterRange.upper) },
            autoSafeStartNanos = { photonCapStartNanos(shutterRange.upper) }
        )
            ?: ExposureBalanceLimits(
                isoRange.lower,
                settings.isoLimit.takeIf { it > 0 }?.coerceIn(isoRange.lower, isoRange.upper) ?: isoRange.upper,
                shutterRange.lower,
                resolveDynamicShutterLimit(settings, shutterRange.upper),
                minOf(ProgramAeSolver.SHUTTER_START_NANOS, resolveDynamicShutterLimit(settings, shutterRange.upper))
            )
        val (lockedIsoEff, lockedShutterEff) = ProgramAeSolver.resolveLockedValues(
            profile, limits, meteredIso.coerceIn(limits.isoMin, limits.isoMax),
            meteredShutter.coerceIn(limits.shutterMinNanos, limits.shutterMaxNanos),
            lastIso, lastExposureNanos
        )
        val result = AutoExposureBalance.applyProgram(
            meteredIso,
            meteredShutter,
            profile.balance,
            limits,
            profile.lockMode,
            lockedIsoEff,
            lockedShutterEff
        )
        program.iso = result.iso
        program.shutterNanos = result.shutterNanos
        program.isoLimited = result.isoLimited
        program.shutterLimited = result.shutterLimited
        // Hardware-AE seed before the RAW loop converges; afterwards the AE_OFF live
        // pair owns the exposure.
    }

    private fun dynamicExposureDisplayActive(): Boolean =
        (dynamicExposureSettings.enabled || autoRawAeActive()) && !rawZslRequested &&
            selectedIso == null && selectedExposureNanos == null

    private fun resolveDynamicShutterLimit(settings: DynamicExposureSettings, sensorMax: Long): Long {
        if (settings.shutterLimitNanos > 0L) return settings.shutterLimitNanos.coerceAtMost(sensorMax)
        if (!settings.useAutoSafeShutter) return sensorMax
        // PhotonCamera photo handheld curve: 1/30 -> 1/15 s scaled by focal x
        // stability, end held at 1/15 s (PhotonExposureRules).
        return PhotonExposureRules.photoCaps(photonDynamicFactor()).second.coerceIn(1L, sensorMax)
    }

    /** Start of the PhotonCamera photo ramp (scaled like the end). */
    private fun photonCapStartNanos(sensorMax: Long): Long =
        PhotonExposureRules.photoCaps(photonDynamicFactor()).first.coerceIn(1L, sensorMax)

    private val handheldFactor = PhotonExposureRules.FactorHold()

    /**
     * PhotonCamera getDynamicScalingFactor for the current lens and hand (no digital zoom here).
     * It limits a live exposure, so it uses the slow shake reading and is held: the raw one spans
     * ~0.1 s and swung the limit between 1/15 and 1/71 s several times a second.
     */
    private fun photonDynamicFactor(): Double {
        val shakiness = motionTracker.steadyShakiness().takeIf { it >= 0f && motionTracker.isRunning() }
        return handheldFactor.update(selectedCameraId, photonLensFactor(shakiness?.toDouble()))
    }

    /** [shakiness] null: the lens alone, at PhotonCamera's nominal hand. */
    private fun photonLensFactor(shakiness: Double?): Double {
        val focalLength = characteristics?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            ?.firstOrNull() ?: 4.75f
        val sensorWidth = characteristics?.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 7.1f
        val equivalentFocalLength = (36f / sensorWidth.coerceAtLeast(0.1f)) * focalLength
        return PhotonExposureRules.dynamicFactor(equivalentFocalLength.toDouble(), 1.0, lensHasOis(), shakiness)
    }

    private fun standardAeMeteringRegions(): Array<MeteringRectangle>? {
        val active = meteringCrop()?.rect() ?: return null
        return when (aeMeteringMode) {
            AeMeteringMode.AUTO -> null
            AeMeteringMode.CENTER_WEIGHTED -> {
                val maxRegions = characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
                if (maxRegions >= 3) {
                    arrayOf(
                        centeredMeteringRectangle(active, 0.70f, 200),
                        centeredMeteringRectangle(active, 0.45f, 300),
                        centeredMeteringRectangle(active, 0.20f, 500)
                    )
                } else {
                    arrayOf(centeredMeteringRectangle(active, 0.60f, MeteringRectangle.METERING_WEIGHT_MAX))
                }
            }
            AeMeteringMode.FRAME_AVERAGE -> arrayOf(
                MeteringRectangle(Rect(active), MeteringRectangle.METERING_WEIGHT_MAX)
            )
            AeMeteringMode.SPOT -> arrayOf(
                centeredMeteringRectangle(active, 0.158f, MeteringRectangle.METERING_WEIGHT_MAX)
            )
        }
    }

    private fun centeredMeteringRectangle(active: Rect, scale: Float, weight: Int): MeteringRectangle {
        val width = (active.width() * scale).toInt().coerceAtLeast(1)
        val height = (active.height() * scale).toInt().coerceAtLeast(1)
        val left = active.left + (active.width() - width) / 2
        val top = active.top + (active.height() - height) / 2
        return MeteringRectangle(Rect(left, top, left + width, top + height), weight)
    }

    private val debugCaptureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureStarted(session: CameraCaptureSession, request: CaptureRequest,
            timestamp: Long, frameNumber: Long) {
            if (session !== this@RawCameraController.session) return
            val command = request.tag as? PhotoAutoFocus.Command ?: return
            if (command.trigger == CaptureRequest.CONTROL_AF_TRIGGER_START)
                touchFocus.onStartFrame(command.runId, frameNumber)
            else touchFocus.onRegionFrame(command.runId, frameNumber)
        }

        override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest,
            failure: CaptureFailure) {
            if (session !== this@RawCameraController.session) return
            val command = request.tag as? PhotoAutoFocus.Command ?: return
            Log.w(LOG_TAG, "AF_TRIGGER_FAILED route=$selectedCameraId run=${command.runId} trigger=${command.trigger} frame=${failure.frameNumber} reason=${failure.reason}")
            touchFocus.onCommandFailed(command.runId)
        }

        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult
        ) {
            if (session !== this@RawCameraController.session) return
            (request.tag as? PhotoAutoFocus.Command)?.let { command ->
                CameraResultDiagnostics(selectedCameraId.orEmpty(), "af-trigger").result(request, result, true)
                if (command.trigger == CaptureRequest.CONTROL_AF_TRIGGER_START)
                    touchFocus.onStartFrame(command.runId, result.frameNumber)
                else touchFocus.onRegionFrame(command.runId, result.frameNumber)
            }
            val physical = pinnedSensorResult(result)
            fun <T> sensor(key: CaptureResult.Key<T>): T? = physical?.get(key) ?: result.get(key)
            // One-shot 3A results can contain the entire PRECAPTURE transition
            // between repeating results. Feed them to the same waiter.
            flashPrecapture?.let { wait ->
                if (wait.onAeState(sensor(CaptureResult.CONTROL_AE_STATE), SystemClock.elapsedRealtime()))
                    finishFlashPrecapture()
            }
            if (previewSurface == null && rawReader != null) {
                result.get(CaptureResult.SENSOR_TIMESTAMP)?.let(pairing::dropPreviewRaw)
            }
            if (request.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_ON) {
                updateDynamicExposureFromMetering(
                    sensor(CaptureResult.SENSOR_SENSITIVITY) ?: 0,
                    sensor(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                )
            }
            publishDebugState(request, physical ?: result, force = true)
            touchFocus.onResult(result.frameNumber, sensor(CaptureResult.CONTROL_AF_MODE),
                sensor(CaptureResult.CONTROL_AF_STATE), sensor(CaptureResult.LENS_FOCUS_DISTANCE))
        }
    }

    private fun publishDebugState(
        request: CaptureRequest,
        result: CaptureResult,
        force: Boolean = false
    ) {
        val now = SystemClock.elapsedRealtime()
        if (!force && now - lastDebugUpdateMs < DEBUG_UPDATE_INTERVAL_MS) return
        lastDebugUpdateMs = now
        val afMode = result.get(CaptureResult.CONTROL_AF_MODE)
        val afState = result.get(CaptureResult.CONTROL_AF_STATE)
        val afTrigger = request.get(CaptureRequest.CONTROL_AF_TRIGGER)
        onDebugState(ControllerDebugText.debugOverlay(DebugOverlaySnapshot(
            afMode = afMode,
            afTrigger = afTrigger,
            afState = afState,
            cameraSequenceBusy = cameraCaptureSequenceActive,
            saveQueue = pendingFrameSaveCount.get(),
            saveQueueLimit = if (captureFormat.includesJpeg) MAX_IN_FLIGHT_JPEG_SAVES else MAX_IN_FLIGHT_DNG_SAVES,
            aeMode = result.get(CaptureResult.CONTROL_AE_MODE),
            aeTrigger = request.get(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER),
            aeState = result.get(CaptureResult.CONTROL_AE_STATE),
            oisMode = result.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE),
            iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0,
            exposureNanos = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L,
            programEnabled = dynamicExposureSettings.enabled,
            programProfile = effectiveProgramProfile(),
            isoCapHit = program.isoLimited,
            shutterCapHit = program.shutterLimited,
            ettrCaptureActive = ettrCaptureActive(),
            programTargetIso = program.targetIso,
            programTargetShutterNanos = program.targetShutterNanos,
            liveIso = program.iso,
            liveShutterNanos = program.shutterNanos,
            programConverged = program.converged,
            programBrightness = program.brightness,
            ettrEnabled = ettr.settings.enabled,
            ettrModeAvailable = ettrModeAvailable(),
            ettrIso = ettr.iso,
            ettrShutterNanos = ettr.shutterNanos,
            ettrConverged = ettr.converged,
            ettrHottest = ettr.hottest,
            ettrClipHot = ettr.clipHot,
            ettrClipSecond = ettr.clipSecond,
            zslStreaming = rawZslStreaming,
            zslBuffered = rawZslBuffer?.size ?: 0,
            zslCapacity = rawZslCapacity,
            gyroMotion = motionTracker.currentMotion(),
        )))
        publishRawVfDebug(force = force)
    }

    private fun publishRawVfDebug(force: Boolean = false) {
        val vf = activeVf() ?: return
        val now = SystemClock.elapsedRealtime()
        if (!force && now - lastRawVfDebugMs < RAW_VF_DEBUG_INTERVAL_MS) return
        lastRawVfDebugMs = now
        onRawVfDebug(formatRawVfDebug(vf.snapshot()))
    }

    internal fun formatRawVfDebug(stats: RawVfStats): String = ControllerDebugText.rawVfDebug(
        stats, vfOverlayEffectBits(stats.jpeg, jpegOutputSettings, denoiseSettings.rawDenoise.active))

    /** One line per session so logcat shows the idle AF contract for diagnosis. */
    private fun logAfCapabilities() {
        val c = characteristics ?: return
        val modes = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
        val maxAf = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        Log.i(
            LOG_TAG,
            "AF caps modes=[${modes.joinToString(",") { Camera2Names.afModeName(it) }}] " +
                "maxAfRegions=$maxAf idle=${Camera2Names.afModeName(continuousPictureAfMode())}"
        )
    }

    fun onDeviceOrientationChanged(degrees: Int) {
        deviceOrientationDegrees = degrees
    }

    /**
     * Publishes the stills bit depth and selected photo resolution for the header.
     * MainActivity also calls this when leaving video mode to restore the photo labels.
     */
    fun republishInfo() {
        if (lastSensorInfo.isEmpty()) return
        onInfo(
            String.format(java.util.Locale.US, "DNG\n%d-bit RAW", lastWhiteLevelBits),
            photoOutputSize()?.let { "RAW\n${it.width}x${it.height}" } ?: lastSensorInfo
        )
    }

    private fun photoOutputSize(): Size? {
        val reader = rawReader ?: return null
        if (selectedCameraId == "0" && photoControlsBeforeVideo == null &&
            LapisRootProfile.mode(context).isHexa
        ) {
            return if (LapisRootProfile.mode(context).hexaZoom > 1) Size(4080, 3056) else Size(8160, 6120)
        }
        val photo = photoStream
        if (photo != null || (vivoGateHeld && rawStillOnlySession)) {
            val pixels = characteristics?.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
            val (width, height) = FullSizeRaw.cropSize(
                photo?.width ?: reader.width, photo?.height ?: reader.height,
                pixels?.width ?: 0, pixels?.height ?: 0, cornerHalf = photo?.cornerHalf == true
            )
            val divisor = if (photo?.block == 4) 2 else 1
            return Size(width / divisor, height / divisor)
        }
        if (rawStillOnlySession || xiaomiRaw50Session ||
            (selectedCameraId == "0" && lapisSessionSpec?.mode == LapisRootProfile.Mode.FULL)
        ) {
            return Size(reader.width, reader.height)
        }
        val settings = mfsrSettings
        if (settings.isOn(MfsrEngine.MFSR) && settings.mfsrFullRes) {
            return Size(reader.width * 2, reader.height * 2)
        }
        if (settings.isOn(MfsrEngine.LKR) && (settings.lkrFullRes || settings.lkrZoom == LkrZoom.FULL_2X)) {
            val crop = settings.lkrZoom.crop(reader.width, reader.height)
            return Size((crop?.get(2) ?: reader.width) * 2, (crop?.get(3) ?: reader.height) * 2)
        }
        return null
    }

    private fun captureCallback(generation: Int, captureId: Int) = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureStarted(session: CameraCaptureSession, request: CaptureRequest, timestamp: Long, frameNumber: Long) {
            val window = burstWindow ?: return
            if (!isCurrent(generation) || captureId != captureSequence.get()) return
            window.onStarted((request.tag as? CaptureTag)?.frameNumber ?: return)
            feedBurst()
        }

        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            if (!isCurrent(generation) || captureId != captureSequence.get()) {
                // A wedged HAL can still deliver after the watchdog forgot this
                // capture; make the drop visible instead of silent.
                Log.w(LOG_TAG, "RAW result dropped id=$captureId current=${captureSequence.get()} frame=${result.frameNumber}")
                return
            }
            val tag = request.tag as? CaptureTag
            if (lostRawBufferFrames.remove(result.frameNumber)) {
                // C4: the RAW image for this result will never arrive.
                onForwardFrameLost(result.frameNumber, "RAW buffer lost")
                return
            }
            // A full-size still bound to a physical camera carries that camera's own timestamp.
            val timestamp = (if (photoStream == null) null
                else physicalCaptureResult(result, activePhysicalCameraId)?.get(CaptureResult.SENSOR_TIMESTAMP))
                ?: result.get(CaptureResult.SENSOR_TIMESTAMP) ?: run {
                if (activeFramesRemaining.decrementAndGet() <= 0) {
                    finishCapture("CAPTURE ERROR: sensor timestamp missing")
                    resumeRawZslIfIdle()
                }
                return
            }
            Log.i(
                LOG_TAG,
                "RAW result id=$captureId frame=${tag?.frameNumber ?: "?"}/${tag?.frameCount ?: "?"} " +
                    "timestamp=$timestamp"
            )
            // The still can run another sensor mode than the preview (50 MP from a binned preview).
            if ((tag?.frameNumber ?: 1) == 1) {
                CameraResultDiagnostics(selectedCameraId.orEmpty(), "still").result(request, result, true)
            }
            Log.i(LOG_TAG, "FLASH_RESULT id=$captureId requestAe=${request.get(CaptureRequest.CONTROL_AE_MODE)} " +
                "requestFlash=${request.get(CaptureRequest.FLASH_MODE)} resultAe=${result.get(CaptureResult.CONTROL_AE_MODE)} " +
                "aeState=${result.get(CaptureResult.CONTROL_AE_STATE)} flashState=${result.get(CaptureResult.FLASH_STATE)} " +
                "iso=${result.get(CaptureResult.SENSOR_SENSITIVITY)} ns=${result.get(CaptureResult.SENSOR_EXPOSURE_TIME)}")
            pairing.putForwardResult(timestamp, result)
            schedulePairTimeout(timestamp, reportCaptureFailure = true)
            pairAvailableFrame(timestamp)
        }

        override fun onCaptureSequenceCompleted(
            session: CameraCaptureSession,
            sequenceId: Int,
            frameNumber: Long
        ) {
            if (!isCurrent(generation) || captureId != captureSequence.get()) return
            if (burstWindow == null) cameraCaptureSequenceActive = false // else more groups follow
        }

        override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
            if (!isCurrent(generation) || captureId != captureSequence.get()) {
                Log.w(LOG_TAG, "RAW capture failure dropped id=$captureId current=${captureSequence.get()} " +
                    "reason=${failure.reason} frame=${failure.frameNumber}")
                return
            }
            Log.e(
                LOG_TAG,
                "RAW capture failed id=$captureId reason=${failure.reason} frame=${failure.frameNumber}"
            )
            cameraCaptureSequenceActive = false
            // C3: only this frame is lost; an image it may still push
            // (wasImageCaptured) has no result and expires unpaired.
            onForwardFrameLost(failure.frameNumber, "reason ${failure.reason}")
        }

        override fun onCaptureBufferLost(
            session: CameraCaptureSession,
            request: CaptureRequest,
            target: Surface,
            frameNumber: Long
        ) {
            if (!isCurrent(generation) || captureId != captureSequence.get()) return
            if (target != (photoReader ?: rawReader)?.surface) return
            Log.w(LOG_TAG, "RAW buffer lost id=$captureId frame=$frameNumber")
            // C4: if the result already arrived it is waiting for an image
            // that will never come; resolve now instead of waiting out
            // PAIR_TIMEOUT_MS. Otherwise drop the result when it arrives.
            if (pairing.dropForwardResultForFrame(frameNumber)) {
                onForwardFrameLost(frameNumber, "RAW buffer lost")
            } else {
                lostRawBufferFrames += frameNumber
            }
        }

        override fun onCaptureSequenceAborted(session: CameraCaptureSession, sequenceId: Int) {
            if (!isCurrent(generation) || captureId != captureSequence.get()) return
            Log.e(LOG_TAG, "RAW capture aborted id=$captureId sequence=$sequenceId")
            cameraCaptureSequenceActive = false
            if (activeBurstPipelined) refusePipelinedBursts("sequence aborted")
            if (topupActive) {
                Log.w(LOG_TAG, "Top-up capture aborted; saving partial burst")
                finishTopupBurst()
                noteChainDeadAndMaybeRecover()
                return
            }
            finishCapture("CAPTURE ABORTED")
            resumeRawZslIfIdle()
            noteChainDeadAndMaybeRecover()
        }
    }

    private fun pairAvailableFrame(timestamp: Long) = pairing.pairAvailable(timestamp)

    /** Completed ZSL pair: ring admission unless the stream or its epoch is gone. */
    private fun onZslPair(timestamp: Long, image: Image, pending: PendingZslResult) {
        if (!rawZslStreaming || rawZslDisabledForSession || zslHealth.streamBroken || !rawZslRequested ||
            pending.requestEpoch != rawZslRequestEpoch
        ) {
            RawImageOwnership.release(image)
            return
        }
        if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
            Log.d(LOG_TAG, "RAW ZSL paired exact timestamp=$timestamp")
        }
        admitToRing(image, pending.result, pending.motionRadiansPerSecond, timestamp, approximate = false)
    }

    /**
     * Shared ring admission: histogram sample, ownership transfer, stall-clock
     * tick, buffer-state publish. Returns false (caller closes) only when the
     * controller cannot retain the frame.
     */
    private fun admitToRing(
        image: Image,
        result: TotalCaptureResult,
        motionRadiansPerSecond: Float,
        timestampNanos: Long,
        approximate: Boolean
    ): Boolean {
        if (!running) {
            RawImageOwnership.release(image)
            return false
        }
        val c = characteristics ?: run {
            RawImageOwnership.release(image)
            return false
        }
        publishRawScopeIfDue(image, c, result = result)
        val buffer = rawZslBuffer ?: run {
            RawImageOwnership.release(image)
            return false
        }
        buffer.add(image, result, motionRadiansPerSecond, timestampNanos, approximate)
        zslHealth.onRingAdmission()
        publishRawZslBufferState()
        return true
    }

    /**
     * Grace admission for a ZSL image whose capture result
     * never arrived before the pairing window expired. Admits it carrying the
     * latest preview result (flagged approximate) instead of dropping it, so a
     * capture-result stall starves neither the ring nor the reader budget. A
     * result that arrived but could not pair (blocked moment) still admits as
     * exact. Never admits while the stream is down, parked, or latched — those
     * frames belong to nobody and are closed by the caller.
     */
    private fun admitStaleZslFrame(
        timestamp: Long,
        image: Image,
        exactResult: TotalCaptureResult?
    ): Boolean {
        if (!running || !rawZslStreaming || !rawZslRequested || timestamp < zslMeteringTimestampFloor ||
            isRawZslBlocked()
        ) return false
        val result = exactResult ?: latestPreviewResult ?: return false
        val approximate = exactResult == null
        val exposure = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
        val skew = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L
        val motion = motionTracker.motionForFrame(timestamp, exposure, skew, rawZslRealtimeTimestamps)
        if (Log.isLoggable(LOG_TAG, Log.DEBUG)) {
            Log.d(
                LOG_TAG,
                "RAW ZSL admitted ${if (approximate) "approximate" else "late exact"} " +
                    "timestamp=$timestamp"
            )
        }
        return admitToRing(image, result, motion, timestamp, approximate)
    }

    private fun publishRawZslBufferState() {
        val bufferedCount = rawZslBuffer?.size ?: 0
        if (!zslHealth.filled && bufferedCount >= rawZslCapacity) {
            zslHealth.filled = true
            cancelRawZslWatchdog()
            onState("ZSL ACTIVE")
        }
        if (bufferedCount != rawZslReportedSize) {
            rawZslReportedSize = bufferedCount
            publishRawZslStatus(
                RawZslState.ACTIVE,
                "$bufferedCount/$rawZslCapacity RAW frames buffered"
            )
        }
    }

    private fun publishRawScopeIfDue(
        image: Image,
        cameraCharacteristics: CameraCharacteristics,
        force: Boolean = false,
        result: TotalCaptureResult? = latestPreviewResult
    ) = scopes.publishRawScopeIfDue(image, cameraCharacteristics, force, result)

    private fun publishDevelopedScope(bitmap: Bitmap) = scopes.publishDevelopedScope(bitmap)

    private fun publishDevelopedJxlScope(developed: DevelopedJxl) = scopes.publishDevelopedJxlScope(developed)

    /** Completed forward pair: routes to save, top-up, bracket or dual-RAW. */
    private fun onForwardPair(timestamp: Long, image: Image, result: TotalCaptureResult) {
        val remaining = activeFramesRemaining.decrementAndGet()
        Log.i(LOG_TAG, "RAW paired timestamp=$timestamp remaining=$remaining")
        // Any paired frame proves the HAL is producing: chains that pair then
        // die are partials, never session-wedge candidates (see
        // noteChainDeadAndMaybeRecover).
        chainPairedAny = true
        consecutiveDeadChains = 0
        zslHealth.onForwardPair()
        if (remaining <= 0) cancelCaptureTimeout()
        if (activeDualRaw) pendingDualRawFrames += PendingHdrFrame(image,result)
        else if (activePhotoMerge) pendingPhotoMergeFrames += BufferedRawFrame(
            image, result, timestamp,
            result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L,
            result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L,
            motionTracker.currentMotion()
        )
        else if (topupActive) accumulateTopupFrame(image, result)
        else if (activeHdrBracket) pendingHdrFrames += PendingHdrFrame(image, result)
        else saveRawFrame(image, result, null)
        // Serialized still chain (fallback when pipelined bursts failed on this
        // device, see stillBurstPipelined): each pair completion submits the next
        // prebuilt still, one frame in flight. A pipelined burst leaves the queue
        // empty, so this is a no-op there.
        if (remaining > 0) {
            afterForwardFrame(arrived = true)
            return
        }
        // The RAW Image and its exact TotalCaptureResult are now owned by the bounded writer.
        // Reopen the shutter immediately; do not make capture latency depend on development.
        completeForwardCapture()
    }

    /**
     * Every frame of the forward capture is resolved (paired or lost): hand the
     * collected frames to their save path and reopen the shutter.
     */
    private fun completeForwardCapture() {
        val press = nextPress
        if (activePhotoMerge) {
            finishPhotoMerge()
            press?.let(::startNextPress)
        } else if (topupActive) finishTopupBurst()
        else {
            if (activeDualRaw) {
                activeDualRaw = false
                val pair = pendingDualRawFrames.toList()
                pendingDualRawFrames.clear()
                saveDualRaw(pair)
            }
            if (activeHdrBracket) {
                resetHdrBracketState()
                saveHdrBracket(pendingHdrFrames.toList())
                pendingHdrFrames.clear()
            }
            finishCapture()
            resumeRawZslIfIdle()
        }
    }

    /** Transfer arrived frames once; fewer than two is a failed merge. */
    private fun finishPhotoMerge() {
        val shortFrames = forwardShortFrames
        forwardShortFrames = 0
        val (selected, hdrTail) = pendingPhotoMergeFrames.toList().let { all ->
            if (shortFrames == 0) all to 0 else HighlightFrames.shortLast(all) {
                it.exposureNanos.toDouble() * (it.result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 1) }
        }
        pendingPhotoMergeFrames.clear()
        activePhotoMerge = false
        val crawTarget = burstCrawTarget
        if (crawTarget != null) {
            val done = takeBurstCrawDone()
            val chars = characteristics
            if (selected.isEmpty() || chars == null) {
                selected.forEach { RawImageOwnership.release(it.image) }
                finishCapture("BURST EMPTY")
                done?.invoke(null)
                return
            }
            val orientation = burstCrawOrientation
            // Queued first: the ring may only refill once these frames are counted.
            enqueueBurstCraw(selected, chars, crawTarget, orientation) { done?.invoke(it) }
            finishCapture()
            lockPanoramaSweep(selected)
            return
        }
        if (selected.size < 2) {
            selected.forEach { RawImageOwnership.release(it.image) }
            finishCapture("MERGE FAILED: fewer than two RAW frames")
            return
        }
        Log.i(LOG_TAG, "PHOTO_MERGE mode=$activeCaptureExposureMode frames=${selected.size} " +
            "iso=${selected.first().result.get(CaptureResult.SENSOR_SENSITIVITY)} " +
            "exposureNs=${selected.first().exposureNanos} " +
            "pairs=${selected.joinToString { "${it.result.get(CaptureResult.SENSOR_SENSITIVITY)}:${it.exposureNanos}" }}")
        onState("${if (activeMfsrSettings.enabled) activeMfsrSettings.label else "HDR+"} ×${selected.size} • PREPARING")
        if (activeMfsrSettings.enabled) saveMfsrMerge(selected, hdrTail) else saveHdrPlusMerge(selected)
        finishCapture()
        publishRawZslStatus()
    }

    /**
     * One frame of a forward capture will never pair: its capture failed
     * (C3) or its RAW buffer was lost (C4). Camera2: "Other requests are
     * unaffected" (CameraCaptureSession.CaptureCallback.onCaptureFailed), so
     * the rest of the capture continues and the frames that do arrive are
     * saved. Keyed by HAL frame number and idempotent: a lost buffer can be
     * reported through both onCaptureBufferLost and onCaptureFailed
     * (CaptureFailure.wasImageCaptured). See docs/refactor/capture-study.md.
     */
    private fun onForwardFrameLost(frameNumber: Long, reason: String) {
        if (!lostForwardFrames.add(frameNumber)) return
        if (activeBurstPipelined) refusePipelinedBursts("frame $frameNumber lost ($reason)")
        val remaining = activeFramesRemaining.decrementAndGet()
        Log.w(LOG_TAG, "Forward frame $frameNumber lost ($reason); remaining=$remaining")
        if (remaining > 0) {
            afterForwardFrame(arrived = false)
            return
        }
        cancelCaptureTimeout()
        if (!chainPairedAny && !topupActive) {
            if (retakeLostStill(reason)) return
            // Nothing arrived at all: same outcome as before (C3/C4 only
            // changed partial captures).
            finishCapture("CAPTURE FAILED: $reason")
            resumeRawZslIfIdle()
            noteChainDeadAndMaybeRecover()
            return
        }
        completeForwardCapture()
        if (!chainPairedAny) noteChainDeadAndMaybeRecover()
    }

    /** DCG14 must retain AE and the root scenario on every metering/capture request. */
    private fun captureDcgDualRaw() {
        val orientation = deviceOrientationDegrees
        postShutter {
            val spec = lapisSessionSpec?.takeIf { it.dcg } ?: return@postShutter
            val c = characteristics ?: return@postShutter
            val device = camera ?: return@postShutter
            val currentSession = session ?: return@postShutter
            val reader = rawReader ?: return@postShutter
            val surface = previewSurface
            val range = c[CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE]
            val step = c[CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP]?.toDouble() ?: 0.0
            if (range == null || step <= 0.0) {
                onState("DCG14 HDR NEEDS AE COMPENSATION"); return@postShutter
            }
            val base = exposureCompensation.coerceIn(range.lower, range.upper)
            val short = (base - kotlin.math.ceil(2.0 / step).toInt()).coerceAtLeast(range.lower)
            if ((base - short) * step < 1.0) {
                onState("DCG14 HDR EXPOSURE LIMIT"); return@postShutter
            }
            if (!beginCapture(CaptureFormat.DNG_ONLY, requiredSaveSlots=2, orientationSnapshot=orientation)) return@postShutter
            activeDualRaw = true
            activeDcgDualRaw = true
            closeAllPendingPairs()
            stopRepeatingRawBeforeForwardCapture(currentSession,reader)
            activeFramesRemaining.set(2)
            val generation = lifecycleGeneration
            val id = captureSequence.incrementAndGet()
            val callback = captureCallback(generation, id)
            val seed = latestPreviewResult
            val focus = selectedFocusDistanceDiopters ?: seed?.get(CaptureResult.LENS_FOCUS_DISTANCE)
            fun request(index: Int, still: Boolean): CaptureRequest =
                device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                    surface?.let { addTarget(it) }
                    if (still || surface == null) addTarget(reader.surface)
                    if (still) setTag(CaptureTag(id,index+1,2))
                    applyCameraControls(this, applyDynamicCurve=false)
                    focus?.let {
                        set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_OFF)
                        set(CaptureRequest.LENS_FOCUS_DISTANCE,it)
                    }
                    if (c[CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE] == true)
                        set(CaptureRequest.CONTROL_AWB_LOCK,true)
                    spec.applyRequest(this)
                    set(CaptureRequest.CONTROL_AE_LOCK,false)
                    set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,if(index==0) short else base)
                }.build()
            fun active() = isCurrent(generation) && captureSequence.get() == id &&
                activeDualRaw && captureInProgress.get()
            fun meter(index: Int) {
                if (!active()) return
                try {
                    var count = 0
                    var submitted = false
                    currentSession.setRepeatingRequest(request(index,false),object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                            if (isCurrent(generation) && surface == null)
                                result[CaptureResult.SENSOR_TIMESTAMP]?.let(pairing::dropPreviewRaw)
                            if (!active() || submitted) return
                            count++
                            val state = result[CaptureResult.CONTROL_AE_STATE]
                            if (count < 6 || state != CaptureResult.CONTROL_AE_STATE_CONVERGED) {
                                if (count >= 90) { submitted=true; finishCapture("DCG14 HDR AE DID NOT SETTLE") }
                                return
                            }
                            submitted = true
                            try {
                                s.capture(request(index,true),object : CameraCaptureSession.CaptureCallback() {
                                    override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                                        callback.onCaptureCompleted(session,request,result)
                                        if (index==0) meter(1)
                                    }
                                    override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                                        callback.onCaptureFailed(session,request,failure)
                                        if (active()) finishCapture("DCG14 HDR CAPTURE ERROR")
                                    }
                                },cameraHandler)
                            } catch (failure: Exception) {
                                Log.e("RawLensDualRaw","DCG14 capture failed",failure)
                                finishCapture("DCG14 HDR CAPTURE ERROR")
                            }
                        }
                    },cameraHandler)
                } catch (failure: Exception) {
                    Log.e("RawLensDualRaw","DCG14 metering failed",failure)
                    finishCapture("DCG14 HDR METERING ERROR")
                }
            }
            cameraCaptureSequenceActive = true
            scheduleCaptureTimeout(id)
            onState("DCG14 AUTO AE HDR ×2")
            meter(0)
        }
    }

    private fun saveDualRaw(frames: List<PendingHdrFrame>) {
        val c = characteristics
        if (c == null || frames.size != 2) {
            frames.forEach { RawImageOwnership.release(it.image) }
            onState("RAW HDR TEST PAIR MISSING")
            return
        }
        val orientation = activeOutputOrientation
        val captureTime = System.currentTimeMillis()
        val gps = gpsLocation()
        // Frozen at shutter time like every other save (W4).
        val cameraId = selectedCameraId ?: "unknown"
        val generation = lifecycleGeneration
        val ordered = frames.sortedBy { (it.result.request.tag as? CaptureTag)?.frameNumber ?: Int.MAX_VALUE }
        beginPendingSave()
        pendingFrameSaveCount.addAndGet(2)
        val owner = CloseOnceOwner(frames) { RawImageOwnership.release(it.image) }
        // Frames go back right after the GPU merge (before the DNG write); the
        // ZSL/RAW viewfinder stream cannot restart while they are held.
        val framesReleased = java.util.concurrent.atomic.AtomicBoolean(false)
        fun releaseFrames() {
            if (!framesReleased.compareAndSet(false, true)) return
            try { owner.close() } finally {
                cameraHandler.post {
                    pendingFrameSaveCount.addAndGet(-2)
                    closeRetiredRawReaders()
                    if (running && !destroyed) {
                        refreshCaptureAvailability()
                        resumeRawZslIfIdle()
                        publishRawZslStatus()
                    }
                }
            }
        }
        val released = AutoCloseable { try { releaseFrames() } finally { postSaveCompletion(0) } }
        val job = OwnedCaptureJob(released) {
            try {
                DualRawSaver.save(context,c,ordered[0].image,ordered[0].result,
                    ordered[1].image,ordered[1].result,orientation,captureTime,gps,
                    cameraId, onInputsConsumed = ::releaseFrames)
                cameraHandler.post { if (isCurrent(generation)) onState("RAW HDR TEST DNG SAVED") }
            } catch (failure: Exception) {
                Log.e("RawLensDualRaw","Merge/save failed",failure)
                cameraHandler.post { if (isCurrent(generation)) onState("RAW HDR TEST SAVE ERROR") }
            } catch (failure: OutOfMemoryError) {
                Log.e("RawLensDualRaw","Merge ran out of memory",failure)
                cameraHandler.post { if (isCurrent(generation)) onState("RAW HDR TEST MEMORY LIMIT") }
            }
        }
        // DNG-only output: the parallel DNG worker, so the pair never waits
        // behind a long HDR+/MFSR merge on the serial writer.
        try { dngWriter.execute(job) } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun(); onState("QUEUE FULL")
        }
    }

    private fun saveHdrBracket(pending: List<PendingHdrFrame>) {
        val c = characteristics ?: return pending.forEach { RawImageOwnership.release(it.image) }
        if (pending.size < 2) return pending.forEach { RawImageOwnership.release(it.image) }
        val ownership = CloseOnceOwner(pending) { RawImageOwnership.release(it.image) }
        val orientation = activeOutputOrientation
        val cameraId = selectedCameraId ?: "unknown"
        // One identifier for the whole set, independent of serialization/development latency.
        val captureId = System.currentTimeMillis()
        // One fix for the whole set: every bracket shares the same geotag.
        val captureGps = gpsLocation()
        // Every setting the job reads is frozen here, at shutter time, like
        // the single-frame save (W4): the job runs later on the writer.
        val captureDngBackend = dngWriterBackend()
        val captureDngOverrides = dngMetadataOverrides(cameraId)
        val captureDngCompression = dngCompression()
        beginPendingSave()
        pendingFrameSaveCount.addAndGet(pending.size)
        val saveGeneration = lifecycleGeneration
        fun reportSaveState(message: String) {
            cameraHandler.post { if (isCurrent(saveGeneration)) onState(message) }
        }
        // The job unpacks every bracket into its own buffers first; the camera
        // frames (and the shutter) are handed back then, not after the merge.
        val framesReleased = java.util.concurrent.atomic.AtomicBoolean(false)
        fun releaseFrames() {
            if (!framesReleased.compareAndSet(false, true)) return
            try { ownership.close() } finally {
                cameraHandler.post {
                    pendingFrameSaveCount.addAndGet(-pending.size)
                    closeRetiredRawReaders()
                    if (running && !destroyed) {
                        refreshCaptureAvailability()
                        resumeRawZslIfIdle()
                        publishRawZslStatus()
                    }
                }
            }
        }
        val releasedOwnership = AutoCloseable {
            try { releaseFrames() } finally { postSaveCompletion(0) }
        }
        val input = HdrBracketSaveInput(
            characteristics = c, orientation = orientation, cameraId = cameraId, boundPhysicalId = activePhysicalCameraId.takeIf { pinnedPhysicalRoute },
            captureId = captureId, gps = captureGps,
            dngBackend = captureDngBackend, dngOverrides = captureDngOverrides,
            dngCompression = captureDngCompression
        )
        val job = OwnedCaptureJob(releasedOwnership) {
            HdrBracketSaveJob(context, pending, input, saveJobHost(::releaseFrames, ::reportSaveState)).run()
        }
        try { writer.execute(job) } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun()
            reportSaveState("QUEUE FULL")
        }
    }

    /** Mean static black level (sub-pixel gain flattening of block-CFA copies); -1 when unknown. */
    private fun staticBlackLevel(c: CameraCharacteristics): Float =
        c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p ->
            IntArray(4).also { p.copyTo(it, 0) }.average().toFloat() } ?: -1f

    private fun saveRawFrame(image: Image, result: TotalCaptureResult, captureLabel: String?) {
        val photo = photoStream
        if (photo != null || (vivoGateHeld && rawStillOnlySession)) {
            val pixels = characteristics?.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
            // Full-size LK-R burst of RAW10 Quad stills (OPPO X9U H lenses): keep the Quad samples (no remosaic
            // here); the merge fits them and makes its own Bayer view.
            // Quad Bayer DNG setting: single stills keep it too (4x4-CFA DNG + Quad demosaic for the JPEG).
            val keepQuad = (fullSizeBurst != null || QuadCrop.saveQuad) && photo?.block == 2 &&
                image.format == android.graphics.ImageFormat.RAW10
            val view = try {
                FullSizeRaw.copy(image, pixels?.width ?: 0, pixels?.height ?: 0,
                    if (keepQuad) 1 else photo?.block ?: 1, photo?.colourOrder
                        ?: characteristics?.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0,
                    sensorBlock = photo?.block ?: 1,
                    black = characteristics?.let(::staticBlackLevel) ?: -1f,
                    white = characteristics?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toFloat() ?: 1023f,
                    wantRgb = fullSizeBurst == null && nativeQuadProbePhoto == null && wantsNetworkRgb(),
                    noiseScale = if (fullSizeBurst == null) HgfNoise.level.scale else 1f,
                    packedHalf = photo?.packedHalf == true, cornerHalf = photo?.cornerHalf == true, rows = photo?.rows ?: 0)
                    .let { if (keepQuad) it.copy(quadBayer = true) else it }
            } catch (failure: Throwable) {
                Log.e(LOG_TAG, "Full-size RAW copy failed", failure)
                RawImageOwnership.release(image)
                cameraHandler.post { onState("FULL-SIZE RAW COPY FAILED") }
                return
            }
            // Read the size before release: a closed Image throws on getWidth (vivo 200 MP crash).
            val sourceSize = "${image.width}x${image.height}"
            RawImageOwnership.release(image)
            Log.i(LOG_TAG, "Full-size RAW $sourceSize block=${photo?.block ?: 1} -> ${view.width}x${view.height}")
            // Profile-load probe: judge this still, free it unsaved, let the normal capture
            // completion (callback/endFullSizePhoto) run as for any full-size still.
            if (nativeQuadProbePhoto != null) {
                nativeQuadProbePhoto = null
                val callback = nativeQuadProbeCallback
                nativeQuadProbeCallback = null
                val verdict = try {
                    NativeQuadProbe.isNativeQuad(view)
                } catch (failure: Throwable) {
                    Log.w(LOG_TAG, "Native Quad probe analysis failed", failure)
                    null
                }
                Log.i(LOG_TAG, "Native Quad probe (current_mode row 1, no remosaic): verdict=$verdict")
                FullSizeRaw.free(view)
                callback?.invoke(verdict)
                return
            }
            // S26 Ultra: a sensor left in its binned mode fills only the top quarter of the buffer.
            val repaired = if (photo?.preview != null || photo?.binnedGuard == true)
                runCatching { FullSizeBinnedGuard.check(view) }.getOrNull() else null
            if (repaired != null) {
                Log.w(LOG_TAG, "Full-size RAW holds a binned ${repaired.width}x${repaired.height} frame on lens $selectedCameraId")
                // The lens itself is fine then: say what helps and stay on it.
                val blocked = DeviceLensProfiles.blockedUntilRestart(photo)
                if (blocked) onFullSizeBlocked?.invoke()
                if (photo?.liveKeys == true) cameraHandler.post {
                    if (photoBusy) livePhotoBinned = true
                    else if (refuseLivePhoto("sensor stayed binned")) {
                        ladder.reset()
                        restartCameraForConfigurationChange()
                    }
                }
                val burst = fullSizeBurst
                if (burst != null) {
                    FullSizeRaw.free(view)
                    abortFullSizeBurst(burst, "SENSOR STAYED BINNED")
                    if (!blocked && livePhoto() == null) leaveExperimentalLens("sensor stayed binned")
                    return
                }
                cameraHandler.post {
                    onState("SENSOR STAYED BINNED • SAVED ${repaired.width}×${repaired.height}")
                    if (!blocked && livePhoto() == null) leaveExperimentalLens("sensor stayed binned")
                }
                saveRawFrame(image, result, captureLabel, CloseOnceOwner(listOf(view), FullSizeRaw::free), raw = repaired)
                return
            }
            if (experimentalLenses.isOpen(selectedCameraId, activeSettingsKey()) && FullSizeBinnedGuard.check(view) == null) experimentalLensWorks()
            fullSizeBurst?.let { burst ->
                collectFullSizeBurstFrame(burst, view, result)
                return
            }
            // Photo binning is Bayer-only; a quad still keeps its full size.
            val binned = if (view.quadBayer) null else photoBinner()?.invoke(view)
            if (binned != null) {
                FullSizeRaw.free(view)
                saveRawFrame(image, result, captureLabel, CloseOnceOwner(listOf(binned), PhotoBinning::free), raw = binned)
            } else {
                saveRawFrame(image, result, captureLabel, CloseOnceOwner(listOf(view), FullSizeRaw::free), raw = view)
            }
            return
        }
        if (xiaomiRaw50Session || rawStillOnlySession) {
            val repaired = runCatching { FullSizeBinnedGuard.check(RawImageView.of(image)) }.getOrNull()
            if (repaired != null) {
                Log.w(LOG_TAG, "Full-size RAW ${image.width}x${image.height} holds a binned " +
                    "${repaired.width}x${repaired.height} frame (sensor stayed in a binned mode on lens " +
                    "$selectedCameraId); saving it at that size")
                cameraHandler.post {
                    onState("SENSOR STAYED BINNED • SAVED ${repaired.width}×${repaired.height}")
                    if (livePhoto() == null) leaveExperimentalLens("sensor stayed binned")
                }
                saveRawFrame(image, result, captureLabel, CloseOnceOwner(listOf(image), RawImageOwnership::release),
                    raw = repaired)
                return
            }
            // Quad Res (32777 + IdealRAW keys): packed RAW10 bytes inside the RAW16 buffer (OnePlus 13
            // ultrawide 2026-12-09: sheared bands, bottom 3/8 black). Unpack to a tight RAW16 copy before
            // anything samples levels or develops it.
            val packed = runCatching { PackedInRaw16Guard.detect(RawImageView.of(image)) }.getOrNull()
            if (packed != null) {
                val view = try {
                    PackedInRaw16Guard.unpack(RawImageView.of(image), packed)
                } catch (failure: Throwable) {
                    Log.e(LOG_TAG, "Packed-in-RAW16 unpack failed", failure)
                    RawImageOwnership.release(image)
                    cameraHandler.post { onState("50 MP RAW UNPACK FAILED") }
                    return
                }
                Log.w(LOG_TAG, "Full-size RAW16 ${view.width}x${view.height} holds packed ${packed.format} " +
                    "(${packed.rowStride}-byte rows) on lens $selectedCameraId; unpacked")
                RawImageOwnership.release(image)
                saveRawFrame(image, result, captureLabel, CloseOnceOwner(listOf(view), PackedInRaw16Guard::free), raw = view)
                return
            }
        }
        val binned = photoBinner(singlePhoto = true)?.let { binner ->
            try { binner(RawImageView.of(image)) } catch (failure: Throwable) {
                Log.w(LOG_TAG, "photo binning failed; saving full size", failure); null
            }
        }
        if (binned != null) {
            RawImageOwnership.release(image)
            saveRawFrame(image, result, captureLabel, CloseOnceOwner(listOf(binned), PhotoBinning::free), raw = binned)
            return
        }
        saveRawFrame(
            image, result, captureLabel,
            CloseOnceOwner(listOf(image), RawImageOwnership::release)
        )
    }

    private fun saveRawFrame(
        image: Image,
        result: TotalCaptureResult,
        captureLabel: String?,
        ownership: AutoCloseable = CloseOnceOwner(listOf(image), RawImageOwnership::release),
        // Burst grouping: shared stem + per-frame suffix + subfolder. All
        // default to legacy behavior (fresh millis stem, flat folder).
        captureTimeMillis: Long = System.currentTimeMillis(),
        fileNameSuffix: String? = null,
        subfolder: String? = null,
        /** CPU copy that stands in for the (released) [image]. */
        raw: RawImageView? = null
    ) {
        val photo = photoStream.takeIf { raw != null }
        val c = characteristics ?: run {
            ownership.close()
            finishCapture("CAPTURE ERROR")
            resumeRawZslIfIdle()
            return
        }
        val orientation = activeOutputOrientation
        if (raw == null) publishRawScopeIfDue(image, c, force = true, result = result)
        val captureDngOverrides = dngMetadataOverrides(selectedCameraId).let { photo?.levelsOf(it) ?: it }
        // Freeze the exact paired result before crossing to the writer thread. Future JPEG
        // development consumes this snapshot, never a later preview result or mutable HAL array.
        val frameMetadata = try {
            RawFrameMetadataFactory.capture(
                selectedCameraId ?: "unknown",
                raw ?: RawImageView.of(image),
                c,
                result,
                orientation,
                levelOverrides = captureDngOverrides,
                vendorFullResolution = fullSizeStills,
                boundPhysicalId = activePhysicalCameraId,
                cfaOverride = photo?.colourOrder,
                wbNeutralOverride = wbNeutralOverride,
                wbGainsOverride = wbGainsOverride,
                ownSession = photo?.separateSession == true
            )
        } catch (failure: Exception) {
            ownership.close()
            Log.e(LOG_TAG, "Could not snapshot RAW save metadata", failure)
            finishCapture("SAVE ERROR")
            resumeRawZslIfIdle()
            return
        }
        // A 200 MP develop does not fit in memory: keep the DNG.
        val outputFormat = if (raw != null && raw.width.toLong() * raw.height > 100_000_000L) CaptureFormat.DNG_ONLY
            else activeCaptureFormat
        val outputSettings = activeJpegOutputSettings
        val captureDenoiseSettings = activeDenoiseSettings
        val adaptiveExposureStrength = adaptivePreviewStrength(activeCaptureExposureMode, outputSettings)
        val exposureBiasEv = developBiasEv(activeCaptureExposureMode)
        val exposureMaxLiftEv = developMaxLiftEv(activeCaptureExposureMode)
        // W4: every user setting the job uses is frozen here, at shutter time,
        // like the result itself; the job runs later on a writer thread, after
        // the user may have changed format, lens, ETTR or the focus point.
        val captureDevelopedFormat = activeDevelopedFormat
        val captureJxlSettings = activeJxlOutputSettings
        val captureFocusView = developFocusView
        val captureDngBackend = dngWriterBackend()
        // Large DNGs (full-size lenses) the user left uncompressed get lossless JPEG (LargeDngCompression).
        val captureDngCompression = dngCompression().let { chosen ->
            val px = if (raw != null) raw.width.toLong() * raw.height else image.width.toLong() * image.height
            if (chosen == DngCompression.UNCOMPRESSED && outputFormat.includesDng &&
                LargeDngCompression.applies(context, px, false)) DngCompression.LOSSLESS_JPEG else chosen
        }
        val sharedAdaptiveExposure = activeAdaptiveExposure
        // Burst callers pass one timestamp for every output of the capture
        // so DNGs, JPEGs, and sidecars share the IMG_YYYYMMDD_HHMMSS_mmm
        // stem and sort together; legacy callers mint per-frame time.
        val captureGps = gpsLocation()
        beginPendingSave()
        pendingFrameSaveCount.incrementAndGet()
        if (outputFormat.includesJpeg) beginJpegProcessing()
        val saveGeneration = lifecycleGeneration
        fun reportSaveState(message: String) {
            cameraHandler.post { if (isCurrent(saveGeneration)) onState(message) }
        }
        // The RAW Image + frame slot can be returned once development has read
        // it (before the encode); the save itself stays pending until written.
        val rawReleased = java.util.concurrent.atomic.AtomicBoolean(false)
        val releaseRawFrame = {
            if (rawReleased.compareAndSet(false, true)) {
                try { ownership.close() } finally { releaseFrameSlot() }
            }
        }
        val releasedOwnership = AutoCloseable {
            try { releaseRawFrame() } finally {
                postSaveCompletion(0)
            }
        }
        val saveResult = pinnedSensorResult(result) ?: result
        val job = OwnedCaptureJob(releasedOwnership) {
            RawFrameSaveJob(
                context, image, saveResult,
                RawFrameSaveInput(
                    characteristics = c, orientation = orientation, frameMetadata = frameMetadata,
                    outputFormat = outputFormat, outputSettings = outputSettings,
                    denoise = captureDenoiseSettings,
                    adaptiveExposureStrength = adaptiveExposureStrength,
                    exposureBiasEv = exposureBiasEv,
                    exposureMaxLiftEv = exposureMaxLiftEv,
                    sharedAdaptiveExposure = sharedAdaptiveExposure,
                    developedFormat = captureDevelopedFormat, jxl = captureJxlSettings,
                    focusView = captureFocusView,
                    dngOverrides = captureDngOverrides, dngBackend = captureDngBackend,
                    dngCompression = captureDngCompression, gps = captureGps,
                    captureTimeMillis = captureTimeMillis, fileNameSuffix = fileNameSuffix,
                    subfolder = subfolder, captureLabel = captureLabel
                ),
                saveJobHost(releaseRawFrame, ::reportSaveState),
                raw
            ).run()
        }
        // Plain DNG-only saves (no JPEG develop) run on the
        // parallel DNG worker so a burst drains concurrently and the next burst
        // waits out the refill, not the whole queue. JPEG/JXL development
        // stays serialized on [writer].
        val fastDngOnly = outputFormat.includesDng && !outputFormat.includesJpeg
        try {
            (if (fastDngOnly) dngWriter else writer).execute(job)
        } catch (_: RejectedExecutionException) {
            job.cancelBeforeRun()
            if (outputFormat.includesJpeg) endJpegProcessing()
            reportSaveState("QUEUE FULL")
            finishCapture()
            resumeRawZslIfIdle()
        }
    }

    private fun beginPendingSave() {
        ProcessingWork.begin(context)
        pendingSaveCount.incrementAndGet()
    }

    private fun endPendingSave() {
        if (pendingSaveCount.decrementAndGet() == 0) runDueHgfCheck()
        ProcessingWork.end(context)
    }

    private fun beginJpegProcessing() {
        synchronized(jpegServiceLock) {
            if (pendingJpegCount.incrementAndGet() != 1) return
            // A foreground service keeps this process out of Android's background scheduling
            // group if the user leaves the Activity while the serialized render is still active.
            try {
                ProcessingWork.begin(context)
            } catch (failure: RuntimeException) {
                // Never leak the acquired RAW Image if a vendor rejects foreground-service
                // startup. Development can still finish, albeit at normal background priority.
                Log.e(LOG_TAG, "Could not elevate JPEG processing to foreground", failure)
            }
        }
    }

    private fun endJpegProcessing() {
        synchronized(jpegServiceLock) {
            check(pendingJpegCount.get() > 0) { "Unbalanced JPEG processing lifetime" }
            if (pendingJpegCount.decrementAndGet() == 0) {
                try {
                    ProcessingWork.end(context)
                } catch (failure: RuntimeException) {
                    Log.e(LOG_TAG, "Could not stop JPEG processing service", failure)
                }
            }
        }
    }

    /** Controller side of [RawFrameSaveJob]; [report] is the save's generation-gated status poster. */
    private fun saveJobHost(releaseRaw: () -> Unit = {}, report: (String) -> Unit) =
        object : RawFrameSaveJob.Host {
        override fun releaseRawFrame() = releaseRaw()
        override fun developer(): RawDevelopmentCoordinator =
            rawDeveloper ?: RawDevelopmentCoordinator(context).also { rawDeveloper = it }
        override fun pendingSaves(): Int = pendingSaveCount.get()
        override fun reportSaveState(message: String) = report(message)
        override fun publishDevelopedScope(bitmap: Bitmap) =
            this@RawCameraController.publishDevelopedScope(bitmap)
        override fun publishDevelopedJxlScope(developed: DevelopedJxl) =
            this@RawCameraController.publishDevelopedJxlScope(developed)
        override fun endJpegProcessing() = this@RawCameraController.endJpegProcessing()
    }

    /**
     * Unwedges a timed-out capture. [finishCapture] only forgets the capture
     * locally: a request wedged at the front of the HAL queue still blocks
     * every later capture and the repeating request behind it, and the
     * streaming flags still say preview is running, so resume alone submits
     * nothing (field log 2026-12-13: preview stayed dead after the watchdog).
     * abortCaptures discards the stuck sequence and clears the repeating
     * request with it, so clear the flags and submit a fresh one.
     */
    private fun abortStuckCaptureAndResumePreview() {
        session?.let { stuck ->
            try {
                stuck.abortCaptures()
            } catch (failure: Exception) {
                Log.w(LOG_TAG, "Abort of stuck capture failed: ${failure.message}")
            }
        }
        rawViewfinderStreaming = false
        rawZslStreaming = false
        rawHistogramStreaming = false
        ettrStreaming = false
        programStreaming = false
        if (running && session != null && !captureInProgress.get()) resumeRawZslIfIdle()
    }

    private fun scheduleCaptureTimeout(captureId: Int, exposureDurationMs: Long = 0L) {
        val timeout = Runnable {
            if (captureId == captureSequence.get() && captureInProgress.get()) {
                Log.w(LOG_TAG, "Capture watchdog expired id=$captureId remaining=${activeFramesRemaining.get()} " +
                    "pipelined=$activeBurstPipelined topup=$topupActive")
                if (activeBurstPipelined) refusePipelinedBursts("capture timeout")
                if (topupActive) {
                    Log.w(LOG_TAG, "Top-up capture timed out; saving partial burst")
                    finishTopupBurst()
                    abortStuckCaptureAndResumePreview()
                    noteChainDeadAndMaybeRecover()
                    return@Runnable
                }
                finishCapture("CAPTURE TIMEOUT")
                abortStuckCaptureAndResumePreview()
                noteChainDeadAndMaybeRecover()
            }
        }
        captureTimeout = timeout
        cameraHandler.postDelayed(timeout, CAPTURE_TIMEOUT_MS + exposureDurationMs)
    }

    private fun cancelCaptureTimeout() {
        captureTimeout?.let(cameraHandler::removeCallbacks)
        captureTimeout = null
    }

    private fun schedulePairTimeout(timestamp: Long, reportCaptureFailure: Boolean) {
        val generation = lifecycleGeneration
        pairing.scheduleTimeout(
            timestamp, forward = reportCaptureFailure || photoStream != null, shot = captureSequence.get(),
            isCurrent = { isCurrent(generation) },
            forwardTimeoutMs = if (photoStream != null) FULL_SIZE_PAIR_TIMEOUT_MS else PAIR_TIMEOUT_MS, zslTimeoutMs = ZSL_PAIR_TIMEOUT_MS
        )
    }

    /** A pairing window ran out (see [FramePairing.scheduleTimeout]). */
    private fun onPairExpired(
        timestamp: Long,
        image: Image?,
        result: TotalCaptureResult?,
        zslPending: PendingZslResult?,
        reportCaptureFailure: Boolean,
        shot: Int
    ) {
        // Grace admission (see admitStaleZslFrame): only for ZSL expiries
        // carrying a live image. Forward-capture expiries keep exact
        // pairing and close below, untouched.
        val admitted = if (!reportCaptureFailure && image != null) {
            admitStaleZslFrame(timestamp, image, zslPending?.result)
        } else false
        if (!admitted) image?.let(RawImageOwnership::release)
        if (reportCaptureFailure && shot == captureSequence.get() && captureInProgress.get() && (image != null || result != null)) {
            if (activeBurstPipelined) refusePipelinedBursts("pair timeout")
            // A top-up chain loses one frame here; save the partial burst
            // instead of dropping the holdout plus everything arrived.
            if (topupActive) finishTopupBurst()
            else if (retakeLostStill("no image for its result")) return
            else finishCapture("CAPTURE TIMEOUT")
            abortStuckCaptureAndResumePreview()
        }
    }

    /** Frames asked for by the last [captureFrames]. */
    private var activeStillFrames = 0
    /** Extra tries this press already had. */
    private var stillRetakes = 0

    /**
     * The camera lost the image of a plain single photo: take it again, twice at most, instead of saving nothing.
     * No abortCaptures here: its flush also drops the new photo (Galaxy S22 Ultra, 2026-12-24).
     */
    private fun retakeLostStill(reason: String): Boolean {
        if (stillRetakes >= 2 || activeStillFrames != 1 || chainPairedAny || !captureInProgress.get() || photoStream != null ||
            topupActive || activeDualRaw || activeDcgDualRaw || activeHdrBracket || activePhotoMerge || streamCapture != null ||
            burstCrawTarget != null || flashStillMode != FlashStillMode.OFF) return false
        if (session == null || !running || camera == null) return false
        stillRetakes++
        Log.w(LOG_TAG, "Photo id=${captureSequence.get()} lost its image ($reason); taking it again")
        cancelCaptureTimeout()
        captureFrames(1, captureAlreadyStarted = true)
        return true
    }

    /** Camera-side half of [FramePairing]. */
    private inner class PairingHost : FramePairing.Host {
        override val running: Boolean get() = this@RawCameraController.running
        override fun onForwardPair(timestamp: Long, image: Image, result: TotalCaptureResult) =
            this@RawCameraController.onForwardPair(timestamp, image, result)
        override fun onZslPair(timestamp: Long, image: Image, pending: PendingZslResult) =
            this@RawCameraController.onZslPair(timestamp, image, pending)
        override fun onPairExpired(
            timestamp: Long, image: Image?, result: TotalCaptureResult?,
            zslPending: PendingZslResult?, forward: Boolean, shot: Int
        ) = this@RawCameraController.onPairExpired(timestamp, image, result, zslPending, forward, shot)
        override fun evictOldestRingFrame(): Boolean {
            if (rawZslBuffer?.evictOldest() != true) return false
            rawZslReportedSize = rawZslBuffer?.size ?: 0
            publishRawZslStatus()
            return true
        }
    }

    /** Back to the default (non-bracket) capture: ±2 EV around 0. */
    private fun resetHdrBracketState() {
        activeHdrBracket = false
        activeHdrStops = 2
        activeHdrFrameEvs = intArrayOf(-2, 0, 2)
        activeHdrFrameEvF = null
    }

    private fun finishCapture(message: String? = null) {
        // Before the photo's state is cleared: does this ending speak against an experimental lens?
        val lensFailed = photoBusy && running && livePhoto() == null && nativeQuadProbeCallback == null &&
            fullSizeBurst?.views.isNullOrEmpty() && ExperimentalLenses.failed(message)
        // A probe still that never delivered (error/timeout/teardown) resolves inconclusive
        // here; a delivered probe already cleared the callback in saveRawFrame.
        nativeQuadProbeCallback?.let { callback ->
            nativeQuadProbeCallback = null
            nativeQuadProbePhoto = null
            callback(null)
        }
        val restoreDcgPreview = activeDcgDualRaw
        activeDcgDualRaw = false
        flashPrecaptureTick?.let(cameraHandler::removeCallbacks)
        flashPrecaptureTick = null
        flashPrecapture = null
        flashRepeatingAeModeOverride = null
        streamCapture = null
        cancelCaptureTimeout()
        // End of any serialized still chain (normal, timeout, or error): no
        // further chained submits may run after this point.
        stillChain.clear()
        burstWindow = null
        burstRequests = emptyList()
        forwardShortFrames = 0
        tapAgainShot = -1
        nextPress = null
        // Never leak top-up holdout frames: normal completion clears the state
        // inside finishTopupBurst first, so this is a no-op there and a release
        // everywhere else (errors, teardown).
        abortTopupFrames()
        activePhotoMerge = false
        pendingPhotoMergeFrames.forEach { RawImageOwnership.release(it.image) }
        pendingPhotoMergeFrames.clear()
        takeBurstCrawDone()?.invoke(null)
        activeDualRaw = false
        pendingDualRawFrames.forEach { RawImageOwnership.release(it.image) }
        pendingDualRawFrames.clear()
        if (activeHdrBracket) {
            resetHdrBracketState()
            activeFramesRemaining.set(0)
            captureSequence.incrementAndGet()
            pendingHdrFrames.forEach { RawImageOwnership.release(it.image) }
            pendingHdrFrames.clear()
        }
        activeFramesRemaining.set(0)
        cameraCaptureSequenceActive = false
        captureSequence.incrementAndGet()
        closeAllPendingPairs()
        lostForwardFrames.clear()
        lostRawBufferFrames.clear()
        activeBurstPipelined = false
        captureInProgress.getAndSet(false)
        LkrMerge.endShot(mergePauseToken.getAndSet(0L))
        val restoreLongPreview = shortPreviewDuringStill
        shortPreviewDuringStill = false
        if ((restoreDcgPreview || restoreLongPreview) && running && session != null) updateRepeatingRequest()
        endFullSizePhoto()
        resumeRawZslIfIdle()
        refreshCaptureAvailability()
        if (message != null) onState(message)
        if (lensFailed) leaveExperimentalLens(message.orEmpty())
    }

    /** Camera-thread only. Pending count includes the running development task. */
    private fun hasProcessingCapacity(
        requiredSaveSlots: Int = 1,
        outputFormat: CaptureFormat = captureFormat
    ): Boolean {
        val limit = if (outputFormat.includesJpeg) {
            MAX_IN_FLIGHT_JPEG_SAVES
        } else {
            MAX_IN_FLIGHT_DNG_SAVES
        }
        return CaptureQueueCapacity.accepts(pendingFrameSaveCount.get(), requiredSaveSlots,
            limit, rawReaderMaxImages, SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS)
    }

    private fun refreshCaptureAvailability() {
        // ZSL-aware shutter: an N-frame burst (up to MAX_ZSL_FRAMES) needs N slots, so the 1-slot
        // default would leave the shutter enabled through the whole save drain
        // and invite futile presses (QUEUE FULL). Gate on the full burst —
        // except merges, which save one artifact (one slot, like admission).
        val hasCapacity = if (zslUsable() && !xiaomiFullResRawActive && !needsFreshStillForHold) {
            hasProcessingCapacity(
                ZslPolicy.availabilitySlotCountFor(
                    hdrPlusSettings,
                    fittingFrameCount(), captureFormat, mfsrSettings
                ),
                captureFormat
            )
        } else {
            hasProcessingCapacity()
        }
        val merging = !fullSizeStills && (hdrPlusSettings.enabled || mfsrSettings.enabled) &&
            !hasMergeCapacity(captureFormat)
        val crawFull = burstSaveMode == BurstSaveMode.CRAW_ONLY && !crawQueueHasRoom(zslSelectedFrameCount(captureFormat))
        onCaptureEnabled(
            running && !destroyed && session != null && !rawPreviewUnavailable &&
                !captureInProgress.get() && hasCapacity && !merging && !crawFull
        )
    }

    private fun resumeRawZslIfIdle() {
        if (!running || session == null || captureInProgress.get()) return
        if (SessionStreamSelection.needsZslReaderUpgrade(needsBurstReaderBudget(), rawReaderHasZslBudget,
                false, pendingSaveCount.get())) {
            updateRepeatingRequest()
            return
        }
        // Refill while prior images save only when the complete ring and preview
        // headroom still fit. JPEG admission remains bounded independently at six.
        val wantZsl = rawZslRequested && !rawZslDisabledForSession && !zslHealth.streamBroken &&
            rawZslCapacity > 0 &&
            zslRestartFitsReader() && zslHealth.cooldownExpired()
        // ZSL owns the RAW stream once saves have drained: preempt any
        // histogram/ETTR/PROGRAM metering stream started while saves were
        // pending. Without this, the first post-burst resume starts metering
        // (allowRawZsl=false) and every later call early-returns on
        // rawHistogramStreaming/ettrStreaming, wedging ZSL off until the next
        // session (first burst works, every later shutter is a single).
        if (wantZsl) {
            if (rawZslStreaming) return
            Log.i(
                LOG_TAG,
                "Resuming RAW ZSL ring (preempt metering " +
                    "hist=$rawHistogramStreaming ettr=$ettrStreaming prog=$programStreaming)"
            )
            // Preserve surviving pre-roll (partial takes, forward singles):
            // the stream refills around it instead of from zero. Empty ring
            // takes the normal clearing path with its watchdog window.
            updateRepeatingRequest(
                allowRawZsl = true,
                preserveRawZslBuffer = (rawZslBuffer?.size ?: 0) > 0
            )
            return
        }
        if (rawZslStreaming) return
        if (rawViewfinderStreaming) {
            // A shot keeps the RAW viewfinder running but pauses the meters. They read the same frames, so
            // switching them on again needs no new camera request (after RawLUX R2.0).
            val plan = rawStreamPlan(allowRawZsl = false)
            if (plan.viewfinder) {
                rawHistogramStreaming = plan.histogram
                ettrStreaming = plan.ettr
                programStreaming = plan.program
            }
            return
        }
        if (rawHistogramStreaming || ettrStreaming || programStreaming) return
        // If the ring cannot fit, the viewfinder remains a sample-and-release stream.
        val wantHistogram = (scopes.histogramEnabled || rawExposureAssist.settings.enabled || scopes.peakingActive()) &&
            !rawHistogramDisabledForSession
        val wantEttr = ettr.settings.enabled && ettrModeAvailable()
        val wantProgram = programCustomActive()
        if (!wantHistogram && !wantEttr && !wantProgram && rawViewfinder == null && bguViewfinder == null) return
        updateRepeatingRequest(allowRawZsl = zslRestartFitsReader())
    }

    /**
     * Ring depth for a RAW size: the full configured selection (up to
     * [MAX_ZSL_FRAMES]) for any non-empty size, never a memory-derived
     * subset — shrinking it would silently drop requested ZSL coverage.
     * The ImageReader is sized with pairing headroom on top of the ring
     * (see [ZSL_PAIR_WINDOW_SLOTS]); [SessionStreamSelection.clampZslCapacityForReader] applies
     * the reader limit.
     */
    private fun calculateRawZslCapacity(rawSize: Size): Int =
        if (rawSize.width.toLong() * rawSize.height.toLong() > 0L)
            zslRingFrames() else 0

    /** Burst depth plus the frames newer than the latency-compensated moment. */
    private fun zslRingFrames(): Int {
        val burst = maxOf(rawZslFrameCount, zslSelectedFrameCount(captureFormat))
        if (!rawZslRequested || zslReactionLatencyMs <= 0) return burst
        val vendorFps = selectedCameraId?.let { runCatching { vendorKeys(it).rawPreviewFps }.getOrDefault(0) } ?: 0
        val extra = ZslPolicy.latencyExtraFrames(zslReactionLatencyMs, maxOf(RAW_ZSL_TARGET_FPS, vendorFps))
        return maxOf(burst, minOf(burst + extra, MAX_ZSL_FRAMES))
    }

    /**
     * Drive the repeating RAW ring at 30 fps when the HAL exposes such an AE range.
     * Camera2 only accepts ranges advertised by the device, so prefer a fixed fast range and then
     * the narrowest range containing 30. Do not cap this using getOutputMinFrameDuration(): some
     * vendor HALs report a conservative RAW duration while accepting and delivering their
     * advertised 30-FPS RAW repeating configuration. SENSOR_TIMESTAMP remains the source of
     * truth for the cadence actually received.
     */
    private fun chooseRawZslFpsRange(
        characteristics: CameraCharacteristics,
        rawSize: Size
    ): Range<Int>? {
        val ranges = characteristics.get(
            CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES
        ).orEmpty()
        // Camera2 only accepts advertised ranges, so map the fixed-rate match back
        // to the exact published Range object.
        val target = if(lapisSessionSpec!=null && selectedCameraId=="0") lapisSessionSpec!!.fps
            else selectedCameraId?.let { runCatching { vendorKeys(it).rawPreviewFps }.getOrDefault(0) } ?: 0
        val rootVideo=lapisSessionSpec?.takeIf { it.video && selectedCameraId=="0" }
        val selected = if(rootVideo!=null) Range(target,target) else if (target != 0) VendorKeyProfile(rawPreviewFps = target)
            .rawPreviewRange(ranges.map { it.lower..it.upper })?.let { Range(it.first, it.last) }
        else ZslPolicy.selectRawZslFpsRange(
            ranges.map { it.lower..it.upper }, RAW_ZSL_TARGET_FPS
        )?.let { match ->
            ranges.firstOrNull { it.lower == match.first && it.upper == match.last }
        }

        measuredRawFpsDiagnostic = ""
        rawFpsDiagnostic = if (target != 0 && selected == null)
            "$target FPS NOT APPLIED — this camera does not advertise a matching range; using camera defaults"
        else "RAW preview requested ${target.takeIf { it != 0 } ?: RAW_ZSL_TARGET_FPS} FPS • range ${selected ?: "camera default"}"
        Log.i(LOG_TAG, "RAW_FPS_SELECTION route=$selectedCameraId $rawFpsDiagnostic advertised=${ranges.contentToString()}")
        Log.i(
            LOG_TAG,
            "RAW ZSL FPS target=${target.takeIf { it != 0 } ?: RAW_ZSL_TARGET_FPS} " +
                "range=$selected raw=${rawSize.width}x${rawSize.height}"
        )
        return selected
    }

    private fun scheduleRawZslWatchdog(generation: Int, requestEpoch: Long) {
        cancelRawZslWatchdog()
        val timeoutMs = ZslStreamHealth.watchdogTimeoutMs(lastExposureNanos, maxOf(rawZslFrameCount, rawZslCapacity))
        rawZslWatchdog = Runnable {
            rawZslWatchdog = null
            if (!isCurrent(generation) || requestEpoch != rawZslRequestEpoch ||
                !rawZslStreaming || zslHealth.filled
            ) return@Runnable
            when (val verdict = zslHealth.onWatchdogWindowExpired()) {
                ZslStreamHealth.WatchdogVerdict.LatchAndCooldown -> {
                    Log.w(LOG_TAG, "ZSL repeating stream never productive; burst-mode on")
                    cooldownRawZslForRetry("No paired RAW frame arrived within ${timeoutMs}ms")
                }
                is ZslStreamHealth.WatchdogVerdict.Extend -> {
                    Log.w(
                        LOG_TAG,
                        "ZSL refill slow (${verdict.pairsInWindow} pairs in ${timeoutMs}ms); " +
                            "extending window ${verdict.window}/${ZslStreamHealth.SLOW_WINDOW_EXTENSIONS}"
                    )
                    scheduleRawZslWatchdog(generation, requestEpoch)
                }
                // Repeatedly slow: transient cooldown (retryable, per-shot restart
                // re-attempts), never the session-death latch.
                ZslStreamHealth.WatchdogVerdict.Cooldown -> cooldownRawZslForRetry(
                    "ZSL refill too slow (${timeoutMs}ms x ${ZslStreamHealth.SLOW_WINDOW_EXTENSIONS + 1} windows)"
                )
            }
        }.also { cameraHandler.postDelayed(it, timeoutMs) }
    }

    private fun cancelRawZslWatchdog() {
        rawZslWatchdog?.let(cameraHandler::removeCallbacks)
        rawZslWatchdog = null
    }

    /** True while the ZSL ring must not be attempted: latched session fallback,
     * burst-mode degradation, or a transient cooldown that has not expired yet. */
    private fun isRawZslBlocked(): Boolean = zslHealth.isBlocked(rawZslDisabledForSession)

    /**
     * Parks the ZSL ring for [cooldownMs] after a transient outage (overflow
     * storm, watchdog miss, isolated repeating failure) instead of killing the
     * session like [disableRawZslForSession]. The repeating request is rebuilt
     * without the RAW target, the buffer is dropped, and the next press past
     * the deadline re-attempts ZSL from scratch. Second consecutive fruitless
     * park (zero pairs since) escalates to a session rebuild instead — request
     * rebuilds provably cannot fix that HAL state.
     */
    private fun cooldownRawZslForRetry(
        reason: String,
        cooldownMs: Long = ZSL_RETRY_COOLDOWN_MS
    ) {
        if (!rawZslRequested) return
        if (zslHealth.onTransientOutage(cooldownMs, captureInProgress.get()) ==
            ZslStreamHealth.OutageAction.REBUILD_SESSION
        ) {
            Log.w(LOG_TAG, "ZSL cooldown fruitless twice in a row; rebuilding camera session")
            onState("RECOVERING CAMERA")
            restartCameraForConfigurationChange()
            return
        }
        Log.w(LOG_TAG, "ZSL transient outage ($reason); retrying in ${cooldownMs}ms, no session fallback")
        rawZslStreaming = false
        clearRawZslBuffer()
        updateRepeatingRequest(allowRawZsl = false)
        publishRawZslStatus(RawZslState.WARMING_UP, "Recovering: $reason — retrying ZSL")
        onState("ZSL RETRY")
    }

    fun setZslReactionLatencyMs(latencyMs: Int) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setZslReactionLatencyMs(latencyMs) }
            return
        }
        val selected = latencyMs.coerceIn(0, ZslPolicy.MAX_REACTION_LATENCY_MS)
        if (selected == zslReactionLatencyMs) return
        val before = zslRingFrames()
        zslReactionLatencyMs = selected
        // The ring and its reader are sized at session open.
        if (zslRingFrames() != before) restartCameraForConfigurationChange()
    }

    fun setZslHybridTopup(enabled: Boolean) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setZslHybridTopup(enabled) }
            return
        }
        zslHybridTopupEnabled = enabled
    }

    /** "Save burst as" selector value; read on the writer thread by the merge jobs. */
    internal fun setBurstSaveMode(mode: BurstSaveMode) {
        burstSaveMode = mode
        cameraHandler.post { if (mode.archives && running) burstMotion.start() else burstMotion.stop() }
    }

    /** What a CRAW of [frames] needs besides the frames; taken at the shot, before a queue wait ages it. */
    private class BurstExtras(val motion: BurstMotionLog.Snapshot?, val hotPixelKey: String?, val press: PressDevelop? = null)

    private fun burstExtras(frames: List<BufferedRawFrame>, mode: CaptureExposureMode = activeCaptureExposureMode): BurstExtras {
        if (frames.isEmpty()) return BurstExtras(null, null)
        val from = frames.minOf { it.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: it.timestampNanos }
        val to = frames.maxOf { frame ->
            (frame.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: frame.timestampNanos) +
                (frame.result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) +
                (frame.result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L)
        }
        val key = runCatching { frames.first().image.let { hotPixelKey(it.format, it.width, it.height) } }.getOrNull()
        return BurstExtras(if (rawZslRealtimeTimestamps) burstMotion.snapshot(from, to) else null, key,
            PressDevelop(mode, DeviceLensProfiles.programMeterStrength(), developBiasEv(mode), developMaxLiftEv(mode), developFocusView,
                if (mode == CaptureExposureMode.NIGHT) nightSceneLux().toFloat() else Float.NaN))
    }

    /**
     * Push the WYSIWYG render state to the VF. Both tonemaps share one RAW stream, so a
     * mode switch is a uniform flip on the next sampled frame — no session rebuild, no
     * buffer drop, no flicker. Must be called on the camera thread.
     */
    /** Night develops with its own night-look depth (Settings > Night mode). */
    private fun modeOutputSettings(settings: JpegOutputSettings): JpegOutputSettings =
        if (captureExposureMode == CaptureExposureMode.NIGHT && photoControlsBeforeVideo == null) {
            // Night Sight tone mapping: darkness comes from the tone mapping, not the meter.
            val toneMap = settings.nightModeToneMapping
            settings.copy(
                sceneMeterNightLook = if (toneMap) 0f else settings.nightModeNightLook,
                nightToneMapping = toneMap,
                nightToneMapLux = if (toneMap) nightSceneLux().toFloat() else Float.NaN
            )
        } else settings.copy(nightToneMapping = false)

    /** Scene illuminance of the metered night exposure (lux; NaN unknown), for [NightSightToneMap]. */
    private fun nightSceneLux(): Double {
        val total = program.stillTotal
        if (total <= 0.0) return Double.NaN
        val f = characteristics?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.firstOrNull()?.toDouble() ?: 1.8
        return NightExposure.sceneLux(total / 1e9, f)
    }

    private fun photoPreviewOutput(settings: JpegOutputSettings): JpegOutputSettings = modeOutputSettings(when {
        settings.photoLut == null -> settings
        photoControlsBeforeVideo != null -> settings.copy(photoLut = null)
        captureFormat.includesJpeg && developedFormat == DevelopedFormat.JXL ->
            settings.copy(displayP3 = jxlOutputSettings.displayP3)
        else -> settings
    })

    /** Encoded Video mode: the viewfinder shows the take's grade instead of the photo look. */
    private var videoVfLook: VideoVfLook? = null

    internal fun setVideoLook(look: VideoVfLook?) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setVideoLook(look) }
            return
        }
        // Called on every format refresh: in photo modes a push would drop a look being previewed.
        if (look == null && videoVfLook == null) return
        videoVfLook = look
        pushVfRenderState()
    }

    private fun pushVfRenderState() {
        refreshWbOverride()
        shownLook = null // The stored look is shown again.
        val preview = photoPreviewOutput(jpegOutputSettings)
        val jpeg = !vfPreviewMode.resolve(captureFormat)
        // The video grade does not depend on the photo format; only a pinned RAW view hides it.
        val developed = if (videoVfLook != null) vfPreviewMode != VfPreviewMode.RAW else jpeg
        val strength = adaptivePreviewStrength(captureExposureMode, jpegOutputSettings)
        val bias = developBiasEv(captureExposureMode)
        rawViewfinder?.setRenderJpeg(developed)
        rawViewfinder?.setVideoLook(videoVfLook)
        rawViewfinder?.setAgx(preview)
        rawViewfinder?.setPreviewExposureStrength(strength, bias, developMaxLiftEv(captureExposureMode))
        bguViewfinder?.setRenderJpeg(jpeg)
        bguViewfinder?.setAgx(preview)
        bguViewfinder?.setPreviewExposureStrength(strength, bias, developMaxLiftEv(captureExposureMode))
    }

    /** WYSIWYG VF mode + selectable resolution. Mode switches never rebuild the stream. */
    fun setVfPreviewMode(mode: VfPreviewMode) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setVfPreviewMode(mode) }
            return
        }
        if (vfPreviewMode == mode) return
        vfPreviewMode = mode
        pushVfRenderState()
    }

    fun setVfTargetLongEdge(longEdge: Int) {
        val validated = VfResolution.validated(longEdge)
        if (!isOnCameraThread()) {
            cameraHandler.post { setVfTargetLongEdge(validated) }
            return
        }
        if (validated != vfTargetLongEdge) {
            // Blur diagnosis: who/when the VF resolution moved (user button,
            // persisted pref at startup, or any future governor).
            Log.i(LOG_TAG, "VF target $vfTargetLongEdge -> ${validated}px")
        }
        vfTargetLongEdge = validated
        rawViewfinder?.setTargetLongEdge(validated)
        bguViewfinder?.setTargetLongEdge(validated)
    }

    /**
     * RAW VF engine override (overlay tap). A volatile flip on the viewfinder,
     * so no stream rebuild; the debug line refreshes immediately. Safe from any
     * thread.
     */
    fun setVfEngineMode(mode: VfEngineMode) {
        vfGlobalMode = mode
        notifyVfRoute()
        cameraHandler.post { publishRawVfDebug(force = true) }
    }

    /** Overlay-tap cycle AUTO -> GPU -> CPU -> BGU -> BGU_CPU; returns the new mode for persistence. */
    fun cycleVfEngineMode(): VfEngineMode {
        vfGlobalMode = vfGlobalMode.next()
        notifyVfRoute()
        cameraHandler.post { publishRawVfDebug(force = true) }
        return vfGlobalMode
    }

    fun vfEngineMode(): VfEngineMode = vfGlobalMode

    /**
     * Durable session fallback, reserved for a rejected stream combination that
     * can never succeed. Everything transient (overflow storms, watchdog misses,
     * isolated repeating failures) goes through [cooldownRawZslForRetry] so
     * every later press re-attempts ZSL per-shot.
     */
    private fun disableRawZslForSession(reason: String) {
        if (!rawZslRequested) return
        Log.w(LOG_TAG, "ZSL fallback: $reason")
        rawZslDisabledForSession = true
        rawZslFallbackDetail = reason
        rawZslStreaming = false
        clearRawZslBuffer()
        updateRepeatingRequest(allowRawZsl = false)
        publishRawZslStatus(RawZslState.FALLBACK, "$reason; using normal RAW capture")
        onState("ZSL FALLBACK")
    }

    /** A rejected scope-only RAW stream must not wedge the viewfinder. Hold the last
     * scope frame and keep the session alive. Re-enabled on camera reopen. */
    private fun disableRawHistogramForSession(reason: String) {
        rawHistogramDisabledForSession = true
        rawHistogramStreaming = false
        updateRepeatingRequest(preserveRawZslBuffer = true)
        Log.w(LOG_TAG, "RAW histogram stream unavailable: $reason")
        onState("HISTO RAW WAIT")
    }

    /**
     * The expanded RAW reader keeps every gralloc buffer it ever filled (maxImages 24 x 26 MB on a 13 MP
     * Redmi 9 = ~630 MB) although a merge holds only its own frames. When measured headroom is below the
     * merge working set, drop the idle ZSL pre-roll and hand the free buffers back (logcat 2026-12-08: MFSR
     * 700 MB vs 541 MB, HDR+ 771 MB vs 428 MB). The ring refills once the merge finishes. Merge thread.
     */
    private fun releaseIdleCameraBuffersIfShort() {
        val reader = rawReader ?: return
        val headroom = MergeMemoryBudget.mergeRunHeadroomBytes(context) ?: return
        val px = reader.width.toLong() * reader.height
        val need = MergeMemoryBudget.mergeWorkingSetBytes(px, rawZslCapacity.coerceAtLeast(2))
        if (headroom >= need) return
        val done = java.util.concurrent.CountDownLatch(1)
        val posted = cameraHandler.post {
            try {
                clearRawZslBuffer()
                rawReader?.discardFreeBuffers()
            } catch (failure: RuntimeException) {
                Log.w(LOG_TAG, "Could not discard idle RAW buffers before merge", failure)
            } finally {
                done.countDown()
            }
        }
        if (posted) done.await(2, java.util.concurrent.TimeUnit.SECONDS)
        Log.i(LOG_TAG, "Idle RAW buffers discarded before merge: headroom " +
            "${MergeMemoryBudget.mb(headroom.toDouble())} -> " +
            "${MergeMemoryBudget.mergeRunHeadroomBytes(context)?.let { MergeMemoryBudget.mb(it.toDouble()) }}MB, need " +
            "${MergeMemoryBudget.mb(need.toDouble())}MB")
    }

    private fun clearRawZslBuffer() {
        rawZslBuffer?.clear()
        zslHealth.filled = false
        rawZslReportedSize = 0
        pairing.clearZsl()
    }

    /** PhotonCamera uses the same drain on request transitions so stale RAW never crosses modes. */
    private fun drainQueuedRawImages(reader: ImageReader?) {
        if (reader == null) return
        try {
            while (true) {
                val image = reader.acquireNextImage() ?: break
                RawImageOwnership.release(image)
            }
        } catch (_: IllegalStateException) {
            // A concurrently closing reader has no buffers that remain safe to retain.
        }
    }

    /** Frees one held gralloc slot under reader back-pressure ([FramePairing.relievePressure]). */
    private fun relieveZslReaderPressure(): Boolean = pairing.relievePressure()

    /** Proactive guard: keep at least one free ImageReader slot for the HAL. */
    private fun relieveZslReaderPressureIfNeeded() {
        val max = rawReaderMaxImages.takeIf { it > 0 } ?: return
        val held = rawReader?.let(RawImageOwnership::count) ?: 0
        if (held >= max - 1) relieveZslReaderPressure()
    }

    private fun stopRepeatingRawBeforeForwardCapture(
        currentSession: CameraCaptureSession,
        reader: ImageReader
    ) {
        // Invalidate callbacks first: frames completing while the HAL flushes belong to the
        // previous repeating RAW request and must not be mistaken for burst frames.
        rawViewfinderStreaming = false
        rawZslStreaming = false
        rawHistogramStreaming = false
        programStreaming = false
        ettrStreaming = false
        rawZslRequestEpoch++
        cancelRawZslWatchdog()
        motionTracker.stop()
        // No ring clear: pre-forward history stays eligible (age-gated) so
        // the next ZSL press reuses it. In-flight pairing self-cleans via
        // the epoch bump (mismatched pairs release, stale timeouts no-op
        // once rawZslStreaming is false).
        closeUnmatchedRawImages()
        try {
            currentSession.stopRepeating()
            currentSession.abortCaptures()
        } catch (failure: Exception) {   // also SecurityException once the camera was taken away
            Log.w(LOG_TAG, "Could not fully flush repeating RAW before capture", failure)
        } catch (failure: IllegalStateException) {
            Log.w(LOG_TAG, "Session closed while flushing repeating RAW", failure)
        }
        drainQueuedRawImages(reader)
    }

    private fun closeAllPendingPairs() {
        pairing.clearAll()
        // The ring survives capture end: remaining frames (partial takes,
        // untouched pre-roll around forward singles) stay eligible for the
        // next press instead of forcing a refill from zero. Only teardown,
        // session rebuild, ZSL-off and outage paths clear it explicitly.
        val buffered = rawZslBuffer?.size ?: 0
        zslHealth.filled = rawZslCapacity > 0 && buffered >= rawZslCapacity
        rawZslReportedSize = buffered
    }

    private fun closeUnmatchedRawImages() = pairing.closeUnmatched()

    private fun publishRawZslStatus(
        state: RawZslState? = null,
        detail: String? = null
    ) {
        // Future SR hook: SR Vulkan capability probe here (VulkanHub.open +
        // rawsr shader listing -> rawSrCapability; re-add srAvailable/srBusy).
        val status = if (state != null && detail != null) {
            RawZslStatus(state, detail)
        } else ControllerDebugText.rawZslStatus(
            requested = rawZslRequested,
            disabledForSession = rawZslDisabledForSession || xiaomiFullResRawActive,
            fallbackDetail = if (xiaomiFullResRawActive) "FULL-RES STILL CAPTURE" else rawZslFallbackDetail,
            capacity = rawZslCapacity,
            streamBroken = zslHealth.streamBroken,
            streaming = rawZslStreaming,
            filled = zslHealth.filled,
            buffered = rawZslBuffer?.size ?: 0,
        )
        val enriched = status.copy(bufferedFrames = rawZslBuffer?.size ?: 0,
            hdrPlusBusy = activeHdrPlusSettings.enabled && pendingSaveCount.get() > 0,
            mfsrBusy = activeMfsrSettings.enabled && pendingSaveCount.get() > 0,
            mergesInFlight = pendingMergeCount.get())
        if (enriched != lastRawZslStatus) {
            lastRawZslStatus = enriched
            onRawZslStatus(enriched)
        }
    }

    /** True while the camera session is up; read by background citizenship audits. */
    fun isRunning(): Boolean = running

    /**
     * True while a Redmi root video lease (DCG14, 2x DSG, 60 fps) is held. [stopHandingOver] would
     * release it when the viewfinder session cannot be handed over, so such takes must use
     * [stopForRawVideo], which transfers the lease to the recorder.
     */
    internal fun holdsRootVideoLease(): Boolean = synchronized(cameraStateLock) {
        lapisLeaseKey != null && lapisSessionSpec?.video == true
    }

    internal fun stopForRawVideo(): LapisRecordingLease? {
        val transfer=synchronized(cameraStateLock) {
            val key=lapisLeaseKey
            val spec=lapisSessionSpec
            if(key!=null && spec?.video==true) {
                lapisLeaseKey=null
                LapisRecordingLease(key,spec)
            } else null
        }
        stop()
        return transfer
    }

    fun stopAfterPause(onStopped: () -> Unit) {
        // Leaving the app (gallery, share sheet) must not keep the develop engine's GPU pool: after a 50 MP save it
        // holds ~1.8 GB on Adreno (S26 Ultra 2026-12-09) and the gallery stalled decoding the new files. Queued behind
        // any accepted saves on the serial writer, the thread that owns its EGL context; recreated on the next save.
        try {
            writer.execute {
                val developer = rawDeveloper ?: return@execute
                rawDeveloper = null
                try { developer.close() } catch (failure: RuntimeException) {
                    Log.w(LOG_TAG, "Could not release develop caches on pause", failure)
                }
            }
        } catch (_: RejectedExecutionException) {
            // Full queue: the last save's job still runs; its merge tail releases a merged developer itself.
        }
        stopAfterShot(SystemClock.elapsedRealtime() + SHOT_BEFORE_STOP_MS, onStopped)
    }

    /**
     * A tap and then the home gesture at once: closing the camera would cancel the exposure and the photo with it.
     * The camera stays open until the shot has its frames, [deadline] at the latest. Behind a tap that is still on
     * its way to the camera thread.
     */
    private fun stopAfterShot(deadline: Long, onStopped: () -> Unit) {
        cameraHandler.post {
            if (running && captureInProgress.get() && SystemClock.elapsedRealtime() < deadline)
                cameraHandler.postDelayed({ stopAfterShot(deadline, onStopped) }, 30L)
            else stopAsync(onStopped)
        }
    }

    /** [stop] on the camera thread (closing a session blocks); [onStopped] then runs on the main thread. */
    fun stopAsync(onStopped: () -> Unit) {
        cameraHandler.post {
            try {
                stop()
            } finally {
                Handler(Looper.getMainLooper()).post { onStopped() }
            }
        }
    }

    /**
     * The running viewfinder session when an Encoded Video take can record
     * from it unchanged: one plain RAW_SENSOR stream, nothing else bound and
     * no vendor mode, with no shot in flight. Call under [cameraStateLock].
     */
    private fun liveVideoSession(): LiveVideoSession? {
        val device = camera ?: return null
        val live = session ?: return null
        val reader = rawReader ?: return null
        val blocker = when {
            !running || opening || configuringSessionGeneration != null -> "session not settled"
            previewSurface != null || photoStream != null || photoReader != null || companionReader != null -> "more than one stream"
            xiaomiRaw50Session || rawStillOnlySession || vivoGateHeld || vendorRawReaderActive ||
                // A Redmi root lease without a spec is the stock sensor mode: nothing to keep.
                maxResolutionPixelMode || lapisSessionSpec != null -> "vendor sensor mode"
            !vendorSessionFingerprint.isNullOrEmpty() || (vendorSessionOpmode ?: 0) != 0 -> "vendor session keys"
            captureInProgress.get() || cameraCaptureSequenceActive -> "shot in flight"
            !LiveVideoSession.allowed(device.id) -> "failed before on this camera"
            else -> null
        }
        if (blocker != null) {
            Log.i(LOG_TAG, "Viewfinder session not handed to the recorder: $blocker")
            return null
        }
        return LiveVideoSession(device, live, reader, rawReaderMaxImages, device.id, activePhysicalCameraId)
    }

    /**
     * [stop] for an Encoded Video take that hands the streaming session over
     * instead of closing it, when [liveVideoSession] allows. Its frames are
     * discarded here until the recorder installs its own listener.
     */
    internal fun stopHandingOver(): LiveVideoSession? = stop(handOver = true)

    fun stop() {
        stop(handOver = false)
    }

    private fun stop(handOver: Boolean): LiveVideoSession? {
        var live: LiveVideoSession? = null
        scopes.stopPeaking()
        rawExposureAssist.clear()
        rawViewfinder?.invalidateSession()
        bguViewfinder?.invalidateSession()
        rawViewfinderStreaming = false
        synchronized(cameraStateLock) {
            if (!running && !opening && camera == null) return null
            if (handOver) live = liveVideoSession()
            running = false
            opening = false
            lifecycleGeneration++
            configuringSessionGeneration = null
            touchFocus.resetForStop()
            onFocusLock(false, false, 0L)
            clearExposureHold()
            publishPeakingActiveIfChanged()
            touchFocus.cancelTimers()
            cancelRawZslWatchdog()
            cancelProgramRampTick()
            motionTracker.stop()
            burstMotion.stop()
            rawZslStreaming = false
            rawZslRequestEpoch++
            zslMeteringTimestampFloor = Long.MIN_VALUE
            clearRawZslBuffer()
            captureSequence.incrementAndGet()
            cameraCaptureSequenceActive = false
            finishCapture()
            // Close outstanding Images before the ImageReader: closing the reader
            // with acquired gralloc buffers still held wedges Mali/Adreno queues
            // into "unlock() on a buffer locked with invalid write locks".
            clearPendingMetering()
            meteringResults.clear()
            startedExposures.clear()
            pairing.clearForTeardown(ignoreReleaseFailures = true)
            if (live == null) {
                rawReader?.setOnImageAvailableListener(null, null)
                session?.let(::closeSessionQuietly)
                camera?.let(::closeCameraDevice)
            } else {
                rawReader?.setOnImageAvailableListener({ source ->
                    while (true) {
                        val image = try { source.acquireNextImage() } catch (_: Exception) { null } ?: break
                        image.close()
                    }
                }, cameraHandler)
            }
            vivoGate?.release()
            vivoGateHeld = false
            if (live == null) rawReader?.let(retiredRawReaders::add)
            closePhotoOutputs()
            closeRetiredRawReaders()
            session = null; camera = null; rawReader = null; previewSurface = null
            endLowPowerSession()
            xiaomiRaw50Session = false
            rawStillOnlySession = false
            photoStream = null
            photoBusy = false
            photoSessionOpen = false
            holdTapFocus = false
            heldAfRegion = null
            maxResolutionPixelMode = false
            vendorRawReaderActive = false
            rawReaderMaxImages = 0
            activePhysicalCameraId = null
            physicalOisRoute = false
            characteristics = null
            vendorKeyCharacteristics = null
            lastVendorSessionReport = null
            lastVendorRequestReport = null
            vendorSessionRoute = null
        }
        pairing.clearForTeardown(ignoreReleaseFailures = false)
        rawZslBuffer = null
        rawZslCapacity = 0
        latestPreviewResult = null
        postStillFocusHold = null
        lastRawZslStatus = null
        clearFaceState()
        val rootKey = lapisLeaseKey
        lapisLeaseKey = null; lapisPreparedMode = null; lapisSessionSpec = null
        rootKey?.let(LapisRootSessionControl::release)
        return live
    }

    fun destroy() {
        if (destroyed) return
        stop()
        destroyed = true
        rawExposureAssist.close()
        scopes.close()
        cameraRouteCache.clear()
        rawViewfinder?.onStarvation = null
        rawViewfinder?.onBlackMismatch = null
        bguViewfinder?.onStarvation = null
        viewfinder.removeOnLayoutChangeListener(previewLayoutListener)
        viewfinder.listener = null
        // Queue teardown behind any accepted saves. The executor is serial, so EGL resources are
        // destroyed on exactly the thread that compiled and used their programs.
        try {
            writer.execute {
                rawDeveloper?.close()
            }
        } catch (_: RejectedExecutionException) {
            // The process will reclaim this small program/context cache if a full queue prevents
            // graceful teardown during Activity destruction.
        }
        // Future SR hook: close SR-owned resources (SR-confined developer +
        // merge processor) on the SR thread here.
        writer.shutdown()
        // Plain DNG jobs touch neither EGL nor the shared developer (AI/JPEG stay
        // on the serial writer), so no ordered teardown is needed here; queued
        // DNGs simply finish or are dropped with the process.
        dngWriter.shutdown()
        crawWriter.shutdown()   // accepted bursts still finish
        // A running merge finishes or dies with the process; nothing queues
        // behind it by construction (single-flight).
        // Future SR hook: srWriter.shutdown() here.
        // Accepted samples own Images, including queued samples. Let them finish and
        // release those Images before retired readers close; stale results are ignored.
        meteringExecutor.shutdown()
    }

    private fun isCurrent(generation: Int): Boolean =
        running && !destroyed && generation == lifecycleGeneration

    private fun isOnCameraThread(): Boolean = Looper.myLooper() == cameraHandler.looper

    private fun clampControlsToCamera() {
        val c = characteristics ?: return
        if (c.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES)?.contains(selectedWbPreset) != true) {
            selectedWbPreset = CaptureRequest.CONTROL_AWB_MODE_AUTO
        }
        if (selectedWbKelvin != null && CameraWhiteBalance.pipelineSetting(c, selectedWbKelvin!!) == null) selectedWbKelvin = null
        LapisRootSession.isoRange(c)?.let { range ->
            selectedIso = selectedIso?.coerceIn(range.lower, range.upper * DigitalGain.MAX_FACTOR)
        } ?: run { selectedIso = null }
        c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.let { range ->
            selectedExposureNanos = selectedExposureNanos?.coerceIn(range.lower, manualShutterMaximum(range.upper))
        } ?: run { selectedExposureNanos = null }
        val evRange = c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
        exposureCompensation = if (evRange == null) 0
        else exposureCompensation.coerceIn(evRange.lower, evRange.upper)
        if (c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) != true) {
            torchEnabled = false
            flashStillMode = FlashStillMode.OFF
        }
    }

    private fun supportsCapability(capability: Int): Boolean =
        characteristics?.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
            ?.contains(capability) == true

    /**
     * Manual ISO/shutter. Samsung M35 (SM-M356B) hides MANUAL_SENSOR from
     * capabilities yet honours AE_MODE_OFF + sensitivity/exposure, as
     * PhotonCamera shows. Without the capability we still allow manual when the
     * sensor ranges are published, then verify from results
     * ([noteHiddenManualProbe]) and drop back to auto if the HAL ignores it.
     */
    private fun manualSensorUsable(): Boolean {
        if (selectedCameraId in hiddenManualRejected) return false
        if (supportsCapability(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)) return true
        val c = characteristics ?: return false
        return c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) != null &&
            LapisRootSession.isoRange(c) != null
    }

    private val hiddenManualRejected = mutableSetOf<String>()
    private val hiddenManualConfirmed = mutableSetOf<String>()
    private var hiddenManualMisses = 0

    /**
     * Galaxy S25 Ultra: lenses behind the hidden camera 20 say they take a manual exposure, but keep their own, so our
     * brightness control pumped (rawr Galaxy fork, GPL-3.0-only). After 24 such frames in a row the camera's own control runs.
     */
    private fun noteIgnoredManualExposure(request: CaptureRequest, result: TotalCaptureResult) {
        val id = selectedCameraId ?: return
        if (!id.startsWith("20/") || id in hiddenManualRejected || !Build.MANUFACTURER.equals("samsung", ignoreCase = true)) return
        val got = (physicalCaptureResult(result, activePhysicalCameraId) ?: result).get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return
        val want = request.get(CaptureRequest.SENSOR_EXPOSURE_TIME)
            .takeIf { request.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF }
        if (!SessionRecoveryPolicy.ignoredExposure(want, got)) { ignoredExposureFrames = 0; return }
        if (++ignoredExposureFrames < 24) return
        ignoredExposureFrames = 0
        hiddenManualRejected += id
        Log.w(LOG_TAG, "Route $id: HAL keeps its own exposure (want=$want got=$got); its own AE from now on")
        publishControls()
    }
    private var ignoredExposureFrames = 0

    private fun noteHiddenManualProbe(request: CaptureRequest, result: CaptureResult) {
        if (supportsCapability(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)) return
        val id = selectedCameraId ?: return
        if (id in hiddenManualConfirmed || id in hiddenManualRejected) return
        if (request.get(CaptureRequest.CONTROL_AE_MODE) != CaptureRequest.CONTROL_AE_MODE_OFF) return
        val wantIso = request.get(CaptureRequest.SENSOR_SENSITIVITY)
        val wantExp = request.get(CaptureRequest.SENSOR_EXPOSURE_TIME)
        val gotIso = result.get(CaptureResult.SENSOR_SENSITIVITY)
        val gotExp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        val honoured = result.get(CaptureResult.CONTROL_AE_MODE) == CaptureResult.CONTROL_AE_MODE_OFF ||
            (wantExp != null && gotExp != null && kotlin.math.abs(gotExp - wantExp) <= wantExp / 20 &&
                (wantIso == null || gotIso == null || kotlin.math.abs(gotIso - wantIso) <= wantIso / 10))
        if (honoured) {
            hiddenManualConfirmed += id
            hiddenManualMisses = 0
            Log.i(LOG_TAG, "Route $id: hidden manual sensor honoured (no MANUAL_SENSOR cap) " +
                "iso=$gotIso exp=${gotExp?.let(::formatExposure)}")
            return
        }
        if (++hiddenManualMisses < HIDDEN_MANUAL_MAX_MISSES) return
        hiddenManualRejected += id
        hiddenManualMisses = 0
        Log.w(LOG_TAG, "Route $id: HAL ignored AE_MODE_OFF for $HIDDEN_MANUAL_MAX_MISSES frames " +
            "(want iso=$wantIso exp=$wantExp got iso=$gotIso exp=$gotExp); manual exposure disabled")
        publishControls()
    }

    private fun publishControls() {
        val c = characteristics
        val step = c?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)
        val evStops = if (step == null) 0f else exposureCompensation * step.toFloat()
        val lens = zoomLabel(selectedCameraId)
        val flashAvailable = lapisSessionSpec?.dcg!=true && c?.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        onControls(
            if(lapisCameraAeOnly()) "ISO $lastIso · A" else selectedIso?.let { sel ->
                val max = LapisRootSession.isoRange(characteristics)?.upper
                if (max != null && sel > max) DigitalGain.isoLabel(max, sel.toFloat() / max) else "ISO $sel"
            } ?: if (hasPreviewMetadata) DigitalGain.isoLabel(lastIso, DigitalGain.autoGain) else "ISO A",
            if(lapisCameraAeOnly()) formatExposure(lastExposureNanos)+" · A" else selectedExposureNanos?.let(::formatExposure)
                ?: if (hasPreviewMetadata) formatExposure(lastExposureNanos) else "S A",
            whiteBalanceLabel(),
            selectedFocusDistanceDiopters?.let(::formatFocusDistance) ?: "AF",
            if (selectedIso != null || selectedExposureNanos != null) "EV --"
            else String.format(java.util.Locale.US, "EV %+.1f", evStops),
            lens,
            when {
                torchEnabled -> "TORCH ON"
                flashStillMode == FlashStillMode.ON -> "FLASH ON"
                flashStillMode == FlashStillMode.AUTO -> "FLASH AUTO"
                else -> "FLASH OFF"
            },
            flashAvailable
        )
    }

    private fun formatFocusDistance(diopters: Float): String {
        if (diopters <= 0.001f) return "∞"
        val meters = 1f / diopters
        return if (meters >= 10f) String.format(java.util.Locale.US, "%.0fm", meters)
        else String.format(java.util.Locale.US, "%.1fm", meters)
    }

    private fun exposureCompensationSteps(lower: Int, upper: Int): List<Int> {
        val step = characteristics?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat()
            ?.takeIf { it > 0f } ?: return listOf(0)
        return listOf(-2f, -1f, 0f, 1f, 2f)
            .map { kotlin.math.round(it / step).toInt().coerceIn(lower, upper) }
            .distinct()
    }

    private fun <T> nextValue(current: T?, values: List<T>, includeAuto: Boolean = true): T? {
        if (values.isEmpty()) return null
        if (current == null) return values.first()
        val index = values.indexOf(current)
        if (index < 0) return values.first()
        if (index < values.lastIndex) return values[index + 1]
        return if (includeAuto) null else values.first()
    }

    /**
     * Manual WB green/magenta trim, -1..1 (positive = magenta). Pushed straight to the
     * renderers, never into the capture request: the sensor keeps the HAL's white and the
     * app pipeline owns the offset, so JPEG, DNG and the viewfinder share one white.
     */
    fun setManualWbTint(tint: Float) {
        val bounded = tint.takeIf(Float::isFinite)?.coerceIn(-1f, 1f) ?: 0f
        if (bounded == manualWbTint) return
        manualWbTint = bounded
        refreshWbOverride()
    }

    /** Recomputes the manual-WB white from the chosen temperature + tint; null means HAL AWB. */
    private fun refreshWbOverride() {
        val c = characteristics
        val kelvin = selectedWbKelvin
        if (c == null || kelvin == null || wbPresetsEnabled) {
            if (wbNeutralOverride == null && wbGainsOverride == null) return
            wbNeutralOverride = null
            wbGainsOverride = null
            rawViewfinder?.setWbOverride(null, null)
            bguViewfinder?.setWbOverride(null, null)
            return
        }
        val setting = CameraWhiteBalance.pipelineSetting(c, kelvin)
        if (setting == null) {
            wbNeutralOverride = null
            wbGainsOverride = null
            rawViewfinder?.setWbOverride(null, null)
            bguViewfinder?.setWbOverride(null, null)
            return
        }
        val gains = ManualWhiteBalance.gains(setting, manualWbTint)
        val neutral = ManualWhiteBalance.neutral(gains)
        wbNeutralOverride = neutral
        wbGainsOverride = gains
        rawViewfinder?.setWbOverride(neutral, gains)
        bguViewfinder?.setWbOverride(neutral, gains)
    }

    fun whiteBalanceLabel(): String = if (wbPresetsEnabled) CameraWhiteBalance.presets[selectedWbPreset] ?: "Auto"
        else selectedWbKelvin?.let { "$it K" } ?: lastWbKelvin?.let { "Auto · ~$it K" } ?: "Auto"

    fun whiteBalancePresets(): List<Pair<Int, String>> = CameraWhiteBalance.presets.entries
        .filter { characteristics?.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES)?.contains(it.key) == true }
        .map { it.key to it.value }

    fun setWhiteBalancePreset(mode: Int, onChanged: () -> Unit = {}) {
        cameraHandler.post {
            if (whiteBalancePresets().none { it.first == mode }) return@post
            wbPresetsEnabled = true
            selectedWbPreset = mode
            refreshWbOverride()
            controlsChanged()
            onChanged()
        }
    }

    fun toggleWhiteBalanceInterface(onChanged: () -> Unit) {
        cameraHandler.post {
            wbPresetsEnabled = !wbPresetsEnabled
            refreshWbOverride()
            controlsChanged()
            onChanged()
        }
    }

    private fun estimateKelvin(gains: RggbChannelVector): Int =
        characteristics?.let { CameraWhiteBalance.estimate(it, gains) } ?: 0

    private fun formatExposure(nanos: Long): String = ControllerDebugText.formatExposure(nanos)

    private data class CameraRoute(
        val identity: String,
        val openCameraId: String,
        val physicalCameraId: String?,
        val characteristics: CameraCharacteristics
    )

    private fun directRawCharacteristics(id: String): CameraCharacteristics? = try {
        val c = cameraManager.getCameraCharacteristics(id)
        c.takeIf(::hasRawOutput)
    } catch (_: Exception) {
        null
    }

    /**
     * Resolve a persisted lens identity into an actual Camera2 route.
     *
     * Composite IDs follow the vendor convention used by PhotonCamera: open the portion before
     * `/` or `-` as the logical CameraDevice and bind outputs to the portion after it. Hidden OEM
     * relationships frequently aren't present in physicalCameraIds, so successful characteristic
     * lookup is the compatibility check. A standalone sensor prefers an advertised,
     * openable logical parent when one exists.
     */
    private fun resolveCameraRoute(cameraId: String): CameraRoute? {
        val (logicalId, physicalId, logical) = cameraRouteParts(cameraId).firstNotNullOfOrNull { (logicalId, physicalId) ->
            val logical = try {
                cameraManager.getCameraCharacteristics(logicalId)
            } catch (_: Exception) {
                return@firstNotNullOfOrNull null
            }
            Triple(logicalId, physicalId, logical)
        } ?: return directRawCharacteristics(cameraId)?.let { direct ->
            // Ishtar needs the logical parent. Keep standalone routing by default on other
            // devices because binding through the parent can change per-lens behavior.
            val parentId = if (physicalCameraCompatibilityEnabled() &&
                direct.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            ) findAdvertisedLogicalParent(cameraId, direct) else null
            CameraRoute(cameraId, parentId ?: cameraId, cameraId.takeIf { parentId != null }, direct)
        }

        // Prefer the full composite block as in the reference implementation, then fall back to
        // the physical suffix because some vendors only publish complete RAW tags there.
        val composite = try {
            cameraManager.getCameraCharacteristics(cameraId)
        } catch (_: Exception) {
            null
        }
        val directPhysical = if (physicalCameraCompatibilityEnabled()) directRawCharacteristics(physicalId) else null
        val advertisedParent = directPhysical?.takeIf {
            it.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }?.let { findAdvertisedLogicalParent(physicalId, it, logicalId) }
        if (advertisedParent != null) {
            return CameraRoute(cameraId, advertisedParent, physicalId, directPhysical)
        }
        val physical = composite?.takeIf(::hasAdvertisedRawOutput)
            ?: directPhysical
            ?: directRawCharacteristics(physicalId)
            ?: composite?.takeIf(::hasRawOutput)
            ?: return null

        // Physical-first statics: downstream metadata (black levels, CCMs, active array,
        // lens-shading support) reads from these characteristics, so they must describe the
        // producing sensor, not the logical camera. Per-frame dynamics route the same way
        // at save time (see RawFrameMetadataFactory physical-first routing).
        return CameraRoute(cameraId, logicalId, physicalId, physical)
    }

    /**
     * Use only openable parents and Camera2-advertised membership. A bare logical ID
     * retains automatic lens selection. A bare sensor ID keeps its settings identity.
     */
    private fun findAdvertisedLogicalParent(
        physicalId: String,
        physical: CameraCharacteristics,
        preferredParent: String? = null
    ): String? {
        if (preferredParent == null && physical.physicalCameraIds.any { it != physicalId }) return null
        val openableIds = runCatching { cameraManager.cameraIdList.toList() }.getOrDefault(emptyList())
        return (listOfNotNull(preferredParent).filter { it in openableIds } + openableIds).firstOrNull { id ->
            id != physicalId && runCatching {
                physicalId in cameraManager.getCameraCharacteristics(id).physicalCameraIds
            }.getOrDefault(false)
        }
    }

    private fun hasAdvertisedRawOutput(c: CameraCharacteristics): Boolean {
        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: intArrayOf()
        return caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW) ||
            c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.outputFormats?.contains(android.graphics.ImageFormat.RAW_SENSOR) == true
    }

    /** A lens may claim RAW and list no size for it (Galaxy A52s, second front lens): its size is guessed too. */
    private fun listsRawSize(c: CameraCharacteristics): Boolean = runCatching {
        c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR)?.isNotEmpty() == true
    }.getOrDefault(false)

    private fun hasRawOutput(c: CameraCharacteristics): Boolean =
        hasAdvertisedRawOutput(c) || SamsungRawCompatibility.trialSize(c) != null

    private fun vivoUltraStream(): DeviceLensProfiles.Lens? =
        if (photoControlsBeforeVideo == null && photoLens() == null) DeviceLensProfiles.vivoUltraStream(
            selectedCameraId, activeSettingsKey(), vendorKeys(selectedCameraId)
        ) else null

    private fun vivoUltraSize(lens: DeviceLensProfiles.Lens): Size {
        val size = checkNotNull(SessionStreamSelection.parseRawSizePreference(lens.rawSize))
        return Size(size.width, size.height)
    }

    /** Sizes the plain stream table does not offer are full-size modes: RAW only in the still. */
    private fun rawStillOnly(size: Size?): Boolean = XiaomiUltraRaw50.stillOnly(size) ||
        (OppoNativeFullRes.enabled(context) && OppoNativeFullRes.stillOnly(size)) ||
        (vivoGateHeld && VivoCameraGate.stillOnly(context, size)) ||
        (size != null && size.width.toLong() * size.height >= 47_000_000L &&
            characteristics?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR).orEmpty()
                .none { it.width.toLong() * it.height >= size.width.toLong() * size.height })

    private fun maxResolutionListed(c: CameraCharacteristics, size: Size?): Boolean =
        size != null && Build.VERSION.SDK_INT >= 31 && activePhysicalCameraId == null &&
            supportsCapability(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR) &&
            c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR).orEmpty().any { it == size }

    /** The open lens's photo when it runs beside the ISP preview ([DeviceLensProfiles.Photo.live]). */
    private fun livePhoto(): DeviceLensProfiles.Photo? =
        photoLens()?.photo?.takeIf { it.live && activeSettingsKey() !in livePhotoRefused }

    /** This lens goes back to the separate photo session. False when it was not on the live one. */
    private fun refuseLivePhoto(why: String): Boolean {
        if (livePhoto() == null) return false
        Log.w(LOG_TAG, "Live full-size photo on $selectedCameraId failed ($why); separate photo session from now on")
        livePhotoRefused += activeSettingsKey() ?: return false
        return true
    }

    private fun photoLens(): DeviceLensProfiles.Lens? =
        if (photoControlsBeforeVideo == null && lapisSessionSpec == null) DeviceLensProfiles.photoLens(
            selectedCameraId, activeSettingsKey(), customRawReaderSizeSetting()
        ) else null

    /** [profile] plus the keys a full-size vivo route needs; the user's own keys win. */
    private fun fullSizeVendorKeys(profile: VendorKeyProfile): VendorKeyProfile {
        val photo = photoStream
        // OPPO/OnePlus/realme Quad Res (PhotonCamera): Qualcomm IdealRAW/XCFA request keys.
        if (QualcommQuadRes.enabled(context) && xiaomiRaw50Session) return profile.mergedWith(QualcommQuadRes.keys)
        // OPPO/OnePlus/realme: the engineer-camera NoRemosaic mode key (session + request scopes).
        if (OppoNativeFullRes.enabled(context) && rawStillOnlySession) {
            val oppo = OppoNativeFullRes.requestKeys(selectedCameraId, vendorKeyCharacteristics)
            if (oppo.entries.isNotEmpty()) return profile.mergedWith(oppo)
        }
        val added = when {
            photo != null && photo.liveKeys && livePhoto() != null -> photo.liveProfile()
            photo != null -> photo.profile()
            vivoGateHeld && rawStillOnlySession -> VivoCameraGate.highResKeys
            else -> return profile
        }
        // A pinned binned sensor mode would keep the still binned.
        return profile.copy(entries = profile.entries.filterNot { photo != null && it.name == DeviceLensProfiles.FORCE_MODE })
            .mergedWith(added)
    }

    /** Photo and companion readers of a [photoStream] session (rawr CameraDeviceSession). */
    private fun openPhotoOutputs(c: CameraCharacteristics, rawSize: Size, generation: Int) {
        val photo = photoStream ?: return
        // The session's own RAW reader is the photo output; a root-only photo has its own camera session.
        if (livePhoto() != null || photo.rootMode != null) return
        photoReader = ImageReader.newInstance(photo.width, photo.height, photo.format, photo.buffers,
            if (photo.jpegBeside) 0L else if (photo.vendorUsage) RawSizePreferenceStore.VENDOR_READER_USAGE or
                (if (photo.cpuUsage) HardwareBuffer.USAGE_CPU_READ_OFTEN else 0L)
            else if (photo.cpuReadable) HardwareBuffer.USAGE_CPU_READ_OFTEN else HardwareBuffer.USAGE_GPU_DATA_BUFFER
        ).also { reader ->
            reader.setOnImageAvailableListener({ onPhotoImage(it, generation) }, cameraHandler)
        }
        if (!photo.vivoStill) {
            // rawr companion "off": OPPO's still comes straight from the viewfinder session.
            companionReader = null
            companionTargeted = false
            Log.i(LOG_TAG, "Full-size photo outputs photo=${photo.width}x${photo.height}x${photo.buffers} format=${photo.format}")
            return
        }
        val sizes = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.getOutputSizes(android.graphics.ImageFormat.YUV_420_888).orEmpty().filter { it.width >= 320 && it.height >= 240 }
        val area = compareBy<Size> { it.width.toLong() * it.height }
        val size = sizes.filter { kotlin.math.abs(it.width.toLong() * rawSize.height - it.height.toLong() * rawSize.width) <=
            it.width.toLong() * rawSize.height / 100 }.minWithOrNull(area) ?: sizes.minWithOrNull(area)
        companionReader = size?.let {
            ImageReader.newInstance(it.width, it.height, android.graphics.ImageFormat.YUV_420_888, 4).also { reader ->
                reader.setOnImageAvailableListener({ source ->
                    try {
                        while (true) (source.acquireNextImage() ?: break).close()
                    } catch (_: IllegalStateException) {
                        // Closed underneath.
                    }
                }, cameraHandler)
            }
        }
        companionTargeted = companionReader != null
        Log.i(LOG_TAG, "Full-size photo outputs photo=${photo.width}x${photo.height}x${photo.buffers} companion=$size")
    }

    /** GPU-only reader whose images are dropped as they arrive. */
    private fun drainedReader(spec: DeviceLensProfiles.PrivateStream): ImageReader =
        (if (spec.format == android.graphics.ImageFormat.PRIVATE)
            ImageReader.newInstance(spec.width, spec.height, spec.format, 4,
                if (spec.videoEncode) HardwareBuffer.USAGE_VIDEO_ENCODE else HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE)
        else ImageReader.newInstance(spec.width, spec.height, spec.format, 4)).also { reader ->
            reader.setOnImageAvailableListener({ source ->
                try {
                    while (true) (source.acquireNextImage() ?: break).close()
                } catch (_: IllegalStateException) {
                    // Closed underneath.
                }
            }, cameraHandler)
        }

    /** Output on this route's physical camera with a (vendor) stream use case. */
    private fun boundOutput(surface: Surface, useCase: Long): OutputConfiguration = OutputConfiguration(surface).apply {
        activePhysicalCameraId?.let(::setPhysicalCameraId)
        if (useCase != 0L && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            try {
                setStreamUseCase(useCase)
            } catch (failure: IllegalArgumentException) {
                Log.w(LOG_TAG, "Stream use case $useCase refused", failure)
            }
        }
    }

    /** The device profile's companion stream for a RAW-only viewfinder session, full-size lens or not. */
    private fun openCompanionStream() {
        if (photoControlsBeforeVideo != null || companionReader != null) return
        val spec = DeviceLensProfiles.companion(selectedCameraId, activeSettingsKey()) ?: return
        companionReader = drainedReader(spec)
        companionSpec = spec
        companionTargeted = true
        Log.i(LOG_TAG, "Companion stream ${spec.width}x${spec.height} useCase=${spec.useCase} physical=$activePhysicalCameraId")
    }

    private fun closePhotoOutputs() {
        photoPreviewReader?.let { it.setOnImageAvailableListener(null, null); it.close() }
        photoPreviewReader = null
        samsungStreams?.close()
        samsungStreams = null
        jpegBeside?.close()
        jpegBeside = null
        companionSpec = null
        photoReader?.let { it.setOnImageAvailableListener(null, null); retiredRawReaders.add(it) }
        photoReader = null
        companionReader?.let { it.setOnImageAvailableListener(null, null); it.close() }
        companionReader = null
        companionTargeted = false
        closeRetiredRawReaders()
    }

    private fun onPhotoImage(reader: ImageReader, generation: Int) {
        if (!isCurrent(generation)) return
        try {
            val image = reader.acquireNextImage() ?: return
            RawImageOwnership.adopt(image, reader) { cameraHandler.post { closeRetiredRawReaders() } }
            patchHotPixelsOnArrival(image)
            if (photoLeadPending > 0) {
                photoLeadPending--
                Log.i(LOG_TAG, "Full-size lead frame dropped ts=${image.timestamp}")
                RawImageOwnership.release(image)
                return
            }
            livePhotoImage = true
            Log.i(LOG_TAG, "Full-size RAW image ${image.width}x${image.height} ts=${image.timestamp}")
            if (activeFramesRemaining.get() <= 0) {
                RawImageOwnership.release(image)
                return
            }
            pairing.putImage(image.timestamp, image)
            schedulePairTimeout(image.timestamp, reportCaptureFailure = true)
            pairAvailableFrame(image.timestamp)
        } catch (failure: IllegalStateException) {
            Log.w(LOG_TAG, "Full-size reader exhausted", failure)
        }
    }

    /**
     * rawr's full-size still. With a decision frame: companion-only frames at the lowest ISO, vivo's
     * UI module 74 and the widest fps range make the HAL choose full size; then nothing repeats until
     * the still is in. Otherwise the still gets a session of its own and the viewfinder's returns after.
     */
    /**
     * One unsaved full-size still on [photo]'s keys, judged by [NativeQuadProbe] in
     * [saveRawFrame]: true = native Quad mosaic delivered, false = Bayer (HAL remosaiced),
     * null = inconclusive/error. Runs on the camera thread; [onResult] fires there too.
     * Retries until the viewfinder session has a metered exposure (profile just loaded).
     */
    internal fun probeNativeQuad(photo: DeviceLensProfiles.Photo, onResult: (Boolean?) -> Unit) {
        fun attempt() {
            if (destroyed || !running) { onResult(null); return }
            val ready = camera != null && session != null && rawReader != null && photoReader != null &&
                lastIso > 0 && lastExposureNanos > 0L && !captureInProgress.get() && !photoBusy &&
                pendingFrameSaveCount.get() == 0 && nativeQuadProbeCallback == null
            if (!ready) {
                if (++nativeQuadProbeAttempts >= 20) {
                    nativeQuadProbeAttempts = 0
                    onResult(null)
                    return
                }
                cameraHandler.postDelayed({ attempt() }, 300)
                return
            }
            nativeQuadProbeAttempts = 0
            nativeQuadProbePhoto = photo
            nativeQuadProbeCallback = onResult
            Log.i(LOG_TAG, "Native Quad probe: taking one unsaved still (current_mode row 1, no remosaic)")
            captureFullSizePhoto(photo, false, activeCaptureFormat, deviceOrientationDegrees)
        }
        if (!isOnCameraThread()) cameraHandler.post { attempt() } else attempt()
    }

    /**
     * Root-only photo ([LensPhoto.rootMode], camera thread, capture begun): exposure and focus of the viewfinder are frozen,
     * the camera closes, the sensor mode is forced, one photo (or a merge [burst]) is taken, the setting goes back and the viewfinder reopens.
     * Everything the save needs is read now, since [stop] forgets the lens. Without root the viewfinder never closes.
     */
    private fun captureRootedPhoto(photo: DeviceLensProfiles.Photo, mode: Int, burst: FullSizeBurst?) {
        val device = camera; val c = characteristics; val id = selectedCameraId
        if (device == null || c == null || id == null) { finishCapture("CAPTURE ERROR: camera not ready"); return }
        val seed = try {
            device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).also { applyCameraControls(it, applyDynamicCurve = true) }
        } catch (failure: Exception) {
            Log.e(LOG_TAG, "Root photo: no request", failure)
            finishCapture("CAPTURE ERROR"); return
        }
        val manual = seed.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF
        val iso = (if (manual) seed.get(CaptureRequest.SENSOR_SENSITIVITY) else null) ?: lastIso
        val exposureNs = (if (manual) seed.get(CaptureRequest.SENSOR_EXPOSURE_TIME) else null) ?: lastExposureNanos
        if (iso <= 0 || exposureNs <= 0L) { finishCapture("CAPTURE ERROR: no exposure yet"); return }
        if (!hexadecaBusy.compareAndSet(false, true)) { finishCapture("CAPTURE IN PROGRESS"); return }
        val shot = RootedPhoto.Shot(iso, exposureNs, viewfinderFocusDistance(), seed.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE))
        val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val levels = photo.levelsOf(dngMetadataOverrides(id))
        val orientation = activeOutputOrientation
        val neutral = wbNeutralOverride; val gains = wbGainsOverride; val physicalId = activePhysicalCameraId
        val binner = photoBinner()
        val format = activeCaptureFormat
        val compression = dngCompression().let { if (it == DngCompression.UNCOMPRESSED && format.includesDng &&
            LargeDngCompression.applies(context, photo.width.toLong() * photo.height, false)) DngCompression.LOSSLESS_JPEG else it }
        val exposureMode = activeCaptureExposureMode; val jpeg = activeJpegOutputSettings
        val denoise = activeDenoiseSettings; val jxl = activeJxlOutputSettings; val developed = activeDevelopedFormat
        val adaptive = activeAdaptiveExposure
        val adaptiveStrength = adaptivePreviewStrength(exposureMode, jpeg)
        val bias = developBiasEv(exposureMode); val lift = developMaxLiftEv(exposureMode)
        val focusView = developFocusView; val backend = dngWriterBackend(); val gps = gpsLocation()
        val generation = lifecycleGeneration
        fun report(message: String) { cameraHandler.post { if (!destroyed) onState(message) } }

        fun metadataOf(view: RawImageView, result: TotalCaptureResult) =
            RawFrameMetadataFactory.capture(id, view, c, result, orientation, levelOverrides = levels, vendorFullResolution = true,
                boundPhysicalId = physicalId, cfaOverride = photo.colourOrder, wbNeutralOverride = neutral, wbGainsOverride = gains)

        /** On the capture thread, with the camera frame open: copies it. */
        fun copy(image: Image): RawImageView {
            val view = FullSizeRaw.copy(image, pixels?.width ?: 0, pixels?.height ?: 0, photo.block,
                photo.colourOrder ?: c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0)
            if (photo.binnedGuard && runCatching { FullSizeBinnedGuard.check(view) }.getOrNull() != null) {
                FullSizeRaw.free(view)
                throw java.io.IOException("the sensor stayed binned")
            }
            return view
        }

        fun collect(burst: FullSizeBurst, image: Image, result: TotalCaptureResult) {
            val view = copy(image)
            val metadata = try { metadataOf(view, result) } catch (failure: Throwable) { FullSizeRaw.free(view); throw failure }
            burst.views += FullSizeFrame(view).also { if (burst.residentFrames > 0) it.spill(context.cacheDir) }
            burst.metadata += metadata
            report("FULL-SIZE BURST ${burst.views.size}/${burst.target}")
            while (burst.residentFrames > 0 && burst.views.count { it.spilling } >= burst.residentFrames) Thread.sleep(10)
        }

        /** Copies the single photo and hands the copy to the save queue. */
        fun save(image: Image, result: TotalCaptureResult) {
            var view = copy(image)
            var free: (RawImageView) -> Unit = FullSizeRaw::free
            val metadata = try {
                binner?.invoke(view)?.let { small -> FullSizeRaw.free(view); view = small; free = PhotoBinning::free }
                metadataOf(view, result)
            } catch (failure: Throwable) { free(view); throw failure }
            val kept = view
            val ownership = CloseOnceOwner(listOf(kept), free)
            beginPendingSave()
            pendingFrameSaveCount.incrementAndGet()
            if (format.includesJpeg) beginJpegProcessing()
            val released = AtomicBoolean(false)
            val release = { if (released.compareAndSet(false, true)) try { ownership.close() } finally { releaseFrameSlot() } }
            val job = OwnedCaptureJob(AutoCloseable { try { release() } finally { postSaveCompletion(0) } }) {
                RawFrameSaveJob(context, image, result, RawFrameSaveInput(
                    characteristics = c, orientation = orientation, frameMetadata = metadata, outputFormat = format,
                    outputSettings = jpeg, denoise = denoise, adaptiveExposureStrength = adaptiveStrength,
                    exposureBiasEv = bias, exposureMaxLiftEv = lift, sharedAdaptiveExposure = adaptive,
                    developedFormat = developed, jxl = jxl, focusView = focusView, dngOverrides = levels, dngBackend = backend,
                    dngCompression = compression, gps = gps, captureTimeMillis = System.currentTimeMillis(),
                    fileNameSuffix = null, subfolder = null, captureLabel = null), saveJobHost(release, ::report), kept).run()
            }
            try {
                (if (format.includesJpeg) writer else dngWriter).execute(job)
            } catch (_: RejectedExecutionException) {
                job.cancelBeforeRun()
                if (format.includesJpeg) endJpegProcessing()
                throw java.io.IOException("the save queue is full")
            }
        }

        onState("${photo.megapixels} MP • ASKING FOR ROOT")
        Thread({
            val force = ForcedMode(java.io.File(context.noBackupFilesDir, "forced-mode"))
            var stopped = false; var armed = false
            val outcome = runCatching {
                val phone = force.check()
                force.arm(phone); armed = true
                val closed = java.util.concurrent.CountDownLatch(1)
                cameraHandler.post {
                    if (isCurrent(generation)) {
                        stop(); stopped = true
                        onCaptureEnabled(false)
                        onState("${photo.megapixels} MP • HOLD STILL")
                    }
                    closed.countDown()
                }
                closed.await()
                if (!stopped) throw java.io.IOException("the camera was changed")
                force.force(phone, mode)
                Thread.sleep(ForcedMode.PROVIDER_MS)
                RootedPhoto.take(context, id, photo, shot, burst?.target ?: 1) { image, result ->
                    if (burst != null) collect(burst, image, result) else save(image, result)
                }
            }
            val restored = !armed || runCatching { force.release() }.getOrDefault(false)
            // Restoring restarts the camera provider once more.
            if (armed) Thread.sleep(ForcedMode.PROVIDER_MS)
            outcome.exceptionOrNull()?.let { Log.e(LOG_TAG, "Root photo failed", it) }
            cameraHandler.post {
                hexadecaBusy.set(false)
                if (destroyed) { burst?.views?.forEach(FullSizeFrame::free); return@post }
                // Frames taken before a failure still merge.
                val merge = burst?.takeIf { it.views.size >= 2 }
                val message = when {
                    !restored -> "RESTART THE PHONE • CAMERA SETTING NOT PUT BACK"
                    outcome.isFailure && merge == null -> "${photo.megapixels} MP FAILED • ${outcome.exceptionOrNull()?.message}"
                    else -> null
                }
                // The provider restart closed the camera also when the app did not.
                if (stopped || !running) start() else if (isCurrent(generation)) finishCapture()
                onCaptureEnabled(true)
                if (merge != null) mergeFullSizeBurst(merge) else burst?.views?.forEach(FullSizeFrame::free)
                message?.let(onState)
            }
        }, "rooted-photo-shot").start()
    }

    private fun captureFullSizePhoto(
        photo: DeviceLensProfiles.Photo, captureAlreadyStarted: Boolean, outputFormat: CaptureFormat, orientation: Int
    ) {
        if (!captureAlreadyStarted && captureInProgress.get()) return
        if (pendingFrameSaveCount.get() > 0 && fullSizeBurst?.views.isNullOrEmpty()) {
            fullSizeBurst = null
            if (captureAlreadyStarted) finishCapture("SAVING PREVIOUS PHOTO") else onState("SAVING PREVIOUS PHOTO")
            return
        }
        if (!captureAlreadyStarted &&
            !beginCapture(outputFormat, requiredSaveSlots = 1, orientationSnapshot = orientation)) return
        if (photo.rootMode != null) {
            val burst = fullSizeBurst
            fullSizeBurst = null
            captureRootedPhoto(photo, photo.rootMode, burst)
            return
        }
        val device = camera
        val currentSession = session
        val live = livePhoto() != null
        if (device == null || currentSession == null || (photoReader == null && !live) || rawReader == null) {
            finishCapture("CAPTURE ERROR: camera not ready")
            return
        }
        closeAllPendingPairs()
        lostForwardFrames.clear()
        lostRawBufferFrames.clear()
        val captureId = captureSequence.incrementAndGet()
        val generation = lifecycleGeneration
        chainPairedAny = false
        activeBurstPipelined = false
        try {
            val seed = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
            applyCameraControls(seed, applyDynamicCurve = true)
            val manual = seed.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF
            val iso = (if (manual) seed.get(CaptureRequest.SENSOR_SENSITIVITY) else null) ?: lastIso
            val exposureNs = (if (manual) seed.get(CaptureRequest.SENSOR_EXPOSURE_TIME) else null) ?: lastExposureNanos
            if (iso <= 0 || exposureNs <= 0L) {
                finishCapture("CAPTURE ERROR: no exposure yet")
                return
            }
            if (photo.samsungShot && SamsungShot.stopped(context)) {
                finishCapture("${photo.megapixels} MP OFF: IT RESTARTED THIS PHONE")
                return
            }
            val stills = fullSizeBurst?.takeIf { it.inSession && it.views.isEmpty() }?.target ?: 1
            activeFramesRemaining.set(stills)
            cameraCaptureSequenceActive = true
            photoBusy = true
            livePhotoImage = false
            livePhotoBinned = false
            photoLeadPending = 0
            onState("CAPTURING ${photo.megapixels} MP" + if (photo.samsungShot) " • AUTO EXPOSURE" else "")
            cancelCaptureTimeout()
            scheduleCaptureTimeout(captureId, exposureNs / 1_000_000L + FULL_SIZE_PAIR_TIMEOUT_MS)
            rawViewfinder?.expectFrameInterval(exposureNs + 10_000_000_000L)
            bguViewfinder?.expectFrameInterval(exposureNs + 10_000_000_000L)
            val submitted = java.util.concurrent.atomic.AtomicBoolean(false)
            fun live() = isCurrent(generation) && captureId == captureSequence.get() && photoBusy
            fun submit(target: CameraCaptureSession, why: String) {
                if (!live() || !submitted.compareAndSet(false, true)) return
                try {
                    Log.i(LOG_TAG, "Full-size still id=$captureId ($why) iso=$iso ns=$exposureNs")
                    if (!photo.separateSession) target.stopRepeating()
                    val still = fullSizeStill(device, photo, seed, iso, exposureNs, captureId)
                    photoLeadPending = photo.dropFrames
                    repeat(photo.dropFrames) {
                        target.capture(still, object : CameraCaptureSession.CaptureCallback() {
                            // Without its image one less is dropped.
                            override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: CaptureFailure) {
                                if (photoLeadPending > 0) photoLeadPending--
                            }
                        }, cameraHandler)
                    }
                    val callback = captureCallback(generation, captureId)
                    if (stills > 1) {
                        stillChain.begin(callback)
                        // Each paired frame submits the next; frames are copied out before that, so two buffers are enough.
                        stillChain.enqueue(List(stills - 1) { fullSizeStill(device, photo, seed, iso, exposureNs, captureId, it + 2, stills) })
                    }
                    target.capture(still, callback, cameraHandler)
                } catch (failure: Exception) {
                    Log.e(LOG_TAG, "Full-size still failed", failure)
                    finishCapture("CAPTURE ERROR")
                }
            }
            if (live) {
                lockFocusThen(device, currentSession, ::live) { submit(currentSession, "live") }
                return
            }
            if (photo.separateSession) {
                StillAwbRepair.holdForPhoto(lastPreviewSensorTimestamp, nextOfBurst = !fullSizeBurst?.views.isNullOrEmpty())
                if (photo.samsungShot) {
                    openSamsungShot(device, photo, ::live) { submit(it, "Samsung session") }
                    return
                }
                openPhotoSession(device, photo, ::live, { submit(it, "photo session") },
                    afMode = seed.get(CaptureRequest.CONTROL_AF_MODE)
                        ?: CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                return
            }
            val companion = companionReader
            if (companion == null || !photo.vivoStill) {
                submit(currentSession, "no companion")
                return
            }
            val decision = decisionFrame(device, photo, seed, companion.surface)
            currentSession.setRepeatingRequest(decision, object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) =
                    submit(s, "decision seen")
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: CaptureFailure) =
                    submit(s, "decision failed ${failure.reason}")
            }, cameraHandler)
            // A missing answer still takes the still.
            cameraHandler.postDelayed({ submit(currentSession, "decision timeout") }, FULL_SIZE_DECISION_TIMEOUT_MS)
        } catch (failure: Exception) {
            Log.e(LOG_TAG, "Full-size capture failed", failure)
            finishCapture("CAPTURE ERROR")
        }
    }

    private fun applyFullSizeKeys(builder: CaptureRequest.Builder, profile: VendorKeyProfile, label: String) {
        val chars = vendorKeyCharacteristics ?: return
        // Samsung's keys go on the logical request, as in rawr.
        val physicalId = activePhysicalCameraId.takeIf { photoStream?.logicalKeys != true }
        val report = VendorKeyApply.applyRequestKeys(builder, profile, chars, physicalId) { Log.i(LOG_TAG, it) }
        Log.i(LOG_TAG, "Full-size $label keys applied=${report.applied} skipped=${report.skipped}")
    }

    private fun decisionFrame(
        device: CameraDevice, photo: DeviceLensProfiles.Photo, seed: CaptureRequest.Builder, companion: Surface
    ): CaptureRequest = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
        addTarget(companion)
        applyCameraControls(this)
        val exposure = lastExposureNanos.takeIf { it > 0L } ?: 33_333_333L
        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
        set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure)
        set(CaptureRequest.SENSOR_SENSITIVITY,
            LapisRootSession.isoRange(characteristics)?.lower ?: 100)
        set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exposure, 33_333_333L))
        // Stills over ~1/10 s come back binned without the widest range here.
        characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.filter { it.upper <= 30 }?.maxByOrNull { it.upper - it.lower }
            ?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
        seed.get(CaptureRequest.CONTROL_AF_MODE)?.let { set(CaptureRequest.CONTROL_AF_MODE, it) }
        applyFullSizeKeys(this, photo.scoped(VendorKeyScope.REQUEST), "decision")
    }.build()

    /** Built fresh: vivo's provider crashes on stills that copy the preview's statistics and map entries. */
    /**
     * Focus lock before the live full-size still (X200 Ultra H lenses): AF trigger START on a viewfinder-shaped request, then
     * wait for a locked AF state before the still; the still holds that lock (AUTO + IDLE) and
     * the viewfinder gets a CANCEL afterwards so continuous AF resumes. Without it the still
     * went out with whatever the continuous scan was doing (lens can be moving at exposure).
     * Skipped for manual focus, a tap-held point (already locked) or fixed-focus lenses;
     * any failure or 1.5 s without a lock shoots anyway. Afterwards the viewfinder holds the locked
     * distance for a few frames ([postStillFocusHold]) instead of hunting from infinity.
     */
    private fun lockFocusThen(device: CameraDevice, target: CameraCaptureSession, live: () -> Boolean, then: () -> Unit) {
        liveStillFocusLocked = false
        val afModes = characteristics?.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)
        val surface = singleShotTarget()
        // Continuous lenses lock their running scan; AUTO-only lenses run one sweep. A mode the
        // lens lacks would be coerced to OFF, where START never locks (1.5 s lost per shot).
        val lockMode = PhotoAutoFocus.idleMode(afModes).takeIf {
            it == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE || it == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO ||
                it == CaptureRequest.CONTROL_AF_MODE_AUTO || it == CaptureRequest.CONTROL_AF_MODE_MACRO
        }
        if (selectedFocusDistanceDiopters != null || afRegion != null || heldAfRegion != null || surface == null ||
            lockMode == null) { then(); return }
        val started = SystemClock.elapsedRealtime()
        var finished = false
        fun request(trigger: Int) = createSensorRequest(device, CameraDevice.TEMPLATE_PREVIEW).apply {
            addTarget(surface)
            applyCameraControls(this)
            applyPhysical3a(this)
            set(CaptureRequest.CONTROL_AF_MODE, lockMode)
            set(CaptureRequest.CONTROL_AF_TRIGGER, trigger)
        }.build()
        fun done(locked: Boolean, why: String) {
            if (finished) return
            finished = true
            liveStillFocusLocked = locked
            Log.i(LOG_TAG, "Live full-size focus lock: $why in ${SystemClock.elapsedRealtime() - started} ms")
            if (!live()) return
            // The locked distance, read before the still switches the sensor mode.
            val distance = latestPreviewResult?.let { r ->
                physicalCaptureResult(r, activePhysicalCameraId)?.get(CaptureResult.LENS_FOCUS_DISTANCE)
                    ?: r.get(CaptureResult.LENS_FOCUS_DISTANCE)
            }?.takeIf { locked && it.isFinite() && manualSensorUsable() }
            then()
            liveStillFocusLocked = false
            // The fresh viewfinder request after the still (photoBusy ends) picks the hold up.
            postStillFocusHold = distance
            postStillHoldFrames = POST_STILL_HOLD_FRAMES
            if (distance == null && locked) cameraHandler.post {
                // No usable distance: release the lock so continuous AF resumes.
                runCatching { target.capture(request(CaptureRequest.CONTROL_AF_TRIGGER_CANCEL), null, cameraHandler) }
            }
        }
        val callback = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                if (finished || !live()) return
                when (result.get(CaptureResult.CONTROL_AF_STATE)) {
                    CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED -> done(true, "locked")
                    CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED -> done(true, "locked (not focused)")
                    else -> if (SystemClock.elapsedRealtime() - started > 1500) done(false, "timed out")
                        else runCatching { s.capture(request(CaptureRequest.CONTROL_AF_TRIGGER_IDLE), this, cameraHandler) }
                            .onFailure { done(false, "poll failed: ${it.message}") }
                }
            }
            override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: CaptureFailure) =
                done(false, "trigger failed (${failure.reason})")
        }
        try {
            target.capture(request(CaptureRequest.CONTROL_AF_TRIGGER_START), callback, cameraHandler)
        } catch (failure: Exception) {
            done(false, "trigger refused: ${failure.message}")
        }
        cameraHandler.postDelayed({ done(false, "no result") }, 2000)
    }

    private fun fullSizeStill(
        device: CameraDevice, photo: DeviceLensProfiles.Photo, seed: CaptureRequest.Builder,
        iso: Int, exposureNs: Long, captureId: Int, frame: Int = 1, frames: Int = 1
    ): CaptureRequest = if (photo.samsungShot) samsungRequest(device, photo, CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
        checkNotNull(samsungStreams).still.forEach(::addTarget)
        setTag(CaptureTag(captureId, frame, frames))
        applyFullSizeKeys(this, SamsungShot.still, "Samsung still")
    }.build() else createSensorRequest(device,
        if (photo.previewRequests && photo.separateSession) CameraDevice.TEMPLATE_PREVIEW
        else OisIntentPolicy.stillTemplate(hiddenOisRecentres())).apply {
        addTarget(checkNotNull(photoReader ?: rawReader).surface)
        // rawr includePreview=false on OPPO: the still fills the photo stream only.
        if (!photo.separateSession && photo.vivoStill) addTarget(checkNotNull(rawReader).surface)
        if (photo.preview?.videoEncode == true) photoPreviewReader?.let { addTarget(it.surface) }
        if (photo.jpegBeside) checkNotNull(jpegBeside).surfaces.forEach(::addTarget)
        setTag(CaptureTag(captureId, frame, frames))
        val minimumFrame = if (photo.separateSession && photo.width.toLong() * photo.height > 100_000_000L) 142_857_143L
            else maxOf(33_333_333L, photo.minFrameNs)
        set(CaptureRequest.CONTROL_CAPTURE_INTENT,
            if (photo.previewRequests && photo.separateSession) CaptureRequest.CONTROL_CAPTURE_INTENT_PREVIEW
            else stillCaptureIntent())
        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
        set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
        set(CaptureRequest.SENSOR_SENSITIVITY, iso)
        set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exposureNs, minimumFrame))
        // Flash: this still is always manual-exposure (AE OFF frozen pair, flash-metered by the
        // precapture when one ran), so a wanted flash fires unmetered SINGLE per FlashStillPolicy
        // — the same resolution applyStillFlash gives forward stills. Without this the flash
        // tile metered a precapture and the full-size still never fired it (F7 H1x, 2026-12-13).
        set(CaptureRequest.FLASH_MODE, resolveStillFlashModeForRequest(manualExposure = true))
        applyOppoShadingMode(this)
        seed.get(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE)?.let { mode ->
            set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, mode)
            activePhysicalCameraId?.takeIf { physicalOisRoute }?.let { id ->
                runCatching { setPhysicalCameraKey(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, mode, id) }
            }
        }
        val manualFocus = selectedFocusDistanceDiopters
        if (livePhoto() != null) {
            // PhotonVidCam's still: AF held where the running preview left it, 30 fps range.
            characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                ?.firstOrNull { it.lower == 30 && it.upper == 30 }?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            if (manualFocus != null) {
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                set(CaptureRequest.LENS_FOCUS_DISTANCE, manualFocus)
            } else {
                // Samsung: a mode change on the still itself may move the lens; keep the locked mode.
                val mode = coerceAfMode(seed.get(CaptureRequest.CONTROL_AF_MODE)
                    ?.takeIf { photo.holdFocus && liveStillFocusLocked } ?: CaptureRequest.CONTROL_AF_MODE_AUTO)
                set(CaptureRequest.CONTROL_AF_MODE, mode)
                // After a tap the preview is in AUTO already and holds; a cancel would drop that.
                // After lockFocusThen the lens is locked where the scan ended: IDLE keeps it there.
                if (liveStillFocusLocked) {
                    set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
                } else if (mode == CaptureRequest.CONTROL_AF_MODE_AUTO && seed.get(CaptureRequest.CONTROL_AF_MODE) != mode) {
                    set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_CANCEL)
                }
                (afRegion ?: heldAfRegion)?.let { set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
            }
        } else if (photo.separateSession) {
            // Hold the distance AF converged to inside this session (row-mode calibration).
            // If it never converged, let the still AF in this sensor mode (seed mode + trigger)
            // rather than forcing a carried-over dioptre value; manual focus holds as before.
            val converged = photoSessionFocusDistance
            val seedAf = seed.get(CaptureRequest.CONTROL_AF_MODE)
            if (selectedFocusDistanceDiopters == null && photo.jpegBeside) {
                JpegBeside.keepFocusing(this)
                (afRegion ?: heldAfRegion)?.let { set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
            } else if (selectedFocusDistanceDiopters == null && converged != null && converged.isFinite()) {
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
                set(CaptureRequest.LENS_FOCUS_DISTANCE, converged)
            } else if (selectedFocusDistanceDiopters == null && seedAf != null &&
                seedAf != CaptureRequest.CONTROL_AF_MODE_OFF) {
                set(CaptureRequest.CONTROL_AF_MODE, coerceAfMode(seedAf))
                set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START)
                (afRegion ?: heldAfRegion)?.let { set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
            } else {
                holdViewfinderFocus(this)
            }
        } else {
            seed.get(CaptureRequest.CONTROL_AF_MODE)?.let { set(CaptureRequest.CONTROL_AF_MODE, it) }
            (afRegion ?: heldAfRegion)?.let { set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
            manualFocus?.let { set(CaptureRequest.LENS_FOCUS_DISTANCE, it) }
        }
        if (photo.maxResolution && Build.VERSION.SDK_INT >= 31) {
            set(CaptureRequest.SENSOR_PIXEL_MODE, CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
            // Measured on the normal pixel grid; this photo counts on the large one.
            set(CaptureRequest.CONTROL_AF_REGIONS, null)
        }
        val own = vendorKeys(selectedCameraId)
        slowPhotoRange(own, photo)?.let { range ->
            set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, range)
            set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exposureNs, minimumFrame, 1_000_000_000L / range.upper))
        }
        val keys = fullSizeVendorKeys(own).mergedWith(photo.scoped(VendorKeyScope.REQUEST))
        // Only the in-session route is vivo's own still pipeline and needs its per-still ids.
        applyFullSizeKeys(this, if (!photo.vivoIds && (photo.separateSession || !photo.vivoStill)) keys
            else keys.mergedWith(VivoCameraGate.stillKeys(System.currentTimeMillis())), "still")
    }.build()

    /**
     * A lens whose session runs slowly for its full-size mode (Xiaomi 15 ultra-wide, 10 fps): the still names the same rate.
     * It is a session key, so another rate on the still makes Android rebuild the session in the middle of the photo.
     */
    private fun slowPhotoRange(keys: VendorKeyProfile, photo: DeviceLensProfiles.Photo): Range<Int>? {
        val fps = if (photo.separateSession) photo.slowFps else keys.rawPreviewFps
        if (fps !in 1..15) return null
        val ranges = characteristics?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
        return keys.copy(rawPreviewFps = fps).rawPreviewRange(ranges.map { it.lower..it.upper })?.let { Range(it.first, it.last) }
    }

    /** A fresh session has no AF history: keep the lens where the viewfinder had it. */
    private fun holdViewfinderFocus(builder: CaptureRequest.Builder) {
        viewfinderFocusDistance()?.let {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, it)
        }
    }

    private fun viewfinderFocusDistance(): Float? {
        val preview = latestPreviewResult
        return (selectedFocusDistanceDiopters
            ?: preview?.let { physicalCaptureResult(it, activePhysicalCameraId) }?.get(CaptureResult.LENS_FOCUS_DISTANCE)
            ?: preview?.get(CaptureResult.LENS_FOCUS_DISTANCE))
            ?.takeIf { it.isFinite() && manualSensorUsable() }
    }

    /** The template as it comes, with the photo's keys: exposure and focus stay the phone's own, see [SamsungShot]. */
    private fun samsungRequest(device: CameraDevice, photo: DeviceLensProfiles.Photo, template: Int): CaptureRequest.Builder =
        device.createCaptureRequest(template).apply {
            if (exposureCompensation != 0) set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, exposureCompensation)
            (afRegion ?: heldAfRegion)?.let { set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
            applyFullSizeKeys(this, photo.scoped(VendorKeyScope.REQUEST), "Samsung")
        }

    /** [SamsungShot]: preview for a moment, then it stops, then [ready] takes the photo. */
    private fun openSamsungShot(
        device: CameraDevice, photo: DeviceLensProfiles.Photo, live: () -> Boolean, ready: (CameraCaptureSession) -> Unit
    ) {
        samsungStreams?.close()
        val streams = SamsungShot.Streams(photo, checkNotNull(photoReader).surface, cameraHandler).also { samsungStreams = it }
        val (parameters, report) = VendorKeyApply.buildSessionParameters(device, photo.scoped(VendorKeyScope.SESSION),
            checkNotNull(vendorKeyCharacteristics), log = { Log.i(LOG_TAG, it) })
        if (parameters == null || report.skipped.isNotEmpty()) {
            finishCapture("${photo.megapixels} MP KEYS REFUSED")
            return
        }
        SamsungShot.begin(context)
        val callback = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(configured: CameraCaptureSession) {
                if (!live()) {
                    configured.close()
                    return
                }
                session = configured
                fun step(delayMs: Long, body: () -> Unit) {
                    cameraHandler.postDelayed({
                        if (session === configured && live()) try { body() } catch (failure: Exception) {
                            Log.e(LOG_TAG, "Samsung photo session failed", failure)
                            finishCapture("CAPTURE ERROR")
                        }
                    }, delayMs)
                }
                step(0L) {
                    configured.setRepeatingRequest(samsungRequest(device, photo, CameraDevice.TEMPLATE_PREVIEW)
                        .apply { streams.preview.forEach(::addTarget) }.build(), null, cameraHandler)
                    step(SamsungShot.WARM_MS) {
                        configured.stopRepeating()
                        step(SamsungShot.REST_MS) { ready(configured) }
                    }
                }
            }
            override fun onConfigureFailed(failed: CameraCaptureSession) {
                if (live()) finishCapture("${photo.megapixels} MP SESSION REFUSED")
            }
        }
        photoSessionOpen = true
        session?.let(::closeSessionQuietly)
        session = null
        refreshCaptureAvailability()
        device.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, streams.outputs, cameraExecutor, callback)
            .apply { setSessionParameters(parameters) })
    }

    private fun openPhotoSession(
        device: CameraDevice, photo: DeviceLensProfiles.Photo, live: () -> Boolean, ready: (CameraCaptureSession) -> Unit,
        afMode: Int = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
    ) {
        val held = if (photo.holdFocus) viewfinderFocusDistance() else null
        photoSessionFocusDistance = held
        var restingFrames = 0
        val outputs = mutableListOf(boundOutput(checkNotNull(photoReader).surface, photo.useCase).also {
            if (photo.maxResolution && Build.VERSION.SDK_INT >= 31) it.addSensorPixelModeUsed(CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
        })
        val preview = photo.preview?.let { spec ->
            (photoPreviewReader ?: drainedReader(spec).also { photoPreviewReader = it }).surface.also {
                // vivo's streamsUsage names the outputs by place, the preview first.
                outputs.add(if (photo.jpegBeside) 0 else outputs.size, boundOutput(it, spec.useCase))
            }
        }
        if (photo.jpegBeside) {
            val raw = checkNotNull(rawReader)
            outputs += (jpegBeside ?: JpegBeside(photo, raw.width, raw.height, cameraHandler).also { jpegBeside = it }).surfaces.map { boundOutput(it, 0L) }
        }
        photo.idleStream?.takeIf { preview == null }?.let { spec ->
            outputs += boundOutput((photoPreviewReader ?: drainedReader(spec).also { photoPreviewReader = it }).surface, spec.useCase)
        }
        val started = SystemClock.elapsedRealtime()
        // The HAL picks the sensor mode when the streams are configured.
        val sessionParameters = vendorKeyCharacteristics?.let { chars ->
            val (params, report) = VendorKeyApply.buildSessionParameters(device,
                fullSizeVendorKeys(vendorKeys(selectedCameraId)).mergedWith(photo.scoped(VendorKeyScope.SESSION))
                    .let { if (photo.slowFps == 0) it else it.copy(rawPreviewFps = photo.slowFps) }, chars,
                log = { Log.i(LOG_TAG, it) },
                template = if (photo.previewRequests) CameraDevice.TEMPLATE_PREVIEW else CameraDevice.TEMPLATE_STILL_CAPTURE)
            Log.i(LOG_TAG, "Photo session keys applied=${report.applied} skipped=${report.skipped}")
            params
        }
        val requestedMode = photo.sessionMode.takeIf { it >= VendorSessionAttempt.VENDOR_START }
            ?: SessionConfiguration.SESSION_REGULAR
        fun configuration(mode: Int): SessionConfiguration = SessionConfiguration(mode, outputs, cameraExecutor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(configured: CameraCaptureSession) {
                    if (!live()) {
                        configured.close()
                        return
                    }
                    session = configured
                    Log.i(LOG_TAG, "Photo session configured in ${SystemClock.elapsedRealtime() - started} ms")
                    if (preview == null) {
                        if (photo.settleMs > 0L) cameraHandler.postDelayed({ if (session === configured) ready(configured) }, photo.settleMs)
                        else ready(configured)
                        return
                    }
                    try {
                        val request = createSensorRequest(device, CameraDevice.TEMPLATE_PREVIEW).apply {
                            addTarget(preview)
                            // Converge AF in this session's sensor mode instead of holding the
                            // viewfinder's dioptre value across the teardown: the actuator is
                            // re-homed on reconfigure and a binned-mode distance lands wrong in
                            // the full-res mode (lens moving at exposure, F7 2026-12-13).
                            // Manual focus keeps its distance; the still then holds whichever
                            // distance this session converges to (or the manual one).
                            val manual = selectedFocusDistanceDiopters ?: held
                            if (manual != null) {
                                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                                set(CaptureRequest.LENS_FOCUS_DISTANCE, manual)
                            } else {
                                set(CaptureRequest.CONTROL_AF_MODE, coerceAfMode(afMode))
                                // A trigger in a repeating request is a new trigger every frame: AUTO
                                // restarts its sweep each frame and never locks. Repeat IDLE; START once.
                                set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
                                (afRegion ?: heldAfRegion)?.let { set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(it)) }
                            }
                            slowPhotoRange(vendorKeys(selectedCameraId), photo)?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                            applyFullSizeKeys(this, photo.previewProfile(), "photo preview")
                            if (photo.jpegBeside) {
                                JpegBeside.lowIsoPreview(this, vendorKeyCharacteristics)
                                if (manual == null) JpegBeside.keepFocusing(this)
                            }
                        }
                        val sessionAfMode = request.get(CaptureRequest.CONTROL_AF_MODE)
                        val oneShotStart = sessionAfMode == CaptureRequest.CONTROL_AF_MODE_AUTO ||
                            sessionAfMode == CaptureRequest.CONTROL_AF_MODE_MACRO
                        val startRequest = if (oneShotStart) request.apply {
                            set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START)
                        }.build() else null
                        request.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
                        val callback = object : CameraCaptureSession.CaptureCallback() {
                            override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                                val lens = result.get(CaptureResult.LENS_STATE)
                                if (photo.jpegBeside) {
                                    // No distance is kept: the still leaves autofocus on too.
                                    restingFrames = if (JpegBeside.ready(result, vendorKeyCharacteristics)) restingFrames + 1 else 0
                                    if (restingFrames == JpegBeside.READY_FRAMES) {
                                        Log.i(LOG_TAG, "Photo session in focus fd=${result.get(CaptureResult.LENS_FOCUS_DISTANCE)} after " +
                                            "${SystemClock.elapsedRealtime() - started} ms")
                                        ready(configured)
                                    }
                                    return
                                }
                                if (held != null) {
                                    // The still repeats this request's focus, so it commands no move of its own.
                                    restingFrames = if (lens == CameraMetadata.LENS_STATE_STATIONARY) restingFrames + 1 else 0
                                    if (restingFrames == HELD_FOCUS_RESTING_FRAMES) {
                                        Log.i(LOG_TAG, "Photo session lens rests fd=$held after " +
                                            "${SystemClock.elapsedRealtime() - started} ms")
                                        ready(configured)
                                    }
                                    return
                                }
                                result.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { photoSessionFocusDistance = it }
                                val state = result.get(CaptureResult.CONTROL_AF_STATE)
                                if (state == CameraMetadata.CONTROL_AF_STATE_PASSIVE_FOCUSED ||
                                    state == CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED) {
                                    Log.i(LOG_TAG, "Photo session AF converged fd=$photoSessionFocusDistance state=$state")
                                    ready(configured)
                                }
                            }
                        }
                        configured.setRepeatingRequest(request.build(), callback, cameraHandler)
                        startRequest?.let { configured.capture(it, callback, cameraHandler) }
                    } catch (failure: Exception) {
                        Log.e(LOG_TAG, "Photo session preview failed", failure)
                        finishCapture("${photo.megapixels} MP PREVIEW REFUSED")
                        return
                    }
                    cameraHandler.postDelayed({ if (session === configured) ready(configured) }, photo.settleMs)
                }

                override fun onConfigureFailed(failed: CameraCaptureSession) {
                    if (!live()) return
                    if (mode != SessionConfiguration.SESSION_REGULAR) {
                        // A vendor mode the HAL refuses: same outputs and keys in a regular session.
                        Log.w(LOG_TAG, "Photo session mode $mode refused; retrying regular")
                        try {
                            device.createCaptureSession(configuration(SessionConfiguration.SESSION_REGULAR))
                        } catch (failure: Exception) {
                            Log.e(LOG_TAG, "Photo session retry failed", failure)
                            finishCapture("${photo.megapixels} MP SESSION REFUSED")
                        }
                        return
                    }
                    finishCapture("${photo.megapixels} MP SESSION REFUSED")
                }
            }).apply { sessionParameters?.let(::setSessionParameters) }
        photoSessionOpen = true
        session?.let(::closeSessionQuietly)
        session = null
        refreshCaptureAvailability()
        if (requestedMode != SessionConfiguration.SESSION_REGULAR) Log.i(LOG_TAG, "Photo session operating mode $requestedMode")
        device.createCaptureSession(configuration(requestedMode))
    }

    /** Back to the viewfinder after a full-size still, whatever its outcome. */
    private fun endFullSizePhoto() {
        if (!photoBusy) return
        photoBusy = false
        samsungStreams?.let { streams ->
            samsungStreams = null
            SamsungShot.end(context)
            // The session closes first.
            cameraHandler.postDelayed(streams::close, 1000L)
        }
        // A frame of a one-session burst was lost: merge what arrived.
        fullSizeBurst?.takeIf { it.inSession }?.let { abortFullSizeBurst(it, "FULL-SIZE BURST ENDED EARLY") }
        val restore = photoSessionOpen
        photoSessionOpen = false
        photoSessionFocusDistance = null
        if (!running || destroyed) return
        if (!restore && (!livePhotoImage || livePhotoBinned) &&
            refuseLivePhoto(if (livePhotoBinned) "sensor stayed binned" else "no image")) {
            ladder.reset()
            cameraHandler.post { restartCameraForConfigurationChange() }
            return
        }
        // finishCapture may run inside a capture callback of the session being replaced.
        val generation = lifecycleGeneration
        if (!restore) {
            cameraHandler.post { if (isCurrent(generation)) updateRepeatingRequest() }
            return
        }
        session?.let { closeSessionQuietly(it, flush = photoStream?.plainPreview == true) }
        session = null
        cameraHandler.post {
            val device = camera
            val reader = rawReader
            if (!isCurrent(generation) || device == null || reader == null) return@post
            rawStreamImages = 0
            lastRawImageReceivedMs = SystemClock.elapsedRealtime()
            companionTargeted = companionReader != null
            configuringSessionGeneration = generation
            try {
                synchronized(cameraStateLock) { createPerformanceSession(device, previewSurface, reader.surface, generation) }
            } catch (failure: Exception) {
                Log.w(LOG_TAG, "Viewfinder session did not come back", failure)
                configuringSessionGeneration = null
                restartCameraForConfigurationChange()
            }
        }
    }

    internal fun setRawReaderUsage(mode: RawReaderUsage.Mode) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setRawReaderUsage(mode) }
            return
        }
        RawReaderUsage.setMode(context, mode)
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    internal fun setPackageSpoof(name: String) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setPackageSpoof(name) }
            return
        }
        PackageSpoof.setPackageName(context, name)
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    internal fun setVivoGateMode(mode: VivoCameraGate.Mode) {
        if (!isOnCameraThread()) {
            cameraHandler.post { setVivoGateMode(mode) }
            return
        }
        VivoCameraGate.setMode(context, mode)
        ladder.reset()
        restartCameraForConfigurationChange()
    }

    private fun customRawReaderSize(): Size? {
        // A known phone's full-size route replaces the plain reader.
        if (photoControlsBeforeVideo != null || lapisSessionSpec != null || photoLens() != null) return null
        val size = SessionStreamSelection.parseRawSizePreference(customRawReaderSizeSetting()) ?: return null
        return Size(size.width, size.height)
    }

    private fun xiaomiRaw50Size(
        characteristics: CameraCharacteristics,
        map: android.hardware.camera2.params.StreamConfigurationMap
    ): Size? = when {
        photoControlsBeforeVideo != null -> null
        // A profile H lens (e.g. POCO F7 H1x) owns its full-size route; the toggle's still-only
        // session must not also claim the reader while that lens is open.
        photoLens() != null -> null
        XiaomiUltraRaw50.enabled(context) -> XiaomiUltraRaw50.size(characteristics, map)
        QualcommQuadRes.enabled(context) -> QualcommQuadRes.size(characteristics, map).also {
            Log.i(LOG_TAG, "Quad Res lens $selectedCameraId: size=${it ?: "none (normal session)"} " +
                "modes=[${OppoNativeFullRes.describeTable(characteristics)}]")
            if (it == null) cameraHandler.post { onState("50 MP RAW UNAVAILABLE ON THIS LENS") }
        }
        // OPPO/OnePlus/realme NoRemosaic full-size RAW reuses the Xiaomi full-size reader path.
        OppoNativeFullRes.enabled(context) &&
            OppoNativeFullRes.mode(selectedCameraId, characteristics).let { m ->
                m >= 0 && !OppoNativeFullRes.hung(context, selectedCameraId, m).also { hung ->
                    if (hung) {
                        Log.i(LOG_TAG, "Full-res lens $selectedCameraId: mode $m hung the HAL before; normal session")
                        cameraHandler.post { onState("50 MP RAW UNAVAILABLE ON THIS LENS") }
                    }
                }
            } -> {
            val size = OppoNativeFullRes.size(characteristics, map)
            Log.i(LOG_TAG, "Full-res lens $selectedCameraId: mode=${OppoNativeFullRes.mode(selectedCameraId, characteristics)} " +
                "size=$size modes=[${OppoNativeFullRes.describeTable(characteristics)}]")
            size
        }
        else -> null
    }

    private fun rawOutputSizes(
        characteristics: CameraCharacteristics,
        map: android.hardware.camera2.params.StreamConfigurationMap,
        format: Int
    ): List<Size> {
        val advertised = map.getOutputSizes(format)?.toList().orEmpty()
        if (advertised.isNotEmpty() || format != android.graphics.ImageFormat.RAW_SENSOR) {
            return advertised
        }
        return listOfNotNull(SamsungRawCompatibility.trialSize(characteristics, map))
    }

    /** All non-empty splits, since Camera2 IDs themselves are arbitrary strings. */
    private fun cameraRouteParts(cameraId: String): Sequence<Pair<String, String>> = sequence {
        cameraId.forEachIndexed { index, separator ->
            if (separator != '/' && separator != '-') return@forEachIndexed
            val logicalId = cameraId.substring(0, index)
            val physicalId = cameraId.substring(index + 1)
            if (logicalId.isNotBlank() && physicalId.isNotBlank()) yield(logicalId to physicalId)
        }
    }

    private fun cachedCameraRoute(cameraId: String): CameraRoute? =
        cameraRouteCache.get(cameraId)

    /**
     * Vendor session keys on a bare sensor ID (sensor-mode numbers above all) are
     * that sensor's own: a logical parent reads them against its main sensor. Open
     * the sensor itself, as rawr does. Composite IDs keep their explicit parent, except
     * for full-size RAW on the Xiaomi Ultras.
     */
    private fun sensorModeRoute(route: CameraRoute): CameraRoute {
        val sensorId = route.physicalCameraId
        if (sensorId == null || sensorId in ladder.unopenableOpenIds) return route
        // 14 Ultra logcats: full-size RAW bound to a sensor of logical camera 0 kills the HAL on the
        // first preview frame; the lenses opened directly run.
        val fullSize = photoControlsBeforeVideo == null && (XiaomiUltraRaw50.enabled(context) ||
            OppoNativeFullRes.enabled(context) || QualcommQuadRes.enabled(context) || photoLens() != null ||
            customRawReaderSize()?.let { it.width.toLong() * it.height >= 47_000_000L } == true)
        val composite = sensorId != route.identity
        if (composite && !(fullSize && (XiaomiUltraRaw50.supported() || OppoNativeFullRes.supported()))) return route
        val ownKeys = !physicalCameraCompatibilityEnabled() &&
            runCatching { vendorKeys(route.identity).sessionEntries() }.getOrDefault(emptyList()).isNotEmpty()
        if (!fullSize && !ownKeys) return route
        val direct = if (composite) directRawCharacteristics(sensorId) ?: return route else route.characteristics
        Log.i(LOG_TAG, "Full-size RAW or vendor session keys on $sensorId: opening it directly, not through ${route.openCameraId}")
        return CameraRoute(route.identity, sensorId, null, direct)
    }

    private fun resolveAvailableOpenCameraId(cameraId: String): String? {
        val route = cachedCameraRoute(cameraId) ?: return null
        return route.openCameraId.takeUnless { it in ladder.unopenableOpenIds }
            ?: resolveDirectPhysicalFallback(route)?.openCameraId
    }

    /**
     * Retry the same sensor directly if it is independently listed. For vendor
     * composites, also allow a direct trial of an unlisted, unadvertised sensor.
     */
    private fun resolveDirectPhysicalFallback(route: CameraRoute): CameraRoute? {
        val physicalId = route.physicalCameraId ?: return null
        if (physicalId == route.openCameraId || physicalId in ladder.unopenableOpenIds) return null
        val independentlyOpenable = runCatching { physicalId in cameraManager.cameraIdList }.getOrDefault(false)
        if (!independentlyOpenable && runCatching {
                physicalId in cameraManager.getCameraCharacteristics(route.openCameraId).physicalCameraIds
            }.getOrDefault(false)
        ) return null
        val direct = directRawCharacteristics(physicalId) ?: return null
        if (direct.physicalCameraIds.any { it != physicalId }) return null
        return CameraRoute(route.identity, physicalId, null, direct)
    }

    /**
     * Session stream format for this route: the opted-in packed format when
     * the map lists it, else `RAW_SENSOR`. Stale choices log once and behave
     * exactly like auto.
     */
    private fun effectiveRawFormat(
        cameraId: String?,
        map: android.hardware.camera2.params.StreamConfigurationMap
    ): Int {
        if (lapisSessionSpec != null && cameraId == "0") return android.graphics.ImageFormat.RAW_SENSOR
        val available = listOf(
            android.graphics.ImageFormat.RAW_SENSOR,
            android.graphics.ImageFormat.RAW10,
            android.graphics.ImageFormat.RAW12,
            IMAGE_FORMAT_RAW14
        ).filter { format ->
            runCatching { map.getOutputSizes(format)?.isNotEmpty() == true }.getOrDefault(false)
        }.toSet()
        val key = settingsKey(cameraId) ?: cameraId
        val stored = key?.let(rawFormatPreferenceStore::get)
        // OPPO/OnePlus/realme RAW_SENSOR carries a green black offset the
        // metadata does not declare (RMX5011 tele: G p1 65 vs R 58, blk 64 at
        // ISO 6400; OnePlus tele G 91 vs R 33): green cast in VF, stills and
        // video. The same sensors' RAW10 floors are symmetric, so Auto means
        // RAW10 there unless this lens already refused it this process.
        val wanted = stored ?: PackedRawFormat.RAW10.name.takeIf {
            OppoNativeFullRes.family() && android.graphics.ImageFormat.RAW10 in available &&
                key !in oplusPackedRefused
        }
        val resolved = SessionStreamSelection.resolveRawFormatPreference(wanted, available)
        if (resolved != android.graphics.ImageFormat.RAW_SENSOR) {
            Log.i(LOG_TAG, "Packed RAW session format $resolved for $cameraId")
        }
        return resolved
    }

    /**
     * Validated size preference for this route: parsed, then checked
     * against the live stream map so a stale choice degrades to auto
     * instead of wedging the session.
     */
    var onCaptureSurfaceSize: ((Int, Int) -> Unit)? = null

    private fun preferredRawSize(
        cameraId: String?,
        mapSizes: List<SessionStreamSize>
    ): SessionStreamSize? {
        val parsed = SessionStreamSelection.parseRawSizePreference(settingsKey(cameraId)?.let(rawSizePreferenceStore::get))
            ?: return null
        if (mapSizes.none { it == parsed }) {
            Log.i(LOG_TAG, "Ignoring stale RAW size ${parsed.width}x${parsed.height} for $cameraId")
            return null
        }
        return parsed
    }

    private fun opticalMetric(cameraId: String): Float = try {
        val c = cachedCameraRoute(cameraId)?.characteristics ?: return Float.MAX_VALUE
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        val sensorWidth = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width
        if (focal == null || sensorWidth == null || sensorWidth <= 0f) Float.MAX_VALUE else focal / sensorWidth
    } catch (_: Exception) {
        Float.MAX_VALUE
    }

    private fun listedCamera(cameraId: String): LensZoom.Listed {
        val c = cachedCameraRoute(cameraId)?.characteristics
        val focal = c?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        val size = c?.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val pixels = c?.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        return LensZoom.Listed(cameraId,
            if (focal == null || size == null || pixels == null) null
            else listOf(c.get(CameraCharacteristics.LENS_FACING), focal, size, pixels),
            c?.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) == true)
    }

    private fun isFrontCamera(cameraId: String): Boolean =
        cachedCameraRoute(cameraId)?.characteristics?.get(CameraCharacteristics.LENS_FACING) ==
            CameraCharacteristics.LENS_FACING_FRONT

    private fun zoomLabel(cameraId: String?): String {
        if (cameraId == null) return "1×"
        if (isFrontCamera(cameraId)) return "F"
        // 1× is the rear lens nearest a main-camera field of view, never camera ID "0" by
        // assumption and never an ultra-wide just because no main lens is selected.
        val rear = rawCameraIds.filter { !isFrontCamera(it) }.map(::opticalMetric)
        return LensZoom.display(opticalMetric(cameraId), rear, LensZoom.focalLabels(context))
    }

    /** Label for main camera "0" scaled by an in-sensor [crop], in the user's switcher style. */
    private fun mainLabel(crop: Float = 1f): String {
        val rear = rawCameraIds.filter { !isFrontCamera(it) }.map(::opticalMetric)
        return if (crop == 1f) zoomLabel("0") else LensZoom.display(opticalMetric("0"), rear, LensZoom.focalLabels(context), crop)
    }

    private fun cameraAccessReason(failure: CameraAccessException): String = when (failure.reason) {
        CameraAccessException.CAMERA_DISABLED -> "disabled by device policy"
        CameraAccessException.CAMERA_DISCONNECTED -> "camera disconnected"
        CameraAccessException.CAMERA_ERROR -> "camera service error"
        CameraAccessException.CAMERA_IN_USE -> "camera is in use"
        CameraAccessException.MAX_CAMERAS_IN_USE -> "too many cameras are open"
        else -> failure.message ?: "camera unavailable"
    }

    /** SurfaceView: the camera supplies the buffer transform and the view scales the
     *  buffer to its bounds, so there is no matrix to keep; aspect is set per session. */
    @Suppress("UNUSED_PARAMETER")
    private fun configurePreviewTransform(viewWidth: Int, viewHeight: Int) = Unit

    private fun dngOrientation(
        c: CameraCharacteristics?,
        deviceDegrees: Int = deviceOrientationDegrees
    ): Int {
        val sensorDegrees = c?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val frontFacing = c?.get(CameraCharacteristics.LENS_FACING) ==
            CameraCharacteristics.LENS_FACING_FRONT
        return CaptureOrientation.exif(sensorDegrees, deviceDegrees, frontFacing)
    }

    private data class CaptureTag(
        val captureId: Int,
        val frameNumber: Int,
        val frameCount: Int
    )

    companion object {
        /** Longest wait for a shot in progress when the app is left ([stopAfterShot]). */
        private const val SHOT_BEFORE_STOP_MS = 3_000L
        /** Night's own Program profile: neutral (no locks, bias or limits), centre-weighted. */
        private val NIGHT_PROFILE = ProgramAeProfile()
        private const val CAPTURE_TIMEOUT_MS = 8_000L
        /** Exposures a chained still may wait: own + in-flight repeating frames (5x measured). */
        private const val CHAINED_STILL_QUEUE_EXPOSURES = 7L
        /** Preview exposure cap while a long-shutter burst runs. */
        private const val LONG_STILL_PREVIEW_CAP_NS = LongPreviewExposure.CAP_NANOS
        private const val PAIR_TIMEOUT_MS = 5_000L
        /** A tap during a burst may wait this long for its buffers before it is given up. */
        private const val NEXT_PRESS_WAIT_NANOS = 2_000_000_000L
        private const val FULL_SIZE_PAIR_TIMEOUT_MS = 20_000L
        /** Viewfinder frames that keep the locked lens distance after a live full-size still (~0.7 s at 30 fps). */
        private const val POST_STILL_HOLD_FRAMES = 20
        /** Full-size LK-R burst: at most this many stills; a still that does not arrive in this long ends the burst. */
        private const val FULL_SIZE_BURST_MAX = 8
        private const val FULL_SIZE_BURST_STALL_MS = 45_000L
        private const val FULL_SIZE_DECISION_TIMEOUT_MS = 2_000L
        private const val HELD_FOCUS_RESTING_FRAMES = 3
        /** P0 flash precapture: convergence wait ceiling and poll cadence. */
        private const val FLASH_PRECAPTURE_POLL_MS = 100L
        /** Bounds result-waiting RAW images to ~5 at 30 fps so a lagging HAL
         * cannot fill the small ImageReader queue faster than pairing drains it.
         * At maxImages 8 the old 400 ms window held ~12 frames on top of the
         * ring and wedged Mali/Adreno gralloc queues into unlock errors. */
        private const val ZSL_PAIR_TIMEOUT_MS = 150L
        /** In-flight pairing headroom inside ImageReader maxImages: covers the
         * ZSL_PAIR_TIMEOUT_MS window (~5 frames at 30 fps) plus one spare slot,
         * so the ring itself can always fill to its configured capacity. */
        internal const val ZSL_PAIR_WINDOW_SLOTS = 6
        private const val ZSL_SELECTION_WAIT_MS = 120L
        private const val ZSL_RECOVERY_WAIT_MS = 3_000L
        /** Longest wait after the press for a centred LK-R take ([ZslPolicy.centredTakeDelayMs]). */
        private const val ZSL_CENTRED_TAKE_MAX_DELAY_MS = 300L
        /**
         * Empty-take ticks (≈120ms each) before the wait loop escalates to a
         * pure forward burst with top-up ON. ~1s covers one full ring fill at
         * 30 fps, so only a truly non-filling ring escalates — never a merely
         * warming one.
         */
        private const val EMPTY_TOPUP_ESCALATION_TICKS = 8
        /** Transient ZSL outage parking (overflow storm, watchdog miss, isolated
         * repeating failure): failures stay per-shot.
         * Only a rejected stream combination latches the session fallback. */
        private const val ZSL_RETRY_COOLDOWN_MS = 2_000L
        // Configured ZSL ring ceiling. 59 is the deepest full-resolution RAW
        // ring verified on the reference HAL (Xiaomi 25080RABDG/MT6878 at
        // 30 fps, zero failures); the reader hard cap plus
        // SessionStreamSelection.clampZslCapacityForReader shrink the effective ring to whatever the
        // HAL queue fits, so requesting 59 never over-allocates elsewhere.
        private const val MAX_ZSL_FRAMES = 59
        private const val RAW_ZSL_TARGET_FPS = 30
        /** RAW target on every repeating request (RAW viewfinder): the
         * ZSL ring fills at the full requested 30 fps. Raise above 1 only to trade RAW
         * rate for preview smoothness on HALs whose full-resolution RAW readout is slow. */
        /** Longer frames than this keep every RAW: rested ones would come seconds apart. */
        private const val REST_MAX_EXPOSURE_NS = 67_000_000L
        private const val ISP_CURVE_INTERVAL_MS = 200L
        private const val ISP_CURVE_STEP = 0.004f
        private const val RAW_ZSL_REQUEST_PERIOD = 1

        /**
         * Shared gate for the live RAW streams (ZSL ring, histogram-only, ETTR).
         * Queued DNG/JPEG saves deliberately do not appear here: their buffers are
         * pre-allocated and bounded, so a burst development queue must not take the
         * RAW viewfinder down. Only an active forward capture stops the streams.
         */
        internal fun shouldRunRawStream(
            requested: Boolean,
            disabledForSession: Boolean,
            readerReady: Boolean,
            captureActive: Boolean
        ): Boolean = requested && !disabledForSession && readerReady && !captureActive

        /**
         * Bit depth implied by a white level (1023 -> 10, 4095 -> 12,
         * 16383 -> 14, 65535 -> 16); 10 when the key is missing. Shared by
         * the DNG chip's static publish and its dynamic-white updates so
         * both report the same depth for the same level.
         */
        internal fun whiteLevelBitDepth(whiteLevel: Int?): Int =
            whiteLevel?.let { 32 - Integer.numberOfLeadingZeros(it) } ?: 10

        /**
         * Private GPU-reader verdict store (deliberately outside
         * [SettingsBackup.KNOWN_STORES]): GPU-usage starvation is a property
         * of this device's HAL/gralloc, so the verdict must never travel to
         * another device via settings backup.
         */
        private const val VF_GPU_READER_PREFS = "vf_gpu_reader"
        /** Learned again by every version: one unlucky camera error left a Xiaomi 17 Ultra with 16 buffers for good (2026-12-26). */
        private const val READER_CAP_KEY = "raw_reader_max_images_${BuildConfig.VERSION_CODE}"
        private const val STILL_BURST_PREFS = "still_burst"
        private const val STILL_BURST_PIPELINED_REFUSED_KEY = "pipelined_refused"
        private const val VF_GPU_READER_STARVED_KEY = "starved"
        private const val DATA_READER_STARVED_KEY = "data_buffer_starved"
        /**
         * Private ISP preview-request verdict store (deliberately outside
         * [SettingsBackup.KNOWN_STORES]): the 20 fps stall is a property of
         * this device's HAL/ISP, so the verdict must never travel to another
         * device via settings backup.
         */
        private const val ISP_PREVIEW_REQUEST_PREFS = "raw_isp_preview_request"
        /** [TapAfMode] count per lens. */
        private const val TAP_AF_KEY_PREFIX = "tap_af_v1_"
        private const val RAW_ALONE_HANGS_KEY = "raw_alone_hangs_on_close"
        // Re-probe old verdicts: v1 misclassified healthy 24 fps aux streams.
        private const val ISP_PREVIEW_REQUEST_KEY_PREFIX = "needs_preview_request_v3_" // v3: v2 verdicts could be low-light false stalls
        /**
         * RAW frames counted before the ISP frame-rate probe renders its
         * verdict (~1.5 s at full rate, ~2.25 s on a stalled 20 fps stream).
         */
        internal const val ISP_PROBE_FRAMES = 45
        private const val PHYSICAL_CAMERA_COMPATIBILITY_KEY = "physical_camera_compatibility"
        /**
         * 3A remedy state per camera, in the same device-local store: 0
         * unknown, 1..[THREE_A_MAX_TRIALS] RAW+preview trial pending (attempt
         * count), then confirmed or refused.
         */
        private const val THREE_A_PREVIEW_KEY_PREFIX = "needs_preview_3a_v1_"
        /** Per-lens forced ISP preview verdict (same private store, never backed up). */
        private const val ISP_FORCED_PREVIEW_KEY_PREFIX = "forced_isp_preview_v1_"
        private const val ISP_FORCED_CPU_READER = 1
        private const val ISP_FORCED_STILLBORN = 2
        private const val THREE_A_MAX_TRIALS = 2
        private const val THREE_A_CONFIRMED = 10
        private const val THREE_A_REFUSED = 11
        /** Plus the trial number: dead focus seen, the preview stream comes with the lens's next start. */
        private const val THREE_A_NOTED = 20
        /** Dead-3A results needed before the raw-only session is rebuilt. */
        private const val THREE_A_PROBE_SETTLE_MS = 3000L
        /** HAL pixel format for RAW16 sessions (gralloc allocator queries). */
        internal const val HAL_PIXEL_FORMAT_RAW16 = 0x20
        // JPEG development retains large intermediate CPU/GPU buffers, so keep one serialized
        // development worker while allowing five additional retained RAW inputs. DNG-only writes
        // need no such intermediates
        // and must accept the entire configured ZSL selection. The executor queue excludes its
        // running worker, hence MAX_ZSL_FRAMES - 1 queued slots.
        internal const val MAX_IN_FLIGHT_JPEG_SAVES = 6
        private const val MAX_IN_FLIGHT_DNG_SAVES = MAX_ZSL_FRAMES
        private const val MAX_QUEUED_SAVES = MAX_IN_FLIGHT_DNG_SAVES - 1
        /** Parallel DNG-only save workers (see [dngWriter]): plain DNG writes are
         * independent (own DngCreator + MediaStore entry), so a 30-frame burst
         * drains ~2x faster than serially. Sized so workers + queue still cover
         * exactly one in-flight DNG budget and admission stays governed by
         * hasProcessingCapacity(). */
        private const val DNG_WRITER_THREADS = 2
        private const val DNG_WRITER_QUEUE_SLOTS = MAX_IN_FLIGHT_DNG_SAVES - DNG_WRITER_THREADS
        internal const val BURST_FRAME_COUNT = 6
        internal const val RAW_READER_TRANSITION_SLOTS = 2
        /** Transient route-resolution reopen budget (Xiaomi characteristics settle late). */
        private const val OPEN_RETRY_MAX = 3
        private const val OPEN_RETRY_DELAY_MS = 1500L
        private const val CAMERA_SERVICE_LOOK_MS = 700L
        private const val CAMERA_SERVICE_LOOKS = 170   // two minutes
        /** Longer budget for open rejections: a wedged service needs seconds. */
        private const val OPEN_REJECTION_RETRY_MAX = 15
        /** AUTO-AWB results needed before a route's HAL-AWB verdict is persisted. */
        private const val AWB_VERDICT_SETTLE_MS = 3000L
        /** AE-ON results with no ISO/shutter change and no convergence => no HAL AE. */
        private const val AE_VERDICT_FRAMES = 8
        private const val HIDDEN_MANUAL_MAX_MISSES = 12
        /** Floor for fast streams: HAL AE request latency is a few frames, never > 200 ms. */
        private const val AE_VERDICT_MIN_MS = 200L
        private const val OPEN_REJECTION_RETRY_DELAY_MS = 2000L
        private const val LOG_TAG = "RawLensCamera"
        /** LK-R HDR debug bracket, capture order: 5 x 0 EV (F00 = reference), 2 x -2 EV, 1 x +1.5 EV. */
        internal val LKR_HDR_DEBUG_EVS = floatArrayOf(0f, 0f, 0f, 0f, 0f, -3f, -6f, 1.5f)
        /** Smallest debug bracket: 2 x 0 EV (reference + one), 2 x -2 EV, 1 x +1.5 EV. */
        internal const val LKR_HDR_DEBUG_MIN_FRAMES = 5
        /** [LKR_HDR_DEBUG_EVS] shrunk to [count] frames by dropping 0 EV frames (reference stays first). */
        internal fun lkrHdrDebugEvs(count: Int): FloatArray {
            val tail = LKR_HDR_DEBUG_EVS.filter { it != 0f }
            val zeros = (count - tail.size).coerceAtLeast(1)
            return FloatArray(zeros) { 0f } + tail.toFloatArray()
        }
        /** Longest shutter the +EV frame may use (1/8 s handheld), unless the base is longer. */
        private const val LKR_HDR_LONG_CAP_NS = 125_000_000L
        private const val DEBUG_UPDATE_INTERVAL_MS = 200L
        private const val RAW_VF_DEBUG_INTERVAL_MS = 500L
        private const val PREVIEW_METADATA_INTERVAL_MS = 125L
        /** RAW ETTR converges in a few damped steps; ~2 updates/s tracks scene changes. */
        private const val ETTR_UPDATE_INTERVAL_MS = 500L
        /** Metering samples slower than this are logged so sick streams show in logcat. */
        private const val SICK_SAMPLE_LOG_MS = 150L
        /** PROGRAM custom AE tracks RAW mid-tone; cheap samples allow 4 Hz. */
        private const val PROGRAM_UPDATE_INTERVAL_MS = 250L
        /** While the exposure moves or a change awaits its second reading (whole 50 and 60 Hz lamp periods). */
        private const val PROGRAM_MOVING_INTERVAL_MS = 100L
        private const val PROGRAM_NOISE_INTERVAL_MS = 1_000L
        private const val PROGRAM_SPLIT_LOG_MS = 2_000L
        /** Relaxed metering once ETTR has converged; any correction snaps back. */
        private const val ETTR_CONVERGED_INTERVAL_MS = 1000L
        private const val MIN_WB_KELVIN = 2000
        private const val MAX_WB_KELVIN = 10000
        private const val FOCUS_DISTANCE_SCALE = 1_000f
        private val ISO_STEPS = listOf(100, 200, 400, 800, 1600, 3200, 6400)
        private val SHUTTER_STEPS = listOf(
            1_000_000_000L / 1000, 1_000_000_000L / 500, 1_000_000_000L / 250,
            1_000_000_000L / 125, 1_000_000_000L / 60, 1_000_000_000L / 30,
            1_000_000_000L / 15, 1_000_000_000L / 8, 1_000_000_000L / 4,
            1_000_000_000L / 2, 1_000_000_000L
        )
        private val WB_STEPS = listOf(3200, 4500, 5500, 6500)
        private val cameraThread = HandlerThread("RawCamera", android.os.Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        private val cameraHandler = Handler(cameraThread.looper)
    }
}
