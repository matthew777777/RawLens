// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.PowerManager
import android.net.Uri
import android.hardware.SensorManager
import android.os.Bundle
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.KeyEvent
import android.view.OrientationEventListener
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.TextView
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Button
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.CheckBox
import android.widget.ImageButton
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.ScrollView
import android.widget.Toast
import android.graphics.Typeface
import android.graphics.Color
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.drawable.ColorDrawable
import android.text.InputType
import android.text.style.StyleSpan
import java.io.File
import java.util.Locale

import android.os.Build
import android.os.SystemClock

class MainActivity : Activity() {
    /** Same UI geometry at every system display-size / font-size setting. */
    override fun attachBaseContext(newBase: android.content.Context) {
        settingsTurn.created(newBase.resources.configuration)
        super.attachBaseContext(StableUiScale.wrap(newBase))
    }

    /** Settings turns with the phone; this screen stays portrait. */
    internal val settingsTurn = SettingsTurn(this)

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        settingsTurn.configurationChanged(newConfig)
    }

    internal lateinit var controller: RawCameraController
    private lateinit var status: TextView
    private lateinit var statusPill: CaptureStatusPill
    private val mergeProgress by lazy { newMergeProgress() }
    private val mergeRing by lazy { attachMergeRing(mergeProgress) }

    internal lateinit var isoControl: RotatingTextView
    internal lateinit var shutterControl: RotatingTextView
    internal lateinit var wbControl: RotatingTextView
    internal lateinit var focusControl: TextView
    internal lateinit var evControl: TextView
    internal var focusHeld = false
    internal var exposureHeld = false
    private lateinit var afOnButton: TextView
    private lateinit var aeLockButton: TextView
    internal lateinit var lensSwitcher: LinearLayout
    private lateinit var lastCapture: LastCaptureThumbnail
    private lateinit var flashControl: TextView
    internal lateinit var lensDiscovery: LensDiscovery
    internal lateinit var lensVerdictStore: LensVerdictStore
    internal lateinit var rawSizePreferenceStore: RawSizePreferenceStore
    internal lateinit var rawFormatPreferenceStore: RawFormatPreferenceStore
    internal lateinit var dngMetadataOverrideStore: DngMetadataOverrideStore
    internal lateinit var programAeProfileStore: ProgramAeProfileStore
    internal lateinit var vendorKeyStore: VendorKeyStore
    internal var gpsProvider: GpsLocationProvider? = null
    internal lateinit var manualPanel: LinearLayout
    internal lateinit var manualSlider: RuleSliderView
    internal lateinit var manualAuto: Button
    internal lateinit var manualLimits: Button
    internal var activeManualControl: ManualControl? = null
    /** PROGRAM axis lock slider reuses the bottom ruler; null when the ruler drives MANUAL. */
    internal var activeProgramAxis: ManualControl? = null
    private var pendingSliderUpdate: Runnable? = null
    internal val hasPendingSliderUpdate get() = pendingSliderUpdate != null
    internal var manualPanelHide: Runnable? = null
    internal lateinit var debugOverlay: TextView
    internal lateinit var rawVfDebugOverlay: TextView
    private lateinit var guideOverlay: CameraGuideOverlay
    internal lateinit var histogramView: HistogramView
    internal lateinit var waveformView: WaveformView
    private lateinit var meteringOverlay: FocusMeteringOverlay
    internal lateinit var focusPeakingOverlay: FocusPeakingOverlayView
    internal lateinit var rawExposureOverlay: RawExposureOverlayView
    internal var rawExposureSettings = RawExposureAssistSettings()
    internal lateinit var quickPanel: android.widget.ScrollView
    /** Open or opening; false as soon as it starts to close. */
    internal var quickPanelOpen = false
    internal var photoQuickTab = QuickTab.MERGE

    internal lateinit var gridQuick: TextView
    internal lateinit var histogramQuick: TextView
    internal lateinit var levelQuick: TextView
    internal lateinit var aeMeteringQuick: TextView
    internal lateinit var hdrQuick: TextView
    internal lateinit var timerQuick: TextView
    internal lateinit var releaseQuick: TextView
    // Future SR hook: rawSrQuick tile field here.
    internal lateinit var hdrPlusQuick: TextView
    internal lateinit var ettrQuick: TextView
    internal var dualRawEnabled = false // Experimental, deliberately session-only.
    internal var lastLensSwitcherSignature: String? = null
    internal lateinit var featureTags: TextView
    private lateinit var lightQuick: TextView
    internal lateinit var modeButton: CaptureModeDial
    internal lateinit var rawBadge: TextView
    /** Top bar button whose choices are open (TopInfoStack). */
    internal var topStripOwner: Enum<*>? = null
    internal var captureFormat = CaptureFormat.DNG_ONLY
    internal var developedFormat = DevelopedFormat.JPEG
    private var vfPreviewMode = VfPreviewMode.FOLLOW
    internal var vfResolution = VfResolution.MAX
    private var vfEngineButton: TextView? = null
    internal var rawZslStatus = RawZslStatus(RawZslState.OFF, "Disabled in settings")
    internal var rawZslSettingsStatus: TextView? = null
    /** The open Settings screen, if any; reopening replaces it instead of stacking. */
    internal var settingsDialog: android.app.Dialog? = null
    internal var gridEnabled = true
    internal var compositionGuide = CompositionGuide.THIRDS
    internal var histogramEnabled = true
    internal var levelEnabled = false
    internal lateinit var levelOverlay: LevelOverlayView
    internal var levelTracker: LevelTracker? = null
    /** Focus-peaking master switch (default on); the overlay auto-shows on manual/tap focus. */
    internal var focusPeakingEnabled = true
    internal var focusPeakingColor = FocusPeakingColor.GREEN
    /** Histogram vs waveform parade, persisted. Tapping the scope toggles it. */
    internal var scopeMode = ScopeMode.HISTOGRAM
    // True once a RAW_SENSOR scope frame arrived. Freshness is reported separately.
    internal var rawScopeLive = false
    internal var lastRawScopeMs = Long.MIN_VALUE
    /** Scope data source is automatic: AgX-curved JPEG preview with a JPEG format,
     * linear RAW with DNG only. */
    internal fun scopeAgxApplied(): Boolean = captureFormat.includesJpeg
    internal var aeMeteringMode = AeMeteringMode.AUTO
    internal var timerSeconds = 0
    internal var releaseMode = 0 // 0 single, 1 burst
    internal var hdrEnabled = false
    internal var captureExposureMode = CaptureExposureMode.AUTO
    private var shutterPriorityAfterReadoutSwitch = false
    internal var hdrPlusSettings = HdrPlusSettings()
    internal var mfsrSettings = MfsrSettings()
    internal lateinit var mfsrQuick: TextView
    internal lateinit var lkrQuick: TextView
    /** "Save burst as" (Settings → Burst): OFF photo only, CRAW photo + _BURST.craw archive, CRAW_ONLY archive instead of the photo. */
    internal var burstSaveMode: BurstSaveMode = BurstSaveMode.OFF
    /** Panorama mode (PanoramaMode.kt); UI thread only. */
    internal var panoramaMode = false
    /** A shot's frames are being exposed: the phone must not move. */
    internal var panoramaExposing = false
    internal var panoramaSweep: PanoramaSweep? = null
    internal var panoramaSweepBusy = false
    internal var panoramaSweepFinishPending = false
    internal var programHintShown = false
    internal var sidecarSettingsStatus: TextView? = null
    private var countdownRunnable: Runnable? = null
    internal var scopeRunnable: Runnable? = null
    private lateinit var orientationListener: OrientationEventListener
    internal var activityResumed = false
    private val prepareChangedVideo = android.content.SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        if (key in RecordPipelinePrewarm.SETTINGS && isVideoMode && encodedVideoEnabled && !videoRecording &&
            encodedVideoRecorder == null) RecordPipelinePrewarm.start(applicationContext, recordPipelineTake())
    }
    /** Camera stream sizing must use the final viewport, not the full-screen XML placeholder. */
    private var cameraViewportReady = false
    /**
     * Last presented frame geometry (sensor pixels + sensor orientation) from
     * the active viewfinder engine. The renderers aspect-fit the frame into
     * their taller-than-3:4 surface; overlays align to that fitted picture
     * (not the surface) and layout changes refit from this synchronously.
     * Zero dimensions = no frame yet, overlays span the full box.
     */
    private var vfFrameW = 0
    private var vfFrameH = 0
    private var vfFrameRot = 0
    private var deviceOrientationDegrees = 0
    internal fun deviceOrientationDegreesForUi() = deviceOrientationDegrees
    internal var controlRotationDegrees = 0f
    // RAW Video mode (orthogonal to the stills CaptureExposureMode enums so no
    // stills state machine is touched): the stills controller keeps framing
    // until REC, when the standalone RawVideoRecorder takes the camera.
    internal var isVideoMode = false
    private val quickAutoHide = Runnable { hideQuickControls() }
    /** True from a dismissing touch-down until its gesture ends. */
    private var swallowQuickDismissGesture = false
    private var quickDismissDownX = 0f
    private var quickDismissDownY = 0f
    private var quickDismissAllowsSwipe = false
    /** Video light (quick-panel TORCH tile); off on every video exit. */
    private var videoTorchOn = false
    private var lastPhotoExposureMode = CaptureExposureMode.AUTO
    internal var videoRecorder: RawVideoRecorder? = null
    internal val recordingTools by lazy { RecordingTools(this) }
    internal var videoRecording = false
    /** Encoded Video take state. Only one of [videoRecorder]/[encodedVideoRecorder] is ever active. */
    internal var encodedVideoRecorder: EncodedVideoRecorder? = null
    /** The stopping take has given the camera back; only its file is still being finished. */
    private var encodedVideoCameraFree = false
    /**
     * Last closed Encoded Video take's stats (null while rolling): lets
     * device tests assert take health (drops, over-budget frames,
     * shading) without parsing logcat. Written on the UI thread.
     */
    var lastEncodedVideoStats: EncodedVideoRecorder.Stats? = null
        private set
    internal var encodedVideoEnabled = false
    /** True when the shared folder picker was opened to rescue staged video. */
    private var recordingDestination: DirectRecordingOutput? = null
    private var folderPickerForVideo = false
    internal var recordingFolderSettingsStatus: TextView? = null
    /** Settings JSON awaiting the export picker result; cleared once written or cancelled. */
    internal val settingsTransfer =
        SettingsTransfer(this, SETTINGS_EXPORT_REQUEST, SETTINGS_IMPORT_REQUEST) { setStatus(it) }
    internal val lensProfilesTransfer =
        SettingsTransfer(this, LENS_PROFILES_EXPORT_REQUEST, LENS_PROFILES_IMPORT_REQUEST, lensProfiles = true) { setStatus(it) }
    /** Update consent, release checks, download and install ([UpdateFlow]). */
    internal val updateFlow = UpdateFlow(this, UPDATE_INSTALL_SOURCES) { setStatus(it) }
    internal var videoCrop = VideoCrop.OPEN_GATE
    private var videoStartPending = false
    private var videoDebugRunnable: Runnable? = null
    private lateinit var videoDebugOverlay: TextView
    /** Peak-held mic level feeding the stats-box audio line (HUD tick decays it). */
    /** Stereo meter peak hold [L, R] in dBFS. */

    private var photoCaptureFeedback: PhotoCaptureFeedback? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        restoreLaunchState()

        // Full-screen immersive mode (re-applied on resume/focus: permission
        // dialogs and pickers clear it, which used to leave the status bar
        // over the camera until the app was restarted).
        ImmersiveMode.apply(window)

        status = findViewById(R.id.status)
        // The corner status line is retired: every message goes to the centred pill.
        status.visibility = View.INVISIBLE
        statusPill = findViewById(R.id.statusPill)
        measureCrawAuto()
        bindTopInfoStack()
        isoControl = findViewById<RotatingTextView>(R.id.isoControl).apply { exposureReadout = true }
        shutterControl = findViewById<RotatingTextView>(R.id.shutterControl).apply { exposureReadout = true }
        wbControl = findViewById<RotatingTextView>(R.id.wbControl).apply { exposureReadout = true }
        focusControl = findViewById<RotatingTextView>(R.id.focusControl).apply { exposureReadout = true }
        evControl = findViewById<RotatingTextView>(R.id.evControl).apply { exposureReadout = true }
        afOnButton = findViewById(R.id.afOnButton)
        aeLockButton = findViewById(R.id.aeLockButton)
        lensSwitcher = findViewById(R.id.lensSwitcher)
        flashControl = findViewById(R.id.flashControl)
        val dngInfo = findViewById<TextView>(R.id.dngInfo)
        val sensorInfo = findViewById<TextView>(R.id.sensorInfo)

        val viewfinder = findViewById<AutoFitSurfaceView>(R.id.viewfinder)
        val shutter = findViewById<View>(R.id.shutter)
        photoCaptureFeedback = PhotoCaptureFeedback(this)
        bindViewsAndOverlays()
        createController(dngInfo, sensorInfo, viewfinder, shutter)
        controller.onExperimentalLensFailed = { failed, normal ->
            lensPreferences().edit().putString(KEY_LAST_CAMERA_ID, normal).apply()
            runOnUiThread {
                if (!isFinishing && !isDestroyed) Toast.makeText(this,
                    Localization.text("The $failed lens is experimental and did not work. Back to the normal lens."), Toast.LENGTH_LONG).show()
            }
        }
        controller.onFullSizeBlocked = {
            runOnUiThread {
                if (!isFinishing && !isDestroyed) Toast.makeText(this,
                    Localization.text("Another camera app blocked full size. Restart the phone, or use H1x (36 MP)."), Toast.LENGTH_LONG).show()
            }
        }
        controller.onPhotoCaptureAccepted = {
            runOnUiThread {
                if (activityResumed && !isVideoMode) {
                    val preferences = lensPreferences()
                    photoCaptureFeedback?.play(
                        shutter,
                        preferences.getBoolean(KEY_SHUTTER_SOUND, true),
                        preferences.getBoolean(KEY_SHUTTER_HAPTICS, true),
                        preferences.getInt(KEY_SHUTTER_HAPTICS_STRENGTH, DEFAULT_SHUTTER_HAPTICS_STRENGTH)
                    )
                }
            }
        }
        applyControllerSettings(shutter)
        wireModeAndQuickControls(shutter)
        initNightUi(shutter)
        initPanoramaUi()
        wireTouchAndManualControls(viewfinder)
        finishStartup()
    }

    /** onCreate stage: Logcat, crash/Vulkan notices, wake lock, and the saved capture/merge mode migration. */
    private fun restoreLaunchState() {
        // App logcat streams to a session file from the first line of every
        // launch (no permission needed); the crash handler below flushes the
        // fatal trace before the process dies, so the file survives crashes.
        if (lensPreferences().getBoolean(KEY_LOGCAT_FILE, true)) LogcatFileWriter.start(this)
        MemoryLeakDiagnostics.startPeriodic()
        MemoryLeakDiagnostics.sampleAsync("activity-created")
        DeviceImpactProbe.install(this)
        DeviceImpactProbe.startHeartbeat()
        offerCrashedLogIfAny()
        // Older devices that fail the Vulkan gate keep working (CPU
        // viewfinder, DNG stills) but deserve an explanation, not a
        // silent fallback: one notice per release, then out of the way.
        maybeShowVulkanGateNotice()
        // Viewfinder must never let the phone auto-lock mid-shoot.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // Nothing here is useful to the system's content capture, and it walks every text view of every
        // settings page (445 passes in a 5-minute session). Before the first view attaches.
        runCatching {
            getSystemService(android.view.contentcapture.ContentCaptureManager::class.java)?.isContentCaptureEnabled = false
        }
        setContentView(R.layout.activity_main)
        val storedReleaseMode = lensPreferences().getInt(KEY_RELEASE_MODE,
            if (lensPreferences().getBoolean(KEY_BURST_RELEASE, false)) 1 else 0)
        hdrEnabled = lensPreferences().getBoolean(KEY_HDR_ENABLED, storedReleaseMode == 2)
        releaseMode = when (storedReleaseMode) {
            1 -> 1
            else -> 0
        }
        if (storedReleaseMode == 2 || storedReleaseMode !in 0..1) {
            // Legacy HDR-bracket release mode is now the separate HDR tile.
            lensPreferences().edit()
                .putInt(KEY_RELEASE_MODE, releaseMode)
                .putBoolean(KEY_HDR_ENABLED, hdrEnabled)
                .apply()
        }
        hdrPlusSettings = HdrPlusSettings.fromPreferences(lensPreferences().all)
        captureExposureMode = CaptureExposureMode.entries.getOrElse(
            lensPreferences().getInt(KEY_CAPTURE_EXPOSURE_MODE, CaptureExposureMode.AUTO.ordinal)
        ) { CaptureExposureMode.AUTO }
        captureExposureMode = migrateLegacyNightFlag(captureExposureMode)
        // Older builds exposed ZSL as a separate setting.  Treat that saved switch as the
        // capture intent during migration instead of allowing the saved mode to immediately
        // turn it back off when the controller starts.
        if (lensPreferences().getBoolean(KEY_RAW_ZSL, false)) {
            captureExposureMode = CaptureExposureMode.ZSL
        }
        // Removed burst fusion: a stale enabled fusion switch keeps ZSL
        // (fusion's capture mode) and its keys are cleared below.
        if (lensPreferences().getBoolean(KEY_BURST_FUSION_ENABLED, false)) {
            captureExposureMode = CaptureExposureMode.ZSL
        }
        // HDR bracket and HDR+ both merge one shutter press into one DNG, so
        // a stale both-on pair cannot survive: it resolves to HDR+.
        hdrEnabled = HdrShutterExclusivity.resolveStale(
            hdrEnabled, hdrPlusSettings.enabled).first
        mfsrSettings = MfsrSettings.fromPreferences(lensPreferences().all)
        // The sharp merger owns the shutter like HDR+ does: a stale
        // sharp-on pair turns HDR+ and the bracket off.
        if (mfsrSettings.enabled) {
            if (MonoMode.read(lensPreferences()).enabled) {
                lensPreferences().edit().putString(MonoMode.PREFERENCE_KEY, MonoMode.OFF.name).apply()
            }
            if (hdrPlusSettings.enabled) {
                hdrPlusSettings = hdrPlusSettings.copy(enabled = false)
                lensPreferences().edit().putBoolean("hdr_plus_enabled", false).apply()
            }
            hdrEnabled = false
        }
        // Offline-merge burst selector survives restarts; works in every mode.
        // The stored string wins; the legacy boolean meant burst-only, so an
        // old `burst_craw_enabled=true` migrates to CRAW_ONLY.
        burstSaveMode = (
            lensPreferences().getString(KEY_BURST_SAVE_MODE, null)?.let { BurstSaveMode.parse(it) }
                ?: BurstSaveMode.fromLegacyBoolean(
                    lensPreferences().getBoolean(KEY_BURST_CRAW_ENABLED, false))
            ).takeIf { CrawWriter.available } ?: BurstSaveMode.OFF
        // Capture mode is now the single source of truth for ZSL.  Keeping the legacy flag in
        // sync also makes a process restart reproduce exactly what the mode button shows.
        lensPreferences().edit()
            .putInt(KEY_CAPTURE_EXPOSURE_MODE, captureExposureMode.ordinal)
            .putBoolean(KEY_RAW_ZSL, captureExposureMode == CaptureExposureMode.ZSL)
            .putBoolean(KEY_HDR_ENABLED, hdrEnabled)
            .remove(KEY_BURST_FUSION_ENABLED)
            .remove(KEY_BURST_FUSION_TAU)
            .remove(KEY_BURST_FUSION_KEEP_SOURCE_BURST)
            .apply()
        captureFormat = CaptureFormat.fromPreference(
            lensPreferences().getString(KEY_CAPTURE_FORMAT, null)
        )
        developedFormat = DevelopedFormat.fromPreference(
            lensPreferences().getString(KEY_DEVELOPED_FORMAT, null)
        )
        vfPreviewMode = VfPreviewMode.fromPreference(
            lensPreferences().getString(KEY_VF_PREVIEW_MODE, null)
        )
        vfResolution = VfResolution.validated(
            lensPreferences().getInt(KEY_VF_RESOLUTION, VfResolution.MAX)
        )
    }

    /** onCreate stage: Stores, panels, overlays, scope gestures and the orientation listener. */
    private fun bindViewsAndOverlays() {
        lensDiscovery = LensDiscovery(this)
        lensVerdictStore = LensVerdictStore(this)
        rawSizePreferenceStore = RawSizePreferenceStore(this)
        rawFormatPreferenceStore = RawFormatPreferenceStore(this)
        dngMetadataOverrideStore = DngMetadataOverrideStore(this)
        programAeProfileStore = ProgramAeProfileStore(this)
        vendorKeyStore = VendorKeyStore(this)
        gpsProvider = GpsLocationProvider(this)
        manualPanel = findViewById(R.id.manualControlPanel)
        manualSlider = findViewById(R.id.manualControlSlider)
        manualAuto = findViewById(R.id.manualAutoButton)
        manualLimits = findViewById(R.id.manualLimitsButton)
        debugOverlay = findViewById(R.id.debugOverlay)
        rawVfDebugOverlay = findViewById(R.id.rawVfDebugOverlay)
        // The two debug overlays share one corner and are mutually
        // exclusive (see showDebugTab). Reconcile stale prefs the same
        // way, keeping the RAW VF overlay (the interactive engine switch).
        if (lensPreferences().getBoolean(KEY_DEBUG_OVERLAY, false) &&
            lensPreferences().getBoolean(KEY_RAW_VF_DEBUG_OVERLAY, false)
        ) {
            lensPreferences().edit().putBoolean(KEY_DEBUG_OVERLAY, false).apply()
        }
        debugOverlay.visibility = if (lensPreferences().getBoolean(KEY_DEBUG_OVERLAY, false)) View.VISIBLE else View.GONE
        rawVfDebugOverlay.visibility = if (lensPreferences().getBoolean(KEY_RAW_VF_DEBUG_OVERLAY, false)) View.VISIBLE else View.GONE
        meteringOverlay = findViewById(R.id.focusMeteringOverlay)
        focusPeakingOverlay = findViewById(R.id.focusPeakingOverlay)
        rawExposureOverlay = findViewById(R.id.rawExposureOverlay)
        rawExposureSettings = RawExposureAssistSettings(
            RawExposureOverlayMode.fromName(lensPreferences().getString(RawExposureAssistSettings.KEY_OVERLAY, null)),
            photoMeterInEvCell(),
            RawExposureMeterMode.fromName(lensPreferences().getString(RawExposureAssistSettings.KEY_METER_MODE, null)))
        rawExposureOverlay.onMeterReading = ::refreshRawSpotMeter
        rawExposureOverlay.settings = rawExposureSettings
        findViewById<TextView>(R.id.rawExposureToggle).apply {
            setOnClickListener {
                saveRawExposureAssist(rawExposureSettings.copy(overlay = rawExposureSettings.overlay.next()))
            }
        }
        refreshRawExposureToggle()
        guideOverlay = findViewById(R.id.guideOverlay)
        guideOverlay.onRecordedFrameChanged = {
            if (::controller.isInitialized) controller.setScopeFrame(guideOverlay.recorded())
            seatScopeSlot()
        }
        levelOverlay = findViewById(R.id.levelOverlay)
        // WYSIWYG aspect-fit: the engines letterbox the frame into their
        // surface and report the fitted picture; overlays align to it.
        // Only the visible engine applies (the hidden one sends nothing, but
        // the guard makes a route-switch race harmless).
        val rawVfView = findViewById<RawViewfinder>(R.id.rawViewfinder)
        val bguVfView = findViewById<BguViewfinder>(R.id.bguViewfinder)
        rawVfView?.onContentRectChanged = { geo -> onVfContentGeometry(rawVfView, geo) }
        bguVfView?.onContentRectChanged = { geo -> onVfContentGeometry(bguVfView, geo) }
        histogramView = findViewById(R.id.histogramView)
        waveformView = findViewById(R.id.waveformView)
        quickPanel = findViewById(R.id.quickSettingsPanel)
        wireQuickPanel()
        quickPanel.setOnScrollChangeListener { _, _, _, _, _ ->
            if (quickPanelOpen) armQuickAutoHide()
        }
        quickPanel.addOnLayoutChangeListener { _, _, t, _, b, _, ot, _, ob ->
            if (b - t != ob - ot) updateOverlayStack()
        }
        for (id in intArrayOf(R.id.gridQuick, R.id.histogramQuick, R.id.aeMeteringQuick,
            R.id.timerQuick, R.id.releaseQuick, R.id.lightQuick, R.id.monoQuick, R.id.frameQuick,
            R.id.dLightingQuick, R.id.formatQuick)) {
            findViewById<QuickControlTileView>(id).showsChoice = true
        }
        gridQuick = findViewById(R.id.gridQuick)
        histogramQuick = findViewById(R.id.histogramQuick)
        levelQuick = findViewById(R.id.levelQuick)
        aeMeteringQuick = findViewById(R.id.aeMeteringQuick)
        hdrQuick = findViewById(R.id.hdrQuick)
        timerQuick = findViewById(R.id.timerQuick)
        releaseQuick = findViewById(R.id.releaseQuick)
        hdrPlusQuick = findViewById(R.id.hdrPlusQuick)
        mfsrQuick = findViewById(R.id.mfsrQuick)
        lkrQuick = findViewById(R.id.lkrQuick)
        ettrQuick = findViewById(R.id.ettrQuick)
        featureTags = findViewById(R.id.featureTags)
        lightQuick = findViewById(R.id.lightQuick)
        modeButton = findViewById(R.id.modeButton)
        rawBadge = findViewById(R.id.rawBadge)
        refreshCaptureFormatControl()
        gridEnabled = lensPreferences().getBoolean(KEY_GRID, true)
        compositionGuide = CompositionGuide.fromPreference(lensPreferences().getString(KEY_GUIDE, null))
        histogramEnabled = lensPreferences().getBoolean(KEY_HISTOGRAM, true)
        levelEnabled = lensPreferences().getBoolean(KEY_LEVEL, false)
        focusPeakingEnabled = lensPreferences().getBoolean(KEY_FOCUS_PEAKING, true)
        focusPeakingColor = FocusPeakingColor.fromPreference(
            lensPreferences().getString(KEY_FOCUS_PEAKING_COLOR, null)
        )
        focusPeakingOverlay.peakingColor = focusPeakingColor
        focusPeakingOverlay.magnifierEnabled = lensPreferences().getBoolean(KEY_FOCUS_MAGNIFIER, false)
        val focusPreviewSources = listOf(
            findViewById<android.view.SurfaceView>(R.id.recordPreview),
            findViewById<android.view.SurfaceView>(R.id.bguViewfinder),
            findViewById<android.view.SurfaceView>(R.id.rawViewfinder),
            findViewById<android.view.SurfaceView>(R.id.viewfinder)
        )
        focusPeakingOverlay.previewSource = {
            focusPreviewSources.firstOrNull { it.isShown && it.holder.surface.isValid }
        }
        bindChromeBlur { focusPreviewSources.firstOrNull { it.isShown && it.holder.surface.isValid } }
        focusPeakingOverlay.pictureIsCopied = { lookPanel?.isOpen == true }
        // Gyro age gate: drop masks the picture has already moved past.
        focusPeakingOverlay.motionSource = { from, to -> controllerIfReady?.meanShakeRadPerSec(from, to) }
        focusPeakingOverlay.focalPerSensorWidth = { controllerIfReady?.focalPerSensorWidth() ?: 0f }
        focusPeakingOverlay.visibility = View.GONE
        scopeMode = ScopeMode.fromPreference(lensPreferences().getString(KEY_SCOPE_MODE, null))
        histogramView.setAgxApplied(scopeAgxApplied())
        waveformView.setAgxApplied(scopeAgxApplied())
        aeMeteringMode = AeMeteringMode.fromPreference(
            lensPreferences().getInt(KEY_AE_METERING_MODE, AeMeteringMode.AUTO.preferenceValue)
        )
        guideOverlay.gridEnabled = gridEnabled
        guideOverlay.guide = compositionGuide
        levelTracker = LevelTracker(this) { state ->
            runOnUiThread {
                if (levelEnabled && ::levelOverlay.isInitialized) {
                    // Flat (steeply up/down) states still carry pitch, so the
                    // overlay can show the bubble pinned at its track end.
                    levelOverlay.setState(state)
                }
            }
        }
        syncLevelVisibility()
        syncScopeVisibility()
        // Tap the scope to switch between histogram and waveform. The mode is
        // remembered; the data source (linear RAW vs AgX JPEG preview) follows
        // the capture format automatically.
        histogramView.isClickable = true
        histogramView.isFocusable = true
        histogramView.setOnClickListener { toggleScopeMode() }
        // Long-press: linear (default) <-> logarithmic vertical scale.
        histogramView.softScale = lensPreferences().getBoolean(KEY_HISTOGRAM_LOG, true)
        histogramView.setOnLongClickListener { view ->
            histogramView.softScale = !histogramView.softScale
            lensPreferences().edit().putBoolean(KEY_HISTOGRAM_LOG, histogramView.softScale).apply()
            view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            setStatus(if (histogramView.softScale) "HISTO SOFT" else "HISTO LINEAR")
            true
        }
        waveformView.isClickable = true
        waveformView.isFocusable = true
        waveformView.setOnClickListener { toggleScopeMode() }
        refreshScopeContentDescription()

        orientationListener = object : OrientationEventListener(this, SensorManager.SENSOR_DELAY_UI) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return
                val degrees = ((orientation + 45) / 90 * 90) % 360
                if (degrees == deviceOrientationDegrees) return
                // Hysteresis: turn only within 30 degrees of the new orientation, so a phone held
                // near a diagonal does not flip the pills and controls back and forth.
                val off = kotlin.math.abs(((orientation - degrees + 540) % 360) - 180)
                if (off <= ORIENTATION_SWITCH_DEGREES) applyDeviceOrientation(degrees, animate = true)
            }
        }
    }

    /** onCreate stage: The camera controller and its UI callbacks (status, scopes, focus, route). */
    private fun createController(dngInfo: TextView, sensorInfo: TextView, viewfinder: AutoFitSurfaceView, shutter: View) {
        controller = RawCameraController(this, viewfinder,
            { message -> runOnUiThread { setStatus(message) } },
            { iso, shutterSpeed, wb ->
                runOnUiThread {
                    val lock = if (::controller.isInitialized &&
                        captureExposureMode.editsProgramProfile
                    ) {
                        runCatching { controller.getProgramAeProfile().lockMode }
                            .getOrDefault(ProgramLockMode.NONE)
                    } else ProgramLockMode.NONE
                    val isoLabel = if (captureExposureMode == CaptureExposureMode.PROGRAM && lock == ProgramLockMode.ISO_LOCK) "ISO🔒" else "ISO"
                    val shutterLocked = if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY)
                        !isVideoMode && controllerIfReady?.shutterPriorityRange() != null
                    else lock == ProgramLockMode.SHUTTER_LOCK
                    val shutterLabel = if (shutterLocked) "S🔒" else shutterLabel(shutterSpeed)
                    isoControl.setTextIfChanged(controlText(isoLabel, iso.toString()))
                    shutterControl.setTextIfChanged(controlText(shutterLabel, formatShutter(shutterSpeed)))
                    wbControl.setTextIfChanged(controlText("WB", controller.whiteBalanceLabel()))
                    refreshFocusReadout()
                    updateAutomaticPanelValue(iso, shutterSpeed, wb)
                }
            },
            { dng, sensor ->
                runOnUiThread {
                    // Video chrome is authoritative in VIDEO mode: stills info
                    // publications (which keep arriving until the recorder
                    // takes the camera) must not stomp the CRAW labels.
                    if (isVideoMode) {
                        refreshVideoSensorInfo()
                        return@runOnUiThread
                    }
                    // Top status line next to the DNG badge: details only.
                    dngInfo.text = "· " + dng.substringAfter('\n').removeSuffix(" RAW")
                    sensorInfo.text = sensor.substringAfter('\n').replace('x', '×')
                }
            },
            { enabled ->
                runOnUiThread {
                    // Video transport owns the shutter while rolling: the
                    // stills session is stopped by design, so its disabled
                    // state must never grey out (and deactivate) the record
                    // toggle — a greyed shutter during a take means STOP IS
                    // UNREACHABLE.
                    // During a merge burst a second tap ends it and takes the next photo.
                    val effective = enabled || isVideoMode || controller.canTapAgain()
                    shutter.isEnabled = effective
                    shutter.alpha = if (effective) 1f else 0.45f
                }
            },
            { iso, shutterSpeed, wb, _, ev, _, flash, flashEnabled ->
                runOnUiThread {
                    // Automatic ISO/shutter/WB are driven by every TotalCaptureResult through
                    // onMetadata above. The initial/static controls publication can arrive after
                    // the first result; never let its "A" placeholders overwrite live values.
                    if (!iso.endsWith(" A")) isoControl.text = controlText("ISO", iso)
                    if (shutterSpeed != "S A" && shutterSpeed != "A") {
                        shutterControl.text = controlText(
                            shutterLabel(if (isVideoMode) manualRangeFor(ManualControl.SHUTTER)?.current else null), shutterSpeed)
                    }
                    if (wb != "WB A" && wb != "A") wbControl.text = controlText("WB", wb)
                    refreshFocusReadout()
                    lastEvText = ev
                    if (!photoMeterInEvCell()) evControl.text = controlText("EV", ev)
                    flashControl.text = flash
                    flashControl.isEnabled = flashEnabled
                    flashControl.alpha = if (flashEnabled) 1f else 0.4f
                    if (!isVideoMode) {
                        lightQuick.text = flash.replaceFirst(' ', '\n')
                        lightQuick.isEnabled = flashEnabled
                        lightQuick.alpha = if (flashEnabled) 1f else 0.4f
                        setQuickTileState(lightQuick, flash.endsWith("ON"))
                    }
                    refreshExposureAutoIndicators()
                    refreshLensSwitcher()
                    updateQuickControls()
                }
            },
            { selectedLensIds() },
            { lensPreferences().getString(KEY_LAST_CAMERA_ID, null) },
            initialOisMode(),
            lensPreferences().getBoolean(KEY_RAW_ZSL, false),
            lensPreferences().getInt(KEY_RAW_ZSL_FRAME_COUNT, DEFAULT_RAW_ZSL_FRAME_COUNT),
            dynamicExposureSettings(),
            ettrSettings(),
            aeMeteringMode,
            histogramEnabled,
            scopeAgxApplied(),
            programProfile(),
            { dngWriterBackend() },
            { dngCompression() },
            { cameraId -> dngMetadataOverrideStore.get(cameraId) },
            { zslStatus ->
                rawZslStatus = zslStatus
                runOnUiThread {
                    // A merge's end message is dropped when the camera restarts (lens switch) as it finishes:
                    // the controller's own count is the truth for the ring.
                    if (zslStatus.mergesInFlight == 0) {
                        mergeProgress.onNoneLeft(SystemClock.uptimeMillis())
                        if (::statusPill.isInitialized) mergeRing.refresh()
                    }
                    refreshZslPill()
                    refreshCaptureFormatControl()
                    updateQuickControls()
                    rawZslSettingsStatus?.text = rawZslSettingsText(zslStatus)
                }
            },
            { debugText ->
                if (lensPreferences().getBoolean(KEY_DEBUG_OVERLAY, false)) {
                    runOnUiThread { debugOverlay.text = debugText }
                }
            },
            {
                runOnUiThread { meteringOverlay.clearTargets() }
            },
            { locked, indefinite, deadlineMs ->
                runOnUiThread {
                    meteringOverlay.setFocusLock(locked, indefinite, deadlineMs)
                    val held = locked && indefinite
                    afOnButton.isSelected = held
                    afOnButton.text = if (held) "AF-ON\nLOCKED" else "AF-ON"
                    afOnButton.contentDescription = if (held) "Focus locked. Tap to release." else "Focus at selected point"
                    focusHeld = held
                    refreshRulerStateButton()
                }
            },
            { histogram ->
                // The RAW scope is live in every capture mode (repeating scope-only
                // stream plus saved-frame snapshots). Mode/source gates drop frames
                // queued before the user's last switch.
                runOnUiThread {
                    if (!histogramEnabled || scopeMode != ScopeMode.HISTOGRAM) return@runOnUiThread
                    rawScopeLive = true
                    lastRawScopeMs = SystemClock.elapsedRealtime()
                    histogramView.update(histogram)
                    refreshScopeContentDescription()
                }
            },
            { currentGpsLocation() },
            { cameraId ->
                runOnUiThread {
                    // Single authoritative hook: whenever the active camera resolves
                    // (startup, lens switch, configuration change), load that lens's
                    // PROGRAM profile synchronously instead of timed re-pushes.
                    if (cameraId != null) {
                        lensPreferences().edit().putString(KEY_LAST_CAMERA_ID, cameraId).apply()
                        if (shutterPriorityAfterReadoutSwitch) {
                            shutterPriorityAfterReadoutSwitch = false
                            if (!isVideoMode && cameraId == "0" && redmiRootMode() == LapisRootProfile.Mode.NORMAL) {
                                applyCaptureExposureMode(CaptureExposureMode.SHUTTER_PRIORITY)
                            }
                        }
                        if (!isVideoMode && captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY &&
                            controller.shutterPriorityRange() == null) {
                            applyCaptureExposureMode(CaptureExposureMode.AUTO)
                            setStatus("SHUTTER PRIORITY UNAVAILABLE ON THIS LENS")
                        }
                        controller.setProgramAeProfile(programProfile())
                        refreshLensSwitcher()
                        updateProgramChipStates()
                        updateQuickControls()
                    }
                }
            },
            findViewById<RawViewfinder>(R.id.rawViewfinder),
            { rawVfText ->
                if (lensPreferences().getBoolean(KEY_RAW_VF_DEBUG_OVERLAY, false)) {
                    runOnUiThread { rawVfDebugOverlay.text = rawVfText }
                }
            },
            lensPreferences().getBoolean(KEY_RAW_STREAM_COMPAT_MODE, false),
            {
                // A stillborn repeating RAW stream engaged the compat session
                // (DEFAULT plan, HAL-default frame rate). Persist it so the
                // next cold start skips the stillborn attempt entirely.
                lensPreferences().edit().putBoolean(KEY_RAW_STREAM_COMPAT_MODE, true).apply()
            },
            initialHdrPlusSettings = hdrPlusSettings,
            initialMfsrSettings = mfsrSettings,
            initialScopeMode = scopeMode,
            onRawWaveform = { waveform ->
                runOnUiThread {
                    if (!histogramEnabled || scopeMode != ScopeMode.WAVEFORM) return@runOnUiThread
                    rawScopeLive = true
                    lastRawScopeMs = SystemClock.elapsedRealtime()
                    waveformView.update(waveform)
                    refreshScopeContentDescription()
                }
            },
            initialFocusPeakingEnabled = focusPeakingEnabled,
            onFocusPeakingActive = { active ->
                runOnUiThread { if (!videoRecording) setFocusPeakingVisible(active && focusPeakingEnabled) }
            },
            bguViewfinder = findViewById(R.id.bguViewfinder),
            onRawExposureAssist = { frame -> runOnUiThread {
                if (!videoRecording) {
                    rawExposureOverlay.contentTransform = shownPictureRect(viewfinder)
                    rawExposureOverlay.update(frame)
                }
            } },
            initialFacePriorityEnabled = lensPreferences().getBoolean(KEY_FACE_PRIORITY, false),
            initialContinuousAfPoint = lensPreferences().getBoolean(KEY_AFC_POINT, false),
            onFaces = { boxes ->
                runOnUiThread {
                    // Boxes arrive as full-box fractions scaled to box pixels;
                    // the overlay spans the box while the picture is the
                    // cover rect in the same space (negative origin on the
                    // cropped axis), so map through it.
                    val bw = viewfinder.width
                    val bh = viewfinder.height
                    val cover = shownPictureRect(viewfinder)
                    val sx = if (bw > 0) cover.width() / bw else 1f
                    val sy = if (bh > 0) cover.height() / bh else 1f
                    meteringOverlay.setFaces(
                        boxes.map {
                            RectF(
                                it.left * sx + cover.left, it.top * sy + cover.top,
                                it.right * sx + cover.left, it.bottom * sy + cover.top
                            )
                        },
                        boxes.indexOfFirst { it.tracked }
                    )
                }
            },
            vendorKeysByKey = { key -> vendorKeyStore.get(key) },
            onAeTargetCleared = { runOnUiThread { meteringOverlay.clearAeTarget() } },
            onExposureHold = { requested, confirmed ->
                runOnUiThread {
                    aeLockButton.isSelected = confirmed
                    aeLockButton.text = when {
                        confirmed -> "AE-L\nLOCKED"
                        requested -> "AE-L\nWAIT"
                        else -> "AE-L"
                    }
                    aeLockButton.contentDescription = when {
                        confirmed -> "Exposure locked. Tap to release."
                        requested -> "Locking exposure. Tap to cancel."
                        else -> "Lock exposure"
                    }
                    exposureHeld = confirmed
                    refreshRulerStateButton()
                }
            }
        )
        controller.setManualWbTint(lensPreferences().getFloat(ManualWhiteBalance.KEY_TINT, 0f))
        AutoWbBias.load(lensPreferences())
        AwbNet.enabled = lensPreferences().getBoolean(AwbNet.KEY_ENABLED, true)
        controller.onIspDisplayChanged = { show -> runOnUiThread { applyIspDisplay(show) } }
        controller.onVfRouteChanged = { isBgu ->
            runOnUiThread {
                applyVfRoute(isBgu)
                videoRecorder?.attachViewfinder(recorderViewfinder(isBgu))
            }
        }
    }

    /** onCreate stage: Saved settings pushed into the controller, plus the debug/stats overlays. */
    private fun applyControllerSettings(shutter: View) {
        if (gpsEnabled()) gpsProvider?.start()
        // The mode switcher owns the practical capture intent; Settings remain advanced defaults.
        controller.setCaptureExposureMode(captureExposureMode, storedShutterPriorityNanos())
        controller.setZslReactionLatencyMs(lensPreferences().getInt(KEY_ZSL_REACTION_LATENCY_MS, 0))
        controller.setZslHybridTopup(lensPreferences().getBoolean(KEY_ZSL_HYBRID_TOPUP, true))
        controller.setBurstSaveMode(burstSaveMode)
        applyIspPreviewSettings()
        controller.setCaptureFormat(captureFormat)
        controller.setJpegOutputSettings(jpegOutputSettings())
        controller.photoBinning = lensPreferences().getBoolean(PhotoBinning.PREFERENCE_KEY, PhotoBinning.DEFAULT)
        QuadCrop.saveQuad = lensPreferences().getBoolean(QuadCrop.QUAD_DNG_KEY, false)
        HgfNoise.load(lensPreferences())
        LensShadingAuto.init(this)
        LensShadingStrength.setPercent(lensPreferences().getInt(LensShadingStrength.PREFERENCE_KEY, LensShadingStrength.DEFAULT_PCT))
        HotPixelMap.mergeFix = lensPreferences().getBoolean(HotPixelMap.MERGE_PREFERENCE_KEY, HotPixelMap.MERGE_DEFAULT)
        controller.shakeHintEnabled = lensPreferences().getBoolean(ShakeHint.PREF, true)
        controller.setRawExposureAssist(rawExposureSettings)
        controller.setJxlOutputSettings(jxlOutputSettings())
        controller.setDevelopedFormat(developedFormat)
        controller.setDenoiseSettings(denoiseSettings())
        controller.setVfPreviewMode(vfPreviewMode)
        controller.setVfTargetLongEdge(vfResolution)
        controller.setVfEngineMode(
            VfEngineMode.fromPreference(lensPreferences().getString(KEY_VF_ENGINE_MODE, null))
        )
        // The RAW VF debug overlay is the engine switch: tap to cycle AUTO/BGU/BGU_CPU/GPU/CPU.
        rawVfDebugOverlay.isClickable = true
        rawVfDebugOverlay.isFocusable = true
        rawVfDebugOverlay.setOnClickListener { cycleVfEngineMode() }
        vfEngineButton = findViewById<TextView?>(R.id.vfEngineButton)?.apply {
            setOnClickListener { cycleVfEngineMode() }
        }
        refreshVfEngineContentDescription()
        refreshVfEngineContentDescription()
        applyVfRoute(controller.isBguActive())
        videoDebugOverlay = findViewById(R.id.videoDebugOverlay)
        // First-rotation race (same class the scope's deferred seat fixes):
        // the stats text (and its measured size) lands after the
        // entering-rotation seat, parking a landscape strip computed from
        // stale 1-line bounds over the black bar until the next rotation.
        // Re-seat whenever the measured size changes in video landscape
        // (size-guarded, so margin-only layouts never recurse).
        videoDebugOverlay.addOnLayoutChangeListener { _, l, t, r, b, ol, ot, orr, ob ->
            if ((r - l) != (orr - ol) || (b - t) != (ob - ot)) {
                if (isVideoMode) positionWholeRotatedPanels()
            }
        }
        videoCrop = runCatching {
            VideoCrop.valueOf(lensPreferences().getString(KEY_VIDEO_CROP, null) ?: "")
        }.getOrDefault(VideoCrop.OPEN_GATE)
        // Encoded Video (MP4) out of the box: plays everywhere; RAW .craw is opt-in.
        encodedVideoEnabled = lensPreferences().getBoolean(KEY_ENCODED_VIDEO, true)
        bindVideoHud()
        // No top text in video mode: fps/profile switches live in the
        // Settings Video tab (one tap on the video settings button).
        shutter.setOnClickListener {
            if (isVideoMode) toggleVideoRecording()
            else triggerCapture(shutter, forceBurst = false)
        }
        shutter.setOnLongClickListener {
            if (isVideoMode) toggleVideoRecording()
            else triggerCapture(shutter, forceBurst = true)
            true
        }
        isoControl.setOnClickListener { openIsoControl() }
        isoControl.setOnLongClickListener { toggleProgramAxisLock(isIso = true); true }
        shutterControl.setOnClickListener { openShutterControl() }
        shutterControl.setOnLongClickListener { toggleProgramAxisLock(isIso = false); true }
        afOnButton.setOnClickListener { controller.focusOnSelectedPoint() }
        aeLockButton.setOnClickListener { controller.toggleExposureHold() }
        wbControl.contentDescription = "White balance: presets, Kelvin and tint. Hold for Auto."
        wbControl.setOnClickListener { openWhiteBalanceControl() }
        // Hold = back to Auto, like ISO / SS / AF. The hidden presets mode is gone:
        // presets are icons above the Kelvin ruler now (WhiteBalancePresetRow).
        wbControl.setOnLongClickListener {
            controller.setManualControl(ManualControl.WHITE_BALANCE, null)
            syncRecordingWhiteBalance()
            wbControl.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            setStatus("WB AUTO")
            if (activeManualControl == ManualControl.WHITE_BALANCE && manualPanel.visibility == View.VISIBLE) {
                wbControl.postDelayed({ showManualControl(ManualControl.WHITE_BALANCE, allowToggle = false) }, 80L)
            }
            true
        }
        recordingTools.bind()
        focusControl.setOnClickListener {
            recordingTools.cancelFocusPull()
            showManualControl(ManualControl.FOCUS_DISTANCE)
        }
        evControl.setOnClickListener { showManualControl(ManualControl.EXPOSURE_COMPENSATION) }
        // Hold a readout to send just that value back to Auto (EV back to 0).
        evControl.setOnLongClickListener { resetManualToAuto(ManualControl.EXPOSURE_COMPENSATION); true }
        focusControl.setOnLongClickListener { resetManualToAuto(ManualControl.FOCUS_DISTANCE); true }
        flashControl.setOnClickListener {
            hideManualControl()
            controller.toggleTorch()
        }
        lightQuick.setOnClickListener {
            if (isVideoMode) toggleVideoTorch() else controller.toggleTorch()
        }
        featureTags.setOnClickListener { toggleQuickControls() }
        findViewById<View>(R.id.formatQuick).apply {
            setOnClickListener { cycleCaptureFormat() }
            setOnLongClickListener { toggleDevelopedFormat(it); true }
        }
        modeButton.setOnClickListener { cycleCaptureExposureMode() }
        modeButton.onStep = ::cycleCaptureExposureMode
    }

    /** onCreate stage: Photo/video mode toggle, gallery thumbnail and the quick panel. */
    private fun wireModeAndQuickControls(shutter: View) {
        // The small button switches photo/video modes. The central shutter records.
        findViewById<View>(R.id.videoRecordButton).apply {
            setOnClickListener {
                if (!isVideoMode) enterVideoMode() else exitVideoMode()
            }
            setOnLongClickListener {
                if (isVideoMode && !videoRecording) exitVideoMode()
                true
            }
        }
        findViewById<View>(R.id.quickButton).setOnClickListener { toggleQuickControls() }
        bindModeSwitcher()
        val galleryThumb = findViewById<android.widget.ImageView>(R.id.galleryThumb)
        val gallerySlot = findViewById<View>(R.id.captureGallerySlot)
        val alignModeDial = View.OnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            if (squareRailPx == 0) modeButton.alignWithGallery(gallerySlot.width)
        }
        gallerySlot.addOnLayoutChangeListener(alignModeDial)
        modeButton.addOnLayoutChangeListener(alignModeDial)
        galleryThumb.clipToOutline = true
        lastCapture = LastCaptureThumbnail(this) { _, _, thumb ->
            // Use the gallery glyph until a thumbnail is available.
            if (thumb != null) {
                galleryThumb.setPadding(0, 0, 0, 0)
                galleryThumb.scaleType = android.widget.ImageView.ScaleType.CENTER_CROP
                galleryThumb.setImageBitmap(thumb)
            } else {
                val pad = dp(15)
                galleryThumb.setPadding(pad, pad, pad, pad)
                galleryThumb.scaleType = android.widget.ImageView.ScaleType.FIT_CENTER
                galleryThumb.setImageResource(R.drawable.ic_gallery)
            }
        }
        galleryThumb.setOnClickListener {
            if (videoRecording) return@setOnClickListener
            closeFloatingPanels()
            if (lastCapture.open(this)) return@setOnClickListener
            // Nothing visible: with partial ("Select photos") or no photo
            // access, earlier captures are hidden, so re-offer full access.
            val missing = mediaReadPermissions().filter {
                checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
            }
            if (missing.isNotEmpty()) {
                setStatus("ALLOW ALL PHOTOS TO SHOW CAPTURES")
                requestPermissions(missing.toTypedArray(), MEDIA_PERMISSION)
            } else {
                setStatus("NO CAPTURES YET")
            }
        }
        gridQuick.setOnClickListener {
            selectGuide(if (gridEnabled) null else compositionGuide)
        }
        gridQuick.setOnLongClickListener { tile ->
            tile.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            toggleGuideStrip()
            true
        }
        histogramQuick.setOnClickListener {
            // Tap toggles the selected graph on/off; the mode is untouched.
            val next = ScopeUiState(histogramEnabled, scopeMode).onTap()
            histogramEnabled = next.enabled
            scopeMode = next.mode
            persistScopeSelection()
            controller.setRawHistogramEnabled(histogramEnabled)
            syncScopeVisibility()
            updateQuickControls()
            scheduleScope()
        }
        histogramQuick.setOnLongClickListener { tile ->
            // Long-press switches graphs, waking the scope when it was off.
            tile.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            val next = ScopeUiState(histogramEnabled, scopeMode).onLongPress()
            histogramEnabled = next.enabled
            scopeMode = next.mode
            persistScopeSelection()
            controller.setScopeMode(scopeMode)
            controller.setRawHistogramEnabled(histogramEnabled)
            rawScopeLive = false
            lastRawScopeMs = Long.MIN_VALUE
            syncScopeVisibility()
            updateQuickControls()
            scheduleScope()
            setStatus(scopeStatusLabel())
            true
        }
        findViewById<View>(R.id.dLightingQuick).setOnClickListener { cycleQuickDLighting() }
        findViewById<View>(R.id.monoQuick).setOnClickListener { cycleQuickMono() }
        findViewById<View>(R.id.frameQuick).apply {
            setOnClickListener { cycleQuickFrame() }
            setOnLongClickListener { lookPanel?.openFrame(); true }
        }
        levelQuick.setOnClickListener { toggleLevel() }
        aeMeteringQuick.setOnClickListener { cycleAeMeteringMode() }
        hdrPlusQuick.setOnClickListener { toggleHdrPlus() }
        hdrPlusQuick.setOnLongClickListener { cycleHdrPlusQuality(); true }
        mfsrQuick.setOnClickListener { toggleSharpMerge(MfsrEngine.MFSR) }
        lkrQuick.setOnClickListener { toggleSharpMerge(MfsrEngine.LKR) }
        findViewById<QuickControlTileView>(R.id.lkrHdrQuick).apply {
            showsChoice = true
            setOnClickListener {
                if (mfsrSettings.isOn(MfsrEngine.LKR)) cycleLkrHdr()
                else setStatus("HDR works with LK-R v2 • turn LK-R v2 on")
            }
        }
        findViewById<QuickControlTileView>(R.id.cropQuick).apply {
            showsChoice = true
            setOnClickListener { cycleOutputCrop() }
            setOnLongClickListener { openCropPicker(); true }
        }
        lkrQuick.setOnLongClickListener { tile ->
            tile.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            cycleLkrHdr()
            true
        }
        wireLkrZoomChip()
        ettrQuick.setOnClickListener { toggleEttr() }
        hdrQuick.setOnClickListener { toggleHdrEnabled() }
        timerQuick.setOnClickListener { cycleTimer() }
        releaseQuick.setOnClickListener { toggleReleaseMode() }
        findViewById<View>(R.id.resetTargetsQuick).setOnClickListener {
            // Releases the AE/AF hold (timed or indefinite padlock) and clears
            // the reticle immediately; the controller re-asserts unlocked AE/AF
            // on the camera thread and confirms via onMeteringReleased.
            meteringOverlay.clearTargets()
            focusPeakingOverlay.resetTarget()
            videoRecorder?.clearFocusPoint()
            encodedVideoRecorder?.clearFocusPoint()
            controller.resetMeteringTargets()
            setStatus("AE/AF RESET")
            hideQuickControls()
        }
        findViewById<View>(R.id.settingsButton).setOnClickListener {
            openPreviewPanel(PreviewPanelSwipe.Action.SETTINGS)
        }
    }

    /** onCreate stage: Tap-to-focus/meter and the manual slider row. */
    private fun wireTouchAndManualControls(viewfinder: AutoFitSurfaceView) {
        findViewById<RawViewfinder>(R.id.rawViewfinder)?.onShownZoom = { syncOverlaysToBox(viewfinder) }
        // Single tap (or joint drag) installs AF + AE together: one repeating
        // update + one AF START, retargeting instantly even while locked.
        // Dragging one square moves only that subsystem (AF rescans, AE re-meters).
        // Press-and-hold freezes AE + AF indefinitely (padlock badge) until a
        // same-spot double-tap or the AE/AF reset button releases it.
        // Overlay taps arrive in fitted-picture coords; the controller
        // normalizes by the full box, so warp them back first.
        meteringOverlay.onTapBoth = { x, y ->
            focusPeakingOverlay.setTarget(x, y, meteringOverlay)
            val (bx, by) = warpTapToBox(x, y, viewfinder)
            if (!focusRecorderAt(bx, by, viewfinder)) controller.setFocusAndMeteringPoint(bx, by)
        }
        meteringOverlay.onBothDragged = { x, y ->
            focusPeakingOverlay.setTarget(x, y, meteringOverlay)
            val (bx, by) = warpTapToBox(x, y, viewfinder)
            if (!focusRecorderAt(bx, by, viewfinder)) controller.setFocusAndMeteringPoint(bx, by)
        }
        meteringOverlay.onAfDragged = { x, y ->
            focusPeakingOverlay.setTarget(x, y, meteringOverlay)
            val (bx, by) = warpTapToBox(x, y, viewfinder)
            if (!focusRecorderAt(bx, by, viewfinder)) controller.setAfPoint(bx, by)
        }
        // The loupe follows the AF square live; the camera retargets on lift.
        meteringOverlay.onAfDragging = { x, y -> focusPeakingOverlay.setTarget(x, y, meteringOverlay) }
        meteringOverlay.onAeDragged = { x, y ->
            val (bx, by) = warpTapToBox(x, y, viewfinder)
            controller.setAePoint(bx, by)
        }
        meteringOverlay.onAfLockHold = { x, y ->
            focusPeakingOverlay.setTarget(x, y, meteringOverlay)
            val (bx, by) = warpTapToBox(x, y, viewfinder)
            if (!focusRecorderAt(bx, by, viewfinder)) controller.setFocusAndMeteringHold(bx, by)
        }
        meteringOverlay.onTargetsCleared = {
            focusPeakingOverlay.resetTarget()
            videoRecorder?.clearFocusPoint()
            encodedVideoRecorder?.clearFocusPoint()
            controller.resetMeteringTargets()
        }
        meteringOverlay.onOverlayTouched = { closeFloatingPanels() }
        wireCropPinch(meteringOverlay)
        meteringOverlay.onPanelSwipe = ::openPreviewPanel
        meteringOverlay.panelSwipeAllowed = { x, y ->
            val loc = IntArray(2).also(meteringOverlay::getLocationInWindow)
            previewSwipeAllowedAt(x + loc[0], y + loc[1])
        }
        lookPanel = LookPanel(this).apply { onAvailabilityChanged() }
        setupWbTintSlider()
        manualSlider.max = SLIDER_STEPS
        manualSlider.onProgressChanged = {
            val control = activeProgramAxis ?: activeManualControl
            if (control != null) {
                manualAuto.isEnabled = true
                // Moving the ruler is the override: the state button reads MANUAL at once.
                if (activeManualControl != null) refreshRulerStateButton(manual = true)
                refreshRuleSliderAccessibility()
                // Apply the newest position at a steady rate, even if touch events never pause.
                if (pendingSliderUpdate == null) {
                    pendingSliderUpdate = Runnable {
                        pendingSliderUpdate = null
                        when (control) {
                            activeProgramAxis -> onProgramAxisScrubbed(control, manualSlider.progress)
                            activeManualControl -> manualRangeFor(control)?.let { range ->
                                setManualValueFor(control, sliderValue(control, range, manualSlider.progress))
                            }
                            else -> Unit
                        }
                    }.also { manualSlider.postDelayed(it, SLIDER_UPDATE_INTERVAL_MS) }
                }
            }
        }
        manualSlider.onStartTracking = {
            cancelManualPanelHide()
            if (activeManualControl == ManualControl.FOCUS_DISTANCE) recordingTools.cancelFocusPull()
        }
        manualSlider.onStopTracking = { progress, changed ->
            val pending = pendingSliderUpdate
            cancelPendingSliderUpdate()
            if (changed) {
                val axis = activeProgramAxis
                if (axis != null) commitProgramAxis(axis, progress)
                else pending?.run()
            }
            scheduleManualPanelHide()
        }
        manualAuto.setOnClickListener {
            cancelPendingSliderUpdate()
            activeProgramAxis?.let {
                if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY) return@setOnClickListener
                saveProgramProfile(programProfile().copy(lockMode = ProgramLockMode.NONE))
                updateProgramChipStates()
                setStatus("PROGRAM • BOTH AUTO")
                hideManualControl()
                return@setOnClickListener
            }
            activeManualControl?.let { control ->
                // WB: AUTO also centres the tint ruler (its own reset button is gone).
                if (control == ManualControl.WHITE_BALANCE) findViewById<View>(R.id.wbTintReset)?.performClick()
                val automatic = manualRangeFor(control)?.automatic ?: true
                when {
                    !automatic -> {
                        setManualValueFor(control, null)
                        showManualControl(control, allowToggle = false)
                    }
                    rulerLockActive(control) -> toggleRulerLock(control)
                    else -> setStatus(rulerHint(control))
                }
            }
        }
        // Hold AUTO/RESET: every manual value back to Auto at once.
        // Hold the state button = lock (AF-ON on the focus ruler, AE-L on exposure rulers).
        manualAuto.setOnLongClickListener {
            val control = activeManualControl ?: return@setOnLongClickListener false
            toggleRulerLock(control)
            true
        }
        findViewById<View>(R.id.allAutoQuick).setOnClickListener {
            resetAllManualToAuto()
            hideQuickControls()
        }
        // PROGRAM ruler limits/metering editor shortcut; visible only while a PROGRAM axis is up.
        manualLimits.setOnClickListener {
            if (activeProgramAxis != null) showProgramPanel()
        }
        updateQuickControls()
        val notificationPermission = if (android.os.Build.VERSION.SDK_INT >= 33)
            listOf(Manifest.permission.POST_NOTIFICATIONS) else emptyList()
        val missingMedia = (mediaReadPermissions() + notificationPermission).filter {
            checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            // Camera first (grantResults[0]); photo access rides along so the
            // gallery seat can show captures from earlier installs.
            requestPermissions(arrayOf(Manifest.permission.CAMERA) + missingMedia, CAMERA_PERMISSION)
        } else if (missingMedia.isNotEmpty() && !lensPreferences().getBoolean(KEY_MEDIA_ASKED, false)) {
            lensPreferences().edit().putBoolean(KEY_MEDIA_ASKED, true).apply()
            requestPermissions(missingMedia.toTypedArray(), MEDIA_PERMISSION)
        } else if (notificationPermission.any {
                checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
            } && !lensPreferences().getBoolean("processing_notifications_asked", false)) {
            lensPreferences().edit().putBoolean("processing_notifications_asked", true).apply()
            requestPermissions(notificationPermission.toTypedArray(), 4109)
        }
        // The keep-up-to-date ask is no longer part of first-run setup: it
        // waits until the user has come back a few times (FirstUseAsks).
        val launchCount = lensPreferences().getInt(FirstUseAsks.KEY_LAUNCH_COUNT, 0) + 1
        lensPreferences().edit().putInt(FirstUseAsks.KEY_LAUNCH_COUNT, launchCount).apply()
        val askUpdates = FirstUseAsks.shouldAskUpdates(launchCount)
        if (!lensPreferences().getBoolean(KEY_LENS_SETUP_COMPLETE, false)) {
            // Lens discovery owns the screen, so a due ask waits until it is
            // off screen (fired from showLensSelection's dismiss paths).
            updateFlow.pendingConsent = askUpdates
            startLensSetup()
        } else if (askUpdates) {
            updateFlow.showConsent()
        }
        viewfinder.addOnLayoutChangeListener { view, left, top, right, bottom,
                                               oldLeft, oldTop, oldRight, oldBottom ->
            if (left != oldLeft || top != oldTop || right != oldRight || bottom != oldBottom) {
                view.post {
                    if (!isFinishing && !isDestroyed) {
                        syncMeteringOverlayToViewfinder(view)
                        syncGuideOverlayToViewfinder(view)
                    }
                }
            }
        }
    }

    /** onCreate stage: Photo box seating, update consent and the startup check. */
    private fun finishStartup() {
        // Photo 3:4 box seats between the islands: an island or panel size
        // change (first layout, font scale, panel growth) re-seats the box.
        // Size-guarded, so settled layouts never recurse.
        val captureHeader = findViewById<View>(R.id.topBar)
        captureHeader.layoutDirection = View.LAYOUT_DIRECTION_LTR
        val headerLeft = captureHeader.paddingLeft
        val headerRight = captureHeader.paddingRight
        val headerTop = captureHeader.paddingTop
        fun placeHeader(cutout: android.view.DisplayCutout?) {
            if (captureHeader.width == 0) return
            val location = IntArray(2)
            captureHeader.getLocationInWindow(location)
            val width = captureHeader.width
            val left = maxOf(headerLeft, (cutout?.safeInsetLeft ?: 0) + dp(4))
            val right = maxOf(headerRight, (cutout?.safeInsetRight ?: 0) + dp(4))
            val bounds = android.graphics.Rect()
            cutout?.boundingRects?.forEach { rect ->
                if (rect.top <= location[1] && rect.bottom > location[1]) bounds.union(rect)
            }
            var leftPadding = left
            var rightPadding = right
            var topPadding = headerTop
            var gap = dp(8)
            var leftColumn = 0
            var rightColumn = 0
            val groupStart = left + dp(68)
            val groupEnd = width - right - dp(4)
            if (!bounds.isEmpty) {
                val before = bounds.left - location[0] - dp(6)
                val after = bounds.right - location[0] + dp(6)
                when {
                    before - groupStart >= dp(64) && groupEnd - after >= dp(64) -> {
                        leftColumn = before - groupStart
                        rightColumn = groupEnd - after
                        gap = after - before
                    }
                    groupEnd - after >= dp(184) -> leftPadding = maxOf(left, after)
                    before - left >= dp(184) -> rightPadding = maxOf(right, width - before)
                    else -> topPadding += (bounds.bottom - location[1]).coerceAtLeast(0)
                }
            }
            if (captureHeader.paddingLeft != leftPadding || captureHeader.paddingRight != rightPadding ||
                captureHeader.paddingTop != topPadding) {
                captureHeader.setPadding(leftPadding, topPadding, rightPadding, captureHeader.paddingBottom)
            }
            fun sizeColumn(id: Int, size: Int, weight: Float = 0f) {
                val view = findViewById<View>(id)
                val params = view.layoutParams as LinearLayout.LayoutParams
                if (params.width == size && params.weight == weight) return
                params.width = size
                params.weight = weight
                view.layoutParams = params
            }
            sizeColumn(R.id.headerCutoutGap, gap)
            sizeColumn(R.id.meterCutoutGap, gap)
            sizeColumn(R.id.rawBadge, leftColumn, if (leftColumn == 0) 2f else 0f)
            // No hole to split around: chip and photo tool row share the bar evenly.
            sizeColumn(R.id.headerSensorGroup, leftColumn, if (leftColumn == 0) 1f else 0f)
            sizeColumn(R.id.status, rightColumn, if (rightColumn == 0) 1f else 0f)
            sizeColumn(R.id.headerMeterGroup, rightColumn, if (rightColumn == 0) 1f else 0f)
        }
        captureHeader.setOnApplyWindowInsetsListener { _, insets ->
            placeHeader(insets.displayCutout)
            insets
        }
        captureHeader.addOnLayoutChangeListener { _, l, _, r, _, oldLeft, _, oldRight, _ ->
            if (r - l != oldRight - oldLeft) {
                // Before this frame's draw, not inside the layout pass (requestLayout there costs a second pass).
                captureHeader.viewTreeObserver.addOnPreDrawListener(object : android.view.ViewTreeObserver.OnPreDrawListener {
                    override fun onPreDraw(): Boolean {
                        captureHeader.viewTreeObserver.removeOnPreDrawListener(this)
                        placeHeader(captureHeader.rootWindowInsets?.displayCutout)
                        return !captureHeader.isLayoutRequested
                    }
                })
            }
        }
        captureHeader.requestApplyInsets()
        findViewById<View>(R.id.topBar).addOnLayoutChangeListener { _, l, t, r, b, ol, ot, orr, ob ->
            if (!isVideoMode && (r - l != orr - ol || b - t != ob - ot)) {
                positionViewfinderOverlays()
            }
        }
        findViewById<View>(R.id.controlPanel).addOnLayoutChangeListener { _, l, t, r, b, ol, ot, orr, ob ->
            if (r - l != orr - ol || b - t != ob - ot) {
                // Video keeps its viewport, but the scope seat still follows
                // the panel or it ends up behind it.
                if (isVideoMode) seatScopeSlot() else positionViewfinderOverlays()
            }
        }
        val cameraRoot = findViewById<View>(R.id.controlPanel).parent as View
        cameraRoot.addOnLayoutChangeListener { _, l, t, r, b, ol, ot, orr, ob ->
            if (r - l != orr - ol || b - t != ob - ot) positionViewfinderOverlays()
        }
        findViewById<View>(R.id.controlPanel).post {
            positionViewfinderOverlays()
            cameraViewportReady = true
            startCameraWhenReady()
        }
        // The startup check below stays fully offline until the user opts
        // in. Consent itself is asked either above (returning users) or
        // once first-run lens discovery leaves the screen.
        updateFlow.maybeCheckOnStartup()
    }

    /** Read access the gallery seat needs to see captures it did not create this install. */
    private fun mediaReadPermissions(): List<String> =
        if (android.os.Build.VERSION.SDK_INT >= 33) {
            listOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VIDEO)
        } else {
            listOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (permissions.contains(Manifest.permission.POST_NOTIFICATIONS)) {
            lensPreferences().edit().putBoolean("processing_notifications_asked", true).apply()
        }
        if (requestCode == 4109) return
        if (requestCode == AUDIO_PERMISSION) {
            // Lazy mic grant for RAW video: granted -> start with sound,
            // denied -> record silent (legal .craw), never block video.
            val granted = grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
            if (videoStartPending) {
                videoStartPending = false
                if (encodedVideoEnabled) doStartEncodedVideo(withAudio = granted)
                else doStartVideo(withAudio = granted)
            } else {
                setStatus(if (granted) "MIC ON" else "MIC OFF • SILENT")
            }
            return
        }
        if (permissions.any { it in mediaReadPermissions() } && ::lastCapture.isInitialized) {
            lastCapture.refresh()
        }
        if (requestCode == MEDIA_PERMISSION) return
        if (requestCode == LOCATION_PERMISSION) {
            if (grantResults.any { it == PackageManager.PERMISSION_GRANTED }) {
                setGpsEnabled(true)
            } else {
                setGpsEnabled(false)
                setStatus("LOCATION DENIED • GPS OFF")
            }
            return
        }
        if (requestCode == CAMERA_PERMISSION && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startCameraWhenReady()
            // First-install path: WelcomeActivity only forwards here once camera access
            // is granted, but a direct MainActivity launch can reach this callback with
            // lens setup still pending (permission was missing when onCreate ran
            // showLensDiscovery and found nothing). Re-run discovery now that IDs are queryable.
            if (!lensPreferences().getBoolean(KEY_LENS_SETUP_COMPLETE, false)) {
                startLensSetup()
            }
        }
        else setStatus("CAMERA PERMISSION NEEDED")
    }

    @Deprecated("Use picker intent result for the sidecar folder grant")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: android.content.Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == PHOTO_LUT_PICK_REQUEST) {
            handlePhotoLutResult(resultCode, data)
            return
        }
        if (requestCode == EncodedVideoLutLibrary.PICK_REQUEST) {
            handleEncodedVideoLutResult(resultCode, data)
            return
        }
        if (requestCode == LENS_PROFILES_EXPORT_REQUEST) {
            lensProfilesTransfer.onExportResult(resultCode, data)
            return
        } else if (requestCode == LENS_PROFILES_IMPORT_REQUEST) {
            lensProfilesTransfer.onImportResult(resultCode, data)
            return
        }
        if (requestCode == SETTINGS_EXPORT_REQUEST) {
            settingsTransfer.onExportResult(resultCode, data)
            return
        } else if (requestCode == SETTINGS_IMPORT_REQUEST) {
            settingsTransfer.onImportResult(resultCode, data)
            return
        }
        if (requestCode == UPDATE_INSTALL_SOURCES) {
            updateFlow.onInstallSourcesResult()
            return
        }
        if (requestCode == RECORDING_TREE_REQUEST) {
            val tree = data?.data
            if (resultCode == RESULT_OK && tree != null) {
                val saved = RecordingFolderAccess.save(this, tree, data.flags)
                recordingFolderSettingsStatus?.text = recordingFolderText()
                setStatus(if (saved) "RECORDING FOLDER SAVED" else "FOLDER ACCESS NOT SAVED")
            } else {
                setStatus("RECORDING FOLDER UNCHANGED")
            }
            return
        }
        if (requestCode == SIDECAR_TREE_REQUEST && resultCode == RESULT_OK) {
            val tree: Uri? = data?.data
            if (tree != null) {
                SidecarTreeAccess.saveTreeUri(this, tree)
                sidecarSettingsStatus?.text = sidecarFolderText()
                setStatus("SIDECARS • SAME FOLDER")
            } else {
                setStatus("SIDECAR FOLDER NOT CHOSEN")
            }
        }
    }

    internal fun recordingFolderText(): String {
        val tree = RecordingFolderAccess.writableTreeUri(this)
        if (tree != null) {
            val path = SidecarTreeAccess.displayPath(tree)?.trimEnd('/')
            val destination = if (path != null && RecordingFolderAccess.needsRawLensChild(path)) "$path/RawLens"
                else path ?: "Selected folder"
            return "Recording folder: $destination"
        }
        return if (RecordingFolderAccess.savedTreeUri(this) != null)
            "Recording folder unavailable — reconnect drive or choose a folder"
        else "Recording folder: Downloads/RawLens"
    }

    internal fun pickRecordingFolder() {
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(RecordingFolderAccess.pickerIntent(this), RECORDING_TREE_REQUEST)
        } catch (_: Exception) { setStatus("FOLDER PICKER UNAVAILABLE") }
    }

    internal fun sidecarFolderText(): String {
        val tree = SidecarTreeAccess.savedTreeUri(this)
        return if (tree != null && SidecarTreeAccess.hasWriteAccess(this, tree)) {
            "Gyro sidecars: same folder as DNGs " +
                "(${(SidecarTreeAccess.displayPath(tree) ?: "granted folder")}/<burst>)"
        } else {
            "Gyro sidecars: Download/RawLens/<burst> " +
                "(grant the photo folder to save next to DNGs)"
        }
    }

    internal fun pickSidecarFolder() {
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(
                SidecarTreeAccess.pickerIntent(this, contentResolver),
                SIDECAR_TREE_REQUEST
            )
        } catch (_: Exception) {
            setStatus("FOLDER PICKER UNAVAILABLE")
        }
    }

    override fun onResume() {
        super.onResume()
        askCancelMerges()
        // Dialogs/pickers shown while paused (permissions, folder grant, lens
        // discovery alerts) pop the system bars back; hide them again every
        // time we come back so first install is fullscreen without a restart.
        ImmersiveMode.apply(window)
        activityResumed = true
        lensPreferences().registerOnSharedPreferenceChangeListener(prepareChangedVideo)
        chromeBlur?.setResumed(true)
        if (::lastCapture.isInitialized) lastCapture.start()
        MemoryLeakDiagnostics.sampleAsync("activity-resumed")
        DeviceImpactProbe.setForeground(true)
        DeviceImpactProbe.startFrameTracking(window)
        startCameraWhenReady()
        if (gpsEnabled()) gpsProvider?.start()
        if (orientationListener.canDetectOrientation()) orientationListener.enable()
        if (levelEnabled) levelTracker?.start()
        scheduleScope()
        if (isVideoMode) scheduleVideoHud()
        applyPowerSave()
        registerReceiver(powerSaveReceiver, IntentFilter(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED))
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        // AlertDialogs (lens discovery, errors) clear immersive flags when
        // they take focus; restore fullscreen when focus comes back.
        if (hasFocus) ImmersiveMode.apply(window)
    }

    /**
     * Volume up/down act as a shutter button. The event is consumed so the system
     * volume never changes and the volume panel never appears. Repeats from a held
     * key are ignored: one press is one capture, like tapping the shutter.
     */
    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        if (::controller.isInitialized) controller.onUserActivity()
        if ((keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) &&
            event.repeatCount == 0
        ) {
            triggerCapture(findViewById(R.id.shutter), forceBurst = false)
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    /** Camera closes still running on the camera thread; [startCameraWhenReady] waits for them. */
    internal var pendingPauseStops = 0

    internal fun startCameraWhenReady() {
        if (pendingPauseStops > 0 || isFinishing || isDestroyed) return
        // The recorder owns the camera while video state exists (rolling or
        // stopping): a stills start here would STEAL the session and kill the
        // take silently (no frames, audio keeps running). Never touch it.
        if (videoRecording || videoRecorder != null || (encodedVideoRecorder != null && !encodedVideoCameraFree)) {
            Log.i(LOG_TAG, "startCameraWhenReady suppressed: video owns camera")
            return
        }
        // Settings is fullscreen: the camera stays closed until it is dismissed.
        if (settingsDialog != null && pauseCameraInSettings()) {
            Log.i(LOG_TAG, "startCameraWhenReady suppressed: settings open")
            return
        }
        if (activityResumed && cameraViewportReady &&
            checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        ) {
            controller.start()
        }
    }

    /** System battery saver throttles the RAW viewfinder (15 fps, <=640p). */
    private val powerSaveReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == PowerManager.ACTION_POWER_SAVE_MODE_CHANGED) applyPowerSave()
        }
    }

    private fun applyPowerSave() {
        val saver = getSystemService(PowerManager::class.java)?.isPowerSaveMode == true
        findViewById<RawViewfinder>(R.id.rawViewfinder)?.setPowerSave(saver)
        findViewById<BguViewfinder>(R.id.bguViewfinder)?.setPowerSave(saver)
    }

    override fun onPause() {
        activityResumed = false
        lensPreferences().unregisterOnSharedPreferenceChangeListener(prepareChangedVideo)
        chromeBlur?.setResumed(false)
        finishPanoramaSweep()
        recordingTools.stop()
        videoDebugRunnable?.let { videoDebugOverlay.removeCallbacks(it) }
        videoDebugRunnable = null
        if (::lastCapture.isInitialized) lastCapture.stop()
        DeviceImpactProbe.setForeground(false)
        DeviceImpactProbe.stopFrameTracking(window)
        runCatching { unregisterReceiver(powerSaveReceiver) }
        gpsProvider?.stop()
        orientationListener.disable()
        levelTracker?.stop()
        countdownRunnable?.let(window.decorView::removeCallbacks)
        countdownRunnable = null
        // A recording must be finalized before the stills session tears down;
        // no preview rearm while the activity is going away.
        if (videoRecording) stopVideoRecording(rearmPreview = false)
        scopeRunnable?.let(histogramView::removeCallbacks)
        scopeRunnable = null
        pendingPauseStops++
        controller.stopAfterPause {
            pendingPauseStops--
            if (!activityResumed && !isDestroyed) DeviceImpactProbe.auditBackground(citizenshipExtra())
            startCameraWhenReady()
        }
        // PSS sample off-thread (jank); the report itself is counter-only and UI-safe.
        MemoryLeakDiagnostics.sampleAsync("activity-paused")
        MemoryLeakDiagnostics.dumpReport()
        DeviceImpactProbe.auditStorage(this)
        super.onPause()
    }

    /** Resource state for background/shutdown audits; never throws. */
    private fun citizenshipExtra(): String = runCatching {
        "camera=${if (controller.isRunning()) "open" else "closed"} " +
            "gps=${if (gpsProvider?.isRunning() == true) "on" else "off"} " +
            "video=$videoRecording encodedVideo=${encodedVideoRecorder != null} rawvid=${videoRecorder != null}"
    }.getOrDefault("camera=? gps=?")

    override fun onDestroy() {
        PanoramaJobs.listener = null
        photoCaptureFeedback?.close()
        photoCaptureFeedback = null
        recordingTools.close()
        gpsProvider?.close()
        lensDiscovery.close()
        if (::lastCapture.isInitialized) lastCapture.release()
        // Safety net only (onPause already stops cleanly): never leak the
        // container handle; the file stays valid, just shorter.
        try {
            videoDebugRunnable?.let { videoDebugOverlay.removeCallbacks(it) }
            videoDebugRunnable = null
            videoRecorder?.stop()
        } catch (_: Exception) {
        }
        try {
            encodedVideoRecorder?.stop()
        } catch (_: Exception) {
        }
        videoRecorder = null
        encodedVideoRecorder = null
        controller.destroy()
        findViewById<RawViewfinder>(R.id.rawViewfinder).dispose()
        findViewById<BguViewfinder>(R.id.bguViewfinder)?.dispose()
        findViewById<EncodedVideoPreviewView>(R.id.recordPreview)?.dispose()
        MemoryLeakDiagnostics.stopPeriodic()
        MemoryLeakDiagnostics.dumpReport()
        // Off the UI thread: the PSS read alone takes ~200 ms (323 ms destroy, Pixel 8 Pro 2026-12-17).
        MemoryLeakDiagnostics.sampleAsync("activity-destroyed")
        DeviceImpactProbe.auditShutdown(citizenshipExtra())
        DeviceImpactProbe.auditStorage(this)
        DeviceImpactProbe.stopHeartbeat()
        super.onDestroy()
    }

    private var wideCaptureViewport = false

    /** Pixel count of the live RAW stream; labels the LK-R resolution chip. */
    internal var captureRawPixels = 0L
    private var viewportLayoutPosted = false

    /** Width of the side rail on square screens ([SquareLayout]); 0 = controls at the bottom. */
    internal var squareRailPx = 0
    internal var chromeBlur: ChromeBlur? = null

    /**
     * Centres the bottom panel in a phone-width column on wide screens and shrinks the
     * resolution chip and mode dial when the capture row is too narrow for them
     * ([ChromeFit]). Returns true when a size changed (a measure pass is needed).
     */
    internal fun fitBottomChromeWidth(
        panel: View = findViewById(R.id.controlPanel),
        rootWidth: Int = (panel.parent as View).width,
    ): Boolean {
        if (rootWidth <= 0 || !::modeButton.isInitialized) return false
        val density = resources.displayMetrics.density
        var changed = false
        if (squareRailPx > 0) {
            // The rail gives the dial a row of its own; the chip keeps its full size.
            val fit = minOf(1f, dp(76).toFloat() / modeButton.preferredSizePx())
            if (modeButton.fitScale != fit) { modeButton.fitScale = fit; changed = true }
            return changed
        }
        val inset = ChromeFit.sideInsetPx(rootWidth, density)
        if (panel.paddingStart != inset || panel.paddingEnd != inset) {
            panel.setPaddingRelative(inset, panel.paddingTop, inset, panel.paddingBottom)
            changed = true
        }
        val chip = findViewById<View>(R.id.lkrResChip)
        val chipShown = chip != null && chip.visibility != View.GONE
        val scale = ChromeFit.captureRowScale(
            rowWidthPx = rootWidth - 2 * inset,
            shutterPx = resources.getDimensionPixelSize(R.dimen.shutter_ring_size),
            chipPx = if (chipShown) dp(LKR_RES_CHIP_DP) else 0,
            dialPx = modeButton.preferredSizePx(),
            density = density,
        )
        if (modeButton.fitScale != scale) {
            modeButton.fitScale = scale
            changed = true
        }
        chip?.layoutParams?.let { params ->
            val size = (dp(LKR_RES_CHIP_DP) * scale).toInt()
            if (params.width != size || params.height != size) {
                params.width = size
                params.height = size
                chip.layoutParams = params
                changed = true
            }
        }
        return changed
    }

    private fun positionViewfinderOverlays() {
        val decor = window.decorView
        if (decor.isInLayout) {
            if (!viewportLayoutPosted) {
                viewportLayoutPosted = true
                decor.post {
                    viewportLayoutPosted = false
                    if (!isFinishing && !isDestroyed) positionViewfinderOverlays()
                }
            }
            return
        }
        val panel = findViewById<LinearLayout>(R.id.controlPanel)
        val viewfinder = findViewById<AutoFitSurfaceView>(R.id.viewfinder)
        val topBar = findViewById<ViewGroup>(R.id.topBar)
        val root = panel.parent as View
        // ISP preview SurfaceView: always VISIBLE (its surface is a session output); the
        // RAW/BGU VF media-overlay surfaces cover it unless an ISP preview toggle shows it.
        // Fill the exact viewport: letterboxing (fillViewport=false + 3:4) leaves a
        // black strip between the preview and the bottom panel on tall screens.
        viewfinder.fillViewport = true
        // The camera UI is portrait-locked. Establish the 3:4 viewbox before the camera session
        // is opened so a cold start (including phone flat/upside-down) never gets measured first
        // as an unconstrained tall preview view. Camera stream selection can then use stable 4:3
        // portrait geometry from its very first frame.
        controller.onCaptureSurfaceSize = { width, height ->
            if (captureRawPixels != width.toLong() * height) {
                captureRawPixels = width.toLong() * height
                updateLkrZoomChip()
            }
            val wide = kotlin.math.abs(width.toDouble() / height - 16.0 / 9.0) < 0.02
            if (wideCaptureViewport != wide) {
                wideCaptureViewport = wide
                positionViewfinderOverlays()
            }
        }
        viewfinder.setAspectRatio(if (wideCaptureViewport) 9 else 3, if (wideCaptureViewport) 16 else 4)
        val square = SquareLayout.plan(root.width, root.height, resources.displayMetrics.density)
        if (square != null) buildSquareRail(panel, square)
        // Reserve real screen space for controls.  The preview and its overlays are measured
        // only in the remaining viewport, so neither the image nor the thirds grid continues
        // behind ISO/shutter controls.
        if (fitBottomChromeWidth(panel, root.width)) {
            // New sizes need a measure pass before the height below means anything.
            panel.post { if (!isFinishing && !isDestroyed) positionViewfinderOverlays() }
        }
        // minimumHeight includes the previous layout's spare space. Derive the
        // intrinsic vertical stack instead, so resizing can shrink the island too.
        var contentHeight = panel.paddingTop + panel.paddingBottom
        for (i in 0 until panel.childCount) {
            val child = panel.getChildAt(i)
            // Weighted spacers only absorb the spare height.
            if (child.visibility == View.GONE || child is android.widget.Space) continue
            val margins = child.layoutParams as ViewGroup.MarginLayoutParams
            contentHeight += child.measuredHeight + margins.topMargin + margins.bottomMargin
        }
        val naturalPanelHeight = contentHeight.coerceAtLeast(resources.getDimensionPixelSize(R.dimen.capture_panel_min_height))
        var panelHeight = naturalPanelHeight
        // Square islands meet the preview exactly: they must not cover the
        // picture, or the visible field of view is smaller than the saved one.
        val sealOverlap = 0
        // Photo, RAW video and Encoded Video share one 3:4 viewport between the
        // same two islands, so the frame never moves on the mode switch.
        val noTopIsland = topBar.visibility != View.VISIBLE
        val viewfinderParams = FrameLayout.LayoutParams(viewfinder.layoutParams as FrameLayout.LayoutParams).apply {
            if (square != null) {
                // Side rail: the picture has the full height, centred in what the rail leaves.
                val (w, h) = SquareLayout.picture(square.pictureAreaPx, root.height, wideCaptureViewport)
                width = w
                height = h
                gravity = Gravity.TOP or Gravity.LEFT
                leftMargin = (square.pictureAreaPx - w) / 2
                topMargin = (root.height - h) / 2
                panelHeight = 0
            } else if (noTopIsland) {
                // No top island to seat against: full-bleed viewport, only
                // the bottom island reserves space.
                width = ViewGroup.LayoutParams.MATCH_PARENT
                height = (root.height - panelHeight + sealOverlap).coerceAtLeast(0)
                gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
                topMargin = 0
            } else {
                // Exact 3:4 viewport between the islands so the
                // preview matches the saved frame (cover == fit, no side
                // crop). Always full-width and bottom-aligned; excess height
                // tucks behind the opaque top island instead of leaving side
                // gutters. Missing measurements keep full-bleed until
                // layout settles.
                val topBarHeight = topBar.height.takeIf { it > 0 } ?: dp(72)
                val initialBox = PhotoViewfinderBox.compute(
                    root.width, root.height, topBarHeight, naturalPanelHeight, sealOverlap, wideCaptureViewport
                )
                panelHeight = naturalPanelHeight + (initialBox?.spare ?: 0)
                val box = PhotoViewfinderBox.compute(
                    root.width, root.height, topBarHeight, panelHeight, sealOverlap, wideCaptureViewport
                )
                if (box != null) {
                    width = box.width
                    height = box.height
                    gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
                    topMargin = box.topMargin
                } else {
                    width = ViewGroup.LayoutParams.MATCH_PARENT
                    height = (root.height - panelHeight + sealOverlap).coerceAtLeast(0)
                    gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
                    topMargin = 0
                }
            }
        }
        if (square == null && panel.minimumHeight != panelHeight) panel.minimumHeight = panelHeight
        setFrameLayoutIfChanged(viewfinder, viewfinderParams)
        viewfinder.translationX = 0f
        viewfinder.translationY = 0f
        syncMeteringOverlayToViewfinder(viewfinder)
        syncGuideOverlayToViewfinder(viewfinder)
        val sideInset = if (square != null) dp(8) else ChromeFit.sideInsetPx(root.width, resources.displayMetrics.density)
        val endInset = sideInset + squareRailPx
        setFrameLayoutIfChanged(manualPanel, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, wrapContent(), Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply {
            marginStart = sideInset
            marginEnd = endInset
            bottomMargin = panelHeight + dp(8)
        })
        setFrameLayoutIfChanged(quickPanel, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            wrapContent(), Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply {
            marginStart = sideInset
            marginEnd = endInset
            bottomMargin = panelHeight + dp(8)
            topMargin = if (topBar.visibility == View.VISIBLE) topBar.height + dp(8) else dp(8)
        })
        updateOverlayStack()
        guideOverlay.setContentInsets(top = 0, end = 0, bottom = 0)
        applyDeviceOrientation(deviceOrientationDegrees, animate = false)
    }

    // Every caller (panels, shutter, crop, rotation) seats through the one
    // rotation-aware path: a separate margin writer here used to drop the
    // quarter-turn lift and park the landscape scope behind the panel.
    internal fun updateOverlayStack() {
        val selected = activeProgramAxis ?: activeManualControl
        isoControl.isSelected = selected == ManualControl.ISO
        shutterControl.isSelected = selected == ManualControl.SHUTTER
        wbControl.isSelected = selected == ManualControl.WHITE_BALANCE
        focusControl.isSelected = selected == ManualControl.FOCUS_DISTANCE
        evControl.isSelected = selected == ManualControl.EXPOSURE_COMPENSATION
        seatScopeSlot()
    }

    private fun applyDeviceOrientation(degrees: Int, animate: Boolean) {
        deviceOrientationDegrees = degrees
        if (::meteringOverlay.isInitialized) meteringOverlay.panelGestureOrientationDegrees = degrees
        if (::controller.isInitialized) controller.onDeviceOrientationChanged(degrees)

        // Keep a single portrait activity/camera session.  Every foreground control rotates
        // around its own center, while its position and touch target remain stable.
        val desired = -degrees.toFloat()
        val delta = ((desired - controlRotationDegrees + 540f) % 360f) - 180f
        controlRotationDegrees += delta
        rotatingControls().forEach { view ->
            if (view is RotatingContent) {
                view.contentRotation = controlRotationDegrees
            } else {
                view.animate().cancel()
                if (animate) view.animate().rotation(controlRotationDegrees).setDuration(180L).start()
                else view.rotation = controlRotationDegrees
            }
        }
        wholeRotatingOverlays().forEach { view ->
            view.animate().cancel()
            // Scopes snap: mid-turn their diagonal footprint outgrows the
            // seat (portrait or quarter-turn lift) and dips behind the panel.
            if (animate && view !in scopeViews()) {
                view.animate().rotation(controlRotationDegrees).setDuration(180L).start()
            } else {
                view.rotation = controlRotationDegrees
            }
        }
        // Fixed labels must never carry rotation from a previous state: pin to 0 so
        // topBar / info-row text always stays inside its bar and visible.
        fixedOrientationViews().forEach { view ->
            view.animate().cancel()
            view.rotation = 0f
            (view as? RotatingContent)?.contentRotation = 0f
        }
        if (::lensSwitcher.isInitialized) {
            for (index in 0 until lensSwitcher.childCount) {
                (lensSwitcher.getChildAt(index) as? RotatingContent)?.contentRotation =
                    controlRotationDegrees
            }
        }
        (findViewById<View>(R.id.lkrZoomChip) as? RotatingContent)?.contentRotation = controlRotationDegrees
        (findViewById<View>(R.id.lkrResChip) as? RotatingContent)?.contentRotation = controlRotationDegrees
        if (::quickPanel.isInitialized) turnQuickPanel()
        lookPanel?.onOrientationChanged()
        findViewById<PanoramaOverlay>(R.id.panoramaOverlay)?.setHold(degrees, controlRotationDegrees)
        val proHud = isVideoMode to proVideoHudActive()
        if (proHudShown != proHud) {
            proHudShown = proHud
            onProVideoHudChanged()
        }
        positionWholeRotatedPanels()
        placeTopInfoStack()
    }

    /** Keep diagnostics and the scope clear of the top controls and capture panel. */
    internal fun positionWholeRotatedPanels() {
        val quarterTurn = deviceOrientationDegrees == 90 || deviceOrientationDegrees == 270
        val debugParams = (debugOverlay.layoutParams as? FrameLayout.LayoutParams)
            ?: FrameLayout.LayoutParams(wrapContent(), wrapContent())
        debugParams.gravity = Gravity.TOP or Gravity.START
        debugParams.leftMargin = dp(16)
        // A 90-degree rotation makes the visual height equal to the measured width. Add half
        // that difference so the rotated panel stays below the top bar instead of leaving text
        // outside the screen.
        val debugRotationInset = if (quarterTurn && debugOverlay.width > debugOverlay.height) {
            (debugOverlay.width - debugOverlay.height) / 2
        } else 0
        debugParams.topMargin = dp(96) + debugRotationInset
        debugOverlay.layoutParams = debugParams
        debugOverlay.translationX = 0f
        debugOverlay.translationY = 0f
        if (::rawVfDebugOverlay.isInitialized) {
            val vfParams = (rawVfDebugOverlay.layoutParams as? FrameLayout.LayoutParams)
                ?: FrameLayout.LayoutParams(wrapContent(), wrapContent())
            vfParams.gravity = Gravity.TOP or Gravity.START
            vfParams.leftMargin = dp(16)
            val vfRotationInset = if (quarterTurn && rawVfDebugOverlay.width > rawVfDebugOverlay.height) {
                (rawVfDebugOverlay.width - rawVfDebugOverlay.height) / 2
            } else 0
            vfParams.topMargin = dp(96) + vfRotationInset
            rawVfDebugOverlay.layoutParams = vfParams
            rawVfDebugOverlay.translationX = 0f
            rawVfDebugOverlay.translationY = 0f
        }
        if (::videoDebugOverlay.isInitialized) {
            val vdParams = (videoDebugOverlay.layoutParams as? FrameLayout.LayoutParams)
                ?.let { FrameLayout.LayoutParams(it) }
                ?: FrameLayout.LayoutParams(wrapContent(), wrapContent())
            if (quarterTurn) {
                // Landscape: ride the user's top edge (the portrait side edge
                // the user holding the rotated phone sees as top), over the
                // viewfinder just below the black top band: START for 90, END
                // for 270. The strip is nearly full-width, so plain edge
                // gravity would still pivot near screen center: pull the
                // bounds off-screen by half the width/height difference so
                // the rotated bar lands exactly on the edge.
                val onStart = deviceOrientationDegrees == 90
                vdParams.gravity = Gravity.TOP or
                    (if (onStart) Gravity.START else Gravity.END)
                val vdSideInset =
                    if (videoDebugOverlay.width > videoDebugOverlay.height) {
                        (videoDebugOverlay.width - videoDebugOverlay.height) / 2
                    } else 0
                val topBar = findViewById<View>(R.id.topBar)
                val visibleTop = if (topBar.visibility == View.VISIBLE) topBar.bottom else 0
                vdParams.topMargin = visibleTop + dp(12) + vdSideInset
                vdParams.bottomMargin = 0
                // Keep measurement margins stable. Negative margins change the
                // available text width and can trigger repeated wrapping/reseating.
                vdParams.marginStart = dp(16)
                vdParams.marginEnd = dp(16)
            } else {
                vdParams.gravity = Gravity.TOP or Gravity.END
                val topBar = findViewById<View>(R.id.topBar)
                vdParams.topMargin = (if (topBar.visibility == View.VISIBLE) topBar.bottom else 0) + dp(12) + videoHudTopPx()
                vdParams.bottomMargin = 0
                vdParams.marginStart = 0
                vdParams.marginEnd = dp(16)
            }
            setFrameLayoutIfChanged(videoDebugOverlay, vdParams)
            val rotationInset = if (quarterTurn) {
                (videoDebugOverlay.width - videoDebugOverlay.height) / 2f
            } else 0f
            videoDebugOverlay.translationX = when (deviceOrientationDegrees) {
                90 -> videoHudTopPx() - rotationInset
                270 -> rotationInset - videoHudTopPx()
                else -> 0f
            }
            videoDebugOverlay.translationY = 0f
        }
        // The audio line is part of the stats text now: no separate meter seat.
        if (!::waveformView.isInitialized) return
        seatScopeSlot()
    }

    /**
     * Seats the shared histogram/waveform slot above the capture panel.
     * Size and place come from the picture, never from the measured scope, so a hidden or not yet
     * laid out scope is seated right too. Before the first layout there is no picture: its overlay
     * calls back once it has a size.
     */
    internal fun seatScopeSlot() {
        if (window.decorView.isInLayout) {
            window.decorView.post { if (!isFinishing && !isDestroyed) seatScopeSlot() }
            return
        }
        if (!::histogramView.isInitialized || !::waveformView.isInitialized ||
            !::manualPanel.isInitialized) return
        val quarterTurn = deviceOrientationDegrees == 90 || deviceOrientationDegrees == 270
        val panelHeight = if (squareRailPx > 0) 0 else bottomChromePx().takeIf { it > 0 }
            ?: resources.getDimensionPixelSize(R.dimen.capture_panel_min_height)
        val floatingPanel = when {
            manualPanel.visibility == View.VISIBLE -> manualPanel
            quickPanelOpen -> quickPanel
            else -> null
        }
        val floatingHeight = floatingPanel?.let {
            it.height.takeIf { height -> height > 0 } ?: dp(if (it === manualPanel) 48 else 168)
        } ?: 0
        val floatingBottomMargin = (floatingPanel?.layoutParams as? FrameLayout.LayoutParams)?.bottomMargin
        val scopeAnchor = floatingBottomMargin?.plus(floatingHeight) ?: panelHeight
        val baseBottomMargin = scopeAnchor + dp(SCOPE_GAP_DP)

        // The zoom chip's labels rotate inside the view, so its clearance has no rotation inset.
        findViewById<View>(R.id.lkrZoomChip)?.let { chip ->
            (chip.layoutParams as? FrameLayout.LayoutParams)?.let { params ->
                val chipBottom = panelHeight + dp(16) +
                    (if (floatingPanel != null) floatingHeight + dp(12) else 0)
                val chipEnd = dp(8) + squareRailPx
                if (params.bottomMargin != chipBottom || params.marginEnd != chipEnd) {
                    params.bottomMargin = chipBottom
                    params.marginEnd = chipEnd
                    chip.layoutParams = params
                }
            }
        }
        placeVideoHud()
        val scope = activeScopeView()
        // The scope fills the thirds cell of the picture in its corner, clear of the grid lines, the crop
        // bars and, sideways in video, the HUD's bottom bar. Computed from scratch every time, so
        // repeated rotations never drift.
        val root = scope.parent as? View
        if (root == null || root.width <= 0 || guideOverlay.width <= 0 || guideOverlay.height <= 0) return // onSizeChanged seats it
        val picture = guideOverlay.gridFrame()
        val viewWidth = guideOverlay.width
        val viewHeight = guideOverlay.height
        val hudBar = if (proVideoHudActive()) videoHudTopPx() else 0
        val left = maxOf(picture[0].toInt(), hudBar)
        val right = minOf(picture[2].toInt(), viewWidth - hudBar)
        val bottom = minOf(picture[3].toInt(), viewHeight)
        val column = (picture[2] - picture[0]) / 3f
        val row = (picture[3] - picture[1]) / 3f
        // Video landscape: the stats strip owns the user-top edge, so the
        // scope yields to the opposite edge (90° only — at 270° the strip is
        // already opposite). Photo mode always keeps START.
        val yieldEnd = isVideoMode && deviceOrientationDegrees == 90
        val clearance = (ScopeStyle.GRID_CLEARANCE_DP * resources.displayMetrics.density).toInt()
        val across = (if (yieldEnd) right - (picture[2] - column).toInt() else (picture[0] + column).toInt() - left) -
            dp(SCOPE_EDGE_DP) - clearance
        val down = bottom - (picture[3] - row).toInt() - dp(SCOPE_GAP_DP) - clearance
        val (widthPx, heightPx) = if (quarterTurn) ScopeSlot.size(down, across)
            else ScopeSlot.size(across, down)
        val abovePanel = maxOf(baseBottomMargin, root.height - guideOverlay.top - bottom + dp(SCOPE_GAP_DP))
        val bottomMargin = ScopeSlot.bottomMarginPx(quarterTurn, widthPx, heightPx, abovePanel)
        val edge = dp(SCOPE_EDGE_DP) + if (yieldEnd) root.width - guideOverlay.left - right else guideOverlay.left + left
        val sideMargin = ScopeSlot.sideMarginPx(quarterTurn, widthPx, heightPx, edge)
        scopeViews().forEach { view ->
            (view.layoutParams as? FrameLayout.LayoutParams)?.let { params ->
                params.width = widthPx
                params.height = heightPx
                params.gravity = Gravity.BOTTOM or (if (yieldEnd) Gravity.END else Gravity.START)
                params.marginStart = if (yieldEnd) 0 else sideMargin
                params.marginEnd = if (yieldEnd) sideMargin else 0
                params.bottomMargin = bottomMargin
                view.layoutParams = params
            }
            view.translationX = 0f
            view.translationY = 0f
        }
    }

    private fun rotatingControls(): List<View> = listOfNotNull(
        findViewById(R.id.settingsButton),
        findViewById(R.id.isoControl),
        findViewById(R.id.shutterControl), findViewById(R.id.wbControl),
        findViewById(R.id.focusControl), findViewById(R.id.evControl),
        findViewById(R.id.afOnButton), findViewById(R.id.aeLockButton),
        findViewById(R.id.focusMarkA), findViewById(R.id.focusMarkB),
        findViewById(R.id.focusPullDuration), findViewById(R.id.recordingPreviewSleep),
        // dngInfo/sensorInfo intentionally fixed: wide thin singleLine labels
        // cannot fit 90-degree canvas-rotated text in their bounds and would
        // clip to invisible. Keep horizontal so they stay visible in the top bar.
        // flashControl is GONE (torch lives on the top bar) so it never rotates.
        findViewById(R.id.galleryThumb),
        findViewById(R.id.quickButton), findViewById(R.id.modeButton),
        findViewById(R.id.modePhoto), findViewById(R.id.modeVideo), findViewById(R.id.modeNight),
        findViewById(R.id.modePanorama),
        findViewById(R.id.manualLimitsButton),
        findViewById(R.id.manualControlSlider),
        findViewById(R.id.manualAutoButton)
    )

    /** Debug overlays + scope rotate with the device; top/bottom status labels
     * stay fixed horizontal so wide thin text never clips off-screen. */
    private fun wholeRotatingOverlays(): List<View> = listOfNotNull(
        findViewById(R.id.debugOverlay),
        findViewById(R.id.rawVfDebugOverlay),
        findViewById(R.id.videoDebugOverlay),
        findViewById(R.id.histogramView),
        findViewById(R.id.waveformView)
    )

    /** Wide thin status labels stay fixed horizontal in the top bar so
     * rotated text can never clip them to invisible. */
    private fun fixedOrientationViews(): List<View> = listOfNotNull(
        findViewById(R.id.rawBadge),
        findViewById(R.id.rawSpotReading),
        findViewById(R.id.status),
        findViewById(R.id.dngInfo),
        findViewById(R.id.sensorInfo)
    )

    /**
     * Cover picture rect in [boxW]x[boxH] box coords: the same aspect-fill
     * the renderers present, recomputed from the last presented frame so a
     * layout change aligns overlays synchronously. Spans the box and
     * overflows it symmetrically (negative origin) on the cropped axis.
     * Full box until the first frame arrives.
     */
    private fun vfContentRectFor(boxW: Int, boxH: Int): Rect {
        if (vfFrameW > 0 && vfFrameH > 0 && boxW > 0 && boxH > 0) {
            try {
                val f = VfAspectFit.fill(boxW, boxH, vfFrameW, vfFrameH, vfFrameRot)
                return Rect(f[0], f[1], f[0] + f[2], f[1] + f[3])
            } catch (_: IllegalArgumentException) {
            }
        }
        return Rect(0, 0, boxW.coerceAtLeast(0), boxH.coerceAtLeast(0))
    }

    /**
     * Where the whole picture lies on the [box], as the viewfinder shows it now: LK-R zoom, crop mode and the steady
     * viewfinder make it larger than the box and can shift it.
     */
    private fun shownPictureRect(box: View): RectF {
        val cover = vfContentRectFor(box.width, box.height)
        val raw = findViewById<RawViewfinder>(R.id.rawViewfinder)?.takeIf { it.visibility == View.VISIBLE && it.alpha > 0f }
        val shown = raw?.shown ?: floatArrayOf(box.scaleX, 0f, 0f)
        val r = VfView.onScreen(floatArrayOf(cover.left.toFloat(), cover.top.toFloat(), cover.right.toFloat(), cover.bottom.toFloat()),
            shown[0], shown[1], shown[2])
        return RectF(r[0], r[1], r[2], r[3])
    }

    private fun setFrameLayoutIfChanged(view: View, params: FrameLayout.LayoutParams) {
        val old = view.layoutParams as? FrameLayout.LayoutParams
        if (old != null && old.width == params.width && old.height == params.height &&
            old.gravity == params.gravity && old.leftMargin == params.leftMargin &&
            old.topMargin == params.topMargin && old.rightMargin == params.rightMargin &&
            old.bottomMargin == params.bottomMargin && old.marginStart == params.marginStart &&
            old.marginEnd == params.marginEnd) return
        view.layoutParams = params
    }

    /** Sizes an overlay to the fitted picture inside the viewfinder box. */
    private fun placeOverlayInContent(view: View, box: View, content: Rect) {
        val params = (view.layoutParams as? FrameLayout.LayoutParams)?.let { FrameLayout.LayoutParams(it) }
            ?: FrameLayout.LayoutParams(content.width(), content.height(), Gravity.TOP or Gravity.START)
        params.width = content.width()
        params.height = content.height()
        params.gravity = Gravity.TOP or Gravity.LEFT
        params.leftMargin = box.left + content.left
        params.topMargin = box.top + content.top
        setFrameLayoutIfChanged(view, params)
        view.translationX = 0f
        view.translationY = 0f
    }

    /**
     * Fitted-geometry arrival from a viewfinder engine (GL/render worker
     * thread): remembers the frame and aligns every overlay to the picture.
     */
    private fun onVfContentGeometry(vfView: View, geo: VfContentGeometry) {
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            if (vfView.visibility != View.VISIBLE) return@runOnUiThread
            vfFrameW = geo.frameW
            vfFrameH = geo.frameH
            vfFrameRot = geo.rotation
            val box = findViewById<View>(R.id.viewfinder) ?: return@runOnUiThread
            syncOverlaysToBox(box)
        }
    }

    /**
     * Positions grid, metering, peaking, and level overlays on the full
     * [box] (the system viewfinder rect): the aspect-fill picture spans it
     * edge to edge. The cover rect feeds the tap/face/peaking mappings,
     * which account for the cropped overflow.
     */
    internal fun syncOverlaysToBox(box: View) {
        if (box.width <= 0 || box.height <= 0) return
        val full = Rect(0, 0, box.width, box.height)
        if (::guideOverlay.isInitialized) {
            if (vfFrameW > 0 && vfFrameH > 0) guideOverlay.setPreviewFrame(vfFrameW, vfFrameH, vfFrameRot)
            placeOverlayInContent(guideOverlay, box, full)
            guideOverlay.setContentInsets(0, 0, 0)
        }
        if (::meteringOverlay.isInitialized) placeOverlayInContent(meteringOverlay, box, full)
        if (::focusPeakingOverlay.isInitialized) {
            placeOverlayInContent(focusPeakingOverlay, box, full)
            focusPeakingOverlay.clipBounds = null
            focusPeakingOverlay.contentTransform = shownPictureRect(box)
        }
        if (::rawExposureOverlay.isInitialized) {
            placeOverlayInContent(rawExposureOverlay, box, full)
            rawExposureOverlay.contentTransform = shownPictureRect(box)
        }
        if (::levelOverlay.isInitialized) placeOverlayInContent(levelOverlay, box, full)
        findViewById<PanoramaOverlay>(R.id.panoramaOverlay)?.let { placeOverlayInContent(it, box, full) }
    }

    /**
     * Maps an overlay tap (box coords) into the full-box coords the
     * controller's tap/metering path normalizes by. The cover rect sits in
     * the same space with a negative origin on the cropped axis, so the tap
     * meters the sensor point actually shown under the finger.
     */
    /**
     * While a take is rolling the recorder owns the camera (the photo controller is stopped):
     * the tap goes to it. False when nothing is recording.
     */
    private fun focusRecorderAt(boxX: Float, boxY: Float, box: View): Boolean {
        val raw = videoRecorder
        val encoded = encodedVideoRecorder
        if (raw == null && encoded == null) return false
        if (box.width <= 0 || box.height <= 0) return true
        val u = (boxX / box.width).coerceIn(0f, 1f)
        val v = (boxY / box.height).coerceIn(0f, 1f)
        raw?.focusAt(u, v)
        encoded?.focusAt(u, v)
        setStatus("AF POINT")
        return true
    }

    private fun warpTapToBox(tapX: Float, tapY: Float, box: View): Pair<Float, Float> {
        val cover = shownPictureRect(box)
        if (cover.width() <= 0 || cover.height() <= 0 || box.width <= 0 || box.height <= 0) return tapX to tapY
        return (tapX - cover.left) * box.width / cover.width() to (tapY - cover.top) * box.height / cover.height()
    }



    private fun syncMeteringOverlayToViewfinder(viewfinder: View) {
        syncOverlaysToBox(viewfinder)
    }

    private fun syncGuideOverlayToViewfinder(viewfinder: View) {
        if (viewfinder.width <= 0 || viewfinder.height <= 0) return
        // The VF surfaces always keep the full box (built fresh: the guide
        // overlay itself is content-sized below, so its params are not a
        // valid template here). Only the overlays shrink to the picture.
        val boxParams = FrameLayout.LayoutParams(
            viewfinder.width, viewfinder.height, Gravity.TOP or Gravity.LEFT
        ).apply {
            leftMargin = viewfinder.left
            topMargin = viewfinder.top
        }
        setFrameLayoutIfChanged(findViewById(R.id.rawViewfinder), FrameLayout.LayoutParams(boxParams))
        findViewById<BguViewfinder>(R.id.bguViewfinder)?.let {
            setFrameLayoutIfChanged(it, FrameLayout.LayoutParams(boxParams))
        }
        // The take monitor follows the box too: recording chrome can move it after the take starts.
        findViewById<EncodedVideoPreviewView>(R.id.recordPreview)?.let {
            setFrameLayoutIfChanged(it, FrameLayout.LayoutParams(boxParams))
        }
        syncOverlaysToBox(viewfinder)
    }

    /** Persistent ZSL line in the status pill: only while ZSL is the capture mode. */
    internal fun refreshZslPill() {
        if (!::statusPill.isInitialized) return
        val zslMode = !isVideoMode && captureExposureMode == CaptureExposureMode.ZSL
        statusPill.setPersistent(if (!zslMode) null else when (rawZslStatus.state) {
            RawZslState.ACTIVE -> "ZSL active"
            RawZslState.WARMING_UP -> "ZSL warming"
            RawZslState.FALLBACK -> "ZSL unavailable"
            RawZslState.OFF -> null
        })
    }

    /** Status messages: shown in the centred pill (see [CaptureStatusPill], [StatusText]). */
    internal fun setStatus(message: String) {
        if (::status.isInitialized) status.text = StatusText.compact(message)
        if (::statusPill.isInitialized) {
            val frames = lensPreferences().getInt(KEY_RAW_ZSL_FRAME_COUNT, DEFAULT_RAW_ZSL_FRAME_COUNT)
            val mergeStarts = mergeProgress.onStatus(message, SystemClock.uptimeMillis(),
                captureFormat.includesJpeg, mergeSettingsKey(frames, captureFormat.includesJpeg))
            mergeRing.refresh()
            if (!mergeStarts) statusPill.post(StatusText.compact(message, StatusText.PILL_MAX_LEN))
            statusPill.contentDescription = message
        }
        maybeAskOnFirstUse(message)
    }

    /**
     * Optional asks fired the first time their feature is used, instead of
     * during setup (see [FirstUseAsks]). Each shows at most once.
     */
    private fun maybeAskOnFirstUse(message: String) {
        if (isFinishing || isDestroyed) return
        val prefs = lensPreferences()
        if (FirstUseAsks.isSidecarBurstSave(message) &&
            SidecarTreeAccess.needsFirstInstallPrompt(this)
        ) {
            SidecarTreeAccess.markFirstInstallPrompted(this)
            window.decorView.post { showFolderAsk() }
            return
        }
        if (FirstUseAsks.shouldAskLocation(
                message,
                asked = prefs.getBoolean(FirstUseAsks.KEY_LOCATION_ASKED, false),
                gpsOn = gpsEnabled()
            )
        ) {
            prefs.edit().putBoolean(FirstUseAsks.KEY_LOCATION_ASKED, true).apply()
            window.decorView.post { showLocationAsk() }
        }
    }

    private fun showLocationAsk() {
        if (isFinishing || isDestroyed) return
        RawLensDialogBuilder(this)
            .setTitle("Tag photos with location?")
            .setMessage("Adds GPS to new photos and MP4 videos. Stays on your phone. " +
                "You can change this anytime in Settings.")
            .setPositiveButton("Tag location") { _, _ ->
                if (GpsLocationProvider.permissions().any {
                        checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED
                    }) setGpsEnabled(true)
                else requestPermissions(GpsLocationProvider.permissions(), LOCATION_PERMISSION)
            }
            .setNegativeButton("Not now", null)
            .show()
    }

    private fun showFolderAsk() {
        if (isFinishing || isDestroyed) return
        RawLensDialogBuilder(this)
            .setTitle("Keep burst files together?")
            .setMessage("Bursts also save gyro files used by HDR+ and MFSR v2 merges. " +
                "Pick your photo folder (DCIM) so they land next to the DNGs. " +
                "Without it they go to Downloads and still import fine.")
            .setPositiveButton("Choose folder") { _, _ -> pickSidecarFolder() }
            .setNegativeButton("Use Downloads", null)
            .show()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
    }

    /** From the notification's Cancel button. */
    private fun askCancelMerges() {
        if (intent?.action != ACTION_CANCEL_MERGES) return
        intent.action = null
        if (MergeCancel.count == 0 || isFinishing) return
        RawLensDialogBuilder(this)
            .setTitle("Cancel merges?")
            .setMessage("Photos that are not finished yet will be lost.")
            .setPositiveButton("Cancel merges") { _, _ -> MergeCancel.cancelAll { LkrBridge.nativeStopMerge(true) } }
            .setNegativeButton("Keep merging", null)
            .show()
    }

    private fun triggerCapture(shutter: View, forceBurst: Boolean) {
        closeFloatingPanels()
        if (isVideoMode) shutter.performHapticFeedback(HapticFeedbackConstants.CONTEXT_CLICK)
        shutter.animate().cancel()
        shutter.animate().scaleX(0.9f).scaleY(0.9f).setDuration(70L).withEndAction {
            shutter.animate().scaleX(1f).scaleY(1f).setDuration(110L).start()
        }.start()
        // Volume keys land here too: in VIDEO mode they toggle recording.
        if (isVideoMode) {
            toggleVideoRecording()
            return
        }
        if (countdownRunnable != null) {
            setStatus("TIMER ALREADY RUNNING")
            return
        }
        if (timerSeconds == 0) {
            captureNow(forceBurst)
        } else {
            startCountdown(timerSeconds, forceBurst)
        }
    }

    private fun startCountdown(seconds: Int, forceBurst: Boolean) {
        setStatus("TIMER • $seconds")
        countdownRunnable = Runnable {
            if (seconds <= 1) {
                countdownRunnable = null
                captureNow(forceBurst)
            } else {
                startCountdown(seconds - 1, forceBurst)
            }
        }.also { window.decorView.postDelayed(it, 1_000L) }
    }

    private fun captureNow(forceBurst: Boolean) {
        if (panoramaMode) {
            panoramaShutter(longPress = forceBurst)
            return
        }
        if (dualRawEnabled) {
            controller.captureDualRaw()
            return
        }
        // CRAW only owns the shutter: one tap dumps the whole ZSL ring to
        // _BURST.craw instead of any immediate merge or save. CRAW + photo
        // falls through to the normal capture below; the merge jobs archive
        // the same frames beside the photo.
        if (burstSaveMode == BurstSaveMode.CRAW_ONLY) {
            captureBurstCraw()
            return
        }
        // Long-press always forces a burst; otherwise HDR is an independent
        // toggle and release only selects SINGLE vs BURST 6.
        val useHdr = !forceBurst && hdrEnabled
        val useBurst = forceBurst || releaseMode == 1
        Log.i(
            LOG_TAG,
            "Shutter mode=${captureModeLabel(useHdr, useBurst)} forceBurst=$forceBurst"
        )
        if (!useHdr) findViewById<View>(R.id.shutter)?.let {
            startNightCountdown(it, if (useBurst) RawCameraController.BURST_FRAME_COUNT else null)
        }
        when {
            useHdr && lkrHdrDebugBracket() -> controller.captureLkrHdrBracket()
            useHdr -> controller.captureHdrBracket(bracketStops = hdrBracketStops())
            useBurst -> controller.captureBurst()
            else -> controller.capture()
        }
    }

    // ------------------------------------------------------------------
    // "Save burst as" (Settings → Burst), after PhotonCamera's dev-branch
    // BurstSaveMode: CRAW_ONLY dumps the whole ZSL ring to
    // IMG_<ts>_BURST.craw instead of merging (recordingType=BURST, staged
    // under raw-bursts, published via BurstCrawStore.publishAnywhere);
    // CRAW keeps the normal merged photo and archives its exact inputs
    // beside it (see RawCameraController.exportBurstArchiveAlongside);
    // OFF is plain merging with no archive.
    // ------------------------------------------------------------------
    @JvmName("applyBurstSaveMode")
    internal fun setBurstSaveMode(mode: BurstSaveMode) {
        if (mode != BurstSaveMode.OFF && !CrawWriter.available) {
            setStatus("BURST: CRAW NOT AVAILABLE")
            return
        }
        if (mode == burstSaveMode) return
        burstSaveMode = mode
        lensPreferences().edit()
            .putString(KEY_BURST_SAVE_MODE, mode.value)
            .remove(KEY_BURST_CRAW_ENABLED)
            .apply()
        controller.setBurstSaveMode(mode)
        // Works in every mode: CRAW_ONLY dumps the ZSL ring in ZSL mode and
        // captures a fresh forward burst in other modes (see captureBurstCraw).
        setStatus(
            when (mode) {
                BurstSaveMode.CRAW -> "BURST CRAW + PHOTO"
                BurstSaveMode.CRAW_ONLY -> "BURST CRAW ONLY"
                BurstSaveMode.OFF -> "BURST CRAW OFF"
            }
        )
        Log.i(LOG_TAG, "BurstSaveMode=$mode")
    }

    /** Offline burst-merge screen: staged takes only, never RAW video. */
    internal fun openMerges() {
        try {
            startActivity(android.content.Intent(this, MergesActivity::class.java))
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "open merges failed: ${failure.message}")
            setStatus("MERGES UNAVAILABLE")
        }
    }

    /** CRAW only: one tap queues one _BURST.craw and its export; the next tap does not wait for it. */
    private fun captureBurstCraw() {
        val dir = burstStageDir()
        if (!dir.exists() && !dir.mkdirs()) {
            setStatus("BURST DIR FAILED")
            return
        }
        val file = File(dir, BurstCrawStore.burstFileName(System.currentTimeMillis()))
        // On the CRAW queue's thread, after the write.
        val done = { stats: BurstCrawStore.BurstDumpStats? ->
            if (stats == null || stats.framesWritten <= 0) {
                if (file.isFile && file.length() == 0L) file.delete()
                runOnUiThread { setStatus("BURST FAILED") }
            } else {
                val saved = tryExportBurst(file) != null
                val text = "BURST ×${stats.framesWritten} • " +
                    if (saved) "${"%.1f".format(stats.fileBytes / 1e6)}MB SAVED" else "KEPT • EXPORT FAILED"
                runOnUiThread { setStatus(text) }
            }
        }
        if (captureExposureMode == CaptureExposureMode.ZSL) controller.queueZslRingToBurstCraw(file, done)
        else controller.queueForwardBurstCraw(file, done = done)
    }

    private fun burstStageDir(): File =
        getExternalFilesDir(BurstCrawStore.STAGE_SUBDIR) ?: File(filesDir, BurstCrawStore.STAGE_SUBDIR)

    /**
     * Publishes one closed burst take via [BurstCrawStore.publishAnywhere]:
     * granted photo folder (DCIM/RawLens/Bursts, pending-then-rename) first,
     * MediaStore Downloads fallback. The staged source survives any failure;
     * each route's failure is logged there with its own stack.
     */
    private fun tryExportBurst(source: File): RawVideoSaver.Saved? =
        try {
            BurstCrawStore.publishAnywhere(applicationContext, source)
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "burst export failed; original retained at ${source.absolutePath}", failure)
            null
        }

    // ------------------------------------------------------------------
    // RAW Video mode: Blackmagic-style full-bleed HUD (stats strip with
    // the record timecode, settings button, bottom bar with crop + audio
    // meter) over the live RAW viewfinder. The red dot under the quick
    // access toggles photo <-> video, the shutter ring toggles recording,
    // and the photo switcher exits back to photo. Video temporarily suspends
    // the photo exposure mode; returning restores its saved controls.
    // ------------------------------------------------------------------

    /** CRAW Auto needs this phone's encode speed; only measured while Auto is selected. */
    internal fun measureCrawAuto(delayMs: Long = 4_000L) {
        val stored = lensPreferences().getInt(KEY_VIDEO_CRAW_CODEC, CrawWriter.DEFAULT_CODEC)
        if (stored == CrawWriter.CODEC_AUTO) CrawAuto.measure(this, delayMs) { videoRecording }
    }

    internal fun enterVideoMode() {
        lastPhotoExposureMode = captureExposureMode
        isVideoMode = true
        hideManualControl()
        // Video owns a temporary AUTO session. Photo preferences and merge switches stay intact.
        captureExposureMode = CaptureExposureMode.AUTO
        controller.beginVideoPreview()
        recordingTools.show()
        Log.i(LOG_TAG, "video enter from $lastPhotoExposureMode")
        if (encodedVideoEnabled) RecordPipelinePrewarm.start(applicationContext, recordPipelineTake())
        if (encodedVideoEnabled && videoCodecPref() == VideoCodec.APV_ANDROID) ApvEncoderPool.prewarm()
        updateQuickControls()
        closeFloatingPanels()
        guideOverlay.videoCrop = if (encodedVideoEnabled) encodedVideoCrop() else videoCrop
        guideOverlay.videoActive = true
        // Same chrome as photo: the top island stays (its gear opens the
        // Video tab) and the viewport keeps the photo 3:4 box. Exposure chips (SS/ISO/WB/focus/EV) stay visible
        // with the same live photo-tile settings.
        findViewById<View>(R.id.controlPanel)?.post { positionViewfinderOverlays() }
        findViewById<View>(R.id.exposureControls)?.visibility = View.VISIBLE
        videoDebugOverlay.visibility = View.GONE
        repositionScopeForVideo()
        refreshVideoHud()
        showRecordCore(rolling = false)
        findViewById<View>(R.id.shutter).contentDescription =
            if (encodedVideoEnabled) "Record Encoded Video" else "Record RAW Video"
        refreshVideoButton()
        refreshCaptureFormatControl()
        refreshVideoSensorInfo()
        setStatus("VIDEO READY")
        updateQuickControls()
        scheduleVideoHud()
        // Newly visible HUD views need the current rotation: entering video
        // while already in landscape would otherwise show them unrotated
        // until the next orientation event (widths are valid after layout).
        applyDeviceOrientation(deviceOrientationDegrees, animate = false)
        videoDebugOverlay.post { positionWholeRotatedPanels() }
    }

    internal fun exitVideoMode() {
        // A rolling take is finalized first; the actual exit runs after the
        // container closes so the stills session never races the recorder.
        // Rearm is true: by finish time the recorder is dead, and exiting
        // must land on a LIVE stills preview, not a black viewfinder.
        if (videoRecording) {
            stopVideoRecording(rearmPreview = true, afterStop = { exitVideoMode() })
            return
        }
        Log.i(LOG_TAG, "video exit to $lastPhotoExposureMode")
        ApvEncoderPool.release()
        isVideoMode = false
        hideManualControl()
        recordingTools.stop()
        recordingTools.hide()
        videoTorchOn = false
        updateQuickControls()
        guideOverlay.videoActive = false
        findViewById<View>(R.id.shutter).background = getDrawable(R.drawable.shutter_core)
        findViewById<View>(R.id.shutter).contentDescription = "Capture RAW photo"
        videoDebugOverlay.visibility = View.GONE
        videoDebugRunnable?.let { videoDebugOverlay.removeCallbacks(it) }
        videoDebugRunnable = null
        findViewById<View>(R.id.controlPanel)?.post { positionViewfinderOverlays() }
        findViewById<View>(R.id.exposureControls)?.visibility = View.VISIBLE
        repositionScopeForVideo()
        refreshVideoButton()
        captureExposureMode = lastPhotoExposureMode
        controller.endVideoPreview()
        updateQuickControls()
        updateProgramChipStates()
        refreshCaptureFormatControl()
        // Restore the stills info chips (DNG bit depth / sensor): video mode
        // overwrote them and refreshVideoSensorInfo() is a no-op once
        // isVideoMode is false, so without this they stay stuck on
        // CRAW/BT709 labels in photo mode.
        if (::controller.isInitialized) controller.republishInfo()
        // Restore the photo scope edge (video landscape may have yielded it).
        updateOverlayStack()
    }

    /** Floating scope re-seats above the capture panel on video transitions. */
    private fun repositionScopeForVideo() {
        // Re-seat after layout so the scope follows the capture panel in both modes.
        seatScopeSlot()
        activeScopeView().post { if (!isFinishing && !isDestroyed) seatScopeSlot() }
    }

    // Photo/video mode toggle. The main shutter controls recording.
    private fun refreshVideoButton() {
        refreshModeSwitcher()
        val button = findViewById<View>(R.id.videoRecordButton) ?: return
        when {
            // The big shutter is the record button in video mode; this small one only
            // ever means "back to photo", so it shows a camera glyph, never a disc.
            videoRecording -> {
                button.background = getDrawable(R.drawable.photo_enter)
                button.alpha = 0.4f
                button.contentDescription = "Recording. Tap to go back to photo after stopping."
            }
            isVideoMode -> {
                button.background = getDrawable(R.drawable.photo_enter)
                button.alpha = 1f
                button.contentDescription =
                    "${if (encodedVideoEnabled) "Encoded Video" else "RAW Video"} mode on. Tap to go back to photo."
            }
            else -> {
                button.alpha = 1f
                button.background = getDrawable(R.drawable.video_enter)
                button.contentDescription = "Enter ${if (encodedVideoEnabled) "Encoded Video" else "RAW Video"} mode"
            }
        }
    }

    private fun toggleVideoRecording() {
        if (videoRecording) stopVideoRecording() else startVideoRecording()
    }

    private fun startVideoRecording() {
        if (videoRecording) return
        recordingTools.cancelFocusPull()
        // A stop drains async (up to ~15s); starting over it would race the
        // container close. LOUD reject, never silent: the user must see why
        // the tap did nothing.
        if (videoRecorder != null || encodedVideoRecorder != null) {
            setStatus("STOPPING…")
            return
        }
        // Lazy mic grant shared by both video paths; denial records silent
        // video instead of blocking.
        val wantAudio = lensPreferences().getBoolean(KEY_VIDEO_AUDIO, true)
        if (wantAudio &&
            checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED
        ) {
            videoStartPending = true
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), AUDIO_PERMISSION)
            setStatus("MIC PERMISSION…")
            return
        }
        if (encodedVideoEnabled) {
            doStartEncodedVideo(withAudio = wantAudio)
            return
        }
        doStartVideo(withAudio = wantAudio)
    }

    /**
     * Legacy recording rescue only. New recordings never use this directory.
     */
    private fun videoStageDir(): File =
        getExternalFilesDir("raw-video") ?: File(filesDir, "raw-video")

    private fun doStartVideo(withAudio: Boolean) {
        val manager = getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
        val (cameraId, size) = videoCameraInfo(manager) ?: run {
            setStatus("NO RAW VIDEO CAMERA")
            return
        }
        // Snapshot the preview lens-shading grid before the video session
        // takes over the camera; each recorded frame resamples it to its
        // own crop as the per-frame `lensShadingMap` triplet (null records
        // without the map).
        val lensShadingSnapshot = try {
            controller.snapshotPreviewLensShading(cameraId)
        } catch (_: Exception) {
            null
        }
        // Photo-tile handoff: manual selections + metered fallback frozen per locks.
        val videoSnapshot = runCatching { controller.snapshotVideoManual() }
            .getOrDefault(VideoManualSnapshot())
        val meteredIso = runCatching { controller.snapshotVideoMeteredIso() }.getOrDefault(100)
        val meteredShutter = runCatching { controller.snapshotVideoMeteredShutter() }
            .getOrDefault(10_000_000L)
        val meteredFocus = runCatching { controller.snapshotVideoMeteredFocus() }.getOrNull()
        val recordLocks = videoRecordLocks()
        hideManualControl()
        val lapisRecordingLease=controller.stopForRawVideo()
        if (!CrawWriter.available) {
            lapisRecordingLease?.close()
            setStatus("RAW VIDEO: CRAW NOT AVAILABLE")
            controller.start()
            return
        }
        val rawCodec = CrawWriter.normalizeCodec(lensPreferences().getInt(KEY_VIDEO_CRAW_CODEC, CrawWriter.DEFAULT_CODEC))
        val file = try {
            DirectRecordingOutput.create(this, CaptureFileNames.stem(System.currentTimeMillis()) +
                (if (rawCodec == CrawWriter.CODEC_RAW_LITE) "_LITE.craw" else "_VID.craw"), "application/octet-stream")
        } catch (e: Exception) {
            Log.w(LOG_TAG, "Recording destination unavailable", e)
            lapisRecordingLease?.close()
            setStatus("CANNOT RECORD HERE • ${e.message}")
            controller.start()
            return
        }
        val recorder = RawVideoRecorder(manager, cameraId, size, this, lapisRecordingLease).apply {
            sensorMode = sensorVideoMode()
            fps = rawVideoFpsPref()
            crop = videoCrop
            compressionCodec = rawCodec
            binning = lensPreferences().getBoolean(KEY_VIDEO_BINNING, VIDEO_BINNING_DEFAULT)
            binningRgb = lensPreferences().getString(KEY_VIDEO_BINNING_MODE, BINNING_RGB) != BINNING_CFA
            dctDenoise = lensPreferences().getBoolean(KEY_VIDEO_RAW_DCT_DENOISE, false)
            lensShading = lensShadingSnapshot
            audioEnabled = withAudio
            configureVideoManual(videoSnapshot, meteredIso, meteredShutter, meteredFocus, recordLocks)
            focusPeakingEnabled = this@MainActivity.focusPeakingEnabled
            onFocusPeaking = this@MainActivity::publishRecordingFocusPeaking
            rawExposureSettings = this@MainActivity.rawExposureSettings
            onRawExposureAssist = { frame -> runOnUiThread {
                if (videoRecording && !recordingTools.isPreviewSleeping) rawExposureOverlay.update(frame)
            } }
            // Live RAW VF during the take: frames fan out to the same routed
            // engine visibility shows (Vulkan zero-copy lease) while the
            // encode thread encodes.
            attachViewfinder(recorderViewfinder(controller.isBguActive()))
        }
        // V4: storage below the reserve mid-take stops it the normal way, so
        // the footer and index land and the take stays readable.
        recorder.onStorageLow = {
            runOnUiThread {
                if (videoRecording && videoRecorder === recorder) {
                    Log.w(LOG_TAG, "video stop: storage low")
                    stopVideoRecording()
                    setStatus("STORAGE FULL • STOPPED")
                }
            }
        }
        recorder.onRecordingError = { message -> runOnUiThread {
            if (videoRecording && videoRecorder === recorder) {
                stopVideoRecording()
                setStatus("RECORDING STOPPED • $message")
            }
        } }
        try {
            recorder.start(file, videoContainerMeta(manager, cameraId, size))
        } catch (e: Exception) {
            try { file.finish(false) } catch (_: Exception) {}
            lapisRecordingLease?.close()
            Log.w(LOG_TAG, "video start failed: ${e.message}")
            setStatus(if (e is RawVideoRecorder.StorageFullException) "STORAGE FULL" else "REC FAILED")
            controller.start()
            return
        }
        videoRecorder = recorder
        recordingDestination = file
        rawExposureOverlay.clear()
        videoRecording = true
        recordingTools.start()
        updateQuickControls()
        Log.i(
            LOG_TAG, "video start ${file.name} ${size.width}x${size.height} " +
                "audio=$withAudio bin=${recorder.binActive} destination=${file.uri}"
        )
        showRecordCore(rolling = true)
        findViewById<View>(R.id.shutter).contentDescription = "Stop RAW Video"
        refreshVideoButton()
        rawBadge.text = "● REC"
        rawBadge.setTextColor(getColor(R.color.danger))
        refreshVideoHud()
        val binTag = if (recorder.binActive) " • BIN" else ""
        setStatus("REC • ${videoCrop.label.uppercase(Locale.US)}$binTag")
        scheduleVideoHud()
        // Silent session death (stolen camera, dead HAL stream) looks
        // identical to a healthy take with no UI feedback. Fail LOUD: no
        // acquired frame within 2.5s aborts the take instead of recording
        // minutes of audio-only .craw.
        window.decorView.postDelayed({
            if (videoRecording && videoRecorder === recorder &&
                recorder.snapshot().framesAcquired == 0
            ) {
                Log.w(LOG_TAG, "video abort: no frames acquired in 2.5s")
                stopVideoRecording()
                setStatus("NO FRAMES • STOPPED")
            }
        }, 2_500L)
    }

    /**
     * Encoded Video take: sensor RAW -> Vulkan demosaic/grade -> HEVC MP4.
     * Writes directly to the selected destination and finalizes it on stop.
     *
     * Live RAW VF during the take, like .craw: frames fan out to the
     * viewfinder while the camera thread records. Safe because the shared
     * native Vulkan context is mutex-serialized across the two threads.
     */
    /** Restart an Encoded Video take after the previous one finished stopping (200 ms polls). */
    private fun restartEncodedVideoWhenIdle(withAudio: Boolean, attemptsLeft: Int) {
        window.decorView.postDelayed({
            when {
                isFinishing || isDestroyed -> Unit
                videoRecording || encodedVideoRecorder != null ->
                    if (attemptsLeft > 0) restartEncodedVideoWhenIdle(withAudio, attemptsLeft - 1)
                else -> doStartEncodedVideo(withAudio)
            }
        }, 200L)
    }

    private fun doStartEncodedVideo(withAudio: Boolean) {
        // First use after an install or of a new setting: the GPU programs are still compiling. The tap is kept
        // and the take starts by itself, instead of freezing the app for those seconds.
        if (RecordPipelinePrewarm.start(applicationContext, recordPipelineTake())) {
            setStatus("PREPARING VIDEO… (ONCE)")
            RecordPipelinePrewarm.whenReady {
                if (isVideoMode && encodedVideoEnabled && activityResumed && !videoRecording &&
                    encodedVideoRecorder == null) doStartEncodedVideo(withAudio)
            }
            return
        }
        val manager = getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
        val cameraId = videoCameraInfo(manager)?.first ?: run {
            setStatus("NO RAW VIDEO CAMERA")
            return
        }
        val videoSnapshot = runCatching { controller.snapshotVideoManual() }
            .getOrDefault(VideoManualSnapshot())
        val meteredIso = runCatching { controller.snapshotVideoMeteredIso() }.getOrDefault(100)
        val meteredShutter = runCatching { controller.snapshotVideoMeteredShutter() }
            .getOrDefault(10_000_000L)
        val meteredFocus = runCatching { controller.snapshotVideoMeteredFocus() }.getOrNull()
        val recordLocks = videoRecordLocks()
        val profile = encodedVideoProfile()
        val lutLibrary = EncodedVideoLutLibrary(this)
        val bakedLut = if (profile == EncodedVideoProfile.SLOG3 && lutLibrary.bakes) {
            try {
                requireNotNull(lutLibrary.load()) { "Select an imported cube for recording" }
            } catch (failure: Exception) {
                setStatus("LUT: ${failure.message}")
                return
            }
        } else null
        // S-Log3 and HLG need 10 bits: an 8-bit codec choice records this take as HEVC 10-bit.
        // Checked before the camera closes, so a phone without it keeps its viewfinder.
        val upgradeTo10Bit = profile.needs10Bit(videoCodecPref(), videoBitDepthPref())
        if (upgradeTo10Bit) {
            val res = encodedVideoResPref()
            val fps = encodedVideoFpsPref()
            val available = !EncodedVideoRecorder.Hevc10Quirk.hevc10Broken(this) &&
                EncodedVideoProbe.encodeCandidates(res.width, res.height).any {
                    EncodedVideoProbe.supportsMain10At(it.width, it.height, fps) ||
                        EncodedVideoProbe.preferredForce10EncoderAt(it.width, it.height, fps) != null
                }
            if (!available) {
                setStatus("${profile.hudLabel} NEEDS 10-BIT • NO HEVC 10-BIT HERE • USE 709 OR APV")
                return
            }
            Log.i(LOG_TAG, "encoded-video: ${profile.name} needs 10-bit; ${encodedCodecShortLabel()} -> HEVC 10-bit for this take")
        }
        encodedTakeUpgraded = upgradeTo10Bit
        val takeCodec = if (upgradeTo10Bit) VideoCodec.HEVC else videoCodecPref()
        val takeBitDepth = if (upgradeTo10Bit) 10 else videoBitDepthPref()
        hideManualControl()
        // The running viewfinder session goes to the recorder when it can record from it.
        // A Redmi root lease (DCG14 / DSG / 60 fps) is never handed over as a live session, and
        // stopHandingOver() would release it; stopForRawVideo() below transfers it to the recorder.
        val liveSession = if (encodedVideoFpsPref() <= 30 && !controller.holdsRootVideoLease()) controller.stopHandingOver() else null
        val lapisRecordingLease = if (liveSession == null) controller.stopForRawVideo() else null
        val suffix = if (bakedLut != null) "_LUT709" else profile.fileSuffix
        val file = try {
            DirectRecordingOutput.create(this,
                "${CaptureFileNames.stem(System.currentTimeMillis())}$suffix.${takeCodec.fileExtension}", takeCodec.fileMime)
        } catch (e: Exception) {
            Log.w(LOG_TAG, "Recording destination unavailable", e)
            lapisRecordingLease?.close()
            liveSession?.close()
            setStatus("CANNOT RECORD HERE • ${e.message}")
            controller.start()
            return
        }
        val recorder = EncodedVideoRecorder(manager, cameraId, applicationContext, lapisRecordingLease, liveSession).apply {
            sensorMode = sensorVideoMode()
            captureGps = currentGpsLocation()
            audioEnabled = withAudio
            uncompressedAudio = lensPreferences().getBoolean(KEY_VIDEO_AUDIO_PCM, false)
            // Gyro + row-timing sidecar only when a stabilized copy is wanted.
            // No stabilized copy of CineForm takes: Android has no CFHD decoder to warp from.
            stabLiveRequested = stabOutputMode() == StabOutputMode.LIVE
            stabEnabled = stabLiveRequested || (stabOutputMode().afterTake && takeCodec != VideoCodec.CINEFORM)
            exposureEv = encodedVideoGainPref()
            saturation = encodedVideoSaturationPref()
            vibrance = encodedVideoVibrancePref()
            brilliance = encodedVideoBrilliancePref()
            tone = VideoLook.loadTone(lensPreferences())
            orientationHintDegrees = runCatching {
                // Lens rows can be "logical/physical" identities that Camera2 itself cannot look up.
                val chars = requireNotNull(resolveVideoCameraRoute(manager, cameraId)) {
                    "Video camera route $cameraId is unavailable"
                }.characteristics
                CaptureOrientation.degrees(
                    chars.get(android.hardware.camera2.CameraCharacteristics.SENSOR_ORIENTATION) ?: 0,
                    deviceOrientationDegrees,
                    chars.get(android.hardware.camera2.CameraCharacteristics.LENS_FACING) == android.hardware.camera2.CameraCharacteristics.LENS_FACING_FRONT
                )
            }.onFailure { Log.w(LOG_TAG, "Video rotation unknown for camera $cameraId", it) }.getOrDefault(0)
            fps = encodedVideoFpsPref()
            val res = encodedVideoResPref()
            width = res.width
            height = res.height
            val customMbps = if (!takeCodec.isOwnGpu) videoCustomBitrateMbpsPref() else 0
            customBitrate = customMbps > 0
            masterBitrate = !customBitrate && takeCodec == VideoCodec.HEVC && takeBitDepth == 10 &&
                hevcMasterPref()
            bitrate = EncodedVideoProbe.defaultBitrateFor(res.width, res.height).let {
                if (customBitrate) customMbps * 1_000_000
                else if (masterBitrate) EncodedVideoProbe.masterBitrateFor(res.width, res.height) else it
            }
            recordingProfile = profile
            recordLut = bakedLut
            recordLutIntensity = lutLibrary.intensity
            recordingCrop = encodedVideoCrop()
            videoDemosaic = videoDemosaic()
            dualGreenGuard = videoDualGreenGuardPref()
            encoding = VideoEncodingOptions.load(lensPreferences())
            videoCodec = takeCodec
            force8Bit = takeBitDepth == 8
            apvQuality = apvQualityPref()
            cfhdQuality = cfhdQualityPref()
            configureVideoManual(videoSnapshot, meteredIso, meteredShutter, meteredFocus, recordLocks)
            // Same scene meter as the viewfinder. Neutral middle grey: Active D-Lighting's
            // offset belongs to its photo tone curve, which a take does not use.
            val look = jpegOutputSettings()
            autoBrightness = if (look.adaptiveExposureAuto)
                AdaptiveExposureTuning.fromOutputSettings(look).copy(middleGreyTarget = 0.18) else null
            focusPeakingEnabled = this@MainActivity.focusPeakingEnabled
            onFocusPeaking = this@MainActivity::publishRecordingFocusPeaking
            rawExposureSettings = this@MainActivity.rawExposureSettings
            onRawExposureAssist = { frame -> runOnUiThread {
                if (videoRecording && !recordingTools.isPreviewSleeping) rawExposureOverlay.update(frame)
            } }
            attachPreviewDisplay(findViewById(R.id.recordPreview))
        }
        recorder.onRecordingError = { message -> runOnUiThread {
            if (videoRecording && encodedVideoRecorder === recorder) {
                stopVideoRecording()
                if (recorder.hevc10FellBack) {
                    // 10-bit HEVC died before its first frame (ASUS AI2202
                    // c2.qti.hevc): the quirk is stored, so a restart records
                    // 8-bit. Restart once the stop has fully finished.
                    setStatus("HEVC 10-BIT FAILED • RESTARTING IN 8-BIT")
                    restartEncodedVideoWhenIdle(withAudio, attemptsLeft = 25)
                } else {
                    setStatus("RECORDING STOPPED • $message")
                }
            }
        } }
        // Take monitor: overlay the encode pixels (aspect-fit)
        // instead of a separately-demosaiced viewfinder; the RAW VF idles
        // untouched underneath. Hidden in finishEncodedVideoStop / on failure.
        showRecordPreview()
        try {
            recorder.start(file)
        } catch (e: Exception) {
            hideRecordPreview()
            try { file.finish(false) } catch (_: Exception) {}
            Log.w(LOG_TAG, "encoded-video start failed: ${e.message}")
            setStatus("ENCODED VIDEO FAILED")
            controller.start()
            return
        }
        encodedVideoCameraFree = false
        encodedVideoRecorder = recorder
        recordingDestination = file
        rawExposureOverlay.clear()
        videoRecording = true
        recordingTools.start()
        updateQuickControls()
        lastEncodedVideoStats = null
        Log.i(LOG_TAG, "encoded-video start ${file.name} destination=${file.uri}")
        showRecordCore(rolling = true)
        findViewById<View>(R.id.shutter).contentDescription = "Stop Encoded Video"
        refreshVideoButton()
        rawBadge.text = encodedVideoBadgeLabel(recording = true)
        rawBadge.setTextColor(getColor(R.color.danger))
        refreshVideoHud()
        setStatus("REC • ${profile.hudLabel} • ${when {
            upgradeTo10Bit -> "HEVC10 (${profile.hudLabel} NEEDS 10-BIT)"
            takeCodec.isApv -> "APV10"
            takeCodec == VideoCodec.CINEFORM -> "CFHD ${cfhdQualityPref().label.uppercase()}"
            else -> videoCodecShort()
        }}")
        scheduleVideoHud()
        // Say it now, not after a take that cannot be repeated.
        if (recorder.stabLiveUnavailable) Toast.makeText(this,
            Localization.text("Live stabilization is not available for this take. Recording without it."), Toast.LENGTH_LONG).show()
        window.decorView.postDelayed({
            if (videoRecording && encodedVideoRecorder === recorder &&
                recorder.snapshot().framesGraded == 0
            ) {
                Log.w(LOG_TAG, "encoded-video abort: no frames graded in 2.5s")
                if (recorder.usesLiveSession) liveSession?.let { LiveVideoSession.reject(it.openCameraId) }
                stopVideoRecording()
                setStatus("NO FRAMES • STOPPED")
            }
        }, 2_500L)
    }

    private fun publishRecordingFocusPeaking(frame: FocusPeakingFrame?) {
        runOnUiThread {
            if (!videoRecording) return@runOnUiThread
            val manual = videoRecorder?.videoManual?.focusDiopters != null ||
                encodedVideoRecorder?.videoManual?.focusDiopters != null
            val show = !recordingTools.isPreviewSleeping && focusPeakingEnabled && manual && frame != null
            setFocusPeakingVisible(show)
            if (show) {
                val rects = FocusPeakingGeometry.monitorRects(frame,
                    focusPeakingOverlay.width, focusPeakingOverlay.height)
                if (rects != null) {
                    val (cover, clip) = rects
                    focusPeakingOverlay.contentTransform = RectF(cover[0], cover[1], cover[2], cover[3])
                    focusPeakingOverlay.clipBounds = Rect(clip[0], clip[1], clip[2], clip[3])
                }
            }
        }
    }

    /**
     * Overlay the Encoded Video take monitor on the viewfinder box (same
     * size/position, so overlays stay aligned; the monitor aspect-fits the
     * 16:9 encode inside it). The box comes from the system viewfinder, which
     * is always laid out: the RAW VF keeps stale bounds while it is GONE
     * (BGU or ISP route). The VF under the monitor idles without offers.
     */
    private fun showRecordPreview() {
        val preview = findViewById<EncodedVideoPreviewView>(R.id.recordPreview) ?: return
        syncGuideOverlayToViewfinder(findViewById(R.id.viewfinder))
        preview.visibility = View.VISIBLE
    }

    private fun hideRecordPreview() {
        findViewById<EncodedVideoPreviewView>(R.id.recordPreview)?.visibility = View.GONE
    }

    /**
     * Publishes a closed take to the selected recording folder first,
     * falling back to Downloads if the folder is unavailable or fails.
     * Returns null when nothing could publish; the staged source is always
     * retained on failure. Never throws for copy failures.
     */
    private fun tryExportVideo(source: File): RawVideoSaver.Saved? {
        val tree = RecordingFolderAccess.writableTreeUri(applicationContext)
        return try {
            val saved = RecordingFolderAccess.export(
                preferred = tree?.let { { RawVideoSaver.saveViaTree(applicationContext, it, source) } },
                fallback = { RawVideoSaver.save(applicationContext.contentResolver, source) }
            )
            Log.i(LOG_TAG, "video exported uri=${saved.uri} sourceRemoved=${saved.sourceRemoved}")
            saved
        } catch (failure: Exception) {
            Log.e(LOG_TAG, "video export failed; original retained at ${source.absolutePath}", failure)
            null
        }
    }

    private fun stopVideoRecording(rearmPreview: Boolean = true, afterStop: (() -> Unit)? = null) {
        if (encodedVideoRecorder != null) {
            stopEncodedVideoRecording(rearmPreview, afterStop)
            return
        }
        val recorder = videoRecorder ?: return
        val destination = recordingDestination
        if (!videoRecording) return
        rawExposureOverlay.clear()
        recordingTools.stop()
        videoRecording = false
        setFocusPeakingVisible(false)
        updateQuickControls()
        Log.i(LOG_TAG, "video stop requested rearm=$rearmPreview")
        setStatus("STOPPING…")
        videoDebugRunnable?.let { videoDebugOverlay.removeCallbacks(it) }
        videoDebugRunnable = null
        // Snapshot the viewfinder while still rolling: after the drain there
        // are no offers for seconds, so a later snapshot would only show the
        // watchdog-cleared state, not the rolling zero-copy path.
        val rollingVf = controller.vfSnapshot()
        // Container close blocks on the encode drain: off the UI thread, then
        // restore on it (mirrors the stills save/rearm split).
        Thread({
            val stats = try {
                recorder.stop()
            } catch (e: Exception) {
                Log.w(LOG_TAG, "video stop failed: ${e.message}")
                null
            }
            var saved: Uri? = null
            try {
                val valid = stats != null && stats.containerFrames > 0
                if (destination?.finish(valid) == true) {
                    saved = destination.uri
                } else if (stats != null && !valid && destination != null && stats.fileBytes < 1_000_000) {
                    // Stopped before the first frame (a double tap): only a header, nothing to rescue.
                    DirectRecordingOutput.delete(this, destination.uri)
                }
            } catch (failure: Exception) {
                Log.e(LOG_TAG, "Recording finalization failed at ${destination?.uri}", failure)
            }
            if (saved != null && destination != null &&
                lensPreferences().getBoolean(KEY_VIDEO_RAW_GCSV, true)) saveGyroflowLog(destination.name, recorder.gcsvText)
            runOnUiThread { finishVideoStop(stats, saved, rollingVf, rearmPreview, afterStop) }
        }, "VideoStop").start()
    }

    /** Writes `<stem>.gcsv` (Gyroflow IMU log) next to a saved `.craw`. Stop thread; never throws. */
    private fun saveGyroflowLog(takeName: String, text: String?) {
        if (text == null) return
        val name = takeName.substringBeforeLast('.') + ".gcsv"
        try {
            val out = DirectRecordingOutput.create(this, name, "application/octet-stream")
            val ok = try {
                java.io.FileOutputStream(out.fileDescriptor).use { it.write(text.toByteArray(Charsets.US_ASCII)) }
                out.finish(true)
            } catch (e: Exception) {
                out.close(); throw e
            }
            Log.i(LOG_TAG, "gyroflow log $name ok=$ok bytes=${text.length}")
        } catch (e: Exception) {
            Log.w(LOG_TAG, "gyroflow log $name failed: ${e.message}")
        }
    }

    private fun stopEncodedVideoRecording(rearmPreview: Boolean = true, afterStop: (() -> Unit)? = null) {
        val recorder = encodedVideoRecorder ?: return
        val destination = recordingDestination
        if (!videoRecording) return
        rawExposureOverlay.clear()
        recordingTools.stop()
        videoRecording = false
        setFocusPeakingVisible(false)
        updateQuickControls()
        setStatus("FINALIZING…")
        videoDebugRunnable?.let { videoDebugOverlay.removeCallbacks(it) }
        videoDebugRunnable = null
        // Viewfinder back as soon as the camera is free; the file finishes behind it.
        // A stabilized copy still needs the GPU after the take, so it keeps the old order.
        if (rearmPreview && !stabOutputMode().afterTake) recorder.onCameraReleased = {
            runOnUiThread {
                if (encodedVideoRecorder === recorder) {
                    encodedVideoCameraFree = true
                    hideRecordPreview()
                    startCameraWhenReady()
                }
            }
        }
        Thread({
            val stats = try { recorder.stop() } catch (e: Exception) {
                Log.w(LOG_TAG, "encoded-video stop failed", e)
                null
            }
            var saved: Uri? = null
            try {
                val valid = stats != null && stats.framesGraded > 0 && stats.outputBuffers > 0
                if (destination?.finish(valid) == true) saved = destination.uri
            } catch (e: Exception) {
                Log.e(LOG_TAG, "Recording finalization failed at ${destination?.uri}", e)
            }
            // Post-record stabilization, still on the stop thread (camera
            // closed, so the warp has the GPU). Any failure keeps the OG.
            var stabNote: String? = null
            val sidecar = recorder.stabSidecarFile
            val origin = saved
            if (stats != null && origin != null && destination != null && sidecar != null) {
                val r = stabilizeDirectTake(origin, destination.name, sidecar, stats)
                stabNote = r.first
                if (r.second != null) saved = r.second
            } else if (recorder.stabLiveUnavailable) {
                stabNote = "NOT STABILIZED"
            } else if (stats != null && stabOutputMode().afterTake) {
                stabNote = if (recorder.videoCodec == VideoCodec.CINEFORM) "NO STAB COPY FOR CINEFORM" else "NO GYRO • OG KEPT"
            }
            val note = stabNote
            runOnUiThread { finishEncodedVideoStop(stats, saved, rearmPreview, afterStop, note) }
        }, "EncodedVideoStop").start()
    }

    /**
     * Warps a finished direct take into `<stem>_STAB.mp4` in the same
     * recording folder (cache file, then one copy into a new destination).
     * Returns the status note and, for "Stabilized only" success (original
     * deleted), the URI to report as saved. Stop thread; never throws.
     */
    private fun stabilizeDirectTake(
        origin: Uri, originName: String, sidecar: File, stats: EncodedVideoRecorder.Stats,
    ): Pair<String, Uri?> {
        val mode = stabOutputMode()
        val work = File(File(cacheDir, "stab").apply { mkdirs() }, originName.substringBeforeLast('.') + "_STAB.mp4")
        try {
            if (!stats.hasStabGyro || !sidecar.isFile) return "NO GYRO • OG KEPT" to null
            runOnUiThread { setStatus("STABILIZING…") }
            val report = EncodedVideoStabilizer(applicationContext).stabilize(
                origin, sidecar, work, EncodedVideoProfile.fromName(stats.profile)
            ) { done, total ->
                if (done % 30 == 0) runOnUiThread { setStatus("STABILIZING $done/$total") }
            }
            Log.i(LOG_TAG, "encoded-video stab ok=${report.ok} warped=${report.framesWarped} " +
                "degraded=${report.framesDegraded} ms=${report.elapsedMs} err=${report.error}")
            if (!report.ok || !work.isFile || work.length() <= 0) return "STAB FAILED • OG KEPT" to null
            val out = DirectRecordingOutput.create(this, work.name, "video/mp4")
            val copied = try {
                java.io.FileInputStream(work).use { input ->
                    java.io.FileOutputStream(out.fileDescriptor).use { input.copyTo(it, 1 shl 20) }
                }
                out.finish(true)
            } catch (e: Exception) {
                Log.w(LOG_TAG, "stabilized copy failed", e)
                out.close()
                false
            }
            if (!copied) return "STAB SAVE FAILED • OG KEPT" to null
            if (mode == StabOutputMode.STABILIZED_ONLY && DirectRecordingOutput.delete(this, origin)) {
                return "STAB ${report.framesWarped}F" to out.uri
            }
            return "STAB ${report.framesWarped}F" to null
        } catch (e: Exception) {
            Log.w(LOG_TAG, "encoded-video stabilization failed", e)
            return "STAB FAILED • OG KEPT" to null
        } finally {
            try { work.delete() } catch (_: Exception) {}
            // `adb shell setprop debug.rawlens.stab_keep 1` keeps the sidecar
            // (cache/stab_keep/) for host-side analysis of a take.
            try {
                val keep = Class.forName("android.os.SystemProperties")
                    .getMethod("get", String::class.java)
                    .invoke(null, "debug.rawlens.stab_keep") == "1"
                if (keep) sidecar.copyTo(File(File(cacheDir, "stab_keep").apply { mkdirs() }, sidecar.name), true)
            } catch (_: Exception) {}
            try { sidecar.delete() } catch (_: Exception) {}
        }
    }

    private fun finishEncodedVideoStop(
        stats: EncodedVideoRecorder.Stats?,
        saved: Uri?,
        rearmPreview: Boolean,
        afterStop: (() -> Unit)?,
        stabNote: String? = null,
    ) {
        encodedVideoRecorder = null
        encodedVideoCameraFree = false
        // Next take: a fresh APV encoder ready again while framing.
        if (isVideoMode && videoCodecPref() == VideoCodec.APV_ANDROID) ApvEncoderPool.prewarm()
        updateQuickControls()
        recordingDestination = null
        lastEncodedVideoStats = stats
        hideRecordPreview()
        val mb = (stats?.fileBytes ?: 0L) / 1e6
        if (isVideoMode) {
            showRecordCore(rolling = false)
            findViewById<View>(R.id.shutter).contentDescription = "Record Encoded Video"
            refreshVideoButton()
            scheduleVideoHud()
            refreshVideoHud()
            refreshCaptureFormatControl()
            setStatus(
                if (stats == null) "REC FAILED • CHECK RECORDING FOLDER"
                else if (saved == null) "FINALIZATION FAILED • CHECK RECORDING FOLDER"
                else "SAVED • ${stats.framesGraded}F • ${"%.0f".format(mb)}MB" +
                    " • ${stats.profile}" +
                    (if (stats.hasAudio) "" else " • SILENT") +
                    (if (stats.framesDropped > 0) " • D${stats.framesDropped}" else "") +
                    (if (stats.fallbackWaits > 0) " • FB${stats.fallbackWaits}" else "") +
                    (if (stabNote != null) " • $stabNote" else "")
            )
            Log.i(
                LOG_TAG, "encoded-video saved sensor=${stats?.sensorSize} " +
                    "graded=${stats?.framesGraded} dropped=${stats?.framesDropped} " +
                    "waitFree=${stats?.waitFreeFrames} fallback=${stats?.fallbackWaits} " +
                    "cpuChain=${"%.1f".format(stats?.cpuChainMsAvg ?: 0f)}ms " +
                    "cpuMax=${"%.1f".format(stats?.cpuChainMsMax ?: 0f)}ms " +
                    "overBudget=${stats?.overBudgetFrames} " +
                    "cycleMax=${"%.1f".format(stats?.cycleMsMax ?: 0f)}ms " +
                    "cycleOver=${stats?.cycleOverBudget} " +
                    "head=${stats?.headDroppedFrames} " +
                    "preview=${stats?.previewFrames} previewSkipped=${stats?.previewSkipped} " +
                    "maxDepth=${stats?.maxBacklogDepth} " +
                    "starved=${stats?.inputStarved} degraded=${stats?.degradedFrames} " +
                    "errors=${stats?.frameErrors} resultMiss=${stats?.resultMiss} " +
                    "fused=${stats?.fusedFrames} copyAvg=${"%.1f".format(stats?.copyMsAvg ?: 0f)}ms " +
                    "copyMax=${"%.1f".format(stats?.copyMsMax ?: 0f)}ms " +
                    "fenceAvg=${"%.1f".format(stats?.fenceWaitMsAvg ?: 0f)}ms " +
                    "fenceMax=${"%.1f".format(stats?.fenceWaitMsMax ?: 0f)}ms " +
                    "shaded=${stats?.shadedFrames} " +
                    "stabGyro=${stats?.stabGyroSamples ?: 0} stab=${stabNote ?: "-"} " +
                    "destination=$saved " +
                    "file=${"%.1f".format(mb)}MB"
            )
        }
        if (rearmPreview) startCameraWhenReady()
        afterStop?.invoke()
    }

    private fun finishVideoStop(
        stats: RawVideoRecorder.Stats?,
        saved: Uri?,
        rollingVf: RawVfStats?,
        rearmPreview: Boolean,
        afterStop: (() -> Unit)?
    ) {
        videoRecorder = null
        updateQuickControls()
        recordingDestination = null
        val mb = (stats?.fileBytes ?: 0L) / 1e6
        // Viewfinder proof: fps + GPU (Vulkan zero-copy) vs CPU path while rolling.
        val vf = rollingVf
        if (isVideoMode) {
            showRecordCore(rolling = false)
            findViewById<View>(R.id.shutter).contentDescription = "Record RAW Video"
            refreshVideoButton()
            scheduleVideoHud()
            refreshVideoHud()
            refreshCaptureFormatControl()
            setStatus(
                if (stats == null) "REC FAILED • CHECK RECORDING FOLDER"
                else if (saved == null && stats.containerFrames == 0L) "NO FRAMES"
                else if (saved == null) "FINALIZATION FAILED • CHECK RECORDING FOLDER"
                else "SAVED • ${stats.containerFrames}F • ${"%.0f".format(mb)}MB" +
                    (if (stats.hasAudio) "" else " • SILENT") +
                    (if (stats.framesDropped > 0) " • D${stats.framesDropped}" else "")
            )
            Log.i(
                LOG_TAG, "video finalized destination=$saved frames=${stats?.framesEncoded} " +
                    "dropped=${stats?.framesDropped} skipped=${stats?.commitSkipped} " +
                    "audio=${stats?.audioFrames}f " +
                    "gyro=${stats?.gyroSamples} accel=${stats?.accelSamples} " +
                    "vf=${"%.1f".format(vf?.fps ?: 0f)}fps gpu=${vf?.gpu} " +
                    "file=${"%.1f".format(mb)}MB"
            )
        }
        if (rearmPreview) controller.start()
        // onPause stops with rearm=false; if the user already came back
        // while the drain was in flight, nobody else rearms — do it here.
        // While still paused, starting the camera would run it in background.
        else if (afterStop == null && activityResumed) controller.start()
        afterStop?.invoke()
    }

    /**
     * Explicit rescue of older app-staged recordings, oldest first.
     * New recordings already live at their final destination.
     */
    internal fun runVideoExportRetry() {
        Thread({
            val staged = RawVideoSaver.stagedTakes(videoStageDir(), null)
            if (staged.isEmpty()) return@Thread
            runOnUiThread { setStatus("SAVING ${staged.size} STAGED TAKE(S)…") }
            var saved = 0
            for (file in staged) {
                if (tryExportVideo(file) != null) saved++
            }
            runOnUiThread {
                setStatus(
                    if (saved == staged.size) "SAVED • $saved TAKE(S)"
                    else "SAVED $saved/${staged.size} • REST STAGED"
                )
            }
        }, "VideoExportRetry").start()
    }

    internal fun recordingStorageProbe(): (() -> Long)? =
        recordingDestination?.let { destination -> { destination.freeBytes() } }

    /** Top bar / full landscape HUD on screen: changes with a turn of the phone or the mode. */
    private var proHudShown = false to false

    private fun onProVideoHudChanged() {
        refreshVideoHud()
        if (!isVideoMode) return
        showRecordCore(videoRecording)
        refreshShutterAngleRow()
        scheduleVideoHud()
    }

    private fun scheduleVideoHud() {
        videoDebugRunnable?.let { videoDebugOverlay.removeCallbacks(it) }
        val tick = object : Runnable {
            override fun run() {
                if (!isVideoMode) return
                recordingTools.tick()
                val encoded = encodedVideoRecorder
                val rec = videoRecorder
                when {
                    encoded != null -> {
                        val snap = encoded.snapshot()
                        recordingTools.updateHealth(snap)
                        refreshVideoHudStatus(snap.elapsedMs, snap.framesDropped)
                        showVideoCounters {
                            String.format(
                                Locale.US, "%s %s %.1fMB\nMEM %d%% IO %d%% ENC %d%% WF%d FB%d P%d %.1fms",
                                snap.profile, snap.demosaic, snap.fileBytes / 1e6,
                                snap.memPct, snap.ioBusyPct, snap.encBusyPct,
                                snap.waitFreeFrames, snap.fallbackWaits, snap.previewFrames,
                                snap.cpuChainMsAvg
                            )
                        }
                    }
                    rec != null -> {
                        val snap = rec.snapshot()
                        recordingTools.updateHealth(snap)
                        refreshVideoHudStatus(snap.elapsedMs, snap.framesDropped)
                        showVideoCounters {
                            // Viewfinder proof, live: fps + GPU (Vulkan zero-copy) vs CPU.
                            val vf = controller.vfSnapshot()
                            formatVideoDebug(snap, vf?.fps ?: 0f, vf?.gpu == true)
                        }
                    }
                    else -> {
                        refreshVideoHudStatus(null, 0)
                        showVideoCounters {
                            if (encodedVideoEnabled) null else controller.vfSnapshot().let { vf ->
                                "VF %.0fFPS %s".format(Locale.US, vf?.fps ?: 0f, if (vf?.gpu == true) "GPU" else "CPU")
                            }
                        }
                    }
                }
                videoDebugRunnable?.let { videoDebugOverlay.postDelayed(it, 500L) }
            }
        }
        videoDebugRunnable = tick
        videoDebugOverlay.post(tick)
    }

    /** Engineering counters (queues, busy %, ms) only with Settings → Debug overlay on; the HUD shows the rest. */
    private fun showVideoCounters(line: () -> String?) {
        val text = if (lensPreferences().getBoolean(KEY_DEBUG_OVERLAY, false)) line() else null
        videoDebugOverlay.visibility = if (text == null) View.GONE else View.VISIBLE
        if (text != null) videoDebugOverlay.setTextIfChanged(text)
    }

    /** Persisted Encoded Video grade gain in EV stops, 0 (= ×1.0 neutral) out of
     * the box. Digital gain folded into the grade — the sensor keeps
     * auto-exposing; the recorder applies 2^value per frame. */
    internal fun encodedVideoGainPref(): Float =
        lensPreferences().getFloat(KEY_ENCODED_VIDEO_GAIN, 0f).coerceIn(-2f, 4f)

    /** Persisted Encoded Video grade saturation, 1.0 neutral (0..2). Per-phone CCMs differ. */
    internal fun encodedVideoSaturationPref(): Float =
        lensPreferences().getFloat(KEY_ENCODED_VIDEO_SATURATION, 1f).coerceIn(0f, 2f)

    /** Persisted Encoded Video grade vibrance, 0 neutral (-1..+1). */
    internal fun encodedVideoVibrancePref(): Float =
        lensPreferences().getFloat(KEY_ENCODED_VIDEO_VIBRANCE, 0f).coerceIn(-1f, 1f)

    /** Persisted Encoded Video grade brilliance, 0 neutral (-1..+1). */
    internal fun encodedVideoBrilliancePref(): Float =
        lensPreferences().getFloat(KEY_ENCODED_VIDEO_BRILLIANCE, 0f).coerceIn(-1f, 1f)

    /** True when the active lens can run a fixed 60,60 AE range (or the Lapis 60 fps mode). */
    internal fun lensSupports60Fps(): Boolean =
        redmiRootMode() == LapisRootProfile.Mode.VIDEO60 ||
            controller.vendorRawPreviewFpsRanges().any { it.first == 60 && it.last == 60 }

    /** Frame rates the video FPS choice offers on this lens: 60 only with AE 60,60. */
    internal fun videoFpsChoices(): List<Int> = sensorVideoMode()?.let { listOf(it.fps) } ?: if (lensSupports60Fps()) listOf(24, 30, 60) else listOf(24, 30)

    /**
     * One frame rate for RAW and Encoded Video: the active lens's AE rate (the same
     * per-lens value RAW video uses). 24/30/60 only; 60 heals to 30 on a lens without
     * AE 60,60, and "Default" reads as 30.
     */
    internal fun encodedVideoFpsPref(): Int {
        val fps = rawVideoFpsPref()
        return if (fps in videoFpsChoices()) fps else EncodedVideoProbe.FPS
    }

    private val reopenForFps = Runnable { if (::controller.isInitialized) controller.reopenCamera() }

    /** Steps the shared video frame rate and sets the lens AE range to match. */
    internal fun cycleEncodedVideoFps() {
        val rates = videoFpsChoices()
        setEncodedVideoFps(rates[(rates.indexOf(encodedVideoFpsPref()) + 1) % rates.size])
    }

    /** The selected lens records in a sensor mode of its own ([SensorVideoMode]). */
    internal fun sensorVideoMode(): SensorVideoMode? =
        DeviceLensProfiles.videoMode(controller.lensOptions().firstOrNull { it.selected }?.cameraId, controller.activeSettingsKey())

    internal fun setEncodedVideoFps(next: Int) {
        if (sensorVideoMode() != null) return
        if (videoRecording || videoRecorder != null || encodedVideoRecorder != null) return
        val cameraId = controller.activeSettingsKey() ?: return
        try {
            vendorKeyStore.update(cameraId) { it.copy(rawPreviewFps = next) }
            if (redmiRootMode() == LapisRootProfile.Mode.VIDEO60)
                LapisRootProfile.preferences(this).edit().putInt("video_fps", next).apply()
        } catch (failure: Exception) {
            setStatus("FRAME RATE NOT SAVED: ${failure.message.orEmpty()}")
            return
        }
        refreshVideoHud()
        refreshVideoSensorInfo()
        updateQuickControls()
        // The AE range is a session setting: reopen once after the last step.
        window.decorView.removeCallbacks(reopenForFps)
        window.decorView.postDelayed(reopenForFps, 250L)
        setStatus(if (lensSupports60Fps()) "VIDEO ${next}FPS" else "VIDEO ${next}FPS • THIS LENS MAX 30FPS")
    }

    /** Persisted Encoded Video encode size: 1080p out of the box (RAWR parity:
     * the widest-supported rung), 1440p/4K opt-in. Applies to the next take. */
    internal fun encodedVideoResPref(): EncodedVideoProbe.EncodeSize {
        val saved = lensPreferences().getString(KEY_ENCODED_VIDEO_RES, null)
        if (saved != null) return EncodedVideoProbe.encodeSizeForRes(saved)
        // Out of the box: 4K when the phone's encoder handles 4K at this frame rate,
        // else 1080p. The recorder still steps down the ladder if a take can't start.
        val fps = encodedVideoFpsPref()
        val uhd = runCatching {
            EncodedVideoProbe.supportsMain10At(3840, 2160, fps) || EncodedVideoProbe.supportsMain8At(3840, 2160, fps)
        }.getOrDefault(false)
        return EncodedVideoProbe.encodeSizeForRes(if (uhd) "UHD4K" else null)
    }

    internal fun cycleEncodedVideoRes() {
        val w = encodedVideoResPref().width
        setEncodedVideoRes(when {
            w > 2560 -> "HD1080"
            w > 1920 -> "UHD4K"
            else -> "QHD1440"
        })
    }

    internal fun setEncodedVideoRes(next: String) {
        if (videoRecording) return
        lensPreferences().edit().putString(KEY_ENCODED_VIDEO_RES, next).apply()
        refreshVideoHud()
        refreshVideoSensorInfo()
        updateQuickControls()
        val label = EncodedVideoProbe.encodeSizeForRes(next)
        setStatus("ENCODED VIDEO ${label.width}x${label.height} — NEXT TAKE")
    }

    /** Persisted Encoded Video output profile: BT709 out of the box. Applies to the next take. */
    internal fun encodedVideoProfile(): EncodedVideoProfile =
        EncodedVideoProfile.fromName(lensPreferences().getString(KEY_ENCODED_VIDEO_PROFILE, null))

    /** Persisted stab output mode: OG only out of the box. Applies to the next take. */
    internal fun stabOutputMode(): StabOutputMode =
        StabOutputMode.fromName(lensPreferences().getString(KEY_VIDEO_STAB_OUTPUT, null))

    /** Persisted Encoded Video demosaic backend: MHC out of the box. Applies to the next take. */
    /** 10 (default) or 8; applies to HEVC only (H.264 is always 8, APV always 10). */
    internal fun videoBitDepthPref(): Int =
        if (lensPreferences().getInt(KEY_VIDEO_BIT_DEPTH, 10) == 8) 8 else 10

    /** HEVC 10-bit "Master": 150 Mbps at 4K (2x the standard ladder). */
    internal fun hevcMasterPref(): Boolean = lensPreferences().getBoolean(KEY_HEVC_MASTER, false)

    /** User bitrate in Mbps for HEVC / H.264 takes; 0 = automatic (Standard / Master). */
    internal fun videoCustomBitrateMbpsPref(): Int =
        lensPreferences().getInt(KEY_VIDEO_CUSTOM_BITRATE_MBPS, 0).let {
            if (it <= 0) 0 else it.coerceIn(EncodedVideoProbe.CUSTOM_MIN_MBPS, EncodedVideoProbe.CUSTOM_MAX_MBPS)
        }

    private fun customBitrateTag(): String =
        videoCustomBitrateMbpsPref().let { if (it > 0) " ${it}M" else "" }

    /** DualGreen false-colour guard (Encoded Video), default on. */
    internal fun videoDualGreenGuardPref(): Boolean = lensPreferences().getBoolean(KEY_VIDEO_DG_GUARD, true)

    internal fun videoCodecShort(): String = when (videoCodecPref()) {
        VideoCodec.H264 -> "H264" + customBitrateTag()
        VideoCodec.HEVC -> "HEVC${videoBitDepthPref()}" +
            if (videoCustomBitrateMbpsPref() > 0) customBitrateTag()
            else if (videoBitDepthPref() == 10 && hevcMasterPref()) " MASTER" else ""
        VideoCodec.CINEFORM -> "CFHD"
        else -> "APV10"
    }

    internal fun videoCodecPref(): VideoCodec =
        VideoCodec.fromPreference(lensPreferences().getString(KEY_VIDEO_CODEC, null))

    internal fun apvQualityPref(): ApvVideoEncoder.Quality =
        ApvVideoEncoder.Quality.fromPreference(lensPreferences().getString(KEY_APV_QUALITY, null))

    internal fun cfhdQualityPref(): CfhdVideoEncoder.Quality =
        CfhdVideoEncoder.Quality.fromPreference(lensPreferences().getString(KEY_CFHD_QUALITY, null))

    internal fun videoDemosaic(): VideoDemosaic =
        VideoDemosaic.fromPreference(lensPreferences().getString(KEY_VIDEO_DEMOSAIC, null))

    internal fun encodedCodecShortLabel(): String =
        when (videoCodecPref()) {
            VideoCodec.H264 -> "H.264 8-bit" + customBitrateTag()
            VideoCodec.HEVC -> "HEVC ${videoBitDepthPref()}-bit" +
                if (videoCustomBitrateMbpsPref() > 0) customBitrateTag()
                else if (videoBitDepthPref() == 10 && hevcMasterPref()) " Master" else ""
            VideoCodec.APV_ANDROID -> "APV 10-bit HW"
            VideoCodec.CINEFORM -> "CineForm ${cfhdQualityPref().label}"
            else -> "APV 10-bit"
        }

    /** The running take was moved from an 8-bit codec to HEVC 10-bit for its profile. */
    private var encodedTakeUpgraded = false

    private fun encodedVideoBadgeLabel(recording: Boolean = false): String =
        if (recording) "● ${if (encodedTakeUpgraded) "HEVC 10-bit" else encodedCodecShortLabel()}" else encodedCodecShortLabel()

    internal fun encodedVideoOutputProfileLabel(): String {
        val profile = encodedVideoProfile()
        return if (profile == EncodedVideoProfile.SLOG3 && EncodedVideoLutLibrary(this).bakes)
            "LUT709" else profile.hudLabel
    }

    internal fun cycleEncodedVideoProfile() = setEncodedVideoProfile(encodedVideoProfile().next())

    internal fun setEncodedVideoProfile(next: EncodedVideoProfile) {
        if (videoRecording) return // encoder format is fixed at take start
        lensPreferences().edit().putString(KEY_ENCODED_VIDEO_PROFILE, next.name).apply()
        if (isVideoMode && encodedVideoEnabled) refreshCaptureFormatControl()
        refreshVideoHud()
        refreshVideoSensorInfo()
        updateQuickControls()
        setStatus("ENCODED VIDEO ${next.hudLabel} — NEXT TAKE")
    }

    internal fun formatEncodedVideoGain(ev: Float): String =
        "×%.1f".format(Locale.US, Math.pow(2.0, ev.toDouble()))

    internal fun encodedVideoGainText(ev: Float): String = "Encoded Video gain: ${formatEncodedVideoGain(ev)}"

    internal fun videoSoundOn(): Boolean =
        lensPreferences().getBoolean(KEY_VIDEO_AUDIO, true) &&
            checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    internal fun toggleVideoSound() {
        val next = !lensPreferences().getBoolean(KEY_VIDEO_AUDIO, true)
        lensPreferences().edit().putBoolean(KEY_VIDEO_AUDIO, next).apply()
        refreshVideoHud()
        setStatus(if (next) "SOUND ON • NEXT TAKE" else "SOUND OFF • NEXT TAKE")
    }

    /**
     * Video debug overlay: the same mono contract as the RAW VF overlay —
     * cadence, encode cost, drops, queue, file growth, stream rates, plus
     * the live viewfinder path (GPU = Vulkan zero-copy, CPU = NEON).
     */
    private fun formatVideoDebug(s: RawVideoRecorder.VideoStats, vfFps: Float, vfGpu: Boolean): String {
        val rec = videoRecorder
        val w = rec?.frameSize?.width ?: 0
        // No recorder in idle: skip the resolve entirely so dims stays empty
        // (resolving the 0x0 fallback would print a bogus "0x…" size).
        val resolved = if (rec == null) null else try {
            videoCrop.resolve(w.coerceAtLeast(2), rec.frameSize.height)
        } catch (_: Exception) {
            null
        }
        val dims = if (resolved != null) "${w}x${resolved.height}" else ""
        val mb = s.fileBytes / 1e6
        val secs = (s.elapsedMs / 1000.0).coerceAtLeast(0.5)
        val mbs = mb / secs
        val audioKf = s.audioFrames / 1000
        val gyroHz = (s.gyroSamples / secs).toInt()
        // Idle (no recorder yet) has no frame size: crop short stands alone
        // instead of leaving a leading blank.
        val head = if (dims.isEmpty()) videoCropShort() else "$dims ${videoCropShort()}"
        // Strip layout: two dense lines under the timecode, not a tall box.
        return String.format(
            Locale.US, "%.1fFPS %.1fms %s Q%d D%d F%d S%d\nA%dkf G%dHz VF %.0fFPS %s %.0fMB %.0fMB/s",
            s.fps, s.encodeMsAvg, head,
            s.queueDepth, s.framesDropped, s.framesEncoded, s.commitSkipped,
            audioKf, gyroHz, vfFps, if (vfGpu) "GPU" else "CPU", mb, mbs
        )
    }

    internal fun videoCropShort(crop: VideoCrop = videoCrop): String = when (crop) {
        VideoCrop.OPEN_GATE -> "GATE"
        VideoCrop.WIDE_16_9 -> "16:9"
        VideoCrop.SCOPE_2_39 -> "2.39"
        VideoCrop.UNIVISIUM_2_00 -> "2.00"
    }

    internal fun encodedVideoCrop(): VideoCrop =
        runCatching { VideoCrop.valueOf(lensPreferences().getString("encoded_video_crop", null) ?: "") }
            .getOrDefault(VideoCrop.WIDE_16_9)

    internal fun cycleEncodedVideoCrop() {
        if (videoRecording) return
        val crops = listOf(VideoCrop.WIDE_16_9, VideoCrop.OPEN_GATE, VideoCrop.SCOPE_2_39, VideoCrop.UNIVISIUM_2_00)
        setEncodedVideoCrop(crops[(crops.indexOf(encodedVideoCrop()) + 1) % crops.size])
    }

    internal fun setEncodedVideoCrop(next: VideoCrop) {
        if (videoRecording) return
        lensPreferences().edit().putString("encoded_video_crop", next.name).apply()
        if (encodedVideoEnabled) guideOverlay.videoCrop = next
        refreshVideoSensorInfo()
        setStatus("ENCODED VIDEO CROP • ${next.label} • NEXT TAKE")
        updateQuickControls()
    }

    internal fun cycleVideoCrop() {
        if (encodedVideoEnabled) {
            cycleEncodedVideoCrop()
            return
        }
        val values = VideoCrop.entries
        setRawVideoCrop(values[(values.indexOf(videoCrop) + 1) % values.size])
    }

    /** The part of the sensor picture the next take keeps, when it is a RAW Lite take. */
    private fun rawLiteWindow(): Pair<RawLiteWindow, android.util.Size>? {
        if (encodedVideoEnabled || android.os.Build.VERSION.SDK_INT < 33) return null
        if (CrawWriter.normalizeCodec(lensPreferences().getInt(KEY_VIDEO_CRAW_CODEC, CrawWriter.DEFAULT_CODEC)) != CrawWriter.CODEC_RAW_LITE) return null
        return runCatching {
            val chip = RawLiteEncoder.hardware ?: return null
            val manager = getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
            val size = videoCameraInfo(manager)?.second ?: return null
            val picture = android.util.Size(size.width, sensorVideoMode()?.rows ?: size.height)
            val crop = videoCrop.resolve(picture.width, picture.height)
            RawLiteWindow.of(picture.width, crop.top, crop.height, chip.maxWidth, chip.maxHeight) to picture
        }.getOrNull()
    }

    internal fun setRawVideoCrop(next: VideoCrop) {
        if (videoRecorder != null && rawLiteWindow() != null) {
            setStatus("STOP RECORDING TO CHANGE THE CROP")
            return
        }
        videoCrop = next
        lensPreferences().edit().putString(KEY_VIDEO_CROP, videoCrop.name).apply()
        videoRecorder?.crop = videoCrop // mid-record safe, no session reconfig
        guideOverlay.videoCrop = videoCrop
        refreshVideoSensorInfo()
        refreshVideoHud()
        setStatus("CROP • ${videoCrop.label.uppercase(Locale.US)}")
        updateQuickControls()
    }

    internal fun refreshVideoSensorInfo() {
        if (!isVideoMode) return
        if (encodedVideoEnabled && videoRecorder == null) {
            guideOverlay.recordedPart = null
            val width = encodedVideoResPref().width
            val size = if (width == 3840 && encodedVideoCrop() != VideoCrop.OPEN_GATE) "4K" else "${width}×${EncodedVideoLadder.encodedVideoHeight(width, encodedVideoCrop())}"
            findViewById<TextView>(R.id.sensorInfo)?.text = "$size · ${encodedVideoFpsPref()} fps"
            findViewById<TextView>(R.id.dngInfo)?.text = "· ${encodedVideoOutputProfileLabel()}"
            return
        }
        val lite = rawLiteWindow()
        guideOverlay.recordedPart = lite?.let { (window, picture) ->
            window.width / picture.width.toFloat() to window.height / picture.height.toFloat()
        }
        if (lite != null) {
            findViewById<TextView>(R.id.sensorInfo)?.text = "${lite.first.width}x${lite.first.height} • ${rawVideoFpsPref()}FPS"
            findViewById<TextView>(R.id.dngInfo)?.text = "· ${videoCrop.label.uppercase(Locale.US)} • LITE"
            return
        }
        val rec = videoRecorder
        val idlePreview = if (rec == null) videoBinPreview() else null
        val binned = rec?.binActive == true || idlePreview != null
        val dims = when {
            rec != null -> {
                val r = runCatching {
                    videoCrop.resolve(rec.frameSize.width, rec.frameSize.height, binned)
                }.getOrNull()
                if (r != null) {
                    val w = if (binned) r.width / 2 else r.width
                    val h = if (binned) r.height / 2 else r.height
                    "${w}x$h"
                } else "${rec.frameSize.width}x?"
            }
            idlePreview != null -> idlePreview
            else -> "FULL SENSOR"
        }
        val binTag = if (binned) " • BIN" else ""
        findViewById<TextView>(R.id.sensorInfo)?.text = "$dims • ${rawVideoFpsPref()}FPS"
        findViewById<TextView>(R.id.dngInfo)?.text =
            "· ${videoCrop.label.uppercase(Locale.US)}$binTag"
    }

    /**
     * Idle-mode encoded-dims preview (`"2040x1528 BIN"` style) when the next
     * take would bin, else null. Best-effort: any camera failure falls back
     * to the plain full-sensor line.
     */
    private fun videoBinPreview(): String? {
        if (!lensPreferences().getBoolean(KEY_VIDEO_BINNING, VIDEO_BINNING_DEFAULT)) return null
        val manager =
            getSystemService(Context.CAMERA_SERVICE) as? android.hardware.camera2.CameraManager
                ?: return null
        val (cameraId, size) = runCatching { videoCameraInfo(manager) }.getOrNull() ?: return null
        val chars = resolveVideoCameraRoute(manager, cameraId)?.characteristics ?: return null
        val cfa = chars.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        if (!RawVideoRecorder.binningActive(true, cfa, size.width)) return null
        val r = runCatching { videoCrop.resolve(size.width, size.height, true) }.getOrNull()
            ?: return null
        return "${size.width / 2}x${r.height / 2} BIN"
    }

    internal fun videoCameraInfo(
        manager: android.hardware.camera2.CameraManager
    ): Pair<String, android.util.Size>? {
        // Record on the lens the lens row selected (the one the idle preview
        // shows); fall back to the first RAW-capable back camera.
        val selected = runCatching { controller.lensOptions().firstOrNull { it.selected }?.cameraId }
            .getOrNull()
        // Same open ID as the photo session: a refused logical route already fell
        // back to its direct physical sensor there (Poco F7 RAW video -38).
        val direct = selected?.let { runCatching { controller.directPhysicalOpenIdFor(it) }.getOrNull() }
        val ids = (listOfNotNull(direct, selected) + runCatching { manager.cameraIdList.toList() }
            .getOrDefault(emptyList())).distinct()
        for (id in ids) {
            val chars = resolveVideoCameraRoute(manager, id)?.characteristics ?: continue
            sensorVideoMode()?.takeIf { id == selected }?.let { return id to android.util.Size(it.width, it.height) }
            val rootMode=LapisRootProfile.mode(this)
            if(id=="0" && LapisRootSession.Spec(rootMode).video) {
                val spec=LapisRootSession.Spec(rootMode)
                return id to android.util.Size(spec.width,spec.height)
            }
            val size = chars.get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR)
                ?.maxByOrNull { it.width * it.height }
                // Hidden-RAW Samsung (M35): the map omits RAW_SENSOR; photo records at the trial size.
                ?: SamsungRawCompatibility.trialSize(chars)
                ?: continue
            return id to size
        }
        return null
    }

    private fun videoContainerMeta(
        manager: android.hardware.camera2.CameraManager,
        cameraId: String,
        size: android.util.Size
    ): String {
        val chars = requireNotNull(resolveVideoCameraRoute(manager, cameraId)) {
            "Video camera route $cameraId is unavailable"
        }.characteristics
        val orientation =
            chars.get(android.hardware.camera2.CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val cfa =
            chars.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        val bin = RawVideoRecorder.binningActive(
            lensPreferences().getBoolean(KEY_VIDEO_BINNING, VIDEO_BINNING_DEFAULT), cfa, size.width
        )
        return "{\"UniqueCameraModel\":\"${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}\"," +
            "\"width\":${size.width},\"height\":${size.height}," +
            "\"crop\":\"${videoCrop.name}\",\"fps\":${rawVideoFpsPref()}," +
            (if (bin) "\"binning\":\"" +
                (if (lensPreferences().getString(KEY_VIDEO_BINNING_MODE, BINNING_RGB) == BINNING_CFA) "remosaic2x2" else "rgb2x2") +
                "\"," else "") +
            "\"sensorOrientation\":$orientation,\"encoder\":\"RawLens-Video\"}"
    }

    private fun cycleTimer() {
        timerSeconds = when (timerSeconds) {
            0 -> 2
            2 -> 5
            else -> 0
        }
        timerQuick.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        setStatus(if (timerSeconds == 0) "TIMER OFF" else "TIMER • ${timerSeconds}S")
        updateQuickControls()
    }

    private fun toggleReleaseMode() {
        releaseMode = (releaseMode + 1) % 2
        lensPreferences().edit().putInt(KEY_RELEASE_MODE, releaseMode).apply()
        Log.i(LOG_TAG, "Release mode=${releaseModeLabel(releaseMode)}")
        setStatus(if (releaseMode == 1) "BURST ×6" else "SINGLE")
        updateQuickControls()
    }

    private fun toggleHdrEnabled() {
        val target = HdrShutterExclusivity.bracketToggled(
            hdrEnabled, hdrPlusSettings.enabled)
        // HDR bracket and HDR+ both merge one shutter press into one DNG,
        // so they cannot run together: enabling the bracket turns HDR+ off.
        // While a merge is saving it stays locked on, and the bracket stays
        // off with it, so two tiles never show on.
        if (target.first) turnMfsrOff()
        if (target.second != hdrPlusSettings.enabled &&
            !applyHdrPlusSettings(hdrPlusSettings.copy(enabled = target.second))) {
            return
        }
        hdrEnabled = target.first
        lensPreferences().edit().putBoolean(KEY_HDR_ENABLED, hdrEnabled).apply()
        if (hdrEnabled) {
            // Leaving ZSL with the bracket: its frames are forward
            // captures, so the AUTO metering takes over again.
            val nextMode = HdrShutterExclusivity.modeAfterBracketEnabled(captureExposureMode)
            if (nextMode != captureExposureMode) applyCaptureExposureMode(nextMode)
        }
        Log.i(LOG_TAG, "HDR enabled=$hdrEnabled")
        setStatus(if (hdrEnabled) "BRACKETS ON" else "BRACKETS OFF")
        updateQuickControls()
    }

    /** A merger tile took the shutter: the HDR bracket turns off. */
    private fun turnHdrBracketOff() {
        if (!hdrEnabled) return
        hdrEnabled = false
        lensPreferences().edit().putBoolean(KEY_HDR_ENABLED, false).apply()
        Log.i(LOG_TAG, "HDR enabled=false")
        updateQuickControls()
    }

    private fun releaseModeLabel(mode: Int) = when (mode) {
        1 -> "BURST_6"; else -> "SINGLE"
    }

    private fun captureModeLabel(useHdr: Boolean, useBurst: Boolean) = when {
        useHdr -> "HDR_3"
        useBurst -> "BURST_6"
        else -> "SINGLE"
    }

    /**
     * RAW-based ETTR single exposure: OFF → ON → OFF.
     * AUTO mode only: PROGRAM owns exposure through its own RAW loop.
     */
    private fun toggleEttr() {
        if (captureExposureMode != CaptureExposureMode.AUTO) {
            setStatus("ETTR NEEDS AUTO")
            return
        }
        val current = ettrSettings()
        val next = current.copy(enabled = !current.enabled)
        saveEttrSettings(next)
        setStatus(if (next.enabled) "ETTR ON" else "ETTR OFF")
        findViewById<View>(R.id.ettrQuick)
            .performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
    }

    // Future SR hook: toggleRawSuperResolution() here (exclusive tile: SR takes
    // the ring from HDR+, plus the HDR bracket shutter).

    internal fun toggleHdrPlus() {
        val pair = HdrShutterExclusivity.plusToggled(
            hdrEnabled, hdrPlusSettings.enabled)
        val enabled = pair.second
        if (enabled) turnMfsrOff()
        if (applyHdrPlusSettings(hdrPlusSettings.copy(enabled = enabled))) {
            // HDR+ takes the shutter from the HDR bracket: both merge one
            // shutter press into one DNG, so the bracket turns off.
            if (pair.first != hdrEnabled) turnHdrBracketOff()
            setStatus(if (enabled) "HDR+ ON" else "HDR+ OFF")
        }
    }

    /** Plain single photos: whichever merge is on turns off. */
    internal fun turnMergesOff() {
        if (hdrPlusSettings.enabled) toggleHdrPlus()
        if (mfsrSettings.enabled) toggleSharpMerge(mfsrSettings.engine)
    }

    internal fun toggleSharpMerge(which: MfsrEngine) {
        // Own tile per engine: tapping an active tile turns the sharp merge off;
        // tapping the other engine's tile switches the shared path over to it.
        val next = if (mfsrSettings.isOn(which)) mfsrSettings.copy(enabled = false)
        else mfsrSettings.copy(enabled = true, engine = which)
        val enabled = next.enabled
        if (applyMfsrSettings(next)) {
            // The sharp merger takes the shutter: HDR+ and the HDR
            // bracket both merge one press into one artifact, so they
            // turn off (same rule as HDR+ taking it from the bracket).
            if (enabled) {
                if (hdrPlusSettings.enabled) {
                    applyHdrPlusSettings(hdrPlusSettings.copy(enabled = false))
                }
                turnHdrBracketOff()
            }
            setStatus(if (enabled) "${next.label} ON" else "${mfsrSettings.label} OFF")
        }
    }

    /** A merger tile took the shutter: the sharp merger turns off. */
    private fun turnMfsrOff() {
        if (!mfsrSettings.enabled) return
        // Controller may be saving (LOCKED): keep the tile honest by
        // only clearing on success.
        if (applyMfsrSettings(mfsrSettings.copy(enabled = false))) {
            Log.i(LOG_TAG, "${mfsrSettings.label} enabled=false")
            updateQuickControls()
        }
    }

    internal fun applyPhotoOutputSettings(settings: JpegOutputSettings): Boolean {
        if (!controller.setJpegOutputSettings(settings)) return false
        lensPreferences().edit().apply {
            if (settings.mono.enabled && mfsrSettings.enabled) {
                mfsrSettings = controller.mfsrSettings()
                putBoolean(MfsrSettings.KEY_ENABLED, mfsrSettings.enabled)
            }
            putString(MonoMode.PREFERENCE_KEY, settings.mono.mode.name)
            putBoolean(MonoMode.KEY_KEEP_COLOR_DNG, settings.mono.keepColorDng)
        }.apply()
        return true
    }

    internal fun applyMfsrSettings(settings: MfsrSettings): Boolean {
        if (!controller.setMfsrSettings(settings)) {
            setStatus("${mfsrSettings.label} LOCKED • SAVING")
            return false
        }
        mfsrSettings = settings
        lensPreferences().edit().apply {
            if (settings.enabled && MonoMode.read(lensPreferences()).enabled) {
                putString(MonoMode.PREFERENCE_KEY, MonoMode.OFF.name)
            }
            settings.toPreferences().forEach { (key, value) ->
                when (value) {
                    is Boolean -> putBoolean(key, value)
                    is String -> putString(key, value)
                    is Int -> putInt(key, value)
                    is Float -> putFloat(key, value)
                }
            }
        }.apply()
        updateQuickControls()
        return true
    }

    /**
     * Long-press the HDR+ tile: cycle the merge quality (Fast spatial ↔
     * HQ frequency). Works whether HDR+ is on or off; the choice persists
     * for the next capture.
     */
    /** LK-R quick-tile long-press: HDR Auto -> On -> Off (Settings -> Merge -> LK-R HDR). */
    private fun cycleLkrHdr() {
        val next = when (mfsrSettings.lkrHdr) {
            LkrHdrMode.AUTO -> LkrHdrMode.ON
            LkrHdrMode.ON -> LkrHdrMode.OFF
            LkrHdrMode.OFF -> LkrHdrMode.AUTO
        }
        if (applyMfsrSettings(mfsrSettings.copy(lkrHdr = next))) {
            setStatus("LK-R v2 HDR • ${next.label.uppercase()}")
        }
    }

    private fun cycleHdrPlusQuality() {
        val settings = when {
            hdrPlusSettings.autoQuality ->
                hdrPlusSettings.copy(autoQuality = false, highQuality = true)
            hdrPlusSettings.highQuality -> hdrPlusSettings.copy(highQuality = false)
            else -> hdrPlusSettings.copy(autoQuality = true)
        }
        if (applyHdrPlusSettings(settings)) {
            setStatus(
                when {
                    settings.autoQuality -> "HDR+ QUALITY • AUTO"
                    settings.highQuality -> "HDR+ QUALITY • HQ"
                    else -> "HDR+ QUALITY • FAST"
                }
            )
        }
    }

    internal fun applyHdrPlusSettings(settings: HdrPlusSettings): Boolean {
        if (!controller.setHdrPlusSettings(settings)) {
            setStatus("HDR+ LOCKED • SAVING")
            return false
        }
        hdrPlusSettings = settings
        lensPreferences().edit().apply {
            settings.toPreferences().forEach { (key, value) ->
                when (value) {
                    is Boolean -> putBoolean(key, value)
                    is String -> putString(key, value)
                    is Float -> putFloat(key, value)
                }
            }
        }.apply()
        updateQuickControls()
        return true
    }

    internal fun hdrPlusQuickText(): String {
        val available = !dualRawEnabled &&
            (captureExposureMode != CaptureExposureMode.ZSL || rawZslStatus.state != RawZslState.FALLBACK)
        return hdrPlusSettings.quickText(
            lensPreferences().getInt(KEY_RAW_ZSL_FRAME_COUNT, DEFAULT_RAW_ZSL_FRAME_COUNT),
            rawZslStatus.bufferedFrames, available, rawZslStatus.hdrPlusBusy,
            zsl = captureExposureMode == CaptureExposureMode.ZSL
        )
    }

    internal fun saveEttrSettings(settings: EttrSettings) {
        lensPreferences().edit()
            .putBoolean(KEY_ETTR_ENABLED, settings.enabled)
            .putFloat(KEY_ETTR_HEADROOM_EV, settings.headroomEv)
            .putInt(KEY_ETTR_ISO_LIMIT, settings.isoLimit)
            .apply()
        controller.setEttrSettings(settings)
        updateQuickControls()
    }

    internal fun ettrHeadroomText(headroomEv: Float): String =
        String.format(java.util.Locale.US, "Highlight headroom: -%.1f EV", headroomEv)

    internal fun ettrIsoLimitText(isoLimit: Int): String =
        "ISO ceiling: " + (isoLimit.takeIf { it > 0 }?.toString() ?: "SENSOR MAX")

    private fun cycleCaptureExposureMode(step: Int = 1) {
        // The photo switcher doubles as the video exit: in VIDEO mode it
        // returns straight to the last photo mode instead of cycling.
        if (isVideoMode) {
            exitVideoMode()
            return
        }
        // Night is not on the wheel: the dial is its exit, like video's.
        if (captureExposureMode == CaptureExposureMode.NIGHT) {
            exitNightMode()
            return
        }
        val modes = CaptureExposureMode.dialOrder
        val index = modes.indexOf(captureExposureMode)
        val next = (index + step).mod(modes.size)
        if (modes[next] != CaptureExposureMode.SHUTTER_PRIORITY || controller.shutterPriorityRange() != null) {
            applyCaptureExposureMode(modes[next])
            return
        }

        val fallback = modes[(next + if (step < 0) -1 else 1).mod(modes.size)]
        when (val readout = redmiRootMode()) {
            LapisRootProfile.Mode.DCG14, LapisRootProfile.Mode.CROP_2X_DSG,
            LapisRootProfile.Mode.CROP_4X_DSG, LapisRootProfile.Mode.DCG169 -> {
                val readoutName = readout.label.substringBefore(" · ")
                RawLensDialogBuilder(this)
                    .setTitle("Shutter priority")
                    .setMessage("$readoutName requires automatic exposure. Switch to the 12.5 MP readout to set shutter speed in S.")
                    .setPositiveButton("Switch to 12.5 MP") { _, _ ->
                        shutterPriorityAfterReadoutSwitch = true
                        controller.selectLens("0", LapisRootProfile.Mode.NORMAL.argument)
                    }
                    .setNegativeButton("Continue to ${fallback.dialMark}") { _, _ ->
                        applyCaptureExposureMode(fallback)
                    }
                    .show()
            }
            else -> {
                applyCaptureExposureMode(fallback)
                Toast.makeText(this, Localization.text("Shutter priority requires manual sensor control on this lens."),
                    Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun cycleCaptureFormat() {
        if (selectPhotoFormat(captureFormat.next(), developedFormat))
            findViewById<View>(R.id.formatQuick).performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
    }

    /** Files of the next photos: [format], with [developed] as the finished picture. False while a photo is saving. */
    internal fun selectPhotoFormat(format: CaptureFormat, developed: DevelopedFormat): Boolean {
        if ((developed != developedFormat && !controller.setDevelopedFormat(developed)) || !controller.setCaptureFormat(format)) {
            setStatus("LOCKED • SAVING")
            return false
        }
        developedFormat = developed
        captureFormat = format
        lensPreferences().edit().putString(KEY_CAPTURE_FORMAT, format.name).putString(KEY_DEVELOPED_FORMAT, developed.name).apply()
        applyScopeSource()
        refreshCaptureFormatControl()
        // FOLLOW tonemap follows the format inside the controller (setCaptureFormat pushes
        // the render state); just refresh the badge label here.
        setStatus(captureStatusLabel())
        return true
    }

    /** Hold on the format label, pill or tile: JPEG <-> JXL, keeping the DNG pairing. */
    internal fun toggleDevelopedFormat(source: View) {
        if (isVideoMode) return
        if (!captureFormat.includesJpeg) {
            setStatus("DNG ONLY • TAP TO ADD ${developedFormat.label}")
            return
        }
        val next = developedFormat.next()
        if (!controller.setDevelopedFormat(next)) {
            setStatus("LOCKED • SAVING")
            return
        }
        source.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        developedFormat = next
        lensPreferences().edit().putString(KEY_DEVELOPED_FORMAT, next.name).apply()
        refreshCaptureFormatControl()
        setStatus(captureStatusLabel())
    }

    private fun refreshFormatTile() {
        findViewById<TextView>(R.id.formatQuick).apply {
            setTextIfChanged("FORMAT\n" + when {
                !captureFormat.includesJpeg -> "DNG"
                captureFormat.includesDng -> "${developedFormat.token}+DNG"
                else -> developedFormat.label
            })
            contentDescription = "Capture format ${captureBadgeLabel()}. " +
                "Tap to change format, hold to switch JPEG and JXL."
        }
    }

    /** Badge-style pairing label: developed container plus DNG when paired. */
    private fun captureBadgeLabel(): String =
        when (redmiRootMode()) {
            LapisRootProfile.Mode.HEXADECA_200 -> "DNG · 200 → 50 MP"
            LapisRootProfile.Mode.HEXA_2X -> "2× · 200 MP"
            LapisRootProfile.Mode.HEXA_4X -> "4× · 200 MP"
            LapisRootProfile.Mode.FULL -> "50 MP • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.DCG14 -> (if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG") + " · DCG14"
            LapisRootProfile.Mode.CROP_4X -> "4× • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.CROP_2X -> "2× • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.VIDEO60 -> "9.4 MP • RAW10 • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.CROP_2X_DSG -> "2× DSG • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.CROP_4X_DSG -> "4× DSG • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.DCG169 -> "DCG14 16:9 • " + if (captureFormat.includesJpeg) developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
            LapisRootProfile.Mode.VIDEO120 -> "1080p • 120 FPS • RAW10"
            LapisRootProfile.Mode.NORMAL -> if (captureFormat.includesJpeg)
                developedFormat.badgeLabel(captureFormat.includesDng) else "DNG"
        }

    /** Short status tokens for the format switch; JPEG default matches legacy. */
    private fun captureStatusLabel(): String = when {
        !captureFormat.includesJpeg -> "DNG ONLY"
        captureFormat.includesDng -> "${developedFormat.token}+DNG"
        else -> developedFormat.token
    }

    /** Shutter-side WYSIWYG switch: FOLLOW -> RAW -> JPEG -> FOLLOW. */
    internal fun cycleVfPreviewMode() {
        selectVfPreviewMode(when (vfPreviewMode) {
            VfPreviewMode.FOLLOW -> VfPreviewMode.RAW
            VfPreviewMode.RAW -> VfPreviewMode.JPEG
            VfPreviewMode.JPEG -> VfPreviewMode.FOLLOW
        })
    }

    internal fun selectVfPreviewMode(mode: VfPreviewMode) {
        vfPreviewMode = mode
        lensPreferences().edit().putString(KEY_VF_PREVIEW_MODE, vfPreviewMode.name).apply()
        controller.setVfPreviewMode(vfPreviewMode)
        setStatus("VF • ${vfPreviewMode.name}")
    }

    /** Current preview mode and every mode with its label for the active capture format. */
    internal fun vfPreviewModeChoice(): Pair<VfPreviewMode, (VfPreviewMode) -> String> =
        vfPreviewMode to { mode -> mode.label(captureFormat) }

    /** RAW VF debug-overlay tap: cycle the engine AUTO -> GPU -> CPU -> BGU -> BGU_CPU. */
    private fun cycleVfEngineMode() {
        val next = controller.cycleVfEngineMode()
        lensPreferences().edit().putString(KEY_VF_ENGINE_MODE, next.name).apply()
        rawVfDebugOverlay.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        refreshVfEngineContentDescription()
        setStatus("VF • ${next.name}")
    }

    private fun refreshVfEngineContentDescription() {
        val mode = runCatching { controller.vfEngineMode() }.getOrDefault(VfEngineMode.AUTO)
        rawVfDebugOverlay.contentDescription =
            "RAW viewfinder engine ${mode.name}. Tap to switch the GPU / CPU / BGU / BGU-CPU engine."
        vfEngineButton?.apply {
            text = "RAW VF\n" + if (mode == VfEngineMode.BGU_CPU) "BGU·CPU" else mode.name
            contentDescription = rawVfDebugOverlay.contentDescription
        }
    }

    /** Shows exactly one VF surface: BGU or legacy, per the controller route. */
    private fun applyVfRoute(isBgu: Boolean) {
        val hidden = ispDisplayShown
        findViewById<BguViewfinder>(R.id.bguViewfinder)?.visibility =
            if (isBgu && !hidden) android.view.View.VISIBLE else android.view.View.GONE
        findViewById<RawViewfinder>(R.id.rawViewfinder)?.visibility =
            if (isBgu || hidden) android.view.View.GONE else android.view.View.VISIBLE
    }

    private var ispDisplayShown = false

    /** ISP preview on screen: removing the RAW/BGU VF surface (media overlay) reveals the ISP SurfaceView below. */
    private fun applyIspDisplay(show: Boolean) {
        ispDisplayShown = show
        applyVfRoute(controller.isBguActive())
    }

    internal fun ispPreviewAlways(): Boolean = lensPreferences().getBoolean(KEY_ISP_PREVIEW_ALWAYS, false)

    internal fun setIspPreviewAlways(always: Boolean) {
        lensPreferences().edit().putBoolean(KEY_ISP_PREVIEW_ALWAYS, always).apply()
        applyIspPreviewSettings()
    }

    private fun applyIspPreviewSettings() {
        controller.setIspPreviewAlways(ispPreviewAlways())
        controller.setLowPowerViewfinder(lowPowerVf(), lowPowerVfRest())
    }

    internal fun lowPowerVf(): LowPowerVf =
        LowPowerVf.fromPreference(lensPreferences().getString(LowPowerVf.KEY, null))

    internal fun lowPowerVfRest(): Boolean = lensPreferences().getBoolean(LowPowerVf.KEY_REST, true)

    internal fun setLowPowerVf(mode: LowPowerVf, rest: Boolean) {
        lensPreferences().edit().putString(LowPowerVf.KEY, mode.name).putBoolean(LowPowerVf.KEY_REST, rest).apply()
        applyIspPreviewSettings()
    }

    /** Recording fan-out target: the same routed engine [applyVfRoute] shows. */
    private fun recorderViewfinder(isBgu: Boolean): VfEngine? =
        selectRoutedViewfinder<VfEngine>(
            isBgu,
            findViewById<BguViewfinder>(R.id.bguViewfinder),
            findViewById<RawViewfinder>(R.id.rawViewfinder)
        )

    internal fun cycleVfResolution() {
        val next = when (vfResolution) {
            VfResolution.MIN -> VfResolution.MID
            VfResolution.MID -> VfResolution.HIGH
            VfResolution.HIGH -> VfResolution.MAX
            else -> VfResolution.MIN
        }
        selectVfResolution(next)
    }

    internal fun selectVfResolution(next: Int) {
        vfResolution = next
        lensPreferences().edit().putInt(KEY_VF_RESOLUTION, next).apply()
        controller.setVfTargetLongEdge(next)
        setStatus("VF • ${next}PX")
    }

    internal fun refreshCaptureFormatControl() {
        refreshFormatTile()
        lookPanel?.onAvailabilityChanged()
        refreshVideoLook()
        // Same authority rule as the info labels: in VIDEO mode the badge
        // follows the video format regardless of stills state updates.
        if (isVideoMode) {
            rawBadge.text = if (encodedVideoEnabled) encodedVideoBadgeLabel(videoRecording)
                else if (videoRecording) "● RAW Video" else "RAW Video"
            rawBadge.setTextColor(getColor(if (videoRecording) R.color.danger else R.color.text_primary))
            rawBadge.contentDescription = null
            return
        }
        rawBadge.text = captureBadgeLabel()
        rawBadge.setTextColor(getColor(R.color.text_primary))
        val zslLabel = when (rawZslStatus.state) {
            RawZslState.OFF -> "ZSL off"
            RawZslState.WARMING_UP -> "ZSL warming"
            RawZslState.ACTIVE -> "ZSL active"
            RawZslState.FALLBACK -> "ZSL unavailable"
        }
        rawBadge.contentDescription = "Capture format ${captureBadgeLabel()}. $zslLabel. ${rawZslStatus.detail}"
    }

    internal fun applyCaptureExposureMode(mode: CaptureExposureMode) {
        // Photo-mode editors must not activate PROGRAM/ZSL or rewrite photo preferences in video.
        if (isVideoMode) return
        shutterPriorityAfterReadoutSwitch = false
        val shutterPriorityNanos = if (mode == CaptureExposureMode.SHUTTER_PRIORITY) {
            if (controller.shutterPriorityRange() == null) {
                setStatus("SHUTTER PRIORITY UNAVAILABLE ON THIS LENS")
                return
            }
            storedShutterPriorityNanos()
        } else null
        // A RAW gap holds the last scope frame until new sensor samples arrive.
        if (::histogramView.isInitialized && histogramEnabled) {
            rawScopeLive = false
            refreshScopeContentDescription()
        }
        captureExposureMode = mode
        val dynamic = dynamicExposureSettings().copy(enabled = mode.usesProgramAe)
        lensPreferences().edit()
            .putInt(KEY_CAPTURE_EXPOSURE_MODE, mode.ordinal)
            .putBoolean(KEY_RAW_ZSL, mode == CaptureExposureMode.ZSL)
            .putBoolean(KEY_DYNAMIC_EXPOSURE, dynamic.enabled)
            .apply()
        closeFloatingPanels()
        controller.setCaptureExposureMode(mode, shutterPriorityNanos)
        if (mode.editsProgramProfile) controller.setProgramAeProfile(programProfile())
        if (mode == CaptureExposureMode.PROGRAM) {
            isoControl.postDelayed({
                if (captureExposureMode == CaptureExposureMode.PROGRAM && !isVideoMode) showProgramPanelHintOnce()
            }, 400L)
        }
        refreshExposureAutoIndicators()
        modeButton.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        setStatus(when (mode) {
            CaptureExposureMode.AUTO -> "AUTO AE"
            CaptureExposureMode.PROGRAM -> "PROGRAM"
            CaptureExposureMode.SHUTTER_PRIORITY -> "SHUTTER PRIORITY • TAP SS TO SET SPEED"
            CaptureExposureMode.ZSL -> "ZSL"
            CaptureExposureMode.MANUAL -> "MANUAL"
            CaptureExposureMode.NIGHT -> "NIGHT • HOLD STILL WHILE CAPTURING"
        })
        updateQuickControls()
        updateProgramChipStates()
        refreshNightUi()
    }

    private fun openIsoControl() {
        // While rolling the recorder owns the sensor: same tile, live take request.
        if (isVideoMode) {
            showManualControl(ManualControl.ISO)
            return
        }
        if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY) {
            setStatus("SHUTTER PRIORITY • ISO AUTO")
            return
        }
        if (captureExposureMode == CaptureExposureMode.NIGHT) {
            setStatus(NIGHT_AUTO_STATUS)
            return
        }
        if (captureExposureMode == CaptureExposureMode.PROGRAM) {
            showProgramShift(isIso = true)
            return
        }
        openManualModeThen(ManualControl.ISO)
    }

    private fun openShutterControl() {
        // While rolling the recorder owns the sensor: same tile, live take request.
        if (isVideoMode) {
            showManualControl(ManualControl.SHUTTER)
            return
        }
        if (captureExposureMode == CaptureExposureMode.NIGHT) {
            setStatus(NIGHT_AUTO_STATUS)
            return
        }
        if (captureExposureMode.usesProgramAe) {
            showProgramShift(isIso = false)
            return
        }
        openManualModeThen(ManualControl.SHUTTER)
    }

    /**
     * Spec chip contract: hold ISO/SHUTTER to lock that axis (the other keeps
     * adjusting); hold the second locked axis to lock both, which enters MANUAL
     * seeded from the live pair. Holding a locked axis releases it.
     */
    private fun toggleProgramAxisLock(isIso: Boolean) {
        // Outside PROGRAM, holding ISO/SS is the per-value reset to Auto.
        if (isVideoMode || captureExposureMode == CaptureExposureMode.MANUAL) {
            resetManualToAuto(if (isIso) ManualControl.ISO else ManualControl.SHUTTER)
            return
        }
        // PROGRAM locks need the live preview loop; while rolling use the take request instead.
        if (isVideoMode) {
            setStatus("PROGRAM IS PHOTO ONLY")
            return
        }
        if (captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY) {
            if (isIso) setStatus("SHUTTER PRIORITY • ISO AUTO") else showProgramShift(isIso = false)
            return
        }
        if (captureExposureMode == CaptureExposureMode.NIGHT) {
            setStatus(NIGHT_AUTO_STATUS)
            return
        }
        if (captureExposureMode != CaptureExposureMode.PROGRAM) {
            setStatus(if (isIso) "ISO HOLD IN PROGRAM" else "S HOLD IN PROGRAM")
            return
        }
        if (!controller.hasManualSensorControl()) {
            setStatus("ANDROID AE • NO MANUAL SENSOR")
            return
        }
        isoControl.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        var profile = programProfile()
        val want = if (isIso) ProgramLockMode.ISO_LOCK else ProgramLockMode.SHUTTER_LOCK
        when {
            profile.lockMode == ProgramLockMode.NONE -> {
                profile = if (isIso) {
                    val range = controller.manualControlRange(ManualControl.ISO)
                    profile.copy(
                        lockMode = ProgramLockMode.ISO_LOCK,
                        lockedIso = profile.lockedIso.takeIf { it > 0 }
                            ?: (range?.current?.toInt() ?: 0)
                    )
                } else {
                    val range = controller.manualControlRange(ManualControl.SHUTTER)
                    profile.copy(
                        lockMode = ProgramLockMode.SHUTTER_LOCK,
                        lockedShutterNanos = profile.lockedShutterNanos.takeIf { it > 0L }
                            ?: (range?.current ?: 0L)
                    )
                }
                saveProgramProfile(profile)
                setStatus(if (isIso) "ISO LOCK • SHUTTER AUTO" else "SHUTTER LOCK • ISO AUTO")
            }
            profile.lockMode == want -> {
                saveProgramProfile(profile.copy(lockMode = ProgramLockMode.NONE))
                setStatus("PROGRAM • BOTH AUTO")
            }
            else -> {
                // Second axis held while the other is locked: manual exposure,
                // seeded from the live PROGRAM pair by the controller.
                saveProgramProfile(profile.copy(lockMode = ProgramLockMode.NONE))
                applyCaptureExposureMode(CaptureExposureMode.MANUAL)
                setStatus("MANUAL • ISO+SHUTTER")
            }
        }
        updateProgramChipStates()
    }

    internal fun ettrSettings(): EttrSettings {
        val prefs = lensPreferences()
        return EttrSettings(
            enabled = prefs.getBoolean(KEY_ETTR_ENABLED, false),
            headroomEv = prefs.getFloat(KEY_ETTR_HEADROOM_EV, EttrSettings().headroomEv)
                .coerceIn(EttrSettings.MIN_HEADROOM_EV, EttrSettings.MAX_HEADROOM_EV),
            isoLimit = prefs.getInt(KEY_ETTR_ISO_LIMIT, 0)
        )
    }

    internal fun dynamicExposureSettings(): DynamicExposureSettings {
        val prefs = lensPreferences()
        return DynamicExposureSettings(
            enabled = prefs.getBoolean(KEY_DYNAMIC_EXPOSURE, false),
            balance = prefs.getFloat(KEY_DYNAMIC_EXPOSURE_BALANCE, 1f),
            isoLimit = prefs.getInt(KEY_DYNAMIC_EXPOSURE_ISO_LIMIT, 0),
            shutterLimitNanos = prefs.getLong(KEY_DYNAMIC_EXPOSURE_SHUTTER_LIMIT, 0L),
            useAutoSafeShutter = prefs.getBoolean(KEY_DYNAMIC_EXPOSURE_AUTO_SHUTTER, true)
        )
    }

    internal fun activeProfileLensId(): String? =
        controllerIfReady?.activeSettingsKey()
            ?: lensPreferences().getString(KEY_LAST_CAMERA_ID, null)

    internal val controllerIfReady: RawCameraController?
        get() = if (::controller.isInitialized) controller else null

    private fun storedShutterPriorityNanos(): Long =
        lensPreferences().getLong(KEY_SHUTTER_PRIORITY_NANOS, DEFAULT_SHUTTER_PRIORITY_NANOS)
            .takeIf { it > 0L } ?: DEFAULT_SHUTTER_PRIORITY_NANOS

    internal fun storeShutterPriorityNanos(nanos: Long) {
        lensPreferences().edit().putLong(KEY_SHUTTER_PRIORITY_NANOS, nanos).apply()
    }

    /**
     * Per-lens PROGRAM profile. The old app-wide keys seed only the very first lens; later ones start from
     * defaults, never from what was last set on another lens.
     */
    internal fun programProfile(): ProgramAeProfile {
        val lensId = activeProfileLensId()
        if (lensId != null && programAeProfileStore.hasProfile(lensId)) {
            return programAeProfileStore.get(lensId)
        }
        if (!programAeProfileStore.isEmpty()) return ProgramAeProfile.NEW_LENS
        val legacy = dynamicExposureSettings()
        val migrated = ProgramAeProfile.fromLegacy(
            legacy.balance, legacy.isoLimit, legacy.shutterLimitNanos, legacy.useAutoSafeShutter
        )
        if (lensId != null) programAeProfileStore.save(lensId, migrated)
        return migrated
    }

    internal fun saveProgramProfile(profile: ProgramAeProfile) {
        val validated = profile.validated()
        activeProfileLensId()?.let { programAeProfileStore.save(it, validated) }
        controller.setProgramAeProfile(validated)
        updateProgramChipStates()
        // The quick panel may be open above the editor dialog: refresh it now so tiles
        // (AE metering, and any future PROGRAM state) never wait for collapse/reopen.
        updateQuickControls()
    }

    internal val photoLuts by lazy { PhotoLutSelection(this) }

    internal fun jpegOutputSettings(): JpegOutputSettings = JpegOutputSettings(
        photoLut = photoLuts.current(),
        activeDLighting = ActiveDLighting.fromName(lensPreferences().getString(ActiveDLighting.PREFERENCE_KEY, null)),
        ultraHdr = lensPreferences().getBoolean(KEY_JPEG_ULTRA_HDR, false),
        displayP3 = lensPreferences().getBoolean(KEY_JPEG_DISPLAY_P3, false),
        jpegQuality = lensPreferences().getInt(KEY_JPEG_QUALITY, 100),
        chromaSubsampling = JpegChromaSubsampling.fromPreference(
            lensPreferences().getString(KEY_JPEG_CHROMA_SUBSAMPLING, null)
        ),
        demosaic = JpegDemosaic.load(lensPreferences()),
        quadDirect = lensPreferences().getBoolean(KEY_JPEG_QUAD_DIRECT, false),
        chromaCleanup = ChromaCleanup.read(lensPreferences()),
        toneMapper = PhotoToneMapper.fromPreference(lensPreferences().getString(PhotoToneMapper.PREFERENCE_KEY, null)),
        agxPurityBoost = lensPreferences().getFloat(KEY_JPEG_AGX_PURITY, 1f),
        agxLook = AgxLook.fromPreference(lensPreferences().getString(AgxLook.PREFERENCE_KEY, null)),
        agxContrast = lensPreferences().getFloat(KEY_JPEG_AGX_CONTRAST, 1f),
        agxSaturation = lensPreferences().getFloat(KEY_JPEG_AGX_SATURATION, 1f),
        agxHuePreservation = lensPreferences().getFloat(KEY_JPEG_AGX_HUE, 0f),
        agxShadowEv = lensPreferences().getFloat(KEY_JPEG_AGX_SHADOW_EV, 10f),
        agxHighlightEv = lensPreferences().getFloat(KEY_JPEG_AGX_HIGHLIGHT_EV, 6.5f),
        agxGamutCompression = lensPreferences().getFloat(KEY_JPEG_AGX_GAMUT, 0f),
        adaptiveExposureAuto = lensPreferences().getBoolean(KEY_JPEG_ADAPTIVE_EXPOSURE, true),
        highlightSoftHeadroom = lensPreferences().getFloat(KEY_JPEG_SKY_PROTECTION, 0.85f),
        sceneMeterNetwork = lensPreferences().getBoolean(KEY_SCENE_METER_NETWORK, true),
        sceneMeterNightLook = lensPreferences().getFloat(KEY_SCENE_METER_NIGHT_LOOK, 1f),
        nightModeNightLook = lensPreferences().getFloat(KEY_NIGHT_MODE_NIGHT_LOOK, 1f),
        nightModeToneMapping = lensPreferences().getBoolean(KEY_NIGHT_MODE_TONE_MAPPING, false),
        localToneMapping = lensPreferences().getBoolean(KEY_JPEG_LOCAL_TONE_MAPPING, true),
        shadowLift = lensPreferences().getFloat(CameraToneBalance.KEY_SHADOW_LIFT, CameraToneBalance.DEFAULT_SHADOW_LIFT),
        highlightRecovery = lensPreferences().getFloat(CameraToneBalance.KEY_HIGHLIGHT_RECOVERY, 0f),
        highlightShoulder = lensPreferences().getFloat(KEY_JPEG_HIGHLIGHT_SHOULDER, 1f),
        hlReconstruction = HighlightReconstructionDefaults.read(lensPreferences()),
        mono = MonoSettings.read(lensPreferences()),
        toneLook = ToneLookSettings.load(lensPreferences())
    ).resolvedForPlatform()

    /** JPEG XL container options (darktable parity); defaults resolve to 16-bit lossless. */
    internal fun jxlOutputSettings(): JxlOutputSettings = JxlOutputSettings.fromPreferences(
        bitDepthName = lensPreferences().getString(KEY_JXL_BIT_DEPTH, null),
        pixelTypeName = lensPreferences().getString(KEY_JXL_PIXEL_TYPE, null),
        quality = lensPreferences().getInt(KEY_JXL_QUALITY, 100),
        effort = lensPreferences().getInt(KEY_JXL_EFFORT, 7),
        decodingSpeed = lensPreferences().getInt(KEY_JXL_DECODING_SPEED, 0),
        displayP3 = lensPreferences().getBoolean(KEY_JXL_DISPLAY_P3, false),
        hdrTransferName = lensPreferences().getString(KEY_JXL_HDR_TRANSFER, null)
    )

    internal fun denoiseSettings(): DenoiseSettings = DenoiseSettings.read(lensPreferences())

    internal fun persistDenoiseSettings(settings: DenoiseSettings): Boolean {
        if (!controller.setDenoiseSettings(settings)) {
            setStatus("DENOISE AFTER SAVES")
            return false
        }
        lensPreferences().edit()
            .putBoolean(CaptureSharpeningSettings.ENABLED_KEY, settings.captureSharpening.enabled)
            .putString(CaptureSharpeningSettings.LEVEL_KEY, settings.captureSharpening.level.name)
            .putBoolean(RawDenoiseSettings.KEY_ENABLED, settings.rawDenoise.enabled)
            .putInt(RawDenoiseSettings.KEY_TEXTURE_PCT, (settings.rawDenoise.texture * 100 + 0.5f).toInt())
            .putInt(RawDenoiseSettings.KEY_LUMA_PCT, (settings.rawDenoise.luma * 100 + 0.5f).toInt())
            .putInt(RawDenoiseSettings.KEY_CHROMA_PCT, (settings.rawDenoise.chroma * 100 + 0.5f).toInt())
            .putString(RawDenoiseSettings.KEY_ENGINE, settings.rawDenoise.engine.name)
            .apply()
        return true
    }

    /**
     * Crash-on-launch recovery: the dying run left a marker naming its session.
     * Auto-export it to Downloads (reachable in the Files app with no taps) and
     * offer to share it, so a log is obtainable even when Settings is
     * unreachable. Runs off the main thread; the dialog lands when ready.
     */
    /**
     * One-per-release Vulkan notice for devices that fail the gate (older
     * Android, no Vulkan 1.1, missing native library): explains what still
     * works instead of silently degrading. Never blocks the camera.
     */
    private fun maybeShowVulkanGateNotice() {
        val verdict = VulkanSupport.check(packageManager) {
            if (VfVulkan.available) "Vulkan native library loaded"
            else "unsupported: Vulkan native library missing"
        }
        val message = VulkanSupport.userMessage(verdict) ?: return
        val noticedKey = KEY_VULKAN_GATE_NOTICED_VERSION
        val versionCode = packageManager.getPackageInfo(packageName, 0).longVersionCode
        if (lensPreferences().getLong(noticedKey, -1L) == versionCode) return
        lensPreferences().edit().putLong(noticedKey, versionCode).apply()
        Log.w(LOG_TAG, "Vulkan gate failed: $verdict")
        val fullMessage = if (!VulkanSupport.isFp16BufferSupported()) {
            "$message GPU video record additionally needs Android 13+ " +
                "for half-float buffers."
        } else {
            message
        }
        RawLensDialogBuilder(this)
            .setTitle("Vulkan GPU unavailable")
            .setMessage(fullMessage)
            .setPositiveButton("Continue", null)
            .show()
    }

    private fun offerCrashedLogIfAny() {
        val crashedSession = LogcatFileWriter.consumeCrashMarker(this) ?: return
        Thread {
            val uri = runCatching {
                LogcatFileWriter.exportSessionToDownloads(this, crashedSession)
            }.getOrNull()
            runOnUiThread { showCrashLogPrompt(crashedSession, uri?.toString()) }
        }.apply {
            isDaemon = true
            start()
        }
    }

    private fun showCrashLogPrompt(sessionName: String, exportedUri: String?) {
        val exportedNote = if (exportedUri != null) {
            "A copy was saved to Download/RawLens/logs/$sessionName."
        } else {
            "Auto-export failed; the session is still in the app's private log folder."
        }
        val dialog = RawLensDialogBuilder(this)
            .setTitle("RawLens crashed last run")
            .setMessage("The crash log ($sessionName) was captured. $exportedNote")
            .setPositiveButton(if (exportedUri != null) "Share log" else "OK", null)
            .apply {
                if (exportedUri != null) {
                    setNeutralButton("Later", null)
                }
            }
            .show()
        if (exportedUri != null) {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
                shareLogUri(android.net.Uri.parse(exportedUri))
                dialog.dismiss()
            }
        }
    }

    private fun shareLogUri(uri: android.net.Uri) {
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, "Share RawLens log"))
    }

    /** Debug > "Share full system log": logcat -b all when READ_LOGS or root allows it. */
    internal fun shareFullSystemLog() {
        val access = FullSystemLog.access(this)
        if (access == FullSystemLog.Access.NONE) {
            val command = FullSystemLog.grantCommand(this)
            RawLensDialogBuilder(this)
                .setTitle("Full system log needs one adb command")
                .setMessage("Android lets an app read other apps' and the camera driver's logs only " +
                    "after this is run once from a computer (USB debugging on):\n\n$command\n\n" +
                    "It stays granted until the app is uninstalled. On Android 13+ the phone " +
                    "then asks once to allow access to all device logs: tap Allow.")
                .setPositiveButton("Copy command") { _, _ ->
                    (getSystemService(CLIPBOARD_SERVICE) as android.content.ClipboardManager)
                        .setPrimaryClip(android.content.ClipData.newPlainText("adb grant", command))
                    setStatus("COMMAND COPIED")
                }
                .setNeutralButton("Share app log instead") { _, _ -> shareLatestLog() }
                .setNegativeButton("Cancel", null)
                .show()
            return
        }
        setStatus("COLLECTING SYSTEM LOG")
        Thread({
            val uri = try {
                FullSystemLog.capture(applicationContext, access)
            } catch (failure: Exception) {
                android.util.Log.w("RawLensLog", "Full system log failed ($access)", failure)
                null
            }
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (uri != null) shareLogUri(uri) else setStatus("SYSTEM LOG FAILED")
            }
        }, "full-system-log").start()
    }

    internal fun shareLatestLog() {
        val uri = try {
            LogcatFileWriter.exportLatestToDownloads(this)
        } catch (failure: Exception) {
            setStatus("LOG SHARE FAILED")
            return
        }
        if (uri == null) {
            setStatus("NO LOG YET")
            return
        }
        shareLogUri(uri)
    }

    internal fun rawZslFrameCountText(frameCount: Int): String =
        "Burst / merge frames: $frameCount\n" +
            "Approx. ${frameCount * 25} MB at 4080×3060; higher values need more camera memory."

    internal fun zslHybridTopupText(enabled: Boolean): String =
        if (enabled) "Top-up: ON • thin ring completes with fresh frames"
        else "Top-up: OFF • thin ring waits for refill"

    internal fun vfResolutionText(res: Int): String =
        "VF resolution: ${res}px long edge (tap: 480→640→960→1080)"

    internal fun vfPreviewModeText(): String =
        "VF preview: ${vfPreviewMode.name} (${vfPreviewMode.label(captureFormat)})"

    internal fun dngWriterBackend(): DngWriterBackend = DngWriterBackend.fromPreference(
        lensPreferences().getString(KEY_DNG_WRITER_BACKEND, null)
    )

    internal fun dngCompression(): DngCompression = DngCompression.fromPreference(
        lensPreferences().getString(KEY_DNG_COMPRESSION, DngCompression.UNCOMPRESSED.preferenceValue)
    )

    internal fun gpsEnabled(): Boolean =
        lensPreferences().getBoolean(KEY_SAVE_LOCATION, false)

    internal fun setGpsEnabled(enabled: Boolean) {
        lensPreferences().edit().putBoolean(KEY_SAVE_LOCATION, enabled).apply()
        if (enabled) {
            gpsProvider?.start()
            setStatus(
                if (gpsProvider?.hasPermission() == true) "GPS ON" else "GPS WAITING FOR FIX"
            )
        } else {
            gpsProvider?.stop()
            setStatus("GPS OFF")
        }
    }

    /** Capture-time fix, or null when the option is off, unpermitted, or fixless. */
    internal fun currentGpsLocation(): GpsLocation? {
        if (!gpsEnabled()) return null
        return gpsProvider?.snapshot()
    }

    internal fun lensPreferences() = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    /** PhotonCamera-style OIS Mode; migrates the old boolean (false = Off, else Auto). */
    internal fun initialOisMode(): OisMode {
        val prefs = lensPreferences()
        prefs.getString(KEY_OIS_MODE, null)?.let { return OisMode.fromPref(it) }
        return if (prefs.contains(KEY_OIS) && !prefs.getBoolean(KEY_OIS, true)) OisMode.OFF else OisMode.AUTO
    }

    /** Debug: HDR shutter captures the LK-R HDR bracket (up to 8 frames: 0 EV frames, 2 x -2, 1 x +1.5 EV). */
    internal fun lkrHdrDebugBracket(): Boolean = lensPreferences().getBoolean(KEY_LKR_HDR_DEBUG, false)

    internal fun hdrBracketStops(): Int =
        if (lensPreferences().getInt(KEY_HDR_BRACKET_STOPS, 2) == 4) 4 else 2

    internal fun selectedLensIds(): Set<String> =
        lensPreferences().getStringSet(KEY_SELECTED_LENSES, emptySet())?.toSet().orEmpty()

    internal fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    internal fun wrapContent(): Int = ViewGroup.LayoutParams.WRAP_CONTENT

    internal fun formatShutter(nanos: Long): String {
        if (nanos <= 0L) return "--"
        val seconds = nanos / 1_000_000_000.0
        return if (seconds >= 1.0) {
            String.format(Locale.US, "%.1fs", seconds)
        } else {
            val reciprocal = 1.0 / seconds
            String.format(Locale.US, "1/%d", reciprocal.toInt())
        }
    }

    internal fun updateProgramChipStates() {
        if (!::isoControl.isInitialized) return
        val lock = runCatching { controller.getProgramAeProfile().lockMode }
            .getOrDefault(ProgramLockMode.NONE)
        val inProgram = captureExposureMode == CaptureExposureMode.PROGRAM
        val inShutterPriority = !isVideoMode && captureExposureMode == CaptureExposureMode.SHUTTER_PRIORITY
        isoControl.contentDescription = when {
            inShutterPriority -> "ISO automatic in shutter priority"
            !inProgram -> "ISO control"
            lock == ProgramLockMode.ISO_LOCK -> "ISO locked. Tap for slider, hold to release. Auto in slider releases both locks."
            else -> "ISO auto. Tap for ISO slider (locks ISO, shutter adjusts), hold to lock."
        }
        shutterControl.contentDescription = when {
            inShutterPriority -> "Shutter speed. Tap to set speed."
            !inProgram -> "Shutter control"
            lock == ProgramLockMode.SHUTTER_LOCK -> "Shutter locked. Tap for slider, hold to release. Auto in slider releases both locks."
            else -> "Shutter auto. Tap for shutter slider (locks shutter, ISO adjusts), hold to lock."
        }
    }

    /** Scope source follows the capture format: AgX-curved JPEG preview with a JPEG
     * format, linear RAW with DNG only. */
    internal fun applyScopeSource() {
        if (!::histogramView.isInitialized || !::waveformView.isInitialized) return
        val agx = scopeAgxApplied()
        histogramView.setAgxApplied(agx)
        waveformView.setAgxApplied(agx)
        if (::controller.isInitialized) controller.setScopeAgxApplied(agx)
        rawScopeLive = false
        lastRawScopeMs = Long.MIN_VALUE
        refreshScopeContentDescription()
    }

    /** One manual value back to Auto (EV to 0), keeping its ruler open if it is showing. */
    internal fun resetManualToAuto(control: ManualControl, announce: Boolean = true) {
        cancelPendingSliderUpdate()
        setManualValueFor(control, null)
        if (activeManualControl == control) showManualControl(control, allowToggle = false)
        if (announce) {
            window.decorView.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            setStatus(when (control) {
                ManualControl.ISO -> "ISO AUTO"
                ManualControl.SHUTTER -> "SHUTTER AUTO"
                ManualControl.WHITE_BALANCE -> "WB AUTO"
                ManualControl.FOCUS_DISTANCE -> "AF AUTO"
                ManualControl.EXPOSURE_COMPENSATION -> "EV 0"
            })
        }
    }

    /** Reset all: ISO, shutter, WB, focus and EV to Auto; PROGRAM locks released. */
    internal fun resetAllManualToAuto() {
        cancelPendingSliderUpdate()
        if (captureExposureMode == CaptureExposureMode.PROGRAM && !isVideoMode) {
            saveProgramProfile(programProfile().copy(lockMode = ProgramLockMode.NONE))
            updateProgramChipStates()
        }
        // PROGRAM/S own ISO and shutter through their profile, not manual values.
        val programOwnsExposure = !isVideoMode && captureExposureMode.usesProgramAe
        ManualControl.entries
            .filterNot { programOwnsExposure && (it == ManualControl.ISO || it == ManualControl.SHUTTER) }
            .forEach { resetManualToAuto(it, announce = false) }
        window.decorView.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        setStatus("ALL AUTO")
    }

    internal fun cancelPendingSliderUpdate() {
        pendingSliderUpdate?.let(manualSlider::removeCallbacks)
        pendingSliderUpdate = null
    }

    internal fun hideManualControl() {
        if (!::manualPanel.isInitialized) return
        cancelManualPanelHide()
        cancelPendingSliderUpdate()
        manualPanel.visibility = View.GONE
        recordingTools.hide()
        activeManualControl = null
        activeProgramAxis = null
        updateOverlayStack()
    }

    /** (Re)starts the quick panel's idle timer; any touch inside it calls this. */
    internal fun armQuickAutoHide() {
        quickPanel.removeCallbacks(quickAutoHide)
        quickPanel.postDelayed(quickAutoHide, QUICK_AUTO_HIDE_MS)
    }

    internal fun disarmQuickAutoHide() { quickPanel.removeCallbacks(quickAutoHide) }

    /**
     * Hit test in window coordinates ([MotionEvent.getX]/[MotionEvent.getY] as the activity
     * receives them), the same space as [View.getGlobalVisibleRect]. Screen coordinates
     * (rawX/rawY) differ whenever the window does not start at the screen origin, e.g.
     * letterboxed below a display cutout: the panel's lower rows then tested as "outside".
     */
    private fun View.containsWindowPoint(x: Float, y: Float): Boolean {
        if (visibility != View.VISIBLE || !isShown) return false
        val bounds = android.graphics.Rect()
        return getGlobalVisibleRect(bounds) && bounds.contains(x.toInt(), y.toInt())
    }

    /**
     * Window point: may a touch starting here open a panel by swiping? Off when the user
     * disabled panel swipes, and never right next to a floating control on the preview,
     * where near-misses on a ruler or the histogram used to open Settings.
     */
    private fun previewSwipeAllowedAt(x: Float, y: Float): Boolean {
        if (!lensPreferences().getBoolean(KEY_PREVIEW_PANEL_SWIPE, true)) return false
        // Focusing with the loupe up: every touch is aiming, never a panel request.
        if (::focusPeakingOverlay.isInitialized && focusPeakingOverlay.loupeShowing) return false
        val margin = dp(PreviewPanelSwipe.CONTROL_MARGIN_DP)
        val bounds = android.graphics.Rect()
        return listOfNotNull(
            if (::manualPanel.isInitialized) manualPanel else null,
            if (::histogramView.isInitialized) histogramView else null,
        ).none { view ->
            view.isShown && view.getGlobalVisibleRect(bounds) &&
                bounds.apply { inset(-margin, -margin) }.contains(x.toInt(), y.toInt())
        }
    }

    private fun openPreviewPanel(action: PreviewPanelSwipe.Action) {
        closeFloatingPanels()
        lookPanel?.close()
        when (action) {
            PreviewPanelSwipe.Action.QUICK_CONTROLS -> showQuickControls()
            PreviewPanelSwipe.Action.SETTINGS ->
                when {
                    isVideoMode -> showSettings(SETTINGS_VIDEO_TAB)
                    else -> showSettings()
                }
        }
    }

    /**
     * Outside taps close the quick panel without focusing or pressing another control.
     * A deliberate preview swipe can then open either panel; touches inside keep the
     * panel open and restart its idle timer. Quick-button and feature-tag taps pass through.
     */
    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        if (ev.actionMasked == MotionEvent.ACTION_DOWN && ::controller.isInitialized) controller.onUserActivity()
        if (lookPanel?.handleTouch(ev) { super.dispatchTouchEvent(it) } == true) return true
        if (isVideoMode && ev.actionMasked == MotionEvent.ACTION_DOWN) recordingTools.onInteraction()
        if (swallowQuickDismissGesture) {
            if (ev.actionMasked == MotionEvent.ACTION_POINTER_DOWN) quickDismissAllowsSwipe = false
            if (ev.actionMasked == MotionEvent.ACTION_UP || ev.actionMasked == MotionEvent.ACTION_CANCEL) {
                val action = if (ev.actionMasked == MotionEvent.ACTION_UP && quickDismissAllowsSwipe)
                    PreviewPanelSwipe.classify(ev.rawX - quickDismissDownX, ev.rawY - quickDismissDownY,
                        dp(PreviewPanelSwipe.MIN_DISTANCE_DP).toFloat(), deviceOrientationDegrees,
                        ev.eventTime - ev.downTime) else null
                swallowQuickDismissGesture = false
                quickDismissAllowsSwipe = false
                action?.let(::openPreviewPanel)
            }
            return true
        }
        if (ev.actionMasked == MotionEvent.ACTION_DOWN && quickPanelOpen) {
            val x = ev.x
            val y = ev.y
            when {
                quickPanel.containsWindowPoint(x, y) -> armQuickAutoHide()
                // Starting or stopping a take never costs a second tap.
                isVideoMode && findViewById<View>(R.id.shutter).containsWindowPoint(x, y) -> hideQuickControls()
                findViewById<View>(R.id.quickButton).containsWindowPoint(x, y) ||
                    featureTags.containsWindowPoint(x, y) -> Unit
                else -> {
                    quickDismissDownX = ev.rawX
                    quickDismissDownY = ev.rawY
                    quickDismissAllowsSwipe = ::meteringOverlay.isInitialized &&
                        meteringOverlay.containsWindowPoint(x, y) && previewSwipeAllowedAt(x, y)
                    hideQuickControls()
                    swallowQuickDismissGesture = true
                    return true
                }
            }
        }
        return super.dispatchTouchEvent(ev)
    }

    /** Tone and LUT editor over the capture controls; created once the layout is wired. */
    internal var lookPanel: LookPanel? = null

    @Deprecated("Platform back on phones without OnBackInvokedCallback dispatch")
    override fun onBackPressed() {
        if (lookPanel?.isOpen == true) lookPanel?.close()
        else if (panoramaSweep != null) cancelPanoramaSweep()
        else if (panoramaMode) exitPanoramaMode()
        else @Suppress("DEPRECATION") super.onBackPressed()
    }

    internal fun refreshScopeContentDescription() {
        if (!::histogramView.isInitialized || !::waveformView.isInitialized) return
        val source = if (scopeAgxApplied()) "AgX JPEG preview" else "linear RAW sensor"
        val live = rawScopeLive && !rawScopeStalled()
        val freshness = if (live) "live" else "waiting for a fresh RAW frame"
        histogramView.contentDescription =
            "Histogram, $source, $freshness. Tap to switch to waveform."
        waveformView.contentDescription =
            "Waveform, $source, $freshness. Tap to switch to histogram."
    }

    /** RAW frames arrive push-driven; this only refreshes the stall status. */
    internal fun scheduleScope() {
        if (!::histogramView.isInitialized) return
        scopeRunnable?.let(histogramView::removeCallbacks)
        scopeRunnable = null
        if (!histogramEnabled) return
        scopeRunnable = object : Runnable {
            override fun run() {
                if (!isFinishing && !isDestroyed && histogramEnabled) {
                    refreshScopeContentDescription()
                    histogramView.postDelayed(this, HISTOGRAM_INTERVAL_MS)
                }
            }
        }.also { histogramView.post(it) }
    }

    /** Edge-triggered by the controller's manual/tap-focus auto-show policy. */
    internal fun saveRawExposureAssist(settings: RawExposureAssistSettings) {
        rawExposureSettings = settings
        lensPreferences().edit().putString(RawExposureAssistSettings.KEY_OVERLAY, settings.overlay.name)
            .putString(RawExposureAssistSettings.KEY_METER_MODE, settings.meterMode.name).apply()
        rawExposureOverlay.settings = settings
        controller.setRawExposureAssist(settings)
        videoRecorder?.rawExposureSettings = settings
        encodedVideoRecorder?.rawExposureSettings = settings
        refreshRawExposureToggle()
    }

    private fun refreshRawSpotMeter(reading: RawSpotReading?, average: RawAverageReading?) {
        // The top-bar scale is gone (nobody could read it, user 2026-12-21): in photo M the
        // reading shows as a number in the EV cell instead, where EV itself does nothing.
        findViewById<View>(R.id.exposureMeter)?.visibility = View.GONE
        run {
            val isAverage = rawExposureSettings.meterMode == RawExposureMeterMode.AVERAGE
            val ev = if (isAverage) average?.ev else reading?.ev
            val black = if (isAverage) average?.atBlack else reading?.atBlack
            meterDeviationEv = when {
                !rawExposureSettings.spotMeter || ev == null -> null
                black == true -> -9f
                else -> ev.toFloat() + ExposureMeterView.MIDDLE_GREY_BELOW_WHITE_EV
            }
            meterClipped = if (isAverage) (average?.clippedCells ?: 0) > 0 else (reading?.clippedChannels ?: 0) != 0
            refreshEvMeterCell()
        }
        findViewById<TextView>(R.id.rawSpotReading).apply {
            // The M11 scale above replaces the text read-out; the text keeps the description.
            visibility = View.GONE
            if (rawExposureSettings.meterMode == RawExposureMeterMode.AVERAGE) {
                text = RawAverageMeterText.format(average, compact = true)
                contentDescription = RawAverageMeterText.format(average)
            } else {
                val description = RawSpotMeterText.format(reading)
                text = description.replace("RAW SPOT  ", "RAW ").replace(" · CLIP ", " !")
                contentDescription = if (reading == null) "RAW spot meter waiting for RAW" else description
            }
            val clipped = if (rawExposureSettings.meterMode == RawExposureMeterMode.AVERAGE)
                (average?.clippedCells ?: 0) > 0 else (reading?.clippedChannels ?: 0) != 0
            setTextColor(getColor(if (clipped) R.color.danger else R.color.accent))
        }
    }

    private var meterDeviationEv: Float? = null
    private var meterClipped = false
    private var lastEvText: String? = null

    /** Photo M: the EV cell carries the light meter (EV compensation has no effect there). */
    private fun photoMeterInEvCell() = !isVideoMode && captureExposureMode == CaptureExposureMode.MANUAL

    /** The RAW meter has no switch: on in photo M, off everywhere else. */
    private fun syncRawMeterToMode() {
        if (!::rawExposureOverlay.isInitialized) return
        val on = photoMeterInEvCell()
        if (rawExposureSettings.spotMeter != on) saveRawExposureAssist(rawExposureSettings.copy(spotMeter = on))
    }

    private fun refreshEvMeterCell() {
        if (!::evControl.isInitialized) return
        val text = if (photoMeterInEvCell()) {
            val dev = meterDeviationEv
            controlText("METER", when {
                dev == null -> "—"
                dev <= -9f -> "BLACK"
                else -> String.format(Locale.US, "%+.1f", dev.coerceIn(-9.9f, 9.9f)).replace('-', '\u2212') +
                    if (meterClipped) " CLIP" else ""
            })
        } else if (evControl.text.startsWith("METER")) {
            lastEvText?.let { controlText("EV", it) } ?: controlText("EV", "+0.0")
        } else return
        if (evControl.text.toString() != text.toString()) {
            evControl.text = text
            evControl.contentDescription = if (photoMeterInEvCell())
                "Light meter, ${text.toString().substringAfter('\n')} stops from middle grey" else null
        }
    }

    private fun refreshRawExposureToggle() {
        findViewById<TextView>(R.id.rawExposureToggle).apply {
            text = "OVERLAY\n" + when (rawExposureSettings.overlay) {
                RawExposureOverlayMode.OFF -> "OFF"
                RawExposureOverlayMode.ZEBRAS -> "ZEBRA"
                RawExposureOverlayMode.FALSE_COLOR -> "FALSE"
            }
            isSelected = rawExposureSettings.overlay != RawExposureOverlayMode.OFF
            contentDescription = "RAW exposure assist: ${rawExposureSettings.overlay.label}. Tap to cycle Off, Zebra, False colour."
        }
    }

    internal fun setFocusPeakingVisible(visible: Boolean) {
        if (!::focusPeakingOverlay.isInitialized) return
        focusPeakingOverlay.visibility = if (visible) View.VISIBLE else View.GONE
        if (!visible) focusPeakingOverlay.clear()
    }

    internal fun syncLevelVisibility() {
        if (!::levelOverlay.isInitialized) return
        levelOverlay.visibility = if (levelEnabled) View.VISIBLE else View.GONE
        if (levelEnabled) {
            if (activityResumed) levelTracker?.start()
        } else {
            levelTracker?.stop()
            levelOverlay.setFlat()
            levelOverlay.contentDescription = "Virtual horizon off"
        }
    }

    /** Tap the scope to switch between histogram and waveform. The mode is applied
     * immediately and remembered across restarts. */
    internal fun toggleScopeMode() {
        if (!histogramEnabled || !::histogramView.isInitialized || !::waveformView.isInitialized) return
        scopeMode = scopeMode.next()
        persistScopeSelection()
        controller.setScopeMode(scopeMode)
        activeScopeView().performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        rawScopeLive = false
        lastRawScopeMs = Long.MIN_VALUE
        syncScopeVisibility()
        refreshScopeContentDescription()
        updateQuickControls()
        setStatus(scopeStatusLabel())
    }

    /** Quick-panel TORCH in video: preview now, and the live take if recording. */
    private fun toggleVideoTorch() {
        if (!controller.isFlashAvailable()) {
            setStatus("TORCH N/A ON THIS LENS")
            return
        }
        videoTorchOn = !videoTorchOn
        controller.setTorchEnabled(videoTorchOn)
        videoRecorder?.setTorch(videoTorchOn)
        encodedVideoRecorder?.setTorch(videoTorchOn)
        setStatus(if (videoTorchOn) "TORCH ON" else "TORCH OFF")
        updateQuickControls()
    }

    /** Turns [guide] on over the viewfinder; null = no guide, the last one is remembered. */
    internal fun selectGuide(guide: CompositionGuide?) {
        guide?.let { compositionGuide = it }
        gridEnabled = guide != null
        guideOverlay.guide = compositionGuide
        guideOverlay.gridEnabled = gridEnabled
        lensPreferences().edit()
            .putString(KEY_GUIDE, compositionGuide.name)
            .putBoolean(KEY_GRID, gridEnabled)
            .apply()
        updateQuickControls()
    }

    internal fun updateQuickControls() {
        refreshZslPill()
        if (!::gridQuick.isInitialized || !::levelQuick.isInitialized) return
        arrangeQuickControlRows()
        val grid = gridQuick
        val histogram = histogramQuick
        val level = levelQuick
        val aeMetering = aeMeteringQuick
        val hdr = hdrQuick
        val timer = timerQuick
        val release = releaseQuick
        val sharp = mfsrQuick
        val hdrPlus = hdrPlusQuick
        val ettr = ettrQuick
        if (dualRawEnabled && !controller.supportsDualRaw()) dualRawEnabled = false
        release.isEnabled = !dualRawEnabled
        release.alpha = if (dualRawEnabled) .4f else 1f
        grid.text = "GRID\n${if (gridEnabled) compositionGuide.tileLabel else "OFF"}"
        grid.contentDescription = "Viewfinder guide, ${compositionGuide.label}, ${if (gridEnabled) "on" else "off"}. " +
            "Tap to turn ${if (gridEnabled) "off" else "on"}, long-press to choose a guide."
        histogram.text = "SCOPE\n${scopeTileLabel()}"
        val graph = if (scopeMode == ScopeMode.WAVEFORM) "waveform" else "histogram"
        val power = if (histogramEnabled) "on" else "off"
        histogram.contentDescription =
            "Exposure scope, $graph, $power. Tap to turn ${if (histogramEnabled) "off" else "on"}, long-press to switch graphs."
        level.text = "LEVEL\n${if (levelEnabled) "ON" else "OFF"}"
        level.contentDescription =
            "Virtual horizon ${if (levelEnabled) "on" else "off"}. Tap to turn ${if (levelEnabled) "off" else "on"}."
        aeMeteringMode = controller.getAeMeteringMode()
        if (captureExposureMode == CaptureExposureMode.NIGHT && !isVideoMode) {
            // Night's own profile meters centre-weighted; nothing to choose.
            aeMetering.text = "AE METER\n${programMeteringLabel(ProgramMetering.CENTER_WEIGHTED)}"
            aeMetering.isEnabled = false
            aeMetering.alpha = 0.4f
            aeMetering.contentDescription = "Night mode meters centre-weighted."
            setQuickTileState(aeMetering, false)
        } else if (captureExposureMode.editsProgramProfile) {
            val rawMetering = runCatching { controller.getProgramAeProfile().metering }
                .getOrDefault(ProgramMetering.CENTER_WEIGHTED)
            aeMetering.text = "AE METER\n${programMeteringLabel(rawMetering)}"
            val manualSensor = controller.hasManualSensorControl()
            aeMetering.isEnabled = manualSensor
            aeMetering.alpha = if (manualSensor) 1f else 0.4f
            aeMetering.contentDescription =
                "RAW exposure metering ${programMeteringLabel(rawMetering)}. Tap to switch center, average, spot."
            setQuickTileState(aeMetering, rawMetering != ProgramMetering.CENTER_WEIGHTED)
        } else {
            aeMetering.text = "AE METER\n${aeMeteringMode.label}"
            val aeMeteringSupported = controller.isAeMeteringSupported()
            aeMetering.isEnabled = aeMeteringSupported
            aeMetering.alpha = if (aeMeteringSupported) 1f else 0.4f
            aeMetering.contentDescription =
                "Hardware AE metering ${aeMeteringMode.label}. Tap to switch; hold to change crop."
            setQuickTileState(aeMetering, aeMeteringMode != AeMeteringMode.AUTO)
        }
        hdr.text = "BRACKETS\n${if (hdrEnabled) "ON" else "OFF"}"
        hdr.contentDescription = "Exposure brackets ${if (hdrEnabled) "on" else "off"}. Tap to toggle."
        timer.text = "TIMER\n${if (timerSeconds == 0) "OFF" else "${timerSeconds}S"}"
        release.text = if (dualRawEnabled) "DRIVE\nRAW HDR TEST" else "DRIVE\n${if (releaseMode == 1) "BURST 6" else "SINGLE"}"
        val sharpAvailable = !dualRawEnabled &&
            (captureExposureMode != CaptureExposureMode.ZSL || rawZslStatus.state != RawZslState.FALLBACK)
        val mergeCount = lensPreferences().getInt(KEY_RAW_ZSL_FRAME_COUNT, DEFAULT_RAW_ZSL_FRAME_COUNT)
        val zslMode = captureExposureMode == CaptureExposureMode.ZSL
        sharp.text = mfsrSettings.quickText(MfsrEngine.MFSR, mergeCount,
            rawZslStatus.bufferedFrames, sharpAvailable, rawZslStatus.mfsrBusy, zsl = zslMode)
        lkrQuick.text = mfsrSettings.quickText(MfsrEngine.LKR, mergeCount,
            rawZslStatus.bufferedFrames, sharpAvailable, rawZslStatus.mfsrBusy, zsl = zslMode)
        lkrQuick.isEnabled = !dualRawEnabled || mfsrSettings.isOn(MfsrEngine.LKR)
        lkrQuick.alpha = if (lkrQuick.isEnabled) 1f else 0.4f
        // FALLBACK describes the current ZSL session, not permanent capability.
        // Keep the switch usable so enabling can retry ZSL and disabling always works.
        sharp.isEnabled = !dualRawEnabled || mfsrSettings.isOn(MfsrEngine.MFSR)
        sharp.alpha = if (sharp.isEnabled) 1f else 0.4f
        hdrPlus.text = hdrPlusQuickText()
        hdrPlus.isEnabled = !dualRawEnabled || hdrPlusSettings.enabled
        hdrPlus.alpha = if (hdrPlus.isEnabled) 1f else 0.4f
        val ettrMode = controller.getEttrSettings()
        val ettrAvailable = captureExposureMode == CaptureExposureMode.AUTO
        val ettrEnabled = ettrMode.enabled && ettrAvailable
        ettr.text = "ETTR\n" + if (ettrEnabled) "ON" else "OFF"
        ettr.isEnabled = ettrAvailable
        ettr.alpha = if (ettrAvailable) 1f else 0.4f
        findViewById<TextView>(R.id.dLightingQuick).apply {
            // Dimmed, not hidden, where it does nothing: tiles never change place.
            val available = captureExposureMode.usesProgramAe || ettrEnabled
            isEnabled = available
            alpha = if (available) 1f else 0.4f
            val lighting = jpegOutputSettings().activeDLighting
            text = "D-LIGHTING\n${lighting.label.uppercase(Locale.US)}"
            contentDescription = "Active D-Lighting ${lighting.label}. Tap to cycle Off, Low, Normal, High, Extra High."
            setQuickTileState(this, available && lighting != ActiveDLighting.OFF)
        }
        findViewById<TextView>(R.id.monoQuick).apply {
            val mono = jpegOutputSettings().mono.mode
            visibility = if (isVideoMode) View.GONE else View.VISIBLE
            text = "B&W\n${mono.label.uppercase(Locale.US)}"
            contentDescription = "Black and white ${mono.label}. Tap to cycle Off, Detail, Clean."
            setQuickTileState(this, mono.enabled)
        }
        findViewById<TextView>(R.id.frameQuick).apply {
            val frame = FrameBorder.prefs(this@MainActivity)
            visibility = View.GONE // in the look panel now
            text = "FRAME\n" + if (frame.active) frame.style.label.uppercase(Locale.US) else "OFF"
            contentDescription = "Photo frame ${if (frame.active) frame.style.label else "off"}. " +
                "Tap to cycle styles, hold for frame options."
            setQuickTileState(this, frame.active)
        }
        refreshFormatTile()
        applyMonoPreview()
        setQuickTileState(grid, gridEnabled)
        setQuickTileState(histogram, histogramEnabled)
        setQuickTileState(level, levelEnabled)
        setQuickTileState(hdr, hdrEnabled)
        setQuickTileState(timer, timerSeconds > 0)
        setQuickTileState(release, releaseMode != 0)
        setQuickTileState(sharp, mfsrSettings.isOn(MfsrEngine.MFSR))
        setQuickTileState(lkrQuick, mfsrSettings.isOn(MfsrEngine.LKR))
        findViewById<TextView>(R.id.lkrHdrQuick).apply {
            // LK-R HDR only runs inside the LK-R merge: with LK-R off (MFSR or no merge)
            // the tile reads OFF and is never shown active, the saved mode stays.
            val lkrOn = mfsrSettings.isOn(MfsrEngine.LKR)
            val hdrMode = mfsrSettings.lkrHdr
            setTextIfChanged(if (lkrOn) "HDR\n${hdrMode.label.uppercase(Locale.ROOT)}" else "HDR\nOFF")
            isSelected = lkrOn && hdrMode != LkrHdrMode.OFF
            alpha = if (lkrOn) 1f else 0.5f
            visibility = if (isVideoMode) View.GONE else View.VISIBLE
            contentDescription = if (lkrOn) "LK-R v2 HDR: ${hdrMode.label}. Tap to change."
                else "LK-R v2 HDR: needs LK-R v2. Turn LK-R v2 on to use HDR."
        }
        findViewById<TextView>(R.id.cropQuick).apply {
            val c = controllerIfReady
            val choices = c?.outputCropChoices().orEmpty()
            val mm = if (choices.isEmpty()) 0 else c?.outputCropMm() ?: 0
            setTextIfChanged(if (mm > 0) "CROP\n${mm}mm" else "CROP\nOFF")
            setQuickTileState(this, mm > 0)
            alpha = if (choices.isNotEmpty()) 1f else 0.5f
            visibility = if (isVideoMode) View.GONE else View.VISIBLE
            contentDescription = if (choices.isEmpty()) "Crop mode: not available on this lens."
                else "Crop mode ${if (mm > 0) "$mm millimetre" else "off"}. Tap to change."
        }
        updateLkrZoomChip()
        setQuickTileState(hdrPlus, hdrPlusSettings.enabled)
        setQuickTileState(ettr, ettrEnabled)
        // Video (RAW / Encoded Video) records continuous frames: still-only
        // tiles (HDR, HDR+, MFSR, LK-R) go, and LIGHT becomes a
        // torch. Recording settings and viewfinder tools live in the HUD.
        val stillOnly = listOf(hdr, hdrPlus, sharp, lkrQuick)
        stillOnly.forEach { it.visibility = if (isVideoMode) View.GONE else View.VISIBLE }
        if (isVideoMode) {
            val flash = runCatching { controller.isFlashAvailable() }.getOrDefault(false)
            lightQuick.text = "TORCH\n${if (videoTorchOn) "ON" else "OFF"}"
            lightQuick.isEnabled = flash
            lightQuick.alpha = if (flash) 1f else 0.4f
            lightQuick.contentDescription = "Video torch ${if (videoTorchOn) "on" else "off"}. Tap to toggle."
            setQuickTileState(lightQuick, videoTorchOn)
        } else {
            lightQuick.contentDescription = if (controller.isAutoFlashAvailable())
                "Still flash ${controller.flashStillMode().name.lowercase(Locale.US)}. Tap to cycle Off, On, Auto."
            else "Still flash ${controller.flashStillMode().name.lowercase(Locale.US)}. Tap to cycle Off, On. ${FlashStillPolicy.AUTO_UNAVAILABLE_NOTE}"
        }
        updateVideoQuickControls()
        layoutQuickControlRows()
        refreshFeatureTags(ettrEnabled)
        modeButton.showMode(captureExposureMode, isVideoMode)
        findViewById<View>(R.id.videoToolRail).visibility = View.VISIBLE
        refreshToolRail()
        syncRawMeterToMode()
        refreshEvMeterCell()
    }

    companion object {
        internal const val ACTION_CANCEL_MERGES = "com.matthew.rawlens.CANCEL_MERGES"
        /** Phone must be within this many degrees of a new orientation before the UI turns. */
        private const val ORIENTATION_SWITCH_DEGREES = 30
        const val LOG_TAG = "RawLensCamera"
        const val CAMERA_PERMISSION = 42
        /** Quick panel closes itself after this long without a touch inside it. */
        const val QUICK_AUTO_HIDE_MS = 5_000L
        /** Scope gap to the screen edge (the thirds-line gap is ScopeStyle.GRID_CLEARANCE_DP). */
        const val SCOPE_EDGE_DP = 4
        const val SCOPE_GAP_DP = 6
        /** Resolution chip size in activity_main.xml, before the capture-row width fit. */
        const val LKR_RES_CHIP_DP = 48
        const val MEDIA_PERMISSION = 48
        const val KEY_MEDIA_ASKED = "media_permission_asked"
        const val LOCATION_PERMISSION = 43
        const val SIDECAR_TREE_REQUEST = 44
        private const val RECORDING_TREE_REQUEST = 0x5246
        private const val LENS_PROFILES_EXPORT_REQUEST = 0x4c50
        private const val LENS_PROFILES_IMPORT_REQUEST = 0x4c51
        const val SETTINGS_EXPORT_REQUEST = 45
        const val SETTINGS_IMPORT_REQUEST = 46
        const val UPDATE_INSTALL_SOURCES = 47
        const val AUDIO_PERMISSION = 45
        const val KEY_VIDEO_CROP = "video_crop"
        /** Renamed from "video_craw_codec" so that every install starts on CRAW Auto once, also after restoring an old backup. */
        const val KEY_VIDEO_CRAW_CODEC = "video_craw_codec_v2"
        const val KEY_VIDEO_BINNING = "video_binning"
        /** RAW video bins 2x (RGB) unless the user turns it off. */
        const val VIDEO_BINNING_DEFAULT = false
        /** RAW Video (.craw) temporal 4x4 DCT denoise on the GPU before encode. Default off. */
        const val KEY_VIDEO_RAW_DCT_DENOISE = "video_raw_dct_denoise"
        const val KEY_VIDEO_RAW_GCSV = "video_raw_gcsv"
        /** Binning output: [BINNING_RGB] (best quality) or [BINNING_CFA] (cheap half-res Bayer). */
        const val KEY_VIDEO_BINNING_MODE = "video_binning_mode"
        const val BINNING_RGB = "rgb"
        const val BINNING_CFA = "cfa"
        const val KEY_VIDEO_AUDIO = "video_audio"
        /** Encoded video: uncompressed PCM16 audio instead of AAC (default off). */
        const val KEY_VIDEO_AUDIO_PCM = "video_audio_pcm"
        const val KEY_VIDEO_STAB_OUTPUT = "video_stab_output"
        const val KEY_VIDEO_DEMOSAIC = "video_demosaic"
        const val KEY_VIDEO_CODEC = "video_codec"
        const val KEY_VIDEO_BIT_DEPTH = "video_bit_depth"
        const val KEY_HEVC_MASTER = "hevc_master"
        const val KEY_VIDEO_CUSTOM_BITRATE_MBPS = "video_custom_bitrate_mbps"
        const val KEY_VIDEO_DG_GUARD = "video_dualgreen_moire_guard"
        const val KEY_APV_QUALITY = "apv_quality"
        const val KEY_CFHD_QUALITY = "cfhd_quality"
        // v2: the v1 default (+1.5) compensated for the old lift-everything
        // chain; the corrected chain meters at 0, so stored v1 values are
        // not carried over.
        // Stored key keeps the legacy name so existing values survive the LOG EV -> LOG gain rename.
        const val KEY_ENCODED_VIDEO_GAIN = "encoded_video_ev_v2"
        const val KEY_ENCODED_VIDEO_SATURATION = "encoded_video_saturation"
        const val KEY_ENCODED_VIDEO_VIBRANCE = "encoded_video_vibrance"
        const val KEY_ENCODED_VIDEO_BRILLIANCE = "encoded_video_brilliance"
        const val KEY_ENCODED_VIDEO_FPS = "encoded_video_fps"
        const val KEY_ENCODED_VIDEO_RES = "encoded_video_res"
        const val KEY_ENCODED_VIDEO = "encoded_video_enabled"
        const val KEY_ENCODED_VIDEO_PROFILE = "encoded_video_profile"
        const val KEY_SAVE_LOCATION = "save_location_gps"
        const val PREFS_NAME = SettingsBackup.STORE_MAIN
        /** Settings sheet page index of the Video tab (keep in sync with tabPages order). */
        const val SETTINGS_VIDEO_TAB = 2
        const val SETTINGS_EXPOSURE_TAB = 3
        const val KEY_SELECTED_LENSES = LensListStore.KEY_SELECTED
        const val KEY_LENS_SETUP_COMPLETE = LensListStore.KEY_SETUP_COMPLETE
        const val KEY_LAST_CAMERA_ID = "last_camera_id"
        /** Last versionCode shown the Vulkan-unavailable notice (once per release). */
        const val KEY_VULKAN_GATE_NOTICED_VERSION = "vulkan_gate_noticed_version"
        /** Row cap for the advertised vendor-key picker so tag-heavy HALs stay usable. */
        const val MAX_VENDOR_DISCOVERY_ROWS = 400
        const val KEY_DEBUG_OVERLAY = "camera_debug_overlay"
        const val KEY_LOGCAT_FILE = "logcat_file_enabled"
        const val KEY_RAW_VF_DEBUG_OVERLAY = "raw_vf_debug_overlay"
        const val KEY_VF_ENGINE_MODE = "vf_engine_mode"
        const val KEY_GRID = "viewfinder_grid"
        const val KEY_GUIDE = "viewfinder_guide"
        const val KEY_HISTOGRAM = "viewfinder_histogram"
        const val KEY_LEVEL = "viewfinder_level"
        const val KEY_SCOPE_MODE = "scope_mode"
        const val KEY_HISTOGRAM_LOG = "histogram_log_scale"
        const val KEY_FOCUS_PEAKING = "focus_peaking"
        const val KEY_FOCUS_MAGNIFIER = "focus_magnifier"
        const val KEY_PREVIEW_PANEL_SWIPE = "preview_panel_swipe"
        const val KEY_FOCUS_PEAKING_COLOR = "focus_peaking_color"
        const val KEY_OIS = "optical_image_stabilization"
        const val KEY_OIS_MODE = "optical_image_stabilization_mode"
        const val KEY_RAW_ZSL = "raw_zero_shutter_lag"
        const val KEY_RAW_ZSL_FRAME_COUNT = "raw_zsl_frame_count"
        // Removed burst fusion: stale per-lens keys are migrated off once
        // (see onCreate) and never written again.
        const val KEY_BURST_FUSION_ENABLED = "burst_fusion_enabled"
        const val KEY_BURST_FUSION_TAU = "burst_fusion_tau"
        const val KEY_BURST_FUSION_KEEP_SOURCE_BURST = "burst_fusion_keep_source_burst"
        // Future SR hook: KEY_RAW_SR_ENABLED / KEY_RAW_SR_DNG_MODE here.
        const val KEY_ZSL_REACTION_LATENCY_MS = "zsl_reaction_latency_ms"
        const val KEY_ZSL_HYBRID_TOPUP = "zsl_hybrid_topup"
        const val KEY_ISP_PREVIEW_ALWAYS = "isp_preview_always"
        const val KEY_DYNAMIC_EXPOSURE = "dynamic_exposure"
        const val KEY_DYNAMIC_EXPOSURE_BALANCE = "dynamic_exposure_balance"
        const val KEY_DYNAMIC_EXPOSURE_ISO_LIMIT = "dynamic_exposure_iso_limit"
        const val KEY_DYNAMIC_EXPOSURE_SHUTTER_LIMIT = "dynamic_exposure_shutter_limit"
        const val KEY_DYNAMIC_EXPOSURE_AUTO_SHUTTER = "dynamic_exposure_auto_shutter"
        const val KEY_ETTR_ENABLED = "ettr_enabled"
        const val KEY_FACE_PRIORITY = "face_priority"
        const val KEY_AFC_POINT = "afc_focus_point"
        const val KEY_ETTR_HEADROOM_EV = "ettr_headroom_ev"
        const val KEY_ETTR_ISO_LIMIT = "ettr_iso_limit"
        const val KEY_CAPTURE_EXPOSURE_MODE = "capture_exposure_mode"
        private const val KEY_SHUTTER_PRIORITY_NANOS = "shutter_priority_nanos"
        const val KEY_CAPTURE_FORMAT = "capture_format"
        const val KEY_VF_PREVIEW_MODE = "vf_preview_mode"
        const val KEY_VF_RESOLUTION = "vf_resolution"
        const val KEY_RAW_STREAM_COMPAT_MODE = "raw_stream_compat_mode"
        const val KEY_DNG_WRITER_BACKEND = "dng_writer_backend"
        const val KEY_DNG_COMPRESSION = "dng_compression"
        const val KEY_BURST_RELEASE = "burst_release"
        const val KEY_BURST_CRAW_ENABLED = "burst_craw_enabled"
        const val KEY_BURST_SAVE_MODE = "burst_save_mode"
        const val KEY_RELEASE_MODE = "release_mode"
        const val KEY_HDR_ENABLED = "hdr_enabled"
        const val KEY_HDR_BRACKET_STOPS = "hdr_bracket_stops"
        const val KEY_LKR_HDR_DEBUG = "lkr_hdr_debug_bracket"
        const val KEY_JPEG_ULTRA_HDR = "jpeg_ultra_hdr"
        const val KEY_JPEG_LOCAL_TONE_MAPPING = "jpeg_local_tone_mapping"
        const val KEY_JPEG_DISPLAY_P3 = "jpeg_display_p3"
        const val KEY_JPEG_QUALITY = "jpeg_quality"
        const val KEY_JPEG_CHROMA_SUBSAMPLING = "jpeg_chroma_subsampling"
        const val KEY_JPEG_QUAD_DIRECT = "jpeg_quad_direct"
        const val KEY_JPEG_AGX_PURITY = "jpeg_agx_purity"
        const val KEY_JPEG_AGX_CONTRAST = "jpeg_agx_contrast"
        const val KEY_JPEG_AGX_SATURATION = "jpeg_agx_saturation"
        const val KEY_JPEG_AGX_HUE = "jpeg_agx_hue"
        const val KEY_JPEG_AGX_SHADOW_EV = "jpeg_agx_shadow_ev"
        const val KEY_JPEG_AGX_HIGHLIGHT_EV = "jpeg_agx_highlight_ev"
        const val KEY_JPEG_AGX_GAMUT = "jpeg_agx_gamut"
        const val KEY_JPEG_ADAPTIVE_EXPOSURE = "jpeg_adaptive_exposure"
        const val KEY_JPEG_SKY_PROTECTION = "jpeg_sky_protection"
        const val KEY_SCENE_METER_NETWORK = "scene_meter_network"
        const val KEY_SCENE_METER_NIGHT_LOOK = "scene_meter_night_look"
        const val KEY_NIGHT_MODE_NIGHT_LOOK = "night_mode_night_look"
        const val KEY_NIGHT_MODE_TONE_MAPPING = "night_mode_tone_mapping"
        /** Night owns ISO and shutter (Night Sight schedule); taps only explain that. */
        const val NIGHT_AUTO_STATUS = "NIGHT • ISO + SHUTTER AUTO (NIGHT SCHEDULE)"
        const val KEY_JPEG_HIGHLIGHT_SHOULDER = "jpeg_highlight_shoulder"
        const val KEY_JPEG_HL_RECONSTRUCTION = "jpeg_hl_reconstruction"
        const val KEY_JXL_BIT_DEPTH = "jxl_bit_depth"
        const val KEY_JXL_PIXEL_TYPE = "jxl_pixel_type"
        const val KEY_JXL_QUALITY = "jxl_quality"
        const val KEY_JXL_EFFORT = "jxl_effort"
        const val KEY_JXL_DECODING_SPEED = "jxl_decoding_speed"
        const val KEY_JXL_DISPLAY_P3 = "jxl_display_p3"
        const val KEY_JXL_HDR_TRANSFER = "jxl_hdr_transfer"
        const val KEY_DEVELOPED_FORMAT = "developed_format"
        const val KEY_AE_METERING_MODE = "ae_metering_mode"
        const val SLIDER_STEPS = 10_000
        const val SLIDER_UPDATE_INTERVAL_MS = 32L
        const val MANUAL_PANEL_TIMEOUT_MS = 4_000L
        const val HISTOGRAM_INTERVAL_MS = 700L
        /** Mirrors HistogramView RAW-hold: YUV resumes once the view stops preferring RAW. */
        const val HISTOGRAM_RAW_HOLD_MS = 2_000L
        const val MIN_RAW_ZSL_FRAMES = 1
        const val MAX_RAW_ZSL_FRAMES = 59
        const val DEFAULT_RAW_ZSL_FRAME_COUNT = 16
    }
}

/** Crop-mode tile: Off -> each longer focal length this lens offers -> Off. Saved per lens. */
internal fun MainActivity.cycleOutputCrop() {
    val c = controllerIfReady ?: return
    val choices = c.outputCropChoices()
    if (choices.isEmpty()) {
        setStatus("CROP • NOT ON THIS LENS")
        return
    }
    // Next preset up; a pinched in-between value (e.g. 31 mm) goes to the next stop, past the last back to off.
    val next = choices.firstOrNull { it > c.outputCropMm() } ?: 0
    c.setOutputCropMm(next)
    setStatus(if (next > 0) "CROP ${next}mm" else "CROP OFF")
    updateQuickControls()
}
