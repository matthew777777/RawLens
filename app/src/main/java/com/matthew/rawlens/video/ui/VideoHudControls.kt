// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.os.BatteryManager
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView

// Connects the video HUD to the recorders and the saved video settings.

private val MainActivity.videoHud: VideoHudView get() = findViewById(R.id.videoHud)

private fun MainActivity.videoIdle() =
    !videoRecording && videoRecorder == null && encodedVideoRecorder == null

/** In video the HUD's top bar and the tool rail always show; the full landscape layout adds the bottom bar, shutter angles and record core. */
internal fun MainActivity.proVideoHudActive(): Boolean = isVideoMode &&
    deviceOrientationDegreesForUi().let { it == 90 || it == 270 }

private fun MainActivity.hudFps(): Int = if (encodedVideoEnabled) encodedVideoFpsPref() else rawVideoFpsPref()

internal fun MainActivity.bindVideoHud() {
    val hud = videoHud
    hud.optionsFor = { slot ->
        if (videoIdle()) videoHudOptions(slot) else { setStatus("SAVING THE LAST TAKE…"); emptyList() }
    }
    hud.onStripChanged = { open ->
        if (open) closePhotoStrip()
        // The strip opens where status messages sit.
        findViewById<View>(R.id.vfTopStack).alpha = if (open) 0f else 1f
        placeTopInfoStack()
    }
    hud.meter.setOnClickListener {
        if (videoIdle()) toggleVideoSound() else setStatus("SOUND IS SET BEFORE THE TAKE")
    }
}

private val VIDEO_TOOLS = listOf(HudTool.PEAKING, HudTool.EXPOSURE, HudTool.SCOPE, HudTool.GRID, HudTool.LEVEL, HudTool.STAB)

/** Photo: the capture info chip keeps the left side, these sit right of it (user 2026-12-21). */
private val PHOTO_TOOLS = listOf(HudTool.GRID, HudTool.LEVEL, HudTool.SCOPE, HudTool.TIMER)

private fun MainActivity.railTools(): List<HudTool> = if (isVideoMode) VIDEO_TOOLS else PHOTO_TOOLS

/**
 * The top bar's tool row, rebuilt when the mode changes. Video: six tools split around the
 * camera hole. Photo: four tools after the info chip (the chip already ends at the hole).
 */
private fun MainActivity.toolRail(): LinearLayout {
    val rail = findViewById<LinearLayout>(R.id.videoToolRail)
    val tools = railTools()
    if (rail.tag == tools) return rail
    rail.tag = tools
    rail.removeAllViews()
    tools.forEachIndexed { index, tool ->
        if (isVideoMode && index == TOOLS_BEFORE_HOLE) rail.addView(View(this), LinearLayout.LayoutParams(0, 1))
        rail.addView(HudToolView(this, tool).apply {
            setOnClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                toggleHudTool(tool)
                refreshToolRail()
            }
            // Guide and graph pickers, as on the photo tiles.
            val picker = when (tool) { HudTool.GRID -> gridQuick; HudTool.SCOPE -> histogramQuick; else -> null }
            if (picker != null) setOnLongClickListener {
                picker.performLongClick()
                refreshToolRail()
                true
            }
        }, LinearLayout.LayoutParams(0, dp(56), 1f))
    }
    return rail
}

private const val TOOLS_BEFORE_HOLE = 2

private fun MainActivity.toggleHudTool(tool: HudTool) {
    when (tool) {
        HudTool.PEAKING -> setFocusPeaking(!focusPeakingEnabled)
        HudTool.EXPOSURE -> findViewById<View>(R.id.rawExposureToggle).performClick()
        HudTool.SCOPE -> histogramQuick.performClick()
        HudTool.GRID -> gridQuick.performClick()
        HudTool.LEVEL -> toggleLevel()
        HudTool.TIMER -> timerQuick.performClick()
        HudTool.STAB -> {
            if (!videoIdle()) { setStatus("STABILIZING IS SET BEFORE THE TAKE"); return }
            val next = if (stabOutputMode() == StabOutputMode.OG_ONLY) StabOutputMode.LIVE else StabOutputMode.OG_ONLY
            lensPreferences().edit().putString(MainActivity.KEY_VIDEO_STAB_OUTPUT, next.name).apply()
            setStatus(if (next == StabOutputMode.LIVE) "STABILIZED WHILE RECORDING" else "STABILIZATION OFF")
        }
    }
}

/** Marks the tool whose choices are open; null = none. */
internal fun MainActivity.markOpenTool(tool: HudTool?) {
    val rail = toolRail()
    for (i in 0 until rail.childCount) (rail.getChildAt(i) as? HudToolView)?.let { it.open = it.tool == tool }
}

/** Tool states follow the quick tiles; called from updateQuickControls too. */
internal fun MainActivity.refreshToolRail() {
    val rail = toolRail()
    for (i in 0 until rail.childCount) {
        val view = rail.getChildAt(i) as? HudToolView ?: continue
        when (view.tool) {
            HudTool.PEAKING -> view.set(focusPeakingEnabled, true)
            HudTool.EXPOSURE -> rawExposureSettings.overlay.let {
                view.set(it != RawExposureOverlayMode.OFF, true, if (it == RawExposureOverlayMode.FALSE_COLOR) "FALSE" else "ZEBRA")
            }
            HudTool.SCOPE -> view.set(histogramEnabled, true)
            HudTool.GRID -> view.set(gridEnabled, true)
            HudTool.LEVEL -> view.set(levelEnabled, true)
            HudTool.STAB -> view.set(encodedVideoEnabled && stabOutputMode() != StabOutputMode.OG_ONLY,
                encodedVideoEnabled && videoIdle())
            HudTool.TIMER -> view.set(timerSeconds > 0, true, if (timerSeconds > 0) "${timerSeconds}S" else HudTool.TIMER.caption)
        }
    }
}

/**
 * Seats the rail in the top bar. Video: beside the settings button, with a gap where the
 * camera hole is. Photo: over the bar's right column (the meter's old place), so the info
 * chip keeps the left one.
 */
internal fun MainActivity.placeToolRail() {
    val rail = toolRail()
    val bar = findViewById<View>(R.id.topBar)
    val gear = findViewById<View>(R.id.settingsButton)
    if (bar.width == 0) return
    val start = if (isVideoMode) bar.left + gear.right + dp(4) else {
        val column = findViewById<View>(R.id.headerMeterGroup)
        val b = IntArray(2).also(bar::getLocationInWindow)
        val c = IntArray(2).also(column::getLocationInWindow)
        if (column.width == 0) return
        bar.left + c[0] - b[0]
    }
    val end = if (isVideoMode) dp(8) else bar.width - (findViewById<View>(R.id.headerMeterGroup).width + start - bar.left)
    if (rail.paddingLeft != start || rail.paddingRight != end || rail.paddingTop != bar.paddingTop)
        rail.setPadding(start, bar.paddingTop, end.coerceAtLeast(0), bar.paddingBottom)
    val params = rail.layoutParams as FrameLayout.LayoutParams
    if (params.height != bar.height) rail.layoutParams = params.apply { height = bar.height }
    val centre = bar.paddingTop + (bar.height - bar.paddingTop - bar.paddingBottom) / 2
    val hole = rail.rootWindowInsets?.displayCutout?.boundingRects
        ?.firstOrNull { it.bottom > centre - dp(28) && it.left > start && it.right < bar.width - end }
    val span = bar.width - start - end
    // Weights give each side its real share, so tools stay even when the hole is off-centre.
    val before = hole?.let { (it.left - dp(4) - start).coerceIn(0, span) }
    val gap = hole?.let { it.width() + dp(8) } ?: 0
    val after = before?.let { span - it - gap }
    val total = railTools().size
    for (i in 0 until rail.childCount) {
        val lp = rail.getChildAt(i).layoutParams as LinearLayout.LayoutParams
        val width = when {
            !isVideoMode -> 0
            i == TOOLS_BEFORE_HOLE -> gap
            before == null || after == null || before < dp(72) -> 0
            i < TOOLS_BEFORE_HOLE -> before / TOOLS_BEFORE_HOLE
            else -> after / (total - TOOLS_BEFORE_HOLE)
        }
        val weight = if ((isVideoMode && i == TOOLS_BEFORE_HOLE) || width > 0) 0f else 1f
        if (lp.width != width || lp.weight != weight) {
            lp.width = width
            lp.weight = weight
            rail.getChildAt(i).layoutParams = lp
        }
        (rail.getChildAt(i) as? HudToolView)?.contentRotation = -deviceOrientationDegreesForUi().toFloat()
    }
}

private fun MainActivity.videoHudOptions(slot: HudSlot): List<HudOption> = when (slot) {
    HudSlot.MODE -> listOf(
        HudOption("Encoded MP4", encodedVideoEnabled) { setEncodedVideoMode(true) },
        HudOption("RAW CRAW", !encodedVideoEnabled) { setEncodedVideoMode(false) })
    HudSlot.SIZE -> if (encodedVideoEnabled) {
        val width = encodedVideoResPref().width
        listOf("1080p" to "HD1080", "1440p" to "QHD1440", "4K" to "UHD4K").map { (label, key) ->
            HudOption(label, EncodedVideoProbe.encodeSizeForRes(key).width == width) { setEncodedVideoRes(key) }
        }
    } else {
        val binned = lensPreferences().getBoolean(MainActivity.KEY_VIDEO_BINNING, MainActivity.VIDEO_BINNING_DEFAULT)
        listOf(HudOption("Full sensor", !binned) { setRawVideoBinning(false) },
            HudOption("Binned 2×2", binned) { setRawVideoBinning(true) })
    }
    HudSlot.FPS -> if (encodedVideoEnabled) videoFpsChoices().map { fps ->
        HudOption("$fps fps", fps == encodedVideoFpsPref()) { setEncodedVideoFps(fps) }
    } else {
        // RAW rates carry the AE range each one needs, so they keep their own picker.
        chooseRawVideoFrameRate()
        emptyList()
    }
    HudSlot.CODEC -> if (encodedVideoEnabled) encodedCodecChoices().map { choice ->
        HudOption(codecName(choice.first, choice.second), choice == currentCodecChoice()) { setEncodedVideoCodec(choice) }
    } else {
        val current = rawCodecPref()
        CrawWriter.menuCodecs.map { codec ->
            HudOption(rawCodecName(codec), codec == current) {
                lensPreferences().edit().putInt(MainActivity.KEY_VIDEO_CRAW_CODEC, codec).apply()
                if (codec == CrawWriter.CODEC_AUTO) measureCrawAuto(0L)
                refreshVideoSensorInfo()
                refreshVideoHud()
            }
        }
    }
    HudSlot.LOOK -> EncodedVideoProfile.entries.map { profile ->
        HudOption(profile.hudLabel, profile == encodedVideoProfile()) { setEncodedVideoProfile(profile) }
    }
    HudSlot.CROP -> listOf(VideoCrop.OPEN_GATE, VideoCrop.WIDE_16_9, VideoCrop.UNIVISIUM_2_00, VideoCrop.SCOPE_2_39).map { crop ->
        val current = if (encodedVideoEnabled) encodedVideoCrop() else videoCrop
        HudOption(crop.label, crop == current) {
            if (encodedVideoEnabled) setEncodedVideoCrop(crop) else setRawVideoCrop(crop)
        }
    }
}

private fun codecName(codec: VideoCodec, depth: Int): String = when (codec) {
    VideoCodec.H264 -> "H.264"
    VideoCodec.HEVC -> "HEVC $depth"
    VideoCodec.APV -> "APV"
    VideoCodec.APV_ANDROID -> "APV HW"
    VideoCodec.CINEFORM -> "CFHD"
}

private fun MainActivity.rawCodecPref(): Int = CrawWriter.normalizeCodec(
    lensPreferences().getInt(MainActivity.KEY_VIDEO_CRAW_CODEC, CrawWriter.DEFAULT_CODEC))

/** Short name for the HUD: "CRAW Live VL — Visually Lossless" reads "Live VL". */
private fun rawCodecName(codec: Int): String =
    CrawWriter.codecDisplayName(codec).removePrefix("CRAW ").substringBefore(" — ")

/** Everything that only changes with a setting or the take state. */
internal fun MainActivity.refreshVideoHud() {
    val hud = videoHud
    val active = proVideoHudActive()
    val shown = isVideoMode
    hud.visibility = if (shown && !recordingTools.isPreviewSleeping) View.VISIBLE else View.GONE
    findViewById<CameraGuideOverlay>(R.id.guideOverlay).recording = active && videoRecording
    // The tool row shows in photo and video; in photo the info chip stays left of it.
    findViewById<View>(R.id.videoToolRail).visibility = View.VISIBLE
    findViewById<View>(R.id.rawStatusGroup).visibility = if (shown) View.INVISIBLE else View.VISIBLE
    refreshToolRail()
    placeToolRail()
    if (!shown) {
        hud.closeStrip()
        return
    }
    hud.setUpright(!active)
    val encoded = encodedVideoEnabled
    hud.setCell(HudSlot.MODE, if (encoded) "MP4" else "RAW")
    hud.setCell(HudSlot.FPS, hudFps().toString())
    if (encoded) {
        hud.setCell(HudSlot.SIZE, when (val width = encodedVideoResPref().width) {
            3840 -> "4K"
            2560 -> "1440p"
            1920 -> "1080p"
            else -> width.toString()
        })
        val (codec, depth) = currentCodecChoice()
        // S-Log3 and HLG record in 10 bit: show the codec the file will really have.
        hud.setCell(HudSlot.CODEC, if (encodedVideoProfile().needs10Bit(codec, depth)) "HEVC 10" else codecName(codec, depth))
        hud.setCell(HudSlot.LOOK, encodedVideoOutputProfileLabel())
    } else {
        val binned = lensPreferences().getBoolean(MainActivity.KEY_VIDEO_BINNING, MainActivity.VIDEO_BINNING_DEFAULT)
        hud.setCell(HudSlot.SIZE, if (rawCodecPref() == CrawWriter.CODEC_RAW_LITE) "CROP" else if (binned) "BIN" else "FULL")
        hud.setCell(HudSlot.CODEC, rawCodecName(rawCodecPref()))
        // RAW has no baked look.
        hud.setCell(HudSlot.LOOK, null)
    }
    val crop = if (encoded) encodedVideoCrop() else videoCrop
    hud.setCell(HudSlot.CROP, videoCropShort(crop))
    hud.setOverPicture(crop == VideoCrop.OPEN_GATE)
    hud.meter.setSound(videoSoundOn())
    hud.setRecording(videoRecording) {
        videoRecorder?.audioLevelsDbfs() ?: encodedVideoRecorder?.audioLevelsDbfs()
    }
    refreshVideoHudStatus(null, 0)
}

/** Slow tick (500 ms): take position, health, media time and battery. Null = no take running. */
internal fun MainActivity.refreshVideoHudStatus(elapsedMs: Long?, drops: Int) {
    if (!isVideoMode) return
    val hud = videoHud
    if (elapsedMs != null && videoRecording) {
        hud.syncClock(elapsedMs, hudFps())
        if (proVideoHudActive()) refreshLiveExposure()
    }
    val record = getColor(R.color.record)
    val warn = getColor(R.color.metering)
    hud.health.visibility = if (videoRecording) View.VISIBLE else View.GONE
    if (elapsedMs != null) when (recordingTools.healthReason) {
        "NO OUTPUT" -> hud.health.set("NO DATA", "NOT SAVING", record)
        "LOW SPACE" -> hud.health.set("FULL", "STORAGE", record)
        "FRAME DROPS" -> hud.health.set("$drops", "DROPPED", record)
        "HOT" -> hud.health.set("HOT", "PHONE", record)
        "WARM" -> hud.health.set("WARM", "PHONE", warn)
        "BUSY" -> hud.health.set("BUSY", "PHONE", warn)
        "SLOW" -> hud.health.set("SLOW", "FPS", warn)
        else -> hud.health.set("$drops", "DROPPED", if (drops > 0) warn else 0)
    }
    hud.refreshAlert()
    val free = if (videoRecording) recordingTools.freeSpaceBytes else recordingTools.idleFreeBytes
    val minutes = if (videoRecording) recordingTools.minutesLeft
        else VideoHudModel.minutesLeft(free, idleBitsPerSecond())
    hud.media.set(VideoHudModel.mediaLabel(minutes, free), "MEDIA",
        if (minutes != null && minutes < 3) record else if (minutes != null && minutes < 10) warn else 0)
    val manager = getSystemService(Context.BATTERY_SERVICE) as BatteryManager
    val percent = manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
    hud.battery.set(if (percent in 0..100) "$percent%" else "—", if (manager.isCharging) "CHARGING" else "BATTERY",
        if (manager.isCharging) 0 else if (percent in 0..10) record else if (percent in 0..20) warn else 0)
}

/** Auto ISO and shutter keep moving during a take; the panel follows the newest frame. */
private fun MainActivity.refreshLiveExposure() {
    val iso = videoRecorder?.liveIso ?: encodedVideoRecorder?.liveIso ?: 0
    val shutter = videoRecorder?.liveShutterNanos ?: encodedVideoRecorder?.liveShutterNanos ?: 0L
    if (iso > 0) isoControl.setTextIfChanged(controlText("ISO", iso.toString()))
    if (shutter > 0) shutterControl.setTextIfChanged(controlText(shutterLabel(shutter), formatShutter(shutter)))
}

/** Planned data rate of the next take; 0 when it is only known once rolling (RAW, APV). */
private fun MainActivity.idleBitsPerSecond(): Long {
    if (!encodedVideoEnabled || videoCodecPref().isApv || videoCodecPref() == VideoCodec.CINEFORM) return 0L
    val custom = videoCustomBitrateMbpsPref()
    val size = encodedVideoResPref()
    return when {
        custom > 0 -> custom * 1_000_000L
        videoCodecPref() == VideoCodec.HEVC && videoBitDepthPref() == 10 && hevcMasterPref() ->
            EncodedVideoProbe.masterBitrateFor(size.width, size.height).toLong()
        else -> EncodedVideoProbe.defaultBitrateFor(size.width, size.height).toLong()
    }
}

/** Lays the HUD over the visible viewfinder, turned to the user. */
internal fun MainActivity.placeVideoHud() {
    val hud = videoHud
    placeToolRail()
    if (!isVideoMode) return
    val sideways = proVideoHudActive()
    val box = findViewById<View>(R.id.viewfinder)
    if (box.width == 0 || box.height == 0) return
    val bar = findViewById<View>(R.id.topBar)
    val top = if (bar.visibility == View.VISIBLE) maxOf(box.top, bar.bottom) else box.top
    val boxHeight = box.bottom - top
    if (boxHeight <= 0) return
    val degrees = deviceOrientationDegreesForUi()
    // The HUD spans the whole screen width, not the picture: a 16:9 picture leaves black
    // side bars. Sideways the HUD bars sit in them; upright its top row gets the full width
    // instead of being squeezed into the 9:16 box (cut captions, user 2026-12-21).
    val across = ((box.parent as View).width - squareRailPx).takeIf { it > 0 } ?: box.width
    val width = if (sideways) boxHeight else across
    val height = if (sideways) across else boxHeight
    val params = hud.layoutParams as FrameLayout.LayoutParams
    val left = box.left + (box.width - width) / 2
    val y = top + (boxHeight - height) / 2
    if (params.width != width || params.height != height || params.leftMargin != left || params.topMargin != y) {
        hud.layoutParams = FrameLayout.LayoutParams(width, height, Gravity.TOP or Gravity.LEFT).apply {
            leftMargin = left
            topMargin = y
        }
    }
    val rotation = -degrees.toFloat()
    if (hud.rotation != rotation) {
        hud.rotation = rotation
        hud.alpha = 0f
        hud.animate().alpha(1f).setDuration(180L).start()
    }
    // An open angle row turns with the phone, like the ruler below it.
    val angles = findViewById<LinearLayout>(R.id.shutterAngleRow)
    for (i in 0 until angles.childCount) (angles.getChildAt(i) as? RotatingContent)?.contentRotation = controlRotationDegrees
    val floating = if (manualPanel.visibility == View.VISIBLE) manualPanel.height + dp(12) else 0
    val scope = activeScopeView()
    val reserve = if (scope.visibility == View.VISIBLE) maxOf(scope.width, scope.height) + dp(8) else 0
    hud.setInsets(VideoHudModel.insets(degrees, floating), VideoHudModel.scopeReserve(degrees, reserve))
}

internal fun MainActivity.closeVideoStrip() = videoHud.closeStrip()

/** Room the HUD takes on the user's top edge; status messages start below it. */
internal fun MainActivity.videoHudTopPx(): Int = if (isVideoMode) videoHud.topHeightPx else 0

/** Shutter core in video: the HUD's red disc / stop square, or the standard record button. */
internal fun MainActivity.showRecordCore(rolling: Boolean) {
    val shutter = findViewById<View>(R.id.shutter)
    if (!proVideoHudActive()) {
        shutter.background = getDrawable(if (rolling) R.drawable.record_active else R.drawable.record_ready)
        return
    }
    val current = shutter.background as? RecordCoreDrawable
    val core = current ?: RecordCoreDrawable(this).also { shutter.background = it }
    core.setRolling(rolling, animate = current != null)
}

/** Focus peaking on or off, shared by the rail and Settings. */
internal fun MainActivity.setFocusPeaking(enabled: Boolean) {
    focusPeakingEnabled = enabled
    lensPreferences().edit().putBoolean(MainActivity.KEY_FOCUS_PEAKING, enabled).apply()
    controller.setFocusPeakingEnabled(enabled)
    videoRecorder?.focusPeakingEnabled = enabled
    encodedVideoRecorder?.focusPeakingEnabled = enabled
    if (!enabled) setFocusPeakingVisible(false)
    setStatus(if (enabled) "PEAKING ON" else "PEAKING OFF")
}

// ---- Shutter angle ----

/** The pro video screen names the shutter by its angle, with the time below it; elsewhere "S". */
internal fun MainActivity.shutterLabel(nanos: Long?): String =
    if (!proVideoHudActive() || nanos == null || nanos <= 0) "S"
    else VideoHudModel.angleLabel(VideoHudModel.nanosToAngle(nanos, hudFps()))

/** Auto and fixed angles above the shutter ruler, on the pro video screen only. */
internal fun MainActivity.refreshShutterAngleRow() {
    val row = findViewById<LinearLayout>(R.id.shutterAngleRow)
    val show = proVideoHudActive() && activeManualControl == ManualControl.SHUTTER
    row.visibility = if (show) View.VISIBLE else View.GONE
    if (!show) return
    val range = manualRangeFor(ManualControl.SHUTTER) ?: run { row.visibility = View.GONE; return }
    val fps = hudFps()
    val now = VideoHudModel.nanosToAngle(range.current, fps)
    row.removeAllViews()
    for (angle in listOf<Float?>(null) + VideoHudModel.SHUTTER_ANGLES) {
        val nanos = angle?.let { VideoHudModel.angleToNanos(it, fps).coerceIn(range.minimum, range.maximum) }
        val selected = if (angle == null) range.automatic else !range.automatic && VideoHudModel.sameAngle(now, angle)
        row.addView(RotatingTextView(this).apply {
            text = angle?.let(VideoHudModel::angleLabel) ?: "Auto"
            contentDescription = if (angle == null) "Shutter auto" else "Shutter angle $text"
            textSize = 12f
            gravity = Gravity.CENTER
            maxLines = 1
            typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL)
            setTextColor(getColor(if (selected) R.color.accent else R.color.text_primary))
            contentRotation = controlRotationDegrees
            isSelected = selected
            background = GradientDrawable().apply {
                cornerRadius = dp(12).toFloat()
                setColor(if (selected) getColor(R.color.quick_gold_surface) else 0xCC121417.toInt())
                setStroke(dp(1), getColor(if (selected) R.color.accent else R.color.outline))
            }
            setOnClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                setManualValueFor(ManualControl.SHUTTER, nanos)
                // Seat the ruler on the new value once the camera owner has it.
                row.postDelayed({
                    if (activeManualControl == ManualControl.SHUTTER) showManualControl(ManualControl.SHUTTER, allowToggle = false)
                }, 80L)
            }
        }, LinearLayout.LayoutParams(0, dp(44), 1f).apply { if (row.childCount > 0) marginStart = dp(6) })
    }
}
